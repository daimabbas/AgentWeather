"""Authenticate Trino's service identity even when Hopsworks discovers an IP.

The TCP endpoint comes only from the authenticated SDK. TLS identity is either
that endpoint, an operator-approved DNS name, the configured cluster DNS name,
or a known Trino service name verified against the SDK/operator private CA.
Never adopt arbitrary names from an unverified peer certificate. No query or
Trino credentials are sent until a verified TLS handshake succeeds.
"""
import atexit
from collections import deque
import ipaddress
import os
import re
import shutil
import socket
import ssl
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import requests
from requests.adapters import HTTPAdapter

# Hopsworks deploys the Trino coordinator under the service name "trino";
# these are bounded, known service identities, NOT names supplied by the peer.
# Internal names may only be trusted by a private, authenticated cluster CA.
PRIVATE_SERVICE_NAMES = (
    'trino', 'trino.service.consul', 'hopsworks-trino',
    'hopsworks-trino-coordinator', 'trino.hopsworks.svc.cluster.local',
    'hopsworks-trino.hopsworks.svc.cluster.local',
    'hopsworks-trino-coordinator.hopsworks.svc.cluster.local',
)

class TrinoTLSConfigurationError(RuntimeError):
    """Controlled error; no URLs containing credentials or certificate secrets."""


def configure_ca(cert_dir):
    """Create separate private CA and public+private bundles from trusted inputs."""
    from cryptography import x509
    from cryptography.hazmat.primitives.serialization import Encoding
    from cryptography.hazmat.primitives import hashes
    import certifi
    root = Path(cert_dir)
    approved = os.getenv('HOPSWORKS_TRINO_CA_PEM', '').strip()
    candidates = [approved.encode()] if approved else []
    if not approved:
        for p in root.rglob('*'):
            if (p.is_file() and not p.is_symlink() and p.suffix.lower() in ('.pem','.crt','.cer')
                    and p.stat().st_size <= 1024*1024):
                candidates.append(p.read_bytes())
    certs = {}
    for data in candidates:
        for pem in re.findall(rb'-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----',data,re.S):
            try:
                c = x509.load_pem_x509_certificate(pem)
                if c.extensions.get_extension_for_class(x509.BasicConstraints).value.ca:
                    certs[c.fingerprint(hashes.SHA256())]=c.public_bytes(Encoding.PEM)
            except (ValueError,x509.ExtensionNotFound):
                continue
    if approved and not certs:
        raise ValueError('Approved Trino CA setting contains no CA certificate.')
    if not certs:
        return None
    private = root/'agentweather-cluster-ca.bundle'
    private.write_bytes(b'\n'.join(certs.values()))
    path = root/'agentweather-trusted-ca.bundle'
    path.write_bytes(Path(certifi.where()).read_bytes()+b'\n'+private.read_bytes())
    for p in (private,path):
        os.chmod(p,0o600)
        ssl.create_default_context(cafile=str(p))
    return str(path)


def new_cert_directory():
    # Keep the SDK's certificates alive until process exit, including model
    # downloads by callers that retain only the registry object.
    path=tempfile.mkdtemp(prefix='aw-verified-login-')
    atexit.register(shutil.rmtree,path,ignore_errors=True)
    return path


def configure_trino_environment(cert_dir):
    bundle=configure_ca(cert_dir)
    for key in ('AGENTWEATHER_TRINO_CA_FILE','AGENTWEATHER_TRINO_CLUSTER_CA_FILE'):
        os.environ.pop(key,None)
    if bundle:
        os.environ['AGENTWEATHER_TRINO_CA_FILE']=bundle
        os.environ['AGENTWEATHER_TRINO_CLUSTER_CA_FILE']=str(Path(cert_dir)/'agentweather-cluster-ca.bundle')
    return bundle


def _host(value):
    """Validate a DNS hostname or IP; never accept a userinfo/path/wildcard."""
    if not isinstance(value,str) or not value.strip():
        raise TrinoTLSConfigurationError('Missing Trino hostname.')
    value=value.strip().rstrip('.').lower()
    try:
        return str(ipaddress.ip_address(value.strip('[]')))
    except ValueError:
        pass
    if (len(value)>253 or any(not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?',x)
                               for x in value.split('.'))):
        raise TrinoTLSConfigurationError('Invalid Trino hostname; use an exact DNS name, without URL or wildcard.')
    return value


def _is_ip(host):
    try: ipaddress.ip_address(host); return True
    except ValueError: return False


def sdk_endpoint(api):
    host=api.get_host()
    port=api.get_port()
    if isinstance(host,str) and '://' in host:
        p=urlsplit(host)
        if p.scheme.lower()!='https' or p.username or p.password or p.path not in ('','/') or p.query or p.fragment:
            raise TrinoTLSConfigurationError('SDK did not return a plain HTTPS Trino endpoint.')
        host=p.hostname
        if p.port is not None: port=p.port
    host=_host(host)
    try: port=int(port)
    except (TypeError,ValueError): raise TrinoTLSConfigurationError('Invalid SDK Trino port.') from None
    if not 1<=port<=65535: raise TrinoTLSConfigurationError('Invalid SDK Trino port.')
    return host,port


def _context(cafile, *, private=False):
    ctx=ssl.create_default_context(cafile=cafile)
    ctx.minimum_version=ssl.TLSVersion.TLSv1_2
    # Older cluster-issued service certificates can have an exact CN and no
    # SAN. Only the private-CA route permits this normal legacy name check.
    ctx.hostname_checks_common_name=private
    assert ctx.check_hostname and ctx.verify_mode==ssl.CERT_REQUIRED
    return ctx


def _verify_handshake(host,port,identity,cafile,private,timeout):
    ctx=_context(cafile,private=private)
    with socket.create_connection((host,port),timeout=timeout) as raw:
        raw.settimeout(timeout)
        with ctx.wrap_socket(raw,server_hostname=identity):
            pass


@dataclass(frozen=True)
class VerifiedRoute:
    host: str
    port: int
    identity: str
    cafile: str
    private: bool=False

    @property
    def authority(self):
        return ('['+self.host+']' if ':' in self.host else self.host)+':'+str(self.port)

    def session(self):
        return VerifiedTrinoSession(self)


def resolve_verified_route(api, *, timeout=12):
    """Try only authorized identities, under a bounded TLS-only preflight.

    No API keys, SQL, Basic Auth, unverified sessions or cross-origin requests.
    An explicit operator name is authoritative. Otherwise use SDK identity
    first; only hostname/IP mismatches permit the alternate identity checks.
    """
    import certifi
    host,port=sdk_endpoint(api)
    merged=os.getenv('AGENTWEATHER_TRINO_CA_FILE') or certifi.where()
    private=os.getenv('AGENTWEATHER_TRINO_CLUSTER_CA_FILE') or ''
    override=os.getenv('HOPSWORKS_TRINO_TLS_HOSTNAME','').strip()
    if override:
        name=_host(override)
        candidates=[(name,private or merged,bool(private))]
        # Publicly issued certificates may use the approved name too.
        if private and private!=merged: candidates.append((name,merged,False))
    else:
        candidates=[(host,merged,False)]
        cluster=os.getenv('HOPSWORKS_HOST','').strip()
        if cluster:
            cluster=_host(cluster)
            if cluster!=host and not _is_ip(cluster): candidates.append((cluster,merged,False))
        if private:
            candidates.extend((n,private,True) for n in PRIVATE_SERVICE_NAMES if n!=host)
    deadline=time.monotonic()+timeout
    errors=[]
    for identity,ca,is_private in dict.fromkeys(candidates):
        left=deadline-time.monotonic()
        if left<=0: break
        try:
            _verify_handshake(host,port,identity,ca,is_private,min(3.0,left))
            print('[TLS PASS] Trino identity verified: '+identity+'; certificate and hostname checks enabled.',flush=True)
            return VerifiedRoute(host,port,identity,ca,is_private)
        except ssl.SSLCertVerificationError as exc:
            code=getattr(exc,'verify_code',None)
            errors.append((identity,code))
            # Do not attempt unrelated identities after an expired certificate,
            # untrusted CA, etc. An explicitly approved name may try its second
            # CA bundle because that is still the same verified identity.
            if not override and len(errors)==1 and code not in (62,64): break
        except (OSError,ssl.SSLError):
            raise TrinoTLSConfigurationError('Trino TLS endpoint unreachable or handshake failed; no credentials sent.') from None
    info=', '.join(f'{n}: code {c}' for n,c in errors) or 'bounded handshake deadline'
    raise TrinoTLSConfigurationError('No authorized Trino TLS identity matched ('+info+'). '
        'Ask Hopsworks for the exact Trino certificate DNS identity; set HOPSWORKS_TRINO_TLS_HOSTNAME. '
        'Do not disable verification.')


class VerifiedAdapter(HTTPAdapter):
    def __init__(self,route):
        self.route=route
        self.context=_context(route.cafile,private=route.private)
        super().__init__(max_retries=0)

    def build_connection_pool_key_attributes(self,request,verify,cert=None):
        host,pool=super().build_connection_pool_key_attributes(request,self.route.cafile,cert)
        pool.update(ssl_context=self.context,server_hostname=self.route.identity,
                    cert_reqs=ssl.CERT_REQUIRED)
        # OpenSSL performs identity verification against the chosen SNI, rather
        # than interpreting the SDK's numeric transport address as identity.
        return host,pool

    def send(self,request,stream=False,timeout=None,verify=True,cert=None,proxies=None):
        if verify is False or proxies:
            raise TrinoTLSConfigurationError('Unverified or proxied Trino transport is not permitted.')
        return super().send(request,stream=stream,timeout=timeout,verify=self.route.cafile,cert=cert,proxies={})


class VerifiedTrinoSession(requests.Session):
    """Pin authenticated SQL transport to the SDK endpoint, with verified SNI."""
    def __init__(self,route):
        super().__init__()
        self.route=route
        self._continuations=deque(maxlen=64)
        self.trust_env=False
        self.verify=route.cafile
        self.mount('https://',VerifiedAdapter(route))

    def send(self,request,**kwargs):
        p=urlsplit(request.url)
        if p.scheme.lower()!='https' or p.username or p.password or p.fragment:
            raise TrinoTLSConfigurationError('Trino returned an unexpected origin; request blocked before credentials were sent.')
        expected=(_host(p.hostname) in {self.route.host,self.route.identity} and (p.port or 443)==self.route.port)
        # Some coordinators put their own internal authority in nextUri. An
        # exact continuation received from the authenticated SQL server can
        # be rebound to our original verified endpoint, never contacted at
        # that internal/foreign address. Reject every other cross-origin URL.
        continuation=(request.method in ('GET','DELETE') and request.url in self._continuations
                      and p.path.startswith('/v1/statement/'))
        if not expected and not continuation:
            raise TrinoTLSConfigurationError('Trino returned an unexpected origin; request blocked before credentials were sent.')
        if _host(p.hostname)!=self.route.host or (p.port or 443)!=self.route.port:
            request.url=urlunsplit(('https',self.route.authority,p.path,p.query,''))
            request.headers.pop('Host',None)
        kwargs['verify']=self.route.cafile
        kwargs['proxies']={}
        kwargs['allow_redirects']=False
        response=super().send(request,**kwargs)
        if 300<=response.status_code<400:
            response.close()
            raise TrinoTLSConfigurationError('Unexpected Trino redirect; use the provider-approved endpoint.')
        if (response.status_code==200 and not kwargs.get('stream',False)
                and p.path.startswith('/v1/statement')
                and 'application/json' in response.headers.get('Content-Type','').lower()):
            try:
                data=response.json()
                uri=data.get('nextUri') if isinstance(data,dict) else None
                if isinstance(uri,str) and len(uri)<8192:
                    nxt=urlsplit(uri)
                    if (nxt.scheme=='https' and nxt.hostname and not nxt.username
                            and not nxt.password and not nxt.fragment
                            and nxt.path.startswith('/v1/statement/')):
                        self._continuations.append(requests.Request('GET',uri).prepare().url)
            except (ValueError,TypeError,requests.exceptions.RequestException):
                pass # Normal Trino parser will handle an invalid response.
        return response
