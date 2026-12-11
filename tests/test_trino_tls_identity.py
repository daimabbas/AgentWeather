"""Local TLS integration: verified service identity on an SDK IP endpoint."""
import os
import json
import ssl
import threading
import unittest
from datetime import datetime,timedelta,timezone
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock,patch
import requests
from cryptography import x509
from cryptography.x509.oid import NameOID,ExtendedKeyUsageOID
from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from agentweather.data.hourly_tls import (configure_ca, configure_trino_environment,
    resolve_verified_route, VerifiedRoute, TrinoTLSConfigurationError, sdk_endpoint)
from scripts.configure_trino_tls import patch_workflow


def make_cert(folder, leaf_name='trino', add_san=True):
    now=datetime.now(timezone.utc)
    ca_key=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    ca_name=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,'AgentWeather test CA')])
    ca=x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name).public_key(ca_key.public_key()).serial_number(x509.random_serial_number()).not_valid_before(now-timedelta(days=1)).not_valid_after(now+timedelta(days=1)).add_extension(x509.BasicConstraints(ca=True,path_length=0),critical=True).add_extension(x509.KeyUsage(digital_signature=False,content_commitment=False,key_encipherment=False,data_encipherment=False,key_agreement=False,key_cert_sign=True,crl_sign=True,encipher_only=None,decipher_only=None),critical=True).add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()),critical=False).sign(ca_key,hashes.SHA256())
    key=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    name=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,leaf_name)])
    builder=x509.CertificateBuilder().subject_name(name).issuer_name(ca_name).public_key(key.public_key()).serial_number(x509.random_serial_number()).not_valid_before(now-timedelta(days=1)).not_valid_after(now+timedelta(days=1)).add_extension(x509.BasicConstraints(ca=False,path_length=None),critical=True).add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),critical=False).add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),critical=False).add_extension(x509.KeyUsage(digital_signature=True,content_commitment=False,key_encipherment=True,data_encipherment=False,key_agreement=False,key_cert_sign=False,crl_sign=False,encipher_only=None,decipher_only=None),critical=True)
    if add_san:builder=builder.add_extension(x509.SubjectAlternativeName([x509.DNSName(leaf_name)]),critical=False)
    leaf=builder.sign(ca_key,hashes.SHA256())
    p=Path(folder)
    (p/'ca.pem').write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    (p/'leaf.pem').write_bytes(leaf.public_bytes(serialization.Encoding.PEM))
    (p/'leaf.key').write_bytes(key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.TraditionalOpenSSL,serialization.NoEncryption()))
    return p/'ca.pem',p/'leaf.pem',p/'leaf.key'


class LocalTLSServer(ThreadingHTTPServer):
    def handle_error(self,request,client_address):
        # Expected failed TLS handshakes must not print thread tracebacks.
        pass


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.requests_received+=1
        self.send_response(200)
        if self.path=='/v1/statement/with-continuation':
            self.send_header('Content-Type','application/json');self.end_headers()
            self.wfile.write(json.dumps({'nextUri':'https://internal.invalid:8443/v1/statement/next'}).encode())
        else:
            self.end_headers();self.wfile.write(b'authenticated test endpoint')
    def log_message(self,*args):pass


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory();cls.addClassCleanup(cls.temp.cleanup)
        cls.ca,cert,key=make_cert(cls.temp.name)
        cls.server=LocalTLSServer(('127.0.0.1',0),Handler)
        cls.server.requests_received=0
        ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);ctx.load_cert_chain(cert,key)
        cls.server.socket=ctx.wrap_socket(cls.server.socket,server_side=True)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
        cls.addClassCleanup(cls.server.server_close);cls.addClassCleanup(cls.server.shutdown)
        cls.port=cls.server.server_port
    def setUp(self):
        self.api=Mock();self.api.get_host.return_value='127.0.0.1';self.api.get_port.return_value=self.port
        env=patch.dict(os.environ,{'HOPSWORKS_HOST':'','HOPSWORKS_TRINO_TLS_HOSTNAME':'','HOPSWORKS_TRINO_CA_PEM':'',
            'AGENTWEATHER_TRINO_CA_FILE':str(self.ca),'AGENTWEATHER_TRINO_CLUSTER_CA_FILE':str(self.ca)})
        env.start();self.addCleanup(env.stop)
    def test_ip_mismatch_and_verified_service_name_success(self):
        url=f'https://127.0.0.1:{self.port}/v1/statement'
        with self.assertRaises(requests.exceptions.SSLError):requests.get(url,verify=str(self.ca),timeout=2)
        before=self.server.requests_received
        route=resolve_verified_route(self.api)
        self.assertEqual(route.identity,'trino');self.assertTrue(route.private)
        self.assertEqual(self.server.requests_received,before) # TLS only
        with route.session() as session:
            response=session.get(url,timeout=2,auth=('test','not-a-real-secret'))
            self.assertEqual(response.status_code,200)
            response=session.get(f'https://trino:{self.port}/v1/statement/next',timeout=2)
            self.assertEqual(response.status_code,200)
    def test_authenticated_next_uri_is_rebound_not_contacted(self):
        route=resolve_verified_route(self.api)
        with route.session() as session:
            data=session.get(f'https://127.0.0.1:{self.port}/v1/statement/with-continuation',timeout=2).json()
            result=session.get(data['nextUri'],timeout=2)
            self.assertEqual(result.status_code,200)
            self.assertIn('127.0.0.1',result.url)
            with self.assertRaises(TrinoTLSConfigurationError):session.get('https://internal.invalid:8443/v1/statement/unapproved',timeout=2)
    def test_reject_unapproved_tls_name(self):
        with patch.dict(os.environ,{'HOPSWORKS_TRINO_TLS_HOSTNAME':'unapproved.example'}):
            with self.assertRaisesRegex(TrinoTLSConfigurationError,'No authorized'):resolve_verified_route(self.api)
    def test_no_private_ca_no_internal_name_guess(self):
        with patch.dict(os.environ,{'AGENTWEATHER_TRINO_CLUSTER_CA_FILE':''}):
            with self.assertRaisesRegex(TrinoTLSConfigurationError,'No authorized'):resolve_verified_route(self.api)
    def test_wrong_ca_is_rejected(self):
        import certifi
        with patch.dict(os.environ,{'AGENTWEATHER_TRINO_CA_FILE':certifi.where(),'AGENTWEATHER_TRINO_CLUSTER_CA_FILE':''}):
            with self.assertRaisesRegex(TrinoTLSConfigurationError,'No authorized'):resolve_verified_route(self.api)
    def test_cross_origin_and_plaintext_blocked(self):
        route=resolve_verified_route(self.api)
        with route.session() as session:
            for url in (f'https://evil.example:{self.port}/v1/statement',f'http://127.0.0.1:{self.port}/v1/statement',f'https://127.0.0.1:{self.port+1}/v1/statement'):
                with self.assertRaises(TrinoTLSConfigurationError):session.get(url,timeout=1)
    def test_explicit_name_works(self):
        with patch.dict(os.environ,{'HOPSWORKS_TRINO_TLS_HOSTNAME':'trino'}):self.assertEqual(resolve_verified_route(self.api).identity,'trino')
    def test_bundles_exclude_leaf_key(self):
        with patch.dict(os.environ,{'HOPSWORKS_TRINO_CA_PEM':self.ca.read_text()}):
            bundle=configure_trino_environment(self.temp.name)
            p=Path(os.environ['AGENTWEATHER_TRINO_CLUSTER_CA_FILE'])
            self.assertEqual(p.read_bytes(),self.ca.read_bytes());self.assertNotIn(b'PRIVATE KEY',Path(bundle).read_bytes())
    def test_sdk_rejects_malformed_endpoint(self):
        self.api.get_host.return_value='https://user:password@host/path'
        with self.assertRaises(TrinoTLSConfigurationError):sdk_endpoint(self.api)

class WorkflowTests(unittest.TestCase):
    def test_patch_preserves_cron_and_idempotent(self):
        original='on:\n  schedule:\n    - cron: \'23 * * * *\'\njobs:\n  job:\n    env:\n      HOPSWORKS_HOST: host\n    steps:\n      - run: echo ok\n'
        updated=patch_workflow(original)
        self.assertIn("cron: '23 * * * *'",updated);self.assertIn('HOPSWORKS_TRINO_TLS_HOSTNAME:',updated);self.assertIn('HOPSWORKS_TRINO_CA_PEM:',updated);self.assertEqual(patch_workflow(updated),updated)

if __name__=='__main__':unittest.main()
