"""Verified Trino trust configuration; never trust an unverified peer leaf."""
import os
import re
import ssl
from pathlib import Path


def configure_ca(cert_dir):
    """Use only operator-approved CA PEM or CA certificates downloaded by the
    authenticated Hopsworks SDK into the dedicated private login folder.
    Return the bundle path, or None to use the SDK's default verified trust.
    """
    from cryptography import x509
    from cryptography.hazmat.primitives.serialization import Encoding
    from cryptography.hazmat.primitives import hashes
    import certifi
    root = Path(cert_dir)
    approved = os.getenv('HOPSWORKS_TRINO_CA_PEM', '').strip()
    candidates = [approved.encode()] if approved else []
    if not approved:
        for p in root.rglob('*'):
            if p.is_file() and not p.is_symlink() and p.suffix.lower() in ('.pem','.crt','.cer') and p.stat().st_size <= 1024*1024:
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
    path = root/'agentweather-trusted-ca.bundle'
    path.write_bytes(Path(certifi.where()).read_bytes()+b'\n'+b'\n'.join(certs.values()))
    os.chmod(path,0o600)
    ssl.create_default_context(cafile=str(path))
    return str(path)
