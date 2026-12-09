#!/usr/bin/env python3
"""Create certificates for accessing SHARP over HTTPS on a private LAN."""

import argparse
import ipaddress
import os
import secrets
import subprocess
import tempfile
from pathlib import Path


def openssl(*args):
    subprocess.run(["openssl", *map(str, args)], check=True, capture_output=True, text=True)


def prepare_certificates(directory, address):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    root_key = directory / "sharp-lan-ca.key"
    root_cert = directory / "sharp-lan-ca.crt"
    server_dir = directory / "server"
    if root_key.exists() != root_cert.exists():
        raise ValueError("The local CA is incomplete. Restore both CA files or use a new --directory.")
    if root_key.exists():
        root_key.chmod(0o600)

    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        staging = Path(temporary)
        if not root_key.exists():
            key = staging / root_key.name
            cert = staging / root_cert.name
            openssl(
                "req", "-x509", "-newkey", "rsa:3072", "-nodes", "-sha256",
                "-days", "1825", "-subj", "/CN=SHARP Local Capture CA", "-keyout", key, "-out", cert,
                "-addext", "basicConstraints=critical,CA:TRUE,pathlen:0",
                "-addext", "keyUsage=critical,keyCertSign,cRLSign",
            )
            key.chmod(0o600)
            key.replace(root_key)
            cert.replace(root_cert)

        key = staging / "server.key"
        cert = staging / "server.crt"
        csr = staging / "server.csr"
        extensions = staging / "extensions.cnf"
        ips = dict.fromkeys(("127.0.0.1", "::1", str(address)))
        san = ",".join(["DNS:localhost", *(f"IP:{ip}" for ip in ips)])
        extensions.write_text(
            "basicConstraints=critical,CA:FALSE\n"
            "keyUsage=critical,digitalSignature,keyEncipherment\n"
            "extendedKeyUsage=serverAuth\n"
            f"subjectAltName={san}\n"
        )
        openssl("req", "-new", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=localhost",
                "-keyout", key, "-out", csr)
        openssl("x509", "-req", "-in", csr, "-CA", root_cert, "-CAkey", root_key,
                "-set_serial", "0x" + secrets.token_hex(16), "-days", "365", "-sha256",
                "-extfile", extensions, "-out", cert)
        openssl("verify", "-CAfile", root_cert, "-purpose", "sslserver", "-verify_ip", address, cert)
        server_dir.mkdir(mode=0o700, exist_ok=True)
        key.chmod(0o600)
        key.replace(server_dir / key.name)
        cert.replace(server_dir / cert.name)
    return root_cert, server_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address", type=ipaddress.ip_address, help="Ubuntu host IP as seen by the capture device")
    parser.add_argument("--directory", type=Path, default=Path.home() / "sharp-lan-https")
    args = parser.parse_args()
    if getattr(args.address, "scope_id", None):
        parser.error("Use an address without an IPv6 interface suffix.")
    directory = args.directory.expanduser().resolve()
    previous_umask = os.umask(0o077)
    try:
        ca, server = prepare_certificates(directory, args.address)
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"OpenSSL failed: {exc.stderr.strip()}\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        os.umask(previous_umask)

    host = f"[{args.address}]" if args.address.version == 6 else str(args.address)
    print(f"Trust this CA certificate on the capture device: {ca}")
    print(f"Mount this read-only directory in the Docker container: {server}")
    print(f"Open https://{host}:8080/live after enabling HTTPS.")


if __name__ == "__main__":
    main()
