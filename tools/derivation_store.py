"""The suite's shared derivation-cache store (`tensor_engine.derivation_cache.share`): entries in R2 under
``derivations/<key>/<entry digest>``, each signed with Ed25519. Only CI writes (it holds the private key,
``TE_DERIVATION_SIGNING_KEY``: a PEM file's path); readers verify every entry against `PUBLIC_KEY`, and an entry whose
signature fails raises. Users' lookups stay local: a process reads this store only when its owner installs it.

    python -m tools.derivation_store keygen <private key path>    # writes the key, then `PUBLIC_KEY`"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tools import lean_cache

PUBLIC_KEY = Path(__file__).with_name("derivation_store.pub")
PREFIX = "derivations"
SIGNATURE = 64      # bytes of an Ed25519 signature, appended to the entry


class Shared:
    """The R2 store: read with any R2 credentials, written only with the signing key."""

    def __init__(self):
        self.bucket = lean_cache.Store()
        self.public = serialization.load_pem_public_key(PUBLIC_KEY.read_bytes())
        path = os.environ.get("TE_DERIVATION_SIGNING_KEY")
        self.signer = None if not path else serialization.load_pem_private_key(Path(path).read_bytes(), None)

    def entries(self, key: str):
        for name, *_ in self.bucket.list(f"{PREFIX}/{key}/"):
            blob = self.bucket.get(name)
            data, signature = blob.data[:-SIGNATURE], blob.data[-SIGNATURE:]
            self.public.verify(signature, data)     # raises InvalidSignature
            if hashlib.sha256(data).hexdigest() != name.rsplit("/", 1)[1]:
                raise RuntimeError(f"shared derivation entry {name}: content is not its name")
            yield data

    def put(self, key: str, data: bytes) -> None:
        if self.signer is not None:
            self.bucket.put(f"{PREFIX}/{key}/{hashlib.sha256(data).hexdigest()}", data + self.signer.sign(data))


def keygen(path: Path) -> None:
    key = Ed25519PrivateKey.generate()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()))
    PUBLIC_KEY.write_bytes(key.public_key().public_bytes(serialization.Encoding.PEM,
                                                         serialization.PublicFormat.SubjectPublicKeyInfo))


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["keygen"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    keygen(args.path)
    print(f"wrote {args.path} (keep it secret: CI's TE_DERIVATION_SIGNING_KEY) and {PUBLIC_KEY} (commit it)")


if __name__ == "__main__":
    main(sys.argv[1:])
