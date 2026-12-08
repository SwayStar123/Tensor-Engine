"""The suite's shared derivation-cache store (`tensor_engine.derivation_cache.share`): entries in R2 under
``derivations/<key>/<entry digest>``, each signed with Ed25519. Only CI writes (it holds the private key,
``TE_DERIVATION_SIGNING_KEY``: a PEM file's path); readers verify every entry against `PUBLIC_KEY`, and an entry whose
signature fails raises. Users' lookups stay local: a process reads this store only when it calls `install` (the
suite's conftest does).

    python -m tools.derivation_store keygen <private key path>    # writes the key, then `PUBLIC_KEY`"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
import sys
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tensor_engine import derivation_cache
from tools import lean_cache

PUBLIC_KEY = Path(__file__).with_name("derivation_store.pub")
PREFIX = "derivations"
SIGNATURE = 64      # bytes of an Ed25519 signature, appended to the entry


class Shared:
    """The R2 store: read with any R2 credentials, written only with the signing key."""

    def __init__(self, bucket, public: bytes, signer: bytes | None):
        self.bucket = bucket
        self.public = serialization.load_pem_public_key(public)
        self.signer = None if signer is None else serialization.load_pem_private_key(signer, None)

    @classmethod
    def configured(cls) -> "Shared":
        """The bucket of the ``R2_*`` variables, `PUBLIC_KEY`, and the signing key where CI provides it."""
        path = os.environ.get("TE_DERIVATION_SIGNING_KEY")
        return cls(lean_cache.Store(), PUBLIC_KEY.read_bytes(), Path(path).read_bytes() if path else None)

    def entries(self, key: str) -> list[tuple[str, bytes]]:
        """Each entry's (name, signed bytes); a name deleted since the listing is left out."""
        with _reached():
            blobs = [(name, self.bucket.get(name)) for name, *_ in self.bucket.list(f"{PREFIX}/{key}/")]
        return [(name, blob.data) for name, blob in blobs if blob is not None]

    def verify(self, key: str, name: str, raw: bytes) -> bytes:
        """The entry's bytes, signed with the key and named by their digest; ValueError otherwise."""
        data, signature = raw[:-SIGNATURE], raw[-SIGNATURE:]
        try:
            self.public.verify(signature, key.encode() + data)
        except InvalidSignature:
            raise ValueError(f"shared derivation entry {name}: not signed for {key}") from None
        if hashlib.sha256(data).hexdigest() != name.rsplit("/", 1)[1]:
            raise ValueError(f"shared derivation entry {name}: content is not its name")
        return data

    def put(self, key: str, data: bytes) -> None:
        if self.signer is not None:
            with _reached():
                self.bucket.put(f"{PREFIX}/{key}/{hashlib.sha256(data).hexdigest()}",
                                data + self.signer.sign(key.encode() + data))


@contextlib.contextmanager
def _reached():
    """A bucket error as the `OSError` the cache states (`derivation_cache.share`)."""
    try:
        yield
    except lean_cache.CacheError as error:
        raise OSError(f"shared derivation store: {error}") from error


def install() -> str:
    """Share this store with the derivation cache where it can be read; what was done, for the run's header."""
    if not PUBLIC_KEY.exists():
        return f"off: no {PUBLIC_KEY.name} (python -m tools.derivation_store keygen)"
    try:
        shared = Shared.configured()
    except lean_cache.CacheError as error:
        return f"off: {error}"
    derivation_cache.share(shared)
    return "read and written (signing key set)" if shared.signer is not None else "read"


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
