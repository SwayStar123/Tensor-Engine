"""The derivation cache: `encoding.canonical` (the digest its gate compares a hit with a fresh derive by) and the
shared store (`derivation_cache.share`, `tools.derivation_store`)."""
import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tensor_engine import derivation_cache, derive_for, manifest
from tensor_engine.encoding import canonical
from tensor_engine.model_zoo.models import mlp
from tensor_engine.provenance import Parity
from tests.derivation_grid import OPTIMIZERS
from tools.derivation_store import Shared
from tools.lean_cache import Blob


def test_equal_immutables_digest_alike_shared_or_not():
    shared = (1, (2, 3))
    assert canonical([shared, shared]) == canonical([(1, (2, 3)), (1, (2, 3))])


def test_a_mutable_alias_is_part_of_the_value():
    held = [5]
    assert canonical([held, held]) != canonical([held, [5]])
    assert canonical([(held,), (held,)]) == canonical([(held,)] * 2)


def test_contents_count():
    assert canonical({"x": 1}) != canonical({"x": 2})


def test_a_parity_reduces_to_its_entries_sorted_whatever_the_registry_order():
    Parity.of({"canonical_test_b": -1})     # registered first: bit order b, a
    both = Parity.of({"canonical_test_a": 0, "canonical_test_b": -1})
    assert list(both) == ["canonical_test_b", "canonical_test_a"]
    assert list(both.__reduce__()[1][0]) == ["canonical_test_a", "canonical_test_b"]


class _Bucket:
    """An in-memory stand-in for `tools.lean_cache.Store`."""

    def __init__(self):
        self.objects = {}

    def list(self, prefix):
        return [(name, None, len(data), None) for name, data in sorted(self.objects.items()) if name.startswith(prefix)]

    def get(self, name):
        return Blob(self.objects[name], "") if name in self.objects else None

    def put(self, name, data):
        self.objects[name] = data


def _keys():
    key = Ed25519PrivateKey.generate()
    private = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption())
    public = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    return private, public


def test_a_shared_hit_is_copied_locally_and_derives_alike(tmp_path, monkeypatch):
    private, public = _keys()
    bucket = _Bucket()
    monkeypatch.setattr(manifest, "off_reason", lambda: None)
    try:
        derivation_cache.share(Shared(bucket, public, private))
        monkeypatch.setenv("TE_DERIVATION_CACHE", str(tmp_path / "ci"))
        graph = mlp()
        fresh, how = derivation_cache.run(derive_for, graph, OPTIMIZERS["sgd"])
        assert how == "stored" and len(bucket.objects) == 1
        derivation_cache.share(Shared(bucket, public, None))
        monkeypatch.setenv("TE_DERIVATION_CACHE", str(tmp_path / "user"))
        again = mlp()
        hit, how = derivation_cache.run(derive_for, again, OPTIMIZERS["sgd"])
        assert how == "shared hit" and canonical(again, hit) == canonical(graph, fresh)
        assert derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1] == "hit"
    finally:
        derivation_cache.share(None)


def test_a_shared_entry_is_read_only_signed_and_written_only_by_the_signer():
    private, public = _keys()
    bucket = _Bucket()
    Shared(bucket, public, None).put("k", b"entry")
    assert not bucket.objects
    Shared(bucket, public, private).put("k", b"entry")
    assert list(Shared(bucket, public, None).entries("k")) == [b"entry"]
    (name,) = bucket.objects
    bucket.objects[name] = b"forged" + bucket.objects[name][len(b"entry"):]
    with pytest.raises(InvalidSignature):
        list(Shared(bucket, public, None).entries("k"))
