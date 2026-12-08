"""The derivation cache: `encoding.canonical` (the digest its gate compares a hit with a fresh derive by) and the
shared store (`derivation_cache.share`, `tools.derivation_store`)."""
import gc

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tensor_engine import derivation_cache, derive_for, manifest
from tensor_engine.encoding import canonical
from tensor_engine.fingerprint import _MEMOS, MemoDict, memo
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


@pytest.fixture
def cached(tmp_path, monkeypatch):
    """The cache on, in a fresh store, every reason stated afresh."""
    monkeypatch.setattr(manifest, "off_reason", lambda: None)
    monkeypatch.setattr(derivation_cache, "_STATED", memo(set()))
    monkeypatch.setenv("TE_DERIVATION_CACHE", str(tmp_path / "store"))
    return tmp_path / "store"


def test_the_cache_turned_off_is_stated(cached, monkeypatch):
    monkeypatch.setenv("TE_DERIVATION_CACHE", "off")
    with pytest.warns(RuntimeWarning, match="off: TE_DERIVATION_CACHE=off"):
        assert derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1] == "off: TE_DERIVATION_CACHE=off"


def test_an_unwritable_store_is_stated_and_the_derivation_returned(cached):
    cached.parent.mkdir(exist_ok=True)
    cached.write_text("a file where the store's directory would be")
    graph = mlp()
    with pytest.warns(RuntimeWarning, match="not stored, the local store is unwritable"):
        result, how = derivation_cache.run(derive_for, graph, OPTIMIZERS["sgd"])
    assert how.startswith("not stored") and result.source is graph


def test_a_corrupt_entry_is_stated_skipped_and_replaced(cached):
    assert derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1] == "stored"
    (entry,) = [p for p in cached.rglob("*") if p.is_file() and p.parent != cached]
    entry.write_bytes(b"damaged")
    with pytest.warns(RuntimeWarning, match="skipped, it is corrupt"):
        how = derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1]
    assert how.startswith("stored; missed: entry ")
    assert derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1] == "hit"


def test_a_signed_entry_moved_to_another_key_is_refused():
    private, public = _keys()
    bucket = _Bucket()
    Shared(bucket, public, private).put("a", b"entry")
    ((name, data),) = bucket.objects.items()
    bucket.objects[name.replace("/a/", "/b/")] = data
    with pytest.raises(InvalidSignature):
        list(Shared(bucket, public, None).entries("b"))


def test_a_per_instance_memo_dies_with_its_owner():
    held = memo(MemoDict())
    key = id(held)
    assert key in _MEMOS
    del held
    gc.collect()
    assert key not in _MEMOS
