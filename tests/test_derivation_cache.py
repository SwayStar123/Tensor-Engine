"""The derivation cache: `encoding.canonical` (the digest its gate compares a hit with a fresh derive by) and the
shared store (`derivation_cache.share`, `tools.derivation_store`)."""
import gc
import inspect
import io
import shutil
import sys
import textwrap
import threading
from types import CodeType

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tensor_engine import derivation_cache, derive, derive_for, exponents, manifest, solve
from tensor_engine.claims.core import claim_reads, claims_computed, claims_used, regimes_read
from tensor_engine.encoding import canonical
from tensor_engine.fingerprint import _MEMOS, Fingerprint, MemoDict, memo
from tensor_engine.model_zoo.models import mlp
from tensor_engine.provenance import Parity
from tests.derivation_grid import GRAPHS, OPTIMIZERS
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


def _verified(shared, key):
    return [shared.verify(key, name, raw) for name, raw in shared.entries(key)]


def test_a_shared_entry_is_read_only_signed_and_written_only_by_the_signer():
    private, public = _keys()
    bucket = _Bucket()
    Shared(bucket, public, None).put("k", b"entry")
    assert not bucket.objects
    Shared(bucket, public, private).put("k", b"entry")
    assert _verified(Shared(bucket, public, None), "k") == [b"entry"]
    (name,) = bucket.objects
    bucket.objects[name] = b"forged" + bucket.objects[name][len(b"entry"):]
    with pytest.raises(ValueError, match="not signed"):
        _verified(Shared(bucket, public, None), "k")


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


def _eps(d) -> dict:
    return {name: r.eps_gradient for name, r in d.params.items()}


@pytest.mark.parametrize("graph", ["mlp2_relu", "attn_plain"])
def test_derive_sizes_the_eps_for_its_optimizer_uncached(graph, monkeypatch):
    """`derive` with an optimizer is the bare derivation with its eps sized for it (`solve.eps_sized_for`)."""
    monkeypatch.setenv("TE_DERIVATION_CACHE", "off")
    expected = _eps(solve.eps_sized_for(derive(GRAPHS[graph]()), OPTIMIZERS["adam"]))
    sized = derive(GRAPHS[graph](), optimizer=OPTIMIZERS["adam"])
    assert expected != _eps(derive(GRAPHS[graph]())) and sized.eps_sized == OPTIMIZERS["adam"]
    assert _eps(sized) == expected


@pytest.mark.parametrize("graph", ["mlp2_relu", "attn_plain"])
def test_derive_sizes_the_eps_for_its_optimizer_stored_and_on_a_hit(graph, cached):
    expected = _eps(solve.eps_sized_for(derive(GRAPHS[graph]()), OPTIMIZERS["adam"]))
    found = [derivation_cache.run(derive, GRAPHS[graph](), optimizer=OPTIMIZERS["adam"]) for _ in range(2)]
    assert [how for _, how in found] == ["stored", "hit"]
    assert all(d.eps_sized == OPTIMIZERS["adam"] and _eps(d) == expected for d, _ in found)


def test_an_entry_stored_by_a_warm_process_records_the_callees_its_memos_spared(cached, monkeypatch):
    """Warm the memos, store, then edit a callee only a memo reached without moving a line: the entry must miss."""
    monkeypatch.setenv("TE_DERIVATION_CACHE", "off")
    for optimizer in ("sgd", "adam", "muon", "hyperp"):
        derive_for(mlp(), OPTIMIZERS[optimizer])
    monkeypatch.setenv("TE_DERIVATION_CACHE", str(cached))
    assert derivation_cache.run(derive_for, mlp(), OPTIMIZERS["muon"])[1] == "stored"
    key = Fingerprint().add(derivation_cache.keyed(derive_for, mlp(), OPTIMIZERS["muon"])).digest().hex()
    ((_, data),) = derivation_cache.Store(str(cached)).entries(key)
    recorded = derivation_cache.unpack(data)[0]["manifest"]
    assert "tensor_engine.exponents:_normal_form" not in recorded["code"]       # the warm derive did not run it
    function = inspect.unwrap(exponents._normal_form)      # under `_metered`'s lru cache
    lines, first = inspect.getsourcelines(function)
    source = "\n" * (first - 1) + textwrap.dedent("".join(lines)).replace("reduced = []", "reduced = None", 1)
    edited = next(c for c in compile(source, function.__code__.co_filename, "exec").co_consts if type(c) is CodeType)
    monkeypatch.setattr(function, "__code__", edited)
    assert manifest.stale(recorded) == "name tensor_engine.exponents._normal_form: changed"


def test_a_corrupt_entry_is_stated_removed_and_replaced(cached):
    assert derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1] == "stored"
    entries = lambda: [p for p in cached.rglob("*") if p.is_file() and p.parent != cached]
    (entry,) = entries()
    entry.write_bytes(b"damaged")
    with pytest.warns(RuntimeWarning, match="skipped, it is corrupt"):
        how = derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1]
    assert how.startswith("stored; missed: entry ") and [p.read_bytes() for p in entries()] != [b"damaged"]
    assert derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1] == "hit"


def test_a_signed_entry_moved_to_another_key_is_refused():
    private, public = _keys()
    bucket = _Bucket()
    Shared(bucket, public, private).put("a", b"entry")
    ((name, data),) = bucket.objects.items()
    bucket.objects[name.replace("/a/", "/b/")] = data
    with pytest.raises(ValueError, match="not signed for b"):
        _verified(Shared(bucket, public, None), "b")


def test_a_forged_shared_entry_is_stated_and_skipped(cached):
    private, public = _keys()
    bucket = _Bucket()
    try:
        derivation_cache.share(Shared(bucket, public, private))
        assert derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1] == "stored"
        (name,) = bucket.objects
        bucket.objects[name] = bucket.objects[name][:-1] + bytes([bucket.objects[name][-1] ^ 1])
        shutil.rmtree(cached)
        derivation_cache.share(Shared(bucket, public, None))
        with pytest.warns(RuntimeWarning, match="skipped, it is corrupt: shared derivation entry"):
            how = derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1]
        assert how.startswith("stored; missed: entry derivations/")
    finally:
        derivation_cache.share(None)


def test_a_derive_while_another_thread_records_runs_uncached_and_stated(cached):
    held, release = threading.Event(), threading.Event()

    def hold():
        with derivation_cache._LOCK:
            held.set()
            release.wait()
    holder = threading.Thread(target=hold)
    holder.start()
    held.wait()
    try:
        with pytest.warns(RuntimeWarning, match="another thread"):
            assert derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1].startswith("not cached")
    finally:
        release.set()
        holder.join()


def test_a_per_instance_memo_dies_with_its_owner():
    held = memo(MemoDict())
    key = id(held)
    assert key in _MEMOS
    del held
    gc.collect()
    assert key not in _MEMOS


def test_an_engine_context_variable_without_content_is_stated_uncached(cached):
    token = exponents._MESSAGE.set(io.BytesIO())
    try:
        with pytest.warns(RuntimeWarning, match="the inputs have no content"):
            how = derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1]
    finally:
        exponents._MESSAGE.reset(token)
    assert how.startswith("not cached")


@pytest.mark.parametrize("log", [claims_computed, claims_used, claim_reads, lambda: regimes_read(None)],
                         ids=["claims_computed", "claims_used", "claim_reads", "regimes_read"])
def test_a_replayed_log_is_written_on_a_hit_as_on_a_fresh_derive(cached, log):
    """Each log declared `fingerprint.replayed`, enclosing a derive: a hit writes it as the stored derive did."""
    logs = []
    for _ in range(2):
        with log() as written:
            how = derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1]
        logs.append((how, canonical(written)))
    assert [how for how, _ in logs] == ["stored", "hit"] and logs[0][1] == logs[1][1]


def test_a_derive_writing_into_a_log_not_declared_replayed_is_derived_and_not_stored(cached):
    with pytest.warns(RuntimeWarning, match="wrote into tensor_engine.solve._solve_log"), solve.solve_log() as log:
        how = derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1]
    assert how.startswith("not stored") and log.solves and not list(cached.rglob("*/*"))


def test_a_watched_derive_runs_uncached(cached):
    before = sys.getprofile()
    sys.setprofile(lambda *_: None)
    try:
        with pytest.warns(RuntimeWarning, match="a profile function watches the derive"):
            how = derivation_cache.run(derive_for, mlp(), OPTIMIZERS["sgd"])[1]
    finally:
        sys.setprofile(before)
    assert how.startswith("not cached") and not cached.exists()
