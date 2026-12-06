"""The verified core (`tensor_engine/core.py`): the axioms its soundness proofs rest on, its protocol, its answers
against `exponents` on scales of every form, and the call log's replay."""
from __future__ import annotations

import re
from fractions import Fraction
from itertools import product

import pytest

from tensor_engine import ADAM, core, derive_for, index_maps, rule_memo, solve
from tensor_engine.assumptions import EPS_UPPER_READING, Cause
from tensor_engine.claims.core import Bounds
from tensor_engine.exponents import Mono, mono_max, mono_min
from tests.derivation_grid import GRAPHS
from tests.lean_runner import FORMAL, lake, requires_lean

needs_core = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")
STANDARD = {"propext", "Classical.choice", "Quot.sound"}


@requires_lean
def test_soundness_rests_on_the_standard_axioms_only():
    module = FORMAL / "TensorEngine" / "Proofs" / "Core" / "Axioms.lean"
    done = lake("env", "lean", str(module.relative_to(FORMAL)))
    assert done.returncode == 0, done.stdout + done.stderr
    printed = dict(re.findall(r"'([^']+)' depends on axioms: \[([^\]]*)\]", done.stdout))
    expected = re.findall(r"^#print axioms (\S+)$", module.read_text(encoding="utf-8"), re.M)
    assert sorted(name.rsplit(".", 1)[-1] for name in printed) == sorted(n.rsplit(".", 1)[-1] for n in expected)
    assert all(set(axioms.split(", ")) <= STANDARD for axioms in printed.values()), printed


@requires_lean
def test_the_core_is_built_where_lean_is():
    """Where a toolchain is installed every core test below runs: none skips on a missing build."""
    assert core.available(), "build it: python tools/build_core.py"


def _scales():
    n, L, odd = Mono.of(width=1), Mono.of(depth=1), Mono.of(**{":free x%": Fraction(1, 3), "ä": -2})
    monos = [Mono(), n, L, odd, n * Fraction(1, 2) - L, L * 2 - n]
    return monos + [mono_max([n, L]), mono_min([n, L]), mono_max([mono_min([n, L * 2]), n * Fraction(1, 2)]),
                    mono_max([odd, n - L]), mono_min([mono_max([n, L]), n * 2 - L])]


@needs_core
# ids in plain ASCII: pytest escapes others again at each collection in one process, so `--shard` would not match them
@pytest.mark.parametrize("x, y", list(product(_scales(), repeat=2)),
                         ids=lambda s: str(s).encode("ascii", "replace").decode())
def test_answers_agree_with_exponents(x, y):
    """`le` as `exponents` decides it; a witness ray exactly where it fails, on which x exceeds y; max and sum equal to
    `exponents`' by meaning."""
    assert core.le(x, y) == x.le(y)
    ray = core.witness(x, y)
    assert (ray is None) == x.le(y)
    if ray is not None:
        assert all(rate >= 0 for rate in ray.values()) and x.at(ray) > y.at(ray)
    assert core.scale_max(x, y) == x.max(y) or core.scale_max(x, y).le(x.max(y)) and x.max(y).le(core.scale_max(x, y))
    total = core.scale_add(x, y)
    assert total.le(x + y) and (x + y).le(total)


@needs_core
def test_axis_names_round_trip():
    odd = Mono.of(**{"a b%c\tä": 1})
    assert core.witness(odd, Mono()) == {"a b%c\tä": 1}
    with pytest.raises(core.CoreError):
        core.le(Mono.from_dict({"": 1}), Mono())


@needs_core
def test_malformed_requests_are_refused():
    assert core.request("le 1 0 1 0").startswith("error ")
    assert core.request("le 1 1 2 w 1 1 w 1 1 1 1 0").startswith("error ")      # a repeated axis
    assert core.request("le 1 1 1 w 1 0 1 1 0").startswith("error ")            # a zero denominator
    with pytest.raises(core.CoreError, match="^nope:"):
        core._reply("nope", ((Mono(),),), ((Mono(),),))


@needs_core
def test_count_expressions_outside_the_class_reach_the_core():
    """A spatial pool's extent holds a bool (``ceil_mode``) and a slice its bounds by position: each is an expression
    the core reads (no lower bound proven outside the class), and slices differing only in which bound they set
    differ."""
    seq = ("input", "x", 1)
    pool = ("pool", seq, 2, 2, 0, 1, False)
    assert index_maps._at_least(pool, 1) is False
    assert index_maps._at_least(("mul", True, seq), 1) is True       # a bool constant in the class
    e = index_maps._Encoder()
    starts, stops = e.expr(("slice", seq, seq, None, None)), e.expr(("slice", seq, None, seq, None))
    assert starts != stops and "False" not in e.expr(pool)

@needs_core
def test_replay_reruns_a_log_and_flags_a_tampered_reply(tmp_path, monkeypatch):
    log = tmp_path / "core.log"
    core.clear_cache()                  # every call below reaches the library, so the log holds it
    monkeypatch.setenv("TE_CORE_LOG", str(log))
    scales = _scales()
    for x, y in product(scales[:4], scales[6:8]):
        core.le(x, y)
        core.witness(y, x)
        core.scale_max(x, y)
    monkeypatch.delenv("TE_CORE_LOG")
    assert core.replay(log) == 0
    lines = log.read_text(encoding="utf-8").splitlines()
    request, reply = lines[0].split("\t")
    tampered = reply.replace("true", "false") if "true" in reply else reply.replace("false", "true")
    log.write_text("\n".join([f"{request}\t{tampered}", *lines[1:]]) + "\n", encoding="utf-8")
    assert core.replay(log) == 1


def test_every_core_function_falls_back_conservatively(monkeypatch):
    """Without the core an order is `UNKNOWN`, which no caller can read as proven or refuted (it has no truth value),
    a max or sum is exact, and read operations make no new certainty claims."""
    assert set(core.FALLBACKS) == {
        "le", "witness", "scale_max", "scale_add", "transfer", "join", "_seed", "_at_least", "_combined",
    }
    pairs = list(product(_scales()[4:], repeat=2))
    built = [(core.scale_max(x, y), core.scale_add(x, y)) for x, y in pairs] if core.available() else None
    core.clear_cache()
    monkeypatch.setattr(core, "_LIB", None)
    for x, y in pairs:
        assert core.le(x, y) is core.UNKNOWN and core.witness(x, y) is core.UNKNOWN
        with pytest.raises(TypeError):
            bool(core.le(x, y))
    for (x, y), answers in zip(pairs, built or [None] * len(pairs)):
        fell = core.scale_max(x, y), core.scale_add(x, y)
        assert fell[0].le(x.max(y)) and x.max(y).le(fell[0]) and fell[1].le(x + y) and (x + y).le(fell[1])
        assert answers is None or all(a.le(b) and b.le(a) for a, b in zip(answers, fell))

    im = index_maps
    inputs = [im.Input(im.Map(), 1, im._Bound(1), ())]
    for at in (1, im.EVENTUALLY):
        assert im.transfer(inputs, 1, (), im.ALL, at) == ([im.TOP], ())
        assert im._seed(im._Bound(1), at) == (im.TOP, ())
    assert im.join(im.ALL, im.TOP) == im.TOP
    assert im.join(im.NONE, im.ALL) == im.ALL
    assert im.join(im.ALL, im.NONE) == im.ALL
    assert not im._at_least(1, 1)
    assert im._combined(im.TOP, im.ALL) == im.TOP


def _certain_positions(read, n):
    if read.must is None:
        return set(range(n)) - read.missing
    return {k % n for k in read.must if -n <= k < n}


def _assert_read_overstates(fallback, verified, start):
    assert fallback.may is None or verified.may is not None and verified.may <= fallback.may
    assert not fallback.some or verified.some
    for n in (start, start + 1, start + 4):
        assert _certain_positions(fallback, n) <= _certain_positions(verified, n)
    got, expected = dict(fallback.features), dict(verified.features)
    whole = ((0, 1),)
    for dim in got.keys() | expected.keys():
        assert all(any(a <= lo <= hi <= b for a, b in got.get(dim, whole))
                   for lo, hi in expected.get(dim, whole))


@needs_core
@pytest.mark.parametrize("name", GRAPHS)
def test_without_the_core_reads_only_over_state(name, monkeypatch):
    """The fallback widens possible reads and never adds certain ones, including across branch cuts."""
    graph = GRAPHS[name]()
    for cut in dict.fromkeys((frozenset(), solve._branched(graph))):
        with rule_memo.scope(fresh=True):
            verified = index_maps.reads(graph, cut)
            start = index_maps.certified_from(graph, cut)
        index_maps._ask.cache_clear()
        with monkeypatch.context() as patch, rule_memo.scope(fresh=True):
            patch.setattr(core, "_LIB", None)
            fallback = index_maps.reads(graph, cut)
            assert index_maps.certified_from(graph, cut) == 1
            assert not index_maps.uncertified_builds(graph, cut)
        tensors, edges = verified
        assert tensors.keys() == set(graph.tensors.values())
        assert edges.keys() == {(id(op), i) for op in graph.ops for i in range(len(op.inputs))}
        for got, expected in zip(fallback, verified, strict=True):
            assert got.keys() == expected.keys()
            for key, read in expected.items():
                _assert_read_overstates(got[key], read, start)


@needs_core
def test_a_derivation_without_the_core_only_states_more(monkeypatch):
    """The MLP keeps its init, step and gradient scales, but its gradients through unproven reads are upper bounds that
    eps is sized on short (`EPS_UPPER_READING`)."""
    graph = GRAPHS["mlp2_relu"]()
    with rule_memo.scope(fresh=True):
        verified = derive_for(graph, ADAM)
    core.clear_cache()
    index_maps._ask.cache_clear()
    monkeypatch.setattr(core, "_LIB", None)
    with rule_memo.scope(fresh=True):
        fallback = derive_for(graph, ADAM)
    assert fallback.stated.count(core.UNAVAILABLE) == 1
    assert set(verified.stated) <= set(fallback.stated)
    assert EPS_UPPER_READING.name in {s.name for s in fallback.stated} - {s.name for s in verified.stated}
    assert fallback.factors == verified.factors
    assert fallback.params.keys() == verified.params.keys()
    lost = {"W_in", "b_in", "W_h1", "b_h1", "W_out"}
    for name, p in verified.params.items():
        f = fallback.params[name]
        assert (f.sigma, f.mu, f.grad) == (p.sigma, p.mu, p.grad), name
        assert f.reading.lower is None, name
        if name in lost:
            assert p.reading.bound is Bounds.EXACT and not p.eps_short, name
            assert f.reading.bound is Bounds.UPPER and Cause.UNPLACED in f.reading.causes and f.eps_short, name
        else:
            assert (f.eps_gradient, f.reading, f.eps_short) == (p.eps_gradient, p.reading, p.eps_short), name
