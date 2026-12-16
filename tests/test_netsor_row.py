"""The op's Defn term as the certificate's `dt` row term (`defn/netsor_row.py`): the RMSNorm and LayerNorm terms encode
exactly, a term outside the fragment (a sum reduction, a norm over a head dim) is `-`, and the certificate carries it."""
from fractions import Fraction

from tensor_engine import ADAM, certificate, derive_for
from tensor_engine.defn.netsor_row import row_term
from tensor_engine.model_zoo import models as M
from tests.derivation_grid import GRAPHS


def _norms(name: str, kind: str, gain: bool) -> list:
    return [op for op in GRAPHS[name]().ops
            if op.kind == "norm" and op.attrs["norm_kind"] == kind and (op.param is not None) == gain]


def _floor(op) -> str:
    q = Fraction(op.attrs["eps"])
    return f"k{q.numerator}/{q.denominator}"


def test_rmsnorm_term_encodes_with_and_without_gain():
    (gained, *_), (plain, *_) = _norms("transformer", "rms", True), _norms("hdit", "rms", False)
    assert row_term(gained) == f"mul(mul(x,rsqrt(add(mean(sq(x)),{_floor(gained)}))),p)"
    assert row_term(plain) == f"mul(x,rsqrt(add(mean(sq(x)),{_floor(plain)})))"


def test_layernorm_term_encodes_its_centring_twice():
    (op, *_) = _norms("post_norm", "layer", True)
    centred = "sub(x,mean(x))"
    assert row_term(op) == f"mul(mul({centred},rsqrt(add(mean(sq({centred})),{_floor(op)}))),p)"


def test_terms_outside_the_fragment_are_refused():
    assert {row_term(op) for op in _norms("hdit", "l2", False)} == {"-"}
    heads = [op for op in GRAPHS["deep"]().ops if op.kind == "norm" and row_term(op) == "-"]
    assert heads, "the head-dim norms sit outside the fragment (their width label is not the grown one)"


def test_certificate_carries_each_ops_row_term():
    graph = M.transformer()
    _, (emitted,) = certificate.emit(lambda: derive_for(graph, ADAM))
    lines = [line for line in emitted.text.split("\n") if line.startswith("op ")]
    assert [line.split(" dt=")[1].split(" ")[0] for line in lines] == [row_term(op) for op in graph.ops]
