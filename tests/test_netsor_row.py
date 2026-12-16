"""The op's Defn term as the certificate's `dt` row term (`defn/netsor_row.py`): the RMSNorm and LayerNorm terms encode
exactly, a term outside the fragment (a sum reduction, a norm over a head dim) is `-`."""
from fractions import Fraction

from tensor_engine.defn.netsor_row import row_term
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
    ops = {op.output.name: op for op in GRAPHS["deep"]().ops if op.kind == "norm"}
    assert {name: row_term(op) == "-" for name, op in ops.items()} == {
        "q_norm": True, "k_norm": True, "ln_attn": False, "ln_mlp": False, "ln_f": False}
