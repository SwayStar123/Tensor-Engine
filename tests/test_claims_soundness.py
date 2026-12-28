"""The closed forms of `formal/TensorEngine/Soundness/Statement.lean` (`order`, `xstarQ`, `gradExpQ`), as Lean prints
them, against the engine's derivation of `model_zoo.models.mlp(k, act, biases=False)` and `solve._objective_order`
(over the zero-initialised parameters the derivation reports). `gradExpQ` is the gradient exponent the SGD lr reads
(`grad_peak`), the Adam ε reads (`grad`) and the step-1 gradient has (`onset.orders`). Layer 0 is W_in, 1 .. k-1 the
hidden weights W_h1 .., k is W_out."""
from fractions import Fraction

import pytest

import tensor_engine as te
from tensor_engine.exponents import Mono
from tensor_engine.onset import orders
from tensor_engine.model_zoo.models import mlp
from tensor_engine.solve import _objective_order
from tests.lean_runner import failure, lean_file, requires_lean

pytestmark = requires_lean

DEPTHS = (1, 2, 8)     # no hidden-to-hidden weight, one layer of them, many
LEAN_PROGRAM = """import TensorEngine.Soundness.Statement
open TensorEngine.Soundness

def kindName : Kind → String
  | .sigma => "sigma"
  | .mu => "mu"

#eval do
  for k in DEPTHS do
    IO.println s!"order {k} {(order k).map fun (c : Coord k) => s!"{c.1.val}:{kindName c.2}"}"
    IO.println s!"xstar {k} {(order k).map fun (c : Coord k) => xstarQ k c}"
    IO.println s!"grad {k} {(List.finRange (k + 1)).map fun (l : Fin (k + 1)) => gradExpQ k l}"
"""


def _names(k: int) -> list[str]:
    return ["W_in", *(f"W_h{i}" for i in range(1, k)), "W_out"]


@pytest.fixture(scope="module")
def printed(tmp_path_factory) -> dict[tuple[str, int], list[str]]:
    """Lean's output per (quantity, k): the entries of the printed list."""
    path = tmp_path_factory.mktemp("lean") / "Statement.lean"
    path.write_text(LEAN_PROGRAM.replace("DEPTHS", str(list(DEPTHS))), encoding="utf-8")
    proc = lean_file(path)
    assert proc.returncode == 0 and "error" not in proc.stdout, failure(proc)
    out = {}
    for line in proc.stdout.splitlines():
        name, k, items = line.split(" ", 2)
        out[name, int(k)] = items.strip("[]").split(", ")
    return out


@pytest.mark.parametrize("opt", [te.SGD, te.ADAM], ids=["sgd", "adam"])
@pytest.mark.parametrize("act", ["tanh", "identity", "softplus", "sigmoid"])
@pytest.mark.parametrize("k", DEPTHS)
def test_closed_forms_are_the_engines(printed, k, act, opt):
    d = te.derive_for(mlp(k, act, biases=False), opt)
    names = _names(k)
    exponent = lambda m: Mono.of(width=Fraction(m))        # noqa: E731  (exact: the monomial has no other axis)
    lean_order = [(names[int(c.split(":")[0])], c.split(":")[1]) for c in printed["order", k]]
    zero = {name for name, r in d.params.items() if r.sigma is None}
    assert not zero
    engine_order = _objective_order(d.graph, zero, d.streams)
    assert lean_order == [(v.owner, v.kind) for v in engine_order]
    for (name, kind), x in zip(lean_order, printed["xstar", k], strict=True):
        scale = getattr(d.scales[name], kind)
        assert scale == exponent(x), (name, kind, x, scale)
    for name, g in zip(names, printed["grad", k], strict=True):
        r = d.params[name]
        assert r.grad == opt.step_gradient(r) == orders(d, opt).at("grad", name, 1) == exponent(g), (name, g, r)
        assert (r.grad_peak is None) == (opt is te.ADAM), (name, r.grad_peak)
