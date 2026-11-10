"""Adversarial cases for `noncancellation`'s certificates, each executed through `GraphModel`: a graph passing the guard
whose co-leading contributions cancel (xfail until the guard is narrowed), and per kind a graph just outside it whose
contributions cancel, on which `attained part not cancelled` stays stated."""
from fractions import Fraction as F

import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Assumptions, Graph, Propagation, derive_for
from tensor_engine.exponents import Mono
from tensor_engine.parameterization import parameterize
from tensor_engine.solve import gradient_attainment
from tensor_engine.torch_model import GraphModel, Shape

INIT = Assumptions(gradient_scale="init", propagation=Propagation(default=None))
UNCANCELLED = "attained part not cancelled"
SEEDS = range(4)


def h_statement(d) -> bool:
    """Whether `attained part not cancelled` names h's gradient."""
    return any(s.name == UNCANCELLED and "h's gradient" in s.statement for s in d.stated)


def conditioned_stack(variant: str = "random") -> Graph:
    """h = W x (outside a depth-L stream) read by W_cond in every block (its writes scaled L^-1), and by two readouts
    y_b, y_c sharing one weight. Engine at init: y_b's and y_c's contributions n^-1/2, W_cond's L^-1/2 n^-1/2
    (co-leading: equal along width). ``variant``: W_cond "random" or "zero" init."""
    g = Graph()
    d, out = g.dim("d", width=1), g.dim("out")
    x = g.input("x", g.dim("in"), encoding="dense")
    h = g.linear(x, d, "h")
    s = g.stream(g.linear(x, d, "embed"), "stream", depth=Mono.of(depth=1))
    s = g.residual(s, g.linear(h, d, "W_cond", zero_init=variant == "zero"), "res", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.norm(s, "ln_f", gain=False), out, "head"))
    for side in "bc":
        g.loss(g.linear(h, out, f"y_{side}", shared="y_b" if side == "c" else None))
    return g


def stack_energies(g: Graph, d, optimizer, depth: int) -> tuple[float, float]:
    """Summed over seeds at init, depth ratio ``depth``: (|h's gradient|^2, sum of the largest contribution's |.|^2),
    the loss seeding y_c with y_b's seed negated (y_b's and y_c's contributions cancel exactly)."""
    rules, whole, largest = parameterize(d, optimizer), 0.0, 0.0
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = GraphModel(g, d, rules, Shape({"in": 6, "d": 8, "out": 3}, {"width": 1, "depth": depth}, {"stream": 2}))
        (head, y_b, y_c), recorded = model(None, record=True, retain_grad=True, inputs={"x": torch.randn(4, 8, 6)})
        s = torch.randn_like(y_b)
        ((head * torch.randn_like(head)).sum() + (y_b * s).sum() - (y_c * s).sum()).backward(retain_graph=True)
        h = recorded["h"][0]
        total = h.grad.clone()         # before the per-reader passes, whose retained gradients add to it
        cond = sum(torch.autograd.grad(t, h, t.grad, retain_graph=True)[0] for t in recorded["W_cond"])
        b, c = (torch.autograd.grad(recorded[n][0], h, recorded[n][0].grad, retain_graph=True)[0]
                for n in ("y_b", "y_c"))
        assert torch.allclose(cond + b + c, total, atol=1e-5) and torch.equal(b + c, torch.zeros_like(b))
        whole += float(total.square().sum())
        largest += max(float(p.square().sum()) for p in (cond, b, c))
    return whole, largest


def depth_decay(g: Graph, d, optimizer) -> float:
    """||sum||^2 / max ||contribution||^2 at depth ratio 64 over that at 1."""
    (w1, m1), (w64, m64) = (stack_energies(g, d, optimizer, depth) for depth in (1, 64))
    return (w64 / m64) / (w1 / m1)


@pytest.mark.parametrize("optimizer", [ADAM, SGD, MUON], ids=["adam", "sgd", "muon"])
def test_an_innovation_below_the_peak_on_some_ray_does_not_floor_the_sum(optimizer):
    """The innovation lemma floors the sum at the certified contribution's size, here L^-1/2 below the peak: where the
    peak's readers cancel, h's gradient is W_cond's alone. Executed, ||sum||^2 / max ||contribution||^2 falls ~ 1/L, so
    a certificate must not stand: none does, and h's statement stays."""
    d = derive_for(conditioned_stack(), optimizer, INIT)
    assert ("grad", "h") not in d.noncancelled
    assert h_statement(d)


def test_the_conditioned_stack_cancels_executed():
    """The counterexample's measurement alone: the peak's readers cancel, and the sum falls below the largest
    contribution as depth grows."""
    g = conditioned_stack()
    d = derive_for(g, ADAM, INIT)
    assert depth_decay(g, d, ADAM) < 0.25


def test_innovation_control_a_zero_writer_stays_stated():
    """Just outside the innovation guard (W_cond zero at init, no random draw): no certificate, h's statement stays;
    executed, y_b's and y_c's contributions cancel and W_cond's is 0: h's gradient vanishes."""
    g = conditioned_stack("zero")
    d = derive_for(g, ADAM, INIT)
    assert d.noncancelled == {} and h_statement(d)
    assert ("grad", "h") in gradient_attainment(d)[1]
    whole, largest = stack_energies(g, d, ADAM, 64)
    assert largest > 0 and whole == 0


def same_slices() -> Graph:
    """h = W x read by two selects of the same half [0, 1/2), each through one shared readout."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("fused", width=1), "h")
    half, out = g.dim("half", width=1), g.dim("out")
    for side in "ab":
        part = g.slice(h, (half,), f"part_{side}", select={0: (F(0), F(1, 2))})
        g.loss(g.linear(part, out, f"y_{side}", shared="y_a" if side == "b" else None))
    return g


@pytest.mark.parametrize("width", [1, 4])
def test_support_control_one_region_read_twice_stays_stated(width):
    """Just outside the disjoint-support guard (both reads on one half): no certificate, h's statement stays;
    executed with opposite loss seeds, the two contributions cancel exactly."""
    g = same_slices()
    d = derive_for(g, ADAM)
    assert d.noncancelled == {} and h_statement(d)
    torch.manual_seed(width)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape({"in": 6, "fused": 8, "half": 4, "out": 3},
                                                          {"width": width}, {}))
    (y_a, y_b), recorded = model(None, record=True, retain_grad=True, inputs={"x": torch.randn(2, 5, 6)})
    s = torch.randn_like(y_a)
    ((y_a * s).sum() - (y_b * s).sum()).backward(retain_graph=True)
    h = recorded["h"][0]
    total = h.grad.clone()
    a, b = (torch.autograd.grad(recorded[n][0], h, recorded[n][0].grad, retain_graph=True)[0]
            for n in ("part_a", "part_b"))
    assert bool(a.ne(0).any()) and torch.equal(a + b, total) and not bool(total.any())


def worst_seed_ratio(shared: bool, width: int) -> float:
    """Over every loss seed at once (h's gradient is linear in the readouts' seeds): the least
    ||sum||^2 / sum_i ||contribution_i||^2, a generalized eigenvalue, executed on `two_readers` at init."""
    from tests.test_noncancellation import two_readers
    g = two_readers(shared=shared)
    d = derive_for(g, ADAM, INIT)
    torch.manual_seed(0)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape({"in": 6, "hidden": 8, "mid": 8, "out": 3},
                                                          {"width": width}, {})).double()
    outs, recorded = model(None, record=True, retain_grad=True, inputs={"x": torch.randn(1, 2, 6, dtype=torch.double)})
    flat, h = torch.cat([o.reshape(-1) for o in outs]), recorded["h"][0]
    columns = {side: [] for side in "ab"}
    for j in range(flat.numel()):
        ys = [recorded[f"W_{side}"][0] for side in "ab"]
        grads = torch.autograd.grad(flat[j], ys, retain_graph=True)
        for side, y, gy in zip("ab", ys, grads):
            columns[side].append(torch.autograd.grad(y, h, gy, retain_graph=True)[0].reshape(-1))
    a, b = (torch.stack(columns[side]).T for side in "ab")
    whole, parts = (a + b).T @ (a + b), a.T @ a + b.T @ b
    inverse = torch.linalg.inv(torch.linalg.cholesky(parts))
    return float(torch.linalg.eigvalsh(inverse @ whole @ inverse.T)[0])


def test_no_loss_seed_cancels_the_certified_innovation():
    """Adversarial seeds (any loss, e.g. one reusing the forward outputs): at the certified site the worst seed's
    energy ratio stays bounded away from 0 and rises with width; one shared W (the control, uncertified) reaches 0."""
    certified = [worst_seed_ratio(False, w) for w in (4, 16)]
    assert 0.5 < certified[0] < certified[1]
    assert worst_seed_ratio(True, 16) < 1e-9
