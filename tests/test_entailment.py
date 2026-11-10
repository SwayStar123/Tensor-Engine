"""Proved entailment between stated assumptions (`Stated.entails`, `Stated.deduplicates`, `calculus.reduced`): admitted
only with a claim proving the pair, applied per parameter at matching phases, reported deduplicated, and refused where
the parent does not imply the child (executed counterexamples through the shipped ops)."""
import math
import sys
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAM, MUON, derive_for
from tensor_engine import calculus
from tensor_engine.assumptions import (ATTAINED_STEP_MAGNITUDE, BALANCED_EXPOSURE, NORMALISATION_FLOOR,
                                       ROUTED_SELECTION, GradientScale, Stated)
from tensor_engine.calculus import FLAT_SPECTRUM, ORTHOGONAL_INPUT_CAPTURE, Orthogonal, deduplicated, reduced
from tensor_engine.claims import CLAIMS, NEWTON_SCHULZ_BAND
from tensor_engine.model_zoo.models import mlp
from tensor_engine.newton_schulz import NEWTON_SCHULZ_EPS, orthogonal_saturated_branch, orthogonalise
from tensor_engine.primitives.route import moe_block
from tensor_engine.torch_ops import route
from tensor_engine.torch_optim import EngineOptimizer
from tools import assumption_reach as reach

INIT = frozenset({GradientScale.INIT})
FLOOR_CLAIM = "attained_damping_floor"


def _shipped_stated() -> set:
    import tensor_engine  # noqa: F401  (every module the engine imports)
    return {v for name, module in list(sys.modules.items()) if name.startswith("tensor_engine")
            for v in vars(module).values() if isinstance(v, Stated)} | {orthogonal_saturated_branch()}


def test_every_entailment_is_a_claim_declaring_the_pair_and_back():
    """No prose entailment: each `Stated.entails` pair names a claim declaring it, and each claim's pair is one."""
    stated = _shipped_stated()
    declared = {(parent.name, child.name, claim) for parent in stated for child, claim in parent.entails}
    for parent in stated:
        parent._validate_evidence()
    claimed = {(p, c, claim.name) for claim in CLAIMS.values() for p, c in claim.entails}
    assert declared == claimed == {(ATTAINED_STEP_MAGNITUDE.name, NORMALISATION_FLOOR.name, FLOOR_CLAIM)}


def test_an_entailment_without_a_declaring_claim_is_refused():
    child = Stated("child", "c")
    for claim in ("no_such_claim", next(iter(CLAIMS))):
        with pytest.raises(ValueError, match="not a registered claim declaring"):
            Stated("parent", "p", entails=((child, claim),)).deduplicates(child)


def test_the_rule_drops_a_child_only_beside_its_parent():
    assert reduced((ATTAINED_STEP_MAGNITUDE, NORMALISATION_FLOOR)) == (ATTAINED_STEP_MAGNITUDE,)
    assert deduplicated((NORMALISATION_FLOOR, ATTAINED_STEP_MAGNITUDE)) == (
        (NORMALISATION_FLOOR, ATTAINED_STEP_MAGNITUDE),)
    assert reduced((ORTHOGONAL_INPUT_CAPTURE, NORMALISATION_FLOOR)) == (ORTHOGONAL_INPUT_CAPTURE, NORMALISATION_FLOOR)
    assert reduced((NORMALISATION_FLOOR, NORMALISATION_FLOOR)) == (NORMALISATION_FLOOR,)


def test_mutual_entailment_drops_neither(monkeypatch):
    claim = CLAIMS[FLOOR_CLAIM]
    monkeypatch.setitem(CLAIMS, FLOOR_CLAIM, replace(claim, entails=(("a", "b"), ("b", "a"))))
    a0, b0 = Stated("a", "A"), Stated("b", "B")
    a, b = replace(a0, entails=((b0, FLOOR_CLAIM),)), replace(b0, entails=((a0, FLOOR_CLAIM),))
    assert a.deduplicates(b) and b.deduplicates(a)
    assert reduced((a, b)) == (a, b)


def _muon_matrices(d) -> set:
    return {name for name, p in d.graph.params.items() if p.is_matrix}


def test_the_shipped_path_deduplicates_the_floor_exactly_where_attainment_is_stated():
    d = derive_for(mlp(), MUON)
    matrices = _muon_matrices(d)
    for name in matrices:
        premises = {s for _, o in d.capture[name].obligations for s in o.stated}
        assert NORMALISATION_FLOOR in premises and ATTAINED_STEP_MAGNITUDE in d.param_stated[name]
        assert NORMALISATION_FLOOR not in d.capture[name].stated
        assert d.deduplicated[name] == ((NORMALISATION_FLOOR, ATTAINED_STEP_MAGNITUDE),)
    assert set(d.deduplicated) == matrices
    assert NORMALISATION_FLOOR not in d.stated
    _, data = reach.analyse("grid:mlp2_relu / muon / default")
    assert NORMALISATION_FLOOR.name not in data["stated"]
    assert data["deduplicated"] == {NORMALISATION_FLOOR.name: {
        "family": NORMALISATION_FLOOR.name, "params": sorted(matrices), "parents": [ATTAINED_STEP_MAGNITUDE.name]}}
    text = reach.report({"m": data}, True)
    assert f"| {NORMALISATION_FLOOR.name} | 1 | {len(matrices)} | {ATTAINED_STEP_MAGNITUDE.name} |" in text


def test_a_parent_at_init_only_leaves_a_trained_child_stated_on_the_shipped_path(monkeypatch):
    """The orphan case: the parent narrowed to the init reading (stated, or proved there) keeps the child, which also
    covers training, unless the parent's proof also proves the child."""
    at_init = replace(ATTAINED_STEP_MAGNITUDE, phases=INIT)
    assert at_init.entails == ATTAINED_STEP_MAGNITUDE.entails and not at_init.deduplicates(NORMALISATION_FLOOR)
    monkeypatch.setattr(calculus, "ATTAINED_STEP_MAGNITUDE", at_init)
    d = derive_for(mlp(), MUON)
    for name in _muon_matrices(d):
        assert at_init in d.param_stated[name] and NORMALISATION_FLOOR in d.capture[name].stated
    assert not d.deduplicated
    # a child read at init only is covered
    assert at_init.deduplicates(replace(NORMALISATION_FLOOR, phases=INIT))


def test_a_parent_proved_at_init_keeps_the_child_unless_its_proof_proves_it(monkeypatch):
    discharging = "damped_entry_share"
    claim = CLAIMS[discharging]
    monkeypatch.setitem(CLAIMS, discharging, replace(claim, discharges=(ATTAINED_STEP_MAGNITUDE.name,)))
    proved = replace(ATTAINED_STEP_MAGNITUDE, phases=INIT, proved=(discharging,))
    assert proved.rung.value == "proved"
    assert reduced((proved, NORMALISATION_FLOOR)) == (proved, NORMALISATION_FLOOR)
    monkeypatch.setitem(CLAIMS, discharging, replace(claim, discharges=(ATTAINED_STEP_MAGNITUDE.name,
                                                                        NORMALISATION_FLOOR.name)))
    assert reduced((proved, NORMALISATION_FLOOR)) == (proved,)


def _muon_step(scale: float, eps: float, x: torch.Tensor):
    """One executed Muon step (EngineOptimizer, lr 1) on a rank-4 gradient times ``scale``: (the step's Frobenius norm,
    its scale-free capture ||U X||^2 / (||U||_F^2 ||X||_F^2 / n), the floor ||Y||_F / (||Y||_F + eps) of its
    Newton-Schulz input Y, Nesterov's (1 + mu) G at step one)."""
    gen = torch.Generator().manual_seed(1)
    g = torch.randn(32, 4, generator=gen, dtype=torch.float64) @ torch.randn(4, 48, generator=gen, dtype=torch.float64)
    p = torch.nn.Parameter(torch.zeros(32, 48, dtype=torch.float64))
    p.grad = scale * g
    EngineOptimizer([{"betas": (0.9, 0.99), "eps": eps, "params": [p], "lr": 1.0, "transform": Orthogonal()}]).step()
    u = -p.detach()
    y = (1 + Orthogonal().momentum) * scale * g.norm()
    return float(u.norm()), float((u @ x).norm() ** 2 / (u.norm() ** 2 * x.norm() ** 2 / x.shape[0])), float(y / (y + eps))


def test_input_capture_does_not_imply_attainment_and_a_failing_floor_fails_its_parent():
    """Executed negative control. Below its damping the step collapses while the scale-free capture stays Theta(1): the
    capture (its former prose entailment) does not cover attainment, which the engine states at every Muon matrix. The
    floor fails exactly there, and with it its parent's damping clause (`attained_damping_floor` is an equivalence), so
    the deduplicated floor is reported through its stated parent."""
    x = torch.randn(48, 200, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    full, captured, floor = _muon_step(1.0, 1e-3, x)
    small, captured_small, floor_small = _muon_step(1e-9, 1e-3, x)
    assert floor > 0.99 and floor_small < 1e-3
    assert small < 0.1 * full
    assert 0.5 < captured_small / captured < 2.0
    d = derive_for(mlp(), MUON)
    assert all({ORTHOGONAL_INPUT_CAPTURE, ATTAINED_STEP_MAGNITUDE} <= set(d.param_stated[name])
               for name in _muon_matrices(d))


def test_the_saturated_branch_does_not_imply_the_flat_spectrum():
    """Half of eight directions at the band, half 10^4 times smaller: the saturated branch holds (a fraction 1/2 at
    t >= delta), the flat spectrum's r comparable singular values fail, before and after `orthogonalise`; only its
    reading ||O||_F^2 ~ r survives. The engine keeps stating it beside the branch."""
    gen = torch.Generator().manual_seed(0)
    left = torch.linalg.qr(torch.randn(64, 8, generator=gen, dtype=torch.float64))[0]
    right = torch.linalg.qr(torch.randn(64, 8, generator=gen, dtype=torch.float64))[0]
    s = torch.tensor([1.0] * 4 + [1e-4] * 4, dtype=torch.float64)
    damped = s / (s.norm() + NEWTON_SCHULZ_EPS)
    assert float((damped >= float(NEWTON_SCHULZ_BAND.value("delta"))).double().mean()) == 0.5
    out = torch.linalg.svdvals(orthogonalise(left @ torch.diag(s) @ right.T))[:8]
    assert out.max() / out.min() > 30 and s.max() / s.min() == pytest.approx(1e4)
    assert 0.25 * 8 < float(out.square().sum()) < 8
    d = derive_for(mlp(), MUON)
    for name in _muon_matrices(d):
        assert {FLAT_SPECTRUM, orthogonal_saturated_branch()} <= set(d.param_stated[name])
        assert FLAT_SPECTRUM not in {child for child, _ in d.deduplicated[name]}


def test_balanced_exposure_does_not_imply_selection_every_step():
    """Executed through the shipped route: balanced scores select a member at a step with probability 1 - (1 - k/N)^P,
    not 1; the engine keeps `routed member selected every step` stated at every routed parameter."""
    n, k, positions, steps = 64, 2, 8, 4000
    gen = torch.Generator().manual_seed(3)
    values = torch.zeros(positions, n, 1, dtype=torch.float64)
    values[:, 0, 0] = 1.0
    hits = sum(bool(route(torch.rand(positions, n, generator=gen, dtype=torch.float64), values, k).ne(0).any())
               for _ in range(steps))
    expected = 1 - (1 - k / n) ** positions
    assert abs(hits / steps - expected) < 4 * math.sqrt(expected * (1 - expected) / steps)
    assert expected < 0.25
    d = derive_for(moe_block(), ADAM)
    routed = {name for name, items in d.param_stated.items() if ROUTED_SELECTION in items}
    assert routed and all(BALANCED_EXPOSURE in d.param_stated[name] for name in routed)
    assert not any(child == ROUTED_SELECTION for pairs in d.deduplicated.values() for child, _ in pairs)
