"""Proved entailment between stated assumptions (`Stated.entails`, `Stated.deduplicates`, `calculus.deduplicated`):
admitted only with a claim declaring the pair, applied per parameter only from a parent stated there (or referenced by
claims that also discharge the child), reported deduplicated, and refused where the parent does not imply the child
(executed counterexamples through the shipped ops)."""
import sys
from dataclasses import fields, replace

import pytest
import torch

from tensor_engine import ADAM, HYPERP, MUON, Sphere, derive_for, parameterize
from tensor_engine import calculus, newton_schulz
from tensor_engine.assumptions import (ATTAINED_STEP_MAGNITUDE, BALANCED_EXPOSURE, NORMALISATION_FLOOR,
                                       ROUTED_SELECTION, Deduplicated, Rung, Stated)
from tensor_engine.calculus import (FLAT_SPECTRUM, ORTHOGONAL_INPUT_CAPTURE, Chain, Elementwise, Grafted, Orthogonal,
                                    deduplicated)
from tensor_engine.claims import CLAIMS, NEWTON_SCHULZ_BAND
from tensor_engine.exponents import ONE
from tensor_engine.filter_transforms import MARS_SHAMPOO
from tensor_engine.model_zoo.models import mlp, readout_into_stack
from tensor_engine.newton_schulz import NEWTON_SCHULZ_EPS, orthogonal_saturated_branch, orthogonalise
from tensor_engine.primitives.route import moe_block
from tensor_engine.torch_ops import route
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.update_norms import ADAMUON, NORMUON
from tests import bands
from tools import assumption_reach as reach

FLOOR_CLAIM = "attained_damping_floor"
FLOOR_RECORD = Deduplicated(NORMALISATION_FLOOR, ATTAINED_STEP_MAGNITUDE, FLOOR_CLAIM)
DISCHARGING = "damped_entry_share"      # a registered claim, given discharges by monkeypatch
MUON_LABEL = "grid:mlp2_relu / muon / default"


def _shipped_stated() -> set:
    return {v for name, module in list(sys.modules.items()) if name.startswith("tensor_engine")
            for v in vars(module).values() if isinstance(v, Stated)} | {orthogonal_saturated_branch()}


def test_every_entailment_is_a_claim_declaring_the_pair_and_back():
    """No prose entailment: each `Stated.entails` pair names a claim declaring it, and each claim's pair is one."""
    stated = _shipped_stated()
    declared = {(parent.name, child.name, claim) for parent in stated for child, claim in parent.entails}
    claimed = {(p, c, claim.name) for claim in CLAIMS.values() for p, c in claim.entails}
    assert declared == claimed == {(ATTAINED_STEP_MAGNITUDE.name, NORMALISATION_FLOOR.name, FLOOR_CLAIM)}
    assert all(parent.entailment(child) == claim for parent in stated for child, claim in parent.entails)


def test_an_entailment_without_a_declaring_claim_is_refused_when_read():
    child = Stated("child", "c")
    for claim in ("no_such_claim", FLOOR_CLAIM):
        parent = Stated("parent", "p", entails=((child, claim),))
        for read in (lambda: parent.entailment(child), lambda: parent.deduplicates(child), lambda: parent.rung,
                     lambda: deduplicated((parent, child))):
            with pytest.raises(ValueError, match="not a registered claim declaring"):
                read()


def test_the_rule_drops_a_child_only_beside_its_parent():
    assert deduplicated((ATTAINED_STEP_MAGNITUDE, NORMALISATION_FLOOR)) == (FLOOR_RECORD,)
    assert deduplicated((NORMALISATION_FLOOR, ATTAINED_STEP_MAGNITUDE, NORMALISATION_FLOOR)) == (FLOOR_RECORD,)
    assert deduplicated((ORTHOGONAL_INPUT_CAPTURE, NORMALISATION_FLOOR)) == ()
    assert deduplicated((NORMALISATION_FLOOR,)) == ()


def _chain(monkeypatch, names: str, pairs: tuple[tuple[str, str], ...]) -> dict:
    """Stateds named by ``names``, each entailing its children in ``pairs`` under one claim declaring them."""
    monkeypatch.setitem(CLAIMS, FLOOR_CLAIM, replace(CLAIMS[FLOOR_CLAIM], entails=pairs))
    bare = {n: Stated(n, n.upper()) for n in names}
    return {n: replace(bare[n], entails=tuple((bare[c], FLOOR_CLAIM) for p, c in pairs if p == n)) for n in names}


@pytest.mark.parametrize("cycle", ["ab", "abc", "abcd"])
def test_a_cycle_of_any_length_drops_none_of_its_members(monkeypatch, cycle):
    pairs = tuple(zip(cycle, cycle[1:] + cycle[0]))
    s = _chain(monkeypatch, cycle + "z", (*pairs, (cycle[-1], "z")))
    members = tuple(s[n] for n in cycle)
    assert all(s[p].deduplicates(s[c]) for p, c in pairs)
    assert deduplicated(members) == ()
    # an implied tail outside the cycle is dropped; with a member absent only the first link of the chain drops
    assert deduplicated((*members, s["z"])) == (Deduplicated(s["z"], s[cycle[-1]], FLOOR_CLAIM),)
    assert [r.child.name for r in deduplicated(members[:-1])] == list(cycle[1:-1][:1])


def test_a_chain_drops_a_child_only_beside_a_kept_parent(monkeypatch):
    """A -> B -> C: B goes beside A, but C's parent B is gone, so C stays unless A implies it directly."""
    s = _chain(monkeypatch, "abc", (("a", "b"), ("b", "c")))
    assert deduplicated((s["a"], s["b"], s["c"])) == (Deduplicated(s["b"], s["a"], FLOOR_CLAIM),)
    s = _chain(monkeypatch, "abc", (("a", "b"), ("b", "c"), ("a", "c")))
    assert deduplicated((s["a"], s["b"], s["c"])) == (Deduplicated(s["b"], s["a"], FLOOR_CLAIM),
                                                      Deduplicated(s["c"], s["a"], FLOOR_CLAIM))


def test_only_a_claimed_entailment_from_a_stated_or_jointly_referenced_parent_drops_a_child(monkeypatch):
    """No other field drops a child, and a parent checkable, irreducible or referenced without the child keeps it."""
    monkeypatch.setitem(CLAIMS, DISCHARGING, replace(CLAIMS[DISCHARGING], discharges=(ATTAINED_STEP_MAGNITUDE.name,)))
    other = Stated("other", "o")
    values = {"consequence": ("capture_frame",), "special_cases": (DISCHARGING,), "rise": len, "trained": other,
              "summed": other, "gradient_rank": True, "counted_rank": True, "remainder": other, "rank_floor": True,
              "references": (DISCHARGING,), "check": "norm_eps_dominance"}
    assert {f.name for f in fields(Stated)} == {"name", "statement", "entails", "irreducible", *values}
    bare = replace(ATTAINED_STEP_MAGNITUDE, entails=())
    for name, value in values.items():
        assert not replace(bare, **{name: value}).deduplicates(NORMALISATION_FLOOR), name
        assert replace(ATTAINED_STEP_MAGNITUDE, **{name: value}).deduplicates(NORMALISATION_FLOOR) == (
            name not in ("references", "check")), name
    # an `Irreducible` is built only by `supplied` at a use; the field's truth is what `deduplicates` reads
    irreducible = replace(ATTAINED_STEP_MAGNITUDE)
    object.__setattr__(irreducible, "irreducible", object())
    assert not irreducible.deduplicates(NORMALISATION_FLOOR)
    assert replace(ATTAINED_STEP_MAGNITUDE, references=(DISCHARGING,)).rung is Rung.REFERENCED
    assert ATTAINED_STEP_MAGNITUDE.rung is Rung.STATED


def _matrices(d) -> set:
    return {name for name, p in d.graph.params.items() if p.is_matrix}


def test_the_shipped_path_deduplicates_the_floor_exactly_where_attainment_is_stated():
    d = derive_for(mlp(), MUON)
    matrices = _matrices(d)
    rules = parameterize(d, MUON)
    for name in matrices:
        premises = {s for _, o in d.capture[name].obligations for s in o.stated}
        assert NORMALISATION_FLOOR in premises and ATTAINED_STEP_MAGNITUDE in rules[name].assumes
        assert NORMALISATION_FLOOR not in d.capture[name].stated
        assert d.deduplicated[name] == rules[name].deduplicated == (FLOOR_RECORD,)
    assert set(d.deduplicated) == matrices
    assert NORMALISATION_FLOOR not in d.stated
    _, data = reach.analyse(MUON_LABEL)
    assert NORMALISATION_FLOOR.name not in data["stated"]
    assert data["deduplicated"] == {NORMALISATION_FLOOR.name: {
        "family": NORMALISATION_FLOOR.name, "params": sorted(matrices), "parents": [ATTAINED_STEP_MAGNITUDE.name]}}
    assert f"| {NORMALISATION_FLOOR.name} | 1 | {len(matrices)} | {ATTAINED_STEP_MAGNITUDE.name} |" in reach.report(
        {"m": data}, True)


def _referencing_attainment(monkeypatch, discharges: tuple[str, ...]) -> Stated:
    """`attained step magnitude` referenced by a claim discharging ``discharges``, on the shipped path."""
    monkeypatch.setitem(CLAIMS, DISCHARGING, replace(CLAIMS[DISCHARGING], discharges=discharges))
    referenced = replace(ATTAINED_STEP_MAGNITUDE, references=(DISCHARGING,))
    monkeypatch.setattr(calculus, "ATTAINED_STEP_MAGNITUDE", referenced)
    return referenced


def test_a_referenced_parent_whose_claims_miss_the_child_leaves_it_stated_on_the_shipped_path(monkeypatch):
    """The orphan case: dropping the floor beside a referenced attainment would report it nowhere, so it stays stated at
    every Muon matrix."""
    referenced = _referencing_attainment(monkeypatch, (ATTAINED_STEP_MAGNITUDE.name,))
    d = derive_for(mlp(), MUON)
    for name in _matrices(d):
        assert referenced in d.param_stated[name] and NORMALISATION_FLOOR in d.capture[name].stated
    assert not d.deduplicated


def test_a_referenced_parent_whose_claims_discharge_the_child_drops_it_on_the_shipped_path(monkeypatch):
    referenced = _referencing_attainment(monkeypatch, (ATTAINED_STEP_MAGNITUDE.name, NORMALISATION_FLOOR.name))
    d = derive_for(mlp(), MUON)
    matrices = _matrices(d)
    assert d.deduplicated == {name: (Deduplicated(NORMALISATION_FLOOR, referenced, FLOOR_CLAIM),) for name in matrices}
    assert all(NORMALISATION_FLOOR not in d.capture[name].stated for name in matrices)


RANK, ROWS, COLS = 4, 32, 48


def _gradient() -> torch.Tensor:
    gen = torch.Generator().manual_seed(1)
    return (torch.randn(ROWS, RANK, generator=gen, dtype=torch.float64)
            @ torch.randn(RANK, COLS, generator=gen, dtype=torch.float64))


def _muon_step(monkeypatch, scale: float, eps: float):
    """One executed Muon step (EngineOptimizer, lr 1) on the rank-4 `_gradient` times ``scale``: (the step U, (||Y||_F,
    eps) of the Newton-Schulz call it ran)."""
    seen = []

    def recording(g, *args, **kwargs):
        seen.append((float(g.norm()), kwargs["eps"]))
        return orthogonalise(g, *args, **kwargs)

    monkeypatch.setattr(newton_schulz, "orthogonalise", recording)
    p = torch.nn.Parameter(torch.zeros(ROWS, COLS, dtype=torch.float64))
    p.grad = scale * _gradient()
    EngineOptimizer([{"optimizer": MUON, "betas": (0.9, 0.99), "eps": eps, "params": [p], "lr": 1.0,
                      "transform": Orthogonal()}]).step()
    (executed,) = seen
    return -p.detach(), executed


def _capture(u: torch.Tensor, x: torch.Tensor) -> float:
    """The scale-free capture kappa_in = ||U X||^2 / (||U||_F^2 tr(C_in) / n): about 1 for a direction blind to the
    inputs, n / r for a flat rank-r step whose row space holds them."""
    return float((u @ x).norm() ** 2 / (u.norm() ** 2 * x.norm() ** 2 / x.shape[0]))


def test_input_capture_does_not_imply_attainment(monkeypatch):
    """Executed negative control. The inputs lie in the gradient's row space, so the executed step captures them at
    n / r = 12 (a random direction: about 1). Far below its damping the step collapses (attainment fails) while its
    capture stays at n / r (capture holds): the capture does not imply attainment, which the engine states beside it
    at every Muon matrix. On the same executed Newton-Schulz inputs the parent's damping clause c eps <= ||Y||_F and the
    deduplicated floor at v0 = c / (1 + c) hold and fail together (an executed instance of `attained_damping_floor`)."""
    gen = torch.Generator().manual_seed(2)
    rows = torch.linalg.qr(_gradient().T)[0][:, :RANK]           # an orthonormal basis of the gradient's row space
    x = rows @ torch.randn(RANK, 200, generator=gen, dtype=torch.float64)
    blind = _capture(torch.randn(ROWS, COLS, generator=gen, dtype=torch.float64), x)
    eps, c = 1e-3, 1.0
    steps = {scale: _muon_step(monkeypatch, scale, eps) for scale in (1.0, 1e-5, 1e-6, 1e-9)}
    clauses = {}
    for scale, (_, (norm, executed_eps)) in steps.items():
        assert executed_eps == eps
        clauses[scale] = c * executed_eps <= norm
        assert (norm / (norm + executed_eps) >= c / (1 + c)) == clauses[scale]
    assert clauses == {1.0: True, 1e-5: True, 1e-6: False, 1e-9: False}
    full, small = steps[1.0][0], steps[1e-9][0]
    assert float(small.norm()) < 0.1 * float(full.norm())
    for u in (full, small):
        assert _capture(u, x) > 0.9 * COLS / RANK and blind < 2
    assert ORTHOGONAL_INPUT_CAPTURE.entailment(ATTAINED_STEP_MAGNITUDE) is None
    assert not ORTHOGONAL_INPUT_CAPTURE.deduplicates(ATTAINED_STEP_MAGNITUDE)
    d = derive_for(mlp(), MUON)
    rules = parameterize(d, MUON)
    for name in _matrices(d):
        assert {ORTHOGONAL_INPUT_CAPTURE, ATTAINED_STEP_MAGNITUDE} <= set(rules[name].assumes)
        assert rules[name].deduplicated == (FLOOR_RECORD,)


def test_input_capture_does_not_imply_the_frobenius_reading(monkeypatch):
    """The same executed control against Muon's spectrum statements' reading ||O||_F^2 ~ r: far below its damping the
    step's ||O||_F^2 falls far under its counted rank r = 4 while the capture stays at n / r, so no claim backs dropping
    `orthogonal_flat_spectrum` or the saturated branch beside the capture, even at a fixed fan and counted rank (the
    mlp's W_in and W_out): both stay stated there."""
    gen = torch.Generator().manual_seed(2)
    x = torch.linalg.qr(_gradient().T)[0][:, :RANK] @ torch.randn(RANK, 200, generator=gen, dtype=torch.float64)
    (full, _), (small, _) = (_muon_step(monkeypatch, scale, 1e-3) for scale in (1.0, 1e-9))
    assert float(full.norm()) ** 2 > 0.5 * RANK and float(small.norm()) ** 2 < 0.01 * RANK
    assert all(_capture(u, x) > 0.9 * COLS / RANK for u in (full, small))
    d = derive_for(mlp(), MUON)
    fixed = {name for name in _matrices(d) if ONE in (d.params[name].geometry.fan_in, d.params[name].geometry.fan_out)}
    assert fixed
    for name in fixed:
        assert {ORTHOGONAL_INPUT_CAPTURE, FLAT_SPECTRUM, orthogonal_saturated_branch()} <= set(d.param_stated[name])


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
    for name in _matrices(d):
        assert {FLAT_SPECTRUM, orthogonal_saturated_branch()} <= set(d.param_stated[name])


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
    assert abs(hits / steps - expected) < bands.proportion(steps, expected)
    assert expected < 0.25
    d = derive_for(moe_block(), ADAM)
    routed = {name for name, items in d.param_stated.items() if ROUTED_SELECTION in items}
    assert routed and all(BALANCED_EXPOSURE in d.param_stated[name] for name in routed)
    assert not BALANCED_EXPOSURE.deduplicates(ROUTED_SELECTION) and not d.deduplicated


@pytest.mark.parametrize("graph, optimizer, dropped", [
    (mlp, MARS_SHAMPOO, True), (mlp, Chain(Grafted(Elementwise(), Orthogonal()), "graft"), True), (mlp, NORMUON, True),
    (mlp, ADAMUON, True), (mlp, Sphere(MUON), False), (readout_into_stack, HYPERP, True)],
    ids=["mars", "graft", "normuon", "adamuon", "sphere_muon", "hyperp"])
def test_the_floor_is_dropped_only_beside_attainment_at_its_parameter(graph, optimizer, dropped):
    """Every capture use (a filtered buffer, a graft part, a post-moment, a manifold): the floor is dropped exactly
    where `attained step magnitude` is in the parameter's rule, the record citing `attained_damping_floor`, and is
    stated in the certificate everywhere else it is a premise."""
    d = derive_for(graph(), optimizer)
    rules = parameterize(d, optimizer)
    assert bool(d.deduplicated) == dropped
    for name, records in d.deduplicated.items():
        assert records == rules[name].deduplicated == (FLOOR_RECORD,)
        assert ATTAINED_STEP_MAGNITUDE in rules[name].assumes
    for name, capture in d.capture.items():
        premise = any(NORMALISATION_FLOOR in o.stated for _, o in capture.obligations)
        assert (NORMALISATION_FLOOR in capture.stated) == (premise and name not in d.deduplicated)


def test_the_executed_orthogonaliser_meets_the_frobenius_cap():
    """`muon_frobenius_bound` on the shipped orthogonaliser: ||O||_F^2 <= a^(2K) at every input, rounding aside; a flat
    spectrum reaches r there (so the cap, r-free, binds only past r ~ a^(2K) / 1.21^2)."""
    cap = newton_schulz.NEWTON_SCHULZ_LINEAR_GAIN ** 2
    run = Orthogonal().orthogonaliser
    gen = torch.Generator().manual_seed(5)
    inputs = [torch.randn(64, 96, generator=gen, dtype=torch.float64),
              torch.randn(512, 1, generator=gen, dtype=torch.float64) @ torch.randn(1, 256, generator=gen,
                                                                                dtype=torch.float64),
              1e-12 * torch.randn(32, 32, generator=gen, dtype=torch.float64)]
    for r in (64, 256, 1024):
        inputs.append(torch.linalg.qr(torch.randn(r, r, generator=gen, dtype=torch.float64))[0])
    for g in inputs:
        energy = float(run(g).square().sum())
        assert energy <= cap * (1 + 1e-12)
    assert float(run(inputs[-1]).square().sum()) > 0.5 * 1024
