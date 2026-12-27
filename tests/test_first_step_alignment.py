"""`validate.first_step_alignment` and the own row's reading of `assumptions.FIRST_STEP_ALIGNMENT`: the rows a first
update is built from overlap each other less than themselves (nu < 1), or their overlaps scale as their own terms.
Calibrated on independent rows; it fires where the rows per step reach a growing fan, holds below it or where the
overlaps stay flat, and where it fires the own row is undetermined, naming it, not a miss."""
import math
import re

import numpy as np
import pytest
import torch

from tensor_engine.assumptions import FIRST_STEP_ALIGNMENT
from tensor_engine.calculus import ADAM, MUON, SGD
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import mlp
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.solve import derive_for
from tensor_engine import validate
from tensor_engine.validate import ShippedModel, conformance, first_step_alignment


BASE = {"in": 16, "hidden": 16, "out": 16}
HIDDEN = "W_h1"


def _overlap(x):
    """nu from the explicit overlap matrix."""
    overlaps = x @ x.T
    own = overlaps.diagonal().pow(2).sum()
    cross = overlaps[~torch.eye(len(x), dtype=torch.bool)]
    return ((cross - cross.mean()).pow(2).sum() / own).item(), own.item()


@pytest.mark.parametrize("rows, features", [(8, 64), (128, 32), (64, 64)])
def test_overlap_of_independent_rows_is_its_null_mean(rows, features):
    """On i.i.d. Gaussian rows the overlaps are uncorrelated, E <x_p, x_q>^2 = f, E |x|^4 = f^2 + 2 f, and their mean's
    square sums to 2 f: nu's ratio of means is (r (r - 1) - 2) / (r (f + 2)), matched within three standard errors of
    400 draws. With a mean the rows share (|mu|^2 = 4 f) it checks one side only: the mean does not raise it (its
    coherent part joins the rows' own terms)."""
    generator = torch.Generator().manual_seed(0)
    null = (rows * (rows - 1) - 2) / (rows * (features + 2))
    for shift in (0.0, 2.0):
        cross, own = [], []
        for _ in range(400):
            x = torch.randn(rows, features, generator=generator, dtype=torch.float64) + shift
            nu, norms = _overlap(x)
            assert validate._row_overlap([x.reshape(2, rows // 2, features)], 1, features) == pytest.approx(nu)
            cross.append(nu * norms)
            own.append(norms)
        cross, own = np.array(cross), np.array(own)
        mean = cross.mean() / own.mean()
        # delta method on the ratio of means
        se = math.sqrt(np.var(cross - mean * own, ddof=1) / len(own)) / own.mean()
        assert (abs(mean - null) if not shift else mean - null) < 3 * se, shift


RATIOS = (1, 2, 4)


def _nus(slope, noise, seeds=8, scale=4.0):
    """Synthetic nus whose 1 + nu scales as ratio^(2 slope) (half log slope ``slope``), each seed off by its own factor
    exp(noise z) at each ratio (fixed draws)."""
    generator = np.random.default_rng(0)
    return tuple(tuple(scale * r ** (2 * slope) * math.exp(noise * z) - 1 for z in generator.standard_normal(seeds))
                 for r in RATIOS)


@pytest.mark.parametrize("slope, noise, outcome", [
    (0.0, 0.01, "held"), (-0.5, 0.01, "refuted"), (0.5, 0.01, "refuted"), (-0.25, 0.3, "undecided"),
    (-0.2, 0.0, "held"), (-0.3, 0.0, "refuted")])
def test_the_verdict_reads_the_shift_against_the_allowance(slope, noise, outcome):
    """Held where the shift and its margin sit within the allowance, refuted beyond it either sign, undecided between,
    naming the seeds needed; a zero spread decides at the point estimate."""
    margin, why = validate._alignment_verdict(_nus(slope, noise), tuple(np.log(RATIOS)), 1e-3, validate.SMALL_SIZES)
    if outcome == "held":
        assert margin >= 1 and why is None
    elif outcome == "refuted":
        assert margin < 1 and f"`{FIRST_STEP_ALIGNMENT.name}`, refuted" in why
    else:
        assert margin is None and re.search(r"needs ~\d+ seeds", why)


def test_a_non_finite_reading_is_unread():
    nus = _nus(0.0, 0.01)
    margin, why = validate._alignment_verdict((nus[0], nus[1], (math.nan,) * 8), tuple(np.log(RATIOS)), 1e-3,
                                              validate.SMALL_SIZES)
    assert margin is None and "non-finite" in why


@pytest.mark.parametrize("spatial", [
    {"kernel_size": (3,), "stride": (2,), "padding": (1,)},
    {"kernel_size": (3, 3), "dilation": (2, 1), "groups": 2},
    {"kernel_size": (2, 3, 3), "stride": (1, 2, 1), "padding": (0, 1, 1)},
    {"kernel_size": (3,), "padding_mode": "reflect", "pre_padding": (1, 1)}], ids=str)
def test_convolution_rows_are_its_executed_patches(spatial):
    """`validate._window_rows` of a convolution: each row's group block, contracted with that group's flattened
    weight, gives the executed convolution's output at that position (`torch_ops.convolution`)."""
    from types import SimpleNamespace
    from tensor_engine.torch_ops import convolution
    channels, out, groups = 4, 6, spatial.get("groups", 1)
    dim = SimpleNamespace(name="c")
    op = SimpleNamespace(kind="linear", attrs={"kernel": dim, "spatial": spatial},
                         inputs=[SimpleNamespace(dims=(dim,))], output=SimpleNamespace(name="y"))
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2, channels, *[7] * len(spatial["kernel_size"]), generator=generator, dtype=torch.float64)
    taps = math.prod(spatial["kernel_size"])
    w = torch.randn(out, channels // groups, taps, generator=generator, dtype=torch.float64)
    rows = validate._window_rows(op, x, lambda d: channels)
    y = convolution(x, w, 1.0, **spatial).movedim(1, -1).reshape(-1, groups, out // groups)
    blocks = w.reshape(groups, out // groups, -1)
    assert torch.allclose(torch.einsum("rgs,gos->rgo", rows, blocks), y)


def test_a_window_without_rows_is_refused_by_validation():
    """A convolution with no recorded spatial attributes, or a layout not (batch, channels, *space), names why."""
    from types import SimpleNamespace
    dim = SimpleNamespace(name="c")
    op = SimpleNamespace(kind="linear", attrs={"kernel": dim}, inputs=[SimpleNamespace(dims=(dim,))],
                         output=SimpleNamespace(name="y"))
    assert "no convolution's spatial attributes" in validate._window_rows(op, torch.zeros(2, 4, 5), lambda d: 4)
    op.attrs["spatial"] = {"kernel_size": (3,)}
    assert "is not laid out" in validate._window_rows(op, torch.zeros(2, 5, 4), lambda d: 4)


def _derived(batch):
    graph = validate.at_measurement(mlp(), BASE, {}, batch=batch, seq=1)
    return derive_for(graph, ADAM, init_independent_of=("depth",))


@pytest.mark.parametrize("batch, holds", [(4, True), (64, False)])
def test_the_base_build_confirms_below_the_fan(batch, holds):
    """At the base build (hidden 16): 4 rows per step confirm it on the hidden and output matrices; 64 rows lead their
    overlaps (partial: how they scale is read along an axis), never refuted by one build. The input matrix's fan does not
    grow, so it does not read it."""
    found = first_step_alignment(ShippedModel(_derived(batch), ADAM, batch=batch, seq=1))
    assert set(found.margins) == {HIDDEN, "W_out"} and not found.unmeasured and not found.refuted
    assert found.confirmed is holds and set(found.partial) == (set() if holds else {HIDDEN, "W_out"})


def test_a_flat_update_does_not_read_it():
    """Muon's flat first step reads its rank off the step's counts (`FIRST_STEP_ROW_SPACE`), its rows' overlaps
    included: no class states the alignment."""
    graph = validate.at_measurement(mlp(), BASE, {}, batch=64, seq=1)
    d = derive_for(graph, MUON, init_independent_of=("depth",))
    assert not any(map(validate.states_first_step_alignment, d.params.values()))


def _wide_input():
    """A dense input of the width itself through two matrices: their rows span the growing fan."""
    g = Graph()
    width = g.dim("d", width=1)
    g.loss(g.linear(g.linear(g.input("x", width, encoding="dense"), width, "W"), g.dim("out"), "W_out"),
           CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
@pytest.mark.parametrize("batch", [4, 256])
def test_a_refuted_first_step_leaves_the_own_row_undetermined(optimizer, batch):
    """Executed along width (16 to 64) on rows spanning the fan. At 4 rows per step the own rows are two-sided, stating
    the alignment; at 256 the overlaps lead (nu ~ 16 / ratio) and sqrt(1 + nu) moves the action beyond the allowance
    along width: undetermined, naming it, and failing `gate` as a refuted premise (`Check.refuted`), not unresolved. The
    update rows are read either way."""
    checks = {(c.quantity, c.name): c for c in conformance(_wide_input(), optimizer, "width", (1, 2, 4),
                                                           {"d": 16, "out": 16}, batch=batch, seq=1, seeds=8,
                                                           gradient_scale="init")}
    for name in ("W", "W_out"):
        own = checks["own", name]
        if batch == 4:
            assert own.undetermined is None and FIRST_STEP_ALIGNMENT in own.stated and math.isfinite(own.engine)
        else:
            assert f"`{FIRST_STEP_ALIGNMENT.name}`, refuted" in own.undetermined and own.refuted
            assert validate.gate([own], validate.SMALL_SIZES) == ([str(own)], [])
            assert validate.fired([own], validate.SMALL_SIZES) == [str(own)]
        assert checks["update", name].undetermined is None


def _narrow_input():
    """A fixed 16-dim dense input mapped linearly to the width, then a width matrix: the latter's rows span the fixed
    input's subspace whatever the width."""
    g = Graph()
    width = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    g.loss(g.linear(g.linear(h, width, "W"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def test_large_overlaps_that_stay_flat_hold(monkeypatch):
    """On a graph built for it (`_narrow_input`), 256 rows per step on a 16-dim input: W's rows lead their overlaps
    (nu > 10) at every width, but nu does not move along width, so the premise is confirmed and W's own row stays
    two-sided, stating it. The MLP's hidden matrix at 512 rows, whose input passes a ReLU, drifts (about -0.18) within
    reach of the allowance: undecided at 4 seeds."""
    base, kwargs = {"in": 16, "d": 16, "out": 16}, dict(batch=256, seq=1, seeds=8)
    graph = validate.at_measurement(_narrow_input(), base, {}, batch=256, seq=1)
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    measured, measure = [], validate.measure

    def observe(*args, **options):
        result = measure(*args, **options)
        measured.append(result[3].alignment["W"])
        return result

    # Read nu from the same first-step measurement that conformance gates.
    with monkeypatch.context() as patch:
        patch.setattr(validate, "measure", observe)
        checks = conformance(graph, ADAM, "width", (1, 2, 4), base, gradient_scale="init", derivation=d, **kwargs)
    assert min(map(min, measured[-1])) > 10
    own = next(c for c in checks if (c.quantity, c.name) == ("own", "W"))
    assert own.undetermined is None and FIRST_STEP_ALIGNMENT in own.stated
    hidden = next(c for c in conformance(mlp(), ADAM, "width", (1, 2, 4), BASE, batch=512, seq=1, seeds=4,
                                         gradient_scale="init") if (c.quantity, c.name) == ("own", HIDDEN))
    assert f"`{FIRST_STEP_ALIGNMENT.name}`, undecided" in hidden.undetermined


def test_an_unread_premise_leaves_the_own_row_undetermined():
    """One seed gives the overlaps' slope no margin, so the own rows resting on it are undetermined, naming it; a class
    whose rows are not read (`Executed.alignment` holds why) is too, with the reason."""
    for c in conformance(_wide_input(), ADAM, "width", (1, 2, 4), {"d": 16, "out": 16}, batch=4, seq=1, seeds=1,
                         gradient_scale="init"):
        if c.quantity == "own" and c.name in ("W", "W_out"):
            assert f"`{FIRST_STEP_ALIGNMENT.name}`, undecided" in c.undetermined and "one seed" in c.undetermined
    own = validate.Check("own", "W", 0.0, 0.0, 0.01, 4)
    executed = validate.Executed((0.0, 1.0), ADAM, True, alignment={"W": "its use is not recorded"})
    (found,), reading = validate.aligned_rows([own], executed, validate.ERROR_RATE, validate.SMALL_SIZES)
    assert "undecided on its first steps: its use is not recorded" in found.undetermined
    assert dict(reading.unmeasured) == {"W": "its use is not recorded"} and not reading.margins


def _executed_overlaps(case, traced, d, rules, stating, ratios, seeds):
    """Each stating class's nu per ratio and seed, from its linear's executed inputs in the training forward the update
    is built from (forward hooks, the explicit overlap matrix), the module built and initialised as `module_conformance`
    builds it. Its dropout masks are not `module_conformance`'s draws: for a dropout-free module only."""
    found = {name: [[] for _ in ratios] for name in stating}
    fixed = {k: v for k, v in traced.bases.items() if k not in traced.build_axes}
    for i, ratio in enumerate(ratios):
        width = round(traced.bases["width"] * ratio)
        for seed in range(seeds):
            torch.manual_seed(seed)
            model, inputs = validate._initialised(case.build(width=width), case.example, traced, d, rules,
                                                  {**fixed, "width": width}, "cpu", "gaussian")
            modules, rows = dict(model.named_modules()), {}
            hooks = [modules[name.removesuffix(".weight")].register_forward_hook(
                lambda module, args, out, name=name: rows.__setitem__(name, args[0].detach()))
                for name in stating]
            with torch.no_grad():
                model.train()(*inputs)
            for hook in hooks:
                hook.remove()
            for name in stating:
                x = rows[name].double().reshape(-1, rows[name].shape[-1])
                found[name][i].append(_overlap(x)[0])
    return found


def test_the_release_proxy_s_own_rows_read_through_it():
    """The release Llama-dense proxy under Adam (128 rows per step, fans 32 to 352): the alignment verdicts, read from nu
    computed independently on each stating class's executed inputs at the result's level, are the result's: the own
    rows it refutes and those its seeds leave undecided are undetermined, naming it, the result records the refuted;
    the rows it confirms are gated as before."""
    from experiments.lr_power import release_cases
    case = release_cases(["rel_llama_dense"])[0]
    traced, d, rules, optimizer = case.freeze(ADAM)
    seeds = 8         # power at the result's level
    result = validate.module_conformance(case.build, case.example, traced, d, rules, optimizer, seeds=seeds,
                                         axes=["width"])
    stating = sorted(name for name, r in d.params.items() if validate.states_first_step_alignment(r))
    ratios = result.ratios["width"]
    nus = _executed_overlaps(case, traced, d, rules, stating, ratios, seeds)
    x = tuple(np.log(ratios))
    verdicts = {name: validate._alignment_verdict(nus[name], x, result.level, validate.SMALL_SIZES) for name in stating}
    refuted = {name for name, (margin, why) in verdicts.items() if margin is not None and why}
    undecided = {name for name, (margin, _) in verdicts.items() if margin is None}
    own = {c.name: c for c in result["width"] if c.quantity == "own"}
    assert refuted and set(result.alignment["width"].refuted) == refuted
    assert {name for name, c in own.items() if c.undetermined} == refuted | undecided
    assert all(f"`{FIRST_STEP_ALIGNMENT.name}`, {'refuted' if name in refuted else 'undecided'}"
               in own[name].undetermined for name in refuted | undecided)


class _Dropped(torch.nn.Module):
    """Dropout before a width matrix: its training forward's rows are masked, its eval forward's are not."""

    def __init__(self, width):
        super().__init__()
        self.inp, self.fc = torch.nn.Linear(8, width, bias=False), torch.nn.Linear(width, width, bias=False)
        self.drop, self.out = torch.nn.Dropout(0.5), torch.nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return self.out(self.fc(self.drop(self.inp(x))))


def test_module_alignment_reads_the_training_forward(monkeypatch):
    """The rows a module's first update is built from are its training forward's: behind dropout at rate 1/2, about
    half of fc.weight's rows' entries read are zero (the eval forward's Gaussian rows have none)."""
    from tensor_engine.frontend import trace
    from tensor_engine.parameterization import parameterize
    read, overlaps = [], validate._alignment_overlaps

    def recording(graph, name, inputs, size):
        if name == "fc.weight":
            read.extend(x for op in validate.param_uses(graph, name) for x in inputs(op))
        return overlaps(graph, name, inputs, size)

    example = lambda model: (torch.randn(64, 8),)  # noqa: E731
    traced = trace(_Dropped, example, (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    assert validate.states_first_step_alignment(d.params["fc.weight"])
    monkeypatch.setattr(validate, "_alignment_overlaps", recording)
    validate.module_conformance(_Dropped, example, traced, d, parameterize(d, ADAM), ADAM, ratios=(1, 2, 4), seeds=2)
    assert len(read) == 6
    assert all(0.4 < (x == 0).double().mean().item() < 0.6 for x in read)
