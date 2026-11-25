"""`validate.first_step_alignment` and the own row's reading of `assumptions.FIRST_STEP_ALIGNMENT`: the rows a first
update is built from overlap each other less than themselves (nu < 1), or their overlaps scale as their own terms.
Calibrated on independent rows; it fires where the rows per step reach a growing fan, holds below it or where the
overlaps stay flat, and where it fires the own row is undetermined, naming it, not a miss."""
import math

import numpy as np
import pytest
import torch

from tensor_engine.assumptions import FIRST_STEP_ALIGNMENT
from tensor_engine.calculus import ADAM, MUON, SGD
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import mlp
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
    400 draws. A mean the rows share (|mu|^2 = 4 f) only lowers it (its coherent part joins the rows' own terms)."""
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
    g.loss(g.linear(g.linear(g.input("x", width, encoding="dense"), width, "W"), g.dim("out"), "W_out"))
    return g


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
@pytest.mark.parametrize("batch", [4, 256])
def test_a_refuted_first_step_leaves_the_own_row_undetermined(optimizer, batch):
    """Executed along width (16 to 64) on rows spanning the fan. At 4 rows per step the own rows are two-sided, stating
    the alignment; at 256 the overlaps lead (nu ~ 16 / ratio) and sqrt(1 + nu) moves the action by about -0.4 along
    width: undetermined, naming it. The update rows are read either way."""
    checks = {(c.quantity, c.name): c for c in conformance(_wide_input(), optimizer, "width", (1, 2, 4),
                                                           {"d": 16, "out": 16}, batch=batch, seq=1, seeds=4,
                                                           gradient_scale="init")}
    for name in ("W", "W_out"):
        own = checks["own", name]
        if batch == 4:
            assert own.undetermined is None and FIRST_STEP_ALIGNMENT in own.stated and math.isfinite(own.engine)
        else:
            assert f"`{FIRST_STEP_ALIGNMENT.name}`, refuted" in own.undetermined
        assert checks["update", name].undetermined is None


@pytest.mark.slow
def test_the_release_proxy_s_own_rows_read_through_it():
    """The release Llama-dense proxy under Adam (128 rows per step, fans 32 to 352): the matrices whose rows' overlaps
    move their action beyond the allowance (q, k, v, w1, w3, the readout) are undetermined on the alignment, which the
    result records; no own row fails (those of the attention output and w2 move within it, the norm gains sum no fan)."""
    from experiments.lr_power import release_cases
    case = release_cases(["rel_llama_dense"])[0]
    traced, d, rules, optimizer = case.freeze(ADAM)
    result = validate.module_conformance(case.build, case.example, traced, d, rules, optimizer, seeds=4,
                                         axes=["width"])
    own = {c.name: c for c in result["width"] if c.quantity == "own"}
    reading = result.alignment["width"]
    refuted = {name for name, c in own.items() if c.undetermined}
    assert refuted and set(reading.refuted) == set(reading.failures) == refuted
    assert {name.rsplit(".", 2)[-2] for name in refuted} == {"wq", "wk", "wv", "w1", "w3", "out"}
    assert all(f"`{FIRST_STEP_ALIGNMENT.name}`, refuted" in own[name].undetermined for name in refuted)
    assert not [c for c in own.values() if c.undetermined is None and c.failure(validate.SMALL_SIZES, result.level)]
