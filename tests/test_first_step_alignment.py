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


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
@pytest.mark.parametrize("batch", [4, 64])
def test_a_refuted_first_step_leaves_the_own_row_undetermined(optimizer, batch):
    """Executed along width (hidden 16 to 64). At 4 rows per step both matrices' own rows are two-sided, stating the
    alignment. At 64 rows the output matrix's rows (nu ~ 7 at the base) lead their overlaps, which fall with the growing
    fan: undetermined, naming it. The hidden matrix's rows span the fixed 16-dim input: their overlaps lead too but
    stay flat, so its row stays two-sided. The update rows are read either way."""
    checks = {(c.quantity, c.name): c for c in conformance(mlp(), optimizer, "width", (1, 2, 4), BASE, batch=batch,
                                                           seq=1, seeds=4, gradient_scale="init")}
    for name in (HIDDEN, "W_out"):
        own = checks["own", name]
        if batch == 64 and name == "W_out":
            assert f"`{FIRST_STEP_ALIGNMENT.name}`, refuted" in own.undetermined
        else:
            assert own.undetermined is None and FIRST_STEP_ALIGNMENT in own.stated and math.isfinite(own.engine)
        assert checks["update", name].undetermined is None


@pytest.mark.slow
def test_the_release_proxy_s_hidden_matrices_refute_it():
    """The release Llama-dense proxy (128 rows per step, fans 32 to 352): every hidden matrix's own row is
    undetermined on the alignment, which the result records; the norm gains, which sum no fan, stay two-sided."""
    from experiments.lr_power import release_cases
    case = release_cases(["rel_llama_dense"])[0]
    traced, d, rules, optimizer = case.freeze(ADAM)
    result = validate.module_conformance(case.build, case.example, traced, d, rules, optimizer, seeds=2,
                                         axes=["width"])
    own = {c.name: c for c in result["width"] if c.quantity == "own"}
    stating = {name for name, r in d.params.items() if validate.states_first_step_alignment(r)}
    reading = result.alignment["width"]
    assert stating and set(reading.refuted) == set(reading.failures) == stating
    for name, check in own.items():
        if name in stating:
            assert f"`{FIRST_STEP_ALIGNMENT.name}`, refuted" in check.undetermined, name
        else:
            assert check.undetermined is None and FIRST_STEP_ALIGNMENT not in check.stated, name
