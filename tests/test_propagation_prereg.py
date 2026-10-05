"""The derived propagation reading against the engine's pre-registered predictions (todo P0.7.1).

`tests/golden/propagation_preregistered.json` holds, under "old", what the engine predicted for the cases of
`tests/propagation_cases.py` BEFORE the reading was derived (committed first, before any rule changed: git holds its
date): the exponents at every contraction under the old default 'spectral' reading and under the opt-in 'independent'
one, the Tensor Programs limit's verdicts under each, and measured width slopes where the graph executes. Under
"derived" it holds the same snapshot of the derived reading.

* the derived predictions are frozen (a rule change that moves one is a finding to be recorded, not a patch);
* every prediction the derivation changed from the old default is listed here with its explanation, and nothing else
  changed (`CHANGED`);
* the readings the old engine could be configured with disagree exactly where the derivation says the choice matters.
"""
import json
from pathlib import Path

import pytest

from tensor_engine import Assumptions
from tests import propagation_cases as P

PATH = Path(__file__).parent / "golden" / "propagation_preregistered.json"
DATA = json.loads(PATH.read_text())
OLD, DERIVED = DATA["old"], DATA["derived"]

# the predictions the derived reading changed from the pre-registered default, each with why. A key is a case / optimizer;
# the value maps what changed (a parameter's init scale) to the explanation.
STOP_GRADIENT = ("the weight's input is a stop-gradient copy, so no gradient reaches the input through the weight's "
                 "transpose: none of the input's change is built through it, W acts on it with the CLT gain fan_in/2 "
                 "(not the coherent fan_in) and the largest stable init is n^-1/2, not n^-1")
INDEXER = "the lightning indexer reads its input through a stop-gradient (`detach`): " + STOP_GRADIENT
V4_INDEXER = ["blocks.0.csa.body.indexer." + w + ".weight" for w in ("weights", "wgate", "wk", "wq")]
V41_INDEXER = [f"{stage}.0.attn.body.indexer.{w}.weight" for stage in ("dec", "enc") for w in ("weights", "wq")]
CHANGED = {
    "two_heads_detached/sgd": {"W_side": STOP_GRADIENT},
    "two_heads_detached/adam": {"W_side": STOP_GRADIENT},
    **{f"deepseek_v4/{opt}": {name: INDEXER for name in V4_INDEXER} for opt in ("adam", "muon")},
    **{f"deepseek_v41/{opt}": {name: INDEXER for name in V41_INDEXER} for opt in ("adam", "muon")},
}


def changed_params(key: str) -> dict:
    """Parameters whose (sigma, mu) differ between the old default reading and the derived one."""
    old = OLD[key]["readings"]["spectral"]["engine"]["params"]
    new = DERIVED[key]["engine"]["params"]
    return {name: (old[name], new[name]) for name in new if old[name] != new[name]}


@pytest.mark.slow
@pytest.mark.parametrize("key", sorted(DERIVED))
def test_derived_predictions_are_frozen(key):
    name, opt = key.rsplit("/", 1)
    cases = {c.name: c for c in P.CASES}
    if name in cases:
        case = cases[name]
        graph, optimizer = case.build(), P.OPTIMIZERS[opt]
        from tensor_engine import Assumptions
        got = P.snapshot(graph, optimizer, Assumptions(**case.assumptions))
    else:
        got = P.snapshot(P.frontier_graph(name), P.OPTIMIZERS[opt], None, ())
    assert got == DERIVED[key]["engine"]


@pytest.mark.parametrize("key", sorted(DERIVED))
def test_every_change_from_the_preregistered_default_is_explained(key):
    assert set(changed_params(key)) == set(CHANGED.get(key, {})), key


@pytest.mark.parametrize("key", [k for k in sorted(DERIVED) if k.split("/")[0] in (
    "mlp_readout", "mlp_tanh_readout", "transformer_unembed", "transformer_head_dim_unembed")])
def test_readouts_keep_the_spectral_reading(key):
    """Engine finding 7: a readout's input change is built through its own transpose (it is the loss's only consumer),
    so the derived reading is the old default's, exponent for exponent; the 'independent' reading was not."""
    assert changed_params(key) == {}
    assert DERIVED[key]["engine"]["uses"] == OLD[key]["readings"]["spectral"]["engine"]["uses"]
    assert DERIVED[key]["engine"]["uses"] != OLD[key]["readings"]["independent"]["engine"]["uses"]


@pytest.mark.parametrize("key", [k for k in sorted(DERIVED) if "tp" in DERIVED[k]])
def test_tensor_programs_limit_verdicts_are_the_defaults(key):
    """The limit's verdicts on the derived reading are the old default's, row for row (recorded, not re-run: a limit run
    takes minutes); the 'independent' reading is refused by the limit (its logits grow like r^1/2) wherever it differed."""
    assert DERIVED[key]["tp"] == OLD[key]["readings"]["spectral"]["tp"]
    independent = OLD[key]["readings"]["independent"]["tp"]
    if independent != DERIVED[key]["tp"]:
        assert any("grow like r^1/2" in str(row) or "limit of op kind" in str(row) for row in independent), key


# ----- found after the rule changed (post hoc): a fine-grained MoE ----------------------------------------------------
# The test suite caught it (`tests/test_routing.py`): not pre-registered, so its old values were computed afterwards on the
# unchanged engine (`old_posthoc`).

POSTHOC_OLD, POSTHOC_DERIVED = DATA["old_posthoc"], DATA["derived_posthoc"]
NARROW_EXPERTS = ("gate / up narrow along granularity (fan_in > fan_out there); the derived share of the stream's change "
                  "built through their transposes is g^-1/2 (Adam) or g^-1/4 (SGD, Muon), not the whole change, so they "
                  "take a larger init (the other readers of the stream's gradient, the shared expert's up-projection, "
                  "carry more of it)")


@pytest.mark.slow
@pytest.mark.parametrize("key", sorted(POSTHOC_DERIVED))
def test_posthoc_derived_predictions_are_frozen(key):
    from tensor_engine import Assumptions
    case = {c.name: c for c in P.POSTHOC}[key.split("/")[0]]
    assert P.snapshot(case.build(), P.OPTIMIZERS[key.split("/")[1]], Assumptions(), ()) == POSTHOC_DERIVED[key]["engine"]


POSTHOC_CHANGED = {"moe_granularity": {"W_gate", "W_up"},        # NARROW_EXPERTS
                   "tied_roundtrip": set()}      # the share of W's detached use is 0 (built through the opposite
                                                  # orientation), the old default's reading: nothing changes


@pytest.mark.parametrize("key", sorted(POSTHOC_DERIVED))
def test_posthoc_changes_are_explained(key):
    old = POSTHOC_OLD[key]["readings"]["spectral"]["engine"]["params"]
    new = POSTHOC_DERIVED[key]["engine"]["params"]
    assert {name for name in new if old[name] != new[name]} == POSTHOC_CHANGED[key.split("/")[0]], NARROW_EXPERTS


# ----- the Tensor Programs limit on the two rows it cannot run yet -------------------------------------------------------

def _limit_rows(name):
    from tensor_engine import Assumptions
    case = {c.name: c for c in P.CASES}[name]
    return P.tp_rows(case, "sgd", Assumptions(**case.assumptions), **({"virtual": 64, "sample": 256}
                                                                   if "stream" in case.base_depth else {}))


@pytest.mark.slow
def test_the_limit_on_gqa_finds_the_shared_kv_gradient_smaller_than_the_training_scale_reading():
    """T12's limit covers `expand`, so the GQA row now runs (SGD; Adam gives the same K / V update rows). The forward and change rows the share decides
    agree; the K / V weights' UPDATES (and the change of their outputs at step 1) are smaller in the limit than the engine's:
    at every step the updates are n^-2 against the engine's n^-1 (ln_attn's n^-1/2 against 0): the limit's gradient of the
    shared K / V is the CLT sum of the copies, the engine's `copy_common` reading (`provenance.copy_common`) is the coherent
    one. Recorded, not hidden: a mismatch of the copy-sum reading with the limit, not of the propagation share (the K / V
    init and its share are untouched by it; findings 2 and 6)."""
    rows = _limit_rows("gqa_fixed_kv")
    assert not any(str(r[5]).startswith("limit of op kind") for r in rows)
    smaller = {(r[0], r[1]) for r in rows if r[5] == "TP smaller"}
    assert {("update", "W_k"), ("update", "W_v")} <= smaller <= {("delta", "W_k"), ("delta", "W_v"), ("update", "ln_attn"),
                                                                 ("update", "W_k"), ("update", "W_v")}
    assert all(r[5] == "agree" for r in rows if r[0] == "forward")


@pytest.mark.slow
def test_the_limit_refuses_the_derived_detached_head_through_a_noise_coefficient():
    """The stop-gradient head under the derived init (n^-1/2): the limit's first step already carries an r^1/2 term on
    W_side's output that its own comparison classifies as sampling noise (a coefficient shrinking like the particle count^-1/2:
    row 'noise (shrinks like N^-1/2)'), and the next step's backward then refuses the logits as 'growing like r^1/2' however
    many particles are used (8, 64, 512 tried), because the series' leading exponent is positive for any nonzero coefficient.
    With the old reading (n^-1) the limit agrees on all 68 rows. The finite network is stable under the derived init
    (logits^2 flat from n = 16 to 4096 over four steps, SGD and Adam): the refusal is the limit's, not an instability seen
    at any width run; it is NOT a confirmation of the derived reading either (findings 1, 6)."""
    rows = _limit_rows("two_heads_detached")
    assert rows == [["error", "limit", 0, None, None, "logits logits grow like r^1/2"]]
    from tensor_engine import Assumptions, Mono, Propagation
    from tests import propagation_cases as P2
    case = {c.name: c for c in P2.CASES}["two_heads_detached"]
    old = P2.tp_rows(case, "sgd", Assumptions(propagation=Propagation(default=Mono())), virtual=64, sample=256)
    assert old[-1][5] == "68/68 agree"


# ----- the fixed point of the share iteration is the same from every start ---------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("opt", ["sgd", "adam"])
@pytest.mark.parametrize("name", [c.name for c in (*P.CASES, *P.POSTHOC)])
def test_the_share_iteration_ends_at_one_fixed_point_from_every_start(name, opt):
    """Whole change built, nothing built, and a weak share (n^-1/4 everywhere) reach the same shares and the same
    parameterization, with no 'did not settle' issue, for every case of the study (the frontier replicas: run offline,
    three starts, Adam and Muon: the same; the draft)."""
    from fractions import Fraction

    from tensor_engine import Mono, Propagation
    case = {c.name: c for c in (*P.CASES, *P.POSTHOC)}[name]
    iio = ("depth",) if name not in {c.name for c in P.POSTHOC} else ()
    starts = {"whole": Propagation(), "nothing": Propagation(default=None),
              "weak": Propagation(default=Mono.of(width=Fraction(-1, 4)))}
    ends = {}
    for label, start in starts.items():
        d = P.derived_from(case.build(), P.OPTIMIZERS[opt], start, Assumptions(**case.assumptions), iio)
        ends[label] = (str(d.assumptions.propagation), {n: (str(r.sigma), str(r.mu)) for n, r in d.params.items()},
                       tuple(d.issues))
    assert ends["whole"] == ends["nothing"] == ends["weak"], ends
    assert ends["whole"][2] == ()
