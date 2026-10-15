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
# Every leaf changed by the derived reading, grouped by the rule that explains it.
STOP_GRADIENT = ("a stop-gradient input prevents transpose feedback, so the independent fan-in contraction changes "
                 "the use and parameter sigma from n^-1 to n^-1/2")
INDEXER = "the indexer's detached input invokes the stop-gradient contraction rule"
EXPERT = ("expert granularity changes routed-linear fan-out, gradient exposure, and the corresponding per-use and "
          "parameter coefficients")
COPY_MIXING = ("mixing contracts each block write rather than summing over blocks, so alpha_res and base_res lose "
               "their old depth factor")
MIXING_LOGIT = ("the mixing-logit cotangent is source-centered; its L^-1 Sinkhorn defect per block accumulates over "
                "L blocks, so the mixing weight gradient changes from a depth factor to 1")
COLLAPSE = ("the collapse gate reads the source-centered stream deviation, which is L^-1, rather than the unchanged "
            "copy component")
USE_FIELDS = ("fan_in", "fan_out", "grad", "input", "input_delta", "mu", "output_delta", "param", "sigma")


def _leaf_paths(old, new, path=()):
    """Return paths to unequal leaves, descending through a mapping present on only one side."""
    if isinstance(old, dict) or isinstance(new, dict):
        old = old if isinstance(old, dict) else {}
        new = new if isinstance(new, dict) else {}
        return {leaf for key in old.keys() | new.keys()
                for leaf in _leaf_paths(old.get(key), new.get(key), path + (key,))}
    return {path} if old != new else set()


def _record(changes, prefix, names, reason):
    for name in names:
        changes[prefix + (name,)] = reason


def _use_leaves(changes, names, reason):
    for name in names:
        for field in USE_FIELDS:
            changes[("uses", name, field)] = reason


def _deepseek_changes(version):
    changes = {}
    if version == "deepseek_v4":
        indexers = [f"blocks.0.csa.body.indexer.{name}.weight" for name in ("weights", "wgate", "wk", "wq")]
        hcs = [f"blocks.0.{layer}.hc" for layer in ("csa", "hca", "moe1", "moe2")]
        experts = [f"blocks.0.moe{i}.body" for i in (1, 2)]
        collapses = ["collapse.fn.weight"]
    else:
        indexers = [f"{stage}.0.attn.body.indexer.{name}.weight"
                    for stage in ("dec", "enc") for name in ("weights", "wq")]
        hcs = [f"{stage}.0.{layer}.hc" for stage in ("dec", "enc") for layer in ("attn", "moe")]
        experts = [f"{stage}.0.moe.body" for stage in ("dec", "enc")]
        collapses = ["collapse.fn.weight", "enc_collapse.fn.weight"]
    _record(changes, ("params",), indexers, INDEXER)
    for name in indexers:
        changes[("uses", name, "sigma")] = INDEXER
    for hc in hcs:
        _record(changes, ("params",), (f"{hc}.alpha_res", f"{hc}.base_res"), COPY_MIXING)
        changes[("uses", f"{hc}.fn.weight", "grad")] = MIXING_LOGIT
    for body in experts:
        params = [f"{body}.w_{part}" for part in ("gate", "up", "down")]
        _record(changes, ("params",), params, EXPERT)
        router = f"{body}.router.weight"
        changes[("uses", router, "fan_out")] = EXPERT
        changes[("uses", router, "grad")] = EXPERT
        _use_leaves(changes, [f"{body}.w_gate", f"{body}.w_up"], EXPERT)
    for name in collapses:
        changes[("uses", name, "grad")] = COLLAPSE
    return changes


def _kimi_changes():
    changes = {}
    for i in range(4):
        body = f"blocks.0.layers.{i}.moe"
        _record(changes, ("params",), [f"{body}.w_{part}" for part in ("gate", "in", "out")], EXPERT)
        changes[("uses", f"{body}.router.weight", "fan_out")] = EXPERT
        changes[("uses", f"{body}.router.weight", "grad")] = EXPERT
        _use_leaves(changes, [f"{body}.w_gate", f"{body}.w_in"], EXPERT)
    return changes


CHANGED = {
    "two_heads_detached/sgd": {("params", "W_side"): STOP_GRADIENT,
                                ("uses", "W_side", "sigma"): STOP_GRADIENT},
    "two_heads_detached/adam": {("params", "W_side"): STOP_GRADIENT,
                                 ("uses", "W_side", "sigma"): STOP_GRADIENT},
    **{f"{model}/{opt}": _deepseek_changes(model)
       for model in ("deepseek_v4", "deepseek_v41") for opt in ("adam", "muon")},
    **{f"{model}/{opt}": _kimi_changes()
       for model in ("kimi_k3", "kimi_k3_residual") for opt in ("adam", "muon")},
}


def changed_paths(key: str) -> set[tuple[str, ...]]:
    old = OLD[key]["readings"]["spectral"]["engine"]
    new = DERIVED[key]["engine"]
    return _leaf_paths(old, new)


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
    assert changed_paths(key) == set(CHANGED.get(key, {})), key


@pytest.mark.parametrize("key", [k for k in sorted(DERIVED) if k.split("/")[0] in (
    "mlp_readout", "mlp_tanh_readout", "transformer_unembed", "transformer_head_dim_unembed")])
def test_readouts_keep_the_spectral_reading(key):
    """Engine finding 7: a readout's input change is built through its own transpose (it is the loss's only consumer),
    so the derived reading is the old default's, exponent for exponent; the 'independent' reading was not."""
    assert changed_paths(key) == set()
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


# ----- the Tensor Programs limit on the rows where the derived reading differs or is new ---------------------------------

@pytest.mark.parametrize("name", ["gqa_fixed_kv", "two_heads_detached"])
def test_the_limit_checks_the_derived_reading_where_it_differs_or_is_new(name):
    """GQA's shared K / V over fixed kv heads (`expand`) and the stop-gradient head: the rows where the derived reading
    differs from the old one or is new. The Tensor Programs limit runs the graph (no op kind is refused) and the derived
    reading's exponents agree with the limit's order at every row under SGD (a verdict other than 'agree' / noise / the
    known zero-from-step-2 notes fails)."""
    case = {c.name: c for c in P.CASES}[name]
    from tensor_engine import Assumptions
    rows = P.tp_rows(case, "sgd", Assumptions(**case.assumptions), **({"virtual": 64, "sample": 256}
                                                                   if "stream" in case.base_depth else {}))
    verdicts = [str(row[5]) for row in rows]
    assert not any(v.startswith("limit of op kind") for v in verdicts), verdicts[:1]
    bad = [v for v in verdicts if not (v == "agree" or "noise" in v or "agree" in v or "exactly zero" in v)]
    assert bad == [], bad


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
