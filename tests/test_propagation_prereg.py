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
EXPERT_INPUT = ("corrected replica commit 40898d0 adds expert granularity to the routed-linear fan rule: the expert "
                "narrows along that axis, so its input matrix gains the granularity^-1/2 init factor")
EXPERT_OUTPUT = ("corrected replica commit 40898d0 adds expert granularity to the routed-linear fan rule: the expert "
                 "narrows along that axis, so its output matrix gains the granularity^1/2 factor")
# DeepSeek's expert gate / up: the built share of their input's change along granularity is read per axis (its fixed
# point jumps inside the cone, findings 2026-10-14 'Built shares can jump inside the cone'): g^-1/2 under Adam, g^-1/4
# under Muon, so the granularity^-1/2 init factor drops to 1 (Adam: the old default's init, nothing to explain) or g^-1/4
NARROW_INPUT = ("the expert narrows along granularity (corrected replica commit 40898d0) and the built share of its "
                "input's change along granularity is g^-1/4 under Muon (read per axis): the input matrix's init "
                "factor is granularity^-1/4")
V4_EXPERTS = [f"blocks.0.moe{i}.body.w_{part}" for i in (1, 2) for part in ("gate", "up", "down")]
V41_EXPERTS = [f"{stage}.0.moe.body.w_{part}" for stage in ("dec", "enc") for part in ("gate", "up", "down")]
K3_EXPERTS = [f"blocks.0.layers.{i}.moe.w_{part}" for i in range(4) for part in ("gate", "in", "out")]


def expert_changes(names: list[str]) -> dict[str, str]:
    return {name: EXPERT_OUTPUT if name.endswith(("w_down", "w_out")) else EXPERT_INPUT for name in names}


def narrow_expert_changes(names: list[str], opt: str) -> dict[str, str]:
    """DeepSeek's experts: the output matrix as `expert_changes`; the inputs per `NARROW_INPUT` (none under Adam)."""
    return {name: EXPERT_OUTPUT if name.endswith("w_down") else NARROW_INPUT for name in names
            if name.endswith("w_down") or opt == "muon"}


CHANGED = {
    "two_heads_detached/sgd": {"W_side": STOP_GRADIENT},
    "two_heads_detached/adam": {"W_side": STOP_GRADIENT},
    **{f"deepseek_v4/{opt}": {**{name: INDEXER for name in V4_INDEXER}, **narrow_expert_changes(V4_EXPERTS, opt)}
       for opt in ("adam", "muon")},
    **{f"deepseek_v41/{opt}": {**{name: INDEXER for name in V41_INDEXER}, **narrow_expert_changes(V41_EXPERTS, opt)}
       for opt in ("adam", "muon")},
    **{f"{model}/{opt}": expert_changes(K3_EXPERTS)
       for model in ("kimi_k3", "kimi_k3_residual") for opt in ("adam", "muon")},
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
                  "carry more of it); the output matrix gains the matching granularity^1/2 factor")


@pytest.mark.slow
@pytest.mark.parametrize("key", sorted(POSTHOC_DERIVED))
def test_posthoc_derived_predictions_are_frozen(key):
    from tensor_engine import Assumptions
    case = {c.name: c for c in P.POSTHOC}[key.split("/")[0]]
    assert P.snapshot(case.build(), P.OPTIMIZERS[key.split("/")[1]], Assumptions(), ()) == POSTHOC_DERIVED[key]["engine"]


# Besides NARROW_EXPERTS, the sampled coupled rules: under Muon the router's change vanishes where width and the experts
# (granularity) grow together, and the evaluation at the sampled lr min(n^-1/2, experts^1/2 granularity^1/2 n^-1) is
# clean, so it is returned; under Adam the narrow experts' sampled down-projection lr makes their change grow where
# width and granularity grow together unless the stream's own change shrinks there: embed and ln take
# max(g^-1/2, n^-1/2) (exact evaluation; findings 2026-10-12).
POSTHOC_CHANGED = {
    "moe_granularity/adam": {"W_gate", "W_up", "embed", "ln"},
    "moe_granularity/sgd": {"W_gate", "W_up"},
    "moe_granularity/muon": {"W_gate", "W_up", "W_router"},
    # The share of W's detached use is 0 (built through the opposite orientation): nothing changes.
    **{f"tied_roundtrip/{optimizer}": set() for optimizer in ("adam", "sgd", "muon")},
}


@pytest.mark.parametrize("key", sorted(POSTHOC_DERIVED))
def test_posthoc_changes_are_explained(key):
    old = POSTHOC_OLD[key]["readings"]["spectral"]["engine"]["params"]
    new = POSTHOC_DERIVED[key]["engine"]["params"]
    assert {name for name in new if old[name] != new[name]} == POSTHOC_CHANGED[key], NARROW_EXPERTS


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
