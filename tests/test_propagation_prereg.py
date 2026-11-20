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

import pytest

from tensor_engine import Assumptions
from tests import propagation_cases as P
from tests.propagation_prereg_shared import CASE_KEYS, DATA, DERIVED, MOE_ISSUES, OLD, ROUTE_UNSPLIT_ISSUE, Issue
# Every leaf changed by the derived reading, grouped by the rule that explains it.
STOP_GRADIENT = ("a stop-gradient input prevents transpose feedback, so the independent fan-in contraction changes "
                 "the use and parameter sigma from n^-1 to n^-1/2")
INDEXER = "the indexer's detached input invokes the stop-gradient contraction rule"
COPY_MIXING = ("mixing contracts each block write rather than summing over blocks, so alpha_res and base_res lose "
               "their old depth factor")
MIXING_LOGIT = ("Sinkhorn.copy_backward reads the logits' gradient as the source-centered cotangent plus the copies' "
                "eps-defect, eps (~ L^-1, composed depth) times the cotangent at fixed size and iters "
                "(SINKHORN_EXECUTED); HyperResidual.copy_backward contracts the centered part with the stream "
                "deviation (L^-1): the mixing-logit linear gradient is L^-1")
COLLAPSE = ("the collapse gate reads the source-centered stream deviation, which is L^-1, rather than the unchanged "
            "copy component")
EXPERT_PARAM = ("routed_linear changes the expert intermediate width from n to n/granularity: LINEAR_INIT_FORWARD "
                "adds granularity^-1/2 to gate/up sigma and granularity^1/2 to down sigma; the optimizer transform "
                "then derives mu")
EXPERT_USE_REASONS = {
    "fan_in": "routed_linear records the unchanged input width n for the new expert use",
    "fan_out": "routed_linear resolves the expert output width as n/granularity",
    "input": "routed_linear records the tensor supplying the new expert use",
    "input_delta": "the propagation fixed point gives the expert input change exponent 1",
    "output_delta": "the routed-linear delta rule gives the expert output change exponent 1",
    "param": "routed_linear associates the new use with its expert parameter",
    "sigma": "LINEAR_INIT_FORWARD uses fan_out=n/granularity, adding granularity^-1/2 to sigma",
    "grad": ("the routed-linear backward rule combines expert exposure experts^-1/2 with fan_out=n/granularity; "
             "the derived transpose share contributes granularity^-1/2 only to the independent term"),
    "mu": ("the optimizer transform applies to the routed-linear maximal-update bound: Adam keeps n^-1, while "
           "Muon follows sigma and gains granularity^-1/2"),
}
NARROW_INPUT = ("the expert narrows along granularity but the built share of its input's change along granularity is "
                "read per axis (g^-1/2 under Adam, g^-1/4 under Muon; findings 2026-10-14), so the input matrix's init "
                "factor is 1 under Adam (the old default's init) and granularity^-1/4 under Muon, not granularity^-1/2")
ROUTER_VANISHES = ("under orthogonalised updates the router's joint rule is not returned (the residual streams do not "
                   "settle; findings 2026-10-12): it keeps its per-axis product, at which its output change vanishes "
                   "where width and the experts grow together, a degenerate read the derivation reports")
ROUTER_ISSUE = ("degenerate: act {} reads its input {} below its own O(1) scale on the ray experts=1, width=1: the read "
                "(trained: init scale or change) max(experts^(-1/2) granularity^(-1/2), n^(-1/2)) vanishes there")
ROW_BLOCKS = ("a fused mixer's one Muon step over its slices of unequal gradients has no derived share (task 68, "
              "`parts`): stated, its coefficients unchanged")
# the mixing slice's gradient is L^-1 (MIXING_LOGIT), as the write's: one smaller slice
ROW_BLOCK_ISSUE = ("coefficients not derived: {}.fn.weight's one muon step over slices of unequal gradients (getitem_{} "
                   "L^-2, getitem_{} L^-1, getitem_{} L^-1): getitem_{} moves by its rule times L^-1 to 1: the rule where "
                   "fixed-K Newton-Schulz saturates every slice (unit rows), the ratio once a slice falls below its band "
                   "(not derived)")
# why the routed experts' inputs are read as the whole change built under Adam, by the uses read so on each replica
COARSENED = ("these uses' built sweeps outgrow the scale cap at the full ratio budget (33-39 monomials) and fit it "
             "only with every ratio read within 1 monomial (`provenance._coarsened`, an upper bound, `RATIO_READ`), "
             "nothing pinned; the expert inputs' init gains granularity^-1/2 (LINEAR_INIT_FORWARD), as master's capped "
             "reading gave; the indexers keep their None share")
SHARES_COARSENED = {
    "deepseek_v41": f"{COARSENED} (the routers, expert inputs, enc_collapse and both KV projections)",
    "deepseek_v4": f"{COARSENED} (the routers and expert inputs)",
}


# the experts' sign updates outgrow their tested gain (`solve._grown_operator_issues`, task 114a), and the coupled
# derivation fails its evaluation, so the routers' crossed inits are held (`Checked.HELD`); master's capped-share issues
# are gone (the uses are read coarsened, and stated)
GROWN_AND_HELD = ("the experts' grown maps uncertified and the routers' crossed inits held (`MOE_ISSUES`; "
                  "master's V4 derivation gives them too, re-run 2026-11-15; its frontier issue tests fail on both "
                  "replicas, their expectations predating them)")

# The K3 rows were last regenerated on 2026-10-16 (b253b86d); the reduced replica, bisected over master's engine
# commits, gives no issue at #109, the held inits from ed320f8b on and the grown maps from #190 on, the same at #251's
# parent as at #251 (findings 2026-11-17)
KIMI_GROWN_AND_HELD = ("DeepSeek's two kinds (`GROWN_AND_HELD`) on K3's routed experts and routers: #190 refutes the "
                       "w_in / w_gate sign updates' tested gain; from ed320f8b (Task 110) the coupled rules' evaluation "
                       "does not settle (the stream's gradients grow every sweep), so the routers' crossed inits are held")
KIMI_UNSPLIT_AND_HELD = ("from ed320f8b (Task 110) each route refuses its scores' upstream parameters, whose Muon "
                         "(polar, flat) update has no coherent / own split (`route._unsplit`), and the routers' crossed "
                         "inits are held as under Adam")

ROUTER_FAN_OUT = "routed_linear expands the router fan_out from experts to experts*granularity"
ROUTER_GRAD = ("the router backward contraction averages the granularity routes, adding granularity^-1 to its "
               "L^-1 experts^-1/2 gradient")
EARLIEST_ENTRIES = ("a depth stack's writers are read at its earliest entries' gradient (DepthStack.earliest_gradient), "
                    "so a block parameter's training gradient loses the typical entry's L^-1")


def _leaf_paths(old, new, path=()):
    """Return paths to unequal leaves, descending through a mapping present on only one side."""
    if isinstance(old, dict) or isinstance(new, dict):
        old = old if isinstance(old, dict) else {}
        new = new if isinstance(new, dict) else {}
        return {leaf for key in old.keys() | new.keys()
                for leaf in _leaf_paths(old.get(key), new.get(key), path + (key,))}
    return {path} if old != new else set()


def _record(changes, prefix, names, old, new, reason):
    for name in names:
        changes[prefix + (name,)] = (old, new, reason)


def _router_changes(changes, ops, routers, optimizer, depth="L^-1 "):
    """``ops``: the activations reading the routers, in issue order; ``depth``: the block gradients' depth factor."""
    reason = ROUTER_GRAD if depth else f"{ROUTER_GRAD}; {EARLIEST_ENTRIES}"
    for router in routers:
        changes[("uses", router, "fan_out")] = ("experts", "experts granularity", ROUTER_FAN_OUT)
        changes[("uses", router, "grad")] = ("L^-1 experts^(-1/2)", f"{depth}experts^(-1/2) granularity^-1", reason)
        if optimizer == "muon":
            changes[("uses", router, "output_delta")] = ("1", "max(experts^(-1/2) granularity^(-1/2), n^(-1/2))",
                                                         ROUTER_VANISHES)
    if optimizer == "muon":
        changes[("issues",)] = ([], [ROUTER_ISSUE.format(op, router) for op, router in zip(ops, routers)], ROUTER_VANISHES)


def _expert_use_leaves(changes, names, optimizer, depth="L^-1 "):
    values = {
        "fan_in": (None, "n"),
        "fan_out": (None, "granularity^-1 n"),
        "input_delta": (None, "1"),
        "output_delta": (None, "1"),
        "sigma": (None, "granularity^(-1/2) n^(-1/2)"),
        "grad": (None, (f"min({depth}experts^(-1/2) granularity^(-1/2) n^(-1/2), "
                         f"{depth}experts^(-1/2) n^-1)" if optimizer == "adam"
                        else f"{depth}experts^(-1/2) n^-1")),
        "mu": (None, "n^-1" if optimizer == "adam" else "granularity^(-1/2) n^(-1/2)"),
    }
    for name in names:
        local = {**values, "input": (None, None), "param": (None, name)}
        for field, (old, new) in local.items():
            reason = EXPERT_USE_REASONS[field]
            changes[("uses", name, field)] = (old, new, reason if depth or field != "grad"
                                              else f"{reason}; {EARLIEST_ENTRIES}")


def _deepseek_changes(version, optimizer):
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
        experts = [f"{stage}.0.moe.body" for stage in ("enc", "dec")]       # graph order: the issues' order
        collapses = ["collapse.fn.weight", "enc_collapse.fn.weight"]
    capped = SHARES_COARSENED[version] if optimizer == "adam" else None
    _record(changes, ("params",), indexers, ["n^-1", "n^-1"], ["n^(-1/2)", "n^-1"], INDEXER)
    for name in indexers:
        changes[("uses", name, "sigma")] = ("n^-1", "n^(-1/2)", INDEXER)
    for hc in hcs:
        old_depth = "L^-1" if version == "deepseek_v41" and hc.startswith("dec.") else "L^(-1/2)"
        changes[("params", f"{hc}.alpha_res")] = ([old_depth, old_depth], ["1", "1"], COPY_MIXING)
        changes[("params", f"{hc}.base_res")] = ([None, old_depth], [None, "1"], COPY_MIXING)
        if old_depth != "L^-1":
            changes[("uses", f"{hc}.fn.weight", "grad")] = (old_depth, "L^-1", MIXING_LOGIT)
    for body in experts:
        params = [f"{body}.w_{part}" for part in ("gate", "up", "down")]
        prefix = "L^-1 "
        narrow_old = ["n^(-1/2)", "n^-1" if optimizer == "adam" else "n^(-1/2)"]
        if optimizer == "muon":
            for name in params[:2]:
                changes[("params", name)] = (narrow_old, ["granularity^(-1/4) n^(-1/2)", "granularity^(-1/2) n^(-1/2)"],
                                             NARROW_INPUT)
        if capped:
            _record(changes, ("params",), params[:2], narrow_old, ["granularity^(-1/2) n^(-1/2)", "n^-1"], capped)
        down_old = [prefix + "n^(-1/2)", prefix + ("n^-1" if optimizer == "adam" else "n^(-1/2)")]
        down_new = [prefix + "granularity^(1/2) n^(-1/2)",
                    ("min(L^-1 granularity^(1/2) n^(-1/2), L^-1 granularity n^-1)" if optimizer == "adam"
                     else prefix + "granularity^(1/2) n^(-1/2)")]
        changes[("params", params[2])] = (down_old, down_new, EXPERT_PARAM)
        names = [f"{body}.w_gate", f"{body}.w_up"]
        _expert_use_leaves(changes, names, optimizer)
        for name in names:
            changes[("uses", name, "sigma")] = ((None, "granularity^(-1/2) n^(-1/2)", capped) if capped else
                                                (None, "n^(-1/2)" if optimizer == "adam" else
                                                 "granularity^(-1/4) n^(-1/2)", NARROW_INPUT))
            changes[("uses", name, "input")] = (None, f"{body.rsplit('.', 1)[0]}.norm.weight",
                                                   EXPERT_USE_REASONS["input"])
    _router_changes(changes, ("sqrt_softplus", "sqrt_softplus_1"), [f"{body}.router.weight" for body in experts],
                    optimizer)
    for name in collapses:
        changes[("uses", name, "grad")] = ("1", "L^-1", COLLAPSE)
    if capped:
        changes[("issues",)] = ([], [Issue(pattern, use) for pattern, use in MOE_ISSUES[f"{version}/adam"]],
                                GROWN_AND_HELD)
    if optimizer == "muon":     # the mixers in graph order, with their slices' first getitem
        mixers = (zip(("csa", "moe1", "hca", "moe2"), (2, 27, 32, 53)) if version == "deepseek_v4"
                  else zip(("enc.0.attn", "enc.0.moe", "dec.0.attn", "dec.0.moe"), (2, 27, 34, 57)))
        prefix = "blocks.0." if version == "deepseek_v4" else ""
        old, new, reason = changes[("issues",)]
        stated = [ROW_BLOCK_ISSUE.format(f"{prefix}{layer}.hc", i, i + 1, i + 2, i) for layer, i in mixers]
        changes[("issues",)] = (old, new + stated, f"{reason}; {ROW_BLOCKS}")
    return changes


# each mixer use's grad without its L^-1: layers 0-2, then layer 3 (MLA)
KIMI_MIXERS = {"f_down.weight": "1", "wk": "n^-1", "wq": "n^-1", "wv": "n^-1"}
KIMI_MLA = {"wkv_a.weight": "1", "wq_b": "n^-1"}


def _kimi_changes(optimizer, stacked):
    """``stacked``: the depth-stack replica (kimi_k3), whose block gradients are read at the earliest entries'."""
    changes = {}
    depth = "" if stacked else "L^-1 "
    if stacked:
        for i, mixers in ((0, KIMI_MIXERS), (1, KIMI_MIXERS), (2, KIMI_MIXERS), (3, KIMI_MLA)):
            for name, grad in mixers.items():
                old = "L^-1" if grad == "1" else f"L^-1 {grad}"
                changes[("uses", f"blocks.0.layers.{i}.mixer.{name}", "grad")] = (old, grad, EARLIEST_ENTRIES)
    for i in range(4):
        body = f"blocks.0.layers.{i}.moe"
        narrow_old = ["n^(-1/2)", "n^-1" if optimizer == "adam" else "n^(-1/2)"]
        narrow_new = ["granularity^(-1/2) n^(-1/2)",
                      "n^-1" if optimizer == "adam" else "granularity^(-1/2) n^(-1/2)"]
        for part in ("gate", "in"):
            changes[("params", f"{body}.w_{part}")] = (narrow_old, narrow_new, EXPERT_PARAM)
        wide_new = ["granularity^(1/2) n^(-1/2)",
                    "min(granularity^(1/2) n^(-1/2), granularity n^-1)" if optimizer == "adam"
                    else "granularity^(1/2) n^(-1/2)"]
        changes[("params", f"{body}.w_out")] = (narrow_old, wide_new, EXPERT_PARAM)
        names = [f"{body}.w_gate", f"{body}.w_in"]
        _expert_use_leaves(changes, names, optimizer, depth)
        for name in names:
            changes[("uses", name, "input")] = (None, f"{body}.w_down.weight", EXPERT_USE_REASONS["input"])
    _router_changes(changes, ("sigmoid_2", "sigmoid_8", "sigmoid_14", "sigmoid_19"),
                    [f"blocks.0.layers.{i}.moe.router.weight" for i in range(4)], optimizer, depth)
    held = [Issue(pattern, use) for pattern, use in MOE_ISSUES[f"kimi_k3/{optimizer}"]]
    if optimizer == "adam":
        changes[("issues",)] = ([], held, KIMI_GROWN_AND_HELD)
    else:
        _, degenerate, reason = changes[("issues",)]
        refused = [Issue(ROUTE_UNSPLIT_ISSUE, f"route{f'_{i}' if i else ''}") for i in range(4)]
        changes[("issues",)] = ([], refused + degenerate + held, f"{reason}; {KIMI_UNSPLIT_AND_HELD}")
    return changes


CHANGED = {
    "two_heads_detached/sgd": {("params", "W_side"): (["n^-1", "n^-1"], ["n^(-1/2)", "n^-1"], STOP_GRADIENT),
                                ("uses", "W_side", "sigma"): ("n^-1", "n^(-1/2)", STOP_GRADIENT)},
    "two_heads_detached/adam": {("params", "W_side"): (["n^-1", "n^-1"], ["n^(-1/2)", "n^-1"], STOP_GRADIENT),
                                 ("uses", "W_side", "sigma"): ("n^-1", "n^(-1/2)", STOP_GRADIENT)},
    **{f"{model}/{opt}": _deepseek_changes(model, opt)
       for model in ("deepseek_v4", "deepseek_v41") for opt in ("adam", "muon")},
    **{f"{model}/{opt}": _kimi_changes(opt, model == "kimi_k3")
       for model in ("kimi_k3", "kimi_k3_residual") for opt in ("adam", "muon")},
}


def changed_paths(key: str) -> set[tuple[str, ...]]:
    old = OLD[key]["readings"]["spectral"]["engine"]
    new = DERIVED[key]["engine"]
    return _leaf_paths(old, new)


def _at(value, path):
    for part in path:
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


@pytest.mark.slow
@pytest.mark.parametrize("key", CASE_KEYS)
def test_derived_predictions_are_frozen(key):
    name, opt = key.rsplit("/", 1)
    case = {c.name: c for c in P.CASES}[name]
    got = P.snapshot(case.build(), P.OPTIMIZERS[opt], Assumptions(**case.assumptions))
    assert got == DERIVED[key]["engine"]


@pytest.mark.parametrize("key", sorted(DERIVED))
def test_every_change_from_the_preregistered_default_is_explained(key):
    ledger = CHANGED.get(key, {})
    assert changed_paths(key) == set(ledger), key
    old = OLD[key]["readings"]["spectral"]["engine"]
    new = DERIVED[key]["engine"]
    for path, (expected_old, expected_new, reason) in ledger.items():
        assert reason
        assert (_at(old, path), _at(new, path)) == (expected_old, expected_new), (key, path, reason)


@pytest.mark.parametrize("key", [k for k in sorted(DERIVED) if k.split("/")[0] in (
    "mlp_readout", "mlp_tanh_readout", "transformer_unembed", "transformer_head_dim_unembed")])
def test_readouts_keep_the_spectral_reading(key):
    """Engine finding 7: a readout's input change is built through its own transpose (it is the loss's only consumer),
    so the derived reading is the old default's, exponent for exponent; the 'independent' reading was not. Its only
    other changes are ledgered issues (`CHANGED`)."""
    assert changed_paths(key) == set(CHANGED.get(key, {})) <= {("issues",)}
    assert DERIVED[key]["engine"]["uses"] == OLD[key]["readings"]["spectral"]["engine"]["uses"]
    assert DERIVED[key]["engine"]["uses"] != OLD[key]["readings"]["independent"]["engine"]["uses"]


OLD_NOISE = "noise (shrinks like N^-1/2)"      # the uncalibrated 1.4x rule's label, replaced (findings 2026-10-25)
# Re-run (`propagation_prereg.py derived-tp`) after the particle-noise test was calibrated: the old rule's noise rows,
# real seed-random terms (A x's kept CLT fluctuation), now agree; the run also records the gradient rows `tp_rows`
# keeps since the record was made.
REGENERATED_TP = {"lora/sgd": {("delta", "y", 1), ("delta", "W_out", 1), ("delta", "y", 2), ("delta", "W_out", 2)}}
# Still recorded under the old rule: a re-run needs 48 replica seeds of ~7-minute transformer runs per entry.
STALE_NOISE = {"tied_unit_logits/sgd": {("delta", "unembed", 2)},
               "transformer_tied_head/sgd": {("delta", "unembed", 2)}}


@pytest.mark.parametrize("key", [k for k in sorted(DERIVED) if "tp" in DERIVED[k]])
def test_tensor_programs_limit_verdicts_are_the_defaults(key):
    """The limit's verdicts on the derived reading are the old default's, row for row (recorded, not re-run: a limit run
    takes minutes), except the re-run entries' rows in `REGENERATED_TP`; the 'independent' reading is refused by the
    limit (its logits grow like r^1/2) wherever it differed from the old default."""
    old = OLD[key]["readings"]["spectral"]["tp"]
    if key in REGENERATED_TP:
        before = {tuple(row[:3]): row for row in old if row[0] != "summary"}
        after = {tuple(row[:3]): row for row in DERIVED[key]["tp"] if row[0] != "summary"}
        assert before.keys() <= after.keys()
        changed = {k for k in before if before[k] != after[k]}
        assert changed == REGENERATED_TP[key]
        assert all(before[k][5] == OLD_NOISE and after[k][5] == "agree" for k in changed)
        assert {k[0] for k in after.keys() - before.keys()} == {"grad"}
    else:
        assert DERIVED[key]["tp"] == old
    independent = OLD[key]["readings"]["independent"]["tp"]
    if independent != old:
        assert any("grow like r^1/2" in str(row) or "limit of op kind" in str(row) for row in independent), key


def test_the_old_noise_label_remains_only_in_rows_not_re_run():
    """The derived section carries the old rule's noise label only in `STALE_NOISE` (the "old" section is the frozen
    pre-registration, the old engine's output)."""
    found = {key: {tuple(row[:3]) for row in entry["tp"] if row[5] == OLD_NOISE}
             for key, entry in DERIVED.items() if "tp" in entry}
    assert {key: rows for key, rows in found.items() if rows} == STALE_NOISE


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
    # R reads a = W^T c, c fixed-size: R's gradient reaches c only through finitely many sums, so a's change carries no
    # coordinate of R^T g (`solve._backward_sweep`'s cut) and R takes the CLT init 1 (a is n^-1/2), the TP limit's order
    **{f"tied_roundtrip/{optimizer}": {"R"} for optimizer in ("adam", "sgd", "muon")},
}


@pytest.mark.parametrize("key", sorted(POSTHOC_DERIVED))
def test_posthoc_changes_are_explained(key):
    old = POSTHOC_OLD[key]["readings"]["spectral"]["engine"]["params"]
    new = POSTHOC_DERIVED[key]["engine"]["params"]
    assert {name for name in new if old[name] != new[name]} == POSTHOC_CHANGED[key], NARROW_EXPERTS


# ----- the Tensor Programs limit on the rows where the derived reading differs or is new ---------------------------------

GQA_NAMES = ("ln_attn", "W_k", "W_v", "ln_f", "unembed")
# per case, the selected rows the limit refuses (quantity, name, step) and the read it cannot determine there
REFUSED = {
    "gqa_fixed_kv": ({("delta", n, s) for n in GQA_NAMES for s in (1, 2, 3)}
                     | {("grad", n, s) for n in GQA_NAMES for s in (1, 2)}
                     | {("grad", n, 0) for n in GQA_NAMES[:3]} | {("update", n, 1) for n in GQA_NAMES[:3]}
                     | {("update", n, s) for n in GQA_NAMES for s in (2, 3)},
                     "its input W_q: it vanishes with order 8: the gradient through it reads E ||x||^-2 and its particle "
                     "estimate E ||x||^-4, eps-dominated at order 8 or below and not sampled by the particles"),
    "two_heads_detached": ({("delta", "W_side", 3)}, "W_side@0 (change 3): no decided order"),
}


@pytest.mark.parametrize("name, weights", [("gqa_fixed_kv", ("W_k", "W_v")), ("two_heads_detached", ("W_side",))],
                         ids=["gqa_fixed_kv", "two_heads_detached"])
def test_the_limit_checks_the_derived_reading_where_it_differs_or_is_new(name, weights):
    """GQA's shared K / V over fixed kv heads (`expand`) and the stop-gradient head: the rows where the derived reading
    differs from the old one or is new. The Tensor Programs limit runs the graph (no op kind is refused), the named
    weights' first updates are among the selected rows, the rows it refuses are exactly `REFUSED`'s, each reporting
    refused for its stated read (GQA: q_norm's eps-dominated read, which the particles do not sample), and every other
    selected row agrees with the limit's order under SGD (without the particle-noise test no row is excused as noise)."""
    from tensor_engine.tp.compare import OPEN
    case = {c.name: c for c in P.CASES}[name]
    sizes = {"virtual": 64, "sample": 256} if "stream" in case.base_depth else {}
    reports = []
    rows = P.tp_rows(case, "sgd", Assumptions(**case.assumptions), robust=0,
                    inspect_rows=lambda selected, full: reports.append((selected, full)), **sizes)
    verdicts = [str(row[5]) for row in rows]
    assert not any(v.startswith("limit of op kind") for v in verdicts), verdicts[:1]
    ((selected, full),) = reports
    assert {("update", weight, 1) for weight in weights} <= {(r.quantity, r.name, r.step) for r in selected}
    expected, why = REFUSED[name]
    refused = [r for r in selected if r.kind == "refused"]
    assert {(r.quantity, r.name, r.step) for r in refused} == expected
    assert all(r.verdict.startswith(OPEN) and why in r.note for r in refused), [str(r) for r in refused]
    bad = [str(r) for r in selected if r.kind != "refused" and (r.kind, r.verdict) != ("agree", "agree")]
    assert bad == [], bad
    agreed = sum(r.verdict == "agree" for r in full)
    assert rows[-1] == ["summary", "all", 0, None, None, f"{agreed}/{len(full)} agree"]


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
