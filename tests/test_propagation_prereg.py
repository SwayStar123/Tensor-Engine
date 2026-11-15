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

import re

import pytest

from tensor_engine import Assumptions
from tests import propagation_cases as P
from tests.propagation_prereg_shared import CASE_KEYS, DATA, DERIVED, OLD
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
# why the routed experts' inputs (and, on V4.1, the other listed uses) are read as the whole change built under Adam
SHARES_PINNED = {
    "deepseek_v41": ("not re-derived on this branch (its regeneration did not finish within 2 hours, 2026-11-15): the "
                     "row is master's, where these uses' built-part evaluations outgrew `exponents.MAX_MONOMIALS` "
                     "(33-38 monomials) and were read as the whole change built (the operator-norm bound), the expert "
                     "inputs' init gaining granularity^-1/2 (LINEAR_INIT_FORWARD); the indexers keep their None share"),
    "deepseek_v4": ("the routed experts' input shares at the fixed point are above their per-axis products where n and "
                    "g grow together, where their held inits read them at that product: the fixed point violated O(1) "
                    "desiderata there, so they are pinned at the whole change built (`provenance.under_read`; findings "
                    "2026-11-15 'Held inits under-read joint built shares'), the expert inputs' init gaining "
                    "granularity^-1/2 (LINEAR_INIT_FORWARD); master pinned them as their evaluations outgrew the scale "
                    "cap, now budgeted (`provenance._relative`); the indexers keep their None share"),
}


# #169 (ed320f8): a linear-in-gradient step sized at one gradient scale is reported not maximal where the other
# is larger
STEP_SIZED_ISSUE = re.compile(r"(\S+)'s step, linear in its gradient, is sized at the larger of its training-scale "
                              r"gradient .+ and init-scale one .+ \(`ParamResult\.grad_peak`\), so it is below its "
                              r"derived update (?:at init|in training) by .+ on the rays where that ratio is below 1")
STEP_SIZED = ("#169 reports an SGD step sized at the larger of its training- and init-scale gradients as not maximal "
              "where the other is larger (`solve`, `ParamResult.grad_peak`): a new issue, no exponent changes")
# the uses #169 reports, in issue order
STEP_SIZED_USES = {
    "gqa_fixed_kv/sgd": ("ln_attn", "W_q", "W_k", "W_v", "q_norm", "k_norm", "W_o"),
    "gqa_head_dim/sgd": ("W_q", "W_k", "q_norm", "k_norm"),
    "shared_qk_head_dim/sgd": ("W_q",),
    "tied_unit_logits/sgd": ("q_norm", "k_norm"),
    "transformer_head_dim_unembed/sgd": ("W_q", "W_k", "q_norm", "k_norm"),
    "transformer_tied_blocks/sgd": ("q_norm", "k_norm"),
    "transformer_tied_head/sgd": ("q_norm", "k_norm"),
    "transformer_unembed/sgd": ("q_norm", "k_norm"),
}
# DeepSeek / Adam's issues: V4's (master reports them too: re-run 2026-11-15), V4.1's master row's capped uses
GROWN_MAP_ISSUE = re.compile(r"(\S+): its sign update's RMS operator norm outgrows its tested gain "
                             r"\(claims\.NORMALIZED_UPDATE_OPERATOR's floor\), so `grown-map near identity` at that "
                             r"gain is false and the stream's grown-map response is not certified")
HELD_INIT_ISSUE = re.compile(r"(\S+)'s init is held at n\^-1, the product of its per-axis rules \(\1: every crossed "
                             r"fan's init: held, as the coupled derivation fails its evaluation at the returned rules "
                             r".+\): below the largest init its uses' fans keep stable, .+ which is not derived")
CAPPED_ISSUE = re.compile(r"the built shares of the changes read by (\S+) are not derived \(a reduced scale of \d+ "
                          r"monomials \(more than 32\)\): read as the whole change built \(the operator-norm bound\)")
DEEPSEEK_ISSUES = {
    "deepseek_v4": ([(GROWN_MAP_ISSUE, f"blocks.0.moe{i}.body.{w}") for i in (1, 2) for w in ("w_up", "w_gate")]
                    + [(HELD_INIT_ISSUE, f"blocks.0.moe{i}.body.router.weight") for i in (1, 2)],
                    "master's engine reports these too (re-run 2026-11-15; its recorded row predates them): the "
                    "experts' sign updates outgrow their tested gain (`solve._grown_operator_issues`, task 114a), and "
                    "the coupled derivation fails its evaluation, so the routers' crossed inits are held "
                    "(`Checked.HELD`); master's capped-share issues are gone (the uses are pinned and stated instead)"),
    "deepseek_v41": ([(CAPPED_ISSUE, use) for use in (
        "enc.0.moe.body.router.weight", "enc.0.moe.body.w_gate", "enc.0.moe.body.w_up", "enc_collapse.fn.weight",
        "wkv_global.weight", "dec.0.attn.body.wkv.weight", "dec.0.moe.body.router.weight", "dec.0.moe.body.w_gate",
        "dec.0.moe.body.w_up")], SHARES_PINNED["deepseek_v41"]),
}


class _Issue:
    """Equal to an issue matching ``pattern`` whose first group is ``use``."""
    __hash__ = None

    def __init__(self, pattern, use):
        self.pattern, self.use = pattern, use

    def __eq__(self, issue):
        match = self.pattern.fullmatch(issue) if isinstance(issue, str) else None
        return match is not None and match[1] == self.use

    def __repr__(self):
        return f"_Issue({self.use!r})"


ROUTER_FAN_OUT = "routed_linear expands the router fan_out from experts to experts*granularity"
ROUTER_GRAD = ("the router backward contraction averages the granularity routes, adding granularity^-1 to its "
               "L^-1 experts^-1/2 gradient")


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


def _router_changes(changes, ops, routers, optimizer):
    """``ops``: the activations reading the routers, in issue order."""
    for router in routers:
        changes[("uses", router, "fan_out")] = ("experts", "experts granularity", ROUTER_FAN_OUT)
        changes[("uses", router, "grad")] = ("L^-1 experts^(-1/2)", "L^-1 experts^(-1/2) granularity^-1", ROUTER_GRAD)
        if optimizer == "muon":
            changes[("uses", router, "output_delta")] = ("1", "max(experts^(-1/2) granularity^(-1/2), n^(-1/2))",
                                                         ROUTER_VANISHES)
    if optimizer == "muon":
        changes[("issues",)] = ([], [ROUTER_ISSUE.format(op, router) for op, router in zip(ops, routers)], ROUTER_VANISHES)


def _expert_use_leaves(changes, names, optimizer):
    values = {
        "fan_in": (None, "n"),
        "fan_out": (None, "granularity^-1 n"),
        "input_delta": (None, "1"),
        "output_delta": (None, "1"),
        "sigma": (None, "granularity^(-1/2) n^(-1/2)"),
        "grad": (None, ("min(L^-1 experts^(-1/2) granularity^(-1/2) n^(-1/2), "
                         "L^-1 experts^(-1/2) n^-1)" if optimizer == "adam"
                        else "L^-1 experts^(-1/2) n^-1")),
        "mu": (None, "n^-1" if optimizer == "adam" else "granularity^(-1/2) n^(-1/2)"),
    }
    for name in names:
        local = {**values, "input": (None, None), "param": (None, name)}
        for field, (old, new) in local.items():
            changes[("uses", name, field)] = (old, new, EXPERT_USE_REASONS[field])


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
    capped = SHARES_PINNED[version] if optimizer == "adam" else None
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
        issues, reason = DEEPSEEK_ISSUES[version]
        changes[("issues",)] = ([], [_Issue(pattern, use) for pattern, use in issues], reason)
    if optimizer == "muon":     # the mixers in graph order, with their slices' first getitem
        mixers = (zip(("csa", "moe1", "hca", "moe2"), (2, 27, 32, 53)) if version == "deepseek_v4"
                  else zip(("enc.0.attn", "enc.0.moe", "dec.0.attn", "dec.0.moe"), (2, 27, 34, 57)))
        prefix = "blocks.0." if version == "deepseek_v4" else ""
        old, new, reason = changes[("issues",)]
        stated = [ROW_BLOCK_ISSUE.format(f"{prefix}{layer}.hc", i, i + 1, i + 2, i) for layer, i in mixers]
        changes[("issues",)] = (old, new + stated, f"{reason}; {ROW_BLOCKS}")
    return changes


def _kimi_changes(optimizer):
    changes = {}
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
        _expert_use_leaves(changes, names, optimizer)
        for name in names:
            changes[("uses", name, "input")] = (None, f"{body}.w_down.weight", EXPERT_USE_REASONS["input"])
    _router_changes(changes, ("sigmoid_2", "sigmoid_8", "sigmoid_14", "sigmoid_19"),
                    [f"blocks.0.layers.{i}.moe.router.weight" for i in range(4)], optimizer)
    return changes


CHANGED = {
    "two_heads_detached/sgd": {("params", "W_side"): (["n^-1", "n^-1"], ["n^(-1/2)", "n^-1"], STOP_GRADIENT),
                                ("uses", "W_side", "sigma"): ("n^-1", "n^(-1/2)", STOP_GRADIENT)},
    "two_heads_detached/adam": {("params", "W_side"): (["n^-1", "n^-1"], ["n^(-1/2)", "n^-1"], STOP_GRADIENT),
                                 ("uses", "W_side", "sigma"): ("n^-1", "n^(-1/2)", STOP_GRADIENT)},
    **{f"{model}/{opt}": _deepseek_changes(model, opt)
       for model in ("deepseek_v4", "deepseek_v41") for opt in ("adam", "muon")},
    **{f"{model}/{opt}": _kimi_changes(opt)
       for model in ("kimi_k3", "kimi_k3_residual") for opt in ("adam", "muon")},
    **{key: {("issues",): ([], [_Issue(STEP_SIZED_ISSUE, use) for use in uses], STEP_SIZED)}
       for key, uses in STEP_SIZED_USES.items()},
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

@pytest.mark.parametrize("name", ["gqa_fixed_kv", "two_heads_detached"])
def test_the_limit_checks_the_derived_reading_where_it_differs_or_is_new(name):
    """GQA's shared K / V over fixed kv heads (`expand`) and the stop-gradient head: the rows where the derived reading
    differs from the old one or is new. The Tensor Programs limit runs the graph (no op kind is refused) and the derived
    reading's exponents agree with the limit's order at every row under SGD (a verdict other than 'agree' / the known
    zero-from-step-2 notes fails; without the particle-noise test, whose seed pairs would multiply the run's cost, no
    row is excused as noise)."""
    case = {c.name: c for c in P.CASES}[name]
    from tensor_engine import Assumptions
    rows = P.tp_rows(case, "sgd", Assumptions(**case.assumptions), robust=0, **({"virtual": 64, "sample": 256}
                                                                             if "stream" in case.base_depth else {}))
    verdicts = [str(row[5]) for row in rows]
    assert not any(v.startswith("limit of op kind") for v in verdicts), verdicts[:1]
    bad = [v for v in verdicts if not (v == "agree" or "agree" in v or "exactly zero" in v)]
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
