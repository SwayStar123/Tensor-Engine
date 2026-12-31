"""The derived propagation reading against the engine's pre-registered predictions.

`tests/golden/propagation_preregistered.json` holds, under "old", what the engine predicted for the cases of
`tests/propagation_cases.py` BEFORE the reading was derived (committed first, before any rule changed: git holds its
date): the exponents at every contraction under the old default 'spectral' reading and under the opt-in 'independent'
one, the Tensor Programs limit's verdicts under each, and measured width slopes where the graph executes. Under
"derived" it holds the same snapshot of the derived reading.

* the derived predictions are frozen (a rule change that moves one is a finding to be recorded, not a patch: an
  amendment in `AMENDED`, with its reason; the record keeps the frozen value);
* every prediction the derivation changed from the old default is listed here with its explanation, and nothing else
  changed (`CHANGED`);
* the readings the old engine could be configured with disagree exactly where the derivation says the choice matters.
"""

import copy

import pytest

from tensor_engine import Assumptions, Mono, derive_for
from tests import propagation_cases as P
from tests.propagation_prereg_shared import (CASE_KEYS, DATA, DERIVED, MOE_ISSUES, OLD, Issue)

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
EXPERT_STEP = ("an expert's change is read on the stacked rows its gradient reaches (k x n/granularity = n, "
               "`grouped.PROPAGATION_FAN_OUT`): no contraction, so its init is n^-1/2; Muon's step reads the member's "
               "n x n/granularity fans, granularity^-1/2 n^-1/2")
HEAD_STACK = ("a per-head stack's change is read on its stacked rows (heads x head_dim = n, "
              "`grouped.PROPAGATION_FAN_OUT`): no contraction, so LINEAR_INIT_FORWARD's n^-1/2 and no use row")
ROUTER_VANISHES = ("under orthogonalised updates the router's joint rule is not returned (the residual streams do not "
                   "settle): it keeps its per-axis product, at which its output change vanishes "
                   "where width and the experts grow together, a degenerate read the derivation reports")
ROUTER_ISSUE = ("degenerate: act {} reads its input {} below its own O(1) scale on the ray experts=1, width=1: the read "
                "(trained: init scale or change) max(experts^(-1/2) granularity^(-1/2), n^(-1/2)) vanishes there")
ROUTER_SELECTED = ("a polar router step reads its selected rows (claims.SELECTED_RMS, `POLAR_ROUTER_ROWS`): its mu "
                   "gains experts^-1/2")
MUON_HELD = "the routers' crossed inits are held as under Adam"
# the atlas of the floated inits is not certified within its budget, so the routers' crossed inits are held
# (`Checked.HELD`); the earlier capped-share issues are gone (the uses are read coarsened, and stated)
HELD = ("the routers' crossed inits held (`MOE_ISSUES`; held on the floated atlas's work budget, before the coupled "
        "derivation is evaluated)")

# the coupled rules' evaluation does not settle (the stream's gradients grow every sweep)
KIMI_HELD = "DeepSeek's `HELD` on K3's routers"

ROUTER_FAN_OUT = "routed_linear expands the router fan_out from experts to experts*granularity"
ROUTER_GRAD = ("the router backward contraction averages the granularity routes, adding granularity^-1 to its "
               "L^-1 experts^-1/2 gradient")
DEPTH_STACK = ("a depth stack is a residual stream read over n (Block AttnRes takes its pre-norm twin's depth rule): "
               "its block writers take the stream's L^-1, and the norms after its reads read L^-1, degenerate on depth=1 "
               "(open: whether the stream gauge should move the branch's L^-1 onto the start)")
DEPTH_NORM_ISSUE = ("degenerate: norm {} reads its input {} below its own O(1) scale on the ray depth=1: the read "
                    "(trained: init scale or change) L^-1 vanishes there")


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
            changes[("params", router)] = (["n^-1", "n^-1"], ["n^-1", "experts^(-1/2) n^-1"], ROUTER_SELECTED)
            changes[("uses", router, "mu")] = ("n^-1", "experts^(-1/2) n^-1", ROUTER_SELECTED)
            changes[("uses", router, "output_delta")] = ("1", "max(experts^(-1/2) granularity^(-1/2), n^(-1/2))",
                                                         ROUTER_VANISHES)
    if optimizer == "muon":
        changes[("issues",)] = ([], [ROUTER_ISSUE.format(op, router) for op, router in zip(ops, routers)], ROUTER_VANISHES)


def _no_longer_contractions(changes, key, names, reason):
    """Every pre-registered leaf of the uses ``names``, gone: they are no contractions."""
    old = OLD[key]["readings"]["spectral"]["engine"]["uses"]
    for name in names:
        for field, value in old[name].items():
            changes[("uses", name, field)] = (value, None, reason)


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
        if optimizer == "muon":
            _record(changes, ("params",), params[:2], ["n^(-1/2)", "n^(-1/2)"],
                    ["n^(-1/2)", "granularity^(-1/2) n^(-1/2)"], EXPERT_STEP)
        down_old = [prefix + "n^(-1/2)", prefix + ("n^-1" if optimizer == "adam" else "n^(-1/2)")]
        down_new = [prefix + "granularity^(1/2) n^(-1/2)",
                    ("min(L^-1 granularity^(1/2) n^(-1/2), L^-1 granularity n^-1)" if optimizer == "adam"
                     else prefix + "granularity^(1/2) n^(-1/2)")]
        changes[("params", params[2])] = (down_old, down_new, EXPERT_PARAM)
    _router_changes(changes, ("sqrt_softplus", "sqrt_softplus_1"), [f"{body}.router.weight" for body in experts],
                    optimizer)
    for name in collapses:
        changes[("uses", name, "grad")] = ("1", "L^-1", COLLAPSE)
    if optimizer == "adam":
        changes[("issues",)] = ([], [Issue(pattern, use) for pattern, use in MOE_ISSUES[f"{version}/adam"]],
                                HELD)
    if optimizer == "muon":
        old, new, reason = changes[("issues",)]
        held = [Issue(pattern, use) for pattern, use in MOE_ISSUES[f"{version}/adam"]]
        changes[("issues",)] = (old, new + held, f"{reason}; {MUON_HELD}")
    return changes


# the per-head stacks: layers 0-2, then layer 3 (MLA)
KIMI_STACKS, KIMI_MLA_STACKS = ("wk", "wq", "wv"), ("wq_b",)


def _kimi_changes(optimizer, stacked):
    """``stacked``: the depth-stack replica (kimi_k3), whose block writers and norms follow `DEPTH_STACK`."""
    changes = {}
    key = f"{'kimi_k3' if stacked else 'kimi_k3_residual'}/{optimizer}"
    for i, stacks in ((0, KIMI_STACKS), (1, KIMI_STACKS), (2, KIMI_STACKS), (3, KIMI_MLA_STACKS)):
        names = [f"blocks.0.layers.{i}.mixer.{name}" for name in stacks]
        _record(changes, ("params",), names, ["n^-1", "n^-1"], ["n^(-1/2)", "n^-1"], HEAD_STACK)
        _no_longer_contractions(changes, key, names, HEAD_STACK)
    for i in range(4):
        body = f"blocks.0.layers.{i}.moe"
        narrow_old = ["n^(-1/2)", "n^-1" if optimizer == "adam" else "n^(-1/2)"]
        if optimizer == "muon":
            _record(changes, ("params",), [f"{body}.w_gate", f"{body}.w_in"], narrow_old,
                    ["n^(-1/2)", "granularity^(-1/2) n^(-1/2)"], EXPERT_STEP)
        wide_new = ["granularity^(1/2) n^(-1/2)",
                    "min(granularity^(1/2) n^(-1/2), granularity n^-1)" if optimizer == "adam"
                    else "granularity^(1/2) n^(-1/2)"]
        changes[("params", f"{body}.w_out")] = (narrow_old, wide_new, EXPERT_PARAM)
        if stacked:
            writers = [f"blocks.0.layers.{i}.mixer.{'wo' if i == 3 else 'o_proj'}.weight", f"{body}.shared.0.w2.weight",
                       f"{body}.shared.1.w2.weight", f"{body}.w_up.weight"]
            _record(changes, ("params",), writers, narrow_old, [f"L^-1 {value}" for value in narrow_old], DEPTH_STACK)
    _router_changes(changes, ("sigmoid_2", "sigmoid_8", "sigmoid_14", "sigmoid_19"),
                    [f"blocks.0.layers.{i}.moe.router.weight" for i in range(4)], optimizer)
    held = [Issue(pattern, use) for pattern, use in MOE_ISSUES[key]]
    reads = [f"blocks.0.layers.{i}.norm{j}.weight" for i in range(4) for j in (1, 2)] + ["norm.weight"]
    norms = ([DEPTH_NORM_ISSUE.format(name, f"depth_read{f'_{k}' if k else ''}") for k, name in enumerate(reads)]
             if stacked else [])
    if optimizer == "adam":
        changes[("issues",)] = ([], norms + held, f"{KIMI_HELD}{f'; {DEPTH_STACK}' if stacked else ''}")
    else:
        _, routers, reason = changes[("issues",)]
        degenerate = [issue for i, router in enumerate(routers) for issue in (*norms[2 * i:2 * i + 2], router)]
        changes[("issues",)] = ([], degenerate + norms[8:] + held,
                                f"{reason}; {MUON_HELD}{f'; {DEPTH_STACK}' if stacked else ''}")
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


# ----- amendments: a later rule change that moved a frozen prediction (a recorded finding; the record is never rewritten)

NON_LAZY_TIED = ("8566d08bf5: the non-lazy exact check reads an attained-compared row's attained terms, so it excludes "
                 "the frozen point (W init n^-1/2: the tied uses' attained change below the forward's); non-lazy along "
                 "width takes W's init n^-1")
FLAT_ROUTED_GROWN = ("a routed output's built change is read on its selected rows (`SELECTED_BUILT_ROWS`; under Muon also "
                     "the flat router's grown backward at its operator norm), so the coupled evaluation settles and "
                     "W_router's crossed init floats to sqrt(k) / n (findings 2026-12-31)")
CROSSED_ROUTER = "min(granularity^(1/2) n^-1, n^(-1/2))"
# The amended point is sufficient, not forced. With W at n^-1/2 the whole changes of Wt and
# Wf reach their inits (n^-1/2 and 1); only the witnessed parts fall short. The original prediction
# therefore holds without a pin. Keep the amended ledger as the stronger, explicitly pinned control.
TIED_INIT_CONTROL = {f"tied_roundtrip/{opt}": {"W": Mono.of(width=-1)} for opt in ("adam", "muon", "sgd")}
# key -> (reason, {path: (frozen, amended)})
AMENDED = {
    **{f"tied_roundtrip/{opt}": (NON_LAZY_TIED, {
    ("params", "R"): (["1", "n^(-1/2)"], ["1", "1"]),
    ("params", "W"): (["n^(-1/2)", "n^-1"], ["n^-1", "n^-1"]),
    ("uses", "R", "grad"): ("n^(-1/2)", "n^-1"),
    ("uses", "R", "input_delta"): ("n^(-1/2)", "n^-1"),
    ("uses", "R", "mu"): ("n^(-1/2)", "1"),
    ("uses", "W", "sigma"): ("n^(-1/2)", "n^-1"),
    ("uses", "Wf", "input_delta"): ("n^(-1/2)", "n^-1"),
    ("uses", "Wf", "output_delta"): ("1", "n^-1"),
    ("uses", "Wf", "sigma"): ("n^(-1/2)", "n^-1")}) for opt in ("adam", "muon", "sgd")},
    **{f"moe_granularity/{opt}": (FLAT_ROUTED_GROWN, {
    ("issues",): (["W_router's init is held at n^-1, the product of its per-axis rules (W_router: every crossed fan's "
                   "init: held, as the coupled derivation leaves the built shares oscillating between envelopes): below "
                   "the largest init its uses' fans keep stable, min(experts^(1/2) granularity^(1/2) n^-1, n^(-1/2)) "
                   "(`solve._crossed_fans`), by at most min(experts^(1/2) granularity^(1/2), n^(1/2)) on the rays where "
                   "its fans grow on different axes together; another binding row can hold its joint maximal init "
                   "lower, which is not derived"], []),
    ("params", "W_router"): (["n^-1", mu], [CROSSED_ROUTER, mu]),
    ("uses", "W_router", "sigma"): ("n^-1", CROSSED_ROUTER)})
      for opt, mu in (("adam", "n^-1"), ("muon", "min(experts^(-1/2) n^(-1/2), granularity^(1/2) n^-1)"),
                      ("sgd", "n^-1"))}}


def amended(key: str, frozen: dict) -> dict:
    """``frozen`` with ``AMENDED[key]`` applied, each amendment checked to replace its frozen value by another."""
    reason, ledger = AMENDED.get(key, ("", {}))
    out = copy.deepcopy(frozen)
    for path, (before, after) in ledger.items():
        assert reason and _at(frozen, path) == before != after, (key, path)
        parent = out
        for part in path[:-1]:
            parent = parent[part]
        parent[path[-1]] = after
    return out


def test_every_amendment_is_of_a_frozen_entry():
    assert AMENDED.keys() <= DERIVED.keys() | DATA["derived_posthoc"].keys()


@pytest.mark.parametrize("key", CASE_KEYS)
def test_derived_predictions_are_frozen(key):
    name, opt = key.rsplit("/", 1)
    case = {c.name: c for c in P.CASES}[name]
    got = P.snapshot(case.build(), P.OPTIMIZERS[opt], Assumptions(**case.assumptions))
    assert got == amended(key, DERIVED[key]["engine"])


@pytest.mark.parametrize("key", sorted(DERIVED))
def test_every_change_from_the_preregistered_default_is_explained(key):
    ledger = CHANGED.get(key, {})
    assert changed_paths(key) == set(ledger), key
    old = OLD[key]["readings"]["spectral"]["engine"]
    new = DERIVED[key]["engine"]
    for path, (expected_old, expected_new, reason) in ledger.items():
        assert reason
        assert (_at(old, path), _at(new, path)) == (expected_old, expected_new), (key, path, reason)


@pytest.mark.parametrize("optimizer", ["adam", "muon"])
def test_attnres_takes_its_pre_norm_twins_rules(optimizer):
    """A depth stack is a residual stream read over n: every parameter Kimi K3's AttnRes replica
    shares with its plain residual twin has the twin's frozen init and lr, its block writers' L^-1 included."""
    stacked, residual = (DERIVED[f"{model}/{optimizer}"]["engine"]["params"]
                         for model in ("kimi_k3", "kimi_k3_residual"))
    names = stacked.keys() & residual.keys()
    assert residual["blocks.0.layers.0.mixer.o_proj.weight"][1].startswith("L^-1 ")
    assert names and {name: stacked[name] for name in names} == {name: residual[name] for name in names}


@pytest.mark.parametrize("key", [k for k in sorted(DERIVED) if k.split("/")[0] in (
    "mlp_readout", "mlp_tanh_readout", "transformer_unembed", "transformer_head_dim_unembed")])
def test_readouts_keep_the_spectral_reading(key):
    """A readout's input change is built through its own transpose (it is the loss's only consumer),
    so the derived reading is the old default's, exponent for exponent; the 'independent' reading was not. Its only
    other changes are ledgered issues (`CHANGED`)."""
    assert changed_paths(key) == set(CHANGED.get(key, {})) <= {("issues",)}
    assert DERIVED[key]["engine"]["uses"] == OLD[key]["readings"]["spectral"]["engine"]["uses"]
    assert DERIVED[key]["engine"]["uses"] != OLD[key]["readings"]["independent"]["engine"]["uses"]


OLD_NOISE = "noise (shrinks like N^-1/2)"      # the uncalibrated 1.4x rule's label, replaced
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
NARROW_EXPERTS = ("gate / up narrow along granularity, but their change is read on the stacked rows the gradient "
                  "reaches (k x ff = n, `grouped.PROPAGATION_FAN_OUT`): no contraction, so they take the CLT init "
                  "n^-1/2, not the old reading's granularity^-1/2 n^-1/2")


@pytest.mark.parametrize("key", sorted(POSTHOC_DERIVED))
def test_posthoc_derived_predictions_are_frozen(key):
    case = {c.name: c for c in P.POSTHOC}[key.split("/")[0]]
    optimizer = P.OPTIMIZERS[key.split("/")[1]]
    got = P.snapshot(case.build(), optimizer, Assumptions(), ())
    frozen = POSTHOC_DERIVED[key]["engine"]
    if key in TIED_INIT_CONTROL:
        assert got == frozen
        got = P.read_snapshot(derive_for(case.build(), optimizer, init=TIED_INIT_CONTROL[key]))
    assert got == amended(key, frozen)


# Besides NARROW_EXPERTS, under Muon the router's mu is min(experts^(-1/2) n^(-1/2), granularity^(1/2) n^-1) (a polar
# step reads its selected rows, `ROUTER_SELECTED`) and its crossed init is held at n^-1 (the evaluation did not settle;
# it floats since, `AMENDED`).
POSTHOC_CHANGED = {
    "moe_granularity/adam": {"W_gate", "W_up"},
    "moe_granularity/sgd": {"W_gate", "W_up"},
    "moe_granularity/muon": {"W_gate", "W_up", "W_router"},
    # R reads a = W^T c, c fixed-size: R's gradient reaches c only through finitely many sums, so a's change carries no
    # coordinate of R^T g (`solve._backward_sweep`'s cut) and R takes the CLT init 1, the TP limit's order. Frozen
    # with a at n^-1/2. AMENDED keeps the stronger n^-1 choice as a separate pinned control.
    **{f"tied_roundtrip/{optimizer}": {"R"} for optimizer in ("adam", "sgd", "muon")},
}


@pytest.mark.parametrize("key", sorted(POSTHOC_DERIVED))
def test_posthoc_changes_are_explained(key):
    old = POSTHOC_OLD[key]["readings"]["spectral"]["engine"]["params"]
    new = POSTHOC_DERIVED[key]["engine"]["params"]
    assert {name for name in new if old[name] != new[name]} == POSTHOC_CHANGED[key], NARROW_EXPERTS


# ----- the Tensor Programs limit on the rows where the derived reading differs or is new ---------------------------------

# per case, the selected rows the limit refuses (quantity, name, step) and the read it cannot determine there (GQA:
# none, its q_norm's eps kept in the limit bounding every derivative, `norm._tail_guard`, `FIXED_EPS_PARTICLES`)
REFUSED = {
    "gqa_fixed_kv": (set(), ""),
    "two_heads_detached": ({("delta", "W_side", 3)}, "W_side@0 (change 3): no decided order"),
}


@pytest.mark.parametrize("name, weights", [("gqa_fixed_kv", ("W_k", "W_v")), ("two_heads_detached", ("W_side",))],
                         ids=["gqa_fixed_kv", "two_heads_detached"])
def test_the_limit_checks_the_derived_reading_where_it_differs_or_is_new(name, weights):
    """GQA's shared K / V over fixed kv heads (`expand`) and the stop-gradient head: the rows where the derived reading
    differs from the old one or is new. The Tensor Programs limit runs the graph (no op kind is refused), the named
    weights' first updates are among the selected rows, the rows it refuses are exactly `REFUSED`'s, each reporting
    refused for its stated read (GQA: none), and every other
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

@pytest.mark.parametrize("opt", ["sgd", "adam"])
@pytest.mark.parametrize("name", [c.name for c in (*P.CASES, *P.POSTHOC)])
def test_the_share_iteration_ends_at_one_fixed_point_from_every_start(name, opt):
    """Whole change built, nothing built, and a weak share (n^-1/4 everywhere) reach the same shares and the same
    parameterization, with no 'did not settle' issue, for every case of the study (the frontier replicas: run offline,
    three starts, Adam and Muon: the same; the draft)."""
    from fractions import Fraction

    from tensor_engine import Mono, Propagation
    from tensor_engine.provenance import memoized

    case = {c.name: c for c in (*P.CASES, *P.POSTHOC)}[name]
    iio = ("depth",) if name not in {c.name for c in P.POSTHOC} else ()
    starts = {"whole": Propagation(), "nothing": Propagation(default=None),
              "weak": Propagation(default=Mono.of(width=Fraction(-1, 4)))}
    ends = {}
    for label, start in starts.items():
        graph = case.build()
        # derived_from enters _derive directly. Give each start derive_for's own empty-init provenance memo.
        with memoized({}):
            d = P.derived_from(graph, P.OPTIMIZERS[opt], start, Assumptions(**case.assumptions), iio)
        ends[label] = (str(d.assumptions.propagation), {n: (str(r.sigma), str(r.mu)) for n, r in d.params.items()},
                       tuple(d.issues))
    assert ends["whole"] == ends["nothing"] == ends["weak"], ends
    assert ends["whole"][2] == ()
