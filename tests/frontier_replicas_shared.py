"""Helpers of the frontier-replica test files (`tests/test_frontier_replicas*.py`).

One file would take over an hour, and `--dist loadfile` runs a file on one worker, so the frontier derivations (minutes
each) are split over files; the traces are cached per process and handed out as copies, and a file's derivations are
held one at a time (`tests.cached.single`; the tests reading one carry its ``shares`` mark, so they run together). A
(model, optimizer) is derived in the file its cases are sharded to, and its frozen prereg prediction
(`tests/golden/propagation_preregistered.json`) is read from that derivation. `shard` assigns a case, or a model, to
the file that runs it (`SHARDS`; anything unlisted runs in the main file `test_frontier_replicas.py`), and
`define_tests` defines each file's per-case tests from `CASES` / `REPLICAS`, so every case runs in exactly one file.

``--replicas`` picks the tier (the ``replica_tier`` fixture): the full replicas (`REPLICAS`, integration trains) or the
reduced ones (`REDUCED`, task PRs: every sublayer kind of a block once). Assertions on the full replicas' exact
configuration are ``full_replica``; their reduced counterparts generate the expectation from the replica's own graph.

The structural bugs the full replicas found, each reverted by hand in a scratch worktree (2026-11-03). Per class:
the commit that introduced the reverted code (`git log origin/master -S`), the failing test, and the outcome (fails on
the reduced and the full tier unless noted):
* Muon's flat structure kept the whole-matrix bound over a routed output: d03493463 (removed the `!= Structure.FLAT`
  exclusion; rulelang form 956453e05 #43): `test_replica_issues_are_exactly_the_known_degenerate_reads[kimi_k3-muon]`.
* router nondegeneracy is not coordinatewise, the joint ray experts = width (findings_log 2026-10-14): 43552b8e6 #19
  (`_vanishing_ray`, reverted to axes alone): the same test.
* coupled envelopes are returned only if their exact evaluation is clean: b253b86dc #10 (`_at_returned_rules`, reverted
  to always return them): the same test.
* built shares jumping inside the cone are bounded at a checked pre-fixed point (task 132; per axis from b253b86dc #10
  until then, the stream's interior-sweep stop unbounded before): `test_replica_issues_...[deepseek_v4-adam]` (the
  40-monomial share; not re-run against the bound).
* positive-eps Sinkhorn, eps at the inverse composed depth: 2c05734ed #22 (`_eps_scale`, reverted to width-constant):
  `test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate[deepseek_v4-adam]`.
* every instance of a loss is a liveness root: b40ff1fcf #33 (reverted to the last instance only):
  `test_every_layers_indexer_is_live_through_its_own_objective` (V4 and V4.1).
* the Sinkhorn copied-stream defect is zero only at eps = 0: 06c3ddbba (`copy_backward`'s eps > 0 condition, reverted to
  exact): `test_shared_parameters_have_the_frozen_full_predictions[deepseek_v4/adam]` (full tier:
  `test_derived_predictions_are_frozen`). Reverting only `Sinkhorn.fixed_sums` (2c05734ed #22) fails no replica test.
* expert granularity and partial RoPE: 8a767bc12 (replica-model code, reverted at model level: granularity ignored, RoPE
  on the whole head): `test_every_advertised_replica_axis_changes_the_model` and
  `test_deepseek_attention_partial_rope_logits_and_output_match_reference`, which do not read the tier's trace. NOT
  reproduced: the engine's granularity fan rule (`constants.py`) was not reverted, so the reduced replicas' coverage
  of it is unverified.
Transitions the reduced replicas drop, covered by the full tier only: V4's MoE after HCA (`hca_moe=False`) and K3's
KDA -> KDA stacking (`kda_layers=1`); no reduced test fails for either.
Only the full block reproduces the size-driven blow-ups (normal-form Cartesian choices, 200-sweep coupled envelopes),
so the full tier runs at every integration train."""
import re

import pytest
import torch

from tensor_engine import derive_for
from tensor_engine.assumptions import Checked, NotDerived
from tensor_engine.exponents import ONE, Mono, ray_label
from tensor_engine.frontend import trace
from tensor_engine.geometry import PRESETS
from tensor_engine.parameterization import parameterize
from tensor_engine.provenance import contractions
from tensor_engine.solve import upstream_ops, upstream_params

from experiments.frontier_rules import OPTIMIZERS, cases
from experiments.models.frontier import REDUCED, REPLICAS
from tests.cached import cache, copied, single
from tests.propagation_cases import read_snapshot
from tests.propagation_prereg_shared import DERIVED, FRONTIER_KEYS, GROWN_MAP_ISSUE, MOE_ISSUES, Issue
from tests.test_mhc_depth import (assert_mhc_row_steps, behind_sinkhorns, mhc_projections,
                                  mixing_logits, upper_gradients)


def registry(tier):
    return {"full": REPLICAS, "reduced": REDUCED}[tier]


@copied
def traced(model, tier):
    rep = registry(tier)[model]
    torch.manual_seed(0)
    return trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"},
                 axes=rep.trace_axes)


@single
def rules(model, optimizer, tier):
    """The derivation and its rules, shared by their readers (none mutates them; a full replica's certificates are too
    large to copy per test or keep several of)."""
    opt = OPTIMIZERS[optimizer]
    d = derive_for(traced(model, tier).graph, opt)
    gauge = PRESETS["hyperp"].gauge if optimizer == "hyperp" else PRESETS["mup"].gauge
    return d, parameterize(d, opt, gauge)


_LAYER = re.compile(r"(.*\blayers\.)(\d+)(\..*)")


def reading(model, optimizer):
    """The ``shares`` mark of a test reading the derivation of (model, optimizer) (no tier: a run derives one, the
    tier-"full" readers being ``full_replica``)."""
    return pytest.mark.shares(model, optimizer)


@cache
def module_names(model, tier):
    """The engine names of the replica module's parameters."""
    rep, t = registry(tier)[model], traced(model, tier)
    return frozenset(t.engine_name(n) for n, _ in rep.build(**rep.defaults).named_parameters())


def _loaded_buffers(t, net) -> dict:
    """The module buffers ``t``'s graph loads, as `liveness.executed` takes them: the replica ``net``'s own, each equal
    across its layers."""
    loaded = {op.attrs["buffer"] for op in t.graph.ops if "buffer" in op.attrs and "buffer_family" not in op.attrs}
    held = {}
    for name, value in net.named_buffers():
        if t.engine_name(name) in loaded:
            assert torch.equal(held.setdefault(t.engine_name(name), value), value)
    return {name: (value, tuple(value.shape)) for name, value in held.items()}


def _layer_kinds(params):
    """(prefix, layer index) -> (prefix, the layer's parameter suffixes, its rank among the layers of that kind)."""
    suffixes = {}
    for name in params:
        if match := _LAYER.fullmatch(name):
            suffixes.setdefault((match[1], int(match[2])), set()).add(match[3])
    count, kinds = {}, {}
    for (prefix, index), parts in sorted(suffixes.items()):
        kind = (prefix, frozenset(parts))
        kinds[prefix, index] = (*kind, count.get(kind, 0))
        count[kind] = count.get(kind, 0) + 1
    return kinds


def full_counterpart(params, full_params):
    """The map from a reduced name to the full replica's name for it: a layer's names go to the full layer holding the
    same parameters that is the same-numbered one of its kind (the reduced replica keeps fewer layers of each kind: its
    MLA layer is `layers.1`, the full one's `layers.3`); other names are their own."""
    reduced, full = _layer_kinds(params), _layer_kinds(full_params)
    index_of = {kind: index for (_, index), kind in full.items()}

    def counterpart(name):
        if not (match := _LAYER.fullmatch(name)):
            return name
        return f"{match[1]}{index_of[reduced[match[1], int(match[2])]]}{match[3]}"
    return counterpart


STREAM = "stream:ancestors:-;outputs:1:write:"


CASES = cases()
V41_MODELS = ("deepseek_v41", "deepseek_v41_headwise")

# (model, optimizer) -> file suffix for a derivation case; (model, None) -> file suffix for the model's trace-level
# tests. Independent full-replica derivations get their own files, so `--dist loadfile` runs them side by side.
SHARDS = {
    **{("deepseek_v4", o): "deepseek_v4_adam" for o in ("adam", None)},
    ("deepseek_v4", "muon"): "deepseek_v4_muon",       # with a second derivation of its graph (renamed parameters)
    **{("deepseek_v4", o): "deepseek_v4_dual_hyperp" for o in ("dual", "hyperp")},
    **{("deepseek_v41", o): "deepseek_v41_adam" for o in ("adam", None)},
    ("deepseek_v41", "muon"): "deepseek_v41_muon_dense",
    **{("deepseek_v41_headwise", o): "deepseek_v41_muon" for o in ("deepseek_v41", None)},
    ("deepseek_v41", "dual"): "deepseek_v41_dual",
    **{("kimi_k3_residual", o): "kimi_k3" for o in ("adam", None)},
    **{("kimi_k3", o): "kimi_k3_attnres_adam" for o in ("adam", None)},
    ("kimi_k3", "hyperp"): "kimi_k3_hyperp",
    **{(model, "muon"): "kimi_k3_muon" for model in ("kimi_k3", "kimi_k3_residual")},
    ("kimi_k3", "moonlight"): "kimi_k3_muon",
    **{(model, "dual"): "kimi_k3_dual" for model in ("kimi_k3", "kimi_k3_residual")},
}
MHC_PAIRS = [("deepseek_v4", "blocks.0.csa.hc")] + [(model, "enc.0.attn.hc") for model in V41_MODELS]
INDEXED = ("deepseek_v4", *V41_MODELS)      # the replicas whose indexers have their own objective


def shard(model, optimizer=None):
    return SHARDS.get((model, optimizer), "main")


# Under orthogonalised updates the routers' joint rule is not returned (evaluated at it, the residual streams do
# not settle: findings 2026-10-14): each router keeps its per-axis product, named in `joint_optimality_unchecked` (by
# its own coupled rule, or, with a vanishing built share, by its axis group's evaluation on the ray below), at which its
# input vanishes in training where width and the experts grow together (a degenerate read, reported). Its selected
# logits (`polar router rows`) are Θ(1) on each axis alone; the per-axis product of its lr envelope,
# max(experts^-1/2 n^-1/2, granularity^1/2 n^-1), is n^-1 on experts = width, below the joint rule's n^-1/2.
# HyperP's sphere step reads the router's rank off the trace's counts (`calculus.declared_rank`): exactly its N
# outputs, below the width at the base, which keeps its selected scores Θ(1) at an lr that does not grow with N.
ROUTER_DEGENERATE = {("deepseek_v4", "muon"), ("deepseek_v41", "muon"), ("kimi_k3", "muon"),
                     ("kimi_k3_residual", "muon"), ("kimi_k3", "moonlight"), ("deepseek_v41_headwise", "deepseek_v41")}
# DUAL orthogonalises the routers as Muon does (`dual.Dual`, spectral kind): Muon's degenerate reads
ROUTER_DEGENERATE |= {(model, "dual") for model, optimizer in ROUTER_DEGENERATE if optimizer == "muon"}


_ROUTER_RAY = "experts=1, width=1"
_ROUTER_SCALE = "max(experts^(-1/2) granularity^(-1/2), n^(-1/2))"

# The degenerate reads of each case, in issue order: (kind, op, input, ray, read scale): the routers' scores under
# orthogonalised updates (`ROUTER_DEGENERATE`). mHC's Sinkhorn reads are unknown, not vanishing (findings 2026-10-16).
KNOWN_ISSUES = {
    ("deepseek_v4", "muon"): [
        ("act", "sqrt_softplus", "blocks.0.moe1.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sqrt_softplus_1", "blocks.0.moe2.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
    ("deepseek_v41", "muon"): [
        ("act", "sqrt_softplus", "enc.0.moe.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sqrt_softplus_1", "dec.0.moe.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
    ("kimi_k3", "muon"): [
        ("act", "sigmoid_2", "blocks.0.layers.0.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_8", "blocks.0.layers.1.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_14", "blocks.0.layers.2.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_19", "blocks.0.layers.3.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
    ("kimi_k3_residual", "muon"): [
        ("act", "sigmoid_2", "blocks.0.layers.0.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_8", "blocks.0.layers.1.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_14", "blocks.0.layers.2.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_19", "blocks.0.layers.3.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
    ("kimi_k3", "moonlight"): [
        ("act", "sigmoid_2", "blocks.0.layers.0.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_8", "blocks.0.layers.1.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_14", "blocks.0.layers.2.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sigmoid_19", "blocks.0.layers.3.moe.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
}
# V4.1's own Muon orthogonalises the routers as Muon does: the same degenerate reads
KNOWN_ISSUES["deepseek_v41_headwise", "deepseek_v41"] = list(KNOWN_ISSUES["deepseek_v41", "muon"])
# DUAL: Muon's degenerate reads (see ROUTER_DEGENERATE)
KNOWN_ISSUES.update({(model, "dual"): issues for (model, optimizer), issues in list(KNOWN_ISSUES.items())
                     if optimizer == "muon"})


_V4_SINKHORN = [("sinkhorn", "blocks.0.csa.hc.base_res"), ("sinkhorn_1", "blocks.0.moe1.hc.base_res"),
                ("sinkhorn_2", "blocks.0.hca.hc.base_res"), ("sinkhorn_3", "blocks.0.moe2.hc.base_res")]
_V41_SINKHORN = [("sinkhorn", "enc.0.attn.hc.base_res"), ("sinkhorn_1", "enc.0.moe.hc.base_res"),
                 ("sinkhorn_2", "dec.0.attn.hc.base_res"), ("sinkhorn_3", "dec.0.moe.hc.base_res")]
# mHC's Sinkhorn reads (op, parameter) per model; the models without mHC have none.
SINKHORN_READS = {"deepseek_v4": _V4_SINKHORN, **dict.fromkeys(V41_MODELS, _V41_SINKHORN)}
# mHC's coefficient projections: the weight each Sinkhorn's logits are sliced from (beside its read and write slices)
MHC_PROJECTIONS = {model: [f"{param.rpartition('.')[0]}.fn.weight" for _, param in reads]
                   for model, reads in SINKHORN_READS.items()}
# DeepSeek under Adam: with built gradients cut at fixed-size tensors (the TP limit, `solve._backward_sweep`), the routed
# experts' and the routers' (on V4.1 also enc_collapse's and both KV projections') built sweeps outgrow the scale cap at
# the full ratio budget and fit it with every ratio read within 1 monomial (`provenance._coarsened`, `RATIO_READ`):
# nothing is pinned, and the frozen prereg rows hold the rules. The others keep their derived shares (the indexers'
# None).
COARSENED_SHARES = {("deepseek_v4", "adam"), ("deepseek_v41", "adam")}


def _issue(kind, op, tensor, ray, scale):
    return (f"degenerate: {kind} {op} reads its input {tensor} below its own O(1) scale on the ray {ray}: the read "
            f"(trained: init scale or change) {scale} vanishes there")


def router_reads(graph):
    """(route, activation, router logits) in graph order: the activation nearest the route's scores whose input
    is a parameter's output."""
    reads = []
    for route in (op for op in graph.ops if op.kind == "route"):
        pending = [route.inputs[0]]
        while pending:
            op = pending.pop(0).producer
            if op is None:
                continue
            if op.kind == "act" and op.inputs[0].producer is not None and op.inputs[0].producer.param is not None:
                reads.append((route, op.output.name, op.inputs[0].name))
                break
            pending += op.inputs
    return reads


_DEPTH_RAY, _DEPTH_SCALE = "depth=1", "L^-1"


def depth_read_norms(graph):
    """(norm, the depth-stack read it normalises) in graph order: AttnRes's norms after its reads read the read's L^-1,
    degenerate along depth (todo O7b)."""
    return [(op.output.name, op.inputs[0].name) for op in graph.ops
            if op.kind == "norm" and op.inputs[0].producer is not None and op.inputs[0].producer.kind == "depth_read"]


def known_issues(graph, model, optimizer):
    """`KNOWN_ISSUES` of a case, generated from the replica's graph."""
    if (model, optimizer) not in ROUTER_DEGENERATE:
        return []
    return [("act", op, logits, _ROUTER_RAY, _ROUTER_SCALE) for _, op, logits in router_reads(graph)]


def unsplit_score_params(d):
    """Per route with any, in graph order: the trained parameters upstream of its scores whose executed step has no
    split reading over a growing member count (`router_use_splits` on the structure the step keeps: a split one
    rescaled by the whole step, `Assumptions.fraction_steps`, keeps none)."""
    from tensor_engine.primitives.route import RESCALED, SPLIT_STRUCTURES, router_use_splits
    from tensor_engine.rules import param_structure
    rescaled, out = set(d.assumptions.fraction_steps), []
    for route in (op for op in d.graph.ops if op.kind == "route"):
        names = set()
        for use in upstream_ops([route.inputs[0]]):
            if use.param is None or not use.param.trainable:
                continue
            how = param_structure(use, d.assumptions)
            if use.param.name in rescaled and how in SPLIT_STRUCTURES:
                how = f"{how.value}{RESCALED}"
            if not router_use_splits(route, use, how):
                names.add(use.param.name)
        if names:
            out.append(names)
    return out


def sinkhorn_reads(graph):
    """`SINKHORN_READS` of a replica, generated from its graph: (op, the mixing bias it reads) per Sinkhorn."""
    return [(op.output.name, op.inputs[0].name) for op in graph.ops if op.kind == "sinkhorn"]


def define_tests(namespace):
    """Define in ``namespace`` the tests of the cases `shard` assigns to its file ("main" or the file's suffix)."""
    name = namespace["__name__"].rpartition("test_frontier_replicas")[2].removeprefix("_") or "main"

    def add(test, argnames, values, key, derivation=None):
        """``derivation``: the (model, optimizer) a value's test reads, for its ``shares`` mark."""
        chosen = [pytest.param(*(value if isinstance(value, tuple) else (value,)),
                               marks=() if derivation is None else reading(*derivation(value)))
                  for value in values if shard(*key(value)) == name]
        if chosen:
            namespace[test.__name__] = pytest.mark.parametrize(argnames, chosen)(test)

    def test_replica_issues_are_exactly_the_known_degenerate_reads(model, optimizer, replica_tier):
        d, r = rules(model, optimizer, replica_tier)
        t = traced(model, replica_tier)
        known = known_issues(t.graph, model, optimizer)
        if (model, optimizer) in ROUTER_DEGENERATE:
            assert len(known) == sum(op.kind == "route" for op in t.graph.ops) > 0
        order = {op.output.name: i for i, op in enumerate(t.graph.ops)}
        known = sorted(known + [("norm", op, read, _DEPTH_RAY, _DEPTH_SCALE) for op, read in depth_read_norms(t.graph)],
                       key=lambda row: order[row[1]])
        vanishing = sorted((read.op, read.tensor, ray_label(ray)) for read, ray in d.regimes().items()
                           if isinstance(ray, dict))
        assert vanishing == sorted((op, tensor, ray) for _, op, tensor, ray, _ in known)
        refused = [i for i in d.unresolved if isinstance(i, NotDerived) and "upstream of its scores" in i]
        # one refusal per route with an unsplit update upstream of its scores, naming exactly those parameters
        assert [set(i.params) for i in refused] == unsplit_score_params(d)
        unresolved = [i for i in d.unresolved if i not in refused]
        projections = mhc_projections(t.graph)
        # the MoE replicas: their experts' grown maps uncertified (unresolved) before the degenerate reads, their
        # routers' crossed inits held (`NotMaximal`) after them, on the replica's own uses
        expected = [Issue(pattern, use) for pattern, use in MOE_ISSUES.get(f"{model}/{optimizer}", ())
                    if use in d.graph.params]
        grown = [issue for issue in expected if issue.pattern is GROWN_MAP_ISSUE]
        degenerate = [_issue(*row) for row in known]
        assert unresolved[:len(grown) + len(degenerate)] == [*grown, *degenerate]
        if expected:
            assert d.issues == [*refused, *grown, *degenerate, *expected[len(grown):]]
        row_coupled = unresolved[len(grown) + len(degenerate):]
        if (model, optimizer) in COARSENED_SHARES:
            assert d.capped_shares == {} and d.under_read == {}
            shares = d.assumptions.propagation
            # exact shares kept: None for the uses whose input reaches parameters only through a stop-gradient (the
            # indexers)
            carrying = {id(op) for op in d.graph.ops if op.kind != "stop_gradient"}
            detached = {use.output.name for use in contractions(d.graph)
                        if upstream_params(use.inputs) and not upstream_params(use.inputs, carrying)}
            assert detached and {use for use, share in shares.shares if share is None} == detached
        assert_mhc_row_steps(d, optimizer, projections, row_coupled)
        if (model, optimizer) in ROUTER_DEGENERATE:
            # a consistency check against the derivation's own propagation (which router's built share vanishes)
            routers = {name for name in d.params if ".router." in name}
            # every router keeps its own coupled rule, whose evaluation fails, and its axis group (the experts' inputs
            # no contraction, `grouped.PROPAGATION_FAN_OUT`) settles; one with a vanishing built share has its crossed
            # init held
            shared = {op.param.name for op in t.graph.ops if op.param is not None and op.param.name in routers
                      and d.assumptions.propagation.share(op.output.name) != ONE}
            kept = [note for note in d.joint_optimality_unchecked if note.kind is Checked.KEPT]
            own = {note.reason.split(":")[0] for note in kept if "coupled-rule evaluation failed" in note.reason}
            group = [note for note in kept if note.reason.startswith("every sigma / mu / alpha over (")
                     and "no stable point along " in note.reason]
            held = {name for note in d.joint_optimality_unchecked if note.kind is Checked.HELD for name in note.owners}
            assert own == {f"mu[{name}]" for name in routers} and not group and shared <= held
        assert set(r) == module_names(model, replica_tier)

    @pytest.mark.full_replica
    def test_known_reads_name_the_full_replicas_ops(model):
        """The hand-written degenerate and Sinkhorn reads and coefficient projections are the full replica's generated
        ones (op names depend on the layer count)."""
        graph = traced(model, "full").graph
        for optimizer in (o for m, o in CASES if m == model):
            assert KNOWN_ISSUES.get((model, optimizer), []) == known_issues(graph, model, optimizer)
        assert SINKHORN_READS.get(model, []) == sinkhorn_reads(graph)
        assert MHC_PROJECTIONS.get(model, []) == mhc_projections(graph)

    def test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate(model, optimizer, replica_tier):
        """Also: each positive epsilon is derived as the inverse composed depth (eps L fixed)."""
        d, _ = rules(model, optimizer, replica_tier)
        sinkhorn = sorted((read.op, read.tensor, verdict) for read, verdict in d.regimes().items()
                          if read.kind == "sinkhorn")
        reads = sinkhorn_reads(traced(model, replica_tier).graph)
        assert sinkhorn == sorted((op, tensor, "unknown") for op, tensor in reads)
        assert bool(reads) == (model in SINKHORN_READS)
        eps = {d.numeric_scales.get((op, "eps"), (None,))[0] for op, _ in reads}
        assert eps == ({Mono.of(depth=-1)} if reads else set())

    def test_mhc_mixing_only_gradients_are_upper_bounds(model, optimizer, replica_tier):
        """Of the parameters upstream of a Sinkhorn, those every path from the loss to which enters one have an
        upper-bound gradient (`tests.test_mhc_depth`: the mixer's depth leverage is not attained); the projection that
        also feeds the gates does not. Others upstream are upper bounds by their own upper-only rows (the replica's
        attention and routing backward rows), as `tests.test_mhc_depth.OTHER_UPPER_ROWS` on the small graphs."""
        from tensor_engine.solve import unattained_reasons
        d, _ = rules(model, optimizer, replica_tier)
        behind = behind_sinkhorns(d.graph)
        upper = upper_gradients(d) & upstream_params(mixing_logits(d.graph))
        assert behind and behind <= upper and not upper & (set(mhc_projections(d.graph)) - behind)
        # each other upper one rests on an upper-only row of its own beside the mixers' cut (their unattained claim)
        from tensor_engine.claims import CLAIMS
        sinkhorn = {reason for name in behind for reason in unattained_reasons(d, name)
                    if reason in CLAIMS and CLAIMS[reason].unattained}
        assert all(set(unattained_reasons(d, name)) - sinkhorn for name in upper - behind), {
            name: unattained_reasons(d, name) for name in upper - behind}

    def test_moe_replica_runs_and_traces_along_each_axis(model, replica_tier):
        rep = registry(replica_tier)[model]
        net = rep.build(**rep.defaults)
        y = net(torch.randint(0, 256, (2, rep.seq)))
        assert y.shape == (2, rep.seq, 256) and torch.isfinite(y).all()
        t = traced(model, replica_tier)
        assert set(t.bases) == {"width", "experts", "granularity", "depth"} and set(t.stacks.values()) == {"depth"}
        assert {op.kind for op in t.graph.ops} >= {"route", "grouped"}

    def test_liveness_matches_the_replica_modules_gradients(model, replica_tier):
        """For the language-model loss alone (the module's output), the parameters liveness finds dead (at the trace's
        base sizes, one block per stack) are exactly those of the replica's own module with a zero gradient at a
        generic point: DeepSeek's indexers (they only select keys; their own objective, `keymask.objective`, is another
        loss) and K3's first query of block 0 (a softmax over one source)."""
        from tensor_engine.liveness import executed, liveness
        t, rep = traced(model, replica_tier), registry(replica_tier)[model]
        torch.manual_seed(0)
        net = rep.build(**{axis: values[0] for axis, values in rep.trace_axes.items()})
        engine, inputs = executed(t.graph, t.base_sizes, depth=1, buffers=_loaded_buffers(t, net))
        live = liveness(engine, inputs=inputs, roots={t.graph.return_inputs[0].name: True})
        with torch.no_grad():
            for p in net.parameters():
                p.add_(0.02 * torch.randn_like(p))                  # off any special (zero, unit) init
        y = net(torch.randint(0, 256, (2, rep.seq)))
        (y * torch.randn_like(y)).sum().backward()
        top = max(p.grad.abs().max() for p in net.parameters() if p.grad is not None)
        zero = {name for name, p in net.named_parameters()
                if p.grad is None
                or p.grad.abs().max() <= (1e-6 * top if f"{t.engine_name(name)}__0" in live.invariant else 0)}
        assert {t.engine_name(name) for name in zero} == {key.rsplit("__", 1)[0] for key in live.dead}

    def test_every_layers_indexer_is_live_through_its_own_objective(model, replica_tier):
        """With every loss as a root (the indexers' objectives too), nothing is dead at two blocks per stack: a loss
        inside a repeated block is a loss at each layer, so block 0's indexers are live."""
        from tensor_engine.liveness import executed, liveness
        t = traced(model, replica_tier)
        assert len(t.graph.loss_inputs) > len(t.graph.return_inputs)        # the indexers' objectives
        rep = registry(replica_tier)[model]
        net = rep.build(**{axis: values[0] for axis, values in rep.trace_axes.items()})
        engine, inputs = executed(t.graph, t.base_sizes, depth=2, buffers=_loaded_buffers(t, net))
        assert sorted(liveness(engine, inputs=inputs).dead) == []

    def test_mhc_replicas_first_block_read_and_mixing_gates_are_null_by_copy_symmetry(model, prefix, replica_tier):
        """The replicas' first mHC reads identical embedding copies, so its read gate is invisible to the loss. Its
        positive-epsilon mixing lacks the exact fixed sum that would make the mixing gate invisible."""
        from tensor_engine.onset import block_null
        null = block_null(traced(model, replica_tier).graph)
        assert null == {f"{prefix}.{name}" for name in ("alpha_pre", "base_pre")}

    def test_mhc_replicas_first_block_mixing_logits_are_not_copy_symmetric(model, prefix, replica_tier):
        """The mixing logits are a random per-copy linear of the flattened copies, so they are not permutation-symmetric
        (exact only in the copy flow `copies.exact_axes`) and the exact-zero response of symmetric logits does not
        apply: the first block's mixing gates stay outside `block_null` and receive the contracting copy-defect
        gradient (docs/research/spectral_view.md 1.5)."""
        from tensor_engine import copies
        graph = traced(model, replica_tier).graph
        first = next(op for op in graph.ops if op.kind == "sinkhorn" and op.inputs[0].name.startswith(prefix))
        assert copies.exact_axes(graph)[first.inputs[0].name] == frozenset()
        assert first.attrs["eps"] > 0

    @pytest.mark.full_replica
    def test_derived_predictions_are_frozen(key):
        assert read_snapshot(rules(*key.rsplit("/", 1), "full")[0]) == DERIVED[key]["engine"]

    def test_shared_parameters_have_the_frozen_full_predictions(key, replica_tier):
        """Every parameter and parameter use of the tier's replica has the frozen prediction of its counterpart in the
        full replica (the tier's counterpart of `test_derived_predictions_are_frozen`), the use's input name aside:
        functional ops are numbered over the whole graph."""
        snapshot, frozen = read_snapshot(rules(*key.rsplit("/", 1), replica_tier)[0]), DERIVED[key]["engine"]
        counterpart = full_counterpart(snapshot["params"], frozen["params"])
        for part in ("params", "uses"):
            assert snapshot[part]
            for name, value in snapshot[part].items():
                assert counterpart(name) in frozen[part], f"{name} has no counterpart in the full replica"
                expected = frozen[part][counterpart(name)]
                if part == "uses":
                    value = {**value, "param": counterpart(value["param"])}
                    value, expected = ({f: v for f, v in row.items() if f != "input"} for row in (value, expected))
                assert value == expected, name

    for test in (test_replica_issues_are_exactly_the_known_degenerate_reads,
                 test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate):
        add(test, "model,optimizer", CASES, lambda case: case, lambda case: case)
    add(test_mhc_mixing_only_gradients_are_upper_bounds, "model,optimizer",
        [case for case in CASES if case[0] in SINKHORN_READS], lambda case: case, lambda case: case)
    add(test_known_reads_name_the_full_replicas_ops, "model", sorted({model for model, _ in CASES}),
        lambda model: (model,))
    for test in (test_derived_predictions_are_frozen, test_shared_parameters_have_the_frozen_full_predictions):
        add(pytest.mark.slow(test), "key", FRONTIER_KEYS, lambda key: tuple(key.rsplit("/", 1)),
            lambda key: tuple(key.rsplit("/", 1)))
    add(test_moe_replica_runs_and_traces_along_each_axis, "model", sorted(set(REPLICAS) - {"kimi_kda"}),
        lambda model: (model,))
    add(test_liveness_matches_the_replica_modules_gradients, "model", sorted(REPLICAS), lambda model: (model,))
    add(test_every_layers_indexer_is_live_through_its_own_objective, "model", INDEXED, lambda model: (model,))
    for test in (test_mhc_replicas_first_block_read_and_mixing_gates_are_null_by_copy_symmetry,
                 test_mhc_replicas_first_block_mixing_logits_are_not_copy_symmetric):
        add(test, "model, prefix", MHC_PAIRS, lambda pair: (pair[0],))
