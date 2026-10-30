"""Helpers of the frontier-replica test files (`tests/test_frontier_replicas*.py`).

One file would take over an hour, and `--dist loadfile` runs a file on one worker, so the frontier derivations (minutes
each) are split over files; the traces and derivations are cached per process and handed out as copies. A
(model, optimizer) is derived in the file its cases are sharded to, and its frozen prereg prediction
(`tests/golden/propagation_preregistered.json`) is read from that derivation. `shard` assigns a case, or a model, to
the file that runs it (`SHARDS`; anything unlisted runs in the main file `test_frontier_replicas.py`), and
`define_tests` defines each file's per-case tests from `CASES` / `REPLICAS`, so every case runs in exactly one file."""
import pytest
import torch

from tensor_engine import derive_for
from tensor_engine.exponents import ray_label
from tensor_engine.frontend import trace
from tensor_engine.geometry import PRESETS
from tensor_engine.parameterize import parameterize

from experiments.frontier_rules import OPTIMIZERS, cases
from experiments.models.frontier import REPLICAS
from tests.cached import copied
from tests.propagation_cases import read_snapshot
from tests.propagation_prereg_shared import DERIVED, FRONTIER_KEYS


@copied
def traced(model):
    rep = REPLICAS[model]
    torch.manual_seed(0)
    return trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"},
                 axes=rep.trace_axes)


@copied
def rules(model, optimizer):
    opt = OPTIMIZERS[optimizer]
    d = derive_for(traced(model).graph, opt)
    gauge = PRESETS["hyperp"].gauge if optimizer == "hyperp" else PRESETS["mup"].gauge
    return d, parameterize(d, opt, gauge)


STREAM = "stream:ancestors:-;outputs:1:write:"


# every replica under Adam and Muon; HyperP and each model's own published optimizer assignment where it applies (all
# combinations: `python -m experiments.frontier_rules`)
CASES = cases()

# (model, optimizer) -> file suffix for a derivation case; (model, None) -> file suffix for the model's trace-level
# tests
SHARDS = {
    **{("deepseek_v4", o): "deepseek_v4_adam_muon" for o in ("adam", "muon", None)},
    **{("deepseek_v4", o): "deepseek_v4_dual_hyperp" for o in ("dual", "hyperp")},
    **{("deepseek_v41", o): "deepseek_v41_adam" for o in ("adam", None)},
    **{("deepseek_v41", o): "deepseek_v41_muon" for o in ("muon", "deepseek_v41")},
    ("deepseek_v41", "dual"): "deepseek_v41_dual",
    **{("kimi_k3", o): "kimi_k3" for o in ("adam", "muon", "dual", "hyperp", "moonlight", None)},
    **{("kimi_k3_residual", o): "kimi_k3" for o in ("adam", "muon", "dual", None)},
}
MHC_PAIRS = [("deepseek_v4", "blocks.0.csa.hc"), ("deepseek_v41", "enc.0.attn.hc")]


def shard(model, optimizer=None):
    return SHARDS.get((model, optimizer), "main")


# Under orthogonalised updates the routers' joint rule is not returned (evaluated at it, the residual streams do
# not settle: findings 2026-10-14): each router keeps its per-axis product, named in `joint_optimality_unchecked`, at
# which its input vanishes in training where width and the experts grow together (a degenerate read, reported).
ROUTER_DEGENERATE = {("deepseek_v4", "muon"), ("deepseek_v41", "muon"), ("kimi_k3", "muon"), ("kimi_k3_residual", "muon"),
                     ("deepseek_v4", "hyperp"), ("kimi_k3", "hyperp"), ("kimi_k3", "moonlight"),
                     ("deepseek_v41", "deepseek_v41")}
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
    ("deepseek_v4", "hyperp"): [
        ("act", "sqrt_softplus", "blocks.0.moe1.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sqrt_softplus_1", "blocks.0.moe2.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
    ("kimi_k3", "hyperp"): [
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
    ("deepseek_v41", "deepseek_v41"): [
        ("act", "sqrt_softplus", "enc.0.moe.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
        ("act", "sqrt_softplus_1", "dec.0.moe.body.router.weight", _ROUTER_RAY, _ROUTER_SCALE),
    ],
}
# DUAL: Muon's degenerate reads (see ROUTER_DEGENERATE)
KNOWN_ISSUES.update({(model, "dual"): issues for (model, optimizer), issues in list(KNOWN_ISSUES.items())
                     if optimizer == "muon"})


_V4_SINKHORN = [("sinkhorn", "blocks.0.csa.hc.base_res"), ("sinkhorn_1", "blocks.0.moe1.hc.base_res"),
                ("sinkhorn_2", "blocks.0.hca.hc.base_res"), ("sinkhorn_3", "blocks.0.moe2.hc.base_res")]
_V41_SINKHORN = [("sinkhorn", "enc.0.attn.hc.base_res"), ("sinkhorn_1", "enc.0.moe.hc.base_res"),
                 ("sinkhorn_2", "dec.0.attn.hc.base_res"), ("sinkhorn_3", "dec.0.moe.hc.base_res")]
# mHC's Sinkhorn reads (op, parameter) per model; the models without mHC have none.
SINKHORN_READS = {"deepseek_v4": _V4_SINKHORN, "deepseek_v41": _V41_SINKHORN}


def _issue(kind, op, tensor, ray, scale):
    return (f"degenerate: {kind} {op} reads its input {tensor} below its own O(1) scale on the ray {ray}: the read "
            f"(trained: init scale or change) {scale} vanishes there")


def check_replica_issues(model, optimizer):
    d, r = rules(model, optimizer)
    known = KNOWN_ISSUES.get((model, optimizer), [])
    vanishing = sorted((read.op, read.tensor, ray_label(ray)) for read, ray in d.regimes().items()
                       if isinstance(ray, dict))
    assert vanishing == sorted((op, tensor, ray) for _, op, tensor, ray, _ in known)
    assert d.issues == [_issue(*row) for row in known]
    if (model, optimizer) in ROUTER_DEGENERATE:
        routers = {name for name in d.params if ".router." in name}
        kept = {note.split(":")[0] for note in d.joint_optimality_unchecked if "coupled-rule evaluation failed" in note
                and note.endswith("per-axis product kept, joint optimality is not checked")}
        assert kept == {f"mu[{name}]" for name in routers}
    module = REPLICAS[model].build(**REPLICAS[model].defaults)
    t = traced(model)
    names = {t.engine_name(n) for n, _ in module.named_parameters()}
    assert set(r) == names


def check_sinkhorn_reads(model, optimizer):
    d, _ = rules(model, optimizer)
    sinkhorn = sorted((read.op, read.tensor, verdict) for read, verdict in d.regimes().items() if read.kind == "sinkhorn")
    assert sinkhorn == sorted((op, tensor, "unknown") for op, tensor in SINKHORN_READS.get(model, []))


def check_moe_replica_runs_and_traces_along_each_axis(model):
    rep = REPLICAS[model]
    net = rep.build(**rep.defaults)
    y = net(torch.randint(0, 256, (2, rep.seq)))
    assert y.shape == (2, rep.seq, 256) and torch.isfinite(y).all()
    t = traced(model)
    assert set(t.bases) == {"width", "experts", "granularity", "depth"} and set(t.stacks.values()) == {"depth"}
    assert {op.kind for op in t.graph.ops} >= {"route", "grouped"}


def check_mhc_first_block_gates_are_null(model, prefix):
    """The replicas' first mHC reads identical embedding copies, so its read gate is invisible to the loss. Its
    positive-epsilon mixing lacks the exact fixed sum that would make the mixing gate invisible."""
    from tensor_engine.onset import first_block_null
    null = first_block_null(traced(model).graph)
    assert null == {f"{prefix}.{name}" for name in ("alpha_pre", "base_pre")}


def check_mhc_first_block_logits_are_not_copy_symmetric(model, prefix):
    """The mixing logits are a random per-copy linear of the flattened copies, so they are not permutation-symmetric
    (exact only in the copy flow `copies.exact_axes`) and the exact-zero response of symmetric logits does not apply: the
    first block's mixing gates stay outside `first_block_null` and receive the contracting copy-defect gradient
    (docs/research/spectral_view.md 1.5)."""
    from tensor_engine import copies
    graph = traced(model).graph
    first = next(op for op in graph.ops if op.kind == "sinkhorn" and op.inputs[0].name.startswith(prefix))
    assert copies.exact_axes(graph)[first.inputs[0].name] == frozenset()
    assert first.attrs["eps"] > 0


def check_liveness_matches_the_replica_modules_gradients(model):
    """For the language-model loss alone (the module's output), the parameters liveness finds dead (at the trace's base
    sizes, one block per stack) are exactly those of the replica's own module with a zero gradient at a generic point:
    DeepSeek's indexers (they only select keys; their own objective, `keymask.objective`, is another loss) and K3's
    first query of block 0 (a softmax over one source)."""
    from tensor_engine.liveness import executed, liveness
    t, rep = traced(model), REPLICAS[model]
    engine, inputs = executed(t.graph, t.base_sizes, depth=1)
    live = liveness(engine, inputs=inputs, roots={t.graph.return_inputs[0].name: True})
    torch.manual_seed(0)
    net = rep.build(**{axis: values[0] for axis, values in rep.trace_axes.items()})
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.02 * torch.randn_like(p))                  # off any special (zero, unit) init
    y = net(torch.randint(0, 256, (2, rep.seq)))
    (y * torch.randn_like(y)).sum().backward()
    top = max(p.grad.abs().max() for p in net.parameters() if p.grad is not None)
    zero = {name for name, p in net.named_parameters()
            if p.grad is None or p.grad.abs().max() <= (1e-6 * top if f"{t.engine_name(name)}__0" in live.invariant else 0)}
    assert {t.engine_name(name) for name in zero} == {key.rsplit("__", 1)[0] for key in live.dead}


def define_tests(namespace):
    """Define in the test module ``namespace`` the per-case tests of the cases `shard` assigns to its file
    (`test_frontier_replicas.py` is "main", `test_frontier_replicas_<suffix>.py` is "<suffix>")."""
    name = namespace["__name__"].rpartition("test_frontier_replicas")[2].removeprefix("_") or "main"

    def add(test, argnames, values, key):
        chosen = [value for value in values if shard(*key(value)) == name]
        if chosen:
            namespace[test.__name__] = pytest.mark.parametrize(argnames, chosen)(test)

    def test_replica_issues_are_exactly_the_known_degenerate_reads(model, optimizer):
        check_replica_issues(model, optimizer)

    def test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate(model, optimizer):
        check_sinkhorn_reads(model, optimizer)

    def test_moe_replica_runs_and_traces_along_each_axis(model):
        check_moe_replica_runs_and_traces_along_each_axis(model)

    def test_liveness_matches_the_replica_modules_gradients(model):
        check_liveness_matches_the_replica_modules_gradients(model)

    def test_mhc_replicas_first_block_read_and_mixing_gates_are_null_by_copy_symmetry(model, prefix):
        check_mhc_first_block_gates_are_null(model, prefix)

    def test_mhc_replicas_first_block_mixing_logits_are_not_copy_symmetric(model, prefix):
        check_mhc_first_block_logits_are_not_copy_symmetric(model, prefix)

    def test_derived_predictions_are_frozen(key):
        assert read_snapshot(rules(*key.rsplit("/", 1))[0]) == DERIVED[key]["engine"]

    for test in (test_replica_issues_are_exactly_the_known_degenerate_reads,
                 test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate):
        add(test, "model,optimizer", CASES, lambda case: case)
    add(pytest.mark.slow(test_derived_predictions_are_frozen), "key", FRONTIER_KEYS,
        lambda key: tuple(key.rsplit("/", 1)))
    add(test_moe_replica_runs_and_traces_along_each_axis, "model", sorted(set(REPLICAS) - {"kimi_kda"}),
        lambda model: (model,))
    add(test_liveness_matches_the_replica_modules_gradients, "model", sorted(REPLICAS), lambda model: (model,))
    for test in (test_mhc_replicas_first_block_read_and_mixing_gates_are_null_by_copy_symmetry,
                 test_mhc_replicas_first_block_mixing_logits_are_not_copy_symmetric):
        add(test, "model, prefix", MHC_PAIRS, lambda pair: (pair[0],))
