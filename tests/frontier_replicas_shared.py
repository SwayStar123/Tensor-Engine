"""Helpers of the frontier-replica test files (`tests/test_frontier_replicas*.py`): the traces and derivations cached
per process (no consumer mutates them) and the checks that run per model. Each file owns the cases whose derivation
it caches."""
import functools

import torch

from tensor_engine import derive_for
from tensor_engine.exponents import Mono, ray_label
from tensor_engine.frontend import trace
from tensor_engine.geometry import PRESETS
from tensor_engine.model_zoo.torch_models import Llama
from tensor_engine.parameterize import parameterize

from experiments.frontier_rules import OPTIMIZERS, cases
from experiments.models.frontier import REPLICAS

F = Mono.of


@functools.cache
def traced(model):
    rep = REPLICAS[model]
    torch.manual_seed(0)
    return trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"},
                 axes=rep.trace_axes)


@functools.cache
def rules(model, optimizer):
    opt = OPTIMIZERS[optimizer]
    d = derive_for(traced(model).graph, opt)
    gauge = PRESETS["hyperp"].gauge if optimizer == "hyperp" else PRESETS["mup"].gauge
    return d, parameterize(d, opt, gauge)


STREAM = "stream:ancestors:-;outputs:1:write:"


def _llama():
    return trace(lambda width: Llama(width, block_size=8),
                 lambda model: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                 axes={"width": (32, 64)})


def _key(*, side, fan_in, fan_out, tail, paths=("",)):
    return ("position:hidden", f"side:{side}", f"fan_in:{fan_in}", f"fan_out:{fan_out}", "vector:false",
            "group:const", *(f"{STREAM}{tail}:{path}" for path in paths))


# every replica under Adam and Muon; HyperP and each model's own published optimizer assignment where it applies (all
# combinations: `python -m experiments.frontier_rules`)
CASES = cases()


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
    names = {t_name for t_name in (traced(model).engine_name(n) for n, _ in REPLICAS[model].build(
        **REPLICAS[model].defaults).named_parameters())}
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
