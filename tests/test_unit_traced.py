"""A unit gauge's rules on the traced path execute unit scaling: the user's module, set up by `Traced.init_`,
`Traced.apply_multipliers` and `Traced.param_groups`, computes what `GraphModel` with ``unit`` computes from the same
stored tensors (base gains, and op constants moved into parameter multipliers by `rescaling.absorbed`), at init and
after an AdamW step."""
from dataclasses import replace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, derive_for, parameterize, roles
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.assumptions import UNIT_BASE_RATIOS
from tensor_engine.errors import DerivationError, FirstStepRefused
from tensor_engine.frontend import (_concrete_stack_members, _load_check_buffers, _load_check_parameters, _record,
                                    _run_check_graph, _symbolic_trace, trace)
from tensor_engine.model_zoo.torch_models import GPT, MLP, Llama
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.parameterization import UnitInit, factor_branches
from tensor_engine.primitives.act import GAUSSIAN_INPUT
from tensor_engine.primitives.base import stored_std
from tensor_engine.primitives.mix import STREAM_MOMENTS, mix
from tensor_engine.primitives.sinkhorn import SINKHORN_QUADRATURE
from tensor_engine.setup_plan import Multipliers, setup_plan
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import sinkhorn

BETAS, LR, EPS, DECAY = (0.9, 0.95), 1e-2, 1e-8, 0.1


class _SwiGLU(nn.Module):
    """A pre-norm SwiGLU block between a lookup and a head: a gated product carries the activation's constant on."""

    def __init__(self, width, vocab=64):
        super().__init__()
        self.tok = nn.Embedding(vocab, width)
        self.norm = nn.RMSNorm(width)
        self.w1, self.w3 = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, 3 * width, bias=False)
        self.w2 = nn.Linear(3 * width, width, bias=False)
        self.out_norm = nn.RMSNorm(width)
        self.out = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        h = self.norm(x)
        x = x + self.w2(F.silu(self.w1(h)) * self.w3(h))
        return self.out(self.out_norm(x))


class _GatedRead(nn.Module):
    """Sigmoid gates over four copies of the embedding, read by a weighted sum whose RMS an activation's op constant
    then reads: it rests on the copies' second moments along their axis."""

    def __init__(self, width, vocab=64, copies=4):
        super().__init__()
        self.copies = copies
        self.tok = nn.Embedding(vocab, width)
        self.gate = nn.Linear(width, copies, bias=False)
        self.out = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        gates = torch.sigmoid(self.gate(F.rms_norm(x, (x.shape[-1],))))
        return self.out(F.relu(mix(gates, x.unsqueeze(2).expand(-1, -1, self.copies, -1))))


class _Projection(nn.Module):
    """relu(B * Z) between a lookup and a head: B the Sinkhorn of a fresh map's n x n logits, whose init RMS the
    activation's op constant reads through the quadrature."""

    def __init__(self, width, vocab=64, n=4):
        super().__init__()
        self.n = n
        self.tok = nn.Embedding(vocab, width)
        self.logits = nn.Linear(width, n * n, bias=False)
        self.values = nn.Linear(width, n * n, bias=False)
        self.out = nn.Linear(n * n, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx)
        x = F.rms_norm(x, (x.shape[-1],))
        projected = sinkhorn(self.logits(x).unflatten(-1, (self.n, self.n)), 20, 0.0)
        return self.out(F.relu(projected * self.values(x).unflatten(-1, (self.n, self.n))).flatten(-2))


# name: (build at the scale's axes, example, layouts, trace axes, target scale, seq_len of the op constants)
CASES = {
    "projection": (lambda a: _Projection(a["width"]), lambda m: (torch.randint(0, 64, (2, 16)),), {"idx": "BT"},
                   {"width": (32, 64)}, {"width": 64}, 16),
    "gated_read": (lambda a: _GatedRead(a["width"]), lambda m: (torch.randint(0, 64, (2, 16)),), {"idx": "BT"},
                   {"width": (32, 64)}, {"width": 64}, 16),
    "mlp": (lambda a: MLP(a["width"]), lambda m: (torch.randn(4, 32),), {"x": "BF"},
            {"width": (32, 64)}, {"width": 64}, 1),
    "gpt_tied": (lambda a: GPT(a["width"], tied=True), lambda m: (torch.randint(0, 64, (2, 16)),), {"idx": "BT"},
                 {"width": (32, 64)}, {"width": 64}, 16),
    "gpt_depth": (lambda a: GPT(a["width"], n_layer=a["depth"]), lambda m: (torch.randint(0, 64, (2, 16)),),
                  {"idx": "BT"}, {"width": (32, 64), "depth": (1, 2)}, {"width": 64, "depth": 3}, 16),
    "swiglu": (lambda a: _SwiGLU(a["width"]), lambda m: (torch.randint(0, 64, (2, 16)),), {"idx": "BT"},
               {"width": (32, 64)}, {"width": 64}, 16),
}


def _traced(case):
    build, example, layouts, axes, scale, seq_len = CASES[case]
    if set(axes) == {"width"}:
        traced = trace(lambda width: build({"width": width}), example, axes["width"], layouts)
    else:
        traced = trace(lambda width, depth: build({"width": width, "depth": depth}), example, None, layouts, axes=axes)
    d = derive_for(traced.graph, ADAM)
    return traced, d, parameterize(d, ADAM, UnitInit())


def _module(traced, d, rules, case):
    """The user's module at the case's scale, set up on the traced path, in float64 with its AdamW."""
    build, example, _, _, scale, seq_len = CASES[case]
    model = build(scale)
    torch.manual_seed(0)
    stated = traced.init_(model, rules, scale)
    traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d), derivation=d, seq_len=seq_len)
    model.double()
    groups = traced.param_groups(model, rules, scale, LR, EPS, base_betas=BETAS, base_weight_decay=DECAY,
                                 reference=traced.bases, stock=True)
    return model, torch.optim.AdamW(groups), stated


def _engine(traced, d, rules, model, inputs, case):
    """`GraphModel` with ``unit`` at the case's scale, holding the module's stored tensors, with its AdamW."""
    _, _, _, _, scale, seq_len = CASES[case]
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    ratios = traced.ratios(scale)
    engine = GraphModel(traced.graph, d, rules, Shape(base, ratios, {s: 1 for s in roles.blocks(traced.graph)}),
                        unit=True, seq_len=seq_len).double()
    gm = _symbolic_trace(CASES[case][0](scale).double(), inputs)
    members = _concrete_stack_members(traced, gm) if traced.stacks else None
    _load_check_buffers(traced, model, engine, members)
    _load_check_parameters(traced, model, engine, members)
    groups = param_groups(dict(engine.params.items()), rules, ratios, LR, EPS, base_betas=BETAS,
                          engine_name=lambda key: key.rsplit("__", 1)[0], base_weight_decay=DECAY, stock=True)
    return engine, torch.optim.AdamW(groups), gm, _record(gm, inputs)


def _gap(traced, model, engine, inputs, gm, recorded) -> tuple[float, list, list]:
    """max |module - engine| over the outputs, relative to the outputs' largest entry, and both outputs."""
    module_out, engine_out = _run_check_graph(traced, model, engine, inputs, gm, recorded)
    scale = max(float(out.detach().abs().max()) for out in module_out)
    gap = max(float((a - b).detach().abs().max()) for a, b in zip(module_out, engine_out))
    return gap / scale, module_out, engine_out


def _compare(case, unit_execution=True):
    """The relative gaps at init and after one AdamW step on a fixed linear loss of the outputs, the module's stated
    premises, and per drawn parameter its init plan's std and `GraphModel`'s."""
    traced, d, unit = _traced(case)
    rules = unit if unit_execution else {name: replace(rule, unit=False) for name, rule in unit.items()}
    model, module_step, stated = _module(traced, d, rules, case)
    inputs = tuple(x.double() if x.is_floating_point() else x for x in CASES[case][1](model))
    engine, engine_step, gm, recorded = _engine(traced, d, unit, model, inputs, case)
    scale = CASES[case][4]
    stds = [(value, stored_std(engine.first_use[traced.engine_name(name)], engine.ctx))
            for name, kind, value in traced.init_plan(CASES[case][0](scale), rules, scale) if kind != "zero"]
    gap, module_out, engine_out = _gap(traced, model, engine, inputs, gm, recorded)
    torch.manual_seed(1)
    weights = [torch.randn_like(out) for out in module_out]
    for out, step in ((module_out, module_step), (engine_out, engine_step)):
        step.zero_grad()
        sum((o * w).sum() for o, w in zip(out, weights)).backward()
        step.step()
    after, *_ = _gap(traced, model, engine, inputs, gm, recorded)
    return gap, after, stated, stds


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_traced_module_under_the_unit_gauge_is_graph_model_s_unit_scaling(case):
    """Logits and one AdamW step equal `GraphModel(unit=True)`'s to 1e-12 (float64), on the same stored tensors; each
    initialised tensor's std is `GraphModel`'s."""
    gap, after, stated, stds = _compare(case)
    assert gap <= 1e-12 and after <= 1e-12, (gap, after)
    assert stds and all(plan == engine for plan, engine in stds), stds
    assert UNIT_BASE_RATIOS in stated


@pytest.mark.parametrize("case, assumed", [("gated_read", {STREAM_MOMENTS}), ("projection", {SINKHORN_QUADRATURE}),
                                           ("swiglu", set())])
def test_a_plan_states_what_its_op_constants_assume(case, assumed):
    """`SetupPlan.stated` names `STREAM_MOMENTS` exactly where an op constant reads a weighted sum of streams,
    `SINKHORN_QUADRATURE` exactly where one reads a Sinkhorn's moments and `GAUSSIAN_INPUT` exactly where the graph
    has an activation that changes its input."""
    traced, d, rules = _traced(case)
    build, _, _, _, scale, seq_len = CASES[case]
    plan = setup_plan(traced, build(scale), rules, scale,
                      multipliers=Multipliers(dict(d.factors), factor_branches(d), d, seq_len))
    nonlinear = any(op.kind == "act" and not ACTIVATIONS[op.attrs["fn"]].preserves_values for op in traced.graph.ops)
    assert {STREAM_MOMENTS, SINKHORN_QUADRATURE, GAUSSIAN_INPUT} & set(plan.stated) == assumed | (
        {GAUSSIAN_INPUT} if nonlinear else set())


@pytest.mark.parametrize("case", ["gpt_tied", "swiglu"])
def test_the_traced_unit_path_without_unit_execution_is_not_unit_scaling(case):
    """Negative control: the same rules marked non-unit (the module's init std, the rules' multipliers only: the path
    before unit execution) differ from `GraphModel(unit=True)` at init, so the comparison above can fail."""
    gap, _, stated, stds = _compare(case, unit_execution=False)
    assert gap > 1e-3 and UNIT_BASE_RATIOS not in stated
    assert any(plan != engine for plan, engine in stds)


def test_unit_execution_refuses_what_graph_model_cannot_predict():
    """Llama's RoPE multiplies by fixed tables, whose init statistics `GraphModel` does not predict: its op constants,
    and so unit execution, are refused, as `GraphModel(unit=True, seq_len=...)` refuses them."""
    traced = trace(Llama, lambda m: (torch.randint(0, 64, (2, 32)),), (32, 64), {"idx": "BT"})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM, UnitInit())
    with pytest.raises(FirstStepRefused, match="fixed table statistics"):
        traced.apply_multipliers(Llama(64), rules, {"width": 64}, d.factors, branches=factor_branches(d), derivation=d, seq_len=32)


def test_unit_execution_needs_the_derivation_and_sequence_length():
    traced, d, rules = _traced("mlp")
    with pytest.raises(ValueError, match="pass the derivation and seq_len"):
        traced.apply_multipliers(MLP(64), rules, {"width": 64}, d.factors)


class _SkipActivation(nn.Module):
    """An activation added straight to the stream: its constant has no parameter to move into."""

    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(16, width)
        self.mix = nn.Linear(width, width)
        self.out = nn.Linear(width, 4)

    def forward(self, x):
        h = self.fc(x)
        return self.out(h + F.silu(self.mix(h)))


class _ActivationOut(nn.Module):
    """An activation returned as the output: its constant would change what the module returns."""

    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(16, width)

    def forward(self, x):
        return F.silu(self.fc(x))


@pytest.mark.parametrize("build, message", [(_SkipActivation, "ties or pins the slot"),
                                            (_ActivationOut, "returned or loss tensor")])
def test_an_op_constant_that_does_not_move_exactly_is_refused(build, message):
    traced = trace(build, lambda m: (torch.randn(4, 16),), (32, 64), {"x": "BF"}, objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM, UnitInit())
    with pytest.raises(DerivationError, match=message):
        traced.apply_multipliers(build(64), rules, {"width": 64}, d.factors, branches=factor_branches(d), derivation=d, seq_len=1)
