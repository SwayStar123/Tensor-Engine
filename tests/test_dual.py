"""Each parameter's derived norm (`param_geometry.ParamNorm`) and steepest descent in it (`dual.Dual`, `DUAL`)."""
import pytest
import torch

from tensor_engine import MUON, Mono, derive_for, parameterize
from tensor_engine.dual import DUAL, Dual
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo import models as M
from tensor_engine.newton_schulz import orthogonalise
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives import conformance_cases
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tests import references as ref

n = Mono.of(width=1)
ONE = Mono()

# every parameter's norm kind, per model: one table per graph, so a changed rule shows up as a changed entry
_TRANSFORMER = {"embed": "columns", "pos_embed": "columns", "unembed": "spectral",
                **{f"W_{s}": "spectral" for s in ("q", "k", "v", "o", "up", "down")},
                **{f"b_{s}": "columns" for s in ("q", "k", "v", "o", "up", "down")},
                **{name: "sign" for name in ("ln_attn", "ln_mlp", "ln_f", "q_norm", "k_norm")}}
_NORMS = ("ln_f",) + tuple(f"{name}{i}" for name in ("ln_attn", "ln_mlp", "q_norm", "k_norm") for i in (0, 1))
_READS = ({f"read_{s}{i}": "rows" for s in ("attn", "mlp") for i in (0, 1)} | {"read_out": "rows", "embed": "columns"}
          | {name: "sign" for name in _NORMS})
EXPECTED = {
    "mlp": (M.mlp, {"W_in": "columns", "W_h1": "spectral", "W_out": "spectral",
                    "b_in": "columns", "b_h1": "columns", "b_out": "columns"}),
    "transformer": (lambda: M.deep_transformer(biases=True, pos_embed=True), _TRANSFORMER),
    "shortconv": (conformance_cases()["shortconv"].graph, {"W_in": "spectral", "conv": "rows", "W_out": "spectral"}),
    "sink": (conformance_cases()["sink_softmax"].graph, {"sink": "sign"}),
    "pool": (conformance_cases()["pool"].graph, {"pooled_bias": "columns", "pooled_overlap_bias": "columns"}),
    "grouped": (conformance_cases()["grouped"].graph, {"W_block": "spectral", "embed": "columns", "ln": "sign",
                                                         "ln_f": "sign"}),
    "depth_read": (conformance_cases()["depth_read"].graph, _READS),
}


@pytest.mark.parametrize("model", sorted(EXPECTED))
def test_every_parameter_gets_a_norm_with_its_reason(model):
    """Every parameter of the model gets a norm whose reason names its kind and every use applying it; the kinds of
    the listed parameters are pinned (the rest of each graph is spectral matrices)."""
    build, kinds = EXPECTED[model]
    graph = build()
    for name, geometry in param_geometry(graph).items():
        norm = geometry.norm
        uses = [op for op in graph.ops if op.param is not None and op.param.name == name]
        assert norm.kind == kinds.get(name, "spectral"), (name, norm)
        assert norm.reason.startswith(f"{norm.kind}: ") and all(op.output.name in norm.reason for op in uses), norm


def test_block_fans_follow_the_roles():
    """A lookup's block reads one column; an added vector has no fan-in; a row against an RMS input no fan-out; an
    entrywise multiplier neither; a stack of matrices is per member."""
    geometry = param_geometry(M.deep_transformer(biases=True))
    fans = {name: (g.norm.fan_in, g.norm.fan_out) for name, g in geometry.items()}
    assert fans["embed"] == (ONE, n) and fans["b_q"] == (ONE, n) and fans["ln_f"] == (ONE, ONE)
    assert fans["W_up"] == (n, n) and fans["unembed"] == (n, ONE)
    reads = param_geometry(conformance_cases()["depth_read"].graph())
    assert (reads["read_out"].norm.fan_in, reads["read_out"].norm.fan_out) == (n, ONE)


def test_a_tied_parameter_has_no_closed_form_dual():
    """A tied embedding / head is a lookup and an RMS→RMS operator: its norm is their max, whose dual has no closed form,
    so DUAL refuses the model instead of picking one of them."""
    norm = param_geometry(M.deep_transformer(tied=True))["embed"].norm
    assert norm.kind is None and "embed" in norm.reason and "unembed" in norm.reason
    with pytest.raises(DerivationError, match="no steepest-descent step"):
        derive_for(M.deep_transformer(tied=True), DUAL)


def test_derived_lrs_carry_no_width_or_depth_exponent():
    """The dual step moves each block's output by O(1) per unit lr, so every width (and, with the derived residual
    multiplier L^-1, depth) exponent of the lr is 0; Muon's head lr keeps its sqrt(fan_out / fan_in)."""
    graph = M.deep_transformer(biases=True, pos_embed=True)
    d = derive_for(graph, DUAL)
    assert d.factors["res_attn"] == d.factors["res_mlp"] == Mono.of(depth=-1)
    assert {name: rule.lr for name, rule in parameterize(d, DUAL).items()} == {name: ONE for name in graph.params}
    assert parameterize(derive_for(graph, MUON), MUON)["unembed"].lr == Mono.of(width="-1/2")


def test_modula_reference():
    """Modula's per-atom step sizes (`tests/references.py`): its GPT's embed, block and head steps and residual branch
    agree with DUAL's derived lrs and multiplier in width and depth; its plain MLP's 1/L per layer is a recorded Modula
    choice (`KNOWN_DISAGREEMENTS`), while the engine gives every layer of mlp(depth) a depth-independent lr."""
    d = derive_for(M.deep_transformer(), DUAL)
    rules = parameterize(d, DUAL)
    roles = {"embed": "embed", "unembed": "output", **{f"W_{s}": "hidden" for s in ("q", "k", "v", "o", "up", "down")}}
    assert {name: rules[name].lr for name in roles} == {name: ref.MODULA_GPT[(role, "dual_step")]
                                                        for name, role in roles.items()}
    assert d.factors["res_attn"] == d.factors["res_mlp"] == ref.MODULA_GPT[("branch", "multiplier")]
    for depth in (2, 6):
        graph = M.mlp(depth=depth)
        assert all(rule.lr == ONE for rule in parameterize(derive_for(graph, DUAL), DUAL).values())
    for role in ("input", "hidden", "output"):
        assert ref.MODULA_MLP[(role, "dual_step")] != ONE and ("MODULA_MLP", role, "dual_step") in ref.KNOWN_DISAGREEMENTS


def _step(kind, g, flipped=False, eps=0.0):
    return Dual(kind=kind, flipped=flipped, momentum=0.0).execute(g, {}, 1, (0.9, 0.99), eps)


def test_each_kind_takes_a_unit_step_in_its_norm():
    """The executed step has norm 1 in its block's norm (claim `dual_step`): unit-RMS columns, rows of norm
    1 / sqrt(length), the sign, and a scaled Newton-Schulz polar factor (singular values in its band: a 6 x 10 Gaussian's
    smallest is far from 0)."""
    torch.manual_seed(0)
    g = torch.randn(6, 10, dtype=torch.double)
    columns = _step("columns", g)
    torch.testing.assert_close(columns.square().mean(dim=0), torch.ones(10, dtype=torch.double))
    rows = _step("rows", g)
    torch.testing.assert_close(rows.norm(dim=1) * 10 ** 0.5, torch.ones(6, dtype=torch.double))
    assert torch.equal(_step("sign", g), torch.sign(g))
    singular = torch.linalg.svdvals(_step("spectral", g)) / (6 / 10) ** 0.5
    assert singular.min() > 0.68 and singular.max() < 1.21
    for kind in ("columns", "rows", "spectral"):    # a flipped view is the same block stored transposed
        torch.testing.assert_close(_step(kind, g.T, flipped=True), _step(kind, g).T)
    assert all((g * _step(kind, g)).sum() > 0 for kind in ("columns", "rows", "sign", "spectral"))


def test_the_shipped_path_lays_every_kind_out_and_steps_it():
    """`param_groups` + `EngineOptimizer` on a GraphModel: each parameter's update, per unit lr, is its kind's unit
    step (a 1-d bias is one column, a gain entrywise, the lookup per selected column, a matrix spectral)."""
    graph = M.deep_transformer(biases=True)
    d = derive_for(graph, DUAL)
    shape = Shape({"vocab": 64, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}, {"width": 2.0, "depth": 1.0}, {"stream": 1})
    model = GraphModel(graph, d, parameterize(d, DUAL), shape).double()
    groups = param_groups(model, 1e-3, 1e-12, optimizer=DUAL)
    torch.manual_seed(1)
    before = {}
    for group in groups:
        (p,) = group["params"]
        p.grad = torch.randn_like(p)
        if group["name"].startswith("embed"):
            p.grad[:, : p.shape[1] // 2] = 0          # tokens not in the batch
        before[group["name"]] = p.detach().clone()
    EngineOptimizer(groups, momentum=0.0).step()
    for group in groups:
        (p,) = group["params"]
        step = (before[group["name"]] - p.detach()) / group["lr"]
        kind = group["transform"].kind
        if kind == "sign":
            torch.testing.assert_close(step, torch.sign(p.grad))
        elif group["name"].startswith("embed"):     # the lookup: unit-RMS columns where it has a gradient, else 0
            torch.testing.assert_close(step.square().mean(dim=0), (p.grad.abs().sum(dim=0) > 0).double())
        elif kind == "columns":                     # a bias: one unit-RMS column
            torch.testing.assert_close(step.square().mean(), torch.tensor(1.0, dtype=torch.double))
        else:                                       # the matrix view the group's rows give, orthogonalised and scaled
            rows = p.shape[:group["out_ndim"]].numel()
            grad = p.grad.reshape(rows, -1)
            expected = orthogonalise(grad, eps=group["eps"]) * (rows / grad.shape[1]) ** 0.5
            torch.testing.assert_close(step.reshape(rows, -1), expected)


# (case, axis, check prefix) -> why the deviation is known, not a wrong rule
DUAL_EXPECTED = {
    ("grouped", "groups", "delta   W_o "): (
        "W_o's fan-out is fixed (32) while its fan-in grows with the heads: its rank-32 step acts on a fresh input only "
        "through the conditional capture premises (`Derivation.capture`: own-frame and dictionary frame gaps), which "
        "the sweep's 64-256 fan-ins do not meet; Muon's W_o decays the same way (-0.15, inside the case's tolerance), "
        "DUAL's -0.26 just outside (docs/findings.md)"),
}


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["depth_read", "shortconv", "pool", "sink_softmax", "grouped"])
def test_dual_conformance_on_the_vector_and_stacked_parameter_cases(kind):
    """The rows, sign, columns and stacked kinds measured across widths on the shipped path (`Primitive.conformance_case`):
    every tensor's forward, gradient and per-step change has the engine's exponent under DUAL, but for the listed
    deviations (`DUAL_EXPECTED`)."""
    case = conformance_cases()[kind]
    for axis in case.axes:
        known = [prefix for (name, on, prefix) in DUAL_EXPECTED if (name, on) == (kind, axis)]
        assert [check for check in case.run(axis, DUAL) if not any(check.startswith(p) for p in known)] == []
