"""Upper-only terms the solver reads as attained are stated, mapped to conditional claims, and fail where executed."""
import re

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, primitives, torch_ops
from tensor_engine.claims import CLAIMS, attainment
from tensor_engine.findings import nearest_params
from tensor_engine.model_zoo.models import mlp
from tensor_engine.primitives.add import Add
from tensor_engine.primitives.depth_read import depth_read
from tensor_engine.primitives.lerp import Lerp
from tensor_engine.primitives.mul import Mul
from tensor_engine.primitives.shortconv import short_conv
from tools.formalization_map import conditions

STATEMENT = "upper-only terms read attained"


def table_upper_only(name: str) -> bool:
    return any(key[2] == name and how == "upper_only" for key, (how, _) in attainment.attains_table().items())


def stated(d) -> list:
    return [s for s in d.stated if s.name == STATEMENT]


@pytest.mark.parametrize("act", ["relu", "tanh", "gelu", "identity"])
def test_act_lipschitz_read_is_stated_exactly_where_the_table_lists_it_upper_only(act):
    graph = mlp(act=act)
    d = derive_for(graph, ADAM)
    claim = CLAIMS["act_lipschitz"]
    acts = [op for op in graph.ops if op.kind == "act"]
    lines = {}
    for op in acts:
        listed = attainment.upper_only_reasons(op, claim, "delta", lambda: frozenset())
        lines[op.output.name] = bool(listed)
    assert all(lines.values()) == (act != "identity")
    text = " ".join(s.statement for s in stated(d))
    named = set(re.findall(r"(\w+) \(delta reads act_lipschitz\)", text))
    assert named == {name for name, upper in lines.items() if upper}
    for op in acts:
        near = nearest_params(graph, op.output.name)
        assert near
        for name in near:
            on_param = any(s.name == STATEMENT and f"{op.output.name} (delta reads act_lipschitz)" in s.statement
                           for s in d.param_stated.get(name, ()))
            assert on_param == lines[op.output.name]


def test_identity_table_entry_is_exact():
    assert attainment.attains_table()[("act", "delta", "act_lipschitz", 0, "identity: dx0")][0] == "exact"


def test_read_upper_only_matches_the_table_for_every_claim():
    for claim in CLAIMS.values():
        expected = not claim.unattained and table_upper_only(claim.name)
        assert bool(attainment.read_upper_only(claim)) == expected, claim.name
        assert (STATEMENT in conditions(claim)) == expected, claim.name
    assert any(attainment.read_upper_only(c) for c in CLAIMS.values())


F64 = dict(dtype=torch.float64)
N = 4096
rms = lambda t: t.pow(2).mean().sqrt().item()
LOW, HIGH = 1e-6, 0.1


@pytest.fixture(autouse=True)
def seeded():
    torch.manual_seed(0)


def test_act_lipschitz_inactive_half():
    x = -5 - torch.randn(N, **F64).abs()
    dx = 0.1 * torch.randn(N, **F64)
    inactive = rms(torch_ops.act(x + dx, "relu") - torch_ops.act(x, "relu")) / rms(dx)
    x = torch.randn(N, **F64)
    generic = rms(torch_ops.act(x + dx, "relu") - torch_ops.act(x, "relu")) / rms(dx)
    assert inactive < LOW and generic > HIGH


def test_add_bound_ties():
    add = lambda a, b: Add().run(None, [a, b], None, None)
    a, b, da = torch.randn(N, **F64), torch.randn(N, **F64), torch.randn(N, **F64)
    tie = rms(add(a + da, b - da) - add(a, b)) / rms(da)
    generic = rms(add(a + da, b + torch.randn(N, **F64)) - add(a, b)) / rms(da)
    assert tie < LOW and generic > HIGH


def test_gain_delta_cancelling_product_change():
    x, w = torch.randn(N, **F64), 1 + 0.1 * torch.randn(N, **F64)
    dx, dw = 0.5 * x, -w / 3                      # (1.5 x)(2/3 w) = x w
    cancel = rms(torch_ops.gain(x + dx, w + dw) - torch_ops.gain(x, w)) / rms(w * dx)
    dw = 0.1 * torch.randn(N, **F64)
    generic = rms(torch_ops.gain(x + dx, w + dw) - torch_ops.gain(x, w)) / rms(w * dx)
    assert cancel < LOW and generic > HIGH


def test_lerp_delta_cancelling_ends():
    lerp = lambda a, b, w: Lerp().run(None, [a, b], w, None)
    a, b, da = torch.randn(N, **F64), torch.randn(N, **F64), torch.randn(N, **F64)
    w = torch.full((N,), 0.3, **F64)
    db = -(1 - w) / w * da                        # (1-w) da + w db = 0
    cancel = rms(lerp(a + da, b + db, w) - lerp(a, b, w)) / rms(da)
    generic = rms(lerp(a + da, b + torch.randn(N, **F64), w) - lerp(a, b, w)) / rms(da)
    assert cancel < LOW and generic > HIGH


def test_mul_delta_cancelling_product_change():
    mul = lambda x, y: Mul().run(None, [x, y], None, None)
    x, y = torch.randn(N, **F64), 2 + torch.randn(N, **F64).abs()
    dx, dy = x, -y / 2                            # (2x)(y/2) = x y
    cancel = rms(mul(x + dx, y + dy) - mul(x, y)) / rms(dx * y)
    generic = rms(mul(x + dx, y + torch.randn(N, **F64)) - mul(x, y)) / rms(dx * y)
    assert cancel < LOW and generic > HIGH


def test_shortconv_taps_orthogonal_to_window():
    B, T, C, K = 2, 32, 64, 4
    x = torch.randn(B, 1, C, **F64).expand(B, T, C).contiguous()
    ratio = lambda w: (rms(short_conv(x, w)[:, K:]) / rms(x))
    aligned = ratio(torch.ones(C, K, **F64))
    orthogonal = ratio(torch.tensor([1.0, -1.0, 1.0, -1.0], **F64).expand(C, K))
    assert orthogonal < LOW and aligned > 1


def test_delta_rule_readout_alternating_value_change():
    T, dk = 64, 16
    k = torch.nn.functional.normalize(torch.randn(2, 1, 1, dk, **F64), dim=-1).expand(2, T, 1, dk).contiguous()
    v, u = torch.randn(2, T, 1, dk, **F64), torch.randn(2, 1, 1, dk, **F64)
    sign = torch.tensor([(-1.0) ** s for s in range(T)], **F64).reshape(1, T, 1, 1)
    read = lambda dv: rms((torch_ops.delta_rule(k, k, v + dv, erase=False)
                           - torch_ops.delta_rule(k, k, v, erase=False))[:, -1]) / (T * rms(u))
    assert read(sign * u) < LOW and read(u.expand_as(v)) > HIGH


def test_concat_backward_training_term():
    g = Graph()
    n, k = g.dim("n", width=1), g.dim("k")
    a, b = (g.linear(g.input(name, k), n, w) for name, w in (("x", "A"), ("y", "B")))
    g.concat([a, b], (g.dim("nn", width=1),), "c")
    op = next(o for o in g.ops if o.kind == "concat")
    x0, x1 = (torch.randn(8, N, **F64, requires_grad=True) for _ in range(2))
    cat = primitives.of(op).run(op, [x0, x1], None, None)
    term = lambda gup: rms(gup) * rms(x0) / rms(cat)       # the claim's g + x_0 - x_cat

    def grad(gup):
        x0.grad = None
        (primitives.of(op).run(op, [x0, x1], None, None) * gup).sum().backward()
        return rms(x0.grad) / term(gup)
    concentrated = torch.cat([torch.zeros(8, N, **F64), torch.randn(8, N, **F64)], 1)
    assert grad(concentrated) < LOW and grad(torch.randn(8, 2 * N, **F64)) > HIGH


def test_fixed_sum_annihilation_zero_sum_mixing_change():
    n, d = 3, 512
    mean, dev = torch.randn(1, d, **F64), torch.zeros(n, d, **F64)
    dev[0] = torch.randn(d, **F64)
    dev[1] = dev[0]
    X = (mean + dev).unsqueeze(0)
    generic = torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [-1, -1, 0]], **F64)
    cancel = torch.tensor([[1.0, 0, 0], [-1, 0, 0], [0, 0, 0]], **F64)    # zero column sums, acts on dev0 - dev1 = 0
    out = lambda D: rms(torch_ops.mix_streams(D.unsqueeze(0), X)) / rms(dev)
    assert out(cancel) < LOW and out(generic) > HIGH


def test_depthmix_mean_zero_init_sources():
    B, T, D, L = 4, 8, 256, 64
    embed = torch.randn(B, T, 1, D, **F64)
    query = torch.zeros(D, **F64)
    read = lambda blocks: rms(depth_read(torch.cat([embed, blocks], 2), query)) * L ** 0.5
    assert read(torch.zeros(B, T, L - 1, D, **F64)) < 0.2 and read(torch.randn(B, T, L - 1, D, **F64)) > 0.5
