"""Upper-only terms the solver reads as attained are stated, mapped to conditional claims, and fail where executed."""
import re
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAM, Graph, derive, derive_for, primitives, torch_ops
from tensor_engine.claims import CLAIMS, attainment
from tensor_engine.findings import nearest_params
from tensor_engine.model_zoo.models import gpt, mlp, multi_stream, topk_moe
from tensor_engine.primitives.add import Add
from tensor_engine.primitives.depth_read import depth_read
from tensor_engine.primitives.lerp import Lerp
from tensor_engine.primitives.mul import Mul
from tensor_engine.primitives.shortconv import short_conv
from tools.formalization_map import conditions

STATEMENT = "upper-only terms read attained"


def lines(d) -> set[str]:
    return {line for s in d.stated if s.name == STATEMENT for line in re.findall(r"\w+ \(\w+ reads \w+\)", s.statement)}


def carriers(d, reading: str) -> set[str]:
    """The parameters whose own statement lists ``reading`` (a direction and claim: it names no tensor)."""
    return {name for name, found in d.param_stated.items()
            if any(s.name == STATEMENT and re.search(rf"(^|; ){reading}[;:]", s.statement) for s in found)}


def item(line: str) -> str:
    """A wide line's reading without its tensor: what a parameter's statement lists."""
    return line[line.index("(") + 1:-1]


def readers(d, line: str) -> set[str]:
    """The tensors whose readings list ``line``'s item."""
    return {found.split(" (")[0] for found in lines(d) if item(found) == item(line)}


def readings(rule) -> tuple:
    """``rule`` without its upper-only statement, and the readings that statement lists (a direction and claim each)."""
    own = [s.statement.split(": each reads")[0].split("; ") for s in rule.assumes if s.name == STATEMENT]
    return replace(rule, assumes=tuple(s for s in rule.assumes if s.name != STATEMENT)), set(*own)


def assert_adds_readings(rules: dict, base: dict, added: dict[str, set[str]]) -> None:
    """``rules`` are ``base`` but for the new upper-only readings ``added`` (a parameter's, none where absent): a
    graph adding an op whose attained reading is a premise derives the same coefficients on that premise."""
    assert rules.keys() == base.keys() and added.keys() <= rules.keys()
    for name, rule in rules.items():
        (own, found), (expected, before), new = readings(rule), readings(base[name]), added.get(name, set())
        assert own == expected and found == before | new and not before & new, name


def ancestors(graph, tensors) -> set[str]:
    """The trained parameters forward-upstream of ``tensors`` (a graph walk)."""
    found, todo = set(), list(tensors)
    while todo:
        op = todo.pop().producer
        if op is not None:
            found |= {op.param.name} if op.param is not None and op.param.trainable else set()
            todo += op.inputs
    return found


@pytest.mark.parametrize("act", ["relu", "leaky_relu", "tanh", "sigmoid", "gelu", "identity"])
def test_an_act_change_read_is_stated_where_the_table_lists_it_upper_only(act):
    """Each act's delta reads its own change claim (`Activation.lipschitz_claim`): stated, on the parameters nearest it,
    exactly where `positivity.ATTAINS` lists that read upper_only (a flat or saturating region left below the bound)."""
    graph = mlp(act=act)
    d = derive_for(graph, ADAM)
    acts = [op for op in graph.ops if op.kind == "act"]
    expected, near = set(), set()
    for op in acts:
        claim = primitives.act._lipschitz_claim(op.attrs["fn"]).name
        if attainment.upper_only_reasons(op, claim, "delta", frozenset):
            expected.add(f"{op.output.name} (delta reads {claim})")
            near |= set(nearest_params(graph, op.output.name))
    assert {line for line in lines(d) for op in acts if line.startswith(f"{op.output.name} (delta ")} == expected
    for claim in {line.split(" reads ")[1].rstrip(")") for line in expected}:
        assert carriers(d, f"delta reads {claim}") == near


def test_a_partly_unattained_op_states_the_reads_of_its_attained_part():
    """routed reads route_flip unattained (exempt), yet its attained change is read through its other claims; its
    backward reading is given to every parameter whose gradient passes it."""
    graph = topk_moe(True)
    d = derive_for(graph, ADAM)
    assert "routed" in d.exempt and d.attained_delta["routed"] is not None
    delta = {line for line in lines(d) if line.startswith("routed (delta reads ")}
    assert delta and all(carriers(d, item(line)) == set().union(*(nearest_params(graph, t) for t in readers(d, line)))
                         for line in delta)
    routed = next(op for op in graph.ops if op.output.name == "routed")
    assert readers(d, "routed (backward reads equicorrelated_sum)") == {"routed"}
    assert carriers(d, "backward reads equicorrelated_sum") == ancestors(graph, routed.inputs)


def test_a_parameter_gradient_read_is_stated_on_that_parameter():
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W1"), "tanh", name="h")
    g.loss(g.linear(g.gain(h, "G", (n,)), d_out, "W_out"))
    d = derive(g)
    assert readers(d, "G (param_activation reads gain_param_gradient)") == {"G"}
    assert carriers(d, "param_activation reads gain_param_gradient") == {"G"}


def test_a_backward_entry_naming_an_input_counts_only_where_the_gradient_reaches_it():
    g = Graph()
    n = g.dim("hidden", width=1)
    g.lerp(g.input("a", n), g.input("b", n), "y", "w")
    op = next(o for o in g.ops if o.kind == "lerp")
    reasons = {inputs: set(attainment.upper_only_reasons(op, "lerp_backward", "backward", frozenset, inputs))
               for inputs in (frozenset({0}), frozenset({1}), None)}
    assert reasons[frozenset({0})] and reasons[frozenset({1})]
    assert not reasons[frozenset({0})] & reasons[frozenset({1})]
    assert reasons[None] == reasons[frozenset({0})] | reasons[frozenset({1})]


@pytest.mark.parametrize("name, demoted", [("act_lipschitz", True), ("normalized_residual_forward", True),
                                           ("coefficient_gradient", True), ("gain_forward", False)])
def test_claims_read_upper_only_somewhere_are_demoted(name, demoted):
    """act_lipschitz has upper_only entries; normalized_residual_forward's lower entry reads upper_only where its
    structural conditions fail; coefficient_gradient is unattained only where an op's `unattained_inputs` cuts it
    (below); gain_forward is exact."""
    assert bool(attainment.read_upper_only(CLAIMS[name])) == demoted
    assert (STATEMENT in conditions(CLAIMS[name])) == demoted


def test_a_claim_unattained_at_some_uses_is_demoted_where_it_is_read_attained():
    """coefficient_gradient carries `Claim.unattained`, yet multi_stream's mixing ops read it attained (their
    `unattained_inputs` is empty): its upper-only reads are stated and the map demotes it."""
    graph = multi_stream(blocks=2)
    d = derive_for(graph, ADAM)
    read = {line.split(" ")[0] for line in lines(d) if "reads coefficient_gradient" in line}
    assert CLAIMS["coefficient_gradient"].unattained and read
    assert all(not primitives.of(op).unattained_inputs(op, CLAIMS["coefficient_gradient"], graph)
               for op in graph.ops if op.output.name in read)
    assert STATEMENT in conditions(CLAIMS["coefficient_gradient"])


@pytest.mark.parametrize("make", [gpt, lambda: multi_stream(blocks=2), lambda: topk_moe(True), mlp])
def test_each_statement_is_stated_once(make):
    """Per-parameter parts of a statement (`solve._state_each`) stay on their parameters: one statement per name."""
    names = [s.name for s in derive_for(make(), ADAM).stated]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("trained", [False, True])
def test_a_path_sum_is_stated_where_a_trained_gradient_passes(trained):
    """x, read by two linears, sums two gradient paths: stated where x is a trained layer's output, not where it is a
    data input no trained parameter's gradient passes."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    x = g.act(g.linear(g.input("data", d_in), n, "W0"), "tanh", name="x") if trained else g.input("x", d_in)
    a, b = (g.act(g.linear(x, n, w), "tanh", name=w.lower()) for w in ("A", "B"))
    g.loss(g.linear(g.add(a, b, name="s"), d_out, "W_out"))
    d = derive_for(g, ADAM)
    sums = [s.statement for s in d.stated if s.name == "path-sum noncancellation"]
    assert any("tensor x: 2 paths" in s for s in sums) == trained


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
