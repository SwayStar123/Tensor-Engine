"""The path-composition rule (`path_composition.composes`) against executed non-additivity: with D(S) the row's change
after `steps` AdamW steps training only the parameters in S (the others restored after every step), the second
difference D({a,b}) - D({a}) - D({b}) is nonzero iff some term of the row's change reads both parameters' changes. A
measured non-additive pair must compose (soundness); the graphs are the frontend's traces of the modules run here."""
import argparse
import copy
import itertools

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine.frontend import trace
from tensor_engine.path_composition import composes, provenance

WIDTH = 16
LR = 1e-2
# float64 rounding of the whole forward is ~1e-16 relative; the second difference of a row that is exactly additive
# cancels terms of the row's size, so 1e-10 leaves six orders over that noise and is still far below any real term
# (the non-additive cases measure above 1e-4).
ADDITIVE = 1e-10
NON_ADDITIVE = 1e-4
SWEEP_NON_ADDITIVE = 1e-8


class Net(nn.Module):
    """Parameters ``a``, ``b`` (and ``c`` where the join reads it) joined into a row, then a readout."""

    JOINS = {
        "sum": lambda m, x: m.a(x) + m.b(x),
        "sum_silu": lambda m, x: F.silu(m.a(x) + m.b(x)),
        "sum_rms": lambda m, x: F.rms_norm(m.a(x) + m.b(x), (m.width,)),
        "mul": lambda m, x: m.a(x) * m.b(x),
        "serial": lambda m, x: m.b(m.a(x)),
        "curved_plus_parallel": lambda m, x: F.silu(m.a(x) + m.b(x)) + m.c(x),
        "residual_block": lambda m, x: (lambda h: h + m.c(F.silu(m.b(h))))(m.a(x)),
    }
    CHAINED = {"serial", "residual_block"}

    def __init__(self, width, join):
        super().__init__()
        self.join, self.width = join, width
        self.a = nn.Linear(8, width, bias=False)
        self.b = nn.Linear(width if join in self.CHAINED else 8, width, bias=False)
        if join in ("curved_plus_parallel", "residual_block"):
            self.c = nn.Linear(8 if join == "curved_plus_parallel" else width, width, bias=False)
        self.out = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return self.out(self.JOINS[self.join](self, x))


def _inputs():
    generator = torch.Generator().manual_seed(0)
    return torch.randn(32, 8, generator=generator), torch.randint(0, 4, (32,), generator=generator)


def _traced(build):
    return trace(build, lambda model: (_inputs()[0],), (WIDTH, 2 * WIDTH), {"x": "BF"})


def _carrier(traced, torch_name):
    """The output tensor of the op using the parameter (the carrier of its update)."""
    name = traced.engine_name(torch_name)
    uses = [op for op in traced.graph.ops if op.param is not None and op.param.name == name]
    assert len(uses) == 1, (torch_name, uses)
    return uses[0].output.name


def _last_output(graph, kind):
    return [op.output.name for op in graph.ops if op.kind == kind][-1]


def _row_change(make, loss, train, steps, watch):
    """The row's change after ``steps`` AdamW steps on ``loss`` training only ``train`` (parameter names); ``make()``
    returns a fresh model and its optimizer groups; ``watch(model, record)`` hooks the row's value to ``record``."""
    model, groups = make()
    start = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(groups)
    seen = []
    hook = watch(model, lambda value: seen.append(value.detach()))
    model.eval()
    loss(model)
    for _ in range(steps):
        model.train()
        optimizer.zero_grad()
        loss(model).backward()
        optimizer.step()
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n not in train:
                    p.copy_(start[n])
    model.eval()
    loss(model)
    hook.remove()
    return seen[-1] - seen[0]


class _Loss:
    """Cross-entropy of the model's logits on fixed inputs and targets."""

    def __init__(self, inputs, targets):
        self.inputs, self.targets = inputs, targets

    def __call__(self, model):
        return F.cross_entropy(model(self.inputs), self.targets)


class Measured:
    """Second differences of one model's row, caching each D(S)."""

    def __init__(self, row_change):
        self.row_change = row_change
        self.cache = {}

    def change(self, train, steps):
        key = frozenset(train), steps
        if key not in self.cache:
            self.cache[key] = self.row_change(set(key[0]), steps)
        return self.cache[key]

    def second_difference(self, a, b, steps):
        """|D({a,b}) - D({a}) - D({b})| / |D({a,b})|."""
        both = self.change({a, b}, steps)
        return float((both - self.change({a}, steps) - self.change({b}, steps)).norm() / both.norm())


def _small(join):
    inputs, targets = _inputs()

    def make():
        torch.manual_seed(0)
        model = Net(WIDTH, join).double()
        return model, [{"params": list(model.parameters()), "lr": LR}]

    traced = _traced(lambda width: Net(width, join))
    loss = _Loss(inputs.double(), targets)

    def watch(model, record):
        return model.out.register_forward_pre_hook(lambda module, args: record(args[0]))

    return traced, Measured(lambda train, steps: _row_change(make, loss, train, steps, watch))


def _verdict(traced, row, a, b, steps):
    graph = traced.graph
    paths = [provenance(graph, _carrier(traced, name), row) for name in (a, b)]
    return composes(graph, *paths, steps)


ROW_KIND = {"sum": "add", "sum_silu": "act", "sum_rms": "norm", "mul": "mul", "curved_plus_parallel": "add",
            "residual_block": "add"}


def _row(traced, join):
    if join == "serial":
        return _carrier(traced, "b.weight")
    return _last_output(traced.graph, ROW_KIND[join])


def test_parallel_branches_of_a_sum_do_not_compose_and_measure_additive():
    traced, measured = _small("sum")
    row = _row(traced, "sum")
    assert not _verdict(traced, row, "a.weight", "b.weight", 1)
    assert measured.second_difference("a.weight", "b.weight", 1) < ADDITIVE


@pytest.mark.parametrize("join", ["sum_silu", "sum_rms", "mul", "serial"])
def test_a_curved_op_a_product_or_a_chain_composes_and_measures_non_additive(join):
    traced, measured = _small(join)
    assert _verdict(traced, _row(traced, join), "a.weight", "b.weight", 1)
    assert measured.second_difference("a.weight", "b.weight", 1) > NON_ADDITIVE


def test_the_loss_couples_parallel_branches_after_two_steps():
    traced, measured = _small("sum")
    assert _verdict(traced, _row(traced, "sum"), "a.weight", "b.weight", 2)
    assert measured.second_difference("a.weight", "b.weight", 2) > NON_ADDITIVE


@pytest.mark.parametrize("join", list(Net.JOINS))
@pytest.mark.parametrize("steps", [1, 2])
def test_every_measured_non_additive_pair_composes(join, steps, capsys):
    """Soundness over every pair of parameters that reach the row (a parameter after the row changes it only through
    the others' gradients, outside the rule's paths); over-inclusion (composes, measures additive) is printed."""
    traced, measured = _small(join)
    row = _row(traced, join)
    reaching = [n for n, _ in Net(WIDTH, join).named_parameters()
                if provenance(traced.graph, _carrier(traced, n), row)]
    assert len(reaching) >= 2
    unsound, over = [], []
    for a, b in itertools.combinations(reaching, 2):
        second = measured.second_difference(a, b, steps)
        verdict = _verdict(traced, row, a, b, steps)
        if second > SWEEP_NON_ADDITIVE and not verdict:
            unsound.append((a, b, second))
        if verdict and second <= SWEEP_NON_ADDITIVE:
            over.append((a, b, second))
    with capsys.disabled():
        print(f"\n[sweep {join} steps={steps}] pairs={len(reaching) * (len(reaching) - 1) // 2} "
              f"over-inclusive={over}")
    assert not unsound, f"measured non-additive but the rule says additive: {unsound}"


LLAMA_PAIRS = [("wv", "wo"), ("w1", "w3"), ("wo", "w1"), ("wv", "w2"), ("wo", "w2")]


@pytest.fixture(scope="module")
def llama():
    from experiments.release import coord
    from experiments.release.arms import build, predicted
    from experiments.release.train import training_loss

    widths = [128, 256, 512, 1024, 2048]
    cfg = coord._config(argparse.Namespace(log2_lr=-8, steps=10), "llama", "engine", 128, 1, widths)
    traced, derivation = predicted(cfg)
    torch.manual_seed(0)
    model0, groups0, _ = build(cfg, sparse_moe=False)
    model0 = model0.double()
    tokens = coord.draw_tokens(cfg, "cpu")
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    names = {id(p): n for n, p in model0.named_parameters()}

    def make():
        model = copy.deepcopy(model0)
        by = dict(model.named_parameters())
        return model, [{**{k: v for k, v in g.items() if k != "params"},
                        "params": [by[names[id(p)]] for p in g["params"]]} for g in groups0]

    def loss(model):
        return training_loss(model, model(inputs), targets)[0]

    def watch(model, record):
        return model.blocks[0].register_forward_hook(
            lambda module, args, out: record(out[0] if isinstance(out, tuple) else out))

    measured = Measured(lambda train, steps: _row_change(make, loss, train, steps, watch))
    return traced, derivation, measured


@pytest.mark.slow
@pytest.mark.parametrize("steps", [1, 10])
def test_the_llama_stream_rows_reach_pairs_compose_and_measure_non_additive(llama, steps):
    traced, derivation, measured = llama
    graph = traced.graph
    row = [op.output.name for op in graph.ops if op.kind == "residual"][-1]
    reach = derivation.crossover_reach("width")[("delta", row)]
    carriers = {r.crossover.tensor for r in reach}
    for left, right in LLAMA_PAIRS:
        names = [f"blocks.0.{n}.weight" for n in (left, right)]
        assert {_carrier(traced, n) for n in names} <= carriers
        assert _verdict(traced, row, *names, steps), (left, right)
        assert measured.second_difference(*names, steps) > NON_ADDITIVE, (left, right)
