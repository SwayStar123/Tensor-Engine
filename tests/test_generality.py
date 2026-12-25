"""User-written Defn terms: execution and width transfer with Adam. Score: python -m tests.test_generality."""
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, DerivationError, Graph, derive_for, parameterize, trace, validate
from tensor_engine.defn import term as t
from tensor_engine.exponents import ONE
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import PRODUCT_COEFFICIENTS, rule_for
from tensor_engine.primitives.base import derived_factor
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape
from tests.known_misses import listed
from tests.generality_probes import COPY_DIMS, COPY_SUMS, NOVEL, RESPELLINGS, TEMPERATURE_VARIANTS

pytestmark = pytest.mark.usefixtures("one_thread")
PROBES = RESPELLINGS | NOVEL | TEMPERATURE_VARIANTS | COPY_SUMS
KNOWN = Path(__file__).with_name("generality_known_failures.txt")


def surround(layout):
    g = Graph()
    d = g.dim("d", width=1, base_size=16)
    h = g.linear(g.input("x", g.dim("feats", base_size=8), encoding="dense"), d, "W_in")
    inputs = (h,)
    if layout == "split":
        dims = g.dim("heads", base_size=4), g.dim("hd", width=1, base_size=4)
        inputs = (g.linear(h, dims, "split"),)
    elif layout == "branches":
        inputs = tuple(g.linear(h, d, name) for name in ("a", "b"))
    elif layout in ("scores", "qkv"):
        inputs = tuple(g.linear(h, d, name) for name in "qkv")
    elif layout == "copies":        # the dims a spelling over copies and zeros joins into
        for dim in COPY_DIMS:
            g.dim(dim.name, base_size=dim.base_size, **dict(dim.size.powers))
    elif layout != "single":
        raise ValueError(layout)

    def finish(y):
        if layout == "split":
            y = g.linear(y, d, "merge")
        if layout == "scores":
            y = g.attend(g.softmax(y, "weights", mask="none"), inputs[2], "mix")
        g.loss(g.linear(y, g.dim("classes", base_size=8), "W_out"), CROSS_ENTROPY)
        g.return_inputs.append(g.loss_inputs[0])

    return g, inputs[:2] if layout == "scores" else inputs, finish


def derive(g):
    result = derive_for(g, ADAM)
    rules = parameterize(result, ADAM)
    assert not result.issues and not result.unsound and not result.violations
    assert result.stepped == g.params.keys() == rules.keys()
    coefficients = {}
    for name in g.params:
        rule = rule_for(rules, name, trainable=True)
        coefficients[name] = {field: getattr(rule, field) for field in PRODUCT_COEFFICIENTS}
        for field, value in coefficients[name].items():
            assert not isinstance(value, Undetermined), (name, field, value)
            assert value is not None or field == "init_std" and g.params[name].zero_init, (name, field)
    return result, rules, coefficients


def check_execution(model, ops, inputs, output, torch_fn):
    """Run the expansion, differentiating both ports and learned operands."""
    def sample(shape):
        return torch.randn(shape, dtype=torch.float64).clamp(-4, 4)

    values = {}
    for x in inputs:
        v = sample((2, 3, *(model.ctx.size(d) for d in x.dims)))
        v[0, 0, 0] = 0  # also exercise the kink
        values[x.name] = v.requires_grad_()
    args = list(values.values())
    for op in ops:
        if op.param is not None:
            w = model.params[model.key(op.param.name, 0)]
            with torch.no_grad():
                w.copy_(sample(w.shape))
            args.append(w)
        values[op.output.name] = model.execute(op, [values[x.name] for x in op.inputs], 0)
    actual = values[output.name]
    expected = torch_fn(*args)
    torch.testing.assert_close(actual, expected)
    seed = torch.randn_like(expected)
    torch.testing.assert_close(torch.autograd.grad(actual, args, seed), torch.autograd.grad(expected, args, seed))


def output_scales(result, output):
    op = output.producer
    return result.forward[output.name], derived_factor(op, result) if op.has_factor else ONE


def check_first_step(g, result, base):
    """First-step coverage and absence of "off" quantities are weaker than coefficient equality."""
    checks = validate.conformance(g, ADAM, "width", derivation=result, base=base, ratios=(2, 8, 32), seeds=32)
    assert validate.measured(checks) == validate.expected_quantities(g, first_step=True)
    assert not validate.off(checks, validate.SMALL_SIZES)


def run(probe):
    g, inputs, finish = surround(probe.layout)
    key = t.Label("k", t.KEY)
    ports = [t.Input((t.B, key if i and probe.layout in ("scores", "qkv") else t.P,
                      *t.features(x.dims)), i) for i, x in enumerate(inputs)]
    definition = t.Defn(probe.term(*ports))
    start = len(g.ops)
    try:
        output = g.define(definition, inputs, "probe")
        ops = g.ops[start:]
        finish(output)
        result, rules, actual = derive(g)
    except DerivationError as e:
        return str(e).splitlines()[0]

    base = {name: dim.base_size for name, dim in g.dims.items()}
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(151)
        model = GraphModel(g, result, rules, Shape(base, {"width": 2}, {})).double()
        check_execution(model, ops, inputs, output, probe.torch_fn)

    if probe.shipped is not None:
        ref, xs, finish_ref = surround(probe.layout)
        ref_output = probe.shipped(ref, *xs)
        finish_ref(ref_output)
        reference, _, expected = derive(ref)
        assert actual == expected, "parameter coefficients differ"
        scales = output_scales(result, output)
        expected_scales = output_scales(reference, ref_output)
        assert scales == expected_scales, f"output scale and multiplier: {scales} != {expected_scales}"
    if probe.shipped is None or probe.also_first_step:
        check_first_step(g, result, base)


@pytest.fixture(scope="module")
def known():
    lines = KNOWN.read_text(encoding="utf-8").splitlines()
    failures = dict(line.split(": ", 1) for line in lines)
    assert len(failures) == len(lines) and failures.keys() <= PROBES.keys()
    return failures


@pytest.mark.parametrize("name", PROBES)
def test_generality(name, known):
    refusal = run(PROBES[name])
    if refusal is None:
        assert name not in known, f"{name} now passes: delete its line from {KNOWN.name}"
    else:
        assert refusal == known.get(name), f"{name}: {refusal}"


def score():
    refused, wrong = set(), set()
    for name, probe in PROBES.items():
        try:
            refusal = run(probe)
        except AssertionError as error:
            wrong.add(name)
            print(f"{name}: wrong: {error}")
            continue
        if refusal is not None:
            refused.add(name)
            print(f"{name}: {refusal}")

    def tally(group):
        return f"{len(set(group) - refused - wrong)}/{len(group)}"

    unreferenced = {k for k, p in NOVEL.items() if p.shipped is None}
    print("unreferenced:", ", ".join(sorted(unreferenced)))
    print(f"respellings {tally(RESPELLINGS)}, novel {tally(NOVEL)}, unreferenced {tally(unreferenced)}, "
          f"extra temperature variants {tally(TEMPERATURE_VARIANTS)}, wrong {len(wrong)}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    score()


class Summed(nn.Module):
    """``h + sum of h over its features``, the sum spelled directly, over two halved copies or over zero padding."""
    SPELLINGS = {
        "sum": lambda h: h.sum(-1, keepdim=True),
        "half_cat": lambda h: 0.5 * torch.cat([h, h], -1).sum(-1, keepdim=True),
        "pad": lambda h: F.pad(h, (0, h.shape[-1])).sum(-1, keepdim=True),
    }

    def __init__(self, width, spelling):
        super().__init__()
        self.a, self.out, self.spelling = nn.Linear(8, width), nn.Linear(width, 4), self.SPELLINGS[spelling]

    def forward(self, x):
        h = self.a(x)
        return self.out(h + self.spelling(h))


def test_traced_spellings_of_a_feature_sum_derive_one_rule():
    """hunt-train-a's case: the copies and the zeros must not change the sum's read (Adam eps differed per spelling)."""
    def rules(spelling):
        traced = trace(lambda width: Summed(width, spelling), lambda m: (torch.randn(3, 5, 8),), (8, 16),
                       {"x": "BTF"}, objective=CROSS_ENTROPY)
        result = derive_for(traced.graph, ADAM)
        assert not result.issues and not result.unsound
        found = parameterize(result, ADAM)
        return {name: {field: getattr(rule_for(found, name, trainable=True), field) for field in PRODUCT_COEFFICIENTS}
                for name in traced.graph.params}
    direct = rules("sum")
    assert (str(direct["a.weight"]["eps"]), str(direct["out.weight"]["eps"])) == ("1", "n^(-1/2)")
    for spelling in ("half_cat", "pad"):
        assert rules(spelling) == direct, spelling


def test_the_feature_sum_s_readout_bias_misses_only_its_forward():
    """`verify_traced` on the direct spelling fails exactly the listed cells (`tests/known_misses.py`)."""
    def build(width):
        return Summed(width, "sum")

    def example(module):
        return (torch.randn(3, 5, 8),)
    traced = trace(build, example, (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    result = derive_for(traced.graph, ADAM)
    verified = validate.verify_traced(build, example, traced, result, parameterize(result, ADAM), ADAM)
    failed = {(name, field) for name, cells in verified.cells.items() for field, axes in cells.items()
              if axes["width"].status.name == "FAILED"}
    assert failed == listed("feature sum readout").keys()
