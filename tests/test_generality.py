"""Measure breadth of the calculus, not just acceptance of a spelling in isolation."""
import ast
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest
import torch

from tensor_engine import ADAM, DerivationError, Graph, Mono, derive_for, parameterize
from tensor_engine.defn import term as t
from tensor_engine.defn.run import interpret
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of
from tensor_engine.torch_ops import Context
from tests.generality_probes import NOVEL, RESPELLINGS

pytestmark = pytest.mark.usefixtures("one_thread")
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
    elif layout in ("scores", "attention"):
        inputs = tuple(g.linear(h, d, name) for name in "qkv")
    elif layout != "single":
        raise ValueError(layout)

    def finish(y):
        if layout == "split":
            y = g.linear(y, d, "merge")
        if layout == "scores":
            y = g.attend(g.softmax(y, "weights", mask="none"), inputs[2], "mix")
        g.loss(g.linear(y, g.dim("classes", base_size=8), "W_out"), CROSS_ENTROPY)
        return g

    return g, inputs[:2] if layout == "scores" else inputs, finish


def example(probe, inputs):
    key = t.Label("k", t.KEY)
    ports = [t.Input((t.B, key if i and probe.layout in ("scores", "attention") else t.P,
                      *t.features(x.dims)), i) for i, x in enumerate(inputs)]
    definition = t.Defn(probe.term(*ports))
    rng = torch.Generator().manual_seed(151)

    def sample(dims, leading=()):
        shape = (*leading, *(d.base_size for d in dims))
        value = torch.randn(shape, generator=rng, dtype=torch.float64).clamp(-4, 4)
        if leading:
            value[0, 0, 0] = 0  # include the kink as well as both open half-lines
        return value.requires_grad_()

    xs = [sample(x.dims, (2, 3)) for x in inputs]
    params = [p for p in t.walk(definition.out) if isinstance(p, t.Param)]
    w = None
    if params:
        p, = params
        w = sample(l.dim for l in p.labels)
    ctx = Context(lambda d: d.base_size, lambda d: d.base_size, lambda op: op.attrs.get("base_factor", 1.),
                  lambda op: 1., lambda op: 1., lambda op: 1, {}, dtype=torch.float64)
    actual = interpret(definition, None, xs, w, ctx)
    seed = torch.randn(actual.shape, generator=rng, dtype=actual.dtype)
    args = xs if w is None else [*xs, w]

    def compare(expected):
        torch.testing.assert_close(actual, expected)
        for a, b in zip(torch.autograd.grad(actual, args, seed, retain_graph=True),
                        torch.autograd.grad(expected, args, seed)):
            torch.testing.assert_close(a, b)

    def check_expansion(g, start, y, transpose=False):
        weight = w.mT if transpose else w
        values = {x.name: v for x, v in zip(inputs, xs)}
        for op in g.ops[start:]:
            operands = [values[x.name] for x in op.inputs]
            values[op.output.name] = of(op).run(op, operands, weight if op.param else None, ctx)
        compare(values[y.name])

    return definition, args, compare, check_expansion


class Coefficients(NamedTuple):
    sigma: Mono | None
    mu: Mono
    grad: Mono
    multiplier: Mono
    init_std: Mono | None
    lr: Mono
    eps: Mono
    decay: Mono
    beta1_clock: Mono
    beta2_clock: Mono


class Answer(NamedTuple):
    rows: dict[str, Coefficients]
    factors: dict
    numeric: dict
    premises: dict


def coefficients(result):
    assert not result.unsettled and not result.issues and not result.unsound
    assert result.outside_domain is None
    rules = parameterize(result, ADAM)
    assert rules.keys() == result.params.keys()
    rows = {}
    for name, p in result.params.items():
        r = rules[name]
        assert not r.refused
        row = Coefficients(p.sigma, p.mu, p.grad, r.multiplier, r.init_std, r.lr, r.eps, r.weight_decay,
                           r.one_minus_beta1, r.one_minus_beta2)
        assert all(isinstance(v, Mono) or v is None and k in ("sigma", "init_std") for k, v in row._asdict().items())
        rows[name] = row
    premises = {name: {s.name for s in rule.assumes} for name, rule in rules.items()}
    premises[None] = {s.name for s in result.stated}
    return Answer(rows, result.factors, result.numeric_scales, premises)


def adam(sigma, step, grad, eps=None):
    """Multiplier-free Adam: lr = effective change, decay undoes lr, eps tracks the gradient floor."""
    return Coefficients(sigma, step, grad, Mono(), sigma, step, grad if eps is None else eps, -step, Mono(), Mono())


def hand(probe, width, output):
    """Independent hand derivation for the requested variant tests; Mono arithmetic adds log-scales."""
    unit = Mono()

    def projection(fan, signal=unit, target=unit, change=unit, floor=unit):
        # CLT init, aligned update, entry gradient = input times output adjoint.
        # The latter shares unit total action across the output width at its target scale.
        adjoint = -width - target
        return adam(target - signal - fan / 2, change - signal - fan, signal + adjoint, signal + adjoint + floor)

    # A fixed-size readout has unit adjoint and n^-1/2 initial logits, allowing unit changes.
    signal = -width if probe.diffuse else unit
    readout = adam(-width - signal, -width - signal, signal)
    rows = {"W_in": projection(unit), "W_out": readout}
    for name in {"branches": ("a", "b"), "split": ("split", "merge"), "attention": ("v",)}.get(probe.layout, ()):
        rows[name] = projection(width)
    if probe.layout == "attention":
        # n coherent products in the unscaled score: each operand and change costs sqrt(n).
        # The value readout at init reduces the upstream gradient by a further sqrt(n).
        operand = -width / 2
        rows.update(q=projection(width, target=operand, change=operand, floor=operand),
                    k=projection(width, target=operand, change=operand, floor=operand))
    if probe.weight:
        extra, = output.keys() - rows.keys()
        if probe.weight == "matrix":
            rows[extra] = projection(width)
        else:
            # One entry per channel, or n shared uses: coherent gradient, diffuse at init.
            copies = {"scalar": width, "channel": unit, "bias": unit}[probe.weight]
            rows[extra] = adam(None if probe.weight == "bias" else unit, unit, copies - width, copies / 2 - width)
    return rows


def match_shipped(actual, reference):
    assert actual.rows == reference.rows
    assert actual.factors == reference.factors
    assert actual.numeric == reference.numeric
    for name, conditions in reference.premises.items():
        assert not conditions - actual.premises[name], name


def run(probe, respelling):
    g, inputs, finish = surround(probe.layout)
    definition, args, compare, check = example(probe, inputs)
    builder = probe.reference if respelling else probe.shipped
    if builder:
        ref, ports, reference = surround(probe.layout)
        start = len(ref.ops)
        shipped = builder(ref, *ports)
        check(ref, start, shipped, probe.transpose)
    if not respelling:
        compare(probe.reference(*args))
    start = len(g.ops)
    try:
        y = g.define(definition, inputs, "probe")
    except DerivationError as e:
        return f"define: {e}"
    check(g, start, y)
    finish(y)
    try:
        derivation = derive_for(g, ADAM)
    except DerivationError as e:
        return f"derive: {e}"
    result = coefficients(derivation)
    if builder:
        match_shipped(result, coefficients(derive_for(reference(shipped), ADAM)))
    if not respelling:
        assert result.rows == hand(probe, g.dims["d"].size, result.rows)
        assert not result.factors and not result.numeric


def test_generality(request):
    assert not RESPELLINGS.keys() & NOVEL.keys()
    errors = []
    failures = {}
    counts = []
    for family in (RESPELLINGS, NOVEL):
        derived = 0
        for name, probe in family.items():
            try:
                reason = run(probe, family is RESPELLINGS)
            except Exception as e:
                e.add_note(name)
                errors.append(e)
                continue
            if reason:
                failures[name] = reason
            else:
                derived += 1
        counts.append(f"{derived}/{len(family)}")
    summary = f"generality: respellings {counts[0]}, novel {counts[1]}"
    request.node.user_properties.append(("generality", summary))
    if errors:
        raise ExceptionGroup(summary, errors)
    # Exact equality also rejects stale entries after an improvement. Delete, never add.
    assert sorted(f"{k} {v}" for k, v in failures.items()) == sorted(KNOWN.read_text().splitlines())


def preserve(source):
    """Read only the keys from the old probe library, never import or execute the old code."""
    assignments = {node.targets[0].id: node.value for node in ast.parse(source).body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    for family, probes in (("RESPELLINGS", RESPELLINGS), ("NOVEL", NOVEL)):
        keys = [ast.literal_eval(k) for k in assignments[family].keys]
        assert len(keys) == len(set(keys)) and not set(keys).difference(probes), family


def test_known_failures_only_shrink():
    """Same merge-base ratchet as the repository code-check allowlist."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=KNOWN.parent.parent, text=True).strip()

    path = f"tests/{KNOWN.name}"
    base = git("merge-base", "HEAD", "origin/master")
    if not git("ls-tree", "--name-only", base, "--", path):
        base = "HEAD"  # introducing branch
    preserve(git("show", f"{base}:tests/generality_probes.py"))
    before = git("show", f"{base}:{path}").splitlines()
    assert not set(KNOWN.read_text().splitlines()).difference(before)


def test_generality_plants(monkeypatch):
    """A changed coefficient, dropped premise, wrong VJP and loss of either kind of coverage must fire."""
    probe = RESPELLINGS["abs_twice"]
    g, inputs, finish = surround(probe.layout)
    _, (x,), compare, _ = example(probe, inputs)
    compare(x.abs())
    with pytest.raises(AssertionError):
        compare(x.abs().detach() + 0 * x)
    clean = coefficients(derive_for(finish(probe.reference(g, *inputs)), ADAM))
    match_shipped(clean, clean)
    wrong = clean.rows["W_in"]._replace(eps=Mono.of(width=5))
    with pytest.raises(AssertionError):
        match_shipped(clean._replace(rows={**clean.rows, "W_in": wrong}), clean)
    with pytest.raises(AssertionError):
        match_shipped(clean._replace(premises={**clean.premises, None: set()}), clean)

    source = KNOWN.with_name("generality_probes.py").read_text()
    preserve(source)
    for name in ("softmax_bias", "rms_user"):
        with monkeypatch.context() as patch:
            patch.delitem(NOVEL if name in NOVEL else RESPELLINGS, name)
            with pytest.raises(AssertionError):
                preserve(source)
