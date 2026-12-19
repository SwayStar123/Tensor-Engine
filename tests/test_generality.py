"""Measure breadth of the calculus, not just acceptance of a spelling in isolation."""
import ast
import subprocess
from dataclasses import replace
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
LIBRARY = KNOWN.with_name("generality_probes.py")
REGISTERED = RESPELLINGS.copy(), NOVEL.copy()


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
    # References name corresponding sites identically. Compare whole Stated records, not just tags.
    premises = {name: set(rule.assumes) for name, rule in rules.items()}
    premises[None] = set(result.stated)
    assert all(premises.values())
    return Answer(rows, result.factors, result.numeric_scales, premises)


def check_balance(rows, width, signal, definition, zero_init=False):
    """Independent hand check for the deriving variants, in log scales, besides graph equivalence.

    Hidden gradients share unit action across width. A diffuse readout input costs 1/width,
    cancelled by the aligned sum. Shared scalar gradients add diffusely at init, coherently later.
    """
    lift, read = rows["W_in"], rows["W_out"]
    assert lift.sigma == lift.mu == Mono()
    assert lift.grad + width == Mono()
    assert read.grad == signal
    assert read.sigma == read.mu and read.mu + width + signal == Mono()
    for row in rows.values():
        assert row.multiplier == row.beta1_clock == row.beta2_clock == Mono()
        assert row.init_std == row.sigma and row.lr == row.mu and row.decay + row.lr == Mono()
    assert lift.eps == lift.grad and read.eps == read.grad
    # Every current hidden projection has width fan-in, including a split into fixed heads.
    hidden = rows.keys() - {"W_in", "W_out"}
    operands = [p for p in t.walk(definition.out) if isinstance(p, t.Param)]
    if operands:
        p, = operands
        extra, = hidden
        learned = rows[extra]
        # Contracted axes contribute by CLT at init and coherently on a step. Only
        # retained parameter axes distinguish entries in the broadcast adjoint.
        fan = sum((l.dim.size for l in p.labels if l not in definition.out.labels), Mono())
        copies = width - sum((l.dim.size for l in p.labels if l in definition.out.labels), Mono())
        assert learned.sigma == (None if zero_init else -fan / 2)
        assert learned.mu + fan == Mono()
        assert learned.grad + width == copies and learned.eps + width == copies / 2
    else:
        for name in hidden:
            row = rows[name]
            assert row.sigma + width / 2 == Mono()
            assert row.mu == row.grad == row.eps == -width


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
    width = g.dims["d"].size
    signal = -width if probe.diffuse else Mono()
    if builder:
        ref, ports, reference = surround(probe.layout)
        start = len(ref.ops)
        shipped = builder(ref, *ports)
        check(ref, start, shipped, probe.transpose)
        expected = coefficients(derive_for(reference(shipped), ADAM))
        if not respelling:
            check_balance(expected.rows, width, signal, definition, probe.zero_init)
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
    # Removing a refusal requires an independent reference, never a generic success fallback.
    assert builder, "add a coefficient and premise oracle for this newly supported variant"
    match_shipped(result, expected)


def test_generality(request):
    assert (RESPELLINGS, NOVEL) == REGISTERED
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
    check_refusals([f"{k} {v}" for k, v in failures.items()], KNOWN.read_text().splitlines())


def check_refusals(found, allowed):
    # Exact equality also rejects stale entries after an improvement. Delete, never add.
    assert sorted(found) == sorted(allowed)


def inventory(source):
    """Keep term recipes and helpers, ignoring whitespace. Never execute historical source."""
    entries, names = {}, set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            entries[node.name] = ast.dump(node)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            family = node.targets[0].id
            for key, spec in zip(node.value.keys, node.value.values):
                identity = family, ast.literal_eval(key)
                assert identity not in entries
                names.add(identity)
                # A shipped decomposition can be added later, but never removed or changed.
                oracles = [kw for kw in spec.keywords if kw.arg == "shipped"]
                if oracles:
                    entries[identity, "shipped"] = ast.dump(oracles[0])
                    spec.keywords.remove(oracles[0])
                entries[identity] = ast.dump(spec)
    return entries, names


def ratchet(before, after, allowed, current, live):
    assert not set(current).difference(allowed)
    old, _ = inventory(before)
    new, names = inventory(after)
    assert names == live
    assert not {key for key, value in old.items() if new.get(key) != value}


def test_known_failures_only_shrink():
    """Same merge-base ratchet as the repository code-check allowlist."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=KNOWN.parent.parent, text=True).strip()

    path = f"tests/{KNOWN.name}"
    base = git("merge-base", "HEAD", "origin/master")
    if not git("ls-tree", "--name-only", base, "--", path):
        base = "HEAD"  # introducing branch
    live = {("RESPELLINGS", name) for name in RESPELLINGS} | {("NOVEL", name) for name in NOVEL}
    ratchet(git("show", f"{base}:tests/{LIBRARY.name}"), LIBRARY.read_text(),
            git("show", f"{base}:{path}").splitlines(), KNOWN.read_text().splitlines(), live)


def test_generality_plants():
    """Equal outputs need not give equal pullbacks, and equal coefficients need not carry equal premises."""
    probe = NOVEL["phase_gate"]
    g, inputs, finish = surround(probe.layout)
    definition, (x,), compare, _ = example(probe, inputs)
    y = probe.reference(x)
    compare(y)
    with pytest.raises(AssertionError):
        compare(probe.reference(x) + 1)
    with pytest.raises(AssertionError):
        compare(y.detach() + 0 * x)
    clean = coefficients(derive_for(finish(probe.shipped(g, *inputs)), ADAM))
    width = g.dims["d"].size
    match_shipped(clean, clean)
    check_balance(clean.rows, width, Mono(), definition)
    wrong = {**clean.rows, "W_in": clean.rows["W_in"]._replace(eps=width)}
    with pytest.raises(AssertionError):
        check_balance(wrong, width, Mono(), definition)
    for fault in (clean._replace(rows=wrong), clean._replace(factors={"probe": width}),
                  clean._replace(numeric={"probe": width})):
        with pytest.raises(AssertionError):
            match_shipped(fault, clean)
    for site in (None, "W_in"):
        required = clean.premises[site]
        one = next(iter(required))
        for changed in (set(), {replace(one, statement="unrelated")}):
            premises = {**clean.premises, site: (required - {one}) | changed}
            with pytest.raises(AssertionError):
                match_shipped(clean._replace(premises=premises), clean)


    bias = NOVEL["softmax_bias"]
    g, inputs, finish = surround(bias.layout)
    definition = example(bias, inputs)[0]
    rows = coefficients(derive_for(finish(bias.shipped(g, *inputs)), ADAM)).rows
    check_balance(rows, width, -width, definition, bias.zero_init)
    random = rows["probe_0"]._replace(sigma=Mono(), init_std=Mono())
    with pytest.raises(AssertionError):
        check_balance({**rows, "probe_0": random}, width, -width, definition, bias.zero_init)


def test_ratchet_plants():
    old = 'def f(x): return x + x\nNOVEL = {"a": Probe(f, r, diffuse=True, shipped=h), "b": Probe(g, s)}'
    live = {("NOVEL", "a"), ("NOVEL", "b")}
    ratchet(old, old, ["a"], [], live)
    for change in (old.replace("x + x", "x"), old.replace("g, s", "f, r"), old.replace("g, s", "g, r"),
                   old.replace("True", "False"), old.replace(", shipped=h", "")):
        with pytest.raises(AssertionError):
            ratchet(old, change, ["a"], [], live)
    for name in live:
        with pytest.raises(AssertionError):
            ratchet(old, old, ["a"], [], live - {name})
    with pytest.raises(AssertionError):
        ratchet(old, old, ["a"], ["b"], live)
    check_refusals(["a"], ["a"])
    for changed in ([], ["a", "b"]):
        with pytest.raises(AssertionError):
            check_refusals(changed, ["a"])
