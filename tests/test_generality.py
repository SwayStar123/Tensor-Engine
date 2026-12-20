"""Generality of user-written Defn terms under width transfer with Adam.

The score counts only successful, checked derivations. Known refusals stay in the
denominator, including non-law diagnostics such as a failure to match a hand rule.
Graph references are independent of define; both builds are also checked against execution.
The evidence snapshots protect the assumptions behind the measured coefficients, not a
claim that these finite examples prove a general law.
"""
import ast
import copy
import math
import pickle
import re
import subprocess
from collections import Counter
from dataclasses import fields, is_dataclass, replace
from fractions import Fraction
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple
from unittest.mock import Mock, patch

import pytest
import torch

from tensor_engine import ADAM, SGD, DerivationError, Graph, Mono, core, derive_for, measurable, parameterize, solve, uniqueness
from tensor_engine.assumptions import Checked, Decision, Deduplicated, Propagation, Stated, Verdict, entry_name
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.claims.core import claims_computed
from tensor_engine.calculus import update_descriptor
from tensor_engine.defn import term as t
from tensor_engine.desiderata import Desideratum
from tensor_engine.defn.correspondence import placed
from tensor_engine.param_geometry import param_geometry
from tensor_engine.defn.run import _Interpreter, interpret, is_run
from tensor_engine.lp import Certificate, SearchCertificate, verify
from tensor_engine.exponents import Affine, Var
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import COEFFICIENTS, PastCrossover, Status, unit_rules
from tensor_engine.primitives import of
from tensor_engine.primitives.base import default_start
from tensor_engine.solve import RayLimit, Violation, _exact_rows, solve_log, unattained_paths
from tensor_engine.sde import Exposure
from tensor_engine.roles import GEOMETRY_FIELDS, parameter_roles
from tensor_engine.provenance import memoized, zero_set
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_ops import Context
from tensor_engine.verification import BRIDGES, Level, charged, credited, statuses
from tensor_engine.torch_optim import EngineOptimizer, layout_item, stored_layout
from tests.generality_probes import NOVEL, RESPELLINGS
from tests.generality_wire import check_bundle

pytestmark = pytest.mark.usefixtures("one_thread")
KNOWN = Path(__file__).with_name("generality_known_failures.txt")
TERMS = KNOWN.with_name("generality_terms.txt")
PREMISES = KNOWN.with_name("generality_premises.txt")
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
        g.return_inputs.append(g.loss_inputs[0])
        return g

    return g, inputs[:2] if layout == "scores" else inputs, finish


def canonical(value, memo=None):
    """Keep actual axes and exact powers; include even the non-comparing links of nested Stated records."""
    if memo is None:
        memo = {}

    def visit(x):
        return canonical(x, memo)

    if isinstance(value, Mono):
        return ("Mono", tuple((axis, p.numerator, p.denominator) for axis, p in value.powers))
    if isinstance(value, Stated):
        if id(value) not in memo:
            # Hash child records once, not the expanded tree of shared obligations.
            payload = tuple((f.name, visit(getattr(value, f.name))) for f in fields(value))
            memo[id(value)] = value, ("Stated", value.name, sha256(repr(payload).encode()).hexdigest())
        return memo[id(value)][1]
    if is_dataclass(value) and not isinstance(value, type):
        return (type(value).__qualname__, tuple((f.name, visit(getattr(value, f.name)))
                                               for f in fields(value) if f.repr or f.compare))
    if isinstance(value, (tuple, list)):
        return tuple(map(visit, value))
    if isinstance(value, dict):
        return tuple(sorted(((visit(k), visit(v)) for k, v in value.items()), key=repr))
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(map(visit, value), key=repr))
    if callable(value):
        return value.__module__, value.__qualname__
    return value


def digest(value):
    return sha256(repr(canonical(value)).encode()).hexdigest()[:20]


def fingerprint(definition, *, structural=False):
    indexes, labels = {}, {}

    def freeze(value):
        if structural and type(value) in (int, float) and math.isfinite(value):
            return Fraction(value)
        if structural and isinstance(value, t.Label):
            # Alpha-renaming preserves which axes are shared and which are contracted.
            return (labels.setdefault(value, len(labels)), value.sort, value.dim, value.count,
                    freeze(value.extent), freeze(value.packed), None if is_run(value) else value.width or 1)
        if isinstance(value, t.Term):
            return indexes[id(value)]
        if isinstance(value, tuple):
            return tuple(map(freeze, value))
        if structural and is_dataclass(value):
            return (type(value).__qualname__, tuple((f.name, freeze(getattr(value, f.name))) for f in fields(value)))
        return value

    dag, pure = [], {}

    def record(node):
        annotations = {"name", "statistic", "slots", "axes"} if structural else set()
        entry = (type(node).__name__, tuple((f.name, freeze(getattr(node, f.name))) for f in fields(node)
                                            if f.name not in annotations))
        index = len(dag)
        # Reconstructing a pure expression is not another operation. Keep fresh resources distinct.
        if structural and not isinstance(node, (t.Param, t.Slot, t.Draw, t.Rec, t.Fold)):
            index = pure.setdefault(digest(entry), index)
        indexes[id(node)] = index
        if index == len(dag):
            dag.append(entry)

    for node in t.walk(definition.out, auxiliary=True):
        if isinstance(node, t.Rec):
            # Unused ports are declarations, not children visited by walk.
            for slot in (node.state, *node.at):
                if id(slot) not in indexes:
                    record(slot)
        record(node)
    assert "0x" not in repr(dag)
    return digest(dag)


def term_index(text):
    known, digests = {}, set()
    for line in text.splitlines():
        cohort, key, digest = line.split()
        assert key not in known and digest not in digests, line
        known[key] = (cohort, digest)
        digests.add(digest)
    return known


@cache
def registered_terms():
    return term_index(TERMS.read_text())


def distinct(registered, name, definition):
    key = fingerprint(definition, structural=True)
    assert key not in registered, f"{name} duplicates {registered.get(key)}"
    registered[key] = name


def check_term(name, definition, respelling, table=TERMS):
    known = registered_terms() if table == TERMS else term_index(table.read_text())
    assert known[name] == ("respelling" if respelling else "novel", fingerprint(definition))


def transferred(mono, ratios, base=1.):
    """Independent evaluation: the widths and base coefficients here are powers of two."""
    return base * math.prod(ratios[axis] ** float(power) for axis, power in mono.powers)


def check_groups(model, groups, writers=(), *, ratio=2, expected_rules=None, step=True):
    expected_rules = model.rules if expected_rules is None else expected_rules
    requested = {"width": ratio}
    assert model.shape.ratios == requested
    assert len(groups) == len(model.params) and {g["name"] for g in groups} == set(model.params)
    for group in groups:
        key = group["name"]
        assert len(group["params"]) == 1 and group["params"][0] is model.params[key]
        name = key.rsplit("__", 1)[0]
        rule, parameter = expected_rules[name], model.graph.params[name]
        assert stored_layout(group) == dict(group_ndim=len(parameter.group_dims), out_ndim=len(parameter.out_dims),
                                            side="out" if name in writers else "in", transposed=False, member_shape=None)
        for field, base in (("lr", .125), ("eps", 2**-10), ("weight_decay", .25)):
            assert group[field] == transferred(getattr(rule, field), requested, base), f"wrong rendered {field}"
        assert group["betas"] == (.5, .75)
        assert group["verification"] == {k: v.level.value for k, v in rule.verification.items()
                                         if k not in ("init_std", "multiplier")}
        assert group["optimizer"] == ADAM, "wrong optimizer descriptor"
        assert group["contract"] == (*rule.contract.update, layout_item(group))
    if step:
        check_steps(groups)


def check_stock(groups, stock):
    keys = {"name", "lr", "eps", "betas", "weight_decay", "verification", "gradient_coupled_l2"}
    assert len(groups) == len(stock)
    for group, ordinary in zip(groups, stock):
        assert ordinary.keys() == keys | {"stock", "params"}
        assert ordinary["stock"] == "AdamW"
        assert len(ordinary["params"]) == 1 and ordinary["params"][0] is group["params"][0]
        assert all(group[key] == ordinary[key] for key in keys)


def check_steps(groups):
    """Exercise the rendered layouts on independent copies; compare the first and a stateful update."""
    actual = EngineOptimizer([dict(g, params=[torch.nn.Parameter(g["params"][0].detach().clone())]) for g in groups])
    expected = torch.optim.AdamW([dict(params=[torch.nn.Parameter(g["params"][0].detach().clone())],
                                       **{k: g[k] for k in ("lr", "eps", "betas", "weight_decay")}) for g in groups])
    pairs = [(a["params"][0], b["params"][0]) for a, b in zip(actual.param_groups, expected.param_groups, strict=True)]
    generator = torch.Generator().manual_seed(411)
    for _ in range(2):
        for a, b in pairs:
            a.grad = torch.randn(a.shape, generator=generator, dtype=a.dtype)
            b.grad = a.grad.clone()
        actual.step()
        expected.step()
        for a, b in pairs:
            torch.testing.assert_close(a, b)


def check_matrices(model, seed, *, ratio=2, expected_rules=None):
    """Replay the iid draws in graph order, scaled by the base fan and the rendered transfer."""
    requested = {"width": ratio}
    assert model.shape.ratios == requested
    expected_rules = model.rules if expected_rules is None else expected_rules
    rng = torch.Generator().manual_seed(seed)
    for op in model.graph.ops:
        p = op.param
        if p is None:
            continue
        assert p.zero_init == (expected_rules[p.name].init_std is None)
        if p.is_matrix:
            assert not p.zero_init and default_start(op) == t.Start.DRAW
        elif p.zero_init or default_start(op) != t.Start.DRAW:
            continue
        stored = model.params[model.key(p.name, 0)]
        transposed = of(op).param_transposed(op) if p.is_matrix else False
        read, written = (p.out_dims, p.in_dims) if transposed else (p.in_dims, p.out_dims)
        scale = transferred(expected_rules[p.name].init_std, requested)
        std = scale / math.sqrt(math.prod(d.base_size for d in read))
        shape = tuple(int(transferred(d.size, requested, d.base_size)) for d in p.shape)
        assert tuple(stored.shape) == shape
        expected = torch.randn(shape, generator=rng) * std
        assert torch.equal(stored, expected), p.name
        if not p.is_matrix:
            continue
        if transposed:
            expected_shape = shape[len(read):] + shape[:len(read)]
            matrix = stored.reshape(math.prod(shape[:len(read)]), -1).mT
        else:
            expected_shape = shape
            matrix = stored.reshape(math.prod(shape[:len(written)]), -1)
        # The surrounding projections must actually use the checked draws and unit multipliers.
        generator = torch.Generator().manual_seed(seed + 1)
        x = torch.randn((2, 3, *expected_shape[len(written):]), generator=generator, requires_grad=True)
        reference = torch.nn.functional.linear(x.flatten(2), matrix)
        reference = reference.reshape(2, 3, *expected_shape[:len(written)])
        actual = model.execute(op, [x], 0)
        torch.testing.assert_close(actual, reference)
        seed_grad = torch.randn(reference.shape, generator=generator)
        for a, b in zip(torch.autograd.grad(actual, (x, stored), seed_grad),
                        torch.autograd.grad(reference, (x, stored), seed_grad), strict=True):
            torch.testing.assert_close(a, b)


def project(x, weight, contracted):
    """Project trailing features; pooling can leave just the batch in front."""
    flat = x.flatten(-contracted)
    return torch.nn.functional.linear(flat, weight.reshape(-1, flat.size(-1)))


def rule_snapshot(rules):
    """Include fields excluded from Rule equality (notably contract and verification)."""
    memo = {}
    return {name: {f.name: canonical(getattr(rule, f.name), memo) for f in fields(rule)}
            for name, rule in rules.items()}


def source_values(definition, ports, weight, ctx):
    """Populate shared values in dependency order. A recurrence owns its per-step body."""
    nodes = tuple(t.walk(definition.out, bodies=False))
    interp = _Interpreter(None, ports, weight, ctx)
    for node in nodes:
        if isinstance(node, (t.Input, t.Param)):
            interp.value(node)
    for node in nodes:
        interp.value(node)
    return interp, nodes


def example(probe, inputs, ratio=1, dtype=torch.float64):
    key = t.Label("k", t.KEY)
    ports = [t.Input((t.B, key if i and probe.layout in ("scores", "attention") else t.P,
                      *t.features(x.dims)), i) for i, x in enumerate(inputs)]
    definition = t.Defn(probe.term(*ports))
    rng = torch.Generator().manual_seed(151)

    ratios = {"width": ratio}

    def size(d):
        return int(transferred(d.size, ratios, d.base_size))

    def factor(op):
        return op.factor.value(ratios, op.attrs.get("base_factor", 1.))

    def sample(dims, leading=()):
        shape = (*leading, *map(size, dims))
        value = torch.randn(shape, generator=rng, dtype=dtype).clamp(-4, 4)
        if leading:
            value[0, 0, 0] = 0  # include the kink as well as both open half-lines
        return value.requires_grad_()

    xs = [sample(x.dims, (2, 3)) for x in inputs]
    params = [p for p in t.walk(definition.out) if isinstance(p, t.Param)]
    w = None
    if params:
        p, = params
        assert not probe.zero_init or p.start is t.Start.DRAW, "zero init overrides explicit start"
        w = sample(l.dim for l in p.labels)
    ctx = Context(size, lambda d: d.base_size, factor, lambda op: 1., lambda op: 1., lambda op: 1, {},
                  ratios=ratios, dtype=dtype)
    actual = interpret(definition, None, xs, w, ctx)
    if probe.mass_axes:
        check_mass(actual, probe.mass_axes)
    seed = torch.randn(actual.shape, generator=rng, dtype=actual.dtype)
    args = xs if w is None else [*xs, w]

    def compare(expected, leaves=args, transpose=False, source=actual, sources=args):
        torch.testing.assert_close(source, expected)
        gradients = list(torch.autograd.grad(expected, leaves, seed, allow_unused=True))
        assert all(g is not None for g in gradients), "missing pullback"
        if transpose:
            gradients[-1] = gradients[-1].mT
        for a, b in zip(torch.autograd.grad(source, sources, seed, retain_graph=True), gradients, strict=True):
            torch.testing.assert_close(a, b)

    state = rng.get_state()

    def check_expansion(result, rules, start, y, transpose=False, formula=None, check_source=False):
        rng.set_state(state)
        g = result.graph
        shape = Shape({k: d.base_size for k, d in g.dims.items()}, ratios.copy(), {})
        draw_seed = 321
        expected_rules = {k: replace(v, verification=dict(v.verification)) for k, v in rules.items()}
        before = rule_snapshot(expected_rules)
        unit = unit_rules(rules)
        assert not unit, "expected multiplier-free gauge"
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(draw_seed)
            model = GraphModel(g, result, rules, shape, unit=unit)
        assert all(p.dtype == torch.float32 for p in model.params.values()), "native storage dtype"
        assert rule_snapshot(model.rules) == before, "model changed rendered rules"
        original = dict(model.params.items())
        snapshot = {k: v.detach().clone() for k, v in original.items()}

        def unchanged():
            assert rule_snapshot(model.rules) == before, "model changed rendered rules"
            assert set(model.params) == snapshot.keys()
            for k, initial in snapshot.items():
                assert model.params[k] is original[k], f"replaced parameter {k}"
                assert model.params[k].dtype == initial.dtype and torch.equal(model.params[k], initial), (
                    f"modified parameter {k}")

        check_matrices(model, draw_seed, ratio=ratio, expected_rules=expected_rules)
        unchanged()
        snapshot = {k: v.to(dtype=dtype).requires_grad_() for k, v in snapshot.items()}
        if dtype != torch.float32:
            model.to(dtype=dtype)
        unchanged()

        # Rendering applies optimizer branch checks as well as model ray restrictions.
        writers = {x.name for x in inputs} if probe.stream_write else set()
        groups = param_groups(model, .125, 2**-10, ADAM, .25, base_betas=(.5, .75))
        exported = param_groups(model, .125, 2**-10, ADAM, .25, base_betas=(.5, .75), stock=True)
        check_groups(model, groups, writers, ratio=ratio, expected_rules=expected_rules)
        check_stock(groups, exported)
        unchanged()

        intermediates = []

        def adjoints(output, tensors, cotangent):
            active = [v for v in tensors if v.requires_grad]
            grads = iter(torch.autograd.grad(output, active, cotangent, allow_unused=True, retain_graph=True)
                         if active and output.requires_grad else [None] * len(active))
            for v in tensors:
                grad = next(grads) if v.requires_grad else None
                yield v.requires_grad, None if grad is None else grad.detach().clone()

        def witness(value, adjoint):
            active, grad = adjoint
            return value_key(value), active, None if grad is None else value_key(grad)

        def capture(values, flags, output, cotangent, ports, weight):
            grads = adjoints(output, values.values(), cotangent)
            boundary = {tensor.name for tensor in y.producer.inputs}
            normalized = output.detach().clone() if probe.mass_axes == (-1,) else None
            snapshot = {name: (flags[name], value.detach().clone(), grad, normalized if name in boundary else None)
                        for (name, value), grad in zip(values.items(), grads, strict=True)}
            intermediates.append(snapshot)
            if not check_source or not snapshot:
                return
            # Preserve multiplicity: equal forward values can have distinct adjoints at a kink.
            interp, nodes = source_values(definition, ports, weight, ctx)
            root = interp.value(definition.out).tensor
            parts = [interp.value(node).tensor for node in nodes
                     if node is not definition.out and not isinstance(node, (t.Input, t.Param))]
            # A normalization input is witnessed by both its output and its local pullback,
            # independent of which path through the source computes the logits.
            logits = []
            # Shared cuts can use a fused kernel with slightly different rounding.
            # Resolve equal-value buckets by exact adjoints; never reuse a witness.
            expected = {}
            for v, grad in zip(parts, adjoints(root, parts, cotangent)):
                value, active, pull = witness(v, grad)
                if probe.mass_axes == (-1,) and len(boundary) == 1 and v.shape == root.shape and active:
                    logits.append((v, grad[1]))
                expected.setdefault((value, active), {}).setdefault(pull, []).append(grad[1])
            for name, (_, v, grad, _) in snapshot.items():
                value, active, pull = witness(v, grad)
                bucket = expected.get((value, active))
                if not bucket and name in boundary and logits and not flags[name]:
                    torch.testing.assert_close(v.softmax(-1), output, msg="intermediate absent from source")
                    for target, adjoint in logits:
                        candidate = expected.get((value_key(target), active))
                        if not candidate or adjoint is None:
                            continue
                        offset = v - target
                        try:
                            torch.testing.assert_close(target.softmax(-1), root)
                            torch.testing.assert_close(offset, offset.mean(-1, keepdim=True).expand_as(offset))
                            torch.testing.assert_close(adjoint, grad[1])
                        except AssertionError:
                            continue
                        bucket = candidate
                        break
                assert bucket, "intermediate value or adjoint absent from source"
                key = pull if pull in bucket else next(iter(bucket))
                if key != pull:
                    assert len(bucket) == 1, "ambiguous adjoint absent from source"
                    torch.testing.assert_close(grad[1], bucket[key][-1], msg="adjoint absent from source")
                bucket[key].pop()
                if not bucket[key]:
                    del bucket[key]

        def whole(weight_key=None):
            # Independently wire the complete classifier, including the attention read and final head.
            projections = {}

            def linear(x, name):
                matrix = snapshot[model.key(name, 0)]
                flat = project(x, matrix, len(g.params[name].in_dims))
                shape = tuple(size(d) for d in g.params[name].out_dims)
                projections[name] = flat.reshape(*flat.shape[:-1], *shape)
                return projections[name]

            weight = snapshot[weight_key] if weight_key else None
            if transpose:
                weight = weight.mT

            data = sample((g.dims["feats"],), (2, 3))
            reference_data = data.detach().clone().requires_grad_()
            h = linear(reference_data, "W_in")
            ports = [h if port.name == "W_in" else linear(h, port.name).reshape_as(sampled)
                     for port, sampled in zip(inputs, xs)]
            if formula is None:
                target = interpret(definition, None, ports, weight, ctx)
            else:
                target = formula(*ports) if weight is None else formula(*ports, weight)
            local_reference = target
            if probe.layout == "scores":
                projections["weights"] = target.softmax(-1)
                target = projections["mix"] = projections["weights"] @ linear(h, "v")
            if probe.layout == "split":
                target = linear(target, "merge")
            expected = linear(target, "W_out")
            (actual,), recorded = model(None, inputs={"x": data}, record=True, retain_grad=True)
            unchanged()
            flags = {key: record[0] for key, record in intermediates[-1].items()}
            local = recorded[y.name][0]
            torch.testing.assert_close(local, local_reference, msg="wrong projected probe output")
            if probe.mass_axes:
                check_mass(local, probe.mass_axes)
            # Check the probe boundary itself: downstream operations could compensate.
            left = adjoints(local, [data, *original.values()], seed)
            right = adjoints(local_reference, [reference_data, *snapshot.values()], seed)
            for a, b in zip(left, right, strict=True):
                torch.testing.assert_close(a, b)
            capture({key: recorded[key][0] for key in flags}, flags, local, seed, ports, weight)
            torch.testing.assert_close(actual, expected)
            upstream = torch.randn(expected.shape, generator=rng, dtype=expected.dtype)
            unchanged()
            boundaries = [recorded[key][0] for key in projections]
            projections[y.name] = local_reference
            boundaries.append(local)
            left = adjoints(actual, boundaries, upstream)
            right = adjoints(expected, projections.values(), upstream)
            for name, value, a, b in zip(projections, boundaries, left, right, strict=True):
                torch.testing.assert_close(value, projections[name], msg=f"wrong projected value at {name}")
                torch.testing.assert_close(a, b, msg=f"wrong projected adjoint at {name}")
            labels = torch.arange(actual.numel() // actual.size(-1)).reshape(actual.shape[:-1]) % actual.size(-1)
            loss = loss_fn([actual], labels)
            oracle = -expected.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).mean()
            torch.testing.assert_close(loss, oracle, msg="cross-entropy loss")
            for a, b in zip(adjoints(loss, [actual, data, *original.values()], None),
                            adjoints(oracle, [expected, reference_data, *snapshot.values()], None), strict=True):
                torch.testing.assert_close(a, b, msg="cross-entropy pullback")
            grads = torch.autograd.grad(actual, [data, *original.values()], upstream)
            expected_grads = torch.autograd.grad(expected, [reference_data, *snapshot.values()], upstream)
            for a, b in zip(grads, expected_grads, strict=True):
                torch.testing.assert_close(a, b)
            unchanged()
            # Exercise the actual group references with the full-model VJP, not just detached copies.
            check_groups(model, groups, writers, ratio=ratio, expected_rules=expected_rules, step=False)
            check_stock(groups, exported)
            optimizer = EngineOptimizer([dict(group) for group in groups])
            targets = {k: torch.nn.Parameter(v.detach().clone()) for k, v in snapshot.items()}
            stock = torch.optim.AdamW([dict(group, params=[targets[group["name"]]]) for group in exported])
            for i, key in enumerate(original, 1):
                original[key].grad = grads[i]
                targets[key].grad = expected_grads[i]
            optimizer.step()
            stock.step()
            with torch.no_grad():
                for key, parameter in original.items():
                    assert model.params[key] is parameter
                    torch.testing.assert_close(parameter, targets[key])
                    parameter.copy_(snapshot[key])
                    parameter.grad = None

        def execute(weight=None):
            flags = {}
            values = {x.name: v for x, v in zip(inputs, xs)}
            for op in g.ops[start:]:
                values[op.output.name] = model.execute(op, [values[x.name] for x in op.inputs], 0)
                if op.output.name == y.name:
                    capture({k: values[k] for k in flags}, flags, values[y.name], seed, xs, weight)
                    return values[y.name]
                flags[op.output.name] = op.param is not None
            raise AssertionError(y.name)

        if not params:
            compare(execute())
            whole()
            return intermediates
        op = next(op for op in g.ops[start:] if op.param)
        weight_key = model.key(op.param.name, 0)
        stored = model.params[weight_key]
        source, = params
        assert op.param.zero_init == probe.zero_init
        if probe.zero_init:
            assert not torch.count_nonzero(stored)
        elif source.start is t.Start.ONES:
            scale = transferred(expected_rules[op.param.name].init_std, ratios)
            assert torch.equal(stored, torch.full_like(stored, scale))
        else:
            assert source.start is t.Start.DRAW and default_start(op) is t.Start.DRAW
        # A zero-valued operand still has a pullback. Check it before sampling a trained value.
        initial = (stored.mT if transpose else stored).detach().clone().requires_grad_()
        compare(execute(initial), [*xs, stored], transpose, interpret(definition, None, xs, initial, ctx), [*xs, initial])
        whole(weight_key)
        with torch.no_grad():
            stored.copy_(w.mT if transpose else w)
            snapshot[weight_key].copy_(w.mT if transpose else w)
        compare(execute(w), [*xs, stored], transpose)
        whole(weight_key)
        return intermediates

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
    step_share: object
    qualified_by: tuple
    decay_reading: object
    decay_readings: tuple


class GradientBound(NamedTuple):
    name: str
    kind: str
    evidence: tuple


class Answer(NamedTuple):
    rows: dict[str, Coefficients]
    factors: dict
    numeric: dict
    premises: dict
    tensors: dict


def gradient_evidence(result):
    """Retain cut evidence where it originates, not copied onto every upstream parameter."""
    weak, tensors = result.unattained_grads
    bounds = ({GradientBound(n, "parameter", ()) for n in weak}
              | {GradientBound(n, "tensor", ()) for n in tensors}
              | {GradientBound(n, "cut", (index,)) for n, index in result.unattained_cuts})
    graph = result.graph
    zero = {name for name, p in result.params.items() if p.sigma is None and p.mu is not None}
    with memoized(zero_set(result)):
        paths = unattained_paths(graph, result.assumptions, zero)
    names = {id(op): op.output.name for op in graph.ops}
    for key, reasons in paths.why.items():
        if isinstance(key, tuple):
            bounds.add(GradientBound(names[key[0]], "edge", (key[1], *reasons)))
        else:
            bounds.add(GradientBound(key, "use", tuple(reasons)))
    return bounds


def evaluated(result):
    trained = result.trained_uses
    return {GradientBound(name, "scales", (scales.sigma, scales.mu, scales.grown,
                                                             name in result.gradient_uses, name in trained))
                              for name, scales in result.scales.items()}


def choices(owner, prefix=""):
    """Read the graph's effective modelling choices using the declared name-bearing fields."""
    for field in fields(owner):
        key = prefix + field.name
        value = getattr(owner, field.name)
        if field.metadata.get("nested") and value is not None:
            yield from choices(value, key + ".")
        elif field.metadata.get("names") and value is not None:
            yield GradientBound(key, "overrides", ())
            for item in value:
                yield GradientBound(entry_name(item), "choice/" + key, item[1:] if isinstance(item, tuple) else ())
        else:
            yield GradientBound(key, "choice", (value,))


def exchange_evidence(result):
    certified = {c.params: c.stated for c in result.exchange_certificates}
    assert len(certified) == len(result.exchange_certificates)
    reasons = result.uncertified_exchanges
    assert not certified.keys() & reasons.keys()
    assert certified.keys() | reasons.keys() == {e.params for e in result.exchanges}
    decisions = {d.name: d.reason for d in result.decided if d.outcome == Decision.DERIVED}
    records = set()
    for exchange in result.exchanges:
        names, obligation = exchange.params, exchange.stated
        assert names == obligation.at and set(names) <= result.params.keys()
        if names in certified:
            assert evidence_key(certified[names]) == evidence_key(obligation)
            assert ", ".join(names) + ":" in decisions.get(obligation.name, "")
            assert obligation not in result.stated
        else:
            assert reasons[names] and obligation in result.stated
        records.add(GradientBound(obligation.name, "exchange",
                                  (names, exchange.orders, evidence_key(obligation), reasons.get(names))))
    assert len(records) == len(result.exchanges)
    return records


def check_indices(c):
    """The LP checker indexes Python lists. Exclude negative, wrapped and non-integer indices first."""
    def indices(keys, limit):
        assert all(type(i) is int and 0 <= i < limit for i in keys), "certificate index out of domain"

    n = len(c.names)
    assert len(c.point) == n, "wrong certificate point dimension"
    indices(c.objectives, n)
    indices(c.pin_values, n)
    for form, _ in c.rows:
        indices(form, n)
    for alternatives in c.disjunctions:
        for form, _ in alternatives:
            indices(form, n)
    if isinstance(c, SearchCertificate):
        assert len(c.disjunction_whys) == len(c.disjunctions)
        pending = [(c.tree, c.whys)]
        while pending:
            node, reasons = pending.pop()
            indices(node.split or (), len(c.disjunctions))
            if node.leaf is not None:
                leaf = node.leaf
                assert leaf.names == c.names and leaf.whys == reasons, "wrong search leaf metadata"
                assert leaf.label == c.label and leaf.weights == c.weights and leaf.pin_values == c.pin_values
                assert leaf.objectives == ([] if leaf.infeasible else c.objectives), "wrong search objectives"
                check_indices(leaf)
                assert not leaf.frozen and not leaf.loss, "unexpected leaf tags"
            else:
                branch = reasons + [c.disjunction_whys[i] for i in node.split]
                pending.extend((child, branch) for child in node.children)
        return
    # Ordinary solve results and search leaves have no union extension.
    assert c.base_row_count is None and not c.disjunctions and not c.disjunction_whys and not c.levels, (
        "unexpected ordinary certificate extension")
    indices((*c.pins, *c.loss), n)
    indices(c.frozen, len(c.rows))
    indices(c.infeasible, len(c.rows))
    for target, dual in c.steps:
        indices((target,), n)
        indices(dual, len(c.rows))


def certificate(result, request=None):
    """These one-axis fits return one certificate for the final width solve."""
    assert len(result.certificates) == 1
    c, = result.certificates
    check_indices(c)
    if isinstance(c, Certificate):
        assert not c.frozen and not c.loss, "unexpected ordinary certificate tags"
    assert len(c.whys) == len(c.rows) and all(c.whys), "missing certificate row reasons"
    assert c.label == "width" and c.weights == {"width": 1}
    assert c.point and c.rows and c.objectives and len(set(c.names)) == len(c.names)
    stages = len(c.steps) if isinstance(c, Certificate) else 0
    assert result.certification == ("solves=1", f"stages={stages}", f"searches={int(isinstance(c, SearchCertificate))}",
                                    "weighted=1")
    if request is not None:
        index = {v: i for i, v in enumerate(request.variables)}
        assert c.names == list(map(str, request.variables))
        requested_rows = list(request.rows)
        assert all(d.alternatives for d in request.desiderata)
        if request.desiderata:
            assert isinstance(c, SearchCertificate), "ordinary certificate omits requested requirements"
            requested_rows += [(d.alternatives[0], d.why) for d in request.desiderata if len(d.alternatives) == 1]
        assert c.whys == [str(why) for _, why in requested_rows], "solver row reason mismatch"
        assert c.disjunction_whys == [d.why for d in request.desiderata if len(d.alternatives) > 1]
        weights = {request.axis: Fraction(1)} if isinstance(request.axis, str) else request.axis
        assert weights == c.weights
        assert set(request.order) | set(request.pinned) <= request.solution.keys()
        assert all(c.point[index[v]] == value for v, value in request.solution.items())
        rows = _exact_rows([expr for expr, _ in requested_rows], index, weights)
        objectives = [index[v] for v in request.order if v not in request.pinned]
        pins = {index[v]: value for v, value in request.pinned.items() if v in index}
        assert c.objectives == objectives, "certificate objectives differ from request"
        assert c.pin_values == pins and c.rows == rows
        assert not verify(c, rows=rows, objectives=objectives, pins=pins)
        assert c.disjunctions == [_exact_rows(d.alternatives, index, weights) for d in request.desiderata
                                  if len(d.alternatives) > 1]
    assert not verify(c)
    point = dict(zip(c.names, c.point, strict=True))
    primal = dict(enumerate(c.point))
    gradients = {f"grad[{name}]": p.grad.at(c.weights) for name, p in result.params.items()}
    assert c.samples == gradients and c.sample_inputs.keys() == gradients.keys()
    assert all(data == primal for data in c.sample_inputs.values())
    assert result.outside_domain is None
    public = result.rules_along(c.weights)
    assert isinstance(public, dict)
    for name, row in result.params.items():
        for key in ("sigma", "mu"):
            scale = getattr(row, key)
            label = f"{key}[{name}]"
            assert public[label] == (None if scale is None else scale.at(c.weights))
            if scale is not None:
                assert point[label] == public[label]


def check_union(call, lp, base, variables):
    """These probes have no unmet requirements: certify the whole unrelaxed union."""
    requirements = tuple(dict.fromkeys((*call.requested, *call.pruning.before)))
    assert call.desiderata == requirements
    assert lp.levels == [0] * len(requirements), "relaxed or missing requirement"
    rows = list(base)
    choices = []
    for item in requirements:
        alternatives = [({variables[v]: Fraction(q) for v, q in expr.coeffs}, -expr.const.at({"width": 1}))
                        for expr in item.alternatives]
        assert alternatives
        if len(alternatives) == 1:
            rows.extend(alternatives)
        else:
            choices.append(alternatives)
    assert lp.base_row_count == len(rows) and lp.rows[:len(rows)] == rows, "wrong union rows"
    assert lp.disjunctions == choices, "wrong union disjunctions"
    for selected, alternatives in zip(lp.rows[len(rows):], choices, strict=True):
        assert selected in alternatives, "not a selected alternative"


def check_pruning(result, calls):
    assert calls and all(call.pruning == result.pruning for call in calls)
    # Keep request data independent of the proof producer and serializer.
    call, = copy.deepcopy(calls)
    proofs = [uniqueness.analyse(c).certificate for c in calls]
    payload = sc.solver_request(result, copy.deepcopy(calls), copy.deepcopy(proofs))
    # Require the entire pruning input on the wire, not just an accepted (possibly empty) replay.
    variables = {var: i for i, var in enumerate(call.variables)}
    def row_text(row):
        form, bound = row
        entries = ",".join(f"{i}:{c}" for i, c in sorted(form.items()) if c)
        return f"{bound} {entries or '-'}"

    base = _exact_rows([expr for expr, _ in call.rows], variables, {"width": Fraction(1)})
    lp = proofs[0].lp
    assert lp.names == list(map(str, call.variables)) and len(lp.point) == len(call.variables), "wrong union dimension"
    assert all(len(g.dir) == len(call.variables) for g in proofs[0].gauge)
    assert all(len(t.point) == len(call.variables) for t in proofs[0].tradeoffs)
    check_union(call, lp, base, variables)
    assert all(lp.point[variables[v]] == value for v, value in call.solution.items())
    expected = []
    for label, rows in (("before", call.pruning.before), ("after", call.pruning.after)):
        for row in rows:
            forms = _exact_rows(row.alternatives, variables, {"width": Fraction(1)})
            expected.append(label + " " + " ".join(map(row_text, forms)))
    lines = payload.splitlines()
    assert lines[:2] == ["solver", "solve"]
    solve_lines = lines[:next((i for i, line in enumerate(lines) if line == "search"), len(lines))]
    frozen = [i for i, (_, why) in enumerate(call.rows) if isinstance(why, solve.Frozen)]
    loss = [i for i, v in enumerate(call.variables) if v.owner in call.loss and v.kind not in solve.RULE_KINDS]
    for key, indices in (("loss", loss), ("frozen", frozen)):
        expected_indices = [key + " " + ",".join(map(str, indices))] if indices else []
        assert [s for s in solve_lines if s.startswith(key + " ")] == expected_indices, f"wrong solver {key}"
    assert lines[2:2 + len(lp.rows)] == ["row " + row_text(r) for r in lp.rows], "solver wire rows changed"
    assert lines[2 + len(lp.rows)] == f"base {len(base)}", "wrong solver base count"
    assert [s for s in lines if s.startswith("point ")][0] == "point " + " ".join(map(str, lp.point))
    assert [s for s in lines if s.startswith(("before ", "after "))] == expected, "missing pruning trace"
    steps = [s.split()[:3] for s in lines if s.startswith("prune ")]
    assert steps == [["prune", s.kind, str(s.position)] for s in call.pruning.steps], "wrong pruning steps"
    assert lines.count("solve") == 1
    assert lines == [line.strip() for line in lines]
    assert [s for s in solve_lines if s.startswith("row ")] == ["row " + row_text(r) for r in lp.rows]
    assert [s for s in solve_lines if s.startswith("base ")] == [f"base {len(base)}"]
    assert [s for s in solve_lines if s.startswith("pin ")] == [f"pin {i}" for i in lp.pins]
    assert set(lp.pins) == {variables[v] for v in call.pinned if v in variables}
    assert [target for target, _ in lp.steps] == [variables[v] for v in call.order if v not in call.pinned]
    assert [s for s in solve_lines if s.startswith("step ")] == [
        f"step {target} {sc.form_text(form)}" for target, form in lp.steps]
    # Require the canonical complete bundle too: neither missing nor additional wire blocks.
    searches = [c for c in result.certificates if isinstance(c, SearchCertificate)]
    envelopes = sc.envelope_rules(result, calls)
    assert not envelopes and not call.fixed_point, "expected a single width LP with no fixed-point extension"
    assert lines.count("search") == len(searches), "changed solver bundle"
    check_bundle(payload, proofs[0], searches, len(base))
    reply = core.request(payload)
    assert reply == (f"ok solves=1 searches={len(searches)} envelopes={len(envelopes)} "
                     f"fixed={int(bool(call.fixed_point))}"), reply


def check_fixture(result, request):
    for graph in (result.graph, result.source):
        assert graph is not None
        logits, = graph.loss_inputs
        assert logits is graph.tensors["W_out"] and graph.return_inputs == [logits]
        assert graph.objectives == {logits: CROSS_ENTROPY}, "wrong classifier objective"
    assert not result.given_inits and not result.pretraining and result.derived_with == ((), {}), "supplied init"
    assert not result.held_check and not result.held_maximal
    expected = {Var(kind, key) for key, p in result.source.params.items()
                for kind in ("sigma", "mu") if kind != "sigma" or not p.zero_init}
    assert not request.pinned and Counter(request.order) == Counter(expected), "expected unrestricted objectives"
    assert request.loss == ("W_out",), "wrong loss variables"


def derive_with_request(graph):
    def derive():
        nonlocal result
        result = derive_for(graph, ADAM)
        return result

    def observed(rows, prune=solve._pruned):
        before = canonical(rows)
        trace = prune(rows)
        assert before == canonical(trace.before), "pruning changed original requirements"
        return trace

    result = None
    with patch.object(solve, "_pruned", observed):
        calls = sc.capture(derive, returned_only=True)
    call, = calls
    request = copy.deepcopy(replace(call, desiderata=call.requested, fixed_point=None))
    check_fixture(result, request)
    check_pruning(result, calls)
    certificate(result, request)
    return result, request


def derive_checked(graph):
    return derive_with_request(graph)[0]


def coefficients(result, rules=None, rendered=None, request=None):
    certificate(result, request)
    if request is not None:
        check_fixture(result, request)
    assert result.eps_sized == ADAM and not result.eps_unsettled, "unsettled Adam epsilon"
    assert not result.capped_shares and not result.proof_forms_capped and not result.under_read, "unexpected share fallback"
    assert not result.coupled, "unexpected coupling in a single-axis solve"
    assert not result.joint_optimality_unchecked, "unchecked joint optimality"
    assert result.reads is not None and result.exempt is not None
    assert not result.coupled_unmet and not result.desiderata_conflicts
    assert not result.unstepped and not result.unreached
    assert not result.capture, "unexpected input capture for plain Adam"
    assert result.deduplicated.keys() <= result.params.keys()
    assert not result.unsettled and not result.issues and not result.unsound and not result.violations
    assert result.outside_domain is None and not result.ray_limits
    assert result.factors == {}, "unexpected free factor"
    assert result.numeric_scales == {}, "unexpected numeric scale"
    if rendered is None:
        with claims_computed() as rendered:
            built = parameterize(result, ADAM)
        if rules is None:
            rules = built
    roles = parameter_roles(result.graph)
    geometry = param_geometry(result.graph)
    assert rules.keys() == result.params.keys()
    assert result.scales.keys() == result.params.keys() and result.evaluated_factors == result.factors
    required = {s.name for s in charged(result, rules)}
    rows = {}
    for name, p in result.params.items():
        r = rules[name]
        assert p.geometry == geometry[name], "incorrect parameter geometry"
        assert p.geometry.fan_in == volume(p.param.in_dims) and p.geometry.fan_out == volume(p.param.out_dims)
        assert (result.scales[name].sigma, result.scales[name].mu) == (p.sigma, p.mu)
        assert r.shape == " x ".join(d.name for d in p.param.shape)
        assert all(getattr(r, field) is None for field in ("corrector_status", "offset_certificate_status",
                                                           "biased_drift", "augmented_state", "memory_class",
                                                           "response_source"))
        assert r.capture is None, "unexpected rendered input capture"
        assert canonical(r.deduplicated) == canonical(result.deduplicated.get(name, ())), "changed discharge"
        for child, parent, claim in r.deduplicated:
            assert parent in r.assumes and child.name not in {s.name for s in r.assumes}
            assert parent.deduplicates(child) and parent.entailment(child) == claim
        assert r.update == update_descriptor(ADAM, p.param, p.geometry), "wrong update descriptor"
        assert r.stock == "AdamW" and r.update_identity == ("adam", False) and r.exposure == Exposure()
        assert r.role is not None and r.role == roles[name] and set(r.role.gates) <= result.params.keys()
        assert r.status is Status.STEPPED and r.param == name == p.param.name
        assert not r.refused and not r.past_crossover and not r.ray_limits and not r.lr_crossovers
        row = Coefficients(p.sigma, p.mu, p.grad, r.multiplier, r.init_std, r.lr, r.eps, r.weight_decay,
                           r.one_minus_beta1, r.one_minus_beta2, r.step_share, r.qualified_by,
                           r.decay_reading, r.decay_readings)
        assert all(isinstance(v, Mono) or v is None and k in ("sigma", "init_std") for k, v in list(row._asdict().items())[:10])
        assert r.verification.keys() == {k for k in COEFFICIENTS if getattr(r, k) is not None}
        for credit in r.verification.values():
            assert credit.level == Level.STATED and set(credit.stated) == required
            assert not credit.misses and not credit.issues
        rows[name] = row
    # Ordinary Stated equality ignores classification. Check it before deduplicating.
    memo = {}

    def records(items):
        unique = {}
        for item in items:
            key = evidence_key(item, memo)
            assert unique.setdefault(item, key) == key, f"conflicting evidence: {item.name}"
        return set(unique)

    premises = {name: records(rule.assumes) for name, rule in rules.items()}
    premises[None] = records(result.stated)
    premises.update({f"param/{k}": records(v) for k, v in result.param_stated.items() if v})
    premises["qualification"] = {GradientBound(name, "scope", (r.step_share, r.qualified_by,
                                                               r.decay_reading, r.decay_readings))
                                  for name, r in rules.items()}
    premises["supports"] = {GradientBound(name, "conditional epsilon", tuple(p.eps_support))
                            for name, p in result.params.items()}
    # Every field above is checked against this same set. Pin each relationship independently
    # so that adding one more assumption is an additive change to the inventory.
    premises["charged"] = {GradientBound(name, "required by every coefficient", ()) for name in required}
    premises["verification"] = {GradientBound(name, "proof", tuple(sorted(rule.verification.items())))
                                for name, rule in rules.items()}
    assert all(premises.values())
    gaps, = {credit.uncredited for r in rules.values() for credit in r.verification.values()}
    premises["uncredited"] = {GradientBound(k, "missing proof", ()) for k in gaps}
    premises.update({f"op/{key}": records(items) for key, items in result.op_stated.items() if items})
    facts = measurable.analyse(result.graph)
    for op in result.graph.ops:
        premises[f"effective/{op.output.name}"] = records(result.stated_at(op, facts))
    for key, decisions in [("obligations", result.decided), *((f"rule/{k}", r.decided) for k, r in rules.items())]:
        assert not any(d.outcome == Decision.FAILED for d in decisions)
        premises[key] = set(decisions)
    premises.update({f"row/{quantity}/{key}": records(regimes)
                     for (quantity, key), regimes in result.row_regimes.items()})
    premises["discharges"] = {GradientBound(k, "discharged", tuple(items))
                              for k, items in result.deduplicated.items() if items}
    premises["requested"] = {GradientBound(row.why, "desideratum",
                                           (row.family, row.alternatives, row.frozen, row.witness))
                             for row in result.pruning.before}
    premises["requirements"] = {GradientBound(row.why, "desideratum",
                                              (row.family, row.alternatives, row.frozen, row.witness))
                                for row in result.desiderata_built}
    premises["enforcement"] = {GradientBound(key, kind, tuple(values))
                               for kind in ("enforced", "bound") for key, values in getattr(result, kind).items()}
    premises["evaluated"] = evaluated(result)
    regimes = result.regimes()
    premises["reads"] = {GradientBound(r.op, "read", (r, r.forward, r.change, r.enforced,
                                                       tuple(sorted(regimes[r].items())) if isinstance(regimes[r], dict)
                                                       else regimes[r])) for r in result.reads}
    premises["exchanges"] = exchange_evidence(result)
    premises["gradients"] = gradient_evidence(result)
    premises["gradient_qualifications"] = {
        GradientBound(k, "conditional gradient", (p.unproven, p.proven_grad, p.grad_peak, p.eps_gradient,
                                                   p.layer_grads, p.structure)) for k, p in result.params.items()}
    premises["model"] = set(choices(result.assumptions))
    premises["built"] = {GradientBound(k, "built change", (value,)) for k, value in result.built_changes.items()}
    premises["geometry"] = {GradientBound(k, "geometry", (p.geometry,)) for k, p in result.params.items()}
    premises["roles"] = {GradientBound(k, "role", (r.role.role_key, r.role.gates)) for k, r in rules.items()}
    for key, items in result.grown_operators.items():
        premises[f"operator/{key}"] = records(items or ())
    premises["operators"] = {GradientBound(k, "refuted operator" if v is None else "grown operator", ())
                             for k, v in result.grown_operators.items()}
    premises["assumed"] = {GradientBound(text, "assumed", ()) for text in result.assumed}
    premises["conventions"] = records(result.conventions)
    premises["gradient_sized"] = {GradientBound(name, "gradient-sized", ()) for name in result.gradient_sized}
    premises["rendered"] = {GradientBound(name, "rendered claim", ()) for name in rendered}
    premises["claims"] = {GradientBound(name, "claim", ()) for name in result.claims_read}
    premises["refutations"] = {GradientBound(site, "refuted", (reason,)) for site, reason in result.refuted_premises}
    assert all(op.factor == Mono() for op in result.graph.ops if op.has_factor)
    channels = ("forward", "attained_forward", "grad", "delta", "own", "attained_delta", "unattained_delta",
                "attained_own")
    scales = {site: {k: getattr(result, k)[site] for k in channels if site in getattr(result, k)}
              for site in result.graph.tensors}
    exempt = frozenset(result.exempt)
    assert not replace(result, exempt=exempt).unmet()
    for site, values in scales.items():
        values.update(exempt=site in exempt, refusal_only=site in result.refusal_only_attainment)
    premises["crossovers"] = {GradientBound(site, "crossover", (quantity, tuple(records)))
                               for (quantity, site), records in result.crossovers.items()}
    premises["tensor_scales"] = {GradientBound(site, "channels", tuple(values.items()))
                                 for site, values in scales.items()}
    return Answer(rows, result.factors, result.numeric_scales, premises, scales)


def volume(dims):
    return sum((d.size for d in dims), Mono())


def check_balance(rows, graph, output, probe, graph_inputs=()):
    """Independent dimensional checks on the reference, not a second solver.

    In these fixed-length models each output adjoint shares unit action over its
    features. A diffuse probability vector has unit mass, not unit entries.
    Mono arithmetic adds log-scales.
    """
    for op in graph.ops:
        p = op.param
        if p is None:
            continue
        row = rows[p.name]
        assert row.multiplier == row.beta1_clock == row.beta2_clock == Mono()
        assert row.init_std == row.sigma and row.lr == row.mu and row.decay + row.lr == Mono()
        size = volume(op.output.dims)
        if p.is_matrix:
            # Aligned updates sum coherently. Hidden init sums diffusely, a fixed
            # readout starts at its step scale, and each weight VJP reads its input.
            fan = volume(p.in_dims)
            # Sequence length is fixed here; only normalized feature axes grow.
            axes = [output.dims[i] for i in probe.mass_axes if -len(output.dims) <= i < 0]
            signal = -volume(axes) if any(x is output for x in op.inputs) else Mono()
            # For an unscaled inner product both operands share the coherent sum cost.
            paired = probe.layout in ("scores", "attention") and any(op.output is x for x in graph_inputs[:2])
            share = size / 2 if paired else Mono()
            assert row.mu + fan + signal + share == Mono()
            assert row.sigma == (row.mu if size == Mono() else row.mu + fan / 2)
            assert row.eps + size == signal and row.grad == row.eps + share
        else:
            # Diagonal and additive writes: coherent broadcast gradient, diffuse at init.
            copies = size - volume(p.shape)
            assert row.sigma == (None if probe.zero_init else Mono())
            assert row.mu == Mono()
            assert row.grad + size == copies and row.eps + size == copies / 2


def required_premises(text):
    """Previously stated premises by probe and site (* = derivation), independent of both live graphs."""
    required = set()
    for line in text.splitlines():
        if line.startswith("["):
            sites = line[1:-1].split()
        else:
            required.update((site, line) for site in sites)
    return required


@cache
def premise_index():
    index = {}
    for site, line in required_premises(PREMISES.read_text()):
        index.setdefault(site.partition(":")[0], set()).add((site, line))
    return index


def evidence_key(s, memo=None):
    if isinstance(s, GradientBound) and s.kind == "proof":
        # Claim gaps and the individual premise links have their own ratchets.
        s = s._replace(evidence=tuple((k, replace(v, uncredited=(), stated=())) for k, v in s.evidence))
    return canonical(s, memo)


def evidence_rows(name, answer):
    # Stated's record includes its mathematical statement, evidence and application sites.
    memo = {}
    actual = {(f"{name}:{site or '*'}", f"{s.name} {digest(evidence_key(s, memo))}")
              for site, statements in answer.premises.items() for s in statements}
    return actual


def check_premises(name, answer, baseline=None):
    actual = evidence_rows(name, answer)
    needed = premise_index()[name] if baseline is None else baseline
    assert actual == needed, (needed - actual, actual - needed)


def match_shipped(actual, reference, aliases=None):
    # Compare corresponding expansion sites, including names embedded in local statements.
    aliases = aliases or {}
    assert all(aliases.values()), "unmapped site: provide an explicit correspondence"

    def rename(text):
        if not aliases or text is None:
            return text
        # Only the site slots of diagnostics, never a free-standing mathematical "at ...".
        return re.sub(r"(?:^\w+(?=:| is Theta| used more|'s own)|(?<=read by )\w+|(?<=\) at )\w+)",
                      lambda m: aliases.get(m[0], m[0]), text)

    assert canonical(actual.rows) == canonical({aliases.get(k, k): v for k, v in reference.rows.items()})
    for key, channels in reference.tensors.items():
        assert actual.tensors[aliases.get(key, key)] == channels, key
    # All these graphs use fixed multipliers and literals, no free factors or transferred constants.
    assert actual.factors == reference.factors == {}
    assert actual.numeric == reference.numeric == {}
    def statement_name(name):
        if name.startswith(("nondegenerate read at ", "non-lazy tensor at ", solve.BROADCAST_MEAN_PREFIX)):
            return re.sub(r"(?<= at )\w+", lambda m: aliases.get(m[0], m[0]), name)
        return name

    def diagnostic(text):
        # A site prefix can own a sorted list of reasons whose order changes after renaming.
        if "; " not in text:
            return rename(text)
        site, separator, reasons = text.partition(": ")
        if not separator:
            return rename(text)
        return aliases.get(site, site) + separator + "; ".join(sorted(map(rename, reasons.split("; "))))

    def affine(term):
        coeffs = ((replace(v, owner=aliases.get(v.owner, v.owner)), c) for v, c in term.coeffs)
        return replace(term, coeffs=tuple(sorted(coeffs, key=lambda pair: (pair[0].kind, pair[0].owner))))

    def translate(witness):
        if witness is None or not aliases:
            return witness
        return replace(witness, use=rename(witness.use), terms=tuple(map(affine, witness.terms)))

    def comparison_key(s):
        def terms(items):
            return frozenset(Counter(items).items())

        def witness(w):
            return None if w is None else (w.use, terms(w.terms))

        if isinstance(s, GradientBound):
            if s.kind == "desideratum":
                family, options, frozen, proof = s.evidence
                return s._replace(evidence=(family, terms(options), frozen, witness(proof)))
            if s.kind == "read":
                r, forward, change, enforced, verdict = s.evidence
                # The op kind identifies the implementation, not the mathematical read.
                return s._replace(evidence=(replace(r, kind=""), witness(forward), witness(change), enforced, verdict))
        return evidence_key(s, memo)

    def corresponding(s):
        if isinstance(s, GradientBound):
            if s.kind == "required by every coefficient":
                return s._replace(name=statement_name(s.name))
            if s.kind == "desideratum":
                family, options, frozen, witness = s.evidence
                return s._replace(name=rename(s.name), evidence=(family, tuple(map(affine, options)), frozen,
                                                               translate(witness)))
            if s.kind == "choice/broadcast_means":
                mean, = s.evidence
                if mean.statistic:
                    old = f" at {s.name}"
                    text = mean.statistic
                    if text.endswith(old):
                        text = text[:-len(old)] + f" at {aliases.get(s.name, s.name)}"
                    s = s._replace(evidence=(replace(mean, statistic=text),))
            if s.kind == "geometry" and s.name in aliases:
                geometry, = s.evidence
                norm = geometry.norm
                reason = re.sub(r"\b" + re.escape(s.name) + r"\b", lambda _: aliases[s.name], norm.reason)
                s = s._replace(evidence=(replace(geometry, norm=replace(norm, reason=reason)),))
            if s.kind == "role":
                key, gates = s.evidence
                s = s._replace(evidence=(key, tuple(sorted(aliases.get(k, k) for k in gates))))
            if s.kind == "read":
                r, forward, change, enforced, verdict = s.evidence
                r = replace(r, op=aliases.get(r.op, r.op), tensor=aliases.get(r.tensor, r.tensor))
                s = s._replace(evidence=(r, translate(forward), translate(change), enforced, verdict))
            if s.kind == "conditional epsilon":
                s = s._replace(evidence=tuple((corresponding(p), scale) for p, scale in s.evidence))
            if s.kind == "crossover":
                quantity, records = s.evidence
                records = tuple(replace(c, tensor=aliases.get(c.tensor, c.tensor),
                                        under=tuple(map(corresponding, c.under))) for c in records)
                s = s._replace(evidence=(quantity, records))
            return s._replace(name=aliases.get(s.name, s.name))
        if isinstance(s, Stated):
            # Only the broadcast statistic explicitly interpolates its use in mathematical text.
            statement = s.statement
            if s.name.startswith(solve.BROADCAST_MEAN_PREFIX):
                site = s.name.removeprefix(solve.BROADCAST_MEAN_PREFIX)
                statement = statement.replace(f" at {site} is ", f" at {aliases.get(site, site)} is ", 1)
            return replace(s, name=statement_name(s.name), statement=statement, at=tuple(sorted(aliases.get(n, n) for n in s.at)),
                           reasons=tuple(sorted(map(diagnostic, s.reasons))))
        return replace(s, reason=rename(s.reason))

    memo = {}
    for name, conditions in reference.premises.items():
        if name == "roles":
            # The suffix records every intervening primitive; it is specific to the spelling.
            def geometry(items):
                return {s.name: (s.evidence[0][:len(GEOMETRY_FIELDS)], s.evidence[1]) for s in items}
            assert geometry(map(corresponding, conditions)) == geometry(actual.premises[name])
            continue
        if name == "verification":
            # Evidence may include additional sites. Each graph's full record is pinned separately.
            evidence = {r.name: dict(r.evidence) for r in actual.premises[name]}
            for record in conditions:
                for field, proof in record.evidence:
                    assert evidence[aliases.get(record.name, record.name)][field].level == proof.level
            continue
        owner, sep, site = (name or "").rpartition("/")
        other = owner + sep + aliases.get(site, site) if name else name
        assert other in actual.premises, other
        found = {replace(s, at=tuple(sorted(s.at)), reasons=tuple(sorted(s.reasons))) if isinstance(s, Stated) else s
                 for s in actual.premises[other]}
        required = {corresponding(s) for s in conditions}
        missing = {comparison_key(s) for s in required} - {comparison_key(s) for s in found}
        assert not missing, (name, missing)
        if name in ("exchanges", "gradients", "gradient_sized", "refutations", "assumed", "gradient_qualifications", "evaluated", "model", "roles", "operators", "discharges"):
            assert required == found
        if name == "crossovers":
            # Additional intermediate sites have independent baseline entries.
            sites = {aliases.get(k, k) for k in reference.tensors}
            assert all(item.name not in sites for item in found - required)


def check_mass(target, axes):
    mass = target.sum(axes)
    torch.testing.assert_close(mass, torch.ones_like(mass))


def value_key(value):
    return value.dtype, tuple(value.shape), value.detach().contiguous().numpy().tobytes()


def site_key(sites, key):
    """Only align like-for-like internals. External outputs and parameters are always compared."""
    def signature(site):
        parameter, value, *extra = site
        grad = None
        if extra:
            active, derivative = extra[0]
            grad = active, None if derivative is None else value_key(derivative)
        return parameter, value_key(value), grad
    return tuple(signature(group[key]) for group in sites)


def site_map(reference, candidate, declared=(), *, shift_axes=()):
    """A target used twice needs two explicit witnesses. Only a simplex permits a row-constant shift."""
    aliases = dict(declared)
    assert len(aliases) == len(declared)
    reserved = set(aliases.values())
    assert len(reference) == len(candidate)
    available = {}
    for key in candidate[0]:
        if key not in reserved:
            available.setdefault(site_key(candidate, key), []).append(key)
    for source, target in aliases.items():
        for left, right in zip(reference, candidate, strict=True):
            assert source in left and target in right and left[source][0] == right[target][0]
            x, y = left[source][1], right[target][1]
            assert x.shape == y.shape and x.dtype == y.dtype, "incompatible site shapes or dtypes"
            if shift_axes == (-1,) and not left[source][0] and not torch.equal(x, y):
                for record in (left[source], right[target]):
                    assert len(record) == 4 and record[3] is not None, "missing normalization witness"
                    torch.testing.assert_close(record[1].softmax(-1), record[3], msg="inconsistent normalization")
                offset = x - y
                torch.testing.assert_close(offset, offset.mean(shift_axes, keepdim=True).expand_as(offset))
            else:
                torch.testing.assert_close(x, y)
    for key in reversed(reference[0]):
        if key in aliases:
            continue
        owners = available.get(site_key(reference, key))
        assert owners, f"declare correspondence for {key}"
        target = owners.pop()
        if key != target:
            aliases[key] = target
    for source in reference[0]:
        target = aliases.get(source, source)
        for left, right in zip(reference, candidate, strict=True):
            for a, b in zip(left[source][2:3], right[target][2:3], strict=True):
                torch.testing.assert_close(a, b)
    return aliases


def graph_state(graph):
    # The fixture graphs are serializable. Snapshot values as well as object identities.
    sources = {key: (t.source, id(t.source)) for key, t in graph.tensors.items()}
    return graph._content_key(), pickle.dumps(graph), graph.params.copy(), graph.tensors.copy(), sources


def register(g, definition, inputs):
    before = graph_state(g)
    try:
        return g.define(definition, inputs, "probe")
    except DerivationError:
        assert graph_state(g) == before, "failed definition changed its graph"
        raise


def run(name, probe, respelling, registered=None):
    g, inputs, finish = surround(probe.layout)
    definition, args, compare, check = example(probe, inputs)
    _, wide_args, wide_compare, wide_check = example(probe, inputs, ratio=2)
    check_term(name, definition, respelling)
    if registered is not None:
        distinct(registered, name, definition)

    single = [example(probe, inputs, ratio, torch.float32) for ratio in (1, 2)]

    def validate(solved, start, output, transpose=False, check_source=False):
        derived, request = solved
        before = pickle.dumps((derived.certificates, derived.certification, derived.pruning))
        # The candidate must consume exactly the coordinates declared by the user.
        assert derived.reads is not None and derived.exempt is not None
        with claims_computed() as rendered:
            rules = parameterize(derived, ADAM)
        # Reconstruct the applicable credit from the actual claim reads, even on first acceptance.
        expected_credit = statuses(derived, rules, rendered)
        assert all(r.verification == expected_credit[k] for k, r in rules.items()), "incorrect proof credit"
        snapshots = []
        formula = None if respelling else probe.reference
        for execute in (check, wide_check, *(x[-1] for x in single)):
            snapshots.extend(execute(derived, rules, start, output, transpose, formula, check_source))
        if probe.mass_axes:
            normalized = (output.dims[i] for i in probe.mass_axes if -len(output.dims) <= i < 0)
            assert derived.forward[output.name] == -volume(normalized)
        assert before == pickle.dumps((derived.certificates, derived.certification, derived.pruning)), "changed solver certificate"
        return coefficients(derived, rules, rendered, request), snapshots

    builder = probe.reference if respelling else probe.shipped
    if builder:
        ref, ports, reference = surround(probe.layout)
        start = len(ref.ops)
        shipped = builder(ref, *ports)
        expected, sites = validate(derive_with_request(reference(shipped)), start, shipped, probe.transpose)
        check_balance(expected.rows, ref, shipped, probe, ports)
        check_premises(f"ref/{name}", expected)
    if not respelling:
        for _, sample, compare32, _ in single:
            compare32(probe.reference(*sample))
        compare(probe.reference(*args))
        wide_compare(probe.reference(*wide_args))
    start = len(g.ops)
    try:
        y = register(g, definition, inputs)
    except DerivationError as e:
        return f"define: {e}"
    assert placed(y, definition.out), "incorrect output placement"
    finish(y)
    try:
        derivation = derive_with_request(g)
    except DerivationError as e:
        return f"derive: {e}"
    result, expanded = validate(derivation, start, y, check_source=True)
    # Removing a refusal requires an independent reference, never a generic success fallback.
    assert builder, "add a coefficient and premise oracle for this newly supported variant"
    aliases = site_map(sites, expanded, probe.correspondence, shift_axes=probe.mass_axes)
    check_premises(name, result)
    match_shipped(result, expected, aliases)


def test_generality(request):
    assert (RESPELLINGS, NOVEL) == REGISTERED
    assert registered_terms().keys() == RESPELLINGS.keys() | NOVEL.keys()
    assert not RESPELLINGS.keys() & NOVEL.keys()
    score((RESPELLINGS, NOVEL), run, KNOWN.read_text().splitlines(), request.node.user_properties)


def score(families, evaluate, allowed, properties):
    errors = []
    registered = {}
    failures = {}
    counts = []
    for family in families:
        derived = 0
        for name, probe in family.items():
            try:
                reason = evaluate(name, probe, family is families[0], registered)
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
    properties.append(("generality", summary))
    try:
        check_refusals([f"{k} {v}" for k, v in failures.items()], allowed)
    except AssertionError as mismatch:
        errors.append(mismatch)
    if errors:
        raise ExceptionGroup(summary, errors)


def check_refusals(found, allowed):
    # Exact equality also rejects stale entries after an improvement. Delete, never add.
    assert sorted(found) == sorted(allowed)


def inventory(source):
    """Keep term recipes and helpers, ignoring whitespace. Never execute historical source."""
    entries, names = {}, set()
    module = ast.parse(source)
    registries = {"RESPELLINGS", "NOVEL"}
    imports = {a.asname or a.name.split(".")[0] for a in ast.walk(module) if isinstance(a, ast.alias)}
    # The library only declares probes. Not even a new helper may read or mutate a registry.
    assert not any(isinstance(n, ast.Name) and n.id in registries and isinstance(n.ctx, ast.Load)
                   for n in ast.walk(module))
    for node in module.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef)):
            entries.setdefault("preamble", []).append(ast.dump(node))
        elif isinstance(node, ast.FunctionDef):
            assert node.name not in entries and node.name not in imports | registries | {"Probe"}
            assert not node.decorator_list and node.returns is None
            assert not any(isinstance(n, ast.arg) and n.annotation for n in ast.walk(node))
            assert all(isinstance(d, ast.Constant) for d in node.args.defaults + node.args.kw_defaults)
            entries[node.name] = ast.dump(node)
        else:
            # Registries are single literal declarations, never populated or patched imperatively.
            assert isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
            assert len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
            family = node.targets[0].id
            assert family in ("NOVEL", "RESPELLINGS") and family not in entries
            entries[family] = True
            for key, spec in zip(node.value.keys, node.value.values):
                assert isinstance(spec.func, ast.Name) and spec.func.id == "Probe"
                for value in [*spec.args, *(kw.value for kw in spec.keywords)]:
                    if isinstance(value, ast.Lambda):
                        assert not value.args.defaults and not value.args.kw_defaults
                    elif isinstance(value, ast.Call):
                        assert isinstance(value.func, ast.Name) and value.func.id == "act"
                        assert len(value.args) == 1 and isinstance(value.args[0], ast.Constant) and not value.keywords
                    elif not isinstance(value, (ast.Name, ast.Attribute)):
                        ast.literal_eval(value)
                    else:
                        assert not any(isinstance(n, ast.Call) for n in ast.walk(value))
                identity = family, ast.literal_eval(key)
                assert identity not in entries
                names.add(identity)
                # A shipped decomposition can be added later, but never removed or changed.
                for kw in list(spec.keywords):
                    if kw.arg in ("shipped", "correspondence"):
                        entries[identity, kw.arg] = ast.dump(kw)
                        spec.keywords.remove(kw)
                entries[identity] = ast.dump(spec)
    return entries, names


def ratchet(before, after, allowed, current, live):
    assert not set(current).difference(allowed)
    old, _ = inventory(before)
    new, names = inventory(after)
    assert names == live
    assert not {key for key, value in old.items() if new.get(key) != value}


def retain(old, current):
    assert old <= current


def retain_evidence(old, current):
    # Claims gaining verified credit leave the gap list. Subsequent loss of that credit is a regression.
    def gaps(rows):
        return {(site, entry) for site, entry in rows if site.endswith(":uncredited")}

    prior = {site.partition(":")[0] for site, _ in old}
    old_gaps, current_gaps = gaps(old), gaps(current)
    retain(old - old_gaps, current)
    assert all(credited(entry.rsplit(" ", 1)[0]) for _, entry in old_gaps - current_gaps)
    assert not {site for site, _ in current_gaps - old_gaps if site.partition(":")[0] in prior}


def test_known_failures_only_shrink():
    """Same merge-base ratchet as the repository code-check allowlist."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=KNOWN.parent.parent, text=True).strip()

    path = f"tests/{KNOWN.name}"
    base = git("merge-base", "HEAD", "origin/master")
    if not git("ls-tree", "--name-only", base, "--", path):
        base = "HEAD"  # introducing branch
        if not git("ls-tree", "--name-only", base, "--", path):
            return  # introducing squash, not yet committed
    prior = required_premises(git("show", f"{base}:tests/{PREMISES.name}"))
    retain_evidence(prior, required_premises(PREMISES.read_text()))
    retain(set(git("show", f"{base}:tests/{TERMS.name}").splitlines()), set(TERMS.read_text().splitlines()))
    live = {("RESPELLINGS", name) for name in RESPELLINGS} | {("NOVEL", name) for name in NOVEL}
    ratchet(git("show", f"{base}:tests/{LIBRARY.name}"), LIBRARY.read_text(),
            git("show", f"{base}:{path}").splitlines(), KNOWN.read_text().splitlines(), live)


def test_generality_plants():
    """Equal outputs need not give equal pullbacks, and equal coefficients need not carry equal premises."""
    probe = NOVEL["phase_gate"]
    g, inputs, finish = surround(probe.layout)
    _, (x,), compare, _ = example(probe, inputs)
    y = probe.reference(x)
    compare(y)
    with pytest.raises(AssertionError):
        compare(probe.reference(x) + 1)
    with pytest.raises(AssertionError):
        compare(y.detach() + 0 * x)
    output = probe.shipped(g, *inputs)
    derivation = derive_for(finish(output), ADAM)
    clean = coefficients(derivation)
    width = g.dims["d"].size
    match_shipped(clean, clean)
    mark = Verdict(Checked.BOUNDED, ("W_in",), "input share only bounded")
    with pytest.raises(AssertionError, match="unchecked joint optimality"):
        coefficients(replace(derivation, joint_optimality_unchecked=[mark]))

    def truncate(result, *args, render=parameterize):
        rules = render(result, *args)
        cert, = result.certificates
        short = replace(cert, steps=cert.steps[:-1], objectives=cert.objectives[:-1])
        result.certificates = (short,)
        result.certification = tuple(f"stages={len(short.steps)}" if s.startswith("stages=") else s
                                     for s in result.certification)
        return rules

    with patch(__name__ + ".parameterize", side_effect=truncate), pytest.raises(AssertionError, match="changed solver"):
        run("phase_gate", probe, False)
    for site in (None, "W_in", "crossovers"):
        removed = clean._replace(premises={**clean.premises, site: set()})
        with pytest.raises(AssertionError):
            match_shipped(removed, clean)
    check_balance(clean.rows, g, output, probe)
    wrong = {**clean.rows, "W_in": clean.rows["W_in"]._replace(eps=width)}
    with pytest.raises(AssertionError):
        check_balance(wrong, g, output, probe)
    for fault in (clean._replace(rows=wrong), clean._replace(factors={"probe": width}),
                  clean._replace(numeric={"probe": width})):
        with pytest.raises(AssertionError):
            match_shipped(fault, clean)
    for shared in (clean._replace(factors={"probe": width}), clean._replace(numeric={"probe": width})):
        with pytest.raises(AssertionError):
            match_shipped(shared, shared)
    for site in (None, "W_in"):
        required = clean.premises[site]
        one = min(required, key=repr)
        for changed in (set(), {replace(one, statement="unrelated")}):
            premises = {**clean.premises, site: (required - {one}) | changed}
            with pytest.raises(AssertionError):
                match_shipped(clean._replace(premises=premises), clean)

    alias = Mono.of(n=-1)
    assert repr(alias) == repr(-width) and digest(alias) != digest(-width)
    with pytest.raises(AssertionError):
        check_premises("ref/phase_gate", coefficients(replace(derivation, grad={**derivation.grad, "W_in": alias})))
    for field in ("sigma", "mu", "grown"):
        changed = replace(derivation.scales["W_out"], **{field: Mono.of(width=99)})
        fault = replace(derivation, scales={**derivation.scales, "W_out": changed})
        with pytest.raises(AssertionError):
            match_shipped(coefficients(fault), clean)
    alternate = tuple(replace(read, kind="alternate") for read in derivation.reads)
    match_shipped(coefficients(replace(derivation, reads=alternate)), clean)
    wrong_gain = tuple(replace(read, gain=read.gain + width) for read in alternate)
    with pytest.raises(AssertionError):
        match_shipped(coefficients(replace(derivation, reads=wrong_gain)), clean)
    no_witness = tuple(replace(read, forward=None, change=None) for read in derivation.reads)
    row = {k: v for k, v in derivation.row_regimes.items() if k != ("delta", "probe")}
    for fault in (dict(reads=()), dict(reads=no_witness), dict(row_regimes=row)):
        altered = coefficients(replace(derivation, **fault))
        with pytest.raises(AssertionError):
            match_shipped(altered, clean)
        with pytest.raises(AssertionError):
            check_premises("ref/phase_gate", altered)

    for change in (dict(propagation=Propagation(default=None)), dict(desiderata=()), dict(gradient_scale="init"),
                   dict(propagation=Propagation(shares=(("probe", -width),)))):
        modified = replace(derivation, assumptions=replace(derivation.assumptions, **change))
        altered = coefficients(modified)
        with pytest.raises(AssertionError):
            match_shipped(altered, clean)
        with pytest.raises(AssertionError):
            check_premises("ref/phase_gate", altered)

    for fault in (dict(assumed=["missing hypothesis"]), dict(params={**derivation.params,
                  "W_in": replace(derivation.params["W_in"], unproven=True, proven_grad=None)})):
        altered = coefficients(replace(derivation, **fault))
        for left, right in ((clean, altered), (altered, clean)):
            with pytest.raises(AssertionError):
                match_shipped(left, right)
        with pytest.raises(AssertionError):
            check_premises("ref/phase_gate", altered)

    from tensor_engine.calculus import Elementwise

    def missing_render_claim(*args, original=parameterize):
        with patch.object(Elementwise, "eps", lambda self, g, fi, fo: g * self.power if self.damped else None):
            return original(*args)

    rules = parameterize(derivation, ADAM)
    with patch(__name__ + ".parameterize", side_effect=missing_render_claim), pytest.raises(AssertionError):
        run("phase_gate", probe, False)
    with pytest.raises(AssertionError):
        coefficients(derivation, {**rules, "W_in": replace(rules["W_in"], role=None)})

    def false_credit(*args, original=parameterize):
        rendered = original(*args)
        for rule in rendered.values():
            rule.verification = {k: replace(v, uncredited=()) for k, v in rule.verification.items()}
        return rendered

    with patch(__name__ + ".parameterize", side_effect=false_credit), pytest.raises(AssertionError, match="proof credit"):
        run("phase_gate", probe, False)
    support = next(s for s in clean.premises["W_in"] if s.name == "dense gradient support")
    rule = rules["W_in"]
    conditioned = replace(rule, qualified_by=(support,))
    baseline = coefficients(derivation, {**rules, "W_in": conditioned})
    match_shipped(baseline, baseline)
    pinned = evidence_rows("ref/phase_gate", baseline)
    for duplicate in (replace(support, remainder=None), replace(support, whole=not support.whole),
                      replace(support, family="unrelated")):
        modified = replace(conditioned, qualified_by=(duplicate,))
        altered = coefficients(derivation, {**rules, "W_in": modified})
        with pytest.raises(AssertionError):
            match_shipped(altered, baseline)
        with pytest.raises(AssertionError):
            check_premises("ref/phase_gate", altered, pinned)

        def strip_nested(graph, result, values, shape, original=GraphModel, **kwargs):
            old = values["W_in"]
            damaged = replace(old, assumes=tuple(duplicate if item == support else item for item in old.assumes))
            return original(graph, result, {**values, "W_in": damaged}, shape, **kwargs)

        with patch(__name__ + ".GraphModel", side_effect=strip_nested), pytest.raises(AssertionError, match="changed rendered"):
            run("phase_gate", probe, False)
        for items in ((duplicate, *rule.assumes), (*rule.assumes, duplicate)):
            with pytest.raises(AssertionError, match="conflicting evidence"):
                coefficients(derivation, {**rules, "W_in": replace(rule, assumes=items)})
    changed = replace(support, remainder=replace(support.remainder, statement="unrelated"))
    altered = (clean.premises["W_in"] - {support}) | {changed}
    fault = clean._replace(premises={**clean.premises, "W_in": altered})
    with pytest.raises(AssertionError):
        match_shipped(fault, clean)
    with pytest.raises(AssertionError):
        check_premises("ref/phase_gate", fault)

    convention = min(clean.premises["conventions"], key=repr)
    for change in (dict(convention=False), dict(family="unrelated"), dict(whole=not convention.whole)):
        altered = (clean.premises["conventions"] - {convention}) | {replace(convention, **change)}
        fault = clean._replace(premises={**clean.premises, "conventions": altered})
        with pytest.raises(AssertionError):
            match_shipped(fault, clean)
        with pytest.raises(AssertionError):
            check_premises("ref/phase_gate", fault)

    # Neither a premise shared by both graphs nor one unique to an expansion may silently disappear.
    check_premises("ref/phase_gate", clean)
    extended = replace(derivation, stated=(*derivation.stated, Stated("extra guard", "additional condition")))
    added = coefficients(extended)
    before, after = (evidence_rows("ref/phase_gate", a) for a in (clean, added))
    retain_evidence(before, after)
    check_premises("ref/phase_gate", added, after)
    with pytest.raises(AssertionError):
        check_premises("ref/phase_gate", added, before)
    with pytest.raises(AssertionError):
        check_premises("ref/phase_gate", clean, after)
    with pytest.raises(AssertionError):
        retain_evidence(after, before)
    extended_rules = parameterize(extended, ADAM)
    credit = extended_rules["W_in"].verification
    reduced = replace(credit["eps"], stated=tuple(x for x in credit["eps"].stated if x != "extra guard"))
    wrong = replace(extended_rules["W_in"], verification={**credit, "eps": reduced})
    with pytest.raises(AssertionError):
        coefficients(extended, {**extended_rules, "W_in": wrong})
    with patch.dict(BRIDGES, {"act_lipschitz": "one-sided"}):
        old = evidence_rows("ref/phase_gate", coefficients(derivation))
    with patch.dict(BRIDGES, {"act_lipschitz": "rule"}):
        upgraded = coefficients(derivation)
        current = evidence_rows("ref/phase_gate", upgraded)
        assert current < old
        retain_evidence(old, current)
        check_premises("ref/phase_gate", upgraded, current)
    with patch.dict(BRIDGES, {"act_lipschitz": "one-sided"}):
        downgrade = coefficients(derivation)
        with pytest.raises(AssertionError):
            check_premises("ref/phase_gate", downgrade, current)
        with pytest.raises(AssertionError):
            retain_evidence(current, evidence_rows("ref/phase_gate", downgrade))
        with pytest.raises(AssertionError):
            retain_evidence(old, current)
    one = min(clean.premises["W_in"], key=repr)
    for changed in (set(), {replace(one, statement="unrelated", at=())}):
        partial = (clean.premises["W_in"] - {one}) | changed
        dropped = clean._replace(premises={**clean.premises, "W_in": partial})
        match_shipped(dropped, dropped)
        with pytest.raises(AssertionError):
            check_premises("ref/phase_gate", dropped)
    extra = RESPELLINGS["abs_twice"]
    g, inputs, finish = surround(extra.layout)
    answer = coefficients(derive_for(finish(g.define(example(extra, inputs)[0], inputs, "probe")), ADAM))
    check_premises("abs_twice", answer)
    shipped, (port,), classifier = surround(extra.layout)
    reference = coefficients(derive_for(classifier(extra.reference(shipped, port)), ADAM))
    check_premises("ref/abs_twice", reference)
    assert reference.premises[None] != answer.premises[None]
    with pytest.raises(AssertionError):
        check_premises("abs_twice", reference)
    kept = {s for s in answer.premises[None] if s.name != "non-lazy tensor at probe_0"}
    with pytest.raises(AssertionError):
        check_premises("abs_twice", answer._replace(premises={**answer.premises, None: kept}))

    def corrupt(*args, original=parameterize):
        rules = original(*args)
        rules["W_in"] = replace(rules["W_in"], eps=Mono())
        return rules

    with patch(__name__ + ".parameterize", side_effect=corrupt), pytest.raises(AssertionError):
        run("abs_twice", extra, True)

    def zero_head(*args, original=derive_for):
        result = original(*args)
        result.graph.params["W_out"].zero_init = True
        return result

    with patch(__name__ + ".derive_for", side_effect=zero_head), pytest.raises(AssertionError):
        run("phase_gate", probe, False)

    def swapped(graph, definition, inputs, name, original=Graph.define):
        value = original(graph, definition, inputs, name)
        value.layout = (value.layout[1], value.layout[0], *value.layout[2:])
        return value

    with patch.object(Graph, "define", swapped), pytest.raises(AssertionError, match="incorrect output placement"):
        run("phase_gate", probe, False)

    def bypass(*args, original=derive_for):
        result = original(*args)
        result.graph.tensors["W_out"].producer.inputs = (result.graph.tensors["W_in"],)
        return result

    with patch(__name__ + ".derive_for", side_effect=bypass), pytest.raises(AssertionError):
        run("phase_gate", probe, False)

    def float_fault(model, op, xs, layer, execute=GraphModel.execute):
        value = execute(model, op, xs, layer)
        return value * 0 if value.dtype == torch.float32 and op.output.name == "probe" else value

    from tensor_engine import torch_ops

    def shared_fault(x, fn, act=torch_ops.act):
        return x if fn == "sigmoid" and x.dtype == torch.float32 else act(x, fn)

    with patch.object(torch_ops, "act", shared_fault), pytest.raises(AssertionError):
        run("phase_gate", probe, False)
    with patch.object(GraphModel, "execute", float_fault), pytest.raises(AssertionError):
        run("phase_gate", probe, False)

    def clipped(x, fn, act=torch_ops.act):
        return act(x.clamp(-3, 3) if fn == "silu" else x, fn)

    with patch.object(torch_ops, "act", clipped), pytest.raises(AssertionError, match="projected probe output"):
        run("smooth_clip", NOVEL["smooth_clip"], False)

    def compensate(graph, definition, inputs, name, define=Graph.define):
        y = define(graph, definition, inputs, name)
        graph.tensors["probe_0"].producer.attrs["factor_plant"] = 1
        y.producer.attrs["factor_plant"] = -1
        return y

    def scaled_site(model, op, xs, layer, execute=GraphModel.execute):
        value = execute(model, op, xs, layer)
        scale = model.shape.ratios["width"] ** op.attrs.get("factor_plant", 0)
        if backward:
            return value.detach() + scale * (value - value.detach())
        return value * scale

    for backward, name, family in ((False, "abs_twice", RESPELLINGS), (True, "phase_gate", NOVEL)):
        with patch.object(Graph, "define", compensate), patch.object(GraphModel, "execute", scaled_site):
            with pytest.raises(AssertionError):
                run(name, family[name], family is RESPELLINGS)

    def shared_compensation(model, op, xs, layer, execute=GraphModel.execute):
        factor = model.shape.ratios["width"]
        if op.output.name == "probe":
            xs = [xs[0] / factor]
        result = execute(model, op, xs, layer)
        return result * factor if op.output.name == "probe_0" else result

    with patch.object(GraphModel, "execute", shared_compensation), pytest.raises(AssertionError, match="absent from source"):
        run("phase_gate", probe, False)

    def cross_boundary(model, op, values, layer, recorded, original=GraphModel._run):
        def scale(value, factor):
            return value.detach() + factor * (value - value.detach()) if backward else value * factor

        factor = model.shape.ratios["width"]
        if op.output.name == "probe_0":
            values[op.inputs[0]] = scale(values[op.inputs[0]], 1 / factor)
        original(model, op, values, layer, recorded)
        if op.output.name == "W_in":
            values[op.output] = scale(values[op.output], factor)
            recorded["W_in"][0] = values[op.output]

    for backward, reason in ((False, "value"), (True, "adjoint")):
        with patch.object(GraphModel, "_run", cross_boundary), pytest.raises(AssertionError, match=f"projected {reason} at W_in"):
            run("phase_gate", probe, False)

    def shifted_forward(model, *args, forward=GraphModel.forward, **kwargs):
        logits, records = forward(model, *args, **kwargs)
        if model.shape.ratios["width"] == 2:
            records["probe"][0] = records["probe"][0] + 1 / 32
        return logits, records

    with patch.object(GraphModel, "forward", shifted_forward), pytest.raises(AssertionError, match="projected probe"):
        run("learned_temperature", NOVEL["learned_temperature"], False)

    def detached_record(model, *args, forward=GraphModel.forward, **kwargs):
        logits, records = forward(model, *args, **kwargs)
        records["probe"][0] = records["probe"][0].clone()
        return logits, records

    with patch.object(GraphModel, "forward", detached_record), pytest.raises(AssertionError, match="projected adjoint at probe"):
        run("phase_gate", probe, False)

    def disconnect(model, *args, forward=GraphModel.forward, **kwargs):
        for key in list(model.params):
            model.params[key] = torch.nn.Parameter(model.params[key].detach().clone())
        return forward(model, *args, **kwargs)

    with patch.object(GraphModel, "forward", disconnect), pytest.raises(AssertionError, match="replaced parameter"):
        run("phase_gate", probe, False)

    def substitute_during_matrix(model, op, *args, execute=GraphModel.execute, **kwargs):
        output = execute(model, op, *args, **kwargs)
        if op.output.name == "W_in":
            key = model.key(op.param.name, 0)
            model.params[key] = torch.nn.Parameter(model.params[key].detach().clone())
        return output

    with patch.object(GraphModel, "execute", substitute_during_matrix), pytest.raises(AssertionError, match="replaced parameter"):
        run("phase_gate", probe, False)

    def erase(model, *args, render=param_groups, **kwargs):
        groups = render(model, *args, **kwargs)
        with torch.no_grad():
            for value in model.params.values():
                value.zero_()
        return groups

    with patch(__name__ + ".param_groups", side_effect=erase), pytest.raises(AssertionError, match="modified parameter"):
        run("phase_gate", probe, False)

    bias = NOVEL["softmax_bias"]
    g, inputs, finish = surround(bias.layout)
    contradictory = replace(bias, term=lambda x: t.softmax(
        t.co("add", x, t.Param(x.labels[-1:], start=t.Start.ONES)), x.labels[-1]))
    with pytest.raises(AssertionError, match="zero init overrides"):
        example(contradictory, inputs)
    example(replace(contradictory, zero_init=False), inputs)
    output = bias.shipped(g, *inputs)
    derived = derive_for(finish(output), ADAM)
    answer = coefficients(derived)
    check_premises("ref/softmax_bias", answer)
    for fault in (dict(conventions=()), dict(gradient_sized=frozenset()), dict(claims_read=frozenset())):
        omitted = coefficients(replace(derived, **fault))
        with pytest.raises(AssertionError):
            match_shipped(omitted, answer)
        with pytest.raises(AssertionError):
            check_premises("ref/softmax_bias", omitted)
    local = {**derived.op_stated, "probe_0": tuple(s for s in derived.op_stated["probe_0"]
                                                   if s.name != "orthogonal addends")}
    with pytest.raises(AssertionError):
        check_premises("ref/softmax_bias", coefficients(replace(derived, op_stated=local)))
    refuted = derived.refuted_premises | {("probe_0", "orthogonal addends")}
    with pytest.raises(AssertionError):
        check_premises("ref/softmax_bias", coefficients(replace(derived, refuted_premises=refuted)))
    with patch.object(measurable, "stated", return_value=()):
        with pytest.raises(AssertionError):
            check_premises("ref/softmax_bias", coefficients(derived))
    rows = answer.rows
    check_balance(rows, g, output, bias)
    initialize = GraphModel._init

    def shift(model, op):
        value = initialize(model, op)
        if op.param.zero_init:
            with torch.no_grad():
                value.add_(1)
        return value

    with patch.object(GraphModel, "_init", shift), pytest.raises(AssertionError):
        run("softmax_bias", bias, False)

    def mixed(model, op):
        value = initialize(model, op)
        return torch.nn.Parameter(value.double()) if op.param.zero_init else value

    with patch.object(GraphModel, "_init", mixed), pytest.raises(AssertionError, match="native storage dtype"):
        run("softmax_bias", bias, False)

    def skip_zero(model, op, xs, layer, execute=GraphModel.execute):
        if op.param and op.param.zero_init and not torch.count_nonzero(model.used_parameter(op, layer)):
            return xs[0]
        return execute(model, op, xs, layer)

    with patch.object(GraphModel, "execute", skip_zero), pytest.raises(AssertionError, match="missing pullback"):
        run("softmax_bias", bias, False)

    def compensated(graph, definition, inputs, name, define=Graph.define):
        y = define(graph, definition, inputs, name)
        graph.tensors["probe_0"].producer.attrs["negate_initial"] = True
        y.producer.attrs["undo_negation"] = True
        return y

    def negate_initial(model, op, xs, layer, execute=GraphModel.execute):
        bias_value = model.params[model.key("probe_0", 0)]
        corrupt = xs[0].dtype == torch.float32 and not torch.count_nonzero(bias_value)
        if corrupt and op.attrs.get("undo_negation"):
            xs = [-xs[0]]
        value = execute(model, op, xs, layer)
        return -value if corrupt and op.attrs.get("negate_initial") else value

    with patch.object(Graph, "define", compensated), patch.object(GraphModel, "execute", negate_initial):
        with pytest.raises(AssertionError, match="absent from source"):
            run("softmax_bias", bias, False)

    def zeroed(model, op):
        value = initialize(model, op)
        if not op.param.is_matrix:
            with torch.no_grad():
                value.zero_()
        return value

    with patch.object(GraphModel, "_init", zeroed), pytest.raises(AssertionError):
        run("learned_temperature", NOVEL["learned_temperature"], False)
    gain = NOVEL["learned_temperature"]
    draw = replace(gain, term=lambda x: t.softmax(t.co("mul", x, t.Param(())), x.labels[-1]))
    mismatch = example(draw, inputs)[-1]
    bank, ports, complete = surround(gain.layout)
    start = len(bank.ops)
    temperature = gain.shipped(bank, *ports)
    gain_result = derive_for(complete(temperature), ADAM)
    with pytest.raises(AssertionError):
        mismatch(gain_result, parameterize(gain_result, ADAM), start, temperature)
    qualified = coefficients(gain_result)
    promoted = coefficients(replace(gain_result, unattained_grads=(frozenset(), frozenset())))
    check_premises("ref/learned_temperature", qualified)
    key = ("delta", "probe")
    cross = replace(gain_result.crossovers[key][0], kind="alternatives", crossover=1.5)
    attained = gain_result.attained_forward
    for fault in (dict(forward={**gain_result.forward, "probe": Mono()}), dict(unattained_delta={}),
                  dict(attained_forward={**attained, "probe": gain_result.forward["probe"]}),
                  dict(attained_forward={}), dict(refusal_only_attainment=frozenset({"probe"})),
                  dict(exempt=()), dict(crossovers={}), dict(crossovers={**gain_result.crossovers, key: (cross,)})):
        wrong = coefficients(replace(gain_result, **fault))
        with pytest.raises(AssertionError):
            match_shipped(wrong, qualified)
        with pytest.raises(AssertionError):
            check_premises("ref/learned_temperature", wrong)
    check_balance(qualified.rows, bank, temperature, gain, ports)
    vector = qualified.rows["probe_0"]._replace(grad=-width, eps=-width)
    with pytest.raises(AssertionError):
        check_balance({**qualified.rows, "probe_0": vector}, bank, temperature, gain, ports)
    read = qualified.rows["W_out"]._replace(sigma=-width, init_std=-width, mu=-width, lr=-width,
                                            decay=width, grad=Mono(), eps=Mono())
    with pytest.raises(AssertionError):
        check_balance({**qualified.rows, "W_out": read}, bank, temperature, gain, ports)
    with pytest.raises(AssertionError):
        match_shipped(promoted, qualified)
    with pytest.raises(AssertionError):
        check_premises("ref/learned_temperature", promoted)
    random = rows["probe_0"]._replace(sigma=Mono(), init_std=Mono())
    with pytest.raises(AssertionError):
        check_balance({**rows, "probe_0": random}, g, output, bias)

    half = RESPELLINGS["half_mul"]
    g, inputs, finish = surround(half.layout)
    start = len(g.ops)
    output = half.reference(g, *inputs)
    check = example(half, inputs, ratio=2)[-1]
    derived = derive_for(finish(output), ADAM)
    rules = parameterize(derived, ADAM)
    check(derived, rules, start, output)
    with pytest.raises(ValueError, match="rules mix"):
        check(derived, {**rules, "W_in": replace(rules["W_in"], unit=True)}, start, output)
    with pytest.raises(AssertionError, match="expected multiplier-free"):
        check(derived, {k: replace(v, unit=True) for k, v in rules.items()}, start, output)
    excluded = replace(rules["W_in"], ray_limits=(RayLimit("probe", width, "no width growth"),))
    with pytest.raises(DerivationError):
        check(derived, {**rules, "W_in": excluded}, start, output)
    past = PastCrossover(("lr",), "probe", "width", "past", 1.5, "eps-dominated", None, (("width", Fraction(1)),))
    limited = {**rules, "W_in": replace(rules["W_in"], past_crossover=(past,))}
    example(half, inputs)[-1](derived, limited, start, output)
    with pytest.raises(DerivationError):
        check(derived, limited, start, output)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(321)
        model = GraphModel(derived.graph, derived, rules, Shape({k: d.base_size for k, d in g.dims.items()},
                                                               {"width": 2}, {}))
    groups = param_groups(model, .125, 2**-10, ADAM, .25, base_betas=(.5, .75))
    check_groups(model, groups)
    first, last = groups
    with pytest.raises(AssertionError, match="wrong optimizer descriptor"):
        check_groups(model, [dict(item, optimizer=SGD) for item in groups])

    def common_zero(*args, original=param_groups, **kwargs):
        ordinary = original(*args, **kwargs)
        if kwargs.get("stock"):
            for group in ordinary + common_zero.engine:
                group["lr"] = 0.
        else:
            common_zero.engine = ordinary
        return ordinary

    with patch(__name__ + ".param_groups", side_effect=common_zero), pytest.raises(AssertionError, match="wrong rendered lr"):
        check(derived, rules, start, output)
    stock = param_groups(model, .125, 2**-10, ADAM, .25, base_betas=(.5, .75), stock=True)
    check_stock(groups, stock)
    for fault in (dict(params=first["params"] * 2), dict(params=last["params"]), dict(maximize=True),
                  dict(verification={**first["verification"], "eps": "proved"})):
        with pytest.raises(AssertionError):
            check_stock(groups, [{**stock[0], **fault}, stock[1]])
    with pytest.raises(AssertionError):
        check_groups(model, [dict(first, verification={**first["verification"], "eps": "proved"}), last])
    malformed = dict(first, member_shape=(1, 3))
    malformed["contract"] = (*first["contract"][:-1], layout_item(malformed))
    with pytest.raises(AssertionError):
        check_groups(model, [malformed, last])
    with patch.object(EngineOptimizer, "step", return_value=None), pytest.raises(AssertionError):
        check_steps(groups)
    with patch.object(Mono, "value", lambda self, ratios, scale=1.: scale), pytest.raises(AssertionError):
        writers = {x.name for x in inputs} if probe.stream_write else set()
        check_groups(model, param_groups(model, .125, 2**-10, ADAM, .25, base_betas=(.5, .75)), writers)
    with pytest.raises(ValueError, match="derive for the optimizer"):
        check_groups(model, [dict(first, gradient_coupled_l2=True), last])
    with pytest.raises(AssertionError):
        check_groups(model, [dict(first, contract=()), last])
    for key in ("lr", "eps", "weight_decay", "betas"):
        with pytest.raises(AssertionError):
            check_groups(model, [{**first, key: (.1, .2) if key == "betas" else first[key] * 2}, last])
    for bad in ([first], [first, first, last], [first, dict(last, params=first["params"])],
                [dict(first, params=[]), last], [dict(first, params=first["params"] * 2), last],
                [dict(first, params=last["params"]), dict(last, params=first["params"])]):
        with pytest.raises(AssertionError):
            check_groups(model, bad)
    check_matrices(model, 321)
    with patch.object(GraphModel, "use_multiplier", return_value=0.), pytest.raises(AssertionError):
        check_matrices(model, 321)
    def substitute(graph, result, rules, shape, original=GraphModel, **kwargs):
        altered = replace(rules["W_out"], init_std=Mono(), lr=Mono(), eps=Mono.of(width=1))
        return original(graph, result, {**rules, "W_out": altered}, shape, **kwargs)

    with patch(__name__ + ".GraphModel", side_effect=substitute), pytest.raises(AssertionError, match="changed rendered"):
        run("phase_gate", NOVEL["phase_gate"], False)

    def strip_metadata(graph, result, rules, shape, original=GraphModel, **kwargs):
        rule = rules["W_in"]
        evidence = {k: replace(v, stated=(), uncredited=()) for k, v in rule.verification.items()}
        altered = replace(rule, verification=evidence) if proof else replace(rule, update_identity=None)
        return original(graph, result, {**rules, "W_in": altered}, shape, **kwargs)

    for proof in (True, False):
        with patch(__name__ + ".GraphModel", side_effect=strip_metadata), pytest.raises(AssertionError, match="changed rendered"):
            check(derived, rules, start, output)

    def zero_conversion(model, *args, original=GraphModel.to, **kwargs):
        original(model, *args, **kwargs)
        with torch.no_grad():
            for value in model.params.values():
                value.zero_()
        return model

    with patch.object(GraphModel, "to", zero_conversion), pytest.raises(AssertionError, match="modified parameter"):
        check(derived, rules, start, output)

    def never_widen(graph, result, rules, shape, original=GraphModel, **kwargs):
        return original(graph, result, rules, replace(shape, ratios={"width": 1}), **kwargs)

    with patch(__name__ + ".GraphModel", side_effect=never_widen), pytest.raises(AssertionError):
        check(derived, rules, start, output)
    with pytest.raises(AssertionError):
        check_groups(model, groups, ratio=1)
    with patch.object(Shape, "size", lambda self, graph, name: graph.dims[name].base_size):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(321)
            undersized = GraphModel(derived.graph, derived, rules, model.shape)
        with pytest.raises(AssertionError):
            check_matrices(undersized, 321)
    with torch.no_grad():
        matrix = model.params[first["name"]]
        for ratio in (2, 0):
            matrix.mul_(ratio)
            with pytest.raises(AssertionError):
                check_matrices(model, 321)

    factor = GraphModel.factor

    def scaled(model, op):
        return factor(model, op) * width.value(model.shape.ratios)

    with patch.object(GraphModel, "factor", scaled), pytest.raises(AssertionError):
        check(derived, rules, start, output)


def test_gradient_evidence_is_shared():
    class Exemptions(tuple):
        visits = 0

        def __iter__(self):
            for value in super().__iter__():
                self.visits += 1
                yield value

        def __contains__(self, value):
            return any(item == value for item in self)

    for count in (2, 8):
        g, (x,), finish = surround("single")
        for i in range(count):
            x = g.gain(x, f"gain_{i}", ())
        result = derive_for(finish(x), ADAM)
        assert {f"gain_{i}" for i in range(count)} <= result.unattained_grads[0]
        with patch(__name__ + ".unattained_paths", wraps=unattained_paths) as paths:
            evidence = gradient_evidence(result)
            assert all(GradientBound(f"gain_{i}", "parameter", ()) in evidence for i in range(count))
            paths.assert_called_once()
        exempt = Exemptions(result.graph.tensors)
        trained = Mock(wraps=type(result).trained_uses.fget)
        with patch.object(type(result), "trained_uses", property(trained)):
            assert {row.name for row in evaluated(result)} == set(result.params)
        trained.assert_called_once()
        answer = coefficients(replace(result, exempt=exempt))
        assert all(row["exempt"] for row in answer.tensors.values())
        assert exempt.visits == len(exempt)


def test_intermediate_witnesses():
    chain = t.Input((t.B, t.P), 0)
    for _ in range(400):
        chain = t.co("sin", chain)
    definition = t.Defn(t.co("add", chain, chain))
    ports = [torch.randn((2, 3), generator=torch.Generator().manual_seed(151))]
    interp, nodes = source_values(definition, ports, None, None)
    assert sum(node is chain for node in nodes) == 1
    torch.testing.assert_close(interp.value(definition.out).tensor, interpret(definition, None, ports, None, None))
    def composed(stopped, fault=False):
        g, inputs, finish = surround("single")
        x, = inputs
        start = len(g.ops)
        if stopped:
            probe = replace(NOVEL["sine_skip"], term=lambda a: t.co("add", a, t.Stop(t.co("sin", a))),
                            reference=lambda a: a + a.sin().detach())
            v = g.act(x, "sin", "sine")
            z = g.act(v, "identity", "identity") if fault else g.stop_gradient(v, "stop")
            y = g.add(x, z, "probe")
        else:
            probe = replace(RESPELLINGS["abs_twice"],
                            term=lambda a: t.co("sin", t.co("abs", t.co("abs", a))))
            v = g.act(x, "abs", "inner")
            z = g.act(v, "identity" if fault else "abs", "outer")
            y = g.act(z, "sin", "probe")
        d = derive_checked(finish(y))
        check = example(probe, inputs)[-1]
        return check(d, parameterize(d, ADAM), start, y, check_source=True)

    snapshots = composed(True)
    assert snapshots[0]["sine"][2] == (True, None) and snapshots[0]["stop"][2] == (False, None)
    clean = composed(False)
    assert clean[0]["inner"][2][1][0, 0, 0] == 0 and clean[0]["outer"][2][1][0, 0, 0] != 0
    for stopped in (True, False):
        with pytest.raises(AssertionError, match="adjoint absent"):
            composed(stopped, fault=True)


def test_reference_layouts():
    pooled = NOVEL["rms_pool"].reference(torch.arange(96.).view(2, 3, 16))
    weight = torch.arange(80.).view(5, 16)
    torch.testing.assert_close(project(pooled, weight, 1), pooled @ weight.mT)

    def repeated_abs(count):
        g, inputs, finish = surround("single")
        start = len(g.ops)
        y = inputs[0]
        for i in range(count):
            y = g.act(y, "abs", f"site_{i}")
        output = g.feature_softmax(y, y.dims[-1], "probe")
        derived = derive_for(finish(output), ADAM)
        rules = parameterize(derived, ADAM)
        probe = replace(RESPELLINGS["abs_twice"], mass_axes=(-1,), term=lambda x: t.softmax(t.co("abs", x), x.labels[-1]))
        sites = [snapshot for ratio in (1, 2)
                 for snapshot in example(probe, inputs, ratio)[-1](derived, rules, start, output)]
        return coefficients(derived, rules), sites

    single, left_sites = repeated_abs(1)
    double, right_sites = repeated_abs(2)
    match_shipped(double, single, site_map(left_sites, right_sites))
    # Idempotence: both abs sites in the long graph correspond to the same value.
    with pytest.raises(AssertionError):
        site_map(right_sites, left_sites, {"site_1": "site_0"})
    both = {"site_0": "site_0", "site_1": "site_0"}
    # At zero the inner abs receives a zero adjoint. It cannot itself stand in for the outer abs.
    with pytest.raises(AssertionError, match="not close"):
        site_map(right_sites, left_sites, both)
    identical = [{**site, "site_1": site["site_0"]} for site in left_sites]
    match_shipped(single, double, site_map(identical, left_sites, both))
    shifted = []
    for sites in left_sites:
        x = sites["site_0"][1]
        z = x - x.amax(-1, keepdim=True)
        torch.testing.assert_close(x.softmax(-1), z.softmax(-1))
        shifted.append({"shift": (False, z, sites["site_0"][2], z.softmax(-1))})
    # The scale and the read by the final softmax still need a witness across a shift.
    with pytest.raises(AssertionError):
        site_map(left_sites, shifted)
    with pytest.raises(AssertionError):
        site_map(left_sites, shifted, {"site_0": "shift"})
    flag, value, gradient, witness = shifted[0]["shift"]
    for wrong, message in ((torch.zeros(5), "incompatible site"), (torch.zeros_like(value), "inconsistent normalization")):
        altered = [{"shift": (flag, wrong, gradient, witness)}, *shifted[1:]]
        with pytest.raises(AssertionError, match=message):
            site_map(left_sites, altered, {"site_0": "shift"}, shift_axes=(-1,))
    aliases = site_map(left_sites, shifted, {"site_0": "shift"}, shift_axes=(-1,))
    assert aliases == {"site_0": "shift"}
    # A shift before sigmoid is not a logit shift at the normalization boundary.
    x = torch.tensor([[-2., 0., 1.]])
    nonlinear = [{"a": (False, value, (True, x), value.sigmoid().softmax(-1))} for value in (x, x + 2)]
    with pytest.raises(AssertionError):
        site_map(nonlinear[:1], nonlinear[1:], {"a": "a"}, shift_axes=(-1,))
    tied = {"a": (False, x, (True, x)), "b": (False, x, (True, x * 2))}
    assert not site_map([tied], [dict(reversed(tied.items()))])
    for invalid in ({"site_0": "W_in"}, {"absent": "shift"}):
        with pytest.raises(AssertionError):
            site_map(left_sites, shifted, invalid)

    # Reversed site order must still index each value exactly once per graph.
    for n in (16, 32):
        sites = {str(i): (False, torch.tensor(i)) for i in range(n)}
        with patch(__name__ + ".site_key", wraps=site_key) as visits:
            assert not site_map([sites], [dict(reversed(sites.items()))])
            assert visits.call_count == 2 * n
        names = {f"node_{i}": f"other_{i}" for i in range(n)}
        old = Answer({}, {}, {}, {k: {Stated("local", "fixed", at=(k,), reasons=(k + ": use",))}
                                  for k in names}, {})
        new = old._replace(premises={k: {Stated("local", "fixed", at=(k,), reasons=(k + ": use",))}
                                     for k in names.values()})
        with patch.object(re, "sub", wraps=re.sub) as substitutions:
            match_shipped(new, old, names)
            assert substitutions.call_count == n  # one structured site diagnostic per premise

    def residual(reverse):
        g, (a, b), finish = surround("branches")
        y = g.add(b, a, "probe") if reverse else g.add(a, b, "probe")
        return coefficients(derive_checked(finish(y)))

    forward, reversed_add = residual(False), residual(True)
    match_shipped(reversed_add, forward)
    rows = reversed_add.premises["requirements"]
    row = next(r for r in rows if len(r.evidence[1]) > 1)
    family, options, frozen, proof = row.evidence
    faulty = row._replace(evidence=(family, options + options[:1], frozen, proof))
    with pytest.raises(AssertionError):
        match_shipped(reversed_add._replace(premises={**reversed_add.premises,
                                                      "requirements": (rows - {row}) | {faulty}}), forward)

    probe = NOVEL["softmax_temp_hand"]
    g, inputs, finish = surround(probe.layout)
    start = len(g.ops)
    out = probe.shipped(g, *inputs)
    derived = derive_checked(finish(out))
    rules = parameterize(derived, ADAM)
    for dtype in (torch.float32, torch.float64):
        for ratio in (1, 2):
            execute = example(probe, inputs, ratio, dtype)[-1]
            execute(derived, rules, start, out, formula=probe.reference, check_source=True)

    for name in ("temp_extra_exp", "temp_inner_simplex", "temp_reordered"):
        alternate = NOVEL[name]
        execute = example(alternate, inputs, ratio=2)[-1]
        execute(derived, rules, start, out, formula=alternate.reference, check_source=True)

    original_text = "Derivative at zero is finite"
    condition = Stated("smoothness", original_text, at=("zero",))
    original = Answer({}, {}, {}, {None: {condition}}, {})
    for text in (original_text, "Derivative at one is finite"):
        translated = original._replace(premises={None: {replace(condition, statement=text, at=("one",))}})
        if text == original_text:
            match_shipped(translated, original, {"zero": "one"})
        else:
            with pytest.raises(AssertionError):
                match_shipped(translated, original, {"zero": "one"})

    from tensor_engine.assumptions import Decided
    for premise in (Decided("smooth", Decision.DERIVED, original_text), Stated(original_text, "fixed")):
        direct = Answer({}, {}, {}, {None: {premise}}, {})
        match_shipped(direct, direct, {"zero": "one"})
        change = {"reason" if isinstance(premise, Decided) else "name": "Derivative at one is finite"}
        with pytest.raises(AssertionError):
            match_shipped(direct._replace(premises={None: {replace(premise, **change)}}), direct, {"zero": "one"})

    def temperature(site):
        g, (x,), finish = surround("single")
        scaled = g.scale(x, Mono(), site, base_factor=.5)
        return coefficients(derive_for(finish(g.feature_softmax(scaled, x.dims[-1], "probe")), ADAM))

    old, new = temperature("temp"), temperature("probe_0")
    aliases = {"temp": "probe_0"}
    no_read = {s for s in new.premises[None] if "nondegenerate read at probe_0" not in s.name}
    assert no_read != new.premises[None]
    with pytest.raises(AssertionError):
        match_shipped(new._replace(premises={**new.premises, None: no_read}), old, aliases)
    with pytest.raises(AssertionError):
        match_shipped(new, old, {"temp": None})
    match_shipped(new, old, aliases)
    with pytest.raises(AssertionError):
        match_shipped(new._replace(premises={**new.premises, None: old.premises[None]}), old, aliases)
    with pytest.raises(AssertionError):
        match_shipped(new._replace(premises={**new.premises, None: set()}), old, aliases)

    def gain(site):
        g, (x,), finish = surround("single")
        scaled = g.gain(x, site, ())
        y = g.feature_softmax(scaled, x.dims[-1], "probe")
        return coefficients(derive_checked(finish(y)))

    orig, renamed = gain("probe_0"), gain("extra")
    mapping = {"probe_0": "extra"}
    match_shipped(renamed, orig, mapping)
    changed = {replace(s, statement="unrelated bound") if "at extra" in s.name else s
               for s in renamed.premises["extra"]}
    with pytest.raises(AssertionError):
        match_shipped(renamed._replace(premises={**renamed.premises, "extra": changed}), orig, mapping)

    def attention(sites):
        g, (q, k, v), finish = surround("attention")
        score = g.scale(g.contract(q, k, q.dims, sites[0]), Mono(), sites[1], base_factor=.25)
        y = g.attend(g.act(score, "sigmoid", sites[2]), v, "probe")
        return coefficients(derive_for(finish(y), ADAM))

    names = ("products", "score", "weights")
    other = ("probe_0", "probe_1", "probe_2")
    old, new = attention(names), attention(other)
    aliases = dict(zip(names, other))
    match_shipped(new, old, aliases)
    changed = {replace(s, statement="unrelated") if "score" in s.statement else s for s in new.premises[None]}
    with pytest.raises(AssertionError):
        match_shipped(new._replace(premises={**new.premises, None: changed}), old, aliases)

    def skip(gated, names):
        g, ports, finish = surround("branches" if gated else "single")
        a = ports[0]
        if gated:
            delta = g.mul(g.act(a, "sigmoid", names[0]), ports[1], names[1])
        else:
            delta = g.act(a, "sin", names[0])
        return coefficients(derive_for(finish(g.add(a, delta, "probe")), ADAM))

    for sites in (("change",), ("gate", "change")):
        aliases = {key: f"probe_{i}" for i, key in enumerate(sites)}
        left, right = (skip(len(sites) == 2, labels) for labels in (sites, list(aliases.values())))
        match_shipped(right, left, aliases)
        with pytest.raises(AssertionError):
            match_shipped(right._replace(premises={**right.premises, None: set()}), left, aliases)

    pair = RESPELLINGS["scores_ein"]
    g, inputs, finish = surround(pair.layout)
    scores = pair.reference(g, *inputs)
    result = derive_for(finish(scores), ADAM)
    clean = coefficients(result)
    rows = clean.rows
    check_balance(rows, g, scores, pair, inputs)
    check_premises("ref/scores_ein", clean)
    certificate, = result.exchange_certificates
    exchange, = result.exchanges
    altered = replace(certificate, stated=Stated("wrong", "wrong"))
    for fault in (dict(exchange_certificates=(altered,)), dict(exchange_certificates=()),
                  dict(decided=tuple(d for d in result.decided if d.name != exchange.stated.name)),
                  dict(exchanges=()), dict(uncertified_exchanges={exchange.params: "conflicting result"})):
        with pytest.raises(AssertionError):
            exchange_evidence(replace(result, **fault))
    with pytest.raises(AssertionError):
        doubled = replace(result, exchanges=(replace(exchange, orders=exchange.orders * 2),))
        check_premises("ref/scores_ein", coefficients(doubled))
    for name in ("q", "k"):
        p = result.params[name]
        premise, bound = p.eps_support[0]
        other = Mono.of(width=-99) if bound is None else None
        for support in (p.eps_support[1:], ((premise, other), *p.eps_support[1:])):
            fault = replace(result, params={**result.params, name: replace(p, eps_support=support)})
            with pytest.raises(AssertionError):
                check_premises("ref/scores_ein", coefficients(fault))
    for name in ("q", "k"):
        with pytest.raises(AssertionError):
            check_balance({**rows, name: rows["v"]}, g, scores, pair, inputs)

    for name in ("sine_skip", "lerp_rewritten"):
        probe = NOVEL[name]
        g, inputs, finish = surround(probe.layout)
        y = probe.shipped(g, *inputs)
        result = derive_for(finish(y), ADAM)
        rules = parameterize(result, ADAM)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(321)
            model = GraphModel(result.graph, result, rules, Shape({k: d.base_size for k, d in g.dims.items()},
                                                                  {"width": 2}, {}))
        check_matrices(model, 321)
        groups = param_groups(model, .125, 2**-10, ADAM, .25, base_betas=(.5, .75))
        writers = {x.name for x in inputs}
        check_groups(model, groups, writers)
        with patch("tensor_engine.torch_bridge.stream_sides", return_value={}), pytest.raises(AssertionError):
            check_groups(model, param_groups(model, .125, 2**-10, ADAM, .25, base_betas=(.5, .75)), writers)
        for group in groups:
            wrong = dict(group, side="in" if group["side"] == "out" else "out")
            wrong["contract"] = (*group["contract"][:-1], layout_item(wrong))
            with pytest.raises(AssertionError):
                check_groups(model, [wrong if item is group else item for item in groups], writers)
        if name == "lerp_rewritten":
            with torch.no_grad():
                model.params[model.key("probe", 0)].zero_()
            with pytest.raises(AssertionError):
                check_matrices(model, 321)

    probe = RESPELLINGS["linear_transpose"]
    g, inputs, finish = surround(probe.layout)
    start = len(g.ops)
    y = probe.reference(g, *inputs)
    result = derive_for(finish(y), ADAM)
    rules = parameterize(result, ADAM)
    check = example(probe, inputs)[-1]
    check(result, rules, start, y, transpose=True)
    with pytest.raises(AssertionError):
        check(result, rules, start, y, transpose=False)

    def wrong_orientation(graph, definition, inputs, name):
        return graph.linear(inputs[0], inputs[0].dims, name)

    with patch.object(Graph, "define", wrong_orientation), pytest.raises(AssertionError, match="not close"):
        run("linear_transpose", probe, True)


def test_unrestricted_classifier():
    probe = RESPELLINGS["abs_twice"]
    assert run("abs_twice", probe, True) is None
    for change in (None, dict(law="value"), dict(batch="sum")):
        def altered(graph, optimizer, derive=derive_for):
            if "probe_0" in graph.tensors:  # double abs, not the single shipped op
                if change is None:
                    return derive(graph, optimizer, init={"W_in": Mono(), "W_out": Mono.of(width=-1)})
                logits, = graph.loss_inputs
                graph.objectives[logits] = replace(CROSS_ENTROPY, **change)
            return derive(graph, optimizer)

        reason = "supplied init" if change is None else "wrong classifier objective"
        with patch(__name__ + ".derive_for", altered), pytest.raises(AssertionError, match=reason):
            run("abs_twice", probe, True)

    def wrong_seed(*args):
        loss = loss_fn_saved(*args)
        return 2 * loss - loss.detach()

    loss_fn_saved = loss_fn
    with patch(__name__ + ".loss_fn", wrong_seed), pytest.raises(AssertionError, match="cross-entropy pullback"):
        run("abs_twice", probe, True)


def test_invalid_answers():
    probe = RESPELLINGS["rms_user"]
    g, inputs, finish = surround(probe.layout)
    result, request = derive_with_request(finish(probe.reference(g, *inputs)))
    rules = parameterize(result, ADAM)
    clean = coefficients(result, rules)
    check_premises("ref/rms_user", clean)
    def refusal(mutate):
        graph, ports, _ = surround("single")
        definition = example(probe, ports)[0]

        def reject():
            mutate(graph, ports[0])
            raise DerivationError("planted refusal")

        with patch.object(Graph, "define", side_effect=lambda *a: reject()):
            register(graph, definition, ports)

    with pytest.raises(DerivationError, match="planted refusal"):
        refusal(lambda g, x: None)
    for mutation in (lambda g, x: g.bias(x, "leaked"), lambda g, x: g.dim("leaked"),
                     lambda g, x: g.stated.append(Stated("leak", "not present before")),
                     lambda g, x: setattr(g.tensors["x"], "source", type(g.tensors["x"].source)()),
                     lambda g, x: setattr(g.tensors["x"], "encoding", "one_hot")):
        with pytest.raises(AssertionError, match="changed its graph"):
            refusal(mutation)
    stripped = coefficients(replace(result, param_stated={}), rules)
    with pytest.raises(AssertionError):
        check_premises("ref/rms_user", stripped)
    rule = rules["W_in"]
    bogus = (Deduplicated(rule.assumes[0], rule.assumes[1], "bogus"),)
    with pytest.raises(AssertionError, match="changed discharge"):
        coefficients(result, {**rules, "W_in": replace(rule, deduplicated=bogus)})
    with pytest.raises(AssertionError, match="changed discharge"):
        coefficients(replace(result, deduplicated={"W_in": bogus}), rules)
    with pytest.raises(AssertionError, match="unexpected rendered input capture"):
        coefficients(result, {**rules, "W_in": replace(rule, capture=object())})
    with pytest.raises(AssertionError, match="unexpected input capture"):
        coefficients(replace(result, capture={"W_in": object()}), rules)
    for change in (dict(level=Level.PROVED), dict(stated=())):
        bad = replace(rule, verification={**rule.verification, "eps": replace(rule.verification["eps"], **change)})
        with pytest.raises(AssertionError):
            coefficients(result, {**rules, "W_in": bad})
    for change in (dict(step_share=Mono.of(width=-99)), dict(qualified_by=(Stated("bad", "bad"),)),
                   dict(decay_readings=("bad",)), dict(decay_reading="bad")):
        wrong = coefficients(result, {**rules, "W_in": replace(rule, **change)})
        with pytest.raises(AssertionError):
            match_shipped(wrong, clean)
        with pytest.raises(AssertionError):
            check_premises("ref/rms_user", wrong)
    reversed_geometry = replace(result.params["W_in"], geometry=result.params["W_out"].geometry)
    with pytest.raises(AssertionError, match="incorrect parameter geometry"):
        coefficients(replace(result, params={**result.params, "W_in": reversed_geometry}), rules)
    violation = Violation("probe", "forward", "unstable", Mono.of(width=1))
    with pytest.raises(AssertionError):
        coefficients(replace(result, violations=(violation,)), rules)
    cert, = result.certificates
    assert isinstance(cert, SearchCertificate)
    # Moving the last base constraint to a singleton requirement preserves the same search.
    expr, why = request.rows[-1]
    singleton = Desideratum("stability", (expr,), str(why))
    equivalent = replace(request, rows=request.rows[:-1], desiderata=(*request.desiderata, singleton))
    certificate(result, equivalent)
    # The unmodified search would silently omit an additional singleton.
    extra = Desideratum("stability", (expr,), "independently required")
    with pytest.raises(AssertionError, match="solver row reason mismatch"):
        certificate(result, replace(request, desiderata=(*request.desiderata, extra)))
    for extend in (False, True):
        def resize(point):
            return point + [Fraction(0)] if extend else point[:-1]

        changed = copy.deepcopy(cert)
        leaf = changed.tree
        while leaf.leaf is None:
            leaf = leaf.children[0]
        leaf.leaf.point = resize(leaf.leaf.point)
        with pytest.raises(AssertionError, match="certificate point dimension"):
            certificate(replace(result, certificates=(changed,)))

        def wrong_size(call, analyse=uniqueness.analyse):
            proof = analyse(call)
            lp = proof.certificate.lp
            lp.point = resize(lp.point)
            return proof

        with patch.object(uniqueness, "analyse", wrong_size), pytest.raises(AssertionError, match="union dimension"):
            derive_checked(g)

    for field in ("names", "whys", "objectives", "weights"):
        changed = copy.deepcopy(cert)
        leaf = changed.tree
        while leaf.leaf is None:
            leaf = leaf.children[0]
        setattr(leaf.leaf, field, {} if field == "weights" else [])
        with pytest.raises(AssertionError):
            certificate(replace(result, certificates=(changed,)))
    for changes in (dict(samples={}), dict(sample_inputs={}), dict(samples={**cert.samples, "grad[W_in]": 99}),
                    dict(sample_inputs={**cert.sample_inputs, "grad[W_in]": {0: Fraction(99)}})):
        with pytest.raises(AssertionError):
            certificate(replace(result, certificates=(replace(cert, **changes),)))
    with patch.object(type(result), "rules_along", return_value=None), pytest.raises(AssertionError):
        certificate(result)
    empty = Certificate("width", [], [], [], [], [], [], weights={"width": Fraction(1)})
    with pytest.raises(AssertionError):
        certificate(replace(result, certificates=(empty,)))
    with pytest.raises(AssertionError):
        certificate(replace(result, certification=("solves=0",)))
    with patch.object(sc, "_search_lines", return_value=["search", "obj -", "result 0", "tree L"]):
        with pytest.raises(AssertionError, match="solver block"):
            derive_checked(g)

    for payload_fault in ("pin", "row", "whitespace", "search"):
        def corrupt_bundle(*args, original=sc.solver_request):
            text = original(*args)
            if payload_fault == "search":
                assert "\nsearch\n" in text
                return text.split("\nsearch\n")[0]
            extra = {"pin": "pin 12", "row": "row 0 -", "whitespace": " before 0 -\n after 0 -"}
            return text.replace("\nsolve\n", "\nsolve\n" + extra[payload_fault] + "\n", 1)

        with patch.object(sc, "solver_request", corrupt_bundle), pytest.raises(AssertionError):
            derive_checked(g)

    altered = replace(result.params["W_in"], mu=Mono.of(width=-3))
    with pytest.raises(AssertionError):
        certificate(replace(result, params={**result.params, "W_in": altered}))
    other, ports, complete = surround("single")
    with solve_log() as log:
        different = derive_for(complete(RESPELLINGS["abs_twice"].reference(other, *ports)), ADAM)
    request = log.of(different).calls[-1]
    certificate(different, request)
    for field in ("eps_unsettled", "capped_shares", "under_read", "proof_forms_capped"):
        with pytest.raises(AssertionError, match="unsettled Adam|share fallback"):
            coefficients(replace(different, **{field: ("fallback",)}))
    ordinary, = different.certificates
    assert isinstance(ordinary, Certificate) and not request.desiderata
    for field in ("frozen", "loss"):
        with pytest.raises(AssertionError, match="ordinary certificate tags"):
            certificate(replace(different, certificates=(replace(ordinary, **{field: [0]}),)), request)
    for changes in (dict(base_row_count=len(ordinary.rows) + 1), dict(levels=[Fraction(-1)])):
        with pytest.raises(AssertionError, match="ordinary certificate extension"):
            certificate(replace(different, certificates=(replace(ordinary, **changes),)), request)
    violated = Desideratum("stability", (Affine.var(Var("sigma", "W_in")) + Mono.of(width=1),), "violated")
    with pytest.raises(AssertionError, match="omits requested requirements"):
        certificate(different, request._replace(desiderata=(violated,)))
    wrong_level = replace(cert, levels=[q + 1 for q in cert.levels])
    with pytest.raises(AssertionError):
        certificate(replace(result, certificates=(wrong_level,)))

    _, captured = derive_with_request(other)
    for altered in (replace(captured, order=captured.order[:-1]),
                    replace(captured, pinned={captured.order[0]: Fraction(0)})):
        with pytest.raises(AssertionError, match="unrestricted objectives"):
            check_fixture(different, altered)

    for fault in ("omit", "relax", "substitute", "boundary"):
        def unrelated(call, analyse=uniqueness.analyse):
            if fault == "omit":
                return analyse(replace(call, desiderata=()))
            proof = analyse(call)
            lp = proof.certificate.lp
            if fault == "relax":
                lp.levels[0] = Fraction(-1)
            elif fault == "boundary":
                lp.base_row_count += 1
            else:
                lp.disjunctions[0][0] = ({}, Fraction(123))
            return proof

        with patch.object(uniqueness, "analyse", unrelated), pytest.raises(AssertionError, match="union|requirement"):
            run("phase_gate", NOVEL["phase_gate"], False)

    from tensor_engine import solve

    def erase_steps(*args, original=solve._pruned, **kwargs):
        return replace(original(*args, **kwargs), steps=())

    with patch.object(solve, "_pruned", erase_steps), pytest.raises(AssertionError, match="pruning trace"):
        run("phase_gate", NOVEL["phase_gate"], False)

    with patch.object(sc, "_pruning_lines", return_value=[]), pytest.raises(AssertionError, match="missing pruning trace"):
        run("phase_gate", NOVEL["phase_gate"], False)

    def wrong_wire(*args, original=sc.solver_request):
        lines = original(*args).splitlines()
        i = next(i for i, line in enumerate(lines) if line.startswith(prefix + " "))
        fields = lines[i].split()
        fields[1] = str(Fraction(fields[1]) + 1)
        lines[i] = " ".join(fields)
        return "\n".join(lines)

    for prefix, reason in (("row", "solver wire rows"), ("base", "solver base count")):
        with patch.object(sc, "solver_request", wrong_wire), pytest.raises(AssertionError, match=reason):
            run("phase_gate", NOVEL["phase_gate"], False)

    def missing_loss(*args, original=sc.solver_request):
        return "\n".join(line for line in original(*args).splitlines() if not line.startswith("loss "))

    with patch.object(sc, "solver_request", missing_loss), pytest.raises(AssertionError, match="wrong solver loss"):
        run("phase_gate", NOVEL["phase_gate"], False)

    def wrap_row(*args, original=derive_for):
        result = original(*args)
        cert, = result.certificates
        dual = next(d for _, d in cert.steps if d)
        index = next(iter(dual))
        dual[index - len(cert.rows)] = dual.pop(index)
        return result

    with patch(__name__ + ".derive_for", side_effect=wrap_row), pytest.raises(AssertionError, match="index out of domain"):
        run("phase_gate", NOVEL["phase_gate"], False)

    def fake_empty(*args, original=solve._pruned, **kwargs):
        trace = original(*args, **kwargs)
        return replace(trace, before=trace.after, steps=())

    with patch.object(solve, "_pruned", fake_empty), pytest.raises(AssertionError, match="original requirements"):
        run("phase_gate", NOVEL["phase_gate"], False)
    original, = different.certificates
    assert len(original.rows) > len(original.names)
    check_indices(replace(original, frozen=[len(original.rows) - 1]))
    with pytest.raises(AssertionError, match="index out of domain"):
        check_indices(replace(original, frozen=[len(original.rows)]))
    with pytest.raises(AssertionError, match="row reasons"):
        certificate(replace(different, certificates=(replace(original, whys=[]),)))
    for why in ("", "unrelated"):
        with pytest.raises(AssertionError):
            certificate(replace(different, certificates=(replace(original, whys=[why]*len(original.whys)),)), request)
    permuted = replace(original, objectives=list(reversed(original.objectives)))
    with pytest.raises(AssertionError, match="certificate objectives"):
        certificate(replace(different, certificates=(permuted,)), request)
    variable = Var("mu", "W_in")
    sampled = Verdict(Checked.SAMPLED, ("W_in",), "sampled rays only", variable)
    with pytest.raises(AssertionError, match="unexpected coupling"):
        coefficients(replace(different, coupled={str(variable): sampled}))
    with pytest.raises(AssertionError):
        certificate(result, request)
    with pytest.raises(AssertionError):
        certificate(different, request._replace(axis="depth"))
    with pytest.raises(AssertionError):
        certificate(different, request._replace(solution=dict.fromkeys(request.solution, 100)))
    for field in ("unreached", "unstepped"):
        with pytest.raises(AssertionError):
            coefficients(replace(result, **{field: {"W_in": ()}}), rules)
    for reading in (None, (Stated("missing", "extra operator condition"),)):
        changed = replace(result, grown_operators={**result.grown_operators, "W_in": reading})
        with pytest.raises(AssertionError):
            check_premises("ref/rms_user", coefficients(changed, rules))
    for role in (rules["W_out"].role, replace(rule.role, gates=("probe",))):
        with pytest.raises(AssertionError):
            coefficients(result, {**rules, "W_in": replace(rule, role=role)})
    for field in ("reads", "exempt"):
        with pytest.raises(AssertionError):
            coefficients(replace(result, **{field: None}), rules)
    for field in ("desiderata_conflicts", "coupled_unmet"):
        with pytest.raises(AssertionError):
            coefficients(replace(result, **{field: {"width": "abandoned"}}), rules)
    for i in range(len(result.desiderata_built)):
        without = result.desiderata_built[:i] + result.desiderata_built[i + 1:]
        with pytest.raises(AssertionError):
            check_premises("ref/rms_user", coefficients(replace(result, desiderata_built=without), rules))
    for fault in (dict(certificates=()), dict(certification=()), dict(unsettled=("unsettled",)), dict(issues=["invalid"]), dict(unsound={("param", "W_in"): ()}),
                  dict(outside_domain="outside")):
        with pytest.raises(AssertionError):
            coefficients(replace(result, **fault), rules)
    for fault in ({"W_in": rules["W_in"]}, {**rules, "W_in": replace(rules["W_in"], refused=("refused",))},
                  {**rules, "W_in": replace(rules["W_in"], lr=None)}):
        with pytest.raises(AssertionError):
            coefficients(result, fault)

    def render_with(extra):
        def changed(*args, original=derive_for):
            return replace(original(*args), **extra)
        with patch(__name__ + ".derive_for", side_effect=changed):
            return run("rms_user", probe, True)

    assert render_with({}) == run("rms_user", probe, True)
    with pytest.raises(AssertionError, match="unexpected free factor"):
        render_with(dict(factors={"probe": Mono.of(width=1)}))
    with pytest.raises(AssertionError, match="unexpected numeric scale"):
        render_with(dict(numeric_scales={("probe", "base_factor"): (Mono.of(width=1), "planted")}))

    for update in (None, (*rule.update[:3], ("incorrect clocks",))):
        with pytest.raises(AssertionError, match="wrong update descriptor"):
            coefficients(result, {**rules, "W_in": replace(rule, update=update)})
    for change in (dict(memory_class="bogus"), dict(shape="bad"), dict(stock="SGD"), dict(update_identity=("sgd", False)), dict(exposure=Exposure(Mono.of(width=-1))),
                   dict(status=Status.UNREACHED), dict(status=Status.FROZEN), dict(param="W_out")):
        with pytest.raises(AssertionError):
            coefficients(result, {**rules, "W_in": replace(rules["W_in"], **change)})
    limit = RayLimit("probe", Mono.of(width=1), "no width growth")
    past = PastCrossover(("lr",), "probe", "width", "past", 3., "eps-dominated", None, (("width", Fraction(1)),))
    with pytest.raises(AssertionError):
        coefficients(replace(result, ray_limits=(limit,)), rules)
    for fault in (dict(past_crossover=(past,)), dict(ray_limits=(limit,)), dict(lr_crossovers=(past,))):
        with pytest.raises(AssertionError):
            coefficients(result, {**rules, "W_in": replace(rules["W_in"], **fault)})
    decision = next(d for d in result.decided if d.outcome == Decision.DERIVED)
    reduced = replace(result, decided=tuple(d for d in result.decided if d != decision))
    with pytest.raises(AssertionError):
        check_premises("ref/rms_user", coefficients(reduced, rules))
    bounded = replace(decision, outcome=Decision.BOUNDED)
    downgrade = coefficients(replace(result, decided=(bounded,)), rules)
    rule_downgrade = coefficients(result, {**rules, "W_in": replace(rules["W_in"], decided=(bounded,))})
    for answer in (downgrade, rule_downgrade):
        with pytest.raises(AssertionError):
            check_premises("ref/rms_user", answer)
    failed = replace(decision, outcome=Decision.FAILED)
    with pytest.raises(AssertionError):
        coefficients(replace(result, decided=(failed,)), rules)
    with pytest.raises(AssertionError):
        coefficients(result, {**rules, "W_in": replace(rules["W_in"], decided=(failed,))})
    branch, ports, complete = surround("branches")
    baseline = RESPELLINGS["residual_ab"].reference(branch, *ports)
    d = derive_for(complete(baseline), ADAM)
    check_premises("ref/residual_ab", coefficients(d))
    resolved = tuple(replace(o, outcome=Decision.DERIVED) if o.outcome == Decision.UNDECIDED else o for o in d.decided)
    with pytest.raises(AssertionError):
        check_premises("ref/residual_ab", coefficients(replace(d, decided=resolved)))

    def missing_reference(*args, original=coefficients):
        answer = original(*args)
        kept = {s for s in answer.premises[None] if "radial share" not in s.name}
        return answer._replace(premises={**answer.premises, None: kept})

    with patch(__name__ + ".coefficients", side_effect=missing_reference), pytest.raises(AssertionError):
        run("rms_user", probe, True)


def test_ratchet_plants(tmp_path):
    def evaluate(name, result, *_):
        if isinstance(result, Exception):
            raise result
        return result

    cohorts = ({"accepted": None, "refused": "law"}, {"first": None, "second": None})
    properties = []
    score(cohorts, evaluate, ["refused law"], properties)
    assert properties[-1] == ("generality", "generality: respellings 1/2, novel 2/2")
    cohorts[1]["broken"] = ValueError("planted")
    with pytest.raises(ExceptionGroup) as failure:
        score(cohorts, evaluate, ["refused law"], properties)
    assert failure.value.exceptions == (cohorts[1]["broken"],)
    assert properties[-1] == ("generality", "generality: respellings 1/2, novel 2/3")
    weights = torch.full((2, 3, 4), 1 / 12)
    check_mass(weights, (-2, -1))
    with pytest.raises(AssertionError):
        check_mass(weights, (-1,))
    with pytest.raises(AssertionError):
        check_mass(2 * weights, (-2, -1))
    prior = required_premises(PREMISES.read_text())
    retain(prior, prior)
    with pytest.raises(AssertionError):
        retain(prior, prior - {min(prior)})
    _, inputs, _ = surround("single")
    rms = example(RESPELLINGS["rms_user"], inputs)[0]
    check_term("rms_user", rms, True)
    def axis_term(axis):
        return t.Defn(t.Input((t.B, t.position(Mono.of(**{axis: 1}))), 0))

    assert fingerprint(axis_term("width")) != fingerprint(axis_term("n"))
    registered = {}
    def roll(label, shift):
        out = t.Label(label, t.POSITION)
        return t.Defn(t.move((t.B, out), t.Mod(t.P, out, shift), t.Input((t.B, t.P), 0)))

    movement = roll("i", 1).out
    distinct(registered, "shared roll", t.Defn(t.co("add", movement, movement)))
    with pytest.raises(AssertionError, match="duplicates"):
        distinct(registered, "copied roll", t.Defn(t.co("add", movement, replace(movement))))
    distinct(registered, "first", roll("i", 1))
    distinct(registered, "other shift", roll("i", 2))
    with pytest.raises(AssertionError, match="duplicates"):
        distinct(registered, "renamed", roll("j", 1))
    feature = t.feature(inputs[0].dims[0])
    def phase(axis, position=t.P):
        return t.Defn(NOVEL["phase_gate"].term(t.Input((t.B, position, axis), 0)))
    distinct(registered, "phase_gate", phase(feature))
    with pytest.raises(AssertionError, match="duplicates"):
        distinct(registered, "one axis", phase(replace(feature, width=1)))
    distinct(registered, "one position", phase(feature, replace(t.P, width=1)))
    distinct(registered, "by_width", axis_term("width"))
    distinct(registered, "by_n", axis_term("n"))
    port = t.Input((t.B, t.P), 0)
    distinct(registered, "square", t.Defn(t.co("mul", port, port)))
    with pytest.raises(AssertionError, match="duplicates"):
        distinct(registered, "copied read", t.Defn(t.co("mul", port, replace(port))))
    q = t.co("sin", port)
    distinct(registered, "shared sine", t.Defn(t.co("mul", q, q)))
    with pytest.raises(AssertionError, match="duplicates"):
        distinct(registered, "copied sine", t.Defn(t.co("mul", q, replace(q))))
    operand = t.Param(())
    distinct(registered, "tied", t.Defn(t.co("mul", operand, operand)))
    distinct(registered, "independent", t.Defn(t.co("mul", operand, replace(operand))))
    registered = {}
    distinct(registered, "rms_user", rms)
    half = example(RESPELLINGS["half_div"], inputs)[0]
    distinct(registered, "half_div", half)
    with pytest.raises(AssertionError, match="duplicates"):
        distinct(registered, "float", t.Defn(t.co("div", half.out.args[0], t.Const((), 2.))))
    cap = example(NOVEL["softmax_capped"], inputs)[0]
    distinct(registered, "softmax_capped", cap)
    numerator, denominator = cap.out.args
    clone = t.Defn(t.co("div", numerator, replace(denominator, name="renamed")))
    assert fingerprint(clone) != fingerprint(cap)
    with pytest.raises(AssertionError, match="duplicates"):
        distinct(registered, "renamed", clone)
    with pytest.raises(AssertionError):
        check_term("rms_eps_first", rms, True)

    table = tmp_path / "fingerprints"
    entry = f"respelling rms_user {fingerprint(rms)}"
    table.write_text(entry)
    check_term("rms_user", rms, True, table)
    for conflict in ("respelling rms_user other", entry.replace("rms_user", "copy"),
                     entry.replace("respelling rms_user", "novel copy")):
        table.write_text(entry + "\n" + conflict)
        with pytest.raises(AssertionError):
            check_term("rms_user", rms, True, table)
    x = t.Input((t.B, t.P), 0)
    unused = t.recurrence((x,), (t.B,), x.labels, Mono(), lambda s, xi: (xi, xi), "last")
    used = t.recurrence((x,), (t.B,), x.labels, Mono(), lambda s, xi: (xi, s), "last")
    assert fingerprint(t.Defn(unused)) != fingerprint(t.Defn(used))
    maximum = t.red("max", (t.P,), x, first=t.co("abs", x))
    assert fingerprint(t.Defn(maximum)) != fingerprint(t.Defn(replace(maximum, first=t.co("neg", x))))

    old = 'def f(x): return x + x\nNOVEL = {"a": Probe(f, r, unit_mass=True, shipped=h), "b": Probe(g, s)}'
    live = {("NOVEL", "a"), ("NOVEL", "b")}
    ratchet(old, old, ["a"], [], live)
    for change in (old + '\nRESPELLINGS["rms_div"] = RESPELLINGS["abs_twice"]',
                   old + '\ndef swap(x=RESPELLINGS.update(rms_eps_first=RESPELLINGS["rms_user"])): pass',
                   old + '\ndef swap(x: globals()["NOVEL"].update(a=g)): pass',
                   old + '\ndef swap(x=f()): pass', old + '\n@f\ndef swap(): pass',
                   old + '\nalias = NOVEL\nalias["a"] = alias["b"]',
                   old.replace("g, s", 'g, s, shipped=globals()["NOVEL"].update(a=g)'),
                   old.replace("x + x", "x"), old.replace("g, s", "f, r"), old.replace("g, s", "g, r"),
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
