"""Both sides of the forward scales read by attention's gradient rows."""

import re
from dataclasses import replace
from functools import cache
from unittest import mock
from urllib.parse import quote

import pytest

from tensor_engine import ADAM, Graph, certificate, core, derive_for
from tensor_engine.objectives import CROSS_ENTROPY

pytestmark = pytest.mark.skipif(not core.available(), reason="build the verified core first")


@cache
def _rows(rotated, copies):
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("model", base_size=64, width=1)
    nh, f = g.dim("heads", base_size=4, width=1), g.dim("feature", base_size=16)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    if rotated and copies:
        h = g.add(g.linear(h, d, "write"), h, "carry")
    x = g.norm(h, "norm")
    q, k = (g.reshape(g.linear(x, d, f"W_{c}"), (nh, f), f"{c}_heads") for c in "qk")
    if rotated:
        q, k = (g.rope(t, name, over=f) for t, name in [(q, "left"), (k, "right")])
    if copies:
        flat = g.linear(x, g.dim("small", base_size=32, width=1), "W_v")
        heads = g.reshape(flat, (g.dim("kv", base_size=2, width=1), f), "unflatten")
        v = g.expand(heads, (nh, f), "replicate", new=())
    else:
        v = g.linear(x, (nh, f), "W_v")
    scores = g.contract(q, k, over=f, name="scores")
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "avg"), (d,), "merge")
    g.loss(g.linear(g.add(h, g.linear(o, d, "W_o"), "res"), vocab, "unembed"), CROSS_ENTROPY)
    e, = certificate.emit(lambda: derive_for(g, ADAM), ADAM)[1]
    if copies:
        lines = [line.replace(" ov=L ", " ov=_ ") if " out=embed " in line else line for line in e.text.splitlines()]
        assert lines != e.text.splitlines()
        e = certificate.rebound(e, lines)
    return e


@cache
def _frozen(rotated, copies):
    """Test the gradient at the same initialization without solving for updates.
    Block parity does not settle the independent attained-change rows."""
    e = _rows(rotated, copies)
    keep = {i: v for i, v in enumerate(e.variables) if v.kind in ("F", "sigma")}
    slots = {i: k for k, i in enumerate(keep)}
    values = next(line for line in e.text.splitlines() if line.startswith("point ")).split()[1:]
    pins = {slots[i]: e.solution[i] for i, v in keep.items() if v.kind == "sigma"}
    lines = []
    for line in e.text.splitlines():
        if line.startswith("op "):
            lines.append(line.replace(" tr=1 ", " tr=0 "))
        elif line.startswith(("axis ", "assume ", "xf ", "stated ", "decided ", "coef grad W_q ")):
            lines.append(line)
        elif line.startswith("call ") and line.split()[2] == "forward":
            xs = line.split(" xs=")[1].split()[0]
            if any(e.variables[int(i)].kind != "F" for i in re.findall(r"\$(\d+)", xs)):
                continue
            frozen = re.sub(r" (mu|grown)=\S+", r" \1=_", line)
            lines.append(re.sub(r"\$(\d+)", lambda m: f"${slots[int(m[1])]}", frozen))
    for k, v in enumerate(keep.values()):
        lines.append(f"var {k} {v.kind} {v.owner}")
        if k in pins:
            lines.extend([f"given {k} {pins[k]}", f"pin {k}"])
        else:
            lines.extend([f"row 0 {k}:1", f"why bound {k}"])
    lines.append("point " + " ".join(values[i] for i in keep))
    steps = {("grad", "W_q"): e.steps["grad", "W_q"]}
    return certificate.rebound(certificate.Emitted("", list(keep.values()), "", pins, steps), lines)


def _check(e):
    return certificate.check([e])[0].steps["grad", "W_q"]


@pytest.mark.parametrize("rotated,copies", [(True, False), (False, True), (True, True)])
def test_two_sided_forward_scales(rotated, copies):
    e = _frozen(rotated, copies) if rotated else _rows(rotated, copies)
    report, = certificate.check([e])
    assert report.steps["grad", "W_q"] == "certified", report.steps
    if rotated:
        assert "contraction forward moments" in report.step_reads["grad", "W_q"][1]
    with mock.patch.object(core, "available", lambda: False):
        assert _check(e) == certificate.UNAVAILABLE


def test_missing_post_transform_moments():
    e = _frozen(True, False)
    lines = [line for line in e.text.splitlines() if line != "stated contraction%20forward%20moments scores"]
    assert lines != e.text.splitlines()
    assert "contraction forward moments, not stated" in _check(certificate.rebound(e, lines))


@pytest.mark.parametrize("out,old,new", [
    ("replicate", "%20p%20", "%20k%20"),
    ("unflatten", "%20p%20", "%20k%20"),
    ("W_v", " ov=M:0:_ ", " ov=M:0:0 "),
    ("embed", " mapped=0 ", " mapped=1 "),
    ("embed", " ball=0 ", " ball=1 "),
    ("embed", " pview=0 ", " pview=1 "),
])
def test_unwitnessed_average(out, old, new):
    e = _rows(False, True)
    lines = [line.replace(old, new, 1) if f" out={out} " in line else line for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    assert "divisor rests on attained divisors at avg," in _check(certificate.rebound(e, lines))


@pytest.mark.parametrize("role", ["Q:1;K:0", "Q:0;K:0"])
def test_moments_do_not_waive_the_joined_volume(role):
    # The free heads axis grows. The contraction is over the fixed feature axis.
    e = _frozen(True, False)
    lines = [line.replace(" ov=Q:1;K:1 ", f" ov={role} ") for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    result = _check(certificate.rebound(e, lines))
    assert "divisor rests on attained divisors at scores," in result


@pytest.mark.parametrize("out", ["W_q", "W_v"])
def test_an_undrawn_projection_fails_before_the_dot_or_average(out):
    e = _frozen(True, True)
    lines = [line.replace(" draw=1 ", " draw=0 ") if f" out={out} " in line else line for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    assert "reads init coherence (Assumptions.init_coherent), decided by the engine" in _check(certificate.rebound(e, lines))


@pytest.mark.parametrize("old,new,success", [
    ("2 0 1 leaf 0", "2 1 0 leaf 0", True),
    ("mul 2 2 3", "mul 2 3 2", True),
    ("mul 2 2 3", "div 2 2 3", False),
    ("leaf 2 3 2", "leaf 2 2 3", False),
])
def test_one_hot_requires_a_column_in_storage_order(old, new, success):
    """The input encoding and scalar-program fields alone cannot grant the lookup."""
    e = _rows(False, True)
    lines = e.text.splitlines()
    i = next(i for i, line in enumerate(lines) if " out=embed " in line)
    head, vt = lines[i].split(" vt=")
    assert quote(old) in vt
    lines[i] = head + " vt=" + vt.replace(quote(old), quote(new), 1)
    result = _check(certificate.rebound(e, lines))
    if success:
        assert result == "certified"
    else:
        assert "divisor rests on attained divisors at avg," in result


@pytest.mark.parametrize("order,ok", [("1,0", True), ("0,1", True), ("0,0", False), ("0,2", False), ("0", False)])
def test_column_storage_order(order, ok):
    e = _rows(False, True)
    lines = [re.sub(r" pview=0( rawOrder=\S+)? ", f" pview=1 rawOrder={order} ", line) if " out=embed " in line
             else line for line in e.text.splitlines()]
    assert lines != e.text.splitlines()
    result = _check(certificate.rebound(e, lines))
    if ok:
        assert result == "certified"
    else:
        assert "divisor rests on attained divisors at avg," in result


@pytest.mark.parametrize("functional", [True, False])
def test_traced_storage_order_is_the_executed_view_not_nominal_axes(functional):
    from tests.test_embedding_max_norm import _trace

    traced, model = _trace(functional)
    op = next(op for op in traced.graph.ops if op.attrs.get("parameter_map") is not None)
    view = op.attrs["parameter_map"]
    weight = model.embed.weight
    assert view.apply(weight).equal(weight.T)
    assert certificate._storage_fields(op)["rawOrder"] == "1,0"
    # Same nominal axes but an arbitrary action must not inherit the permutation.
    op.attrs["parameter_map"] = replace(view, apply=lambda w: w.T[:1].expand_as(w.T))
    assert certificate._storage_fields(op)["rawOrder"] == "-"
