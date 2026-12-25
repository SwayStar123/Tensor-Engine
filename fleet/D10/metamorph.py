"""F200-D10 metamorphic hunt across scaling axes (read-only harness; nothing here is engine code).

    python fleet/D10/metamorph.py <model> [ADAM|SGD|MUON]   -> JSON lines of mismatches on stdout

Relations, on rendered coefficients (`parameterize`), each compared as the exponent on a ray (`Mono.at` / `Envelope.at`):
  identity   table(g.along({a: 1 for the only axis}, a)) == table(g)
  rename     table(rename(g, bijection)) == rename(table(g))          (sort order reversed, and names swapped)
  restrict   table(g).at({a: 1}) == table(g.along({a: 1}, a)).at({a: 1})   per axis a
  compose    table(g).at(r) == table(g.along(r, "t")).at({"t": 1})         r in pairs x {(1,1), (1,2), (2,1)}
  training   table(g, training).at({a: 1}) == table(g).at({a: 1}); and batch/tokens exponents under restrict
"""
from __future__ import annotations

import copy
import itertools
import json
import sys
import time
import warnings
from dataclasses import replace
from fractions import Fraction

warnings.simplefilter("ignore")

import tensor_engine as te
from tensor_engine import Mono, derive_for, parameterize, solve
from tensor_engine.exponents import Envelope, is_mono
from tensor_engine.graph import Graph, Reduction, use_batch
from tensor_engine.model_zoo import models as M
from tensor_engine.sde import TrainingScale

FIELDS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
MATCHED = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
ENGINE_AXES = ("batch", "tokens")


def on_axes(build, **dim_axes):
    """``build()`` with the named dims moved onto axes of their own (the zoo puts most on "width")."""
    real = Graph.dim

    def dim(self, name, **kw):
        if name in dim_axes:
            kw = {k: v for k, v in kw.items() if k in ("base_size", "built_gcd")} | {dim_axes[name]: 1}
        return real(self, name, **kw)
    Graph.dim = dim
    try:
        return build()
    finally:
        Graph.dim = real


def llama():
    import torch
    from tensor_engine.frontend import trace
    from tensor_engine.model_zoo import torch_models as zoo
    traced = trace(lambda width, depth: zoo.Llama(width, n_layer=depth, block_size=8),
                   lambda model: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                   axes={"width": (32, 64), "depth": (1, 2)}, objective=te.CROSS_ENTROPY)
    return traced.graph


MODELS = {
    "mlp": lambda: M.mlp(2),
    "mlp_positions": M.mlp_with_positions,
    "transformer_ffn": lambda: M.transformer(ff_axis=True),
    "deep": M.deep_transformer,
    "deep_modern": lambda: M.deep_transformer(modern=True, kv_groups=True, positions=Mono.of(positions=1)),
    "moe": lambda: on_axes(lambda: M.topk_moe(True), experts="experts"),
    "moe_topk": lambda: on_axes(lambda: M.topk_moe(True, growing_topk=True), experts="experts", topk="experts"),
    "lookup": lambda: on_axes(lambda: M.lookup_mlp(positions=True), vocab="vocab", ctx="ctx"),
    "hdit": M.hdit_graph,
    "multi_stream": M.multi_stream,
    "prenorm_stack": M.prenorm_mlp_stack,
    "llama": llama,
}


def mapped_graph(g: Graph, mapped, axis_of) -> Graph:
    """`Graph.along`'s walk with an arbitrary scale map (here: an axis bijection)."""
    from tensor_engine.primitives.base import rederive_positions

    def entry(e):
        if is_mono(e):
            return mapped(e)
        return tuple(map(entry, e)) if isinstance(e, tuple) else e

    g = copy.deepcopy(g)
    g.counts.seq = mapped(g.counts.seq)
    g.positions, g.uses, g.batch = mapped(g.positions), mapped(g.uses), mapped(g.batch)
    g.blind_axes = frozenset(axis_of(a) for a in g.blind_axes)
    g.counts.position_extents = {k: (b, None if s is None else mapped(s)) for k, (b, s) in g.counts.position_extents.items()}
    for d in g.dims.values():
        object.__setattr__(d, "size", mapped(d.size))
    for t in g.tensors.values():
        if t.layout is not None:
            t.layout = entry(t.layout)
        if t.ids is not None:
            t.ids = replace(t.ids, count=mapped(t.ids.count))
    for op in g.ops:
        if is_mono(op.attrs.get("uses")):
            op.attrs["use_batch"] = use_batch(op)
        for key, value in op.attrs.items():
            if is_mono(value):
                op.attrs[key] = mapped(value)
            elif isinstance(value, Reduction):
                op.attrs[key] = value.mapped(mapped)
        if op.free_axes is not None:
            op.attrs["free_axes"] = tuple(axis_of(a) for a in op.free_axes)
        if op.own_pairs is not None:
            own = op.own_pairs
            op.own_pairs = own._replace(keys=mapped(own.keys), queries=None if own.queries is None else mapped(own.queries))
    rederive_positions(g)
    return g


def renamed(g: Graph, names: dict[str, str]) -> Graph:
    axis_of = lambda a: names.get(a, a)
    return mapped_graph(g, lambda m: Mono.from_dict({axis_of(a): p for a, p in m.powers}), axis_of)


def table(g: Graph, opt, training=None, assumptions=None):
    """{param: {field: coefficient}}, or the refusal's text."""
    try:
        d = derive_for(g, opt) if assumptions is None else derive_for(g, opt, assumptions)
        rules = parameterize(d, opt, training=training)
    except Exception as e:      # a refusal is an outcome to compare, not a crash to hide
        return f"{type(e).__name__}: {str(e)[:300]}", None
    return {n: {f: getattr(r, f) for f in FIELDS} for n, r in rules.items()}, d


def at(c, rates):
    if isinstance(c, (Mono, Envelope)):
        return c.at(rates)
    return None if c is None else f"<{type(c).__name__}>"


def canon(c, names=None):
    """A coefficient's text with its axes renamed back, order-free."""
    back = (lambda a: names.get(a, a)) if names else (lambda a: a)
    if isinstance(c, Mono):
        return " ".join(f"{a}^{p}" for a, p in sorted((back(a), p) for a, p in c.powers)) or "1"
    if isinstance(c, Envelope):
        return "max(" + ", ".join(sorted("min(" + ", ".join(sorted(canon(m, names) for m in grp)) + ")" for grp in c.groups)) + ")"
    return None if c is None else f"<{type(c).__name__}>"


OUT = []


def report(relation, detail, param, field, left, right, **extra):
    row = dict(relation=relation, detail=detail, param=param, field=field, left=str(left), right=str(right), **extra)
    OUT.append(row)
    print(json.dumps(row), flush=True)


def compare(relation, detail, a, b, read_a, read_b, **extra):
    if isinstance(a, str) or isinstance(b, str):
        if a != b:
            report(relation, detail, "*", "derivation", a if isinstance(a, str) else "derived", b if isinstance(b, str) else "derived")
        return
    if set(a) != set(b):
        report(relation, detail, "*", "params", sorted(set(a) - set(b)), sorted(set(b) - set(a)))
    for name in sorted(set(a) & set(b)):
        for f in FIELDS:
            x, y = read_a(a[name][f]), read_b(b[name][f])
            if x != y:
                report(relation, detail, name, f, x, y, raw_left=str(a[name][f])[:160], raw_right=str(b[name][f])[:160], **extra)


def along(g, d, rates, axis, opt, training=None):
    h = g.along(rates, axis)
    return table(h, opt, training, solve._along_assumptions(d.assumptions, rates, g, h))[0]


def main(model, opt_name="ADAM"):
    opt = getattr(te, opt_name)
    start = time.time()
    g = MODELS[model]()
    axes = sorted(g.scaling_axes - set(ENGINE_AXES))
    base, d = table(g, opt)
    print(json.dumps(dict(model=model, optimizer=opt_name, axes=axes, base=base if isinstance(base, str) else "derived",
                          seconds=round(time.time() - start, 1))), flush=True)
    if d is None:
        return
    one = lambda a: {a: Fraction(1)}

    # determinism (the relations below mean nothing without it)
    compare("repeat", "same graph twice", base, table(MODELS[model](), opt)[0], canon, canon)

    # rename: reversed sort order, then a swap of two names (or the lone axis taking another engine-known name)
    fresh = {a: f"{chr(ord('z') - i)}_{a}" for i, a in enumerate(axes)}
    swaps = [dict(zip(axes, axes[1:] + axes[:1]))] if len(axes) > 1 else [{axes[0]: "depth" if axes[0] != "depth" else "width"}]
    for names in (fresh, *swaps):
        back = {v: k for k, v in names.items()}
        compare("rename", json.dumps(names), base, table(renamed(g, names), opt)[0], canon, lambda c: canon(c, back))

    # identity / restrict
    if len(axes) == 1:
        compare("identity", f"along({axes[0]})", base, along(g, d, one(axes[0]), axes[0], opt), canon, canon)
    else:
        for a in axes:
            if refusal := d.ray_refusal(one(a)):
                print(json.dumps(dict(note="ray refused", ray=a, reason=str(refusal.reason)[:200])), flush=True)
                continue
            compare("restrict", a, base, along(g, d, one(a), a, opt), lambda c: at(c, one(a)), lambda c: at(c, one(a)))

    # compose
    for (a, b), (ra, rb) in itertools.product(itertools.combinations(axes, 2), ((1, 1), (1, 2), (2, 1))):
        rates = {a: Fraction(ra), b: Fraction(rb)}
        if refusal := d.ray_refusal(rates):
            print(json.dumps(dict(note="ray refused", ray=f"{a}^{ra} {b}^{rb}", reason=str(refusal.reason)[:200])), flush=True)
            continue
        compare("compose", f"{a}^{ra} {b}^{rb}", base, along(g, d, rates, "t", opt),
                lambda c: at(c, rates), lambda c: at(c, one("t")))

    # training: batch / duration factors sit on top
    trained, _ = table(g, opt, MATCHED)
    for a in axes:
        compare("training-on-top", a, trained, base, lambda c: at(c, one(a)), lambda c: at(c, one(a)))
    for a in axes if len(axes) > 1 else ():
        if d.ray_refusal(one(a)):
            continue
        t_a = along(g, d, one(a), a, opt, MATCHED)
        for e in ENGINE_AXES:
            compare("training-restrict", f"{e} under along({a})", trained, t_a, lambda c: at(c, one(e)), lambda c: at(c, one(e)))
        compare("training-restrict", f"{a} with training", trained, t_a, lambda c: at(c, one(a)), lambda c: at(c, one(a)))
    print(json.dumps(dict(done=model, mismatches=len(OUT), seconds=round(time.time() - start, 1))), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
