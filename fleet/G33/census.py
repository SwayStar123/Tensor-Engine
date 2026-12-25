"""Census of the rule language's algebra operations per rule set and direction (F200-G33). Read-only."""
import json, sys
from collections import Counter, defaultdict
from fractions import Fraction
from tensor_engine import claims as C
from tensor_engine.rulelang import *
from tensor_engine.rulelang import walk, children
from tensor_engine.rulelang.lean import rule_sets, dispatch

DATA_VARS = {"sigma", "mu", "grown", "grad", "factor"}

def claim_coefs(name, arg):
    c = getattr(C, name)
    return [coef for term in c.terms for a, coef in term if a == arg]

class Census:
    def __init__(self):
        self.ops = Counter()
        self.nodes = Counter()
    def hit(self, k):
        self.ops[k] += 1

def data(n, bound, cen):
    """Whether n's terms can carry unknowns (inputs, changes, parameter scales, gradient, factor); records the
    non-trivial algebra operations applied to such operands."""
    t = type(n).__name__
    cen.nodes[t] += 1
    if isinstance(n, (Input, Change)):
        return True
    if isinstance(n, Var):
        return n.name in DATA_VARS
    if isinstance(n, Item):
        return n.what in ("input", "change")
    if isinstance(n, (Attr, Unit)):
        return False
    if isinstance(n, Sum):
        ds = [data(p, bound, cen) for p in n.parts]
        if any(ds):
            cen.hit("add(data)")
        if sum(ds) >= 2:
            cen.hit("add(data,data)")
        return any(ds)
    if isinstance(n, Sub):
        a, b = data(n.a, bound, cen), data(n.b, bound, cen)
        if b:
            cen.hit("sub: data subtrahend (reciprocal read)")
        elif a:
            cen.hit("sub: data - size (shift)")
        else:
            cen.hit("sub: size - size")
        return a or b
    if isinstance(n, Scale):
        d = data(n.e, bound, cen)
        c = getattr(C, n.claim)
        k = c.value(n.name) if n.term is None else c.coef(n.term, n.name)
        if d:
            cen.hit(f"smul(data) k{'<0' if k < 0 else '>=0'}")
        elif k < 0:
            cen.hit("smul(size) k<0")
        return d
    if isinstance(n, Times):
        d = data(n.e, bound, cen)
        if d:
            cen.hit("times(data) k>0")
        return d
    if isinstance(n, Cat):
        ds = [data(p, bound, cen) for p in n.parts]
        return any(ds)
    if isinstance(n, Each):
        return data(n.body, bound, cen)
    if isinstance(n, MaxOf):
        d = data(n.e, bound, cen)
        cen.hit("maxOf(data)" if d else "maxOf(size)")
        return d
    if isinstance(n, Prune):
        d = data(n.e, bound, cen)
        cen.hit("prune(data)" if d else "prune(size)")
        return d
    if isinstance(n, EffectiveCount):
        d = data(n.size, bound, cen)
        cen.hit("effectiveCount(data)" if d else "effectiveCount(size): le-read")
        return d
    if isinstance(n, Saturate):
        a, b = data(n.a, bound, cen), data(n.b, bound, cen)
        cen.hit(f"saturate(min) a={'data' if a else 'size'} cap={'data' if b else 'size'}")
        return a or b
    if isinstance(n, Else):
        a, b = data(n.a, bound, cen), data(n.b, bound, cen)
        return a or b
    if isinstance(n, Claim):
        any_d = False
        for name, e in n.args:
            d = data(e, bound, cen)
            any_d |= d
            coefs = claim_coefs(n.name, name)
            if d and any(k < 0 for k in coefs):
                cen.hit("claim: negative coef on data arg (reciprocal read)")
            if d and any(k not in (0, 1, -1) for k in coefs):
                cen.hit("claim: non-unit coef on data arg (smul)")
            if not d and any(k < 0 for k in coefs):
                cen.hit("claim: negative coef on size arg")
        if any_d:
            cen.hit("claim(data): linear form")
        if len(getattr(C, n.name).terms) > 1:
            cen.hit("claim: multi-term (list max)")
        if n.present:
            cen.hit("claim present (absence)")
        return any_d
    if isinstance(n, Term):
        d = data(n.e, bound, cen)
        cen.hit("term-index(data list)" if d else "term-index(size list)")
        return d
    if isinstance(n, If):
        cond(n.cond, bound, cen)
        a, b = data(n.then, bound, cen), data(n.orelse, bound, cen)
        return a or b
    if isinstance(n, Case):
        return any([data(e, bound, cen) for _, e in n.cases])
    if isinstance(n, Need):
        return data(n.e, bound, cen)
    if isinstance(n, Let):
        v = data(n.value, bound, cen)
        return data(n.body, {**bound, n.name: v}, cen)
    if isinstance(n, Ref):
        return bound[n.name]
    if isinstance(n, Fail):
        for _, e in n.args:
            data(e, bound, cen)
        cen.hit("fail")
        return False
    if isinstance(n, Deviation):
        data(n.otherwise, bound, cen)
        cen.hit("read: Deviation (ctx copy deviation)")
        return True
    if isinstance(n, Require):
        d = data(n.e, bound, cen)
        b = data(n.bound, bound, cen)
        cen.hit(f"effect: require_le e={'data' if d else 'size'} bound={'data' if b else 'size'}")
        return False
    if isinstance(n, Regime):
        g = data(n.gain, bound, cen)
        cen.hit(f"effect: regime{' saturating(le)' if n.saturates else ''}{' divisor' if n.divisor else ''}"
                f"{' desideratum' if n.desideratum else ''} gain={'data' if g else 'size'}")
        return False
    if isinstance(n, Emit):
        data(n.e, bound, cen)
        cen.hit("effect: emit")
        return False
    if isinstance(n, Acting):
        d = data(n.e, bound, cen)
        cen.hit("effect: acting (channel routing)")
        return d
    if isinstance(n, Do):
        data(n.effect, bound, cen)
        return data(n.then, bound, cen)
    if isinstance(n, Under):
        if n.over is not None:
            o = data(n.over, bound, cen)
            cen.hit("read: Under over=" + ("data" if o else "size (growing: !=1)"))
        else:
            cen.hit("read: Under (no over)")
        if n.init_only:
            cen.hit("read: Under init_only")
        return data(n.e, bound, cen)
    if isinstance(n, OnTestedInput):
        if n.fan_in is not None:
            f = data(n.fan_in, bound, cen)
            p = n.positions is not None and data(n.positions, bound, cen)
            cen.hit("read: OnTestedInput(fan_in=" + ("data" if f or p else "size") + ")")
        else:
            cen.hit("read: OnTestedInput(UpdateGains)")
        if n.routed is not None:
            cond(n.routed, bound, cen)
        return data(n.e, bound, cen)
    if isinstance(n, UpdateGains):
        ds = [data(x, bound, cen) for x in (n.fan_in, n.fan_out, n.positions, n.rank)]
        cen.hit("updateGains(" + ("data" if any(ds) else "size") + "): min(fi,fo)+prune" )
        return any(ds)
    if isinstance(n, SumGains):
        d = data(n.size, bound, cen)
        cen.hit("sumGains(" + ("data" if d else "size") + "): prune")
        return d
    if isinstance(n, PropagationGain):
        ds = [data(x, bound, cen) for x in (n.fan_in, n.fan_out, n.share)]
        cen.hit("propagationGain(" + ("data" if any(ds) else "size") + f") part={n.part}" + (": max" if n.part == "whole" else ""))
        return any(ds)
    raise TypeError(n)

def cond(c, bound, cen):
    cen.nodes[type(c).__name__] += 1
    if isinstance(c, Absent):
        d = data(c.e, bound, cen)
        cen.hit("cond: absent(" + ("data" if d else "size") + ")")
    elif isinstance(c, Le):
        a, b = data(c.a, bound, cen), data(c.b, bound, cen)
        cen.hit("cond: le(" + ("data" if a else "size") + "," + ("data" if b else "size") + ")")
    elif isinstance(c, Flag):
        if c.name == "factor_unknown":
            cen.hit("cond: flag factor_unknown (instance test)")
    elif isinstance(c, (DeviatingAlong, OnCopies, FixedSums)):
        cen.hit("cond: " + type(c).__name__)
    elif isinstance(c, StrIn):
        pass
    elif isinstance(c, Not):
        cond(c.c, bound, cen)
    elif isinstance(c, (And, Or)):
        cond(c.a, bound, cen)
        cond(c.b, bound, cen)
    else:
        raise TypeError(c)

out = {}
for rs in rule_sets():
    for direction, roots in rs.roots():
        cen = Census()
        ds = []
        for r in roots:
            if isinstance(r, Each) and direction == "backward":
                ds.append(data(r.body, {}, cen))
            else:
                ds.append(data(r, {}, cen))
        if direction == "backward" and roots:
            cen.hit("root: max of terms (backward)")
        if direction == "param_activation" and roots:
            cen.hit("root: one term (param_activation)")
        out[rs.name, direction] = cen
kinds = defaultdict(list)
for d, table in dispatch().items():
    for kind, rs in table.items():
        if d == "forward":
            kinds[rs.name].append(kind)
json.dump({"kinds": kinds, "ops": {f"{n}|{d}": dict(c.ops) for (n, d), c in out.items()},
           "nodes": {f"{n}|{d}": dict(c.nodes) for (n, d), c in out.items()}}, open(sys.argv[1], "w"), indent=1)
allops = Counter()
users = defaultdict(set)
for (n, d), c in out.items():
    for k, v in c.ops.items():
        allops[k] += v
        users[k].add(f"{n}.{d[0]}")
for k, v in sorted(allops.items()):
    print(f"{v:5d}  {k}  [{len({u.split('.')[0] for u in users[k]})} rule sets]")
