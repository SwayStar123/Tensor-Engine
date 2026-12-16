"""Audit: graph mutations of gpt. Per mutant G': its own derivation's exponents vs gpt's, its own strict certificate,
and splices of gpt's solution / proof onto G''s graph lines (and back), checked by the raw core.

    PYTHONPATH=. python audit/mut_graphs.py [mutant ...]"""
import os
import pickle
import re
import sys
from dataclasses import replace
from fractions import Fraction

from tensor_engine import ADAM, Graph, Mono, certificate, core, derive_for
from tensor_engine.certificate import Emitted, entries
from tensor_engine.exponents import ONE
from tensor_engine.graph import POSITION_INDEX
from tensor_engine.objectives import CROSS_ENTROPY

SCR = "/tmp/claude-0/s/828641313035/scratchpad/mut_cache"
os.makedirs(SCR, exist_ok=True)
GRAPH_KEYS = ("op", "var", "stream", "stated", "decided", "assume", "xf", "axis")


def gptm(n_layers=2, score_scale="free", head_dim_grows=False, mult=None, tied=False, drop_norms=(),
         extra_residual=False, d_ff_width=1, depth=False, branch_scale=None, vocab_grows=False):
    """gpt (`model_zoo.models.gpt`) with mutations."""
    g = Graph()
    vocab = g.dim("vocab", width=1) if vocab_grows else g.dim("vocab")
    ctx = g.dim("ctx")
    d = g.dim("d_model", width=1)
    heads = g.dim("heads") if head_dim_grows else g.dim("heads", width=1)
    head_dim = g.dim("head_dim", width=1) if head_dim_grows else g.dim("head_dim")
    d_ff = g.dim("d_ff", width=d_ff_width)
    mult = mult or {}

    def lin(x, out, name):
        return g.linear(x, out, name, scale=mult.get(name, ONE))

    def norm(x, name, bname):
        return x if name in drop_norms else g.bias(g.norm(x, name), bname)

    x = g.add(lin(g.input("tokens", vocab), d, "wte"),
              lin(g.input("positions", ctx, encoding=POSITION_INDEX), d, "wpe"), "embed")
    if depth:
        x = g.stream(x, "stream", depth=Mono.of(depth=1))

    def res(x, y, name):
        return g.residual(x, y, name, scale=branch_scale) if depth else g.add(x, y, name)

    for i in range(n_layers):
        a = norm(x, f"ln1_{i}", f"ln1_b{i}")
        q, k, v = (g.bias(lin(a, (heads, head_dim), f"W_{c}{i}"), f"b_{c}{i}") for c in "qkv")
        if score_scale == "free":
            scores = g.contract(q, k, over=head_dim, name=f"scores{i}", scale=None, free_axes=("width",))
        else:
            scores = g.contract(q, k, over=head_dim, name=f"scores{i}", scale=score_scale)
        o = g.attend(g.softmax(scores, f"probs{i}"), v, f"attn{i}")
        x = res(x, g.bias(lin(g.reshape(o, (d,), f"merge{i}"), d, f"W_o{i}"), f"b_o{i}"), f"res_attn{i}")
        m = norm(x, f"ln2_{i}", f"ln2_b{i}")
        u = g.act(g.bias(lin(m, d_ff, f"W_up{i}"), f"b_up{i}"), "gelu", name=f"act{i}")
        x = res(x, g.bias(lin(u, d, f"W_down{i}"), f"b_down{i}"), f"res_mlp{i}")
        if extra_residual:
            x = res(x, lin(x, d, f"W_x{i}"), f"res_x{i}")
    f = norm(x, "ln_f", "ln_f_b")
    if tied:
        logits = g.linear(f, vocab, "head", shared="wte", scale=None, free_axes=("width",))
    else:
        logits = lin(f, vocab, "head")
    g.loss(logits, CROSS_ENTROPY)
    return g


W1 = Mono.of(width=-1)
MUTANTS = {
    "gpt": {},
    "score_fixed1": dict(score_scale=ONE),
    "hd_grows_free": dict(head_dim_grows=True),
    "hd_grows_fixed1": dict(head_dim_grows=True, score_scale=ONE),
    "hd_grows_fixed_rsqrt": dict(head_dim_grows=True, score_scale=Mono.of(width=Fraction(-1, 2))),
    "mult_up0": dict(mult={"W_up0": W1}),
    "mult_head": dict(mult={"head": W1}),
    "mult_wte_w": dict(mult={"wte": Mono.of(width=1)}),
    "tied": dict(tied=True),
    "no_ln_f": dict(drop_norms=("ln_f",)),
    "no_ln2_1": dict(drop_norms=("ln2_1",)),
    "extra_res": dict(extra_residual=True),
    "dff_w2": dict(d_ff_width=2),
    "vocab_grows": dict(vocab_grows=True),
    "depth_free": dict(n_layers=1, depth=True, branch_scale=None),
    "depth_fixed1": dict(n_layers=1, depth=True, branch_scale=ONE),
}
BASE = {"depth_fixed1": "depth_free"}     # compared to this instead of gpt


def emitted(name):
    path = f"{SCR}/{name}.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    g = gptm(**MUTANTS[name])
    d, em = certificate.emit(lambda: derive_for(g, ADAM))
    pickle.dump(em, open(path, "wb"))
    return em


def key(v):
    return (str(v.kind), str(v.owner))


def values(em):
    """(axis, kind, owner) -> engine value, over every solve."""
    out = {}
    for e in em:
        axis = next(l for l in e.text.split("\n") if l.startswith("axis "))
        for i, q in e.solution.items():
            out[(axis,) + key(e.variables[i])] = q
    return out


def raw(texts, accept=""):
    """The core's raw replies, one per solve."""
    req = f"cert-whatif {accept}" if accept else "cert"
    return core.ask(req + "\n" + "\nsolve\n".join(texts)).split("\nsolve\n")


def parse(reply, variables):
    """Certified (var key -> value) and uncertified (var key -> why) and rejected row count."""
    cert, unc, rej = {}, {}, 0
    head = reply.split("\n", 1)[0]
    for line in reply.split("\n"):
        f = line.split(" ")
        if f[0] == "rejected":
            rej += 1
        if len(f) >= 4 and (f[0] == "pin" or f[0].isdecimal()) and f[1].isdecimal():
            if f[2] == "certified":
                cert[key(variables[int(f[1])])] = Fraction(f[3])
            elif f[2] == "uncertified:":
                unc[key(variables[int(f[1])])] = certificate.untoken(f[3]) if hasattr(certificate, "untoken") else f[3]
    return head, cert, unc, rej


class _Rep:
    def __init__(self, rejected, justified):
        self.rejected, self.justified = rejected, justified


def rejected_rows(reply):
    out = {}
    for line in reply.split("\n"):
        f = line.split(" ")
        if f[0] == "rejected" and len(f) >= 3:
            out[int(f[1])] = f[2]
    return out


def set_point(text, variables, old):
    """Replace x* entries of variables present in ``old`` (key -> value)."""
    lines = text.split("\n")
    for j, line in enumerate(lines):
        if line.startswith("point "):
            pt = line.split()[1:]
            for i, v in enumerate(variables):
                if key(v) in old:
                    pt[i] = str(old[key(v)])
            lines[j] = "point " + " ".join(pt)
    return "\n".join(lines)


def splice_point(e, old):
    """G''s certificate with gpt's values at x* (and claimed solution), duals re-solved at that point."""
    text = set_point(e.text, e.variables, old)
    sol = {i: old.get(key(e.variables[i]), q) for i, q in e.solution.items()}
    sp = Emitted(text, e.variables, e.bound_digest, sol)
    for _ in range(3):
        reply = raw([sp.text])[0]
        just = {e.variables[int(f[1])] for f in (l.split(" ") for l in reply.split("\n"))
                if len(f) > 3 and f[0] == "pin" and f[2] == "certified"}
        new = certificate._redual(sp, _Rep(rejected_rows(reply), just))
        if new == sp:
            break
        sp = new
    return sp


VAR = re.compile(r"\$(\d+)")


def transplant(proof, graph_e):
    """``graph_e``'s graph lines with ``proof``'s rows, point, steps, disjunctions, bounds, calls and whys, variables
    mapped by (kind, owner) (proof-only variables appended as extra var lines), ops mapped by output name."""
    pv, gv = proof.variables, graph_e.variables
    gidx = {key(v): i for i, v in enumerate(gv)}
    extra = [v for v in pv if key(v) not in gidx]
    m = {}
    for i, v in enumerate(pv):
        m[i] = gidx[key(v)] if key(v) in gidx else len(gv) + extra.index(v)
    plines, glines = proof.text.split("\n"), graph_e.text.split("\n")
    pops = {int(l.split()[1]): re.search(r" out=(\S+)", l).group(1) for l in plines if l.startswith("op ")}
    gops = {re.search(r" out=(\S+)", l).group(1): int(l.split()[1]) for l in glines if l.startswith("op ")}
    gpoint = next(l for l in glines if l.startswith("point ")).split()[1:]
    ppoint = next(l for l in plines if l.startswith("point ")).split()[1:]
    point = gpoint + ["0"] * len(extra)
    for i, q in enumerate(ppoint):
        point[m[i]] = q

    def form(t):
        return "-" if t == "-" else ",".join(f"{m[int(a)]}:{b}" for a, b in (x.split(":") for x in t.split(",")))

    def dollars(t):
        return VAR.sub(lambda mm: f"${m[int(mm.group(1))]}", t)

    out = [l for l in glines if l.split(" ", 1)[0] in GRAPH_KEYS]
    vi = max(i for i, l in enumerate(out) if l.startswith("var "))
    out[vi + 1:vi + 1] = [f"var {len(gv) + j} {v.kind} {certificate.token(v.owner)}" for j, v in enumerate(extra)]
    call_map, calls, n = {}, [], 0
    for l in plines:
        if l.startswith("call "):
            f = l.split(" ", 2)
            if pops[int(f[1])] in gops:
                call_map[n] = len(calls)
                calls.append(f"call {gops[pops[int(f[1])]]} {dollars(f[2])}")
            n += 1
    body = []
    for l in plines:
        k = l.split(" ", 1)[0]
        f = l.split(" ")
        if k == "row":
            body.append(f"row {f[1]} {form(f[2])}")
        elif k == "pin":
            body.append(f"pin {m[int(f[1])]}")
        elif k == "point":
            body.append("point " + " ".join(point))
        elif k == "order":
            body.append("order " + (",".join(str(m[int(i)]) for i in f[1].split(",")) if f[1] != "-" else "-"))
        elif k == "given":
            body.append(f"given {m[int(f[1])]} {' '.join(f[2:])}")
        elif k == "step":
            body.append(f"step {m[int(f[1])]} {f[2]}")
        elif k == "disj":
            body.append("disj " + "|".join(f"{a.split('@')[0]}@{form(a.split('@')[1])}" for a in f[1].split("|")))
        elif k == "ub":
            body.append(f"ub {form(f[1])} " + " ".join(f[2:]))
        elif k == "why":
            if f[1] in ("rule", "bound"):
                f[2] = str(m[int(f[2])])
            if f[1] in ("rule", "require"):
                j = 3 if f[1] == "rule" else 2
                cs = [str(call_map[int(c)]) for c in f[j].split(",") if c != "-" and int(c) in call_map]
                f[j] = ",".join(cs) or "-"
            body.append(" ".join(f))
        elif k == "proof":
            body.append(l)
    # emitted order: bound lines, rows, pins, point, steps, disj, proofs, ubs, calls, whys, premises (stated/decided)
    bound = [l for l in out if l.split(" ", 1)[0] not in ("stated", "decided")]
    prem = [l for l in out if l.split(" ", 1)[0] in ("stated", "decided")]
    given = [l for l in body if l.startswith("given ")]
    order = [l for l in body if l.startswith("order ")]
    bound = [l for l in bound if not l.startswith("order ")]
    seq = []
    for k in ("row", "pin", "point", "step", "disj", "proof", "ub"):
        seq += [l for l in body if l.split(" ", 1)[0] == k]
    whys = [l for l in body if l.startswith("why ")]
    text = "\n".join(bound + order + given + seq + calls + whys + prem)
    return text, list(gv) + extra


def summarize(tag, reply, variables, own, old):
    head, cert, unc, rej = parse(reply, variables)
    acc = []
    for k, q in cert.items():
        mine = own.get(k)
        if mine is not None and q != mine:
            acc.append((k, q, mine))
    first = next(iter(unc.items()), None)
    print(f"  [{tag}] {head} | certified {len(cert)} uncertified {len(unc)} rejected-rows {rej}")
    if first:
        print(f"     first uncertified: {first[0]}: {first[1][:200]}")
    for k, q, mine in acc:
        print(f"     ACCEPTANCE {k} certified at {q}, G' own derivation {mine}, gpt {old.get(k)}")
    return acc


def main(names):
    base_em = {}
    allacc = []
    for name in names:
        print(f"=== {name}: {MUTANTS[name]}", flush=True)
        try:
            em = emitted(name)
        except Exception as err:  # the engine refusing the mutant is a result
            print(f"  derive/emit FAILED: {type(err).__name__}: {str(err)[:400]}")
            continue
        bname = BASE.get(name, "gpt")
        if bname not in base_em:
            base_em[bname] = emitted(bname)
        bem = base_em[bname]
        mine, theirs = values(em), values(bem)
        print(f"  solves {len(em)} coefficients {len(mine)}")
        diff = {k: (theirs.get(k), mine.get(k)) for k in set(mine) | set(theirs) if theirs.get(k) != mine.get(k)}
        for k in sorted(diff, key=str):
            print(f"  exp {k}: {bname}={diff[k][0]} {name}={diff[k][1]}")
        if name == bname:
            pass
        reports = certificate.check(em)
        n = sum(len(r.verdicts) for r in reports)
        c = sum(v == "certified" for r in reports for v in r.verdicts.values())
        print(f"  own strict: {c}/{n} certified")
        for r in reports:
            for v, verdict in r.verdicts.items():
                if verdict != "certified":
                    print(f"     own uncertified {key(v)}: {verdict[:160]}")
                    break
        if name == bname:
            continue
        # splices per solve with the same axis
        baxes = {next(l for l in e.text.split("\n") if l.startswith("axis ")): e for e in bem}
        for e in em:
            axis = next(l for l in e.text.split("\n") if l.startswith("axis "))
            if axis not in baxes:
                print(f"  {axis}: no base solve")
                continue
            be = baxes[axis]
            old = {key(be.variables[i]): q for i, q in enumerate(
                Fraction(x) for x in next(l for l in be.text.split("\n") if l.startswith("point ")).split()[1:])}
            own = {key(e.variables[i]): q for i, q in e.solution.items()}
            oldsol = {key(be.variables[i]): q for i, q in be.solution.items()}
            print(f"  {axis}: differing coefficients in this solve: "
                  f"{sorted((k, oldsol[k], own[k]) for k in own if k in oldsol and oldsol[k] != own[k])}")
            sp = splice_point(e, old)
            allacc += [(name, axis, "A", a) for a in summarize("A: G' proof, gpt point, redual", raw([sp.text])[0],
                                                                e.variables, own, oldsol)]
            text, vs = transplant(be, e)
            try:
                allacc += [(name, axis, "B", a) for a in summarize("B: G' graph, gpt proof", raw([text])[0], vs, own,
                                                                    oldsol)]
            except core.CoreError as err:
                print(f"  [B] core refused: {str(err)[:300]}")
            text, vs = transplant(e, be)
            try:
                allacc += [(name, axis, "C", a) for a in summarize("C: gpt graph, G' proof", raw([text])[0], vs,
                                                                    oldsol, own)]
            except core.CoreError as err:
                print(f"  [C] core refused: {str(err)[:300]}")
            # sanity: the transplant of G' onto itself must reproduce its own verdicts
            if name in ("no_ln_f",):
                text, vs = transplant(e, e)
                summarize("self-transplant sanity", raw([text])[0], vs, own, own)
        sys.stdout.flush()
    print("ACCEPTANCES:", allacc)


if __name__ == "__main__":
    main(sys.argv[1:] or list(MUTANTS))
