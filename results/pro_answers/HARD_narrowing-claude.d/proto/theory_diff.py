"""Differential of the theory agent's own implementation of its final algorithm (nar/theory/staged.py: AW = affine
witness, L = lifted test; first five stages) against this prototype's oracle, on the MLP-Adam six-group box, all 64 O."""
import sys, os, itertools, time
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "theory"))
import mlp as tmlp, staged
import nlp, param, mlp_box, oracle, differential as D

prob, cap, lex = mlp_box.load()
box = mlp_box.box()
K = 5
fields = {prob.names[t]: {k: Fr(1)} for k, t in enumerate(prob.order[:K])}
nominal = prob.engine(prob.b0)
table = oracle.grid(prob, box, 4)
bad = oracle.moved(table, box, fields, nominal)
shifts = {g: {r: Fr(1) for r in rs} for g, (rs, lo, hi) in tmlp.BOX.items()}
G = list(tmlp.BOX)
out = open(os.path.join(HERE, "out", "theory_diff.md"), "w")
def log(s=""):
    print(s, flush=True); out.write(s + "\n")
rows = {}
truth = {}
t0 = time.time()
for r in range(len(G) + 1):
    for O in itertools.combinations(G, r):
        truth[O] = D.exact_oracle(prob, box, O, fields, nominal, bad)[0]
        b = {g: (tmlp.BOX[g][1], tmlp.BOX[g][2]) for g in O}
        for lift in (False, True):
            res = staged.staged(tmlp.COMMON, tmlp.N, tmlp.ORDER, tmlp.DISJ, shifts, b, K, lift)
            cert = set()
            for k, name in enumerate(fields):
                if k < len(res) and all(o is not None for o in res[:k + 1]) and res[k][0] == "affine" \
                        and not res[k][1][1] and res[k][1][0] == nominal[1][k]:
                    cert.add(name)
            rows[(lift, O)] = cert
log(f"theory implementation run on 64 subsets x 2 tests: {time.time() - t0:.0f}s (includes this prototype's oracle)\n")
log("| theory test | certified but moving (violations) | certified / invariant pairs | missed |")
log("|---|---:|---:|---:|")
total = sum(len(v) for v in truth.values())
for lift, label in ((False, "AW (affine witness, single piece)"), (True, "L (lifted)")):
    viol = [(O, f) for O in truth for f in sorted(rows[(lift, O)] - truth[O])]
    cert = sum(len(rows[(lift, O)] & truth[O]) for O in truth)
    log(f"| {label} | {len(viol) or 'none'} {viol[:4] if viol else ''} | {cert} / {total} | {total - cert} |")
log("\nInclusion-minimal supports:\n")
log("| field | ORACLE | AW | L |")
log("|---|---|---|---|")
def sup(cert_of, f):
    ok = [frozenset(G) - frozenset(O) for O in truth if f in cert_of(O)]
    return ", ".join(sorted("".join(g for g in G if g in R) or "{}" for R in ok if not any(S < R for S in ok))) or "-"
for f in fields:
    log(f"| {f} | {sup(lambda O: truth[O], f)} | {sup(lambda O: rows[(False, O)], f)} | {sup(lambda O: rows[(True, O)], f)} |")
miss = [("".join(O), f) for O in truth for f in sorted(truth[O] - rows[(True, O)])]
log(f"\nL misses {len(miss)} invariant pairs, e.g. {miss[:8]}")
