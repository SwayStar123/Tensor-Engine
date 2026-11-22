"""How often does ONE cell (a single-basis critical region with its union bound tree) contain the box of the dropped
groups? One-sided boxes anchored at the nominal (weakening [0, 1/2], tightening [-1/2, 0]) against two-sided ones."""
import sys, time, random, itertools
from fractions import Fraction as F
import nlp, param, data, mlp_box

H = F(1, 2)
KINDS = dict(weaken=(0, H), tighten=(-H, 0), two_sided=(-H, H))
out = open("out/basis_stats.md", "w")
def log(s=""):
    print(s, flush=True); out.write(s + "\n")


def one(prob, box, budget):
    done, opened = param.decompose(prob, box, budget=1)
    if not opened and len(done) >= 1 and all(not c.eqs or True for c, _ in done) and sum(1 for c, _ in done if not c.eqs) == 1:
        return True, 1, 0
    done, opened = param.decompose(prob, box, budget=budget)
    return False, sum(1 for c, _ in done if not c.eqs), len(opened)


log("| solve | groups | box kind | boxes | one cell suffices | median / max cells when split | boxes left open at budget 40 |")
log("|---|---|---|---:|---:|---|---:|")
prob, cap, lex = mlp_box.load()
names = "PBETUV"
rows = dict(P=[0], B=[1], E=[2], T=[3, 9, 13], U=[16], V=[19])
for kind, iv in KINDS.items():
    ok, cells, opens, n = 0, [], 0, 0
    for k in range(1, 7):
        for O in itertools.combinations(names, k):
            box = param.Box({g: rows[g] for g in O}, {g: iv for g in O})
            s, c, o = one(prob, box, 40)
            n += 1; ok += s; opens += bool(o)
            if not s:
                cells.append(c)
    cells.sort()
    log(f"| MLP-Adam solve 0 (union problem) | all 63 subsets of P, B, E, T, U, V | {kind} | {n} | {ok} | {cells[len(cells) // 2] if cells else '-'} / {cells[-1] if cells else '-'} | {opens} |")
rng = random.Random(7)
for name, k, nsample in (("MlpAdam", 0, 40), ("TransformerAdam", 0, 30), ("LlamaDense", 0, 14)):
    cap = data.load_json(name)[k]
    prob = data.problem(cap)
    x = prob.union(prob.b0)["x"]
    rule = [r for r in range(prob.stab) if cap["whys"][r].startswith("term of")]
    tight = [r for r in rule if nlp.dot(prob.A[r], x) == prob.b0[r]]
    slack = [r for r in rule if r not in tight]
    log(f"| {name} solve {k}: {len(rule)} rule rows, {len(tight)} tight at the union optimum | | | | | | |")
    for label, pool in (("one tight rule row", tight), ("one slack rule row", slack), ("three random rule rows, one group each", None)):
        for kind, iv in KINDS.items():
            ok, cells, opens, n = 0, [], 0, 0
            for _ in range(nsample if pool is not None else nsample // 2):
                if pool is None:
                    rs = rng.sample(rule, 3)
                    box = param.Box({"ABC"[i]: [r] for i, r in enumerate(rs)}, {g: iv for g in "ABC"})
                elif pool:
                    box = param.Box(dict(A=[rng.choice(pool)]), dict(A=iv))
                else:
                    continue
                s, c, o = one(prob, box, 40)
                n += 1; ok += s; opens += bool(o)
                if not s:
                    cells.append(c)
            cells.sort()
            log(f"| | {label} | {kind} | {n} | {ok} | {cells[len(cells) // 2] if cells else '-'} / {cells[-1] if cells else '-'} | {opens} |")
