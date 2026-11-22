"""Other captured solves: random RHS boxes on rule rows ('term of ...'), all subsets O, every test, against the oracle."""
import sys, time, random, json
from fractions import Fraction as F
import nlp, param, data, differential as D

out = open("out/others.md", "a")
def log(s=""):
    print(s, flush=True); out.write(s + "\n"); out.flush()

H = F(1, 2)
INTERVALS = [(0, H), (-H, H), (-H, 0), (-1, H)]


def random_box(prob, cap, x, rng, groups=4):
    """Two groups of rule rows tight at the nominal point, two of any rule rows; 1-3 rows each; a random interval."""
    rule = [r for r in range(prob.stab) if cap["whys"][r].startswith("term of")]
    tight = [r for r in rule if nlp.dot(prob.A[r], x) == prob.b0[r]]
    names = "ABCDEFGH"[:groups]
    rows, used = {}, set()
    for i, g in enumerate(names):
        pool = [r for r in (tight if i < groups // 2 and tight else rule) if r not in used]
        rows[g] = rng.sample(pool, min(len(pool), rng.randint(1, 3)))
        used |= set(rows[g])
    return param.Box(rows, {g: rng.choice(INTERVALS) for g in names})


def main(name, k, seeds, budget, tests):
    cap = data.load_json(name)[k]
    prob = data.problem(cap)
    lex = [dict(target=0, proof=eval(l["proof"], {"Fraction": F})) for l in cap["lex"]]
    t = time.time()
    res0 = prob.union(prob.b0)
    fields = {**param.lp_fields(prob), **param.unit_fields(prob)}
    comp = param.components(prob)
    log(f"\n## {name} solve {k} (axis {cap['axis'][:40]}): {prob.n} variables, {prob.m} common rows ({prob.stab} engine rows), "
        f"{len(prob.disj)} disjunctions (arms {sum(len(a) for a in prob.disj)}), {len(prob.order)} stages, {len(cap['pins'])} pins, "
        f"enforced={cap['enforced']}; {len(fields)} fields; {len(set(comp[t_] for t_ in prob.order))} components among the stages; "
        f"nominal cold solve {time.time() - t:.2f}s\n")
    tests = [n for n in tests if lex or n not in ("cert_corner", "cert_const", "dual_only")]
    total = {}
    for seed in seeds:
        rng = random.Random(1000 * k + seed)
        box = random_box(prob, cap, res0["x"], rng)
        desc = "; ".join(f"{g}: rows {box.groups[g]} in [{box.bounds[g][0]}, {box.bounds[g][1]}]" for g in box.names)
        t = time.time()
        res = D.differential(prob, box, fields, lex, cap["point"], steps=2, budget=budget, tests=tests, log=lambda s: None, oracle_budget=4 * budget)
        full = res["cells"][tuple(box.names)]
        modes = sorted({m for m, _ in res["table"].values()})
        moving = sorted(f for f in fields if f not in res["truth"][tuple(box.names)])
        log(f"- seed {seed}: {desc}. Grid {len(res['table'])} points, modes {modes}; full box {full[0]} cells / {full[1]} open / {full[2]} pieces; "
            f"{len(moving)} of {len(fields)} fields move on the full box; oracle notes: {res['disagree'] or 'none'}; {time.time() - t:.1f}s")
        sub = len(res["subsets"])
        for n in tests:
            v = sum(len(res["rows"][(n, O)] - res["truth"][O]) for O in res["subsets"])
            cert = sum(len(res["rows"][(n, O)] & res["truth"][O]) for O in res["subsets"])
            inv = sum(len(res["truth"][O]) for O in res["subsets"])
            tt = total.setdefault(n, dict(viol=0, cert=0, inv=0, lp=0, theta_lp=0, cells=0, sec=0.0, calls=0, ex=[]))
            tt["viol"] += v; tt["cert"] += cert; tt["inv"] += inv; tt["calls"] += sub
            for key in ("lp", "theta_lp", "cells", "sec"):
                tt[key] += res["cost"][n][key]
            if v:
                tt["ex"] += [(seed, "".join(O), f) for O in res["subsets"] for f in sorted(res["rows"][(n, O)] - res["truth"][O])][:3]
    log("\n| test | violations | certified / invariant pairs | missed | exact LPs per call | theta-LPs per call | cells per call | s per call |")
    log("|---|---:|---:|---:|---:|---:|---:|---:|")
    for n in tests:
        tt = total[n]
        log(f"| {D.LABEL[n]} | {tt['viol'] or 'none'} | {tt['cert']} / {tt['inv']} | {tt['inv'] - tt['cert']} | {tt['lp'] / tt['calls']:.1f} | "
            f"{tt['theta_lp'] / tt['calls']:.1f} | {tt['cells'] / tt['calls']:.1f} | {tt['sec'] / tt['calls']:.3f} |")
        if tt["ex"]:
            log(f"  - violations e.g. {tt['ex'][:4]}")
    json.dump({n: {k_: v for k_, v in tt.items() if k_ != "ex"} for n, tt in total.items()}, open(f"out/others_{name}_{k}.json", "w"))


if __name__ == "__main__":
    name, k, nseeds, budget = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    main(name, k, range(nseeds), budget, ["corner", "cert_corner", "basis", "split", "component", "dual_only"])
