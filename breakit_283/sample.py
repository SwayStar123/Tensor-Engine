import sys, json, random
sys.path.insert(0, "/home/user/pr283")
from dataclasses import replace
from tensor_engine import derive_for, parameterize
from tensor_engine.exponents import mono_min
from tensor_engine.onset import orders
from tensor_engine import solve, parts
from tensor_engine.errors import DerivationError
from tests.derivation_grid import derivation_cases
changed = json.load(open("/tmp/claude-0/s/changed.json"))
pairs = sorted({(k.split("|")[0], k.split("|")[2]) for k in changed})
print("distinct (section,param) changed:", len(pairs))
random.seed(283)
sample = random.sample(pairs, 40)
cases = {label: (make, opt, a) for label, make, opt, a, _ in derivation_cases()}
cache = {}
ok = bad = 0
for sec, name in sorted(sample):
    make, opt, a = cases[sec]
    if sec not in cache:
        g = make(); d = derive_for(g, opt, a)
        other = solve._other_scale(d)
        try: sa = derive_for(make(), opt, replace(a, gradient_scale=other))
        except DerivationError as e: sa = e
        cache[sec] = (d, sa, solve._at_other_scale(d), orders(d, opt, damping=False))
    d, sa, ra, run = cache[sec]
    if name not in d.params:
        name = next(p for p in d.params if p.startswith(name.rstrip('*')))
    r = d.params[name]
    reads = {"train": r.grad, "other_resolved": ra.params[name].grad if not isinstance(ra, DerivationError) else "ERR",
             "other_standalone": sa.params[name].grad if not isinstance(sa, DerivationError) and name in sa.params else "ERR"}
    steps = [s[name] for s in (*run.grad, *run.lower.grad) if s[name] is not None]
    per_entry = opt.transform_for(r.param, r.geometry).row_blocks not in solve.WHOLE_MATRIX_EPS
    mine = mono_min([reads["train"], reads["other_standalone"], *steps]) if reads["other_standalone"] != "ERR" else None
    used = mono_min([reads["train"], reads["other_resolved"], *steps])
    match = (mine == r.eps_gradient)
    ok += match; bad += not match
    print(f"{'OK ' if match else 'DIFF'} {sec:38} {name:10} eps_g={r.eps_gradient}  train={reads['train']} other_res={reads['other_resolved']} other_sa={reads['other_standalone']} min_steps={mono_min(steps)} per_entry={per_entry} used_min={used}")
print("match", ok, "diff", bad)
