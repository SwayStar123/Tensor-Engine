"""Item 5: Llama P proxy (d512 L8, release vocab): Traced.param_groups and init std per parameter under
MultiplierFree (gauge mup) vs UnitInit (gauge unit), as arms.build constructs them. Diff."""
import json
import torch
from common import release_cfg, timed
from experiments.release import arms

# The release-shape trace (seq 1024, trace batch 8) exceeds this 15 GB box: trace at the release vocab 50304 but seq 128 and
# trace batch 1 (rules come from the scaling axes; batch x positions only sets crossover counts), then build, initialise and
# group the P-proxy model (d512 L8 vocab 50304) with them.
arms.TRACE_BATCH = 1
_key = arms._engine_key
arms._engine_key = lambda cfg: (lambda k: (k[0], k[1], k[2], 128, *k[4:]))(_key(cfg))

res = {}
models = {}
for gauge in ("mup", "unit"):
    import os
    cfg = release_cfg("llama", gauge=gauge, width=int(os.environ.get("WIDTH", 512)), depth=int(os.environ.get("DEPTH", 8)))
    arms._cached_engine.cache_clear()
    with timed() as t:
        model, groups, info = arms.build(cfg)
    print(f"{gauge}: build {t.seconds:.1f}s; target scale {arms.target_scale(cfg)}; trace bases {info['traced'].bases}; reference {cfg.reference}")
    rules = info["rules"]
    effective = {}
    for name, p in model.named_parameters():
        if ".parametrizations." in name:
            path, rest = name.split(".parametrizations.")
            attr = rest.split(".")[0]
            eff = getattr(model.get_submodule(path), attr)
            key = f"{path}.{attr}"
        else:
            eff, key = p, name
        effective[key] = float(eff.detach().double().std()) if eff.numel() > 1 else float(eff.detach())
    clean = lambda n: (n.split(".parametrizations.")[0] + "." + n.split(".parametrizations.")[1].split(".")[0]) if ".parametrizations." in n else n
    raw = {clean(n): (float(p.detach().double().std()) if p.numel() > 1 else float(p.detach())) for n, p in model.named_parameters()}
    res[gauge] = {
        "groups": {g["name"]: {k: (list(v) if isinstance(v, tuple) else v) for k, v in g.items() if k not in ("params",)} for g in info["groups"]},
        "raw_std": raw, "effective_std": effective,
        "rules": {n: {f: str(getattr(r, f)) for f in ("init_std", "multiplier", "lr", "eps", "weight_decay")} for n, r in rules.items()},
    }
    models[gauge] = {clean(n): p.detach().clone() for n, p in model.named_parameters()}
    del model
json.dump(res, open(f"out/p5_protocol_w{os.environ.get('WIDTH', 512)}_L{os.environ.get('DEPTH', 8)}.json", "w"), indent=1)

a, b = res["mup"], res["unit"]
print("\n== param_groups diff (mup vs unit) ==")
nd = 0
for n in a["groups"]:
    if a["groups"][n] != b["groups"].get(n):
        nd += 1
        print("DIFF", n, {k: (a["groups"][n].get(k), b["groups"].get(n, {}).get(k)) for k in set(a["groups"][n]) | set(b["groups"].get(n, {})) if a["groups"][n].get(k) != b["groups"].get(n, {}).get(k)})
print(f"groups differing: {nd} of {len(a['groups'])}")
print("\n== std per parameter ==")
print(f"{'param':44s} {'raw mup':>12s} {'raw unit':>12s} {'eff mup':>12s} {'eff unit':>12s}")
for n in a["raw_std"]:
    ek = n
    print(f"{n:44s} {a['raw_std'][n]:12.6g} {b['raw_std'][n]:12.6g} {a['effective_std'].get(ek, float('nan')):12.6g} {b['effective_std'].get(ek, float('nan')):12.6g}")
print("\n== weights bitwise equal? ==")
eq = {n: bool(torch.equal(models["mup"][n], models["unit"][n])) for n in models["mup"]}
print({n: v for n, v in eq.items() if not v} or "all parameters bitwise identical")
print("max abs diff of raw weights:", max(float((models["mup"][n] - models["unit"][n]).abs().max()) for n in eq))
print("\n== rules diff (mup vs unit) ==")
for n in a["rules"]:
    if a["rules"][n] != b["rules"][n]:
        print("DIFF", n, {f: (a["rules"][n][f], b["rules"][n][f]) for f in a["rules"][n] if a["rules"][n][f] != b["rules"][n][f]})
