"""Part 2: remaining zoo models, important optimizer subset, batch 2 x seq 4 (uses > 1) uniform + skewed."""
import sys, json
sys.path.insert(0, "/home/user/Tensor-Engine/breakit297")
import regress_sweep as r
M, O = r.models(), r.optimizers()
done = {"mlp", "mlp_with_positions", "transformer", "deep_transformer"}
names = ["sgd", "adam", "lion", "adam_mini", "muon", "shampoo", "soap", "dual", "adafactor", "normuon", "adamuon", "lamb", "lars",
         "exec:mars_muon", "exec:balanced", "exec:muon_rows_moment_rms", "exec:adam_factored_clipped", "hyperp", "ngpt",
         "synthesis", "moonlight", "block_unit_rms", "deepseek_v41", "ademamix", "mars_shampoo"]
res = {}
for m, g in reversed(list(M.items())):
    if m in done: continue
    if isinstance(g, Exception): res[f"{m}|*"] = dict(ok=False, err="BUILD", msg=str(g)[:200]); continue
    for o in names:
        for bs, dn in (((2, 4), "uniform"), ((2, 4), "skewed")):
            res[f"{m}|{o}|b{bs[0]}s{bs[1]}|{dn}"] = r.run(m, g, o, O[o], bs, dn)
    print(m, "done", file=sys.stderr, flush=True)
    json.dump(res, open(sys.argv[1], "w"))
