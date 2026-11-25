"""The engine's LimitModel init forward (present-ids branch): the readout input's particle Gram (coef 0), saved.
    python engine_gram.py gdn|kda V B P seed0 seeds idseed [decay]"""
import resource, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "engine"))
import cloudpickle, torch
from tensor_engine import ADAM
from tensor_engine.tp.program import LimitModel
torch.set_num_threads(2)
import os
FLUCT = os.environ.get("FLUCT", "1") == "1"
variant, V, B, P, s0, S, idseed = sys.argv[1], *map(int, sys.argv[2:8])
o = cloudpickle.load(open(Path(__file__).resolve().parent / f"model_{variant}.pkl", "rb"))
gen = torch.Generator().manual_seed(idseed)
ids = torch.randint(0, 50304, (B, P), generator=gen)
ids[0, 17 if P > 17 else P - 1] = ids[0, 9 if P > 17 else P // 2]          # a within-sequence repeat (check_proxy.py ids)
if B > 1:
    ids[1, 5] = ids[0, 5]
    ids[B - 1, 20] = ids[0, 3]
mb = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
grams, extra = [], {}
start = time.time()
BUDGET = float(os.environ.get("BUDGET", "1e9"))
for seed in range(s0, s0 + S):
    if time.time() - start > BUDGET:
        break
    t = time.time()
    lim = LimitModel(o["graph"], o["derivation"], o["rules"], ADAM, o["base"], o["base_depth"], o["ratios"],
                     base_lr=1.0, base_eps=o["eps"], betas=o["betas"], virtual=V, seed=seed, base_init=o["base_init"],
                     present_ids=torch.unique(ids), fluctuations=FLUCT)
    out = next(op for op in lim.graph.ops if op.param is not None and op.param.name == "out.weight")
    key = lim._key(out.inputs[0], lim._final_layer(out.output), None)
    keep = {key}
    if len(sys.argv) > 8 and seed == s0:      # also keep the decay-logit inputs (KDA: f_up output) of every block
        dk = {}
        for op in lim.graph.ops:
            if op.param is not None and op.param.name.endswith(("f_up.weight", "f_down.weight", "a_proj.weight")):
                k = lim._key(op.output, lim._final_layer(op.output), lim.in_block.get(op))
                dk[op.param.name] = k
        keep |= set(dk.values())
    orig = lim._schedule
    def cut(orig=orig, out=out):
        sched = orig()
        return sched[:next(i for i, x in enumerate(sched) if x[0] is out)]     # stop before the readout matmul
    lim._schedule = cut
    run0, t0 = lim._run, time.time()
    def run(op, values, layer, block, run0=run0, t0=t0):
        r = run0(op, values, layer, block)
        if op.param is not None and op.param.name.endswith(("wo.weight", "w2.weight")):
            print(f"    {op.param.name} done at {time.time() - t0:.0f}s, maxrss {mb():.0f} MB", flush=True)
        return r
    lim._run = run
    lim.tape.recording = False
    vals = lim.forward(ids, keep=keep)
    x = vals[key].value.coef(0)
    if len(sys.argv) > 8 and seed == s0:
        for name, k in dk.items():
            if k not in vals:
                extra.setdefault(name, []).append(("missing key", k))
                continue
            ser = vals[k].value
            c0 = ser.coef(0)
            terms = {str(e): (tuple(t.coef.shape), float(t.coef.pow(2).mean())) if hasattr(t, "coef") else str(t)[:80]
                     for e, t in getattr(ser, "terms", {}).items()}
            extra.setdefault(name, []).append(("coef0", None if c0 is None else (tuple(c0.shape), float(c0.pow(2).mean())),
                                               "terms {exp: (shape, mean sq)}", terms))
    x = x.reshape(B * P, -1)
    grams.append(x @ x.T / x.shape[1])
    print(f"V={V} seed {seed}: {time.time() - t:.0f}s, axes {vals[key].axes}, shape {tuple(x.shape)}, maxrss {mb():.0f} MB", flush=True)
    del lim, vals, x, run, cut, orig, run0
    import gc
    gc.collect()
    torch.save({"ids": ids, "grams": torch.stack(grams)}, Path(__file__).resolve().parent / "logs" / f"eng{int(FLUCT)}_{variant}_V{V}_B{B}_P{P}_s{s0}.pt")
for name, v in extra.items():
    print(name, v[0])

