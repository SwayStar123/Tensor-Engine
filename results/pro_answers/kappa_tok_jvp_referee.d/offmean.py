"""Engine off-event replica (batches of seed 4, no shared id at K=512) under decay: a, b over particle seeds."""
import sys, time, torch
sys.path.insert(0, "/home/user/initlaw")
torch.set_num_threads(2)
from experiments.demos import architecture_part as ap
from experiments.demos.kappa_ratios import _config
from tensor_engine import ADAM
from tensor_engine.tp import kappa
cfg = _config("dense", 512)
model = ap.graph_model(cfg)
data = ap.data_law(model)
wd, v, s0, s1 = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
bseed = int(sys.argv[5]) if len(sys.argv) > 5 else 4
rules = kappa._alone(model, "tok.weight")
gen = torch.Generator().manual_seed(bseed)
batches = [kappa.probe(model.graph, model.shape.base, 1, cfg.seq, data, gen) for _ in range(2)]
print("shared ids", set(batches[0][0].flatten().tolist()) & set(batches[1][0].flatten().tolist()), flush=True)
for s in range(s0, s1):
    t0 = time.time()
    try:
        rep = kappa._run(model, "tok.weight", rules, ADAM, tuple(cfg.betas), v, s, data, batches, 0.05, kappa.Run(cfg.eps, wd))
        print("ROW", wd, v, s, " ".join(f"{x:.6g}" for x in rep.row), round(time.time() - t0), flush=True)
    except kappa.LimitRefusal as e:
        print("REFUSED", v, s, str(e)[:120], flush=True)
