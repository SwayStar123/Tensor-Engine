"""The engine's off-event replica (seed 4, no shared id at K = 512) under decay: a, b at h, h/2 per virtual width, with
and without decay (the limit's value is exactly 0: kappa_tok_jvp.md, decay). Usage: offevent_engine.py wd v..."""
import sys, time, torch
sys.path.insert(0, "/home/user/wt-tok")
torch.set_num_threads(2)
from experiments.demos import architecture_part as ap
from experiments.demos.kappa_ratios import _config
from tensor_engine import ADAM
from tensor_engine.tp import kappa
cfg = _config("dense", 512)
model = ap.graph_model(cfg)
data = ap.data_law(model)
wd = float(sys.argv[1])
rules = kappa._alone(model, "tok.weight")
for v in map(int, sys.argv[2:]):
    gen = torch.Generator().manual_seed(4)
    batches = [kappa.probe(model.graph, model.shape.base, 1, cfg.seq, data, gen) for _ in range(2)]
    t0 = time.time()
    try:
        rep = kappa._run(model, "tok.weight", rules, ADAM, tuple(cfg.betas), v, 4, data, batches, 0.05,
                         kappa.Run(cfg.eps, wd))
        print("wd", wd, "V", v, [f"{x:.4g}" for x in rep.row], round(time.time() - t0), flush=True)
    except kappa.LimitRefusal as e:
        print("wd", wd, "V", v, "refused:", str(e)[:150], flush=True)
