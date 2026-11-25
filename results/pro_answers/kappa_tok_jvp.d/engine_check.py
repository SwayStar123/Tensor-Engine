"""limit_tok against the engine's finite-V limit (`tp.kappa.first_steps` on tok.weight) and the executed network
(`tp.kappa.executed`), replica by replica, on tests.test_demos_dryrun.tiny's dense Llama at depth 4 (width 32, head dim 8,
1 KV head per 4) with vocabulary K, B = 1, P = 32, the trained run's eps 1e-8 and decoupled decay 0.1.

    engine_check.py engine K R V [wd]   -> engine_K_R_V_wd.pkl (FirstStep)
    engine_check.py rows K R V [wd]     -> engine_rows_K_R_V_wd.pt (per replica a, b at h, h/2 per virtual width)
    engine_check.py limit K R S [wd]    -> limit_K_R.pt (per replica a, b, the coincident ids)
    engine_check.py executed K seeds width [wd]
"""
import pickle
import sys
import time

import torch

sys.path.insert(0, "/home/user/wt-tok")
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d")
torch.set_num_threads(2)
from experiments.demos import architecture_part as ap  # noqa: E402
from experiments.demos.kappa_ratios import _config  # noqa: E402
from tensor_engine import ADAM  # noqa: E402
from tensor_engine.tp import kappa  # noqa: E402

HERE = "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d"
mode, K, R = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
wd = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
cfg = _config("dense", K)
model = ap.graph_model(cfg)
data = ap.data_law(model)
run = kappa.Run(cfg.eps, wd)
t0 = time.time()
if mode == "engine":
    V = int(sys.argv[4])
    (found,) = kappa.first_steps(model, ADAM, betas=tuple(cfg.betas), batch=1, seq_len=cfg.seq, data=data, run=run,
                                 replicas=R, virtual=V, groups={"tok.weight"}).values()
    pickle.dump(found, open(f"{HERE}/engine_{K}_{R}_{V}_{wd}.pkl", "wb"))
    print(found if not hasattr(found, "replicas") else (found.kappa, found.a, found.b, found.error))
elif mode == "rows":
    # first_steps' per-replica rows (`_group`'s loop, its refusal policy aside): a, b at h and h/2 at V/2, V, 2V;
    # resumable: kept rows are skipped, each new one saved (the step h is replica 0's pilot at V/2, as `_group`)
    import os
    V = int(sys.argv[4])
    path = f"{HERE}/engine_rows_{K}_{R}_{V}_{wd}.pt"
    kept = torch.load(path) if os.path.exists(path) else {"rows": {}, "reach": {}, "step": None}
    rules = kappa._alone(model, "tok.weight")
    for v in (V // 2, V, 2 * V):
        for r in range(R):
            if (v, r) in kept["rows"]:
                continue
            gen = torch.Generator().manual_seed(r)
            batches = [kappa.probe(model.graph, model.shape.base, 1, cfg.seq, data, gen) for _ in range(2)]
            rep = kappa._run(model, "tok.weight", rules, ADAM, tuple(cfg.betas), v, r, data, batches, kept["step"], run)
            kept["step"] = rep.step if kept["step"] is None else kept["step"]
            kept["rows"][v, r], kept["reach"][v, r] = rep.row, rep.reach
            torch.save(kept, path)
            print(v, r, [round(x, 8) for x in rep.row], "reach %.3g" % rep.reach, round(time.time() - t0), flush=True)
elif mode == "executed":
    from dataclasses import replace
    from tensor_engine.torch_model import Shape
    width = int(sys.argv[4])
    shape = Shape(model.shape.base, {**model.shape.ratios, "width": width / cfg.width}, model.shape.base_depth)
    wide = replace(model, shape=shape) if hasattr(model, "__dataclass_fields__") else None
    if wide is None:
        from tensor_engine.torch_model import GraphModel
        wide = GraphModel(model.graph, model.derivation, model.rules, shape, model.base_init)
    found = kappa.executed(wide, ADAM, "tok.weight", betas=tuple(cfg.betas), batch=1, seq_len=cfg.seq,
                           seeds=range(R), data=data, run=run)
    print(width, found)
else:
    import limit_tok as L
    S = int(sys.argv[4])
    arch = L.Arch.from_base_init(model.base_init, cfg.depth, cfg.head_dim, cfg.width, 11 * cfg.width // 4)
    sigma_o = model.base_init["out.weight"]
    omega, eta = cfg.width * sigma_o, 1.0
    law = kappa._laws(model.graph, model.shape.base, data)[1]
    rows = []
    for r in range(R):
        gen = torch.Generator().manual_seed(r)
        (s_ids, s_tg, _), (h_ids, _, _) = [kappa.probe(model.graph, model.shape.base, 1, cfg.seq, data, gen)
                                           for _ in range(2)]
        rep = L.Replica(s_ids, s_tg, h_ids[0])
        out = L.ab(rep, law, arch, omega, eta, cfg.eps, sigma_o, S, torch.Generator().manual_seed(10_000 + r))
        rows.append((r, out["a"], out["b"], [d["v"] for d in out["detail"]]))
        print(rows[-1], round(time.time() - t0), flush=True)
    torch.save(rows, f"{HERE}/limit_{K}_{R}_{S}.pt")
print("seconds", round(time.time() - t0))
