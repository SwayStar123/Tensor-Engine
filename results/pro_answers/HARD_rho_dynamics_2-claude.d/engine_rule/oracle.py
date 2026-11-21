"""T = 1 oracle: the executed rho_1 (B = 1, probe = the training input, embedding and readout frozen) against the
deterministic limit recursion of round 1 (`attention/mlp.py`, read from the main checkout, not copied).

Mapping engine -> recursion(L, c, s1, s2, e1, e2, q0), every entry read from the built model and its param groups:
  s1 = weight_std(W_a) sqrt(fan_in), s2 = weight_std(W_b) sqrt(fan_in)   (init N(0, s^2 / n); multiplier-free gauge)
  e_i = group lr x n                (the recursion's sign step is eta / n per entry; Adam's step 1 is lr g / (|g| + eps))
  c = the residual op's executed factor;  q0 = weight_std(W_e)^2 |x|^2   (h_1 = W_e x has iid N(0, q0) entries)
  readout: out = 2 with cross entropy and a frozen W_out is the recursion's frozen scalar read r = w_0 - w_1.
`python oracle.py OUT.jsonl SEEDS WIDTH OPT:ETA:END:DEPTH[:zero] ...`"""
import json
import math
import sys

import torch

from common import DT, D_IN, build, engine_optimizer, eps_over_gradient, train

sys.path.insert(0, "/home/user/Tensor-Engine/results/pro_answers/HARD_rho_dynamics-claude.d/attention")
from mlp import recursion  # noqa: E402

BASE_EPS = 1e-8


def mapping(model, opt) -> dict:
    ops = {op.param.name: op for op in model.graph.ops if op.param is not None}
    lr = {g["name"].rsplit("__", 1)[0]: g["lr"] for g in opt.param_groups}
    n = model.shape.size(model.graph, "d_model")
    (res,) = [op for op in model.graph.ops if op.output.name == "res"]
    return {"s1": model.weight_std(ops["W_a"]) * math.sqrt(n), "s2": model.weight_std(ops["W_b"]) * math.sqrt(n),
            "e1": lr["W_a"] * n, "e2": lr["W_b"] * n, "c": model.factor(res),
            "q0": model.weight_std(ops["W_e"]) ** 2 * D_IN}


def run(opt_name, eta, end, depth, seed, width, zero_last=False):
    model, _, _ = build(depth, end, opt_name, seed, width, zero_last=zero_last, frozen=True, d_out=2)
    opt = engine_optimizer(model, opt_name, eta / width, BASE_EPS)
    gen = torch.Generator().manual_seed(50_000 + seed)
    x = torch.randn(1, 1, D_IN, generator=gen, dtype=DT)
    x = x * math.sqrt(D_IN) / x.norm()                  # |x|^2 = d_in: q0 is the same at every seed
    info = {}
    out = train(model, opt, (1,), lambda step: (x, torch.zeros(1, 1, dtype=torch.long)), x,
                on_first_grad=lambda o: info.update(eps_over_gradient(o)))
    m = mapping(model, opt)
    off = (out[1]["Q"] - out[1]["D"]) / m["c"] ** 2
    return {"opt": opt_name, "eta": eta, "end": end, "depth": depth, "seed": seed, "width": width, "zero": zero_last,
            "map": m, "rho0": out[0]["rho"], "rho1": out[1]["rho"], "off": off, "d2": out[1]["D"] / m["c"] ** 2 / depth,
            "makeup1": out[1]["makeup"], "eps_over_grad": info}


if __name__ == "__main__":
    path, seeds, width = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for config in sys.argv[4:]:
        opt_name, eta, end, depth, *zero = config.split(":")
        for seed in range(seeds):
            row = run(opt_name, float(eta), end, int(depth), seed, width, bool(zero))
            if not zero:
                m = row["map"]
                r = recursion(int(depth), m["c"], m["s1"], m["s2"], m["e1"], m["e2"], m["q0"])
                row |= {"rho1_recursion": float(r["rho"]), "d2_recursion": float(r["d2"]),
                        "off_recursion": float(r["ED"].sum() - r["ED"].trace())}
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
