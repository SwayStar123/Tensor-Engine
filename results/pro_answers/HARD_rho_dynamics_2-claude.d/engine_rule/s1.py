"""S1: coefficients transferred across depth from L0 = 4 by the engine's INDEPENDENT and ALIGNED ends; Q, D, J, rho,
makeup, stream norm, write RMS on the executed model at T in HORIZONS. `python s1.py OUT.jsonl CONFIG...` with
CONFIG = opt:eta:base_eps[:mode[:unit]] (mode train | randsign; unit relu | linear)."""
import json
import sys
import time

from common import BASE_DEPTH, batch, build, engine_optimizer, eps_over_gradient, train

WIDTH, BATCH, PROBE = 512, 128, 256
HORIZONS = (1, 5, 20)
DEPTHS = (4, 8, 16, 32, 64)
SEEDS = (0, 1, 2)


def run(opt, eta, base_eps, mode, unit, end, depth, seed, width=WIDTH, horizons=HORIZONS):
    model, d, _ = build(depth, end, opt, seed, width, unit=unit)
    optimizer = engine_optimizer(model, opt, eta / width, base_eps)
    info = {}
    out = train(model, optimizer, horizons, lambda step: batch(BATCH, 1000 * (seed + 1) + step), batch(PROBE, 999)[0],
                random_sign_seed=7000 + seed if mode == "randsign" else None,
                on_first_grad=lambda o: info.update(eps_over_gradient(o)))
    return {"opt": opt, "eta": eta, "base_eps": base_eps, "mode": mode, "unit": unit, "end": end, "depth": depth,
            "seed": seed, "width": width, "res_exponent": str(d.factors["res"]), "eps_over_grad": info,
            "at": {t: {k: v for k, v in m.items() if k != "gram"} for t, m in out.items()}}


if __name__ == "__main__":
    path, configs = sys.argv[1], sys.argv[2:]
    seeds = SEEDS
    for config in configs:
        opt, eta, base_eps, *rest = config.split(":")
        mode, unit = (rest + ["train", "relu"][len(rest):])[:2]
        if len(rest) > 2:
            seeds = tuple(range(int(rest[2])))
        for seed in seeds:
            for depth in DEPTHS:
                for end in ("independent", "aligned"):
                    if depth == BASE_DEPTH and end == "aligned":
                        continue        # the two ends are the same model at the base depth
                    start = time.time()
                    row = run(opt, float(eta), float(base_eps), mode, unit, end, depth, seed)
                    row["seconds"] = time.time() - start
                    with open(path, "a") as f:
                        f.write(json.dumps(row) + "\n")
