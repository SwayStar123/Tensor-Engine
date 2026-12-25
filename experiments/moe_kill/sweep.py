"""The kill tests' run lists (PREREGISTRATION.md), executed as single-thread `run` processes; finished runs are kept."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from experiments.moe_kill.run import order_factor, rule_step

EXPERTS, SEEDS = (4, 16, 64), (0, 1, 2)
K1_TOKENS, K1_STEPS = 8192, 1024
EXPERT_OCTAVES = tuple(x / 2 for x in range(-4, 5))
REST_OCTAVES = (-0.5, 0.0, 0.5)
K2_TOKENS, K2_STEPS, K2_GAIN = (4096, 65536), 1000, 0.3


def k1(args):
    runs = []
    for experts in EXPERTS:
        for seed in SEEDS:
            grid = {(e, r) for e in EXPERT_OCTAVES for r in REST_OCTAVES} | {(e, e) for e in EXPERT_OCTAVES}
            for e, r in sorted(grid):
                runs.append((f"k1_engine_E{experts}_s{seed}_e{e:+.1f}_r{r:+.1f}",
                             ["--experts", experts, "--seed", seed, "--lr", args.lr, "--expert-octaves", e,
                              "--rest-octaves", r, "--tokens", K1_TOKENS, "--steps", K1_STEPS,
                              "--groups", f"{args.out}/groups_E{experts}_P{K1_TOKENS}.json"]))
    return runs


def k2(args):
    """Rule arm: the bias step at gain `K2_GAIN` in every cell; fixed arm: the reference cell's step everywhere."""
    runs = []
    reference = rule_step(EXPERTS[0], K2_TOKENS[0], K2_GAIN, args.sigma)
    for tokens in K2_TOKENS:
        for experts in EXPERTS:
            for arm, step in (("rule", rule_step(experts, tokens, K2_GAIN, args.sigma)), ("fixed", reference)):
                if arm == "fixed" and step == reference and (experts, tokens) == (EXPERTS[0], K2_TOKENS[0]):
                    continue                                   # the arms coincide at the reference cell
                for seed in SEEDS:
                    runs.append((f"k2_{arm}_E{experts}_P{tokens}_s{seed}",
                                 ["--experts", experts, "--seed", seed, "--lr", args.lr, "--tokens", tokens,
                                  "--steps", K2_STEPS, "--balancer", "auxfree", "--step", step, "--horizons", 200,
                                  "--probe-every", 4, "--probe-tokens", min(4 * tokens, 65536),
                                  "--groups", f"{args.out}/groups_E{experts}_P{K2_TOKENS[0]}.json"]))
    return runs


def execute(name, arguments, args):
    path = f"{args.out}/{name}.json"
    if os.path.exists(path) and os.path.getsize(path):
        return
    command = [sys.executable, "-m", "experiments.moe_kill.run", "--data", args.data, "--tag", name,
               *map(str, arguments)]
    with open(path + ".tmp", "w") as out, open(path + ".err", "w") as err:
        code = subprocess.run(command, stdout=out, stderr=err).returncode
    if code == 0:
        os.replace(path + ".tmp", path)
        os.remove(path + ".err")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("k1", "k2"))
    p.add_argument("--lr", type=float, required=True, help="the engine arm's base lr (tuned at the reference build)")
    p.add_argument("--sigma", type=float, help="k2: the reference build's score spread (a base constant)")
    p.add_argument("--out", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--jobs", type=int, default=16)
    args = p.parse_args()
    runs = {"k1": k1, "k2": k2}[args.stage](args)
    runs.sort(key=lambda run: -int(run[1][run[1].index("--tokens") + 1]))      # the long runs first
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda run: execute(*run, args), runs))
    print(f"{args.stage}: {len(runs)} runs, order factors {[round(order_factor(e), 3) for e in EXPERTS]}")
