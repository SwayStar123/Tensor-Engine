"""F200-X09b task 1 tables from out/readout_seed*.json: means over 3 seeds and the PREREG slopes.
Run: python fleet/X09b/analyze.py > fleet/X09b/out/readout_tables.txt"""
import json
import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from readout import S1, S2, S3_MULTIPLIERS, S3_VOCABS, STEPS, WIDTHS  # noqa: E402

OUT = __file__.rsplit("/", 1)[0] + "/out/"
RUNS = [json.load(open(OUT + f"readout_seed{seed}.json")) for seed in (0, 1, 2)]
STATS = [("total k=1", lambda r: r["1"]["target"]), ("total k=4 /4", lambda r: r["4"]["target"] / 4),
         ("total k=16 /16", lambda r: r["16"]["target"] / 16), ("emb k=1", lambda r: r["1"]["emb"]),
         ("hidden k=1", lambda r: r["1"]["hidden"]), ("out k=1", lambda r: r["1"]["out"]),
         ("rms k=1", lambda r: r["1"]["rms"]), ("full k=16 /16", lambda r: r["16"]["full"] / 16)]
RATIOS = [(channel, lambda r, c=channel: r["1"][c] / (r["predictor"][c] * r["sigma"])) for channel in ("emb", "hidden", "out")]


def cell(key, stat):
    values = [stat(run[key]) for run in RUNS]
    return float(np.mean(values)), float(np.std(values))


def slope(xs, means):
    return float(np.polyfit(np.log(xs), np.log(np.abs(means)), 1)[0])


def sweep_table(name, cells, axis):
    for vocab_fixed in sorted({v for v, _ in cells}) if axis == "bt" else (None,):
        points = [(v, bt) for v, bt in cells if axis == "v" or v == vocab_fixed]
        xs = [bt if axis == "bt" else v for v, bt in points]
        print(f"\n## {name}: " + (f"B*T sweep at V = {vocab_fixed}" if axis == "bt" else "V sweep at B*T = 1024")
              + f"; columns {xs}; slope over all columns (and over columns with B*T >= V); mean over 3 seeds, n = 512")
        for data in ("bigram", "random"):
            for init in ("engine", "blind"):
                for label, stat in STATS:
                    got = [cell(f"{name}|{v}|{bt}|512|{init}|{data}", stat) for v, bt in points]
                    means = [m for m, _ in got]
                    covered = [i for i, (v, bt) in enumerate(points) if bt >= v]
                    partial = slope([xs[i] for i in covered], [means[i] for i in covered]) if len(covered) > 2 else math.nan
                    noise = max(s / abs(m) for m, s in got)
                    signs = "" if all(m > 0 for m in means) else " (sign changes)"
                    print(f"{data:7} {init:7} {label:15} " + " ".join(f"{m:+.3e}" for m in means)
                          + f"  slope {slope(xs, means):+.2f} ({partial:+.2f})  max seed sd/mean {noise:.2f}{signs}")


def width_table():
    print("\n## width slopes of T (k = 1, total) over n = 64..512, cells below the engine's crossover (V < 64)")
    for name, vocab, bt in (("S2", 16, 1024), ("S2", 32, 1024), ("S1", 16, 16), ("S1", 16, 16384)):
        for data in ("bigram", "random"):
            for init in ("engine", "blind"):
                means = [cell(f"{name}|{vocab}|{bt}|{n}|{init}|{data}", STATS[0][1])[0] for n in WIDTHS]
                print(f"V={vocab:<4} B*T={bt:<6} {data:7} {init:7} " + " ".join(f"{m:+.3e}" for m in means)
                      + f"  slope {slope(WIDTHS, means):+.2f}")


def cell_law_table():
    print("\n## cell law C: T_channel / (sigma x predictor) at k = 1, n = 512 (constant across cells if C holds; "
          "sigma carries the init, the predictor g_target / ||g||_F the data)")
    for channel, stat in RATIOS:
        values = {}
        for name, cells in (("S1", S1), ("S2", S2)):
            for v, bt in cells:
                for data in ("bigram", "random"):
                    for init in ("engine", "blind"):
                        values[(name, v, bt, data, init)] = cell(f"{name}|{v}|{bt}|512|{init}|{data}", stat)[0]
        for data in ("bigram", "random"):
            got = np.array([x for key, x in values.items() if key[3] == data])
            print(f"{channel:7} {data:7} min {got.min():+.3e} median {np.median(got):+.3e} max {got.max():+.3e} "
                  f"max/min {got.max() / got.min():.2f} over {len(got)} cells")


def stability_table():
    print(f"\n## S3 stability (n = 512, B*T = 1024, bigram fresh batches, {len(RUNS[0]['S3|16|engine|1.0'])} steps); "
          "final = mean loss of the last 8 steps / ln V at lr multiplier 1; max stable multiplier per seed")
    for init in ("engine", "blind"):
        for vocab in S3_VOCABS:
            finals, stable = [], []
            for run in RUNS:
                ok = []
                for multiplier in S3_MULTIPLIERS:
                    losses = run[f"S3|{vocab}|{init}|{multiplier}"]
                    final = float(np.mean(losses[-8:]))
                    if math.isfinite(final) and final < losses[0] and max(losses) <= 2 * losses[0]:
                        ok.append(multiplier)
                    if multiplier == 1.0:
                        finals.append(final / math.log(vocab))
                stable.append(max(ok, default=0.0))
            per_multiplier = [float(np.mean([np.mean(run[f"S3|{vocab}|{init}|{m}"][-8:]) for run in RUNS])) / math.log(vocab)
                              for m in S3_MULTIPLIERS]
            print(f"{init:7} V={vocab:<4} final/lnV at x1: {np.mean(finals):.3f}  max stable: {stable}  "
                  "final/lnV by multiplier: " + " ".join(f"{x:.2f}" for x in per_multiplier))


if __name__ == "__main__":
    sweep_table("S1", S1, "bt")
    sweep_table("S2", S2, "v")
    width_table()
    cell_law_table()
    stability_table()
