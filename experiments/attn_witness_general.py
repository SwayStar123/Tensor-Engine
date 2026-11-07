"""The Gaussian attention witness for any shape (T distinct tokens, H heads): value independence at its true size, the
probability of the witness event against the proved bound (`Rules.TrainedAttn.Gw.probBound`), and the exact second
moment of the residual's cross term. Python transcription of the Lean network: `tests/test_claims_trained_attention.py::
GaussWitness`. Three seeds each; prints mean and spread across seeds (nothing is written to the source tree).

    python -m experiments.attn_witness_general
"""

import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tests.test_claims_trained_attention import GaussWitness, _prob_bound


def main():
    torch.set_num_threads(2)
    print("== ms(Z)/ms(v) * T (value independence), N = 64, H = 2")
    for T in (2, 4, 8, 16):
        vals = []
        for seed in range(3):
            w = GaussWitness(64.0, 200, seed=500 + 10 * T + seed, T=T, H=2)
            msv = (w.v ** 2).mean(-1)[:, -1]
            msZ = (w.Z ** 2).mean(-1)
            vals.append(float(msZ.mean() / msv.mean()) * T)
        print(T, "T*ratio %.3f +- %.3f" % (np.mean(vals), np.std(vals)))

    print("== P(E^c) measured vs proved bound, T = H = 2 (3 seeds, 1200+ draws each)")
    for T, H, widths in [(2, 2, (8, 16, 32, 64, 128, 201)), (4, 2, (16, 32, 64, 128, 256)), (2, 3, (16, 32, 64, 128))]:
        for N in widths:
            fr = []
            scf = []
            lowf = []
            for seed in range(3):
                B = int(min(1200, max(60, 4e7 / (4 * (H * (math.ceil(N) + 1)) ** 2 * 8))))
                bad = 0
                tot = 0
                bs, bl = 0, 0
                for chunk in range(max(1, 1200 // B)):
                    w = GaussWitness(float(N), B, seed=9000 * seed + 31 * chunk + N, T=T, H=H)
                    low, sc = w.event_failures()
                    bad += int((~(low & sc)).sum())
                    bs += int((~sc).sum())
                    bl += int((~low).sum())
                    tot += B
                fr.append(bad / tot)
                scf.append(bs / tot)
                lowf.append(bl / tot)
            print("T=%d H=%d N=%d measured P(E^c)=%.4f (seeds %s) [score fail %.4f, low fail %.4f]  proved bound %.3f" % (
                T, H, N, np.mean(fr), ",".join("%.4f" % f for f in fr), np.mean(scf), np.mean(lowf), _prob_bound(N, T, H)))

    print("== E<h,o>^2 / (T d^3 / N^2)")
    for T in (2, 4):
        for N in (24, 48):
            vals = []
            for seed in range(3):
                w = GaussWitness(float(N), 1000, seed=77 * N + seed, T=T, H=2)
                ho = (w.h[:, T - 1] * w.o).sum(-1)
                vals.append(float((ho ** 2).mean()) / (T * w.n ** 3 / N ** 2))
            print(T, N, "%.4f +- %.4f" % (np.mean(vals), np.std(vals)))


if __name__ == "__main__":
    main()
