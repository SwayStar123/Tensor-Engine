"""Finite-width bias of the final normed stream Gram K~ for pattern (15, 0) (the referee's finite.py: real
experiments/models/llama.py blocks, engine init law tok N(0,1), linear N(0, 1/fan_in), gains 1), per seed two scalars:
S_HS = sum of K~[H u, S v] over u >= 15 (the cross block a_out reads) and S_SS = mean off-diagonal K~_SS.
Usage (repo root): python3 .../finite_rate.py run <n> <seeds>   |   python3 .../finite_rate.py analyse
The limit reference is the mean of the reference run's two N = 4e5 recursions (p15q0, p15q0c state files)."""
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, ROOT)
torch.set_num_threads(1)
T, R = 64, 32
REF = "/tmp/claude-0/-home-user-Tensor-Engine/0cc89a9d-c2de-5cc1-8cb9-28c1026d26ac/scratchpad/ref/HARD_kappa_certificate.d/limit_direct/runs"


def stats(kt):
    off = ~torch.eye(R, dtype=torch.bool)
    return torch.stack((kt[..., R + 15:, :R].sum((-1, -2)), kt[..., :R, :R][..., off].mean(-1)), -1)


def run(n, seeds):
    import torch.nn as nn
    from experiments.models.llama import LlamaBlock
    ids = list(range(T))
    ids[R + 15] = 0
    out, t0 = [], time.time()
    for seed in range(seeds):
        torch.manual_seed(7000 + seed)
        x = torch.randn(T, n)[torch.tensor(ids)].reshape(2, R, n)
        with torch.no_grad():
            for _ in range(4):
                blk = LlamaBlock(n, 64, True)
                for m in blk.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.normal_(m.weight, 0, m.in_features ** -0.5)
                x = blk(x)
            z = nn.functional.rms_norm(x, (n,)).reshape(T, n).double()
        out.append(stats(z @ z.T / n))
    torch.save(torch.stack(out), os.path.join(HERE, f"finite_{n}.pt"))
    print(f"n = {n}: {seeds} seeds, {time.time() - t0:.0f} s")


def analyse():
    sys.path.insert(0, HERE)
    import ld
    lims = [stats(ld.normalise(torch.load(f"{REF}/{t}_state.pt", weights_only=False)["k"])) for t in ("p15q0", "p15q0c")]
    lim = (lims[0] + lims[1]) / 2
    print(f"limit (two N = 4e5 recursions): S_HS = {lims[0][0]:.5f} / {lims[1][0]:.5f}, S_SS = {lims[0][1]:.6f} / {lims[1][1]:.6f}")
    rows = []
    for n in (256, 512, 1024, 2048, 4096):
        p = os.path.join(HERE, f"finite_{n}.pt")
        if not os.path.exists(p):
            continue
        s = torch.load(p)
        m, se, sd = s.mean(0), s.std(0) / math.sqrt(len(s)), s.std(0)
        b = m - lim
        rows.append((n, b, se))
        print(f"n = {n:5d} ({len(s)} seeds): S_HS bias {b[0]:+.4f} +- {se[0]:.4f} (sd/seed {sd[0]:.3f}), n*bias {n * b[0]:+.1f};"
              f"  S_SS bias {b[1]:+.6f} +- {se[1]:.6f} (sd/seed {sd[1]:.4f}), n*bias {n * b[1]:+.3f}")
    for i in range(1, len(rows)):
        (n0, b0, s0), (n1, b1, s1) = rows[i - 1], rows[i]
        for j, nm in enumerate(("S_HS", "S_SS")):
            if b0[j] * b1[j] > 0:
                print(f"  {nm} rate exponent between n = {n0} and {n1}: {math.log(b0[j] / b1[j]) / math.log(n1 / n0):.2f}"
                      f" (z of the two biases {b0[j] / s0[j]:.1f}, {b1[j] / s1[j]:.1f})")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        analyse()
