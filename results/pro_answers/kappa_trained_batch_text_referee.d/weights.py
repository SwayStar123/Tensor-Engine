"""Referee: stratum weights two independent ways.
(1) Monte Carlo of the author's stated model (step = N i.i.d. bigram pairs, held = independent pair): checks the
    finite enumeration.  (2) Real batches built exactly as run_batch.py (torch randint per seed, 512 windows of 33),
    with fresh seeds: the true marginal, its per-batch covariance (for the 20-batch held-frequency noise)."""
import json
import numpy as np
import torch

D = "/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d"
K, ROWS, POS, N = 50304, 256, 32, 8192
BG = [0, 1, 2, 4, 8, 16, 10 ** 9]
IN = [0, 1, 3, 9, 33, 129, 10 ** 9]
s_np = np.load(f"{D}/data/stream.npy").astype(np.int64)
stream = torch.from_numpy(s_np)


def cells(i_s, t_s, i_h, t_h):
    of_in = np.bincount(i_s, minlength=K)
    pk, pc = np.unique(i_s * K + t_s, return_counts=True)
    key = i_h * K + t_h
    pos = np.clip(np.searchsorted(pk, key), 0, len(pk) - 1)
    n_bg = np.where(pk[pos] == key, pc[pos], 0)
    c = (np.searchsorted(BG, n_bg, side="right") - 1) * 6 + np.searchsorted(IN, of_in[i_h], side="right") - 1
    return np.bincount(c, minlength=36) / len(c)


def iid_model(batches, rng):
    out = []
    for _ in range(batches):
        ps = rng.integers(0, len(s_np) - 1, N)       # uniform position -> pair from the bigram law
        ph = rng.integers(0, len(s_np) - 1, N)
        out.append(cells(s_np[ps], s_np[ps + 1], s_np[ph], s_np[ph + 1]))
    return np.array(out)


def real(batches, seed0):
    out = []
    for b in range(batches):
        gen = torch.Generator().manual_seed(seed0 + b)
        st = torch.randint(0, len(stream) - POS - 1, (2 * ROWS,), generator=gen).numpy()
        win = s_np[st[:, None] + np.arange(POS + 1)]
        out.append(cells(win[:ROWS, :-1].ravel(), win[:ROWS, 1:].ravel(), win[ROWS:, :-1].ravel(),
                         win[ROWS:, 1:].ravel()))
    return np.array(out)


if __name__ == "__main__":
    s = json.load(open(f"{D}/text_strata.json"))
    wm, we = np.array(s["w2"]).ravel(), np.array(s["w2_empirical"]).ravel()
    mc = iid_model(1500, np.random.default_rng(7))
    rl = real(3000, 10 ** 7)
    np.save("w_real.npy", rl.mean(0))
    np.save("w_real_perbatch.npy", rl)
    np.save("w_iidmc.npy", mc.mean(0))
    se_mc, se_rl = mc.std(0, ddof=1) / np.sqrt(len(mc)), rl.std(0, ddof=1) / np.sqrt(len(rl))
    print("cell  model_enum  iidMC(se)  z  | author_emp  mine_real(se)  z  | model-real")
    for j in np.flatnonzero(wm + rl.mean(0) > 1e-5):
        print(f"bg{BG[j // 6]:>2} in{IN[j % 6]:>3}  {wm[j]:.5f}  {mc.mean(0)[j]:.5f}({se_mc[j]:.0e}) "
              f"{(mc.mean(0)[j] - wm[j]) / max(se_mc[j], 1e-12):+.1f} | {we[j]:.5f}  {rl.mean(0)[j]:.5f}({se_rl[j]:.0e}) "
              f"{(rl.mean(0)[j] - we[j]) / np.hypot(se_rl[j], 1e-12 + np.array(s['w2_empirical_se']).ravel()[j]):+.1f} | "
              f"{wm[j] - rl.mean(0)[j]:+.5f}")
    for name, w in (("model", wm), ("iidMC", mc.mean(0)), ("real", rl.mean(0))):
        bgm = w.reshape(6, 6).sum(1)
        inm = w.reshape(6, 6).sum(0)
        print(name, "n_bg marginal", np.round(bgm, 5), "n_in marginal", np.round(inm, 5))
    print("max |model - real| per 2-D cell", np.abs(wm - rl.mean(0)).max(),
          " per n_bg marginal", np.abs(wm.reshape(6, 6).sum(1) - rl.mean(0).reshape(6, 6).sum(1)).max(),
          " per n_in marginal", np.abs(wm.reshape(6, 6).sum(0) - rl.mean(0).reshape(6, 6).sum(0)).max())
