"""Executed checks of the reference dynamics on the shipped path (`GraphModel` + `EngineOptimizer`, float64, 3 seeds):
astra (1), (3) / sol (3) in the theorem's setting (W_a frozen, c = a / L small, linear loss of slope chi), the Adam
two-step and all-horizon cancellations, the unequal-schedule obstruction, and both error certificates.
Negative controls: opposite signs, an unequal schedule, a large branch factor with W_a trained."""
import sys

import numpy as np
import torch

import harness as H
import ref

SEEDS = (0, 1, 2)
BETAS = H.BETAS


def run(width, depth, seed, a, eta, eps_hat, chis, etas=None, train_first=0.0, last_boost=None):
    """rho after each step, and the reference rho at this seed's own read vector, sigma1 and s."""
    model, opt, x, sigma1, r = H.weak_branch(width, depth, seed, a, eta, eps_hat, train_first=train_first)
    with torch.no_grad():
        (out,) = [p for k, p in model.params.items() if k.startswith("out.")]
        out.mul_(1.0 / float(r.pow(2).mean().sqrt()))            # read RMS R = 1
    r = out.detach().reshape(-1) * width
    U, h0 = H.writes(model, x)
    s = float(h0.pow(2).mean().sqrt())
    etas = [1.0] * len(chis) if etas is None else etas
    base = {g["name"]: g["lr"] for g in opt.param_groups}
    got, want = [H.rho(U)], [0.0]
    for t, chi in enumerate(chis):
        for g in opt.param_groups:
            g["lr"] = base[g["name"]] * etas[t]
            if last_boost and t == last_boost[0] and g["name"] == model.key(H.W_B, depth - 1):
                g["lr"] *= last_boost[1]
        opt.zero_grad()
        (chi * H.output(model, x)).sum().backward()
        opt.step()
        got.append(H.rho(H.writes(model, x)[0]))
        F = ref.F_single(r.numpy(), np.array(chis[:t + 1], float), [eta * e for e in etas], BETAS, sigma1, s, eps_hat)
        want.append(float(ref.rho_ref((F ** 2).mean(), sigma1, 1.0)))
    return np.array(got), np.array(want), sigma1, s


def table(title, cells):
    print(f"\n## {title}")
    for label, rows in cells:
        got = np.array([g for g, _ in rows])
        want = np.array([w for _, w in rows])
        print(f"{label}\n  executed rho_t (mean over seeds): {np.round(got.mean(0), 4).tolist()}"
              f"\n  seed spread (max-min):            {np.round(got.max(0) - got.min(0), 4).tolist()}"
              f"\n  reference rho_t:                  {np.round(want.mean(0), 4).tolist()}"
              f"\n  max |executed - reference| over seeds and t: {np.abs(got - want).max():.4f}")
    sys.stdout.flush()


def cells(configs, **kw):
    return [(f"n={n} L={L} " + " ".join(f"{k}={v}" for k, v in kw.items() if k != "chis"),
             [run(n, L, seed, **kw)[:2] for seed in SEEDS]) for n, L in configs]


if __name__ == "__main__":
    torch.set_num_threads(4)
    small = ((512, 4), (2048, 4), (1024, 16))
    one = [1.0] * 6
    table("A. repeated one-signed batch, damped (eps_hat = 0.5): astra (1),(3), sol (3)",
          cells(small, a=1e-3, eta=0.5, eps_hat=0.5, chis=one))
    table("A'. the same, sign-like damping (eps_hat = 1e-8)", cells(small, a=1e-3, eta=0.5, eps_hat=1e-8, chis=one))
    b1 = BETAS[0]
    table("B. NEGATIVE CONTROL: slopes (+1, -1), equal lr: F_2 = 2 b1 / (1 + b1) F_1",
          cells(small, a=1e-3, eta=0.5, eps_hat=0.5, chis=[1.0, -1.0]))
    table("B'. slopes (+1, -1), lr_2 = lr_1 (1 + b1) / (1 - b1): exact cancellation, rho_2 = init",
          cells(small, a=1e-3, eta=0.5, eps_hat=0.5, chis=[1.0, -1.0], etas=[1.0, (1 + b1) / (1 - b1)]))
    # astra's all-horizon cancellation: +1 then -k, constant lr; k* from kernel_checks.py (sign limit, betas (0.9, 0.99))
    kstar, Hstar = float(sys.argv[1]), int(sys.argv[2])
    table(f"C. slopes +1 then -{kstar:.6f}, constant lr, sign-like damping: rho_H = init at H = {Hstar}",
          cells(small, a=1e-3, eta=0.5, eps_hat=1e-8, chis=[1.0] + [-kstar] * (Hstar - 1)))
    table("D. NEGATIVE CONTROL: one-signed, step two's last W_b lr x 200 (sol's unequal schedule); reference is the "
          "equal-schedule one", cells(small, a=1e-3, eta=0.5, eps_hat=0.5, chis=[1.0, 1.0], last_boost=(1, 200.0)))
    table("E. NEGATIVE CONTROL for the weak-branch premise: a = 2, W_a trained at eta_1 = 0.5 (reference no longer "
          "applies)", cells(small, a=2.0, eta=0.5, eps_hat=0.5, chis=one, train_first=0.5))
    table("E'. a sweep, W_a frozen (reference error grows with a)", [
        (f"n=2048 L=4 a={a}", [run(2048, 4, seed, a=a, eta=0.5, eps_hat=0.5, chis=one)[:2] for seed in SEEDS])
        for a in (1e-5, 1e-2, 1e-1, 1.0)])
