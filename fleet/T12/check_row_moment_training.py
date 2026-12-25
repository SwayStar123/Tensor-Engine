"""F200-T12: the training-time half of the row-moment calculus (lo, hi, q), checked on a tiny trained net.

State of a row moment m (a row's mean square) under a row law: a share `pi` of rows has m >= lo E m, E m = hi,
q = E m^2 / (E m)^2. A step adds delta_t to the rows; d_t is delta_t's row moment, r_t = sqrt(E d_t / E m_0),
R = sum r_t, k_t = E d_t^2 / (E d_t)^2. Checked bounds (REPORT.md has the proofs):
  T1 row-wise   |sqrt m_T - sqrt m_0| <= S,  S = sum_t sqrt d_t
  T2 mean       (1 - R)^2 <= E m_T / E m_0 <= (1 + R)^2
  T3 kurtosis   q_T^(1/4) <= (q_0^(1/4) + sum_t k_t^(1/4) r_t) / (1 - R)                      (R < 1)
  T4 floor      share{m_T >= (1 - kappa)^2 lo E m_0} >= pi - R^2 / (kappa^2 lo)
  T5 separated  <x_0, D> >= -c |x_0| |D| row-wise  =>  m_T >= (1 - c) (m_0 + |D|^2 / n)
Controls: a coherent shrink at O(1) relative size per step kills the floor (the guard pi_T <= 0 refuses it), and the
planted init rule (orthogonal sums additive: S^2 = sum_t d_t) is violated by coherent training.
"""
import numpy as np

ROWS, FAN_IN, WIDTH, EPS, LO, KAPPA = 2048, 32, 256, 1e-6, 0.25, 0.5


def moment(rows):
    return (rows ** 2).mean(axis=1)


def kurt(m):
    return (m ** 2).mean() / m.mean() ** 2


def net(seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((ROWS, FAN_IN)) * np.exp(0.5 * rng.standard_normal((ROWS, 1)))   # heterogeneous rows: q_0 > 1
    w = rng.standard_normal((WIDTH, FAN_IN)) / np.sqrt(FAN_IN)
    v = rng.standard_normal(WIDTH) / np.sqrt(WIDTH)
    target = np.tanh(x @ rng.standard_normal(FAN_IN) / np.sqrt(FAN_IN))
    return x, w, v, target


def fit_gradient(x, w, v, target):
    """dL/dW of L = mean (relu(h / sqrt(m + eps)) . v - target)^2 / 2, h = x W^T: a floored row normaliser."""
    h = x @ w.T
    div = np.sqrt(moment(h) + EPS)[:, None]
    z = h / div
    err = (np.maximum(z, 0) @ v - target)[:, None] / len(x)
    gz = err * (z > 0) * v
    gh = gz / div - z * (gz * z).mean(axis=1, keepdims=True) / div
    return gh.T @ x


def shrink_gradient(x, w, v, target):
    """dL/dW of L = mean_rows m / 2: every step moves each row against itself (coherent)."""
    return (x @ w.T).T @ x / (len(x) * WIDTH)


def train(gradient, lr, steps, seed, sign):
    """The rows h_t = x W_t^T along `steps` steps of SGD (or sign descent) at relative step size `lr`."""
    x, w, v, target = net(seed)
    trajectory = [x @ w.T]
    for _ in range(steps):
        g = gradient(x, w, v, target)
        step = np.sign(g) / np.sqrt(FAN_IN) if sign else g * np.linalg.norm(w) / np.linalg.norm(g)
        w = w - lr * step
        trajectory.append(x @ w.T)
    return trajectory


def state(trajectory):
    """The measured state and the budget read from the per-step changes."""
    m0, mT = moment(trajectory[0]), moment(trajectory[-1])
    d = np.array([moment(b - a) for a, b in zip(trajectory, trajectory[1:])])
    r = np.sqrt(d.mean(axis=1) / m0.mean())
    k = (d ** 2).mean(axis=1) / d.mean(axis=1) ** 2
    return dict(m0=m0, mT=mT, d=d, r=r, R=r.sum(), k=k, pi0=(m0 >= LO * m0.mean()).mean(),
                total=trajectory[-1] - trajectory[0], x0=trajectory[0])


def bounds(s, additive=False):
    """Each bound as (holds, slack description); `additive` plants the init rule in T1."""
    m0, mT, R = s["m0"], s["mT"], s["R"]
    S = np.sqrt(s["d"].sum(axis=0)) if additive else np.sqrt(s["d"]).sum(axis=0)
    gap = np.abs(np.sqrt(mT) - np.sqrt(m0)) - S
    ratio = mT.mean() / m0.mean()
    out = {"T1": (gap.max() <= 1e-9, f"worst row gap {gap.max():+.3e}"),
           "T2": ((1 - R) ** 2 - 1e-12 <= ratio <= (1 + R) ** 2 + 1e-12 if R < 1 else ratio <= (1 + R) ** 2,
                  f"E m_T / E m_0 = {ratio:.4f} in [{max(1 - R, 0) ** 2:.4f}, {(1 + R) ** 2:.4f}]")}
    if R < 1:
        cap = ((kurt(m0) ** 0.25 + (s["k"] ** 0.25 * s["r"]).sum()) / (1 - R)) ** 4
        out["T3"] = (kurt(mT) <= cap, f"q_0 = {kurt(m0):.3f}, q_T = {kurt(mT):.3f} <= {cap:.3f}")
    pi_T = s["pi0"] - R ** 2 / (KAPPA ** 2 * LO)
    share = (mT >= (1 - KAPPA) ** 2 * LO * m0.mean()).mean()
    out["T4"] = (share >= pi_T, f"share {share:.4f} >= pi_T = {pi_T:.4f} (pi_0 = {s['pi0']:.4f})")
    inner = (s["x0"] * s["total"]).sum(axis=1)
    norms = np.linalg.norm(s["x0"], axis=1) * np.linalg.norm(s["total"], axis=1)
    c = max(0.0, (-inner / norms).max())
    out["T5"] = ((mT >= (1 - c) * (m0 + moment(s["total"])) - 1e-12).all(), f"row separation c = {c:.4f}")
    return out, pi_T, share


def report(name, s, **kw):
    out, pi_T, share = bounds(s, **kw)
    print(f"{name}: T = {len(s['r'])}, mean r_t = {s['r'].mean():.5f}, R = {s['R']:.4f}, "
          f"mean k_t = {s['k'].mean():.2f}")
    for key, (ok, text) in out.items():
        print(f"  {key} {'holds' if ok else 'VIOLATED'}: {text}")
    return out, pi_T, share


def main():
    failures = []
    for seed in range(3):
        for sign in (False, True):
            s = state(train(fit_gradient, 2e-4 if sign else 1e-3, 100, seed, sign))
            out, pi_T, _ = report(f"clean seed {seed} {'sign' if sign else 'sgd'}", s)
            failures += [f"clean {seed} {key}" for key, (ok, _) in out.items() if not ok]
            if not (s["R"] < 1 and pi_T > 0.5 * s["pi0"]):
                failures.append(f"clean {seed}: bound vacuous (R = {s['R']:.3f}, pi_T = {pi_T:.3f})")
        # 5% of the current rows per step, every step against the row: a fixed per-step relative size is no budget.
        s = state(train(shrink_gradient, 0.05, 100, seed, False))
        out, pi_T, share = report(f"control seed {seed} coherent shrink", s)
        failures += [f"control {seed} {key}" for key, (ok, _) in out.items() if not ok]
        if not (pi_T <= 0 and share < 0.5 * s["pi0"]):
            failures.append(f"control {seed}: floor survived or guard passed (share {share:.3f}, pi_T {pi_T:.3f})")
        out, _, _ = report(f"plant seed {seed} additive S on coherent shrink", s, additive=True)
        if out["T1"][0]:
            failures.append(f"plant {seed}: the additive rule was not seen")
    print("FAILURES: " + "; ".join(failures) if failures else "ALL CHECKS PASS (clean bounds hold and bind; control "
          "loses the floor and is refused; plant is seen)")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
