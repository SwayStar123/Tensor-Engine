"""F200-S10 clean check: the registry's declared sup |phi'|, magnitude (a, b, cap) and sign/zero flags on a grid, and
`gaussian_mean_nonzero` and the pair cosine (E phi)^2 / E phi^2 by quadrature at v = 1."""
import numpy as np

from tensor_engine.activations import ACTIVATIONS

x = np.linspace(-40, 40, 800001)
z, w = np.polynomial.hermite_e.hermegauss(120)
w = w / w.sum()
for name, a in ACTIVATIONS.items():
    if a.floored or a.on_range is not None:
        continue
    y, notes = a.numpy(x), []
    slope = np.abs(np.diff(y) / np.diff(x)).max()
    if slope > a.lipschitz * (1 + 1e-5) + 1e-8:
        notes.append(f"lipschitz got {a.lipschitz} expected >= {slope:.6f}")
    lo, b, cap = a.magnitude
    bound = lo + b * np.abs(x) if cap is None else np.minimum(lo + b * np.abs(x), cap)
    if (np.abs(y) > bound + 1e-9).any():
        notes.append(f"magnitude {a.magnitude} violated by {np.max(np.abs(y) - bound):.3g}")
    if a.nonnegative and (y < 0).any():
        notes.append("nonnegative violated")
    if a.one_signed and y.min() * y.max() < -1e-12:
        notes.append("one_signed violated")
    if a.monotone and (np.diff(y) < -1e-9).any() and (np.diff(y) > 1e-9).any() and name not in ("softplus", "sqrt_softplus"):
        notes.append("monotone violated")
    if a.zero_at_zero != (abs(float(a.numpy(np.array(0.0)))) == 0):
        notes.append("zero_at_zero wrong")
    mean, second = float(w @ a.numpy(z)), float(w @ a.numpy(z) ** 2)
    if bool(a.gaussian_mean_nonzero) != (abs(mean) > 1e-9):
        notes.append(f"gaussian_mean_nonzero={a.gaussian_mean_nonzero} but E phi = {mean:.3g}")
    print(f"{name:14s} sup|phi'|={slope:.5f} declared {a.lipschitz:.5f}  pair cosine {mean ** 2 / second:.4f}  {'; '.join(notes) or 'clean'}")
