"""Jackknife SE of the MC fans h = a/b from A^2/n = a + b n (widths 64 and 1024)."""
import numpy as np
TS = [1, 10, 30, 100]
for name in ["U_uniform_noise", "Z1_zipf_collide_noise", "Z2_zipf_signal", "Z3_rare_signal"]:
    R = np.load(f"mc_{name}.npy")  # (seeds, T, width, obs)
    S = R.shape[0]

    def fan(y):
        b = (y[2] - y[0]) / (1024 - 64)
        return (y[0] - 64 * b) / b

    out = []
    for jj, nm in enumerate(["step-in", "step-fresh", "acc-in", "acc-fresh"]):
        cells = []
        for it, T in enumerate(TS):
            full = fan(R[:, it, :, jj].mean(0))
            jk = np.array([fan(np.delete(R[:, it, :, jj], s, 0).mean(0)) for s in range(S)])
            se = np.sqrt((S - 1) / S * np.sum((jk - jk.mean()) ** 2))
            cells.append(f"T={T}: {full:.1f}±{se:.1f}")
        out.append(f"  {nm}: " + ", ".join(cells))
    print(name)
    print("\n".join(out))
