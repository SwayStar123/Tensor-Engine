"""G3, five levels: same construction as g3.py with one more null direction, used to cancel the residual paired
difference of the measured h(1) (a ratio-of-expectations effect beyond the three matched moments).
Model A: energy shares WA (tail- and L2-loaded). Model B(x): tail share 0.01, share x on level L2a, the other three
shares solved from equal (sum w, sum w p, sum w p^2). Everything is width-independent.
Usage: python g3b.py scan x1,x2,... | stats x | drift x <sign|adam>"""
import sys
import numpy as np
import g3

NL = np.array([2, 4, 4, 64, 4096])
PL = np.array([0.1, 0.03, 0.017, 0.008, 0.1 / 4096])
assert abs((NL * PL).sum() - 1) < 1e-12
WA = np.array([0.10, 0.20, 0.20, 0.01, 0.49])
MOM = np.vander(PL, 3, increasing=True).T


def WB(x, tail=0.01):
    rhs = MOM @ WA - MOM[:, 1] * x - MOM[:, 4] * tail
    w = np.linalg.solve(MOM[:, [0, 2, 3]], rhs)
    out = np.array([w[0], x, w[1], w[2], tail])
    assert (out > 0).all(), out
    return out


def setup(x):
    g3.NL, g3.PL = NL, PL
    g3.p = np.repeat(PL, NL)
    g3.V = len(g3.p)
    g3.TL = {"A": WA / (NL * PL), "B": WB(x) / (NL * PL)}


def paired(x, seeds=12, nb=150, wid=(128, 256, 512)):
    setup(x)
    out = []
    for n in wid:
        r = np.array([[g3.stats(k, n, s, nb=nb) for k in "AB"] for s in range(seeds)])
        d = r[:, 0] - r[:, 1]
        out.append((n, r.mean(0), r.std(0, ddof=1) / np.sqrt(seeds), d.mean(0), d.std(0, ddof=1) / np.sqrt(seeds)))
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "scan":
        for x in [float(a) for a in sys.argv[2].split(",")]:
            (n, mu, se, d, dse), = paired(x, seeds=8, wid=(256,))
            print(f"x={x}: B shares {np.round(WB(x), 4)}  n=256 paired A-B: rho2 {d[0]:+.4f}({dse[0]:.4f}) P_Gbar {d[2]:+.2f}({dse[2]:.2f}) h(1) {d[3]:+.2f}({dse[3]:.2f})", flush=True)
    elif mode == "stats":
        x = float(sys.argv[2])
        print("levels N", NL, "p", PL, "\n shares A", WA, " B", np.round(WB(x), 4))
        setup(x)
        for k in "AB":
            print(f"closed form {k}: rho2 %.4f  P_x %.1f  P_Gbar %.1f  h(1) %.1f" % g3.closed(k))
        for n, mu, se, d, dse in paired(x):
            for i, k in enumerate("AB"):
                print(f"n={n} {k}: rho2 {mu[i,0]:.4f}({se[i,0]:.4f})  P_x {mu[i,1]:.1f}({se[i,1]:.1f})  P_Gbar {mu[i,2]:.1f}({se[i,2]:.1f})  h(1) {mu[i,3]:.1f}({se[i,3]:.1f})")
            print(f"n={n} paired A-B: rho2 {d[0]:+.4f}({dse[0]:.4f})  P_x {d[1]:+.2f}({dse[1]:.2f})  P_Gbar {d[2]:+.2f}({dse[2]:.2f})  h(1) {d[3]:+.2f}({dse[3]:.2f})", flush=True)
    else:
        x, opt = float(sys.argv[2]), sys.argv[3]
        setup(x)
        for k in "AB":
            g3.sim.run(g3.p, g3.targets(k, 0), lambda n, sd: g3.sim.features("gauss", g3.V, 512, n, sd), g3.WID, opt,
                       g3.T, g3.P, g3.TAU, list(range(8)), label=f"G3b model {k} (x={x})")
