"""X_+ without the 1e12 cap of a1.py (log-space bisection), and the y -> 0 (asymptotic in L) version."""
from math import sqrt, pi, exp, log
K2 = sqrt(2 / pi); g = 1.1 * .9
def lx2Phi(lx, yh, rb, eV, eO):                 # log of x^2 Phi(x)
    abar = (2 / pi) * eV + K2 * eO; xim = (2 / pi) ** 2 * (eV + eO) ** 2
    Cn = 1 + (1 + (2 / pi) * eV) ** 2 + (2 / pi) * (1 - 2 / pi) * eV ** 2; Cd = Cn + (1 + abar) ** 2
    lG2 = 2 * log(1 + yh * exp(yh))
    # log(1 + yh Cn + G^2 abar^2 (2 x sqrt(rb) e^{.75 yh}/sqrt(xim) + yh)), stable for huge arguments
    t = lG2 + 2 * log(abar) + max(log(2 * sqrt(rb) / sqrt(xim)) + .75 * yh + lx, log(yh)) + log(2)
    lden = max(t, log(1 + yh * Cn)) + log(2)   # upper bound of the log (within log 4), enough for an order of magnitude
    return 2 * lx + log(xim * rb / Cd) - yh / 2 - min(yh, log(1 + yh / rb)) - lden
for rb, eV, eO in ((.475, .3636, .5556),):
    for chat in (1, 3, 10):
        yh = chat * chat * g * g
        lo, hi = -20.0, 2000.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if lx2Phi(mid, yh, rb, eV, eO) < log(2 * yh) else (lo, mid)
        print(f"c_hat={chat}: yhat = {yh:.2f}, log10 X_+ ~ {hi / log(10):.1f} (order of magnitude; exact value 8.2e3 gamma at c_hat = 1 from a1.py)")
