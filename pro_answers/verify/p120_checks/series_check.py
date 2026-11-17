"""Independent check of E q_1^l at large n, small sigma (no quadrature): Gaussian tilting gives
E[e^{l s_1} / Z^m] = P0 E(1 + U)^{-m}, P0 = e^{(l^2 - m) sigma^2 / 2} n^{-m}, n U = (a^l Y_1 - 1) + sum_{j>=2} (Y_j - 1),
Y = e^{sigma Z - sigma^2/2}, a = e^{sigma^2}. E U^r from exact lognormal moments via cumulants of the independent sum;
the Taylor series in U is truncated at order R (terms fall like n^{-r/2}; here they fall below 1e-30 relative by R=12).
The event U < -1/2 has probability <= e^{-n/(8a)} (eq. 68), e^{-10^5} here."""
import sys

import mpmath as mp

sys.path.insert(0, "/home/user/pr295")
from tensor_engine import softmax_moments as sm  # noqa: E402

mp.mp.dps = 50


def raw_to_cumulants(mom, R):
    k = [mp.mpf(0)] * (R + 1)
    for r in range(1, R + 1):
        k[r] = mom[r] - sum(mp.binomial(r - 1, j - 1) * k[j] * mom[r - j] for j in range(1, r))
    return k


def cumulants_to_raw(k, R):
    mom = [mp.mpf(1)] + [mp.mpf(0)] * R
    for r in range(1, R + 1):
        mom[r] = sum(mp.binomial(r - 1, j - 1) * k[j] * mom[r - j] for j in range(1, r + 1))
    return mom


def moment(n, sigma, l, R=14):
    sigma = mp.mpf(sigma)
    a = mp.e ** (sigma ** 2)
    m = l
    # raw moments of (Y - 1) and (a^l Y - 1): E Y^j = a^{j(j-1)/2}
    def centred(scale):
        return [sum(mp.binomial(r, j) * (scale ** j) * a ** (j * (j - 1) / 2) * (-1) ** (r - j) for j in range(r + 1))
                for r in range(R + 1)]
    k_bg = raw_to_cumulants(centred(1), R)
    k_sel = raw_to_cumulants(centred(a ** l), R)
    k = [k_sel[r] + (n - 1) * k_bg[r] for r in range(R + 1)]
    EU = cumulants_to_raw(k, R)
    series = sum((-1) ** r * mp.binomial(m + r - 1, r) * EU[r] / mp.mpf(n) ** r for r in range(R + 1))
    last = abs(mp.binomial(m + R - 1, R) * EU[R] / mp.mpf(n) ** R)
    return mp.e ** ((l * l - m) * sigma ** 2 / 2) / mp.mpf(n) ** m * series, last


for n, sigma, l in [(10**6, 0.5, 4), (10**6, 0.5, 2), (10**6, 0.5, 3), (10**5, 0.5, 4), (10**6, 0.3, 4), (10**4, 0.5, 4)]:
    ref, last = moment(n, sigma, l)
    pr = sm.row_moments(n, 0, sigma, 4)[(l,), 0]
    print(f"n={n} sigma={sigma} E q^{l}: series={mp.nstr(ref, 17)} (last term rel {mp.nstr(last, 2)}) pr={pr.value:.16e} "
          f"rel err={mp.nstr(abs(pr.value / ref - 1), 3)} pr bound/value={pr.bound / pr.value:.2e}", flush=True)
