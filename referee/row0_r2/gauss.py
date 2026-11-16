"""Gaussian deficits of damped Adam's squared step, D0(w) = E[1 - psi(wZ)^2], D2(w) = E[Z^2 (1 - psi(wZ)^2)], in closed form.

J(delta) = E 1/(|Z| + delta) is the Goodwin-Staton integral: c e^{-z^2}[(pi/2) erfi z - Ei(z^2)/2], z = delta/sqrt 2.
Large delta (w << eta) uses the convergent-enough expansion 1/(X+delta)^2 = sum (-1)^k (k+1) X^k / delta^(k+2).
"""
import mpmath as mp

with mp.workdps(150):   # stored at high precision: callers may cancel ~log10(t) digits
    C = mp.sqrt(2 / mp.pi)
    CHI = (mp.log(2) - mp.euler - 1) / 2


def J(delta):
    z = delta / mp.sqrt(2)
    return C * mp.exp(-z * z) * (mp.pi / 2 * mp.erfi(z) - mp.ei(z * z) / 2)


def mu(n):
    """E|Z|^n."""
    return 2 ** (mp.mpf(n) / 2) * mp.gamma(mp.mpf(n + 1) / 2) / mp.sqrt(mp.pi)


def _tail(delta, shift):
    """E[X^(2+shift) / (X + delta)^2] for large delta, 40 terms."""
    return sum((-1) ** k * (k + 1) * mu(k + 2 + shift) / delta ** (k + 2) for k in range(40))


def D0(w, eta):
    if w == 0:
        return mp.mpf(1)
    d = eta / w
    if d > 50:
        return 1 - _tail(d, 0)
    j = J(d)
    return 2 * d * j - C * d + d * d - d ** 3 * j


def D2(w, eta):
    if w == 0:
        return mp.mpf(1)
    d = eta / w
    if d > 50:
        return 1 - _tail(d, 2)
    j = J(d)
    return 2 * C * d - 3 * d * d + 4 * d ** 3 * j - C * d ** 3 + d ** 4 - d ** 5 * j
