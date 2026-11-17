"""Validate the mpmath reference itself against forms that do not use the Laplace reduction (eqs. 50, 51)."""
import sys
import time

import mpmath as mp

import ref

for sigma in (0.7, 3, 10):
    t = time.time()
    a = ref.moment(1, 1, 0, sigma, (2,), 2)
    b = ref.one_key(1, sigma, 2, 2)
    print(f"n=1 D=1 sigma={sigma} E q^2c^2: reduction {mp.nstr(a, 18)} direct {mp.nstr(b, 18)} rel {mp.nstr(abs(a / b - 1), 3)}"
          f" ({time.time() - t:.1f}s)", flush=True)
    a = ref.moment(1, 3, 0, sigma, (), 4)
    b = ref.one_key(3, sigma, 0, 4)
    print(f"n=1 D=3 sigma={sigma} E c^4: reduction {mp.nstr(a, 18)} direct {mp.nstr(b, 18)} rel {mp.nstr(abs(a / b - 1), 3)}",
          flush=True)
    J = ref.sech_moment(sigma, 1, mp.sqrt(2)) / 4
    K = ref.sech_moment(sigma, 2, mp.sqrt(2)) / 16
    a = ref.moment(2, 0, 0, sigma, (4,), 0)
    b = mp.mpf(1) / 2 - 2 * J + K
    print(f"n=2 sigma={sigma} E q^4: reduction {mp.nstr(a, 18)} sech table {mp.nstr(b, 18)} rel {mp.nstr(abs(a / b - 1), 3)}",
          flush=True)
