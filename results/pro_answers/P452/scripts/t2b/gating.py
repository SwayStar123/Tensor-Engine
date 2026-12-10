"""Item 3: x_{k+1} = x_k + 1_K(k) x_k^2, x_0 = 1/n, eps0 = 1/2 (unit Euler).  Ungated: T ~ n."""
import math
import random


def T_gated(n, active, kmax=10 ** 9):
    x, k = 1.0 / n, 0
    while x < 0.5 and k < kmax:
        if active(k):
            x += x * x
        k += 1
    return k


def is_square(k):
    r = math.isqrt(k)
    return r * r == k


if __name__ == "__main__":
    rng = random.Random(452)
    for n in [10 ** 2, 10 ** 3, 10 ** 4]:
        full = T_gated(n, lambda k: True)
        per3 = T_gated(n, lambda k: k % 3 == 0)
        bern = T_gated(n, lambda k: rng.random() < 0.3)
        sq = T_gated(n, is_square)
        print(f"n={n}: full T/n={full / n:.4f}  period-3 T/(3n)={per3 / (3 * n):.4f}  "
              f"Bernoulli(0.3) T/(n/0.3)={bern * 0.3 / n:.4f}  squares T/n^2={sq / n ** 2:.4f}  log_n T(squares)={math.log(sq) / math.log(n):.4f}")
    print("finite K = {0..99}, n=1e3: x after K:", end=" ")
    x = 1e-3
    for _ in range(100):
        x += x * x
    print(f"{x:.6e} (frozen thereafter: T = inf)")
