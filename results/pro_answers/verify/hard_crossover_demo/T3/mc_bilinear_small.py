import mc_bilinear as B
for label, args in (("isotropic", (64, 48, 24, 0.0, 0.0)), ("shared .3", (64, 48, 24, 0.3, 0.0))):
    S, E, lam = B.setup(*args, 1)
    Ta, Tb, Tc, Td = B.terms(S, E, lam, 400000, 2)
    for m, n in ((8, 8), (4, 4), (16, 16)):
        got, se = B.mc(S, E, lam, m, n, 6000, 99)
        a = m * n * Ta
        law = (a + m * n * (n - 1) * Tb + m * (m - 1) * n * Tc + m * (m - 1) * n * (n - 1) * Td) / a
        print(f"{label} m={m} n={n}: MC {got/a:.4f} ± {se/a:.4f}  4-term law {law:.4f}")
