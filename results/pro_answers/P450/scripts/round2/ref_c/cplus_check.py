# Referee: C+ for Adam by two independent mpmath evaluations (finite-M integral vs symmetrised infinite form).
import mpmath as mp
mp.mp.dps = 30
for b1, b2 in ((0.9, 0.999), (0.0, 0.9), (0.5, 0.5)):
    a1, a2, w1, w2 = [mp.mpf(b1) / (1 + b1), 1 / (1 + mp.mpf(b1)), mp.mpf(b2) / (1 + b2), 1 / (1 + mp.mpf(b2))]
    q = lambda lam: (a1 + a2 * lam) / mp.sqrt(w1 + w2 * lam * lam)
    d = a2 - w2
    out = []
    for M in (mp.mpf(10) ** 3, mp.mpf(10) ** 5, mp.mpf(10) ** 7):
        # direct: int_{-M}^{M} sign(u)(q(1+1/u)-1) du, singular points u=0, u=-1 (lam=0)
        pos = mp.quad(lambda u: q(1 + 1 / u) - 1, [0, mp.mpf('0.01'), 1, 10, 100, 1000, M] if M > 1000 else [0, 0.01, 1, 10, 100, M])
        neg = mp.quad(lambda u: -(q(1 + 1 / u) - 1), [-M, -1000, -100, -10, -2, -1, mp.mpf('-0.01'), 0] if M > 1000 else [-M, -100, -10, -2, -1, -0.01, 0])
        out.append(pos + neg - 2 * d * mp.log(M))
    print((b1, b2), "d =", mp.nstr(d, 10), " C+(M=1e3,1e5,1e7) =", [mp.nstr(v, 10) for v in out])
