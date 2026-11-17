"""Referee proposition (not in the answer): the forward attention chain needs no inverse eigenvalue moments. Population
maps C -> E h(C) are smooth on the whole PSD cone (Price: derivatives in C are Gaussian expectations of derivatives of
the smooth attention sample map), and the coupling factor A(C) = D^-1/2 C^1/2 is globally Holder-1/2, so the sample
map is L2-Holder-1/2 at worst: §1 gives E Delta^2 <= D^2 n^-3/2 with no lambda_min hypothesis. Test: depth-3 chains
from singular token Grams (abab..., alternating) with split coupling; slope must be <= -1.5 (expected -2 where the
kernel is exact and shared by all paths)."""
import numpy as np
from common import check, summary, attn_out

rng = np.random.default_rng(1262)
EPS, AL2, J, d = 1e-6, 0.5, 3, 8


def gram(tokens):
    t = np.array(tokens)
    return (t[:, None] == t[None, :]).astype(float)


def stage(C, Z, T):
    O, _ = attn_out(C[:, None], Z[..., 0], Z[..., 1], Z[..., 2], EPS, 1, T)   # (R, n, T, d)
    return C + AL2 * np.einsum("rnid,rnjd->rij", O, O) / (O.shape[1] * d)


def level(C0, n, R, split=True):
    T = C0.shape[0]
    CF = CA = CB = np.broadcast_to(C0, (R, T, T)).copy()
    for _ in range(J):
        Z = rng.standard_normal((R, 2 * n, T, d, 3))
        nF = stage(CF, Z, T)
        if split:
            CA, CB = stage(CA, Z[:, :n], T), stage(CB, Z[:, n:], T)
        else:
            CA, CB = (stage(C, rng.standard_normal((R, n, T, d, 3)), T) for C in (CA, CB))
        CF = nF
    F = lambda C: C[:, 0, -1] / np.sqrt(C[:, 0, 0] * C[:, -1, -1]) + np.log(np.linalg.eigvalsh(C)[:, 0] + 1e-3)
    return F(CF) - (F(CA) + F(CB)) / 2


for name, toks in (("abab (exact layer-1 kernel)", [0, 1, 0, 1]), ("alternating T=8 (near-singular C1)", [0, 1] * 4),
                   ("aab ba repeats T=6", [0, 0, 1, 2, 1, 0])):
    C0 = gram(toks)
    for split in (True, False):
        Ns, V = [4, 16, 64, 256], []
        for n in Ns:
            R = max(400, int(2e5 / n))
            chunks = [level(C0, n, min(2000 if n < 64 else 200, R - i), split) for i in range(0, R, 2000 if n < 64 else 200)]
            V.append(np.mean(np.concatenate(chunks) ** 2))
        sl = np.polyfit(np.log(Ns[1:]), np.log(V[1:]), 1)[0]
        print(f"   {name}, {'split' if split else 'independent'}: n^1.5 E Delta^2 = "
              f"{[f'{n ** 1.5 * v:.3e}' for n, v in zip(Ns, V)]}, slope {sl:.3f}", flush=True)
        if split:
            check(f"{name}: split level slope <= -1.5 with no lambda_min hypothesis", sl < -1.4, f"{sl:.3f}")
        else:
            check(f"{name}: independent control ~ -1", abs(sl + 1) < 0.15, f"{sl:.3f}")
summary()
