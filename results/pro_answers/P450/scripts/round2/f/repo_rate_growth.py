"""Port of the tail-constant recursion of the repo's `netsor_master_rate`
(formal/TensorEngine/Proofs/RatesGeneral/Defs.lean: qSt, rPar, rTest) to measure how log10 A_K grows with the
number K of instructions. Parameters favour small constants: sigma = 1, Lipschitz phi (QC(1,0,1)), Theta = 1,
lam = 1/2; cm (max uses of one matrix class) is either fixed or grows with K (SGD reuses each matrix every step)."""
import math
from mpmath import mp, mpf, log10, factorial

mp.dps = 30


def rc(A, B): return (mpf(A), mpf(B))
def rAdd(x, y): return (4 * (x[0] + y[0]), x[1] + y[1])
def rSum(m, x): return (mpf(m) ** 3 * x[0], m * x[1])
def rMul(x, y, Cb, Db): return (4 * (x[0] * (1 + Db) ** 2 + y[0] * Cb ** 2), x[1] + 2 * y[1] + y[0])
def rInv(x, lam): return (4 * x[0] / lam ** 4, 4 * x[0] / lam ** 2 + 2 * x[1])
def rSqrt(x, lam): return (x[0] / lam ** 2, x[1])
def rMax(x, y): return (max(x[0], y[0]), max(x[1], y[1]))
def rScale(m, x): return (m * x[0], m * x[1])
def rUnion(x, y): return (x[0] + y[0], x[1] + y[1])

def qAdd(x, y): return (x[0] + y[0], max(x[1], y[1]), max(x[2], y[2]))
def qMul(x, y): return (2 * x[0] * y[0], max(x[2] + y[1], y[2] + x[1]), x[2] + y[2])
def qSum(m, x): return (m * x[0], x[1], x[2])
def qSmul(c, x): return (abs(c) * x[0], x[1], x[2])
def qMax(x, y): return (max(x[0], y[0]), max(x[1], y[1]), max(x[2], y[2]))
def qComp(Lp, pp, x): return (Lp * (1 + 2 * x[0]) ** (pp + 1), x[2] * pp + x[1], x[2] * (pp + 1))
def qCompQ(c, x): return (c[0] * (1 + 2 * x[0]) ** max(c[1] + 1, c[2]), x[2] * c[1] + x[1], x[2] * c[2])
def gm(m, q): return 4 * mpf(m + 1) ** (q + 1) * factorial(q)
def rLLN(m, c, R):
    L, p, g = c
    return (4 * L ** 2 * (2 ** p * gm(m, p) + 1) ** 2 * R[0] + 4 * L ** 2 * gm(m, 2 * g),
            R[0] + 2 * R[1] + 4 ** p * gm(m, 2 * p))
def rDiag(m, c, R0, lam):
    L, p, g = c
    return (4 * L ** 2 * (4 ** p * gm(m, 2 * p) + 1) * R0[0] + 4 * L ** 4 * gm(m, 4 * g) / lam ** 2,
            R0[0] + 2 * R0[1] + 16 ** p * gm(m, 4 * p))
def iBd(m, c): return c[0] * gm(m, c[2])


def run(K, cm_of, Th=mpf(1), lam=mpf(1) / 2):
    sig, cphi, cpsi = 1, (mpf(1), 0, 1), (mpf(1), 0, 1)
    qCoord, qPar = (mpf(1), 0, 1), (Th + 1, 0, 0)
    cm = cm_of(K)
    m_ = lambda k: min(k, cm)
    rowA = lambda k, x: qAdd(qCoord, qSum(m_(k), qMul(qPar, x)))
    rowGam = lambda k, x: qMul(qPar, qAdd(qMul(qPar, rowA(k, x)), qSum(m_(k), qMul(qPar, x))))
    newG = lambda k, x: qAdd(qAdd(qSum(m_(k), qMul(qPar, rowGam(k, x))), qMul(qPar, rowA(k, x))),
                             qSum(m_(k), qMul(qPar, x)))
    inp = lambda k, x: qSmul(sig, qCompQ(cphi, x))
    res = lambda k, x: qAdd(inp(k, x), qSum(m_(k), qMul(qPar, x)))
    newD = lambda k, x: qMul(qPar, qAdd(inp(k, x), qSum(m_(k), qMul(qPar, x))))
    St = [(mpf(0), 0, 0)]
    for k in range(K):
        x = St[k]
        St.append(qMax(x, qMax(newG(k, x), newD(k, x))))

    def chol(g, depth):
        c = rc(0, 0)
        for j in range(depth):
            inner = rAdd(g, rSum(j, rMul(c, c, Th, Th)))
            c = rMax(c, rMax(rSqrt(inner, lam), rMul(inner, rInv(rSqrt(inner, lam), lam), Th ** 2, 1 / lam)))
        return c

    R = rc(0, 0)
    for k in range(K):
        x = St[k]
        gram = qMul(inp(k, x), inp(k, x))
        zd = qMax(qMul(rowA(k, x), inp(k, x)), qMul(rowA(k, x), x))
        hs = qMul(x, qCoord)
        mom = qCompQ(cpsi, x)
        L = chol(rLLN(k + 1, gram, R), min(k + 1, cm))
        D = rDiag(k + 1, res(k, x), rUnion(R, rScale(m_(k), L)), lam)
        z = rLLN(k + 1, zd, R)
        R = rUnion(R, rUnion(rScale(min(k + 1, cm), rUnion(rMax(L, D), rUnion(rLLN(k + 1, hs, R),
                 rAdd(z, rSum(m_(k), rMul(L, z, Th, iBd(k, zd))))))), rUnion(rInv(L, lam), rLLN(k + 1, mom, R))))
    test = rLLN(K, qComp(mpf(1), 1, St[K]), R)
    return St[K][0], test[0]


if __name__ == "__main__":
    for name, cm_of in [("cm=2", lambda K: 2), ("cm=K", lambda K: K)]:
        prev = None
        print(name)
        for K in range(1, 13):
            L, A = run(K, cm_of)
            la = float(log10(A))
            d2 = "" if prev is None else f"  Δ={la - prev:9.1f}"
            print(f"  K={K:2d}  log10 L(qSt)={float(log10(L)):8.1f}  log10 A_K={la:10.1f}  log10A/K^2={la / K**2:7.2f}{d2}")
            prev = la
