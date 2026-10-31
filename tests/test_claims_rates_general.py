"""Area RatesGeneral: the non-asymptotic master theorem for NETSOR⊤+ programs and the executed T-step training,
tensor_engine/claims/rates_general.py (`netsor_master_rate`, `netsor_mlp_t_steps_rate`, their witnesses).

The tail constants are astronomically loose (A ~ 1e14 .. 10^(6.4e7)): the bound is trivially satisfied at every
measurable width, so the numerics check what is not trivial:
  * the claim's evaluator (`_mirror`, via `Claim.evaluate`) against an independent transcription of Defs.lean (named
    records, one function per def, written from the Lean text) on random programs, and every magnitude quoted in the
    claims' prose against the evaluator (rounded to the quoted digits);
  * the 3-instruction witness g0 = W 1, g1 = Wᵀ 1, g2 = W g1 on the executed ops (`torch_ops.linear`): the empirical
    mean of g2 is ||Wᵀ 1||²/n² = χ²_n/n, so it tends to E Z2 = 1 (the Ż term; the Gaussian-independence answer is 0)
    with error² of mean 2/n, and the error decays like n^-1/2;
  * the T = 1 training witness (act = id, ℓ(f) = (f − y)²/2, μP SGD with lr η n on the executed ops, torch autograd, equal
    to the update rule of `Programs.GenX.netStep*`): f_1 → 3 η y with the error decaying like n^-1/2.
Rate checks fit the log-log slope of the rms error over the widths and require it inside the central 99.9% band of
its permutation null (the normalised errors √n·e, exchangeable across widths exactly when the decay is n^-1/2); the
band is shown to exclude n^-1 and n^0 decay.
"""
import math
import re
from functools import lru_cache
from statistics import NormalDist
from typing import NamedTuple

import numpy as np
import pytest
import torch
from mpmath import log10, mp, mpf, sqrt as msqrt

from tensor_engine import torch_ops
from tensor_engine.claims import rates_general as rg

# ---- an independent transcription of formal/TensorEngine/Proofs/RatesGeneral/Defs.lean --------------------------------


class RC(NamedTuple):
    A: object
    B: object


class QC(NamedTuple):
    L: object
    p: int
    g: int


def _rAdd(x, y): return RC(4 * (x.A + y.A), x.B + y.B)
def _rSum(m, x): return RC(mpf(m) ** 3 * x.A, m * x.B)
def _rMul(x, y, cb, db): return RC(4 * (x.A * (1 + db) ** 2 + y.A * cb ** 2), x.B + 2 * y.B + y.A)
def _rInv(x, lam): return RC(4 * x.A / lam ** 4, 4 * x.A / lam ** 2 + 2 * x.B)
def _rSqrt(x, lam): return RC(x.A / lam ** 2, x.B)
def _rMax(x, y): return RC(max(x.A, y.A), max(x.B, y.B))
def _rScale(m, x): return RC(m * x.A, m * x.B)
def _rUnion(x, y): return RC(x.A + y.A, x.B + y.B)


_COORD = QC(mpf(1), 0, 1)


def _qPar(th): return QC(th + 1, 0, 0)
def _qAdd(x, y): return QC(x.L + y.L, max(x.p, y.p), max(x.g, y.g))
def _qMul(x, y): return QC(2 * x.L * y.L, max(x.g + y.p, y.g + x.p), x.g + y.g)
def _qSum(m, x): return QC(m * x.L, x.p, x.g)
def _qSmul(c, x): return QC(abs(c) * x.L, x.p, x.g)
def _qMax(x, y): return QC(max(x.L, y.L), max(x.p, y.p), max(x.g, y.g))
def _qComp(lp, pp, x): return QC(lp * (1 + 2 * x.L) ** (pp + 1), x.g * pp + x.p, x.g * (pp + 1))
def _qCompQ(c, x): return QC(c.L * (1 + 2 * x.L) ** max(c.p + 1, c.g), x.g * c.p + x.p, x.g * c.g)
def _qBdd(kap, x): return QC(kap * (1 + x.L), x.p, 0)
def _gm(m, q): return 4 * (mpf(m) + 1) ** (q + 1) * math.factorial(q)
def _iBd(m, c): return c.L * _gm(m, c.g)
def _upTo(f, k): return max(f(a) for a in range(k + 1))


def _qUpTo(c, k):
    out = c(0)
    for a in range(1, k + 1):
        out = _qMax(out, c(a))
    return out


def _rLLN(m, c, r):
    return RC(4 * c.L ** 2 * (2 ** c.p * _gm(m, c.p) + 1) ** 2 * r.A + 4 * c.L ** 2 * _gm(m, 2 * c.g),
              r.A + 2 * r.B + mpf(4) ** c.p * _gm(m, 2 * c.p))


def _rDiag(m, c, r0, lam):
    return RC(4 * c.L ** 2 * (mpf(4) ** c.p * _gm(m, 2 * c.p) + 1) * r0.A + 4 * c.L ** 4 * _gm(m, 4 * c.g) / lam ** 2,
              r0.A + 2 * r0.B + mpf(16) ** c.p * _gm(m, 4 * c.p))


def _rChol(g, lam, th, j):
    if j == 0:
        return RC(mpf(0), mpf(0))
    c = _rChol(g, lam, th, j - 1)
    num = _rAdd(g, _rSum(j - 1, _rMul(c, c, th, th)))
    root = _rSqrt(num, lam)
    return _rMax(c, _rMax(root, _rMul(num, _rInv(root, lam), th ** 2, 1 / lam)))


class _Program:
    """qSt, qGram, ..., rPar, rTest, rMom of Defs.lean (sigma, cphi, cpsi: instruction index -> value)."""

    def __init__(self, sigma, cphi, cpsi, lam, th, cm):
        self.sigma, self.cphi, self.cpsi = sigma, cphi, cpsi
        self.lam, self.th, self.cm = mpf(lam), mpf(th), cm
        self.qSt = lru_cache(None)(self._qSt)
        self.rPar = lru_cache(None)(self._rPar)

    def qRowA(self, k, x): return _qAdd(_COORD, _qSum(min(k, self.cm), _qMul(_qPar(self.th), x)))

    def qRowGam(self, k, x):
        par = _qPar(self.th)
        return _qMul(par, _qAdd(_qMul(par, self.qRowA(k, x)), _qSum(min(k, self.cm), _qMul(par, x))))

    def qNewG(self, k, x):
        par, m = _qPar(self.th), min(k, self.cm)
        return _qAdd(_qAdd(_qSum(m, _qMul(par, self.qRowGam(k, x))), _qMul(par, self.qRowA(k, x))),
                     _qSum(m, _qMul(par, x)))

    def qInp(self, k, x):
        return _qSmul(_upTo(lambda a: abs(self.sigma(a)), k), _qCompQ(_qUpTo(self.cphi, k), x))

    def qRes(self, k, x): return _qAdd(self.qInp(k, x), _qSum(min(k, self.cm), _qMul(_qPar(self.th), x)))
    def qNewD(self, k, x): return _qMul(_qPar(self.th), self.qRes(k, x))

    def _qSt(self, k):
        if k == 0:
            return QC(mpf(0), 0, 0)
        x = self.qSt(k - 1)
        return _qMax(x, _qMax(self.qNewG(k - 1, x), self.qNewD(k - 1, x)))

    def qGram(self, k):
        i = self.qInp(k, self.qSt(k))
        return _qMul(i, i)

    def qZd(self, k):
        x = self.qSt(k)
        a = self.qRowA(k, x)
        return _qMax(_qMul(a, self.qInp(k, x)), _qMul(a, x))

    def qHs(self, k): return _qMul(self.qSt(k), _COORD)
    def qMom(self, k): return _qCompQ(self.cpsi(k), self.qSt(k))

    def _rPar(self, k1):
        if k1 == 0:
            return RC(mpf(0), mpf(0))
        k = k1 - 1
        r = self.rPar(k)
        chol = _rChol(_rLLN(k + 1, self.qGram(k), r), self.lam, self.th, min(k + 1, self.cm))
        diag = _rDiag(k + 1, self.qRes(k, self.qSt(k)), _rUnion(r, _rScale(min(k, self.cm), chol)), self.lam)
        z = _rLLN(k + 1, self.qZd(k), r)
        c = _rAdd(z, _rSum(min(k, self.cm), _rMul(chol, z, self.th, _iBd(k, self.qZd(k)))))
        row = _rUnion(_rMax(chol, diag), _rUnion(_rLLN(k + 1, self.qHs(k), r), c))
        return _rUnion(r, _rUnion(_rScale(min(k + 1, self.cm), row),
                                  _rUnion(_rInv(chol, self.lam), _rLLN(k + 1, self.qMom(k), r))))

    def rTest(self, K, lf, pf): return _rLLN(K, _qComp(mpf(lf), pf, self.qSt(K)), self.rPar(K))
    def rMom(self, K): return _rMax(self.rPar(K), _rLLN(K, self.qMom(K), self.rPar(K)))


def _thBd(sigma, cphi, cpsi, lam, cm, K):
    """cphi, cpsi: Θ -> (instruction index -> QC)."""
    th = mpf(0)
    for k in range(K):
        p = _Program(sigma, cphi(th), cpsi(th), lam, th, cm)
        ig = _iBd(k, p.qGram(k))
        th = max(th, 1 / mpf(lam), msqrt(ig), _iBd(k, p.qZd(k)) * (1 + cm * msqrt(ig)), _iBd(k, p.qMom(k)))
    return th


def _tH1(kap, eta, th, T, t):
    if t == 0:
        return _COORD
    x = _tH1(kap, eta, th, T, t - 1)
    lip = _qComp(kap, 0, x)
    inner = _qSmul(eta, _qAdd(_COORD, _qSmul(eta, _qSum(T, _qMul(_qPar(th), lip)))))
    return _qMax(x, _qAdd(x, _qMul(inner, _qBdd(kap, x))))


def _tV(kap, eta, th, T, x):
    return _qAdd(_COORD, _qSmul(eta, _qSum(T, _qMul(_qComp(kap, 0, _qPar(th)), _qComp(kap, 0, x)))))


def _tH2(kap, eta, th, T, t):
    if t == 0:
        return _COORD
    x = _tH2(kap, eta, th, T, t - 1)
    dl = _qComp(kap, 0, _qPar(th))
    step = _qSum(T, _qMul(_qPar(th), _qMul(_qMul(dl, _tV(kap, eta, th, T, x)), _qBdd(kap, x))))
    return _qMax(x, _qAdd(_COORD, _qSmul(eta, step)))


def _tD2(kap, eta, th, T):
    h2 = _tH2(kap, eta, th, T, T)
    return _qMul(_qMul(_qComp(kap, 0, _qPar(th)), _tV(kap, eta, th, T, h2)), _qBdd(kap, h2))


def _tPhiC(kap, eta, th, T):
    kap, eta, th = mpf(kap), mpf(eta), mpf(th)
    return _qMax(QC(mpf(1), 0, 0), _qMax(_qComp(kap, 0, _tH1(kap, eta, th, T, T + 1)), _tD2(kap, eta, th, T)))


def _tPsiC(kap, eta, th, T):
    kap, eta, th = mpf(kap), mpf(eta), mpf(th)
    a = _qComp(kap, 0, _tH1(kap, eta, th, T, T + 1))
    h2 = _tH2(kap, eta, th, T, T)
    d = _tD2(kap, eta, th, T)
    return _qMax(_qMul(a, a), _qMax(_qMul(_tV(kap, eta, th, T, h2), _qComp(kap, 0, h2)), _qMul(d, d)))


# ---- the claim's evaluator against the transcription and against its own prose ----------------------------------------

_WITNESS_CM = 2          # W forward on instructions 0, 2: the largest class of the 3-instruction witness
_T1_CM, _T1_K = 2, 12    # the T = 1 training program: tK 1 = 12 instructions, W used forward at 3 and 8
mp.dps = 30


def _evaluate(sigma, cphi, cpsi, lam, theta, cm, K, test=(1, 1)):
    """The claim's evaluator through `Claim.evaluate`, constants as tuples, results as RC."""
    out = rg.NETSOR_MASTER_RATE.evaluate(sigma=sigma, cphi=lambda a: tuple(cphi(a)), cpsi=lambda a: tuple(cpsi(a)),
                                         lam=lam, theta=theta, cm=cm, K=K, test=test)
    return {name: RC(*value) for name, value in out.items()}


def _close(x, y):
    """Both sides evaluate the same recursion at 30 digits: they differ only by rounding (10^-25 relative)."""
    return abs(x - y) <= mpf(10) ** -25 * abs(y)


def test_evaluator_equals_independent_transcription():
    """_mirror (tuples, one loop over instructions) vs the transcription of Defs.lean, on random programs."""
    rng = np.random.default_rng(3)
    for _ in range(12):
        K, cm = int(rng.integers(1, 6)), int(rng.integers(1, 4))
        lam, th = float(rng.uniform(0.3, 1.5)), float(rng.uniform(0.5, 3))
        sig = rng.uniform(0.5, 2, size=K + 1)
        lc, pc, gc = rng.uniform(0.5, 3, size=K + 1), rng.integers(0, 3, size=K + 1), rng.integers(0, 3, size=K + 1)
        lc2, pc2, gc2 = rng.uniform(0.5, 3, size=K + 1), rng.integers(0, 3, size=K + 1), rng.integers(0, 3, size=K + 1)
        cphi = lambda a: QC(mpf(float(lc[a])), int(pc[a]), int(gc[a]))
        cpsi = lambda a: QC(mpf(float(lc2[a])), int(pc2[a]), int(gc2[a]))
        test = (float(rng.uniform(0.5, 2)), int(rng.integers(0, 3)))
        got = _evaluate(lambda a: float(sig[a]), cphi, cpsi, lam, th, cm, K, test)
        prog = _Program(lambda a: float(sig[a]), cphi, cpsi, lam, th, cm)
        for name, want in (("rPar", prog.rPar(K)), ("rTest", prog.rTest(K, *test)), ("rMom", prog.rMom(K))):
            assert _close(got[name].A, want.A) and _close(got[name].B, want.B), (name, K, cm, got[name], want)


def _quoted(text, pattern):
    """The one quoted magnitude matching pattern (whitespace normalised): N of `1eN`, or `d.ddeN` of `10^(d.ddeN)`."""
    hits = re.findall(pattern, " ".join(text.split()))
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


def _exponent_agrees(quoted, value):
    """log10 value rounds to the quoted exponent of `1eN`."""
    return round(value) == int(quoted)


def _power_agrees(quoted, value):
    """`10^(m e N)`: the exponent `value` printed with the quoted number of digits equals the quote."""
    return f"{float(value):.{len(quoted.split('e')[0].split('.')[1])}e}" == f"{float(quoted):.{len(quoted.split('e')[0].split('.')[1])}e}"


@lru_cache(None)
def _magnitudes():
    one = _Program(lambda a: 1, lambda a: _COORD, lambda a: _COORD, 1, 1, 1)
    three = _Program(lambda a: 1, lambda a: _COORD, lambda a: _COORD, 1, 1, _WITNESS_CM)
    th3 = _thBd(lambda a: 1, lambda t: (lambda a: _COORD), lambda t: (lambda a: _COORD), 1, _WITNESS_CM, 3)
    t1 = _Program(lambda a: 1, lambda a: _tPhiC(1, 1, 3, 1), lambda a: _tPsiC(1, 1, 3, 1), 1, 3, _T1_CM)
    thT = _thBd(lambda a: 1, lambda t: (lambda a, c=_tPhiC(1, 1, t, 1): c), lambda t: (lambda a, c=_tPsiC(1, 1, t, 1): c),
                1, _T1_CM, _T1_K)
    t1b = _Program(lambda a: 1, lambda a: _tPhiC(1, 1, thT, 1), lambda a: _tPsiC(1, 1, thT, 1), 1, thT, _T1_CM)
    return {"K=1": log10(one.rTest(1, 1, 1).A), "K=3": log10(three.rTest(3, 1, 1).A), "thBd K=3": log10(th3),
            "T=1": log10(t1.rMom(_T1_K).A), "T=1 thBd": log10(t1b.rMom(_T1_K).A), "thBd T=1": log10(thT)}


def test_quoted_magnitudes_are_the_evaluator_values():
    """Every magnitude quoted in the claims' prose is log10 of the transcription's A, to the quoted digits."""
    m = _magnitudes()
    doc, mr, lp = rg.__doc__, rg.NETSOR_MASTER_RATE, rg.NETSOR_LIMIT_PARAM_BOUND
    tr, mw = rg.NETSOR_MLP_T_STEPS_RATE, rg.NETSOR_MASTER_RATE_WITNESS
    checks = [
        (_exponent_agrees, _quoted(doc, r"A ~ 1e(\d+) for one instruction"), m["K=1"]),
        (_exponent_agrees, _quoted(doc, r"~1e(\d+) for the 3-instruction witness"), m["K=3"]),
        (_power_agrees, _quoted(doc, r"~10\^\(([\d.]+e\d+)\) for one SGD step"), m["T=1"]),
        (_exponent_agrees, _quoted(mr.used_by, r"n ≳ 1e(\d+)/\(t² δ\) \(one instruction\)"), m["K=1"]),
        (_exponent_agrees, _quoted(mr.used_by, r"to 1e(\d+)/\(t² δ\) \(the 3-instruction witness\)"), m["K=3"]),
        (_exponent_agrees, _quoted(lp.statement, r"\(1e(\d+) for the 3-instruction witness"), m["thBd K=3"]),
        (_power_agrees, _quoted(tr.statement, r"The constant is 10\^\(([\d.]+e\d+)\) at T = 1 with Θ = 3"), m["T=1"]),
        (_power_agrees, _quoted(tr.statement, r"and 10\^\(([\d.]+e\d+)\) with Θ = `thBd`"), m["T=1 thBd"]),
        (_exponent_agrees, _quoted(mw.statement, r"\(A ~ 1e(\d+)\)"), m["K=3"]),
    ]
    for agrees, quoted, value in checks:
        assert agrees(quoted, value), (quoted, value, m)


# ---- the executed witnesses --------------------------------------------------------------------------------------------

_Z = NormalDist().inv_cdf(1 - 0.0005 / 2)       # central 99.95% of the null


def _slope(widths, errs):
    """Log-log slope of the rms error over the widths; errs: (widths, seeds)."""
    rms = np.sqrt((errs ** 2).mean(axis=1))
    return np.polyfit(np.log(widths), np.log(rms), 1)[0]


def _null_band(widths, errs, reps=4000, seed=0):
    """Central 99.9% of the slope when the normalised errors √n·e are exchangeable across widths (the n^-1/2 law,
    whatever the shape): permute the pooled normalised errors over the (width, seed) cells."""
    rng = np.random.default_rng(seed)
    z = errs * np.sqrt(np.asarray(widths, float))[:, None]
    flat, scale = z.ravel(), 1 / np.sqrt(np.asarray(widths, float))
    slopes = np.empty(reps)
    for r in range(reps):
        slopes[r] = _slope(widths, rng.permutation(flat).reshape(z.shape) * scale[:, None])
    return np.quantile(slopes, [0.0005, 0.9995])


def test_slope_band_excludes_other_decays():
    """The detector fires: errors decaying like n^-1 or not at all lie outside the band of their own null."""
    rng = np.random.default_rng(1)
    widths = (64, 128, 256, 512, 1024, 2048, 4096)
    for decay in (-1.0, 0.0, -0.5):
        errs = np.array([n ** decay * rng.standard_normal(30) for n in widths])
        lo, hi = _null_band(widths, errs, reps=1000)
        assert (lo <= _slope(widths, errs) <= hi) == (decay == -0.5), (decay, lo, hi, _slope(widths, errs))


def _gaussian_mean_errors(widths, seeds):
    """Executed 3-instruction witness (g0 = W 1 is not read by the statistic): (1/n) Σ_i g2_i − 1 per (width, seed)."""
    errs = np.empty((len(widths), seeds))
    for a, n in enumerate(widths):
        for s in range(seeds):
            gen = torch.Generator().manual_seed(7919 * n + s)
            w = torch.randn(n, n, generator=gen, dtype=torch.float64)
            one = torch.ones(n, dtype=torch.float64)
            fac = 1 / math.sqrt(n)
            g1 = torch_ops.linear(one, w, 1, 1, factor=fac, transpose=True)
            g2 = torch_ops.linear(g1, w, 1, 1, factor=fac)
            errs[a, s] = float(g2.mean()) - 1.0
    return errs


@pytest.mark.slow
def test_witness_z2_mean_tends_to_one_at_rate_n_minus_half():
    """netsor_master_rate_witness: E Z2 = 1 (the Ż term) and the executed mean of g2 = χ²_n/n has error² of mean 2/n;
    the bound (A ~ 1e115) is above every measured frequency, trivially: P(|X − 1| ≥ t) <= 1 < A/(n t²) at these n."""
    widths, seeds = (64, 128, 256, 512, 1024, 2048, 4096), 30
    errs = _gaussian_mean_errors(widths, seeds)
    # the limit is 1 and not 0: n e² has mean 2 (Var χ²_n/n = 2/n); pooled over 210 cells, sd of n e² is 2√2
    ne2 = (errs ** 2) * np.asarray(widths, float)[:, None]
    assert abs(ne2.mean() - 2.0) <= _Z * 2 * math.sqrt(2) / math.sqrt(ne2.size), ne2.mean()
    # the decay is n^-1/2
    lo, hi = _null_band(widths, errs)
    slope = _slope(widths, errs)
    assert lo <= slope <= hi, (slope, lo, hi)
    # the bound at the measured deviations: frequency <= A/(n t²) + B/n (both sides read through the evaluator)
    consts = _evaluate(lambda a: 1, lambda a: _COORD, lambda a: _COORD, 1, 1, _WITNESS_CM, 3)["rTest"]
    for a, n in enumerate(widths):
        for t in np.quantile(np.abs(errs[a]), [0.1, 0.5, 0.9]):
            freq = float((np.abs(errs[a]) >= t).mean())
            assert freq <= min(1, float(consts.A / (n * mpf(float(t)) ** 2) + consts.B / n)), (n, t, freq)


def _train_step_numpy(u, w, v, y, eta, n):
    """The update rule of `Programs.GenX.netStepU/W/V` for act = id, dact = 1, dl f = f − y on x = (1, 0), lr η n."""
    h1 = u
    h2 = w @ h1 / math.sqrt(n)
    f = (v * h2).sum() / n
    delta2 = (f - y) * v
    dx1 = w.T @ delta2 / math.sqrt(n)
    grad_u = dx1 / n
    grad_w = np.outer(delta2, h1) / (n * math.sqrt(n))
    grad_v = (f - y) * h2 / n
    return u - eta * n * grad_u, w - eta * n * grad_w, v - eta * n * grad_v


def _train_f1(n, seed, y, eta, check):
    """f_1 of the T = 1 witness on the executed ops: U = [g0, 0], W, v = g1 (iid N(0, 1)), one μP SGD step on
    ℓ(f) = (f − y)²/2 by torch autograd (lr η n); `check`: the same step by the update rule of the Lean program."""
    gen = torch.Generator().manual_seed(104729 * n + seed)
    u = torch.randn(n, generator=gen, dtype=torch.float64)
    w = torch.randn(n, n, generator=gen, dtype=torch.float64)
    v = torch.randn(n, generator=gen, dtype=torch.float64)

    def forward(u, w, v):
        h1 = torch_ops.linear(torch.tensor([1.0, 0.0], dtype=torch.float64), torch.stack([u, torch.zeros_like(u)], 1),
                              1, 1, factor=1.0)
        h2 = torch_ops.linear(h1, w, 1, 1, factor=1 / math.sqrt(n))
        return torch_ops.linear(h2, v[None, :], 1, 1, factor=1 / n)[0]

    params = [p.clone().requires_grad_(True) for p in (u, w, v)]
    loss = (forward(*params) - y) ** 2 / 2
    loss.backward()
    u1, w1, v1 = (p.detach() - eta * n * p.grad for p in params)
    if check:
        for got, want in zip((u1, w1, v1), _train_step_numpy(u.numpy(), w.numpy(), v.numpy(), y, eta, n)):
            assert np.allclose(got.numpy(), want, rtol=1e-9, atol=1e-12)
    return float(forward(u1, w1, v1))


@pytest.mark.slow
def test_t1_training_witness_output_tends_to_3_eta_y_at_rate_n_minus_half():
    """netsor_mlp_t_steps_rate_witness: the executed step is the Lean update rule, f_1 → 3 η y (one η y per trained
    layer) with error decaying like n^-1/2; the bound (A ~ 10^(6.4e7)) is trivially above every frequency."""
    widths, seeds = (64, 128, 256, 512, 1024, 2048), 30
    for y, eta in ((1.0, 1.0), (-0.7, 0.4)):
        limit = 3 * eta * y
        errs = np.empty((len(widths), seeds))
        for a, n in enumerate(widths):
            for s in range(seeds):
                errs[a, s] = _train_f1(n, s, y, eta, check=(n == 64 and s < 3)) - limit
        z = errs * np.sqrt(np.asarray(widths, float))[:, None]
        # the limit is 3 η y: the pooled normalised error has mean 0 up to its sampling error (the bias is O(n^-1/2))
        assert abs(z.mean()) <= _Z * z.std(ddof=1) / math.sqrt(z.size), (y, eta, z.mean(), z.std())
        lo, hi = _null_band(widths, errs)
        slope = _slope(widths, errs)
        assert lo <= slope <= hi, (y, eta, slope, lo, hi)
        kap, lam = max(1.0, abs(y)), min(1, abs(y), abs(eta * y))
        theta = max(1, abs(y), 1 / abs(y), 3 * abs(eta * y), y ** 2 * abs(1 - 3 * eta))      # the witness's Θ
        consts = _evaluate(lambda a: 1, lambda a: _tPhiC(kap, eta, theta, 1), lambda a: _tPsiC(kap, eta, theta, 1),
                           lam, theta, _T1_CM, _T1_K)["rMom"]
        for a, n in enumerate(widths):
            for t in np.quantile(np.abs(errs[a]), [0.1, 0.5, 0.9]):
                freq = float((np.abs(errs[a]) >= t).mean())
                assert freq <= min(1, float(consts.A / (n * mpf(float(t)) ** 2) + consts.B / n)), (n, t, freq)
