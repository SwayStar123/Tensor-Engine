"""Task 3: adversarial search for a violation of the majorants  Z2 >= |h(X; C^ + E, Delta)|  on the two boxes.

For a target entry (u, v) and a test (numerator / denominator), ascends log(num/den) over
  X      (x_t = exp(lambda_t) y_t: directions and log-norms free, so norms may run to extremes),
  Delta  = e * tanh(sym alpha)   (in the Delta-box),      E = e * tanh(sym beta)   (C = C^ + E in the C-box),
with Adam; then also evaluates the sign corners sign(Delta), sign(E), and the exact supremum over E at fixed
(X, Delta) (h is linear in C).  Gradients of Z2_Q use a copy of qcalc with sqrt(x) -> sqrt(x + 1e-30) (the original
has a NaN gradient at the first position of a row); EVERY reported ratio is evaluated with the provers' unmodified
modules.  A ratio > 1 + 1e-9 is a counterexample (saved with its seed).

Tests ('claimed' = stated in kcalc Thm 5 / qcalc Q5; 'diag' = sharper sub-inequalities, diagnostics only):
  total   |h_K + h_Q| / (Z2_K[rho] + Z2_Q[fast])                                   claimed (their sum)
  totalT  |h_K + h_Q| / (Z2_K[entry] + Z2_Q[tight])                                claimed
  K       |h_K| / Z2_K[entry]                                                      claimed (Thm 5; entry <= rho)
  Q       |h_Q| / Z2_Q[tight]                                                      claimed (Q5)
  QQh, QKh, Qdh   per head, per family: |QQ_h| / Psi-term (tight)                  claimed (Q5 'family by family')
  Kc      |h_K(C^, Delta)| / Z2_K degree-2 part (entry)                            diag
  Kw      |(L^k)^2 F(E)| / Z2_K degree-3 part (entry)                              diag
usage: t3_majorant.py SEED BUDGET_SECONDS [r D H]
"""
import math
import pathlib
import sys
import time
import types

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ref_common as rc  # noqa: E402
from t1_split import kcalc, qcalc  # noqa: E402

DT = torch.float64
src = pathlib.Path(qcalc.__file__).read_text()
assert "sq.clamp_min(0).sqrt()" in src
qg = types.ModuleType("qcalc_grad")
qg.__file__ = qcalc.__file__
exec(compile(src.replace("sq.clamp_min(0).sqrt()", "(sq.clamp_min(0) + 1e-30).sqrt()"), qcalc.__file__, "exec"), qg.__dict__)

FLOOR = 1e-12            # rounding floor relative to the largest entry of the numerator matrix
TESTS = ["total", "totalT", "K", "Q", "QQh", "QKh", "Qdh", "Kc", "Kw"]
CLAIMED = {"total", "totalT", "K", "Q", "QQh", "QKh", "Qdh"}


def sym0(a):
    a = (a + a.T) / 2
    return a - torch.diag(a.diagonal())


def evaluate(test, x, Ch, e, Dl, E, r, H, qm, head=0):
    """(num, den) as (T, T) tensors for the test."""
    q, k = x[:H], x[H]
    C = Ch + E
    if test == "total":
        return (kcalc.h_K(q, k, C, Dl, r) + qm.h_Q(q, k, C, Dl, r)).abs(), kcalc.Z2_K(q, k, Ch, e, r) + qm.Z2_Q(q, k, Ch, e, r)
    if test == "totalT":
        return ((kcalc.h_K(q, k, C, Dl, r) + qm.h_Q(q, k, C, Dl, r)).abs(),
                kcalc.Z2_K(q, k, Ch, e, r, widen='entry') + qm.Z2_Q(q, k, Ch, e, r, tight=True))
    if test == "K":
        return kcalc.h_K(q, k, C, Dl, r).abs(), kcalc.Z2_K(q, k, Ch, e, r, widen='entry')
    if test == "Q":
        return qm.h_Q(q, k, C, Dl, r).abs(), qm.Z2_Q(q, k, Ch, e, r, tight=True)
    if test in ("QQh", "QKh", "Qdh"):
        i = ("QQh", "QKh", "Qdh").index(test)
        return qm.h_Q_terms(q, k, C, Dl, r)[i, head].abs(), qm.Z2_Q_terms(q, k, Ch, e, r, tight=True)[i, head]
    if test == "Kc":
        return kcalc.h_K(q, k, Ch, Dl, r).abs(), kcalc.Z2_K(q, k, Ch, e, r, widen='entry', parts=True)[0]
    if test == "Kw":
        return kcalc.h_K(q, k, E, Dl, r, parts=True)[0].abs(), kcalc.Z2_K(q, k, Ch, e, r, widen='entry', parts=True)[1]
    raise ValueError(test)


def make_case(gen, r, D, H):
    T = 2 * r
    u = lambda: torch.rand((), generator=gen).item()
    xmode = ["gauss", "scales", "tinykey", "tinyq", "peaked", "dup"][int(u() * 6)]
    cmode = ["pd", "sing", "ones", "sym", "pd"][int(u() * 5)]
    emode = ["const", "rand", "pair", "inrow", "cross", "const"][int(u() * 6)]
    rho = [1e-3, 0.05, 0.3, 1.0, 30.0][int(u() * 5)]
    y = torch.randn(H + 1, T, D, generator=gen, dtype=DT)
    lam = torch.zeros(H + 1, T, dtype=DT)
    if xmode == "scales":
        lam = (torch.rand(H + 1, T, generator=gen, dtype=DT) * 2 - 1) * 3
    elif xmode == "tinykey":
        lam[H, torch.randperm(T, generator=gen)[:2]] = -5.0
    elif xmode == "tinyq":
        lam[0, torch.randperm(T, generator=gen)[:2]] = -5.0
    elif xmode == "peaked":
        R = rc.rope_mats(r, D)
        for h in range(H):
            for t in range(T):
                a = (t // r) * r + int(u() * (t % r + 1))
                y[h, t] = R[t].T @ R[a] @ y[H, a] + 0.2 * y[h, t]
    elif xmode == "dup":
        a, b = torch.randperm(T, generator=gen)[:2].tolist()
        y[H, b] = y[H, a] + 1e-3 * y[H, b]
        y[0, b] = y[0, a] + 1e-3 * y[0, b]
    if cmode == "pd":
        Ch = rc.rand_corr(T, gen)
    elif cmode == "sing":
        Ch = rc.rand_corr(T, gen, rank=2)
    elif cmode == "ones":
        Ch = torch.ones(T, T, dtype=DT)
    else:
        Ch = sym0(torch.rand(T, T, generator=gen, dtype=DT) * 2 - 1) + torch.eye(T, dtype=DT)
    e = torch.full((T, T), 1.0, dtype=DT)
    if emode == "rand":
        e = torch.rand(T, T, generator=gen, dtype=DT) * (torch.rand(T, T, generator=gen) > 0.4)
    elif emode == "pair":
        e = torch.zeros(T, T, dtype=DT)
        a, b = torch.randperm(T, generator=gen)[:2].tolist()
        e[a, b] = 1.0
        if u() < 0.5:
            c, d = torch.randperm(T, generator=gen)[:2].tolist()
            e[c, d] = 1.0
    elif emode in ("inrow", "cross"):
        same = (torch.arange(T)[:, None] // r) == (torch.arange(T)[None, :] // r)
        e = e * (same if emode == "inrow" else ~same)
    e = torch.maximum(e, e.T)
    e = (e - torch.diag(e.diagonal())) * rho
    return dict(y=y, lam=lam, Ch=Ch, e=e, tag=f"x={xmode} C^={cmode} e={emode} rho={rho}")


def ascend(case, test, u, v, r, H, gen, steps, optimise_x=True, head=0):
    T = case["Ch"].shape[0]
    y = case["y"].clone().requires_grad_(optimise_x)
    lam = case["lam"].clone().requires_grad_(optimise_x)
    al = (torch.randn(T, T, generator=gen, dtype=DT) * 1.5).requires_grad_(True)
    be = (torch.randn(T, T, generator=gen, dtype=DT) * 1.5).requires_grad_(True)
    params = [al, be] + ([y, lam] if optimise_x else [])
    opt = torch.optim.Adam([dict(params=[al, be], lr=0.15)] + ([dict(params=[y], lr=0.03), dict(params=[lam], lr=0.05)] if optimise_x else []))
    Ch, e = case["Ch"], case["e"]
    best = (-1.0, None)

    def pristine(x, Dl, E):
        num, den = evaluate(test, x, Ch, e, Dl, E, r, H, qcalc, head)
        # absolute floor relative to the scale of the numerator matrix: entries that vanish identically (first position
        # of a row: A_u = e_u) come out as rounding noise on both sides (seed 1, run 94: 4.5e-17 / 2.4e-18)
        floor = FLOOR * num.max().item() + 1e-300
        if num[u, v] <= floor:
            return 0.0, num[u, v].item(), den[u, v].item()
        if den[u, v] > 0:
            return (num[u, v] / den[u, v]).item(), num[u, v].item(), den[u, v].item()
        return math.inf, num[u, v].item(), den[u, v].item()

    for it in range(steps):
        opt.zero_grad()
        x = torch.exp(lam)[..., None] * y
        Dl, E = e * torch.tanh(sym0(al)), e * torch.tanh(sym0(be))
        num, den = evaluate(test, x, Ch, e, Dl, E, r, H, qg, head)
        if not (den[u, v] > 0 and num[u, v] > FLOOR * num.max()):
            break
        obj = torch.log(num[u, v]) - torch.log(den[u, v])
        (-obj).backward()
        if not all(torch.isfinite(p.grad).all() for p in params if p.grad is not None):
            break
        opt.step()
        with torch.no_grad():
            lam.clamp_(-12, 12)
        if it % 10 == 9 or it == steps - 1:
            with torch.no_grad():
                x = torch.exp(lam)[..., None] * y
                for Dl_, E_ in ((e * torch.tanh(sym0(al)), e * torch.tanh(sym0(be))),
                                (e * torch.sign(sym0(al)), e * torch.sign(sym0(be)))):
                    rt = pristine(x, Dl_, E_)
                    if rt[0] > best[0]:
                        best = (rt[0], dict(x=x.clone(), Dl=Dl_.clone(), E=E_.clone(), num=rt[1], den=rt[2]))
    # exact supremum over E at the final (X, Delta) for the tests where the numerator is |affine in E|
    if best[1] is not None and test in ("total", "totalT", "K", "Q", "Kw", "QQh", "QKh"):
        st = best[1]
        Ev = st["E"].clone().requires_grad_(True)
        num, _ = evaluate(test, st["x"], Ch, e, st["Dl"], sym0(Ev), r, H, qcalc, head)
        gr, = torch.autograd.grad(num[u, v], Ev)
        E2 = e * torch.sign(sym0(gr))
        with torch.no_grad():
            rt = pristine(st["x"], st["Dl"], E2)
        if rt[0] > best[0]:
            best = (rt[0], dict(x=st["x"], Dl=st["Dl"], E=E2, num=rt[1], den=rt[2]))
    return best


if __name__ == "__main__":
    seed, budget = int(sys.argv[1]), float(sys.argv[2])
    r, D, H = (int(a) for a in sys.argv[3:6]) if len(sys.argv) > 5 else (3, 6, 2)
    T = 2 * r
    gen = torch.Generator().manual_seed(seed)
    t0 = time.time()
    worst = {t: (0.0, "") for t in TESTS}
    n = 0
    print(f"seed {seed} r={r} D={D} H={H} budget {budget}s")
    while time.time() - t0 < budget:
        case = make_case(gen, r, D, H)
        test = TESTS[n % len(TESTS)]
        kind = n // len(TESTS) % 4
        ru = torch.rand(4, generator=gen)
        if kind == 0:                                         # diagonal (h_Q = 0 there: only meaningful for K tests)
            u = v = int(ru[0] * T)
            if test in ("Q", "QQh", "QKh", "Qdh"):
                v = (u + 1 + int(ru[1] * (T - 1))) % T
        elif kind == 1:                                       # same row, both late
            row = int(ru[0] * 2)
            u, v = row * r + r - 1, row * r + max(r - 2, 0)
        elif kind == 2:                                       # cross row
            u, v = int(ru[0] * r), r + int(ru[1] * r)
        else:
            u, v = int(ru[0] * T), int(ru[1] * T)
        if ru[2] < 0.5:
            u, v = v, u
        optimise_x = bool(ru[3] < 0.75)
        # structural zeros (A_u = e_u at the first position of a row): h_Q[u, .] = 0, and h_K[u, v] = 0 if both are first
        fu, fv = u % r == 0, v % r == 0
        if (fu and fv) or ((fu or fv) and test in ("Q", "QQh", "QKh", "Qdh")):
            u, v = r - 1 + r * int(ru[0] * 2), r - 2 + r * int(ru[1] * 2)
        best = ascend(case, test, u, v, r, H, gen, steps=60 if optimise_x else 40, optimise_x=optimise_x, head=n % H)
        n += 1
        if best[1] is None:
            continue
        tag = f"{case['tag']} (u,v)=({u},{v}) optX={optimise_x} run={n}"
        if best[0] > worst[test][0]:
            worst[test] = (best[0], tag + f" num={best[1]['num']:.3e} den={best[1]['den']:.3e}")
        if best[0] > 1 + 1e-9:
            print(f"*** RATIO > 1: test {test} [{'CLAIMED' if test in CLAIMED else 'diag'}] ratio {best[0]:.12f} {tag}")
            torch.save(dict(best=best[1], case=case, test=test, u=u, v=v, r=r, D=D, H=H, seed=seed),
                       HERE / f"t3_counter_{test}_s{seed}_n{n}.pt")
    print(f"runs {n} in {time.time() - t0:.0f}s")
    for t in TESTS:
        print(f"  {t:7s} [{'claimed' if t in CLAIMED else 'diag   '}] max ratio {worst[t][0]:.10f}   at {worst[t][1]}")
