"""Break-it MC: engine spectral equivalents vs executed transforms. Usage: python -m breakit297.mc_spectral PART NPARTS OUT.jsonl"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, math, json, time
import numpy as np
import torch
torch.set_num_threads(1)
from tensor_engine.calculus import Orthogonal, Kronecker
from tensor_engine.errors import DerivationError
from tensor_engine.step_constants import (gradient_spectrum, muon_spectrum_response, spectral_response,
                                          muon_rank_cap_range, _noise_f2)
from tests.test_equivalents import _law, _lookup, _sample as _sample_ref, BETAS, _spectral_rate, _profile

def _sample(law, rng):
    """Same law as tests' _sample; independent uses skip the identity Cholesky products (same distribution)."""
    if law.x is None:
        return _sample_ref(law, rng)
    if law.coherence is not None:     # PSD roots by eigh (the tests' Cholesky fails on near-singular correlation)
        from tests.test_equivalents import dense as _dense
        from tensor_engine.equivalents import _psd_root
        m, n, k = law.rows, int(law.cols), int(law.uses)
        coh = law.coherence
        gamma, s_ = _dense(coh.signals, coh.batch), _dense(coh.inputs, coh.batch)
        delta = np.sqrt(_profile(law.delta, m))[:, None] * rng.standard_normal((m, k)) @ _psd_root(gamma).T
        x = np.sqrt(_profile(law.x, n))[:, None] * rng.standard_normal((n, k)) @ _psd_root(s_).T
        scale = math.sqrt(_noise_f2(law) / (_profile(law.delta, m).sum() * _profile(law.x, n).sum() * np.sum(gamma * s_)))
        return scale * delta @ x.T, x
    m, n, k = law.rows, int(law.cols), int(law.uses)
    delta = np.sqrt(_profile(law.delta, m))[:, None] * rng.standard_normal((m, k))
    x = np.sqrt(_profile(law.x, n))[:, None] * rng.standard_normal((n, k))
    scale = math.sqrt(_noise_f2(law) / (_profile(law.delta, m).sum() * _profile(law.x, n).sum() * k))
    return scale * delta @ x.T, x


SDS = 3.0
pl = lambda n: 1.0 / np.arange(1, n + 1)
def spike(n, big=1e4):
    v = np.ones(n); v[0] = big; return v
def halfzero(n):
    v = np.ones(n); v[n // 2:] = 0.0; return v

C = []  # (name, structure, kind, kwargs)
def dense(m, n, k, structure="indep", **kw):
    C.append((f"({m},{n},K={k}) {structure}", structure, "dense", dict(rows=m, cols=n, uses=k, **kw)))
for m, n in [(512, 8), (8, 512), (1024, 16), (4, 300)]:
    for k in (1, 2, 3, 4, 16, 2 * max(m, n) if max(m, n) < 600 else 600, 8 * max(m, n) if max(m, n) <= 512 else 2000):
        dense(m, n, k)
for m, n in [(2, 64), (3, 64), (4, 64), (8, 64), (16, 64), (64, 2), (64, 3), (64, 8), (32, 16), (2, 2), (3, 3), (4, 4), (8, 8), (16, 16)]:
    for k in (1, 2, 4, 16, 64, 512):
        dense(m, n, k)
for m, n, ks in [(32, 48, (46, 47, 48, 49, 50)), (64, 64, (63, 64, 65)), (16, 128, (120, 128, 136))]:
    for k in ks:
        dense(m, n, k)
for m, n in [(16, 24), (32, 48), (64, 64), (8, 100)]:
    for f in (8, 20, 100):
        k = f * max(m, n)
        if m * k <= 2_000_000:
            dense(m, n, k)
for k in (1, 2, 3):
    for m, n in [(64, 48), (32, 32), (128, 16)]:
        dense(m, n, k)
# probe spectra, rank deficient / coloured
for m, n, k in [(48, 64, 32), (64, 48, 8), (64, 64, 64), (32, 128, 256)]:
    dense(m, n, k, "col half-zero", col_profile=halfzero(n))
    dense(m, n, k, "row half-zero", row_profile=halfzero(m))
    dense(m, n, k, "both half-zero", row_profile=halfzero(m), col_profile=halfzero(n))
    dense(m, n, k, "col 1/i", col_profile=pl(n))
    dense(m, n, k, "row 1/i", row_profile=pl(m))
    dense(m, n, k, "both 1/i", row_profile=pl(m), col_profile=pl(n))
    dense(m, n, k, "col spike", col_profile=spike(n))
    dense(m, n, k, "row spike", row_profile=spike(m))
# correlated
for m, n, k, b in [(64, 64, 64, 4), (32, 32, 64, 8), (64, 48, 16, 4), (16, 128, 128, 8), (8, 64, 32, 4)]:
    for rho, ac, sg, tag in [(0.95, 0.0, 0.0, "rho.95"), (0.5, 0.95, 0.0, "across.95"), (0.5, 0.2, 0.95, "signals.95"),
                             (0.99, 0.99, 0.99, "all.99"), (0.9, 0.9, 0.9, "all.9")]:
        dense(m, n, k, tag, batch=b, rho=rho, across=ac, signals=sg)
# lookups
for m, en in [(24, (1.0,) * 4 + (0.0,) * 36), (24, (1.0,) * 2 + (0.0,) * 30), (24, (1.0,) * 40 + (0.0,) * 40),
              (24, (4, 3, 2, 1, 1, 1, .5, 0, 0, 0, 0, 0)), (64, (1.0,) * 8 + (0.0,) * 56), (8, (1.0,) * 64 + (0.0,) * 64),
              (128, (1.0,) * 16 + (0.0,) * 112), (16, (1.0,) * 200), (32, tuple(100.0 / (i + 1) for i in range(32))),
              (4, (1.0,) * 100), (100, (1.0,) * 4), (48, (1.0,) * 47 + (0.0,) * 5), (48, (1.0,) * 48 + (0.0,) * 48)]:
    C.append((f"lookup m={m} cols={len(en)} active={sum(e > 0 for e in en)}", "lookup", "lookup", dict(rows=m, energies=en)))

def build(kind, kw):
    return _law(**kw) if kind == "dense" else _lookup(**kw)

def rate_of(law, kind, kw):
    if kind == "dense":
        return _spectral_rate(law)
    return 1.0 / min(law.rows, sum(e > 0 for e in kw["energies"]))

def mc(law, reps, seed=0):
    rng = np.random.default_rng(seed)
    nl = Orthogonal(); npl = Orthogonal(orthogonaliser="exact_polar")
    frob = math.sqrt(law.grad_f2())
    delta = 0.0
    from tensor_engine.step_constants import MUON_RANK_CAP, NEWTON_SCHULZ_EPS
    dl = float(MUON_RANK_CAP.value("delta"))
    rows = []
    for _ in range(reps):
        g, _x = _sample(law, rng)
        gt = torch.from_numpy(g)
        um = np.nan_to_num(nl.execute(gt, {}, 1, BETAS, 0.0).numpy())
        up = np.nan_to_num(npl.execute(gt, {}, 1, BETAS, 0.0).numpy())
        s = np.linalg.svd(g, compute_uv=False)
        t2 = s ** 2 / frob ** 2
        nz = s > 1e-9 * s.max()
        sp = s[nz]
        row = [np.sum(g * um), np.linalg.norm(um), np.sum(g * up), np.linalg.norm(up),
               np.sum(sp ** 1.5), math.sqrt(np.sum(sp ** 1.0)),   # power .5: gain s^1.5, fro sqrt(sum s^1)
               np.sum(sp ** 0.5), math.sqrt(np.sum(sp ** -1.0)),  # power -.5
               np.sum(nz), np.sum(t2 ** 2), np.sum(t2 >= (dl * (frob + NEWTON_SCHULZ_EPS) / frob) ** 2),
               np.sum(t2 >= 1.0 - 1e-12)]
        rows.append(row)
    a = np.array(rows)
    return a.mean(0), a.std(0, ddof=1) / math.sqrt(reps)

NAMES = ["muon gain", "muon fro", "polar gain", "polar fro", "p.5 gain", "p.5 fro", "p-.5 gain", "p-.5 fro",
         "rank", "sum t^4", "bandcount", "t2>=1 count"]

def engine(law):
    out, err = {}, {}
    def tr(key, f):
        try:
            out[key] = f()
        except DerivationError as e:
            err[key] = str(e)[:160]
        except Exception as e:  # noqa
            err[key] = "EXC " + type(e).__name__ + ": " + str(e)[:160]
    def resp(f, i, j):
        r = f(); out[i] = r.gain; out[j] = r.fro
    tr("muon", lambda: (lambda r: out.update({"muon gain": r.gain, "muon fro": r.fro}))(Orthogonal().first_step(law, BETAS)))
    tr("muon_resp", lambda: (lambda r: out.update({"muon_resp gain": r.gain, "muon_resp fro": r.fro}))(muon_spectrum_response(law)))
    tr("polar", lambda: (lambda r: out.update({"polar gain": r.gain, "polar fro": r.fro}))(Kronecker(0.25, 0.25).first_step(law, BETAS)))
    tr("p.5", lambda: (lambda r: out.update({"p.5 gain": r.gain, "p.5 fro": r.fro}))(spectral_response(law, 0.5)))
    tr("p-.5", lambda: (lambda r: out.update({"p-.5 gain": r.gain, "p-.5 fro": r.fro}))(spectral_response(law, -0.5)))
    tr("polar_resp", lambda: (lambda r: out.update({"polar_resp gain": r.gain, "polar_resp fro": r.fro}))(spectral_response(law, 0.0)))
    def spec():
        sp = gradient_spectrum(law)
        out["rank"] = float(sp.weights.sum()); out["sum t^4"] = float(sp.weights @ sp.values ** 4)
        out["t2>=1 count"] = sp.above(1.0 - 1e-12)
    tr("spectrum", spec)
    tr("band", lambda: out.update({"bandcount": (lambda r: r)(muon_rank_cap_range(law))}))
    return out, err

DONE = set(json.loads(l)['i'] for f in __import__('glob').glob('breakit297/out_*.jsonl') for l in open(f) if '"i"' in l)
def main():
    part, nparts, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    reps_default = int(os.environ.get("REPS", 200))
    with open(outp, "a") as fh:
        for i, (name, structure, kind, kw) in enumerate(C):
            if i % nparts != part or i in DONE:
                continue
            t0 = time.time()
            try:
                law = build(kind, kw)
            except Exception as e:
                fh.write(json.dumps(dict(name=name, error="build " + repr(e)[:200])) + "\n"); fh.flush(); continue
            m, n = law.rows, int(law.cols)
            cost = m * n * max(1, int(law.uses) if kind == "dense" else n)
            reps = reps_default if cost < 5e6 else max(40, int(reps_default * 5e6 / cost))
            eng, err = engine(law)
            m_, se_ = mc(law, reps)
            rate = rate_of(law, kind, kw)
            res = dict(i=i, name=name, structure=structure, m=m, n=n, K=(law.uses if kind == "dense" else None), reps=reps,
                       rate=rate, errors=err, rows=[], secs=round(time.time() - t0, 1))
            for j, nm in enumerate(NAMES):
                if nm == "bandcount":
                    if "bandcount" in eng:
                        lo, hi = eng["bandcount"]
                        # lo = lo_const*sqrt(band); report band via MC-sqrt comparison: compare sqrt(count)
                        res["rows"].append(dict(q="bandcount(lo bound)", eng=lo, mc=None, se=None, note=f"hi={hi}"))
                    continue
                key = nm
                for src in ([nm] + ([nm.replace("muon", "muon_resp")] if nm.startswith("muon") else []) +
                            ([nm.replace("polar", "polar_resp")] if nm.startswith("polar") else [])):
                    if src in eng:
                        e = eng[src]; rel = (e - m_[j]) / m_[j] if m_[j] else float("nan")
                        fail = abs(e - m_[j]) > rate * abs(m_[j]) + SDS * se_[j]
                        res["rows"].append(dict(q=src, eng=e, mc=m_[j], se=se_[j], rel=rel, fail=bool(fail)))
            # band: compare engine band via spectrum.above directly
            try:
                from tensor_engine.step_constants import MUON_RANK_CAP, NEWTON_SCHULZ_EPS
                dl = float(MUON_RANK_CAP.value("delta")); fr = math.sqrt(law.grad_f2())
                lo_c = float(MUON_RANK_CAP.value("lo"))
                lo, hi = muon_rank_cap_range(law)
                band_e = (lo / lo_c) ** 2
                e, mm, ss = band_e, m_[10], se_[10]
                res["rows"].append(dict(q="bandcount", eng=e, mc=mm, se=ss, rel=(e - mm) / mm if mm else float("nan"),
                                        fail=bool(abs(e - mm) > rate * abs(mm) + SDS * ss), note=f"thr={dl*(fr+NEWTON_SCHULZ_EPS)/fr:.3g}^2"))
            except DerivationError as ex:
                res["errors"]["band"] = str(ex)[:160]
            fh.write(json.dumps(res) + "\n"); fh.flush()

if __name__ == "__main__":
    main()
