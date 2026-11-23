"""A numpy pre-norm residual net with the engine's Adam-muP scalings (hidden std fan_in^-1/2 and lr n^-1; head std
n^-1 and lr n^-1; embedding / gains lr 1; a KDA-like gate f_up(f_down(z)) with f_down std n^-1, lr n^-1 and f_up of
fixed fan-in, lr 1), every group's first sign step read at the logits, the gate logits and the normed streams, and the
kernels the law reads at init.  Positionwise (no attention).  Nothing fitted.

    python net.py WIDTHS SEEDS OUT.json      # e.g. 32,64,128 0,1,2 net.json
"""
import json
import math
import sys
import numpy as np

C2 = 2 / math.pi
N0, V, VIN, P, L, MD, CHUNK = 32, 256, 256, 128, 2, 8, 16


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def init(n, seed):
    r = np.random.default_rng(seed)
    mh = 2 * n
    p = {"emb": r.standard_normal((VIN, n)), "gf": np.ones(n), "out": r.standard_normal((V, n)) * math.sqrt(N0) / n}
    lr = {"emb": 1.0, "gf": 1.0, "out": N0 / n}
    for l in range(L):
        p[f"g{l}"] = np.ones(n)
        p[f"w1_{l}"] = r.standard_normal((mh, n)) / math.sqrt(n)
        p[f"w3_{l}"] = r.standard_normal((mh, n)) / math.sqrt(n)
        p[f"w2_{l}"] = r.standard_normal((n, mh)) / math.sqrt(mh)
        p[f"fd_{l}"] = r.standard_normal((MD, n)) * math.sqrt(N0) / n
        p[f"fu_{l}"] = r.standard_normal((n, MD)) / math.sqrt(MD)
        lr |= {f"g{l}": 1.0, f"w1_{l}": N0 / n, f"w3_{l}": N0 / n, f"w2_{l}": N0 / n, f"fd_{l}": N0 / n, f"fu_{l}": 1.0}
    tok, y = r.integers(0, VIN, P), r.integers(0, V, P)
    return p, lr, tok, y


def forward(p, tok):
    """Logits and the cache (works on complex parameters: the complex-step JVP)."""
    h = p["emb"][tok]
    c = []
    for l in range(L):
        r = np.sqrt((h * h).mean(1, keepdims=True))
        hh = h / r
        z = p[f"g{l}"] * hh
        ud = z @ p[f"fd_{l}"].T
        a = ud @ p[f"fu_{l}"].T
        gt = sigmoid(a)
        u1, u3 = z @ p[f"w1_{l}"].T, z @ p[f"w3_{l}"].T
        sg = sigmoid(u1)
        act = u1 * sg * u3
        y = act @ p[f"w2_{l}"].T
        c.append(dict(r=r, hh=hh, z=z, ud=ud, a=a, gt=gt, u1=u1, u3=u3, sg=sg, act=act, y=y))
        h = h + gt * y
    r = np.sqrt((h * h).mean(1, keepdims=True))
    hh = h / r
    zf = p["gf"] * hh
    return zf @ p["out"].T, c, dict(r=r, hh=hh, zf=zf)


def backward(p, c, f, dlog, reps):
    """Cotangents at every group's output for logits cotangents ``dlog`` (reps * P, V); caches are tiled."""
    t = lambda x: np.tile(x, (reps, 1))                                           # noqa: E731
    out = {"out": dlog}
    dzf = dlog @ p["out"]
    hh = t(f["hh"])
    out["gf"] = dzf * hh
    dhh = dzf * p["gf"]
    dh = (dhh - hh * (dhh * hh).mean(1, keepdims=True)) / t(f["r"])
    for l in reversed(range(L)):
        k = c[l]
        gt = t(k["gt"])
        dy = dh * gt
        da = dh * t(k["y"]) * gt * (1 - gt)
        dact = dy @ p[f"w2_{l}"]
        u1, sg = t(k["u1"]), t(k["sg"])
        du3 = dact * u1 * sg
        du1 = dact * t(k["u3"]) * (sg + u1 * sg * (1 - sg))
        dud = da @ p[f"fu_{l}"]
        dz = du1 @ p[f"w1_{l}"] + du3 @ p[f"w3_{l}"] + dud @ p[f"fd_{l}"]
        hh = t(k["hh"])
        out |= {f"w2_{l}": dy, f"fu_{l}": da, f"w1_{l}": du1, f"w3_{l}": du3, f"fd_{l}": dud, f"g{l}": dz * hh}
        dhh = dz * p[f"g{l}"]
        dh = dh + (dhh - hh * (dhh * hh).mean(1, keepdims=True)) / t(k["r"])
    out["emb"] = dh
    return out


def inputs(p, tok, c, f):
    """Each group's input X (P, fan_in): its output is Delta X' (gains: fan-in 1, the multiplier is in the cotangent)."""
    X = {"out": f["zf"], "gf": np.ones((P, 1)), "emb": np.eye(VIN)[tok]}
    for l in range(L):
        z = c[l]["z"]
        X |= {f"w1_{l}": z, f"w3_{l}": z, f"w2_{l}": c[l]["act"], f"fd_{l}": z, f"fu_{l}": c[l]["ud"],
              f"g{l}": np.ones((P, 1))}
    return X


def shape(p, name, d):
    """A (m, fan_in) perturbation in the parameter's own layout (the embedding is stored (tokens, width))."""
    return d.T if name == "emb" else d.reshape(p[name].shape)


def run(n, seed):
    p, lr, tok, y = init(n, seed)
    logits, c, f = forward(p, tok)
    X = inputs(p, tok, c, f)
    sm = np.exp(logits - logits.max(1, keepdims=True))
    sm /= sm.sum(1, keepdims=True)
    e = sm.copy()
    e[np.arange(P), y] -= 1
    e /= P
    D = backward(p, c, f, e, 1)
    names = list(X)
    G = {g: D[g].T @ X[g] for g in names}                                          # (m, fan_in)
    U = {g: np.sign(G[g]) for g in names}
    # surrogates: the gradient normalised by its row / column / global RMS
    sur = {}
    for g in names:
        rr = np.sqrt((G[g] ** 2).mean(1, keepdims=True))
        cc = np.sqrt((G[g] ** 2).mean(0, keepdims=True))
        ss = math.sqrt((G[g] ** 2).mean())
        with np.errstate(invalid="ignore", divide="ignore"):
            sur[g] = {"row": np.nan_to_num(G[g] / rr), "col": np.nan_to_num(G[g] / cc), "glob": G[g] / ss}
    pert = {g: {"sign": U[g]} | sur[g] for g in names}
    # explicit Jacobian pass: logits coordinate v's cotangents, CHUNK coordinates at a time
    dZ = {g: {k: np.zeros((P, V)) for k in pert[g]} for g in names}
    cn = {g: np.zeros((P, G[g].shape[0])) for g in names}                          # ||J_q[:, i]||^2
    col = {g: {k: 0.0 for k in pert[g]} for g in names}
    XT = {g: np.tile(X[g], (CHUNK, 1)) for g in names}
    for v0 in range(0, V, CHUNK):
        dl = np.zeros((CHUNK, P, V))
        for k in range(CHUNK):
            dl[k, :, v0 + k] = 1
        Dv = backward(p, c, f, dl.reshape(CHUNK * P, V), CHUNK)
        for g in names:
            d = Dv[g]
            cn[g] += (d ** 2).reshape(CHUNK, P, -1).sum(0)
            for k, delta in pert[g].items():
                t = (d @ delta) * XT[g]                                            # (CHUNK P, fan_in): per-column logits
                col[g][k] += float((t ** 2).sum())
                dZ[g][k][:, v0:v0 + CHUNK] = t.sum(1).reshape(CHUNK, P).T
    rows = []
    # complex-step check of the explicit linearisation, and the tensors the logits do not show
    eps = 1e-30
    measured = {}
    for g in names + ["all"]:
        q = {k: v.astype(complex) for k, v in p.items()}
        for h in (names if g == "all" else [g]):
            q[h] = q[h] - 1j * eps * lr[h] * shape(p, h, U[h])
        lo, cc_, ff = forward(q, tok)
        m = {"logits": lo.imag / eps}
        for l in range(L):
            m[f"a{l}"], m[f"ud{l}"], m[f"z{l}"] = cc_[l]["a"].imag / eps, cc_[l]["ud"].imag / eps, cc_[l]["z"].imag / eps
        measured[g] = m
    for g in names:
        m_, n_in = G[g].shape
        lin = -lr[g] * dZ[g]["sign"]
        err = float(np.abs(lin - measured[g]["logits"]).max() / (np.abs(lin).max() + 1e-300))
        w = cn[g].T @ (X[g] ** 2)                                                  # sum_q ||J_q[:, i]||^2 x_qj^2
        trK = float(w.sum())
        cls = {}
        for k, delta in pert[g].items():
            self_ = float((w * delta ** 2).sum())
            row = float((cn[g] * (X[g] @ delta.T) ** 2).sum())
            tot = float((dZ[g][k] ** 2).sum())
            cls[k] = dict(a=self_, b=row - self_, c=col[g][k] - self_, d=tot - row - col[g][k] + self_, total=tot)
        s = float((X[g] ** 2).mean())
        gx = G[g] @ X[g].T                                                         # row i: X G_i
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = (gx ** 2).sum(1) / (n_in * (G[g] ** 2).sum(1))
        inv_raw = float(np.nanmean(ratio)) / (P * s)
        Ke = dZ[g]["glob"] * math.sqrt((G[g] ** 2).mean())                         # K_g e
        rows.append(dict(n=n, seed=seed, group=g, m=m_, fan_in=n_in, lr=lr[g], s=s, inv_p_raw=inv_raw, trK=trK,
                         cls=cls, lin_err=err, gnorm2=float((G[g] ** 2).sum()), Ke2=float((Ke ** 2).sum()),
                         nnz=int((U[g] != 0).sum()),
                         own=float(lr[g] * math.sqrt(((X[g] @ U[g].T) ** 2).mean())),
                         meas={k: float(math.sqrt((v ** 2).mean())) for k, v in measured[g].items()}))
    # joint
    joint = {"meas": {k: float(math.sqrt((v ** 2).mean())) for k, v in measured["all"].items()}}
    for k in ("sign", "row", "col", "glob"):
        joint["sum_" + k] = float(math.sqrt((sum(lr[g] * dZ[g][k] for g in names) ** 2).mean()))
    joint["cos"] = {}
    tot_glob = sum(lr[g] * dZ[g]["glob"] for g in names)
    for g in names:
        joint["cos"][g] = float((dZ[g]["glob"] * tot_glob).sum() / math.sqrt((dZ[g]["glob"] ** 2).sum() * (tot_glob ** 2).sum()))
    rows.append(dict(n=n, seed=seed, group="all", joint=joint))
    return rows


if __name__ == "__main__":
    widths, seeds, out = [int(x) for x in sys.argv[1].split(",")], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
    rows = []
    for n in widths:
        for seed in seeds:
            rows += run(n, seed)
            print(n, seed, max(r.get("lin_err", 0) for r in rows[-20:]), flush=True)
            json.dump(rows, open(out, "w"))
