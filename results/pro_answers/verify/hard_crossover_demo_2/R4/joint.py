"""O7: joint first-step change of the logits / the stream on the shipped Engine arm, against the kernel formula

    E|sum_g eta_g f_g|^2_M = |sum_g eta_g t_g|^2_M + sum_fam (V_fam - Vhat_fam)

f_g = J_g[sign(G_g)] (the executed first-order sign step of group g), t_g = J_g[Uhat_g] with Uhat the Gaussian
(mean-inclusive Bussgang) conditional mean of sign(G) along the group's exchangeable axis, V - Vhat the sign-minus-linear
second moment of a virtual Gaussian column (direction sign(G w) w^T against uhat(G w) w^T).  JVPs by central
differences in float64, read at the final normed stream h (logits = h U^T: every logit Gram is an n x n contraction),
at each block's attn_norm output z_l, and (kda) at each gate pre-activation a_l.

    python joint.py VARIANT WIDTH HEAD_DIM BATCH SEQ SEED K OUT.npz
"""
import sys, math, json, time
sys.path.insert(0, "<scratch>/work/TRAIN")
import common
from common import plan, arms, RunConfig, torch, np, F
torch.set_num_threads(1)
variant, width, hd, B, S, seed, K, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), sys.argv[8]
common.SEQ = S
C = 2 / math.pi
DATA = "<scratch>/work/DATA/"

c = plan.config(variant, "engine", width, 0.0, seed)
tok = 4 * B * S
c.update(seq=S, head_dim=hd, batch_seqs=B, tokens=tok, micro_seqs=B, compile=False,
         reference={"batch_seqs": B, "tokens": tok, "trace_seqs": 1}, name="x")
cfg = RunConfig(**c)
torch.manual_seed(seed)
model, groups, info = arms.build(cfg, fast=False)
model = model.double()
names = {id(p): n for n, p in model.named_parameters()}
params = dict(model.named_parameters())
lr = {names[id(p)]: float(g["lr"]) for g in groups for p in g["params"]}        # per unit base lr (log2_lr = 0)
rng = np.random.default_rng(1000 + seed)
x, y = common.windows(rng, B)
P, n, V = B * S, width, model.out.weight.shape[0]
U = model.out.weight.detach()
pi = torch.from_numpy(np.load(DATA + "unigram.npy")).double()
pi = pi / pi.sum()
kda_blocks = [i for i, b in enumerate(model.blocks) if getattr(b.mixer, "channel", False)]


def stream(with_gate=True):
    """z_l (attn_norm outputs), gate pre-activations a_l (kda blocks), final normed stream h."""
    zs, gates = [], []
    h = model.tok(x)
    for b in model.blocks:
        z = b.attn_norm(h)
        zs.append(z.reshape(P, n))
        if getattr(b.mixer, "channel", False):
            gates.append((b.mixer.f_up(b.mixer.f_down(z)) + b.mixer.decay_bias).reshape(P, -1))
        h = h + b.mixer(z)
        h = h + b.mlp(b.mlp_norm(h))
    return zs + gates + [model.norm(h).reshape(P, n)]


# ---- gradient
comps = stream()
h = comps[-1]
logits = h @ model.out.weight.T
loss = F.cross_entropy(logits, y.reshape(-1))
grads = dict(zip(params, torch.autograd.grad(loss, list(params.values()))))
with torch.no_grad():
    e = (torch.softmax(logits, -1) - F.one_hot(y.reshape(-1), V)) / P
    base = [t.detach().clone() for t in comps]
    pibar_init = torch.softmax(logits, -1).mean(0)
ncomp = len(base)
comp_names = [f"z{l}" for l in range(len(model.blocks))] + [f"a{l}" for l in kda_blocks] + ["h"]
h0 = base[-1]
A_F = U.T @ U
Upi = U.T @ pi
A_H = (U.T * pi) @ U - torch.outer(Upi, Upi)


@torch.no_grad()
def jvp(name, direction):
    """Central difference of every stream component along ``direction`` of parameter ``name``."""
    p = params[name]
    eps = 1e-6 / max(float(direction.abs().max()), 1e-300)
    p.add_(eps * direction)
    up = stream()
    p.sub_(2 * eps * direction)
    dn = stream()
    p.add_(eps * direction)
    return [(a - b) / (2 * eps) for a, b in zip(up, dn)]


def as2d(t):
    return t.reshape(1, -1) if t.ndim == 1 else t.reshape(t.shape[0], -1)


def uhat_rows(G):
    """Row-wise Gaussian conditional mean of sign(G_ij): erf(z/sqrt2) + sqrt(c) exp(-z^2/2) (G - gbar)/sigma."""
    gbar = G.mean(1, keepdim=True)
    sig = G.std(1, keepdim=True)
    ok = sig > 0
    z = torch.where(ok, gbar / sig.clamp_min(1e-300), torch.zeros_like(gbar))
    u = torch.erf(z / math.sqrt(2)) + math.sqrt(C) * torch.exp(-z * z / 2) * (G - gbar) / sig.clamp_min(1e-300)
    return torch.where(ok, u, torch.sign(G)), gbar, sig, z


def virtual(G, gen):
    """One virtual Gaussian column: directions sign(G w) w^T and uhat(G w) w^T (rank one), w = g_c + 1/sqrt(n)."""
    m, nn_ = G.shape
    g = torch.randn(nn_, generator=gen, dtype=torch.float64)
    gc = g - g.mean()
    gc = gc * math.sqrt(nn_ - 1) / gc.norm()          # |w|^2 = n exactly (variance reduction)
    w = gc + 1 / math.sqrt(nn_)
    Gw = G @ w
    _, gbar, sig, z = uhat_rows(G)
    lin = torch.erf(z[:, 0] / math.sqrt(2)) + math.sqrt(C) * torch.exp(-z[:, 0] ** 2 / 2) * (G @ gc) / (math.sqrt(nn_) * sig[:, 0].clamp_min(1e-300))
    lin = torch.where(sig[:, 0] > 0, lin, torch.sign(Gw))
    return torch.outer(torch.sign(Gw), w), torch.outer(lin, w)


def family(name):
    parts = name.split(".")
    if parts[0] != "blocks":
        return name
    leaf = parts[-2] if parts[-1] == "weight" else parts[-1]
    if leaf in ("wq", "wk", "wv", "b_proj", "f_down", "g_proj", "a_proj"):
        return f"blocks.{parts[1]}.mixer_in"
    if leaf in ("w1", "w3"):
        return f"blocks.{parts[1]}.mlp_in"
    return name


gnames = [nm for nm in params if nm != "out.weight"]
t0 = time.time()
Fv, Tv = {}, {}
l1 = {}
for nm in gnames:
    G = as2d(grads[nm])
    l1[nm] = float(G.abs().sum())
    Fv[nm] = jvp(nm, torch.sign(G).reshape(params[nm].shape))
    Tv[nm] = jvp(nm, uhat_rows(G)[0].reshape(params[nm].shape))
GU = grads["out.weight"]
l1["out.weight"] = float(GU.abs().sum())
dUf, dUt = torch.sign(GU), uhat_rows(GU)[0]
print(f"f,t done {time.time()-t0:.1f}s", flush=True)

allg = gnames + ["out.weight"]
ng = len(allg)
metrics = [f"{cn}" for cn in comp_names[:-1]] + ["logitF", "logitH"]


def gram(X, Y, headX, headY):
    """Gram of two lists of group vectors (stream groups: component lists; head: weight directions) in each metric."""
    out_ = np.zeros((len(metrics), len(X) + 1, len(Y) + 1))
    for k in range(ncomp - 1):
        a = torch.stack([v[k].reshape(-1) for v in X])
        b = torch.stack([v[k].reshape(-1) for v in Y])
        out_[k, :-1, :-1] = (a @ b.T).numpy()
    hx = torch.stack([v[-1] for v in X])
    hy = torch.stack([v[-1] for v in Y])
    for k, (A, M) in enumerate(((A_F, None), (A_H, pi))):
        idx = ncomp - 1 + k
        out_[idx, :-1, :-1] = torch.einsum("apn,nm,bpm->ab", hx, A, hy).numpy()
        if headX is not None:
            MU = U if M is None else (U * M[:, None] - torch.outer(M, Upi))
            cx = headX.T @ MU                      # n x n: dU^T M U
            out_[idx, -1, :-1] = torch.einsum("pn,nm,bpm->b", h0, cx, hy).numpy()
            cy = headY.T @ MU
            out_[idx, :-1, -1] = torch.einsum("pn,nm,apm->a", h0, cy, hx).numpy()
            MY = headY if M is None else (headY * M[:, None] - torch.outer(M, headY.T @ M))
            out_[idx, -1, -1] = float(((h0.T @ h0) * (headX.T @ MY)).sum())
    return out_


Fl, Tl = [Fv[nm] for nm in gnames], [Tv[nm] for nm in gnames]
FF = gram(Fl, Fl, dUf, dUf)
TT = gram(Tl, Tl, dUt, dUt)
FT = gram(Fl, Tl, dUf, dUt)

# ---- virtual columns: sign-minus-linear second moment per family (pairs inside a family share the column)
CORR = np.zeros_like(FF)
VS = np.zeros_like(FF)
fams = {}
for i, nm in enumerate(gnames):
    fams.setdefault(family(nm), []).append(i)
t0 = time.time()
for fi, (fam, idxs) in enumerate(fams.items()):
    for k in range(K):
        ys, yl = [], []
        for i in idxs:
            gen = torch.Generator().manual_seed(7919 * seed + 104729 * fi + k)
            G = as2d(grads[gnames[i]])
            if G.shape[0] == 1:      # one row (a gain vector): the exchangeable unit is the entry; diagonal by Rademacher probes
                ds = (torch.randint(0, 2, G.shape, generator=gen) * 2 - 1).double()
                dl = ds * uhat_rows(G)[0]
            else:
                ds, dl = virtual(G, gen)
            ys.append(jvp(gnames[i], ds.reshape(params[gnames[i]].shape)))
            yl.append(jvp(gnames[i], dl.reshape(params[gnames[i]].shape)))
        gs = gram(ys, ys, None, None)[:, :-1, :-1]
        gl = gram(yl, yl, None, None)[:, :-1, :-1]
        ix = np.ix_(range(len(metrics)), idxs, idxs)
        CORR[ix] += (gs - gl) / K
        VS[ix] += gs / K
print(f"virtual done {time.time()-t0:.1f}s", flush=True)
# head: closed per virtual column, dZ = (h w) s^T
hh = h0
gen = torch.Generator().manual_seed(7919 * seed + 5)
_, gbar, sig, z = uhat_rows(GU)
KH = max(K, 64)
for k in range(KH):
    g = torch.randn(n, generator=gen, dtype=torch.float64)
    gc = g - g.mean()
    gc = gc * math.sqrt(n - 1) / gc.norm()
    w = gc + 1 / math.sqrt(n)
    s = torch.sign(GU @ w)
    sl = torch.erf(z[:, 0] / math.sqrt(2)) + math.sqrt(C) * torch.exp(-z[:, 0] ** 2 / 2) * (GU @ gc) / (math.sqrt(n) * sig[:, 0].clamp_min(1e-300))
    hw2 = float(((hh @ w) ** 2).sum())
    for kk, M in enumerate((None, pi)):
        idx = ncomp - 1 + kk
        q = lambda v: float((v * v).sum()) if M is None else float((M * v * v).sum() - (M @ v) ** 2)
        CORR[idx, -1, -1] += hw2 * (q(s) - q(sl)) / KH
        VS[idx, -1, -1] += hw2 * q(s) / KH

lrv = np.array([lr[nm] for nm in allg])
res = dict(variant=variant, width=width, head_dim=hd, B=B, S=S, seed=seed, K=K, groups=allg, metrics=metrics,
           lr=lrv.tolist(), l1=[l1[nm] for nm in allg], loss=float(loss.detach()),
           shapes=[list(params[nm].shape) for nm in allg], P=P, V=V,
           inv_pibar2=float(1 / (pibar_init ** 2).sum()))

# ---- executed joint sign step at finite base lr (second-order check), logits in full
with torch.no_grad():
    Z0 = logits.detach()
    ex = {}
    for log2lr in (-12, -10, -8, -6):
        b = 2.0 ** log2lr
        for nm in params:
            params[nm].sub_(b * lr[nm] * torch.sign(grads[nm]))
        cs = stream()
        Z1 = cs[-1] @ model.out.weight.T
        for nm in params:
            params[nm].add_(b * lr[nm] * torch.sign(grads[nm]))
        dZ = Z1 - Z0
        dh = cs[-1] - h0
        ex[log2lr] = dict(F=float((dZ ** 2).sum()) / b ** 2,
                          H=float(((dZ ** 2) @ pi).sum() - ((dZ @ pi) ** 2).sum()) / b ** 2,
                          gain=float(-(e * dZ).sum()) / b,
                          bilinear_F=float(((dh @ (torch.sign(GU) * lr["out.weight"] * b).T) ** 2).sum()) / b ** 2,
                          z=[float(((a - a0) ** 2).sum()) / b ** 2 for a, a0 in zip(cs[:-1], base[:-1])],
                          dloss=float(F.cross_entropy(Z1, y.reshape(-1)) - loss))
    res["executed"] = ex
    res["rms_h"] = float((h0 ** 2).mean())
    res["rms_z"] = [float((b_ ** 2).mean()) for b_ in base[:-1]]
np.savez(out, FF=FF, TT=TT, FT=FT, CORR=CORR, VS=VS, meta=json.dumps(res))
meas = np.einsum("a,kab,b->k", lrv, FF, lrv)
pred = np.einsum("a,kab,b->k", lrv, TT + CORR, lrv)
tonly = np.einsum("a,kab,b->k", lrv, TT, lrv)
quad = np.einsum("a,kaa->k", lrv ** 2, FF)
for k, mname in enumerate(metrics):
    print(f"{mname:7s} joint meas {meas[k]:.5g} pred {pred[k]:.5g} log {math.log(meas[k]/pred[k]):+.4f} | t-only {tonly[k]:.5g} quadrature {quad[k]:.5g}")
print("gain: sum eta|G|_1 =", float((lrv * np.array(res['l1'])).sum()), "executed", {k: v["gain"] for k, v in ex.items()})
print("executed F / first-order F:", {k: v["F"] / meas[-2] for k, v in ex.items()}, "H:", {k: v["H"] / meas[-1] for k, v in ex.items()})
