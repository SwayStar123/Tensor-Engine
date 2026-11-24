import sys, math, torch
sys.path.insert(0, "/home/user/Tensor-Engine")
from tensor_engine.primitives.rope import rotary
import mpmath as mp
torch.set_num_threads(1)
T, R, D, HEADS = 64, 32, 64, 4

def pattern_K0(cross=((15, 0),)):
    ids = list(range(T))
    for h, s in cross:
        ids[R + h] = s
    ids = torch.tensor(ids)
    return (ids[:, None] == ids[None, :]).double()

def hermite_a2(n=40):
    mp.mp.dps = 25
    phi = lambda z: mp.exp(-z*z/2)/mp.sqrt(2*mp.pi)
    silu = lambda z: z/(1+mp.exp(-z))
    He = lambda k, z: mp.hermite(k, z/mp.sqrt(2)) * 2**(-mp.mpf(k)/2)
    return [float(mp.quad(lambda z: silu(z)*He(k, z)*phi(z), [-mp.inf, -10, 0, 10, mp.inf])**2/mp.factorial(k)) for k in range(n)]

A2 = None
def G(C):
    global A2
    if A2 is None:
        A2 = hermite_a2()
    out = torch.zeros_like(C)
    p = C.clone()
    for a in A2:
        out += a * p
        p = p * C
    return out

def N(K):
    d = K.diagonal().sqrt()
    return K / d[:, None] / d[None, :]

def sqrtm(C):
    w, V = torch.linalg.eigh(C)
    return V * w.clamp_min(0).sqrt()

def rope_row(x):
    # x: (..., positions R, channels D): engine rotary over positions 0..R-1 (layout batch, seq, heads, dim)
    shp = x.shape
    y = rotary(x.reshape(-1, R, 1, D).transpose(0, 0).contiguous())
    return y.reshape(shp)

def attention_weights(q, k):
    # q (N, H, T, D), k (N, T, D) jointly Gaussian rows; returns per-row-block A (N, H, 2, R, R)
    q = q * (D ** 0.5) / q.norm(dim=-1, keepdim=True)
    k = k * (D ** 0.5) / k.norm(dim=-1, keepdim=True)
    mask = torch.ones(R, R, dtype=torch.bool).tril()
    As = []
    for r in range(2):
        qr = rope_row(q[:, :, r*R:(r+1)*R].contiguous())
        kr = rope_row(k[:, r*R:(r+1)*R].contiguous())
        s = qr @ kr[:, None].transpose(-1, -2) / D ** 0.5
        As.append(torch.softmax(s.masked_fill(~mask, -math.inf), -1))
    return As

def att_samples(C, n, gen, batch=500):
    """Y summands (n, T, T) at C: (1/4) sum_h A_h C A_h^T, A_h block diagonal."""
    L = sqrtm(C)
    out = []
    for i in range(0, n, batch):
        b = min(batch, n - i)
        k = (L @ torch.randn(b, T, D, generator=gen, dtype=torch.float64))
        q = (L @ torch.randn(b, HEADS, T, D, generator=gen, dtype=torch.float64))
        AS, AH = attention_weights(q, k)
        Y = torch.zeros(b, T, T, dtype=torch.float64)
        blocks = {(0, 0): (AS, AS), (1, 1): (AH, AH), (1, 0): (AH, AS), (0, 1): (AS, AH)}
        for (r, s), (Ar, As_) in blocks.items():
            Cb = C[r*R:(r+1)*R, s*R:(s+1)*R]
            Y[:, r*R:(r+1)*R, s*R:(s+1)*R] = (Ar @ Cb @ As_.transpose(-1, -2)).mean(1)
        out.append(Y)
    return torch.cat(out)

def recursion(K0, n, gen, layers=4, keep=False):
    K = K0.clone()
    for _ in range(layers):
        K = K + att_samples(N(K), n, gen).mean(0)
        K = K + G(N(K))
    return N(K)

def rho(Kt, a_idx, l):
    KHS, KSS = Kt[R:, :R], Kt[:R, :R]
    return (KHS @ l) / torch.sqrt(l @ KSS @ l)

def a_out(Kt, Kcls, gen, draws=4000, sign=+1):
    """E over step targets c_i ~ Zipf(Kcls) iid of mean_a sum_{c in C} (pi_c - 1/K) X_ac,
    X_ac = sqrt(2/pi)(rho_a(1_S) - rho_a(l_c)); sign=+1: l_c = 1_S/K - s_c (my reading of the engine);
    sign=-1: l_c = s_c (the claims' Prop. F)."""
    w = torch.tensor([1 / (i + 1) for i in range(Kcls)], dtype=torch.float64)
    pi = w / w.sum()
    one = torch.ones(R, dtype=torch.float64)
    r1 = rho(Kt, None, one)
    vals = []
    for _ in range(draws):
        y = torch.multinomial(pi, R, replacement=True, generator=gen)
        tot = torch.zeros(R, dtype=torch.float64)
        for c in torch.unique(y):
            s = (y == c).double()
            l = one / Kcls - s if sign > 0 else s
            tot += (pi[c] - 1 / Kcls) * math.sqrt(2 / math.pi) * (r1 - rho(Kt, None, l))
        vals.append(tot.mean())
    v = torch.stack(vals)
    return v.mean().item(), (v.std() / math.sqrt(len(v))).item()
