"""Forward-only conditional-Gaussian replica of the dense proxy at virtual width w (forward_dense.md, Theorem R), and
the two forward-only roles' estimators in the readout limit. A numerical CHECK of the derivation: it supplies no
constant of any certificate.

Shape: width n = 256 w, head dim 64, heads 4 w, KV heads w, SwiGLU hidden 704 w, depth 4, T = 64 token columns
(a step row and a held-out row of 32 positions), vocabulary K = 50304, Zipf targets.
Every fresh Gaussian matrix W (entries N(0, 1/fan_in)) is never drawn: W X = Z chol(X^T X / fan_in)^T.
"""
import math

import torch
import torch.nn.functional as F

from tensor_engine.primitives.rope import rotary

K_CLASSES, P, HEAD, DEPTH, BASE = 50304, 32, 64, 4, 256
T = 2 * P
EPS = torch.finfo(torch.float64).eps


def root(g):
    """A square root R (T x T) with R R^T = g, for a PSD g of any rank."""
    lam, vec = torch.linalg.eigh(g)
    return vec * lam.clamp_min(0).sqrt()


def apply_fresh(x, rows, gen):
    """W x for a fresh rows x n matrix of N(0, 1/n) entries, given x (n x T): rows i.i.d. N(0, x^T x / n)."""
    gram = x.T @ x / x.shape[0]
    return torch.randn(rows, x.shape[1], generator=gen, dtype=x.dtype) @ root(gram).T


def rms_norm(x):
    return x / (x.pow(2).mean(0, keepdim=True) + EPS).sqrt()


def attention(xn, w, gen, qk_norm=True):
    """The GQA causal attention's output particles y ((4w * 64) x T) from the normed stream xn (n x T)."""
    heads, kv = 4 * w, w

    def split(z, h):    # (h*64, T) -> (2, P, h, 64)
        return z.reshape(h, HEAD, 2, P).permute(2, 3, 0, 1)
    q, k, v = split(apply_fresh(xn, heads * HEAD, gen), heads), split(apply_fresh(xn, kv * HEAD, gen), kv), \
        split(apply_fresh(xn, kv * HEAD, gen), kv)
    if qk_norm:
        q, k = F.rms_norm(q, (HEAD,)), F.rms_norm(k, (HEAD,))
    q, k = rotary(q), rotary(k)
    y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True,
                                       enable_gqa=True)        # (2, heads, P, 64)
    return y.permute(1, 3, 0, 2).reshape(heads * HEAD, T)


def forward(w, ids, gen, grams=False, flip=False):
    """The final stream x (n x T) of the replica at virtual width w on the token ids (T,); with ``grams`` also the
    stream Gram after each sublayer. ``flip``: the held-out row's embeddings negated (an equally likely init: the
    antithetic twin on the same draws, valid only when the two rows share no id)."""
    n = BASE * w
    distinct, inverse = torch.unique(ids, return_inverse=True)
    x = torch.randn(n, len(distinct), generator=gen, dtype=torch.float64)[:, inverse]
    if flip:
        x = torch.cat((x[:, :P], -x[:, P:]), 1)
    trace = [x.T @ x / n]
    for _ in range(DEPTH):
        y = attention(rms_norm(x), w, gen)
        x = x + apply_fresh(y, n, gen)
        trace.append(x.T @ x / n)
        xn = rms_norm(x)
        hidden = F.silu(apply_fresh(xn, 11 * n // 4, gen)) * apply_fresh(xn, 11 * n // 4, gen)
        x = x + apply_fresh(hidden, n, gen)
        trace.append(x.T @ x / n)
    return (x, trace) if grams else x


def zipf():
    p = 1 / torch.arange(1, K_CLASSES + 1, dtype=torch.float64)
    return p / p.sum()


def data(seed):
    """(ids (T,), distinct by rejection; the step row's targets (P,)) of replica ``seed``."""
    gen = torch.Generator().manual_seed(seed)
    while True:
        ids = torch.randint(0, K_CLASSES, (T,), generator=gen)
        if len(torch.unique(ids)) == T:
            break
    targets = torch.multinomial(zipf(), P, True, generator=gen)
    return ids, targets


def class_maps(targets):
    """(labels C, onehot (P x D), pi on C)."""
    labels = torch.unique(targets)
    return labels, (targets[:, None] == labels[None]).to(torch.float64), zipf()[labels]


def _quadratic(x0, x1, pi):
    """(a, b0) from the halves' shifted logit derivatives x (held rows x D)."""
    a = ((x0 + x1) / 2 @ (pi - 1 / K_CLASSES)).mean()
    b = ((x0 * x1).sum(1) - x0.sum(1) * x1.sum(1) / K_CLASSES).mean() / K_CLASSES
    return a.item(), b.item()


def out_particles(z, targets):
    """(a, b) of out.weight alone, Adam at eps -> 0 (psi = sign), Lambda = 1, from the particles z (n x T)."""
    _, onehot, pi = class_maps(targets)
    step, held = z[:, :P], z[:, P:]
    seeds = (1 / K_CLASSES - onehot) / P                     # (P, D)
    sign_c = torch.sign(step @ seeds)                         # (n, D)
    sign_rest = torch.sign(step.sum(1, keepdim=True))         # (n, 1)
    halves = []
    for h in (0, 1):
        e_c = 2 * held[h::2].T @ sign_c[h::2] / z.shape[0]    # (held, D)
        e_rest = 2 * held[h::2].T @ sign_rest[h::2] / z.shape[0]
        halves.append(-e_c + e_rest)
    return _quadratic(*halves, pi)


def rho(kt, ell):
    """(K ell)_a / sqrt(ell^T K ell) over held rows a, for step-row vectors ell (P x m)."""
    ss, hs = kt[:P, :P], kt[P:, :P]
    return hs @ ell / ((ell * (ss @ ell)).sum(0)).sqrt()


def stiefel_factor(n):
    """c_n = sqrt(n/2) Gamma(n/2) / Gamma((n+1)/2): E of a degree-1 homogeneous function of a Haar Stiefel row
    (times sqrt n) over its Gaussian value."""
    return math.exp(0.5 * math.log(n / 2) + math.lgamma(n / 2) - math.lgamma((n + 1) / 2))


def out_kernel(kt, targets, n=None):
    """(E[a | K~], the product form of E[b | K~]) of out.weight from the normalised Gram kt (T x T): Proposition O."""
    _, onehot, pi = class_maps(targets)
    seeds = (1 / K_CLASSES - onehot) / P
    c = math.sqrt(2 / math.pi) * (1.0 if n is None else stiefel_factor(n))
    x = c * (-rho(kt, seeds) + rho(kt, torch.ones(P, 1, dtype=kt.dtype)))
    return _quadratic(x, x, pi)


def norm_particles(hn, targets):
    """(a, b0, radial / 2) of the final norm.weight alone (eta = 1, n sigma_out = 16), the readout-limit Gaussian
    fields integrated exactly, from the normed particles hn (n x T)."""
    _, onehot, pi = class_maps(targets)
    step, held = hn[:, :P], hn[:, P:]
    m = step @ onehot                                         # (n, D) class sums
    den = (m.pow(2).sum(1) - step.sum(1).pow(2) / K_CLASSES).sqrt()
    feat = m / den[:, None]
    halves = [16 * math.sqrt(2 / math.pi) * 2 * held[h::2].T @ feat[h::2] / hn.shape[0] for h in (0, 1)]
    a, b0 = _quadratic(*halves, pi)
    return a, b0, held.pow(2).mean().item()


def b_norm(b0, radial_half, distinct):
    """E[b] of norm.weight: b0 plus b_perp = (K - 1 - D) / (2 K) * radial (`kappa._perp` at the proxy's own shape)."""
    return b0 + (K_CLASSES - 1 - distinct) / K_CLASSES * radial_half
