"""Checks of tok.md on the materialised dense Llama (`experiments/models/llama.py`) with the limit's init law (tok
N(0, 1), hidden matrices N(0, 1/fan_in), reduced readout rows N(0, (16/n)^2) as `tp.kappa._classes`), B = 1, P = 32,
on the coincidence event (one held position a' carries the id of step position q):
 (1) off the event the held-out logits do not move (Theorem 1): max |fdot| printed for an id-disjoint pair;
 (2) the exact forward-mode derivative (JVP) of the held-out logits along u = -sign(G) gives a and b (Theorem 2);
 (3) the per-particle Gaussian law of the backward field (Theorem 5): sum_i d_i sign(G_i) against
     sqrt(2/pi) (d . G) / rms(G);
 (4) the on-event means a, b by width (illustration of the size of the width bias; never a certificate constant).
Usage: python tangent.py --width 256 --reps 400 [--float32]"""
import argparse, math, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import torch
torch.set_num_threads(1)
import torch.nn.functional as F
from experiments.models.llama import Llama


def sdpa(q, k, v, is_causal=True, enable_gqa=True):
    """`F.scaled_dot_product_attention` (causal, GQA) written out: its CPU kernel has no double backward."""
    k, v = (x.repeat_interleave(q.shape[1] // x.shape[1], 1) for x in (k, v))
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    mask = torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool).tril()
    return torch.softmax(scores.masked_fill(~mask, -math.inf), -1) @ v


_reference = F.scaled_dot_product_attention
_q, _k, _v = torch.randn(2, 8, 5, 64), torch.randn(2, 2, 5, 64), torch.randn(2, 2, 5, 64)
assert torch.allclose(sdpa(_q, _k, _v), _reference(_q, _k, _v, is_causal=True, enable_gqa=True), atol=1e-5)
F.scaled_dot_product_attention = sdpa

p = argparse.ArgumentParser()
p.add_argument("--width", type=int, default=256)
p.add_argument("--reps", type=int, default=200)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--float32", action="store_true")
a = p.parse_args()
n, P, K = a.width, 32, 50304
dt = torch.float32 if a.float32 else torch.float64
gen = torch.Generator().manual_seed(a.seed)
law = 1 / torch.arange(1, K + 1, dtype=torch.float64)
law = law / law.sum()
model = Llama(n, 4, 2 * P, P).to(dt)
for q_ in model.parameters():
    q_.requires_grad_(False)

def trunk(x):
    for block in model.blocks:
        x = block(x)
    return model.norm(x)

def draw():
    for name, w in model.named_parameters():
        if name == "tok.weight":
            w.normal_(0, 1, generator=gen)
        elif w.dim() == 2 and not name.startswith("out"):
            w.normal_(0, w.shape[1] ** -0.5, generator=gen)

acc, t0 = [], time.time()
off_event = 0.0
for rep in range(a.reps):
    draw()
    hit = int(torch.randint(0, P, (1,), generator=gen))        # held position a'
    src = int(torch.randint(0, P, (1,), generator=gen))        # step position q
    ids = torch.arange(2 * P).reshape(2, P).clone()
    targets = torch.multinomial(law, P, True, generator=gen)
    labels = torch.unique(targets)
    d = len(labels)
    onehot = (targets[:, None] == labels[None]).to(dt)
    seeds = torch.cat((1 / K - onehot, torch.full((P, 1), 1 / K, dtype=dt)), 1) / P
    w_out = torch.randn(d + 1, n, generator=gen, dtype=dt) * (16 / n)
    w_out[-1] *= math.sqrt(K - d)
    pi = law[labels].to(dt)

    def stats(ids):
        x0 = model.tok.weight[ids].clone().requires_grad_(True)
        z = trunk(x0)
        (g,) = torch.autograd.grad(((z[0] @ w_out.T) * seeds).sum(), x0, retain_graph=True)
        assert float(g[1].abs().max()) == 0.0                   # the step's gradient does not reach the held row
        u = -torch.sign(g[0, src])
        shared = ids[1] == ids[0, src]
        tangent = torch.zeros_like(x0)
        tangent[1, shared] = u
        _, dz = torch.autograd.functional.jvp(trunk, x0.detach(), tangent)
        halves = torch.stack([2 * dz[1][:, h::2] @ w_out[:, h::2].T for h in (0, 1)])
        return x0, z, g, u, halves

    if rep < 3:                                                 # (1): id-disjoint rows
        *_, halves = stats(ids)
        off_event = max(off_event, float(halves.abs().max()))
    ids[1, hit] = ids[0, src]
    x0, z, g, u, halves = stats(ids)

    def shifted(f):
        return f[:, :d] - (f[:, d] / (K - d))[:, None]
    x, y = shifted(halves[0]), shifted(halves[1])
    a_val = float((shifted(halves.mean(0)) @ (pi - 1 / K)).mean())
    b_val = float((((x * y).sum(1) - x.sum(1) * y.sum(1) / K).mean()) / K)
    # (3): the coincident position's own logit on the class of the step position's target
    c = int((labels == targets[src]).nonzero())
    (dvec,) = torch.autograd.grad(z[1, hit] @ w_out[c], x0)
    dvec, gv = dvec[1, hit], g[0, src]
    s_emp = float(dvec @ u)
    s_gauss = float(-math.sqrt(2 / math.pi) * (dvec @ gv) / gv.pow(2).mean().sqrt())
    jvp_c = float(halves.mean(0)[hit, c])
    acc.append((a_val, b_val * K, s_emp, s_gauss, abs(s_emp - jvp_c), float(g[0, src].abs().min() / g[0, src].abs().mean())))
r = torch.tensor(acc, dtype=torch.float64)
m, se = r.mean(0), r.std(0) / math.sqrt(len(r))
print(f"width {n} (w = {n / 256:g}) reps {a.reps} dtype {dt} [{time.time() - t0:.0f}s]")
print(f"  off the event: max |fdot| over 3 id-disjoint pairs = {off_event:.3e}")
print(f"  on the event: a = {m[0]:.5f} +- {se[0]:.5f} (sd {r[:, 0].std():.4f});  K b = {m[1]:.5f} +- {se[1]:.5f} "
      f"(sd {r[:, 1].std():.4f});  kappa-like K b / a = {m[1] / m[0]:.4f}")
print(f"  sum_i d_i sign(G_i) = {m[2]:.5f} +- {se[2]:.5f};  Gaussian formula = {m[3]:.5f} +- {se[3]:.5f};  "
      f"mean of (emp - formula) = {(r[:, 2] - r[:, 3]).mean():+.5f} +- {(r[:, 2] - r[:, 3]).std() / math.sqrt(len(r)):.5f}; "
      f"ratio of means {m[2] / m[3]:.4f}")
print(f"  JVP against the backward pairing: max |difference| = {r[:, 4].max():.2e};  min_i |G_i| / mean_i |G_i| "
      f"(smallest over reps) = {r[:, 5].min():.2e}")
