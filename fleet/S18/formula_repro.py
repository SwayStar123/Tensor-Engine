"""F200-S18 formula-level repros: the engine's own first-step functions (`tensor_engine.step_constants`) against a
torch Monte Carlo of the quantity each says it computes, 3 seeds each. No compiled core needed.
Run: python fleet/S18/formula_repro.py"""
import math
import numpy as np
import torch
from tensor_engine import step_constants as sc
from tensor_engine.use_kernels import Uses, coherence, equicorrelated

N = 2_000_000
SEEDS = (11, 22, 33)


def mc(f):
    out = []
    for s in SEEDS:
        gen = torch.Generator().manual_seed(s)
        out.append(float(f(lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64),
                           lambda *shape: torch.rand(*shape, generator=gen, dtype=torch.float64))))
    return out


def show(tag, engine, runs):
    print(f"{tag}: engine {engine:.4f}  MC {', '.join(f'{r:.4f}' for r in runs)}  "
          f"engine/MC {', '.join(f'{engine / r:.3f}' for r in runs)}")


def law(k, x, delta, coh=None):
    return sc.GradientLaw(1, sc.dense_columns(1, k, x), 1.0, delta, k, True, x, 1.0, coherence=coh)


print("A. expected_l1 (step_constants.py:1213): K uses whose inputs are correlated, signals independent")
for k, rho in ((4, 0.5), (4, 1.0), (16, 0.5)):
    ident = Uses(np.eye(1), 0.0)                    # seq 1, batch k: across-sequence correlation rho of the inputs
    coh = coherence(Uses(np.eye(1), rho), ident, k, gamma=ident)
    engine = sc.expected_l1(law(k, sc.Stat(1.0), sc.Stat(1.0), coh))

    def run(randn, rand, k=k, rho=rho):
        x = math.sqrt(rho) * randn(N, 1) + math.sqrt(1 - rho) * randn(N, k)     # one entry j at the k uses
        return (randn(N, k) * x).sum(1).abs().mean()                             # G_ij = Sum_u delta_u x_u
    show(f"  K={k} rho_x={rho} (effective_uses {coh.effective_uses:.2f})", engine, mc(run))

print("B. expected_l1 (1213) / gamma_root (886): relu input at K uses (energy has an atom at 0; Gamma-matched)")
relu = sc.Stat(math.sqrt(0.5), abs_mean=1 / math.sqrt(2 * math.pi), kurt=6.0)
for k in (2, 3, 4, 8):
    engine = sc.expected_l1(law(k, relu, sc.Stat(1.0)))
    show(f"  K={k}", engine, mc(lambda randn, rand, k=k: (randn(N, k) * randn(N, k).relu()).sum(1).abs().mean()))

print("C. sum_root (951-962): lookup column selected by c uses, signal g * relu'(z) (kurtosis 6): clipped Edgeworth")
masked = sc.Stat(math.sqrt(0.5), abs_mean=0.5 * math.sqrt(2 / math.pi), kurt=6.0)
for c in (2, 3, 4):
    engine = sc.sum_root(c, masked) * sc.sign_mean() * masked.rms

    def run(randn, rand, c=c):
        return (randn(N, c) * (rand(N, c) < 0.5)).sum(1).abs().mean()
    show(f"  c={c}", engine, mc(run))
print("C'. sum_root: the cross-entropy two-point signal p - onehot (a lookup straight into the logits), V=100")
v = 100
ce = sc._loss_stat(v, (1 - 1 / v) / v, 1)
for c in (2, 3, 4):
    engine = sc.sum_root(c, ce) * sc.sign_mean() * ce.rms

    def run(randn, rand, c=c):
        hit = (rand(N // 10, c) < 1 / v).double().sum(1)         # uses whose target is this class
        return (c / v - hit).abs().mean()
    show(f"  c={c} (kurtosis {ce.kurt:.1f})", engine, mc(run))

print("D. block_rank_one_step columns (1690): ||delta||_2 of one use's cross-entropy signal, entries read independent")
for v in (8, 100):
    d = sc._loss_stat(v, (1 - 1 / v) / v, 1)
    engine = d.rms * sc.gamma_root_var(v, (d.kurt - 1.0) * sc.profile_square(d))

    def run(randn, rand, v=v):
        y = (rand(N // 20) * v).long()
        delta = torch.full((N // 20, v), 1 / v, dtype=torch.float64)
        delta[torch.arange(N // 20), y] -= 1
        return delta.norm(dim=1).mean()
    show(f"  V={v}", engine, mc(run))

print("E. ParamStep.gain on a sphere (1875): E<G,T(G)> / sqrt(E||T(G)||^2) read as E[<G,T(G)> / ||T(G)||] (SGD, T = G)")
for m, n, k in ((4, 4, 1), (16, 16, 1), (64, 64, 1), (16, 16, 4)):
    lw = sc.GradientLaw(m, sc.dense_columns(n, k, sc.Stat(1.0)), 1.0, sc.Stat(1.0), k, True, sc.Stat(1.0), 1.0)
    engine = lw.grad_f2() / math.sqrt(lw.grad_f2())          # `SGD.first_step`: gain / fro (radius 1)

    def run(randn, rand, m=m, n=n, k=k):
        b = 20000
        return torch.einsum("bmk,bnk->bmn", randn(b, m, k), randn(b, n, k)).flatten(1).norm(dim=1).mean()
    show(f"  rows={m} cols={n} K={k}", engine, mc(run))

print("F. Elementwise.first_step whole vector (calculus.py:1740): sqrt(numel E||g||^2) for E[sqrt(numel) ||g||]")
for m in (1, 2, 8):
    show(f"  numel={m}", math.sqrt(m * m), mc(lambda randn, rand, m=m: math.sqrt(m) * randn(N, m).norm(dim=1).mean()))
