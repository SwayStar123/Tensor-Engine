"""Engine comparison (PR #235 routed_law): exact Switch-style (softmax over all N, top-k, unnormalised weights, c=1,
Gaussian values v=1, mu4=3) statistics vs the engine's 2^14-position draw and its seed-to-seed spread."""
import sys, os
sys.path.insert(0, '.')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import routing_common as rc
from routing_common import *

PR = '/tmp/claude-0/-home-user-Tensor-Engine/ca57f787-03a8-55f4-a5f9-c099035586f9/scratchpad/pr235'
P = 1 << 14
CFG = [(8, 2, 1.0), (32, 1, 1.0), (64, 8, 1.0)]
exact = {}
for (N, k, sg) in CFG:
    EQ1 = M([1], [], N, k, sg); EQ2 = M([2], [], N, k, sg); EQ3 = M([3], [], N, k, sg); EQ4 = M([4], [], N, k, sg)
    EQ22 = EQ4 + (M([2, 2], [], N, k, sg) if k >= 2 else 0.0)
    EQ2P2 = EQ22 + (M([2], [2], N, k, sg) if k < N else 0.0)
    Es = EsqrtQ2(N, k, sg)
    ey2 = EQ2
    exact[(N, k, sg)] = dict(
        ey2=ey2, vals_ms=EQ2 / N, vals_abs=EQ1 / N, vals_kurt=N * EQ4 / EQ2 ** 2,
        logit_ms=(EQ2 - 2 * EQ3 + EQ2P2) / N, abs_y=math.sqrt(2 / math.pi) * Es, kurt_y=3 * EQ22 / EQ2 ** 2)
    print(f"(N,k,sigma)=({N},{k},{sg}) exact: " + ", ".join(f"{a}={b:.6f}" for a, b in exact[(N, k, sg)].items()))


def stats_numpy(N, k, sg, seed):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((P, N)) * sg
    Y = rng.standard_normal((P, N))
    p = softmax(z); m = topk_mask(z, k)
    a = np.where(m, p, 0.0)
    out = np.sum(a * Y, 1)
    g = a * Y - p * out[:, None]
    ms = np.mean(out ** 2)
    return dict(ey2=ms, vals_ms=np.mean(a ** 2), vals_abs=np.mean(a), vals_kurt=np.mean(a ** 4) / np.mean(a ** 2) ** 2,
                logit_ms=np.mean(g ** 2), abs_y=np.mean(np.abs(out)), kurt_y=np.mean(out ** 4) / ms ** 2)

print()
for (N, k, sg) in CFG:
    S = [stats_numpy(N, k, sg, 100 + s) for s in range(40)]
    print(f"--- (N,k,sigma)=({N},{k},{sg}): 2^14-position draws, 40 numpy seeds: mean over seeds, relative std across seeds (the single-draw error), bias vs exact")
    for key in exact[(N, k, sg)]:
        v = np.array([s[key] for s in S]); ex = exact[(N, k, sg)][key]
        print(f"   {key:9s} exact={ex:.6f}  seed-mean={v.mean():.6f}  rel.std={v.std(ddof=1) / v.mean():.2%}  min/max dev={(v.min() / ex - 1):+.2%}/{(v.max() / ex - 1):+.2%}  mean bias={(v.mean() / ex - 1):+.2%} (se of mean {v.std(ddof=1) / math.sqrt(len(v)) / ex:.2%})")

# ---- the engine's own conventions: torch_ops.route on the engine's draw (seed 0, same generator order as routed_law)
print()
try:
    import torch
    sys.path.insert(0, PR)
    from tensor_engine import torch_ops
    import inspect
    print('engine torch_ops.route signature:', inspect.signature(torch_ops.route))
    for (N, k, sg) in CFG:
        gen = torch.Generator().manual_seed(0)
        normal = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64)
        ranking = normal(P, 1, N) * sg
        other, y = normal(P, 1, N), normal(P, 1, N, 1)
        r = ranking.detach().clone().requires_grad_()
        values = y.clone().requires_grad_()
        x = torch.softmax(r, dim=-1)                          # emulates the order-preserving softmax chain op
        x.retain_grad()
        index = x.detach().topk(k, dim=-1).indices
        out = torch_ops.route(x, values, k, False, 1.0, index=index)       # normalize=False, scale=1
        out.sum().backward()
        o = out.detach().reshape(-1).numpy()
        gl = r.grad.reshape(P, N).numpy(); gv = values.grad.reshape(P, N).numpy()
        ms = float(np.mean(o ** 2))
        eng = dict(ey2=ms, vals_ms=float(np.mean(gv ** 2)), vals_abs=float(np.mean(np.abs(gv))), vals_kurt=float(np.mean(gv ** 4) / np.mean(gv ** 2) ** 2),
                   logit_ms=float(np.mean(gl ** 2)), abs_y=float(np.mean(np.abs(o))), kurt_y=float(np.mean(o ** 4) / ms ** 2))
        # numpy replication of the same draw for convention check (values.grad == a_e)
        print(f"engine route() draw seed 0, (N,k,sigma)=({N},{k},{sg}): " + ", ".join(f"{a}={b:.6f}" for a, b in eng.items()))
        print("   dev vs exact: " + ", ".join(f"{a}={eng[a] / exact[(N, k, sg)][a] - 1:+.2%}" for a in eng))
        # convention checks: values.grad off-selection is zero; values.grad = softmax weight on selected (normalize False)
        mask = torch.zeros(P, 1, N, dtype=torch.float64).scatter_(-1, index, 1.0)
        wsel = (x.detach() * mask).reshape(P, N).numpy()
        print(f"   values.grad == softmax(z)_e * 1[e in S] (unnormalised, softmax over all N): max abs diff {np.max(np.abs(gv - wsel)):.2e}; "
              f"sum of values.grad per position mean {gv.sum(1).mean():.4f} (<1 -> not renormalised)")
        # and with normalize=True the rows would sum to 1
except Exception as e:
    import traceback; traceback.print_exc()
    print('could not run engine route directly:', e)
