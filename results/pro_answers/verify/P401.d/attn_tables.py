"""astra section 5: with fresh centered Gaussian terminal projections and only Q/K trained, the whole-write rho is 0
in width for ARBITRARY attention tables, adversarially chosen ones included. A mixed pre-norm stack (attention +
ReLU MLP per unit, c = L^-1/2, T tokens, causal tables), float64; the tables are free parameters maximised for rho by
gradient ascent with every initial matrix in view. Negative control: the attention value and output projections shared by all units."""
import torch

L, T, STEPS = 4, 4, 300
torch.set_num_threads(4)


def norm(h):
    return h / h.pow(2).mean(-1, keepdim=True).sqrt()


def rho(logits, W, shared):
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    h, writes = W["emb"], []
    for l in range(L):
        P = torch.softmax(logits[l].masked_fill(~mask, -float("inf")), -1)
        attn = L ** -0.5 * (P @ norm(h) @ W["v"][0 if shared else l].T) @ W["o"][0 if shared else l].T
        mid = h + attn
        mlp = L ** -0.5 * torch.relu(norm(mid) @ W["a"][l].T) @ W["b"][l].T
        writes.append((attn + mlp).reshape(-1))
        h = mid + mlp
    U = torch.stack(writes)
    G = U @ U.T
    return (G.sum() / G.trace() - 1) / (L - 1)


def worst(n, seed, shared=False):
    g = torch.Generator().manual_seed(seed)
    W = {k: torch.randn(L, n, n, dtype=torch.float64, generator=g) / n ** 0.5 for k in "voab"}
    W["emb"] = torch.randn(T, n, dtype=torch.float64, generator=g)
    logits = torch.zeros(L, T, T, dtype=torch.float64, requires_grad=True)
    uniform = float(rho(logits, W, shared))
    opt = torch.optim.Adam([logits], lr=0.2)
    for _ in range(STEPS):
        opt.zero_grad()
        (-rho(logits, W, shared)).backward()
        opt.step()
    return uniform, float(rho(logits, W, shared))


for shared in (False, True):
    print("\n## NEGATIVE CONTROL: value and output projections shared by all units" if shared else
          "## fresh output projections: rho at uniform tables, and maximised over the tables (3 seeds)")
    for n in (64, 256, 1024):
        rows = [worst(n, seed, shared) for seed in range(3)]
        print(f"n={n:5d}: uniform {[round(u, 4) for u, _ in rows]}  maximised {[round(m, 4) for _, m in rows]}  "
              f"mean max x sqrt(n) = {sum(m for _, m in rows) / 3 * n ** 0.5:.2f}")
