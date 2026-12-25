"""F200-V19: adversarial checks of the init row-moment claims (see PREREG.md). Writes results.json."""
import json
import math
import sys

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
G = torch.Generator().manual_seed(19)
OUT = {}


def kurt(sq, weights=None):
    """K = E s^2 / (E s)^2 of squared norms ``sq`` and its delta-method standard error (None when exact)."""
    if weights is not None:
        m, m2 = (weights * sq).sum(), (weights * sq * sq).sum()
        return (m2 / m ** 2).item(), None
    m, m2 = sq.mean(), (sq * sq).mean()
    k = m2 / m ** 2
    influence = sq * sq / m ** 2 - 2 * m2 * sq / m ** 3
    return k.item(), (influence.std() / math.sqrt(len(sq))).item()


def verdict(ratio, se):
    if se == 0:  # a deterministic square norm: the comparison is exact
        return "holds" if math.isclose(ratio, 1, rel_tol=1e-12) else "breaks"
    z = abs(ratio - 1) / se
    return "holds" if z <= 4 else "breaks" if z > 6 else "unclear"


# ---------- C1: one linear map --------------------------------------------------------------------------------------

def draw_w(kind, shape):
    if kind == "gauss":
        return torch.randn(shape, generator=G)
    if kind == "trunc2":
        w = torch.empty(shape)
        torch.nn.init.trunc_normal_(w, std=1.0, a=-2.0, b=2.0, generator=G)
        return w
    if kind == "uniform":
        return torch.rand(shape, generator=G) * 2 - 1
    return torch.randint(0, 2, shape, generator=G) * 2.0 - 1  # rademacher


def x_laws(n):
    """Finite-support input laws (rows, probabilities)."""
    heavy = torch.ones(2, n)
    heavy[1] *= 30.0
    eye = torch.eye(n)
    scales = torch.tensor([1.0, 3.0, 9.0, 27.0, 81.0, 243.0])[:n]
    common = torch.ones(n) / math.sqrt(n)
    corr = torch.stack([common * 5 + eye[0], common * 5 - eye[0], -common * 5 + eye[1], common * 0.1 + eye[2]])
    return {"heavy_scale_mixture": (heavy, torch.tensor([0.99, 0.01])),
            "one_hot_sparse": (eye, torch.full((n,), 1 / n)),
            "one_hot_heavy": (eye * scales[:, None], torch.full((n,), 1 / n)),
            "correlated_coords": (corr, torch.full((4,), 0.25))}


def c1_cell(kind, law, n_out, n_in, samples=1_000_000, chunk=250_000):
    rows, probs = x_laws(n_in)[law]
    kx, _ = kurt((rows ** 2).sum(1), probs)
    sq = []
    for _ in range(samples // chunk):
        x = rows[torch.multinomial(probs, chunk, replacement=True, generator=G)]
        w = draw_w(kind, (chunk, n_out, n_in))
        sq.append((torch.einsum("boi,bi->bo", w, x) ** 2).sum(1))
    ky, se = kurt(torch.cat(sq))
    claim = kx * (1 + 2 / n_out)
    # exact fourth moment for i.i.d. entries of kurtosis kappa: factor 1 + (2 + (kappa - 3) p4) / n_out
    kappa = {"gauss": 3.0, "uniform": 1.8, "rademacher": 1.0}.get(kind)
    if kappa is None:
        big = draw_w(kind, (4_000_000,))
        kappa = ((big ** 4).mean() / (big ** 2).mean() ** 2).item()
    r2 = (rows ** 2).sum(1)
    p4 = ((probs * (rows ** 4).sum(1)).sum() / (probs * r2 ** 2).sum()).item()
    exact = kx * (1 + (2 + (kappa - 3) * p4) / n_out)
    return {"init": kind, "x": law, "n_out": n_out, "n_in": n_in, "K_x": kx, "K_y_mc": ky, "se": se,
            "claim": claim, "ratio_to_claim": ky / claim, "exact_iid_formula": exact, "kappa_w": kappa,
            "verdict": verdict(ky / claim, se / claim)}


def c1_tied(n_out, n_in, samples=1_000_000):
    u = torch.zeros(n_out)
    u[0] = 1.0
    w = torch.randn(samples, n_out, n_in, generator=G)
    x = torch.einsum("boi,o->bi", w, u)
    y = torch.einsum("boi,bi->bo", w, x)
    kx, sex = kurt((x ** 2).sum(1))
    ky, se = kurt((y ** 2).sum(1))
    claim = (1 + 2 / n_in) * (1 + 2 / n_out)
    return {"init": "gauss", "x": "tied x = W^T u", "n_out": n_out, "n_in": n_in, "K_x_exact": 1 + 2 / n_in,
            "K_x_mc": kx, "K_y_mc": ky, "se": se, "claim": claim, "ratio_to_claim": ky / claim,
            "verdict": verdict(ky / claim, se / claim)}


def c1_pooled(n_out, n_in, batch, collinear, samples=400_000):
    """K of the batch-mean square norm for B rows sharing one W."""
    x = torch.randn(batch, n_in, generator=torch.Generator().manual_seed(7))
    if collinear:
        x = x[:1] * torch.arange(1, batch + 1)[:, None]
    w = torch.randn(samples, n_out, n_in, generator=G)
    ky, se = kurt((torch.einsum("soi,bi->sbo", w, x) ** 2).sum(2).mean(1))
    gram = x @ x.T
    exact = 1 + 2 / n_out * (gram ** 2).sum().item() / gram.diagonal().sum().item() ** 2
    return {"batch": batch, "collinear": collinear, "n_out": n_out, "K_x_pooled": 1.0, "K_y_mc": ky, "se": se,
            "claim": 1 + 2 / n_out, "exact_gram_formula": exact, "ratio_to_claim": ky / (1 + 2 / n_out)}


def run_c1():
    cells = [c1_cell("gauss", law, n_out, 6) for law in x_laws(6) for n_out in (1, 3)]
    cells += [c1_cell(kind, law, 2, 6) for kind in ("trunc2", "uniform", "rademacher")
              for law in ("one_hot_sparse", "correlated_coords")]
    OUT["C1"] = {"independent": cells, "tied": [c1_tied(2, 3), c1_tied(4, 4), c1_tied(8, 64)],
                 "pooled": [c1_pooled(3, 6, 4, False), c1_pooled(3, 6, 4, True)]}


# ---------- C2: normalisers (exact enumeration on finite laws) -----------------------------------------------------

def rms_norm(x, eps):
    return x / torch.sqrt((x ** 2).mean(-1, keepdim=True) + eps)


def k_rows(rows, probs):
    return kurt((rows ** 2).sum(1), probs)[0]


def run_c2():
    res = {}
    worst = {}
    for eps in (0.0, 1e-5, 1.0):
        gap = -math.inf
        for trial in range(2000):
            n, support = 2 + trial % 7, 2 + trial % 5
            scale = torch.exp(3 * torch.randn(support, 1, generator=G))
            rows = torch.randn(support, n, generator=G) * scale
            if trial % 3 == 0:
                rows = rows * (torch.rand(support, n, generator=G) < 0.4)
                rows[:, 0] += 1e-3  # no all-zero row: eps = 0 would be 0/0
            probs = torch.rand(support, generator=G)
            probs = probs / probs.sum()
            gap = max(gap, k_rows(rms_norm(rows, eps), probs) - k_rows(rows, probs))
        worst[str(eps)] = gap
    res["B1_rmsnorm_search_max_Ky_minus_Kx"] = worst

    n = 4
    const, wavy = torch.ones(n), torch.tensor([1.0, -1.0, 1.0, -1.0])
    rows, probs = torch.stack([const, wavy]), torch.tensor([0.5, 0.5])
    res["B2_layernorm_constant_row"] = {
        "law": "x = (1,1,1,1) or (1,-1,1,-1), each 1/2", "K_x": k_rows(rows, probs),
        "K_y": {str(eps): k_rows(F.layer_norm(rows, (n,), eps=eps), probs) for eps in (1e-5, 1e-12)}}
    rows = torch.stack([const + 1e-4 * wavy, const + 1e-3 * wavy])
    res["B2_layernorm_small_variance"] = {
        "law": "x = 1 + s (1,-1,1,-1), s = 1e-4 or 1e-3, each 1/2; default eps 1e-5", "K_x": k_rows(rows, probs),
        "K_y": k_rows(F.layer_norm(rows, (n,), eps=1e-5), probs),
        "K_y_rmsnorm_same_rows": k_rows(rms_norm(rows, 1e-5), probs)}

    freq = torch.tensor([0.7, 0.1, 0.1, 0.1])
    counts = (freq * 1000).round().long()
    batch = torch.eye(4).repeat_interleave(counts, 0) * 2.0
    y = F.batch_norm(batch, None, None, training=True, eps=1e-12)
    centred_free = batch / torch.sqrt((batch ** 2).mean(0, keepdim=True))
    uniform = torch.full((len(batch),), 1 / len(batch))
    res["B3_batchnorm_one_hot"] = {
        "law": "1000 rows 2 e_j, channel frequencies (.7,.1,.1,.1)", "K_x": k_rows(batch, uniform),
        "K_y_torch_batch_norm": k_rows(y, uniform), "K_y_uncentred_batch_rms": k_rows(centred_free, uniform),
        "predicted_uncentred": (1 / freq).sum().item() / 16}

    gain = torch.tensor([2.0, 1.0, 1.0, 0.5])
    rows, probs = torch.eye(4) * 3.0, torch.full((4,), 0.25)
    res["B4_rmsnorm_gain"] = {"law": "x = 3 e_j uniform, gain (2,1,1,.5)", "K_x": k_rows(rows, probs),
                              "K_y": k_rows(rms_norm(rows, 0.0) * gain, probs),
                              "K_y_unit_gain": k_rows(rms_norm(rows, 0.0), probs)}
    OUT["C2"] = res


# ---------- C3: residual stacks -------------------------------------------------------------------------------------

def linear_factors(n, depth, alpha):
    """Closed form for x' = x + a W x, W ~ N(0, 1/n): (m_L / m_0, K_L / K_0), as logs."""
    a2 = depth ** (-2 * alpha)
    return depth * math.log1p(a2), depth * math.log1p((4 * a2 + 2 * a2 * a2) / (n * (1 + a2) ** 2))


def start(n, samples, heavy):
    x = torch.randn(samples, n, generator=G)
    if heavy:
        x = x * torch.where(torch.rand(samples, 1, generator=G) < 0.01, 30.0, 1.0)
    return x


def stack_mc(n, depth, alpha, branch, heavy=False, samples=100_000):
    """Explicit per-sample fresh W per block. Returns m_L / m_0, K_0, K_L with standard errors."""
    a = depth ** (-alpha)
    x = start(n, samples, heavy)
    s0 = (x ** 2).sum(1)
    for _ in range(depth):
        w = torch.randn(samples, n, n, generator=G) / math.sqrt(n)
        x = x + a * torch.einsum("bij,bj->bi", w, branch(x))
    s = (x ** 2).sum(1)
    k0, se0 = kurt(s0)
    k, se = kurt(s)
    return {"n": n, "L": depth, "alpha": alpha, "m_ratio": (s.mean() / s0.mean()).item(), "K_0": k0, "K_L": k,
            "se_K_L": se, "K_ratio": k / k0, "se_ratio": k / k0 * math.hypot(se / k, se0 / k0)}


def prenorm_chain(n, depth, alpha, samples=200_000):
    """D2's exact scalar reduction: W u for |u|^2 = n is N(0, I_n), so s' = s + 2 a sqrt(s) g + a^2 chi2_n."""
    a = depth ** (-alpha)
    s = (torch.randn(samples, n, generator=G) ** 2).sum(1)
    s0 = s.clone()
    chi = torch.distributions.Chi2(torch.tensor(float(n - 1)))
    for _ in range(depth):
        g = torch.randn(samples, generator=G)
        rest = chi.sample((samples,)) if n > 1 else 0.0
        s = (torch.sqrt(s) + a * g) ** 2 + a * a * rest
    return {"n": n, "L": depth, "alpha": alpha, "m_ratio": (s.mean() / s0.mean()).item(),
            "m_ratio_exact": 1 + depth ** (1 - 2 * alpha), "K_0": kurt(s0)[0], "K_L": kurt(s)[0],
            "se_K_L": kurt(s)[1]}


def tied_mc(n, depth, alpha, samples=20_000):
    a = depth ** (-alpha)
    x = torch.randn(samples, n, generator=G)
    s0 = (x ** 2).sum(1)
    w = torch.randn(samples, n, n, generator=G) / math.sqrt(n)
    for _ in range(depth):
        x = x + a * torch.einsum("bij,bj->bi", w, x)
    s = (x ** 2).sum(1)
    free = math.fsum(math.exp(2 * (math.lgamma(depth + 1) - math.lgamma(k + 1) - math.lgamma(depth - k + 1))
                              - 2 * alpha * k * math.log(depth)) for k in range(depth + 1))
    fresh = math.exp(linear_factors(n, depth, alpha)[0])
    return {"n": n, "L": depth, "alpha": alpha, "m_ratio": (s.mean() / s0.mean()).item(),
            "m_ratio_fresh_blocks": fresh, "m_ratio_free_limit": free, "K_0": kurt(s0)[0], "K_L": kurt(s)[0]}


def run_c3():
    res = {}
    table = []
    for alpha in (0.4, 0.5, 1.0):
        for n in (4, 64, 1024):
            for depth in (10 ** 2, 10 ** 4, 10 ** 6):
                lm, lk = linear_factors(n, depth, alpha)
                table.append({"alpha": alpha, "n": n, "L": depth, "m_ratio": math.exp(lm), "K_ratio": math.exp(lk)})
    res["D1_closed_form"] = table
    res["D1_width_first"] = [{"alpha": 0.4, "L": d, "n": d, "K_ratio": math.exp(linear_factors(d, d, 0.4)[1]),
                              "m_ratio": math.exp(linear_factors(d, d, 0.4)[0])} for d in (10 ** 2, 10 ** 4, 10 ** 6)]
    checks = []
    for alpha in (0.4, 0.5, 1.0):
        for depth in (16, 128):
            row = stack_mc(4, depth, alpha, lambda x: x)
            lm, lk = linear_factors(4, depth, alpha)
            row["m_ratio_exact"], row["K_ratio_exact"] = math.exp(lm), math.exp(lk)
            row["verdict_vs_closed_form"] = verdict(row["K_ratio"] / row["K_ratio_exact"],
                                                    row["se_ratio"] / row["K_ratio_exact"])
            checks.append(row)
    res["D1_mc_check"] = checks
    res["D2_prenorm_explicit"] = [stack_mc(4, depth, 0.4, lambda x: rms_norm(x, 0.0)) for depth in (16, 128)]
    res["D2_prenorm_chain"] = [prenorm_chain(4, depth, alpha) for alpha in (0.4, 0.0)
                               for depth in (16, 128, 1024, 8192)]
    res["D3_depth_tied"] = [tied_mc(32, depth, alpha) for alpha in (0.5, 1.0) for depth in (16, 64, 256)]
    heavy = []
    for alpha in (0.5, 1.0):
        row = stack_mc(4, 64, alpha, lambda x: x, heavy=True, samples=400_000)
        row["K_ratio_exact"] = math.exp(linear_factors(4, 64, alpha)[1])
        heavy.append(row)
    res["D4_heavy_start"] = heavy
    OUT["C3"] = res


if __name__ == "__main__":
    for part in sys.argv[1:] or ("C1", "C2", "C3"):
        {"C1": run_c1, "C2": run_c2, "C3": run_c3}[part]()
    path = f"{__file__.rsplit('/', 1)[0]}/results_{'_'.join(sys.argv[1:]) or 'all'}.json"
    with open(path, "w") as handle:
        json.dump(OUT, handle, indent=1)
    print(json.dumps(OUT, indent=1))
