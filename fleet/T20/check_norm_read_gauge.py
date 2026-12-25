"""F200-T20: the depth-ray "degenerate norm read" (AttnRes / Kimi K3 depth reads) is a gauge freedom exactly when the
norm's eps moves with the read (eps ~ scale^2), and a real conflict of desiderata when eps is frozen.

A numpy AttnRes (depth stack, softmax depth reads over RMS-normalised keys, a norm after every read, MLP branches,
final read + norm + unembed) with a stack gauge c: every writer of the stack (embedding, branch outputs) times c.
Run: python fleet/T20/check_norm_read_gauge.py   (exit 0 = every check and every negative control behaved)."""
import sys

import numpy as np

D, VOCAB, TOKENS = 48, 32, 8


def rms_norm(x, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def params(blocks, seed):
    r = np.random.default_rng(seed)
    return {"embed": r.normal(size=(VOCAB, D)),
            "query": r.normal(size=(blocks + 1, D)) / np.sqrt(D),          # nonzero: a trained read, O(1) logits
            "up": r.normal(size=(blocks, D, 2 * D)) / np.sqrt(D),
            "down": r.normal(size=(blocks, 2 * D, D)) / np.sqrt(2 * D),
            "unembed": r.normal(size=(D, VOCAB)) / np.sqrt(D),
            "tokens": r.integers(VOCAB, size=TOKENS)}


def forward(p, c, eps, key_eps=None, reader="norm"):
    """Logits and the final read's rms. Derived gauge: c = 1 (embedding O(1), branches 1/L, as the golden's
    sigma[W_down] = L^-1). ``reader``: "norm" (as shipped) or "tanh" (a planted non-homogeneous reader)."""
    key_eps = eps if key_eps is None else key_eps
    blocks = len(p["up"])
    entries = [c * p["embed"][p["tokens"]]]

    def read(i):
        v = np.stack(entries)                                              # (sources, tokens, D)
        logits = np.einsum("std,d->st", rms_norm(v, key_eps), p["query"][i])
        alpha = np.exp(logits - logits.max(0))
        alpha /= alpha.sum(0)
        r = np.einsum("st,std->td", alpha, v)
        return r, (rms_norm(r, eps) if reader == "norm" else np.tanh(r))

    for i in range(blocks):
        _, h = read(i)
        entries.append(c / blocks * np.tanh(h @ p["up"][i]) @ p["down"][i])
    r, h = read(blocks)
    return h @ p["unembed"], float(np.sqrt(np.mean(r * r)))


def rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


def perturbed(p, seed, size=1e-3):
    r = np.random.default_rng(seed)
    return {k: v if k == "tokens" else v + size * r.normal(size=v.shape) for k, v in p.items()}


def trilemma(n, r, spread):
    """Entries e_0 (start) and v_1..v_n with weights alpha; returns (S, F, N, bound).
    S = max entry rms, F = rms(alpha_0 e_0) / rms(read), N = rms(read), bound = C S / ((n + 1) F), C = (n+1) max alpha."""
    scales = np.exp(r.uniform(-3, 3, size=n + 1))
    coherent = r.normal(size=D)
    e = scales[:, None] * (r.normal(size=(n + 1, D)) + r.uniform(0, 3) * coherent)
    logits = r.uniform(-1, 1, size=n + 1) if spread else np.where(np.arange(n + 1) == 0, 3 * np.log(n + 1), 0.0)
    alpha = np.exp(logits) / np.exp(logits).sum()
    read = alpha @ e
    rms = lambda x: float(np.sqrt(np.mean(x * x)))
    S, F, N = max(rms(x) for x in e), rms(alpha[0] * e[0]) / rms(read), rms(read)
    return S, F, N, (n + 1) * alpha.max() * S / ((n + 1) * F)


def main():
    ok = True

    def check(name, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")

    eps = 1e-5                                                             # torch's LayerNorm / RMSNorm default
    depths = (16, 64, 256, 1024)

    # 1. Gauge: (stack x c, eps x c^2) is the same function at every parameter value, so the same gradients.
    worst = worst_grad = 0.0
    for blocks in depths:
        for seed in range(3):
            p = params(blocks, seed)
            base, _ = forward(p, 1.0, eps)
            for c in (float(blocks), 7.3, 1.0 / blocks):
                worst = max(worst, rel(forward(p, c, c * c * eps)[0], base))
                q = perturbed(p, seed + 100)                               # a directional derivative of the logits
                d_base = forward(q, 1.0, eps)[0] - base
                d_c = forward(q, c, c * c * eps)[0] - forward(p, c, c * c * eps)[0]
                worst_grad = max(worst_grad, rel(d_c, d_base))
    check("gauge (covariant eps)", worst < 1e-9 and worst_grad < 1e-6,
          f"max rel logit diff {worst:.1e}, max rel directional-derivative diff {worst_grad:.1e}")

    # 2. The read's scale in the derived gauge is L^-1 (the golden's `forward read_out: L^-1`).
    def at_init(blocks, seed):                                             # AttnRes's zero query: uniform weights
        p = params(blocks, seed)
        return forward({**p, "query": 0 * p["query"]}, 1.0, 1e-30)[1]
    reads = [np.mean([at_init(b, s) for s in range(3)]) for b in depths]
    slope = float(np.polyfit(np.log(depths), np.log(reads), 1)[0])
    check("read scale exponent", abs(slope + 1) < 0.05, f"fitted {slope:+.3f} (engine: -1); rms {reads[0]:.2e} -> {reads[-1]:.2e}")

    # 3. Negative control (frozen eps): the two gauges are different functions; the gap follows eps L^2 / rms^2.
    gaps = []
    for blocks in depths:
        p = params(blocks, 0)
        gaps.append(rel(forward(p, float(blocks), eps)[0], forward(p, 1.0, eps)[0]))
    check("frozen eps separates the gauges", all(a < b for a, b in zip(gaps, gaps[1:])) and gaps[-1] > 0.5,
          "rel logit gap at L=" + ", ".join(f"{b}: {g:.1e}" for b, g in zip(depths, gaps)))
    tiny = rel(forward(params(64, 0), 64.0, 1e-30)[0], forward(params(64, 0), 1.0, 1e-30)[0])
    check("...and only through eps", tiny < 1e-9, f"same pair at eps = 1e-30: rel gap {tiny:.1e}")

    # 4. Negative control (plant): a reader that is not a norm breaks the gauge even with covariant eps.
    p = params(64, 0)
    planted = rel(forward(p, 64.0, 64.0 ** 2 * eps, reader="tanh")[0], forward(p, 1.0, eps, reader="tanh")[0])
    key_only = rel(forward(p, 64.0, 64.0 ** 2 * eps, key_eps=eps)[0], forward(p, 1.0, eps, key_eps=eps)[0])
    key_big = rel(forward(p, 64.0, 64.0 ** 2 * 1e-2, key_eps=1e-2)[0], forward(p, 1.0, 1e-2, key_eps=1e-2)[0])
    check("planted non-norm reader is seen", planted > 1e-2, f"rel gap {planted:.1e}")
    check("planted frozen key eps is seen", key_big > 1e-4,
          f"rel gap {key_big:.1e} at key eps 1e-2 ({key_only:.1e} at 1e-5): the read's key norm carries the gauge too")

    # 5. Frozen eps: stability S, a kept start F and a nondegenerate read N cannot all hold: N <= C S / ((n+1) F).
    r = np.random.default_rng(0)
    violations = sum(N > bound * (1 + 1e-9) for n in (4, 32, 256, 2048) for _ in range(500)
                     for S, F, N, bound in [trilemma(n, r, spread=True)])
    check("trilemma bound N <= C S / ((n+1) F)", violations == 0, f"{violations} violations in 2000 random stacks")
    n = 1024
    e0, u = r.normal(size=D), r.normal(size=D)
    rms = lambda x: float(np.sqrt(np.mean(x * x)))
    witnesses = {"derived (S, F; not N)": [e0] + [r.normal(size=D) / n for _ in range(n)],
                 "coherent O(1) branches (S, N; not F)": [e0] + [u] * n,
                 "stack x L (F, N; not S)": [n * e0] + [r.normal(size=D) for _ in range(n)]}
    for name, entries in witnesses.items():
        read = np.mean(entries, axis=0)
        S, F, N = max(map(rms, entries)), rms(entries[0] / (n + 1)) / rms(read), rms(read)
        held = [S < 10, F > 0.1, N > 0.1]
        check(f"witness {name}", sum(held) == 2, f"S={S:.2e} F={F:.2e} N={N:.2e} at n={n}")
    # negative control: the bound needs the engine's O(1)-logit (spread-weight) premise with the constant counted
    peaked = [trilemma(1024, r, spread=False) for _ in range(200)]
    naive = sum(N > S / ((1024 + 1) * F) * (1 + 1e-9) for S, F, N, _ in peaked)
    check("control: peaked weights escape the C = 1 bound", naive > 0, f"{naive} of 200 exceed S / ((n+1) F)")

    print("ALL CHECKS BEHAVED" if ok else "SOME CHECK MISBEHAVED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
