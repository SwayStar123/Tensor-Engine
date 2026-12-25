"""F200-T03 check: the lower base value of a zero-query depth read (the state over k) and the floored divisor's
crossover along depth it places. numpy only; run: python fleet/T03/check_depth_read_floor.py"""
import math

import numpy as np

N, SEEDS, Q0, LAYERS = 256, 24, 1.0, 2  # width, init draws, the start's mean square, sublayer writes per block


def sources_at(blocks: int, behind: int = 0, partial: int = 1) -> int:
    """`depth_read.most_sources` for one push per block: start + completed blocks + behind + partial."""
    return 1 + (blocks - 1) + behind + partial


def rule(start_base, start_side, zero_query: bool, writes_fresh: bool, k: int):
    """The proposed `Base` of a depth read: (value, side) or None (refused: not derived, the location stays unknown)."""
    if not zero_query or not writes_fresh or start_base is None or start_side not in ("exact", "at least"):
        return None
    return start_base / k, "at least"


def location(q0: float, eps: float, base_blocks: int, behind: int = 0, partial: int = 1) -> float:
    """The depth ratio the eps-free branch provably holds below: the largest L with k(L)^2 eps <= q0, over the base."""
    return (math.sqrt(q0 / eps) - behind - partial) / base_blocks


def run(blocks: int, alpha: float, rng, write="fresh", query=None):
    """One init of a Block AttnRes stack; returns the last block's last read's (mean square, sum of source moments,
    sources). ``write``: "fresh" (own zero-mean map per sublayer), "anti" (each write a fixed map of the start: tied
    to it), ``query``: None (zero) or the logit scale of a non-zero query w = -scale u_0 / N (against the start's key, as a
    trained query can be)."""
    start = rng.normal(0, math.sqrt(Q0), N)
    stack, moments = [start], [Q0]
    for _ in range(blocks):
        partial, partial_moment = np.zeros(N), 0.0
        for layer in range(LAYERS):
            values = stack + ([partial] if layer else [])
            if query is None:
                weights = np.full(len(values), 1 / len(values))
            else:
                keys = np.stack([v / math.sqrt(np.mean(v * v) + 1e-12) for v in values])
                logits = -query * keys @ keys[0] / N                      # a query along minus the start's key
                weights = np.exp(logits - logits.max())
                weights /= weights.sum()
            read = sum(w * v for w, v in zip(weights, values))
            sources = len(values)
            total = sum(moments) + (partial_moment if layer else 0.0)
            h = np.maximum(read / math.sqrt(np.mean(read * read)), 0)     # pre-norm, then a ReLU
            if write == "fresh":
                y = blocks ** -alpha * rng.normal(0, 1 / math.sqrt(N), (N, N)) @ h
            else:
                y = -blocks ** -alpha * start
            partial, partial_moment = partial + y, partial_moment + np.mean(y * y)
        stack.append(partial)
        moments.append(partial_moment)
    return np.mean(read * read), total, sources


def mean_run(blocks, alpha, **kw):
    out = np.array([run(blocks, alpha, np.random.default_rng(1000 * blocks + s), **kw) for s in range(SEEDS)])
    return out[:, 0].mean(), out[:, 1].mean(), int(out[0, 2])


def main():
    ok = True
    depths = (2, 4, 8, 16, 32, 64)
    print("1. identity M = (q0 + sum of write moments) / k^2 and the bound M >= q0 / k^2 (zero query, fresh writes)")
    for alpha in (0.5, 0.75, 1.0):
        for blocks in depths:
            m, total, k = mean_run(blocks, alpha)
            assert k == sources_at(blocks)
            identity, bound = total / k ** 2, rule(math.sqrt(Q0), "exact", True, True, k)[0] ** 2
            tol = 4 * identity * math.sqrt(2 / (N * SEEDS)) * 3      # cross terms: mean 0, sd ~ M sqrt(2 / (N seeds)) each
            good = abs(m - identity) <= tol and m >= bound * (1 - 4 * math.sqrt(2 / (N * SEEDS)))
            ok &= good
            print(f"  alpha={alpha:.2f} L={blocks:3d} k={k:3d} M={m:.3e} identity={identity:.3e} floor={bound:.3e} "
                  f"M/floor={m / bound:.3f} {'ok' if good else 'FAIL'}")
    print("2. crossover: the branch holds up to the located depth; the true crossing lies in the enclosure")
    eps, base = 2e-3, 2
    for alpha in (0.5, 1.0):
        at = location(Q0, eps, base)
        table = {blocks: mean_run(blocks, alpha) for blocks in range(2, 49)}
        held = all(m >= eps for blocks, (m, _, _) in table.items() if blocks <= at * base)
        true = next(blocks for blocks, (m, _, _) in table.items() if m < eps)
        slack = max(total / Q0 for _, total, _ in table.values())    # 1 + S / q0: the upper side from the writes' moments
        upper = (math.sqrt(slack * Q0 / eps) - 1) / base
        good = held and at * base < true <= math.ceil(upper * base) + 1
        ok &= good
        print(f"  alpha={alpha:.2f} eps={eps:g}: located {at:.2f}x (L={at * base:.1f}), measured crossing L={true}, "
              f"upper enclosure L={upper * base:.1f} {'ok' if good else 'FAIL'}")
    print("3. negative controls: the rule refuses, and its bound would be false there")
    for name, kw, facts in (("writes tied to the start", {"write": "anti"}, (True, False)),
                            ("non-zero query against the start's key", {"query": 8.0}, (False, True))):
        m, _, k = mean_run(16, 1.0, **kw)
        refused = rule(math.sqrt(Q0), "exact", *facts, k) is None
        violated = m < Q0 / k ** 2
        ok &= refused and violated
        print(f"  {name}: M={m:.3e} < q0/k^2={Q0 / k ** 2:.3e}: {violated}; rule refuses: {refused} "
              f"{'ok' if refused and violated else 'FAIL'}")
    print("4. a plain pre-norm sum stream has no depth crossover: q0 + J L^(1-2 alpha) c >= q0 at every L")
    for alpha in (0.5, 1.0):
        totals = [mean_run(blocks, alpha)[1] for blocks in depths]
        good = min(totals) >= Q0 * 0.9 and max(totals) / min(totals) < 3
        ok &= good
        print(f"  alpha={alpha:.2f} state moment over L={depths}: {' '.join(f'{x:.2f}' for x in totals)} "
              f"{'ok' if good else 'FAIL'}")
    print("ALL OK" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
