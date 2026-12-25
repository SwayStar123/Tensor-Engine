"""F200-T22 check: when a sum of backward contributions is attained from draw facts alone (REPORT.md).

Identity under test (Gaussian conditioning, exact at every finite width): for a fresh N(0, s^2) draw W (fan-in n)
whose only uses in the pass are u = W X (Q columns), a contribution B = M W^T g with M, g functions of (X, u, other
atoms) splits as B = C + N, C = M X (X^T X)^-1 u^T g (coherent, "Z-dot"), N = M P W^T g (P the projector off span X),
with E[N | everything but W P] = 0 and E|N|^2 = s^2 E[|g|^2 tr(M P M^T)]. So for distinct such draws
    E|A + sum_i B_i|^2 = E|A + sum_i C_i|^2 + sum_i s_i^2 E[|g_i|^2 tr(M_i P_i M_i^T)].
Numpy only. Run: python fleet/T22/check_gradient_independence.py
"""
from dataclasses import dataclass

import numpy as np

N, M_OUT, TRIALS, Z = 24, 16, 40000, 5.0     # fan-in, fan-out, Monte Carlo draws, z-score band


# ----- the decision rule, on draw facts only ------------------------------------------------------------------------
@dataclass(frozen=True)
class Part:
    """One backward contribution's draw facts: the first weight its path from the summed tensor reads."""
    draw: str | None        # the draw's name; None: no drawn weight on the path (a skip)
    gaussian: bool = True   # an i.i.d. centred Gaussian init, not zero, constant or pretrained
    uses: int = 1           # the ops that read the draw in one pass, either orientation (tied, depth-tied: > 1)
    queries: int = 1        # Q: the vectors that use multiplies (batch x positions)
    fan_in: int = N
    isometric: bool = True  # the map between the summed tensor and the draw's input keeps tr(M P M^T) >= (n - Q) c


def innovation_share(parts: list[Part]) -> dict[int, float]:
    """Per certified part, the fraction (n - Q) / n of its CLT mean square the sum provably keeps; a part outside
    the rule (no draw, not Gaussian, a draw read twice in the pass or by two parts, Q >= n) gets none."""
    names = [p.draw for p in parts]
    return {i: (p.fan_in - p.queries) / p.fan_in for i, p in enumerate(parts)
            if p.draw is not None and p.gaussian and p.uses == 1 and names.count(p.draw) == 1
            and p.queries < p.fan_in and p.isometric}


# ----- the executed model -------------------------------------------------------------------------------------------
def run(rng, tied: bool, queries: int):
    """One draw of: x (n x Q data), u_i = W_i x, loss 1/2 |R1 tanh(u1) + sign R2 tanh(u2) + S x - y|^2; the
    contributions to dL/dx: the skip A = S^T r and B_i = W_i^T g_i. ``tied``: W2 is W1 and R2 = -R1, so the two
    branch contributions cancel exactly."""
    s = N ** -0.5
    x = rng.standard_normal((N, queries))
    w1 = s * rng.standard_normal((M_OUT, N))
    w2 = w1 if tied else s * rng.standard_normal((M_OUT, N))
    r1 = rng.standard_normal((M_OUT, M_OUT)) / M_OUT ** 0.5
    r2 = -r1 if tied else rng.standard_normal((M_OUT, M_OUT)) / M_OUT ** 0.5
    skip = rng.standard_normal((M_OUT, N)) / N ** 0.5
    y = rng.standard_normal((M_OUT, queries))
    u1, u2 = w1 @ x, w2 @ x
    r = r1 @ np.tanh(u1) + r2 @ np.tanh(u2) + skip @ x - y
    g1, g2 = (1 - np.tanh(u1) ** 2) * (r1.T @ r), (1 - np.tanh(u2) ** 2) * (r2.T @ r)
    proj = np.eye(N) - x @ np.linalg.solve(x.T @ x, x.T)      # off span(x)
    a, b1, b2 = skip.T @ r, w1.T @ g1, w2.T @ g2
    n1, n2 = proj @ b1, proj @ b2
    return {"sum": np.sum((a + b1 + b2) ** 2), "coherent": np.sum((a + b1 - n1 + b2 - n2) ** 2),
            "innov": s ** 2 * (N - queries) * (np.sum(g1 ** 2) + np.sum(g2 ** 2)),
            "naive": s ** 2 * N * (np.sum(g1 ** 2) + np.sum(g2 ** 2)),
            "clt1": s ** 2 * N * np.sum(g1 ** 2), "clt2": s ** 2 * N * np.sum(g2 ** 2),
            "n1n2": np.sum(n1 * n2), "n1rest": np.sum(n1 * (a + b1 - n1 + b2 - n2)),
            "zdot_skip": np.sum((b1 - n1) * a), "b1b2": np.sum(b1 * b2), "branches": np.sum((b1 + b2) ** 2)}


def moments(tied: bool, queries: int, seed: int):
    rng = np.random.default_rng(seed)
    rows = [run(rng, tied, queries) for _ in range(TRIALS)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def zscore(sample) -> float:
    return float(sample.mean() / (sample.std(ddof=1) / len(sample) ** 0.5))


def main() -> None:
    for queries in (1, 3):
        m = moments(False, queries, seed=queries)
        parts = [Part(None), Part("W1", queries=queries), Part("W2", queries=queries)]
        share = innovation_share(parts)
        assert share == {1: (N - queries) / N, 2: (N - queries) / N}, share
        # the identity: E|sum|^2 - E|coherent|^2 - innovation = 0
        gap = zscore(m["sum"] - m["coherent"] - m["innov"])
        assert abs(gap) < Z, gap
        # planted fault: the plain CLT size (n in place of n - Q) is rejected at the same band
        planted = zscore(m["sum"] - m["coherent"] - m["naive"])
        assert abs(planted) > Z, planted
        # the innovations are orthogonal to each other and to the coherent rest
        cross = zscore(m["n1n2"]), zscore(m["n1rest"])
        assert max(map(abs, cross)) < Z, cross
        # the decision rule's bound: the sum keeps each certified part's share of its CLT size
        bound = share[1] * m["clt1"].mean() + share[2] * m["clt2"].mean()
        assert m["sum"].mean() >= bound, (m["sum"].mean(), bound)
        # full independence is false: the Z-dot part of B1 is correlated with the skip contribution
        dependent = zscore(m["zdot_skip"])
        print(f"fresh  Q={queries}: E|sum|^2={m['sum'].mean():.4f} bound={bound:.4f} identity z={gap:+.2f} "
              f"planted z={planted:+.2f} cross z={cross[0]:+.2f},{cross[1]:+.2f} zdot.skip z={dependent:+.2f}")
        if queries == 1:
            assert abs(dependent) > Z, dependent

    # negative control: one draw read by both parts (tied). The rule certifies nothing, and the bound it would
    # have given fails: the two branch contributions cancel exactly (the skip's part is all that is left).
    m = moments(True, 1, seed=7)
    tied = [Part(None), Part("W1", uses=2), Part("W1", uses=2)]
    assert innovation_share(tied) == {}, innovation_share(tied)
    would = (N - 1) / N * (m["clt1"].mean() + m["clt2"].mean())
    branch = m["b1b2"].mean() / m["clt1"].mean()
    assert m["branches"].mean() < 1e-20 * would, (m["branches"].mean(), would)
    assert branch < -0.9, branch
    print(f"tied   Q=1: E|B1+B2|^2={m['branches'].mean():.1e} uncertified bound would be {would:.4f} (violated); "
          f"E<B1,B2>/CLT={branch:+.3f}")
    # the other refusals of the rule
    for refused in (Part("W", gaussian=False), Part("W", queries=N), Part(None), Part("W", isometric=False)):
        assert innovation_share([Part(None), refused]) == {}, refused
    print("PASS")


if __name__ == "__main__":
    main()
