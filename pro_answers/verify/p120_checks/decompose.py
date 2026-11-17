"""Where PR #295's bound comes from at the rare points, and what the answer's relative truncation (eq. 26) plus a
relative outer cut would give instead. Uses the PR's own internals."""
import math
import sys

from scipy.special import erfc

sys.path.insert(0, "/home/user/pr295")
from tensor_engine import softmax_moments as sm  # noqa: E402

for n, C, sigma, key in [(10000, 1, 10.0, ((), 4)), (10000, 1, 30.0, ((), 4)), (10000, 1, 30.0, ((2,), 2)),
                         (10000, 1, 10.0, ((2,), 2)), (1000000, 1, 10.0, ((), 4)), (1000000, 1, 30.0, ((), 4))]:
    c = sm.row_moments(n, C, sigma, 4)[key]
    inner = sm._inner(sigma)
    parts, e = key
    m = sum(parts) + e
    rel, absolute = sm._inner_bound(inner, n, m)
    cut = sm._span(n, float(C), float(abs(inner.scaled).max()), m)[2]
    reach = abs(inner.scaled).max() / sigma
    line = (f"n={n} sigma={sigma} {key}: value={c.value:.4e} bound={c.bound:.3e} bound/value={c.bound / c.value:.1e} | "
            f"inner abs={absolute:.2e} outer cut (used as abs)={cut:.2e} inner rel={rel:.1e} nodes={len(inner.scaled)}")
    if not parts:     # eq. (26): relative truncation for pure constant moments, D = C >= 1, same nodes
        gamma_c = n * ((1 + 1 / C) ** m + 0.5) * erfc(reach / math.sqrt(2)) / (1 - inner.d)
        line += f" | eq.26 gamma_c={gamma_c:.1e} -> relative bound ~{rel + gamma_c + cut + 1e-13:.1e}"
    print(line, flush=True)
