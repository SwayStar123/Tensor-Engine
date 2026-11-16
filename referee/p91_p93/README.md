P91–P93 referee scripts (numpy/scipy, float64, the executed quintic (3.4445, −4.7750, 2.0315), K = 5; run from this
directory). Each asserts the claim it checks or prints the quantity a verdict rests on; logs are the raw outputs.

- `ns.py` (from `referee/p82`), `jac.py`: the executed map, finite-difference D Φ, ray averages.
- `check_scalar.py`: every scalar constant and rational enclosure of P91–P93 (exact `Fraction` where claimed exact).
- `certificate_p91_36.py`: P91's exact-integer certificate for (36), verbatim, plus (47). Log `cert_p91.log`.
- `check_p91.py`: (34), (17), E F(T), the 513×513 counterexample by Monte Carlo (`p91_c.log`), the separable limit j_∞(κ).
- `check_p91_separable.py`: the separable family at finite d (a Kronecker counterexample at engine sizes).
- `check_p92_limit.py`, `check_p92_rate.py`, `check_p92_rank1.py`: the low-rank limit (3.1), how small the floor must be,
  the rank-one logarithm (4.2), (4.8).
- `check_p92_rank.py`: generic Gaussian F, k ∈ {2,…,31}, five shapes: the k₀/k₁ question.
- `check_p92_hr.py`: Hurwitz–Radon systems (complex, quaternion, octonion), (6.2)–(6.12), finite-κ quaternion sign change.
- `check_p92_damp.py`: the 2×2 family: (7.3)/(7.6) vs Stein, crossings, the (κ, ε₀) sign map, Λ(ε₀) of (8.1).
- `cert93.py`, `check_p93_ops.py`, `check_p93_cert.py`, `check_p93_cost.py`: P93's operator (Thms 1–2, table (4)),
  and its certificate run end to end at 64×64 and 256×256; costs at 1000×1000.
