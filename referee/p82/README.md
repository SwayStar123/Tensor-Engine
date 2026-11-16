P82 referee scripts (numpy only, float64; run from this directory). Each asserts the claim it checks or prints the
quantity a verdict rests on.

- `ns.py`: the executed quintic (3.4445, -4.7750, 2.0315), K = 5, and a Stein Monte Carlo J.
- `check_scalar.py`: Lemma 1, Lemma 4, the q'(1) iterates and p' roots, (9.3), and the integer steps of Theorems 7 and 12.
- `certificate_thm9.py`: Theorem 9's exact-integer midpoint certificate, verbatim (about 50 s).
- `check_counterexample.py`: Theorem 9 against quadrature and Monte Carlo, its delta -> 0 limit and sign-change kappa, (8.9),
  and the prompt's law 1/2 vec(I)vec(I)^T + delta I.
- `check_eps_scan.py`, `check_eps_stein.py`: the sign of j_+ over (kappa, eps0). It is not monotone in the damping.
- `check_jacobian.py`: Theorem 3, (3.3), D Phi_eps(0), the rank-one PSD claim, and the t^3 correction.
- `check_certificates.py`: (2.2) against Monte Carlo, Theorem 7 at its boundary, Theorem 8's margins, the eps where
  Theorem 12's law turns positive, and neighbourhood sizes.
- `check_diag_limit.py`, `check_patterns.py`, `check_indep_search.py`: target 1 limits and the random search.
- `check_lowrank.py`, `check_rank2.py`: rank-deficient laws (the engine's surrogate), with exact quadrature at rank 2.
- `check_ema.py`: Theorem 13 by simulating the EMA and Nesterov filters.
- `check_cost.py`: per-draw cost at 1000 x 1000 and the Hoeffding sample counts of (6.9).
