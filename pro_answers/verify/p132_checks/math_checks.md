# p132 numerical referee (math_checks.py, log in math_checks.log)

Run: all 24 checks PASS, all wrong-variant controls FAIL as required (0 FAIL, 0 CONTROL-BAD). Seeds fixed (default_rng(132)).
Brute force = log-space BFGS on model (Q), SLSQP/LP/QP, dense grids, finite differences, sympy+Newton.

| # | Claim | Verdict | Key raw numbers | Wrong-variant control |
|---|---|---|---|---|
| 1a | (2)-(3) optimum | CONFIRMED | max rel err brute vs (3), 300 inst: 1.4e-8 | exponent 1/α: err 1e7; dropping κ: err 2.3 |
| 1b | (Q) premise (exact spectral vs asymptotic) | CONFIRMED WITH CAVEAT | rel err of risk term = Q(α,2Tρ) (tail pred matches: α=1 Tρ=1: 0.1353 vs 0.1353; Tρ=10: 2.06e-9). c* rel err: Tρ=1: -0.32 (α=.5), -0.45 (α=1); Tρ=10: ~-1e-8..-2e-8; Tρ=100: <1e-15 | n/a (asymptotic only; at Tρ~1 (Q) is badly off, as the text itself says) |
| 2 | (1)/(5) iff, factorisation, perturbation, collinearity of (4) | CONFIRMED | (1)=>c*=Dr: dev 2.2e-7 over 2000; perturbing one M by 1.5 breaks it in 2000/2000 (dev up to 0.40); 200 families: collinear iff (4) collinear | condition with exponent α instead of α+1: 0/2000 factorise |
| 3 | (7), (51), (52), B^{1/p-1/2}, fixed N=BT gives B^{1/2}, 1/k(P) factor | CONFIRMED | rel err 1.1e-8 (7), 1.2e-8 (52); slope errors ≤3e-8 | forgetting κ's √B (B^{1/p}): err 0.55 |
| 4 | §2.4 1:4 and 4:1 | CONFIRMED | 0.25000000, 4.00000000 | equal masses give 1 |
| 5a | (11) M_g=λ^{-α}M_0 (dense matrix, eigh, low-edge fit) | CONFIRMED | rel err ≤2e-8 for λ=.25,1,3.7 | λ^{+α}: err 0.84 |
| 5b | §3.3 counterexample | CONFIRMED | μ1/(a x^α/α)=μ2/(b x^α/α)=1.00000, ‖e‖²=(a+b)/α, spectra identical (α=1,1.5,2) | a/b=0.25≠1 |
| 6 | §3.4 symmetry; k orbits keep k constants | CONFIRMED | max‖Πc*/c*-1‖ 9e-8; orbit constants distinct 300/300 | unsymmetrised objective: 1.64 |
| 7 | §4.2 max-min LP | CONFIRMED | max rel err 7e-16 over 500 LPs | ignoring q: 2.3 |
| 8 | (13) | CONFIRMED | if: dev 2.6e-8; violation breaks it 500/500 | exponent α: 0/500 balanced |
| 9 | (14)-(18) | CONFIRMED | D_ray 2.7e-8, R_ray/R_free/F ~1e-15, (18) 1e-15 for arbitrary D | D_ray=E_w d: err 4.9 |
| 10a | (19) vs brute force | CONFIRMED | 6.7e-16 | |
| 10b | (20) | CONFIRMED (tight as K→1) | max logF/log bound = 0.99999 over 20000 | constant 1/16: 2.000 (violated) |
| 10c/d | (21) sharp, attained | CONFIRMED | max F/bound = 1.000000000; two-point law attains to 4e-16; mean always in [1,K] | wrong h: 1.281 vs 1.250 |
| 10e | (22), K=16 -> 5/4 | CONFIRMED | 1.250000000000 from (21) and (22) | (√K+1)/(2√K)=0.625 |
| 10f | (23) | CONFIRMED | F'(0)~0, F''(0) rel err 1.7e-7 | α/p instead of α/p²: 0.80 |
| 11 | (24)-(25), sup_P F=w_min^{-α/p} | CONFIRMED (sup is a limit, not attained: needs M_g→0 for other groups) | vertex sup/formula-1 = 7e-16 (M_other=1e-250); robust ray sup/G^{α/p}-1 = 4e-16; 10100 alternatives: min ratio 1.0013 (≥1); brute-force full model 5.517102 = 5.517102 | equal-mass ray n^{-1/p}/κ: worst ratio 2.51×G^{α/p} |
| 12 | (27)-(29) overlapping | CONFIRMED WITH CAVEAT | (27): err 7e-8 over 300 random A (incl. boundary optima; KKT viol ≤1.7e-7); (29): 3.6e-8 on 79 interior instances; β≠1 case 3.4e-7 | exponent 1/α: err 66; (29) with exponent α: 0.50 |
| 13 | (30)-(32), sin_H² | CONFIRMED WITH CAVEAT | err 1.5e-15 (regret), sin² identity 1.2e-15, (31) 2.4e-14 | diag(H): rel diff 2.1 |
| 14 | (33) | CONFIRMED WITH CAVEAT | optima (1,τ),(τ,1) loss 0 (err 9e-9); excess of best scalar on (1,1) = (1-γ)(1-τ)²/4 to 1e-16 | dropping (1-γ): err 0.20 |
| 15 | (34)-(38) | CONFIRMED | brute worst lost fraction (coordinate ray, + 4000 cone samples) = 1-1/q*: 1.9e-13; 4800 random rays never beat it (min margin +1.4e-4); (37) on 98 cases 4.6e-12; (38) incl. γ<0 (G=2..8, γ down to -0.9/(G-1)): 1.2e-13, ray ∝1/κ | (37) when H^{-1}d≱0: q* wrong (up to 15%/90%); diag-only ray 1/√H_ii worse by 0.22; (1+γ) or r∝1: worse |
| 16 | §7.2 | CONFIRMED | 1.000000 vs 1.414214 | |
| 17 | (42) | CONFIRMED (sharp as z→0) | max lhs/rhs = 0.999985 on |z|∈[0.01,1000] | halved constant: 2.0 |
| 18 | (46)-(49) | CONFIRMED | dc*/dε err 5.9e-9, dD*/dε 7.6e-10, (48) 5e-9, Δ''(0): fd 0.751927 vs 0.751952 (3e-5), Δ'(0)~2e-8; non-quadratic F, 3 coupled groups | diag(H): 0.088; no subtraction: 0.54 |
| 19 | (50) | CONFIRMED | 3.8e-8 | without 1/(α+1): 4.0 |
| 20 | §8.3 | CONFIRMED | traj diff 7e-17 (ε=0), 2e-16 (ε scaled) | ε not scaled: 0.19 |
| 21a | (53) | CONFIRMED | 1.9e-8 | |
| 21b | (55) | CONFIRMED (cannot break) | α∈[.1,8], h∈[.05,6]: min ratio/e^{-mh}=1.036, max ratio/e^{mh}=0.966 | min(α,1) in exponent: violated |
| 21c | (54), (56) | CONFIRMED | (54) err ≤2e-16; exact/leading-1 = 4.4e-3, 1.2e-3, 4e-4 at ε=.1,.03,.01 | missing 1/p²: 3.2× too large |
| 22 | (57) | CONFIRMED | 1.1e-13 over 2000 | ‖r‖² for rᵀHr: 1.6 |
| 23 | (58) + additive 2η | CONFIRMED (tight) | max ratio/bound 0.9998; adversarial L attains 1.000000 | (1+ε)K: violated (9.96×) |
| 24a | §10.2 F1/F2 | CONFIRMED | |F1-F2| on ray 4e-16; optimum err 5e-7 (off-ray optima differ by v) | |
| 24b | (61) | CONFIRMED WITH CAVEAT | F2: gap/bound = 1.0000 (equality when m=2); random strongly convex max 0.969 | 4m: 2.0 |

## Discrepancies / caveats (none is a wrong formula; all are unstated-condition issues)
1. (Q) is asymptotic (1b): exact spectral optimum deviates from (3) by -32% (α=.5) / -45% (α=1) at Tρ=1; 1e-8 at Tρ=10. The text states the asymptotic scope, but "model (Q)" results are only meaningful for Tρ≳10.
2. (33) (§6.3): the stated excess (1-γ)(1-τ)²/4 is for the ray (1,1) with the scalar re-tuned (D=(1+τ)/2). With the literal c=(1,1) (D=1) the loss is (1-τ)²/2 (e.g. γ=.5,τ=.5: 0.125 vs 0.0313). The text's "balanced ray r=(1,1) incurs excess" is ambiguous; correct only with the best scalar.
3. (32) (§6.2): c*>0 does NOT imply aᵀr>0 for non-diagonal H (31 of 2031 random draws had aᵀr≤0). The text conditions on aᵀr>0 so (32) is correct as stated; for aᵀr≤0 the best positive scalar is 0 and the regret is ½aᵀH⁻¹a, larger than (32).
4. (27)-(29) (§6.1): with overlapping nonneg A, boundary optima (some c_i=0) are the norm in random instances (221/300). (27) still holds there (homogeneity preserves the active set, KKT verified), but (29) as an equality is only valid at interior optima, as the text says ("boundary solutions remain possible"). Also "unique minimizer" can be a boundary point.
5. (61) (§10.2): worded "at the ray optimum ĉ, if ∇²F ⪰ mI". A Hessian bound only at ĉ is insufficient: F=-x+x²/2-0.3x³+0.1x⁴, ĉ=0, F''(0)=1=m, |F'(0)|²/(2m)=0.5, but F(0)-F(c*)=0.895 (min F'' on the segment 0.325). It needs ∇²F ⪰ mI along the segment ĉ→c* (or globally), as in standard PL arguments.
6. sup_P F in §5.3 / (25) is a limit (needs M_g→0 off the worst group), not attained; the numbers confirm G^{α/(α+1)} as an infimum-supremum only in the limit (M_other=1e-250 gives 6.7e-16 agreement).
