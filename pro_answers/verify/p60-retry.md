Referee report: P60 retry (`results/pro_answers/p60-retry.txt`)

**Bottom line.** The retry's central new result holds. At the first residual block, the component
`U_0 P_{E^perp}` of the first input matrix is never read by any training computation, and this holds exactly for SGD,
Adam (any damping), sign filters and ReLU's algorithmic backward. Conditional on the training sigma-field it is a fresh
Gaussian. Two things follow from it for every budget and every input law: a two-sided correlation cap and an energy
coefficient. The finite-width probability theorem (14)-(15) is explicit and depth-free.

The new limit-existence results are also sound at the level of rigour they are written in:
- the L2 completion of G2 for arbitrary bounded iid inputs (Theorem 5);
- tanh with exactly undamped or vanishing-damping Adam under label condition (29) (Theorem 6);
- SGD Gram universality (Corollary 7);
- the sign counterexample (Counterexample 8).

Two serious problems remain:

1. **§7 claims a result that does not exist in the record.** It says "the earlier small-budget perturbation
   estimates", with an all-layer gap `rho_T = 17/49`, now extend to every input law. The old answer has no such
   theorem: its trained results are one-block Rademacher/tanh only (gaps 10^-3/sqrt(1+10^-6) and 1/7), plus an
   energy-only norm certificate (§10.1). The extension claim is unsupported, and the general deep theorem is still
   open.
2. **The certified site has no consumer.** In the P60 model, `n dL/ds_0` is the gradient with respect to the data
   input, and no parameter reads it. That is exactly why the Gaussian component survives. With any trainable
   parameter upstream of `s_0` (an embedding or an input projection), the structural premise fails. The numeric
   check below shows that resampling the "unused" component then changes the trajectory at the 1e-2 level. So the
   theorem changes no derived coefficient in this model or in standard architectures.

## Verdict table

Equation and section numbers refer to the retry.

| Claim | Label | Verdict | Reason |
|---|---|---|---|
| Opening: "small budgets are unnecessary at that block"; exact unused Gaussian component | proved | CORRECT | Theorems 1-2 and 4 hold at every finite budget. The coefficient decays like 1/(1+kappa^2) with kappa linear in tau_max, so the bound is not uniform over unbounded budgets, and the retry does not claim it is. |
| Opening: input-law restriction removed (SGD, positively damped Adam) | proved | CORRECT | Theorems 1-4 hold conditional on arbitrary fixed inputs (no law needed). Theorem 5 is the qualitative limit extension, with the caveats below. |
| Thm 1: `U_{0,t} = U_0 P_{E^perp} + M_t`, with M_t, all forward states, gradient histories and skip cotangents F-measurable; conditional law (2) | proved | CORRECT | First-block queries are `U_{0,t} N(x^p)` with `N(x^p)` in E. `G_U` is built from `D V^T A` and `N(x)^T`, never from `U^T`. The only `U_0^T` output, `n dL/ds_0`, feeds no parameter. `U_0 P_E` and `U_0 P_{E^perp}` are independent given the data. Verified to 1e-16 (s1). The scope condition is implicit: `s_0` must be untrained data. |
| Remark: conditioning is on the information used to train, not on the stored trajectory | proved | CORRECT | This is exactly the repair the old referee asked for, generalised to arbitrary P, L, data and optimizer. |
| Thm 2: decomposition (4)-(5) | proved | CORRECT | `DN_nu(x^p)` equals `k_p I` on `E^perp` (`E^perp` is orthogonal to `x^p`), and `||R_p|| <= k_p`. Executed B equals `C_t v + zeta` to 6e-13 (s2). |
| Thm 2: conditional energy bound (6), via identity (8) and the ridge inequality | proved | CORRECT | The ridge identity is exact and the operator-norm coefficient is attained (s6: min ratio 1.0000). (8) matches Monte Carlo to 0.2% (s2). |
| Thm 2: conditional correlation cap (7), `rho_t < 1` | proved | CORRECT | `|cbar| <= sqrt(a b0)` and `b0 <= ||M||^2 b1/(sigma^2 theta)`. Homogeneous at A = 0, v = 0 and exact fitting. |
| Lemma 3: lower tail (9) | proved | CORRECT | MGF bound `t^2(k s^4 + 2 s^2 ||u||^2)` and `(EY)^2 >= kV` both checked (s6). Adding the deterministic E-component preserves the relative bound. |
| Lemma 3: (10)-(11), probability 1 - 4e^{-x} | proved | CORRECT | Birgé/Laurent-Massart noncentral chi-square tails; `V <= n^2 bbar^2/k`, `s^2/n <= bbar/k`. Cross term: Gaussian with variance at most `a bbar/k`. |
| (12): empirical cap `rho_emp = (rho_0+eps)/sqrt(1-eps)` with failure probability 2e^{-eps^2 k/4} | proved | CORRECT | Needs the one-sided Gaussian tail at `x = eps^2 k/2` (not stated). `rho_emp < 1` holds because eps <= 1/4 < 5/9. |
| Thm 4: cap (16), net bound `P(||U_0 P_E|| > K_0) <= 2e^{-5n}`, coefficient c_*, probability (14), threshold (15) | proved | CORRECT | Arithmetic checked. Valid for every L, alpha, profile and actual damping sequence (no convergence needed), and for sign. Not for SGD, whose movement is uncapped. c_* is very conservative: at most 1/(128(r+1)+1). |
| Expectation scope (17); no unweighted ratio claimed | proved | CORRECT | Tower property applied to (6). |
| Depth/horizon scope: L = L(n) allowed for the first-block certificate; `S_* <= 1/sqrt((1-b2)(1-b1^2/b2))` | proved | CORRECT | The constants contain no L. The bound on S_* is the G6 geometric sum. |
| Thm 5 / §3.1: completion lemma (deterministic W2 limits of admissible families); squared-tail UI in probability | proved | CORRECT (sketch) | Cauchy-in-W2 argument through common-source couplings. Sound. |
| §3.2: bounded iid law `X = psi(G)`; Lipschitz approximants; Gaussian seed from W·1; rational r through n = qN | proved | CORRECT | Standard Borel representation; Lipschitz maps are dense in L2(gamma). |
| §3.3-3.4: closure under queries, `D(z)b`, RMS derivative (22), SGD updates, bounded continuous two-index kernels (23)-(24) | proved | CORRECT (sketch) | (24) is exact Cauchy-Schwarz. The double average is an integral against a product of empirical marginals. Uniform continuity plus tightness close it. |
| §3.5: "a closed joint recursion in the completed row spaces" | proved | GAP | Existence of the limit is proved. That the limit satisfies G2's recursion (14)-(15) with limiting coefficients is not: the retry itself avoids continuity of the Cholesky pivots, and the `d_t` terms depend on them. A characterisation, not only existence, needs continuity of `sum_t E[xi_t X_k] d_t` in W2. Not needed for Theorems 6 and 9. |
| §3.6: expectation convergence through polynomial norm envelopes | proved | CORRECT | Fixed L and T; Gaussian operator norms and `||a_0||_n` have all moments. |
| Thm 6 Step 1: `Q_l >= K`, full-dimensional Z; tanh Gram positive definite; lower bound (30) | proved | CORRECT | Uses Stein's identity and the linear-projection domination `E[tanh tanh^T] >= D Sigma D`, plus `L gamma_L^2 <= 1`. Checked by Monte Carlo (s6: 30 random covariances, minimum ratio to the bound 5.6e3; `D_pp >= sech^2(sigma_+)/2`). |
| Thm 6 Step 2: initial reverse law independent of the forward pass; (31); `C_{l,0} = 0` | proved | CORRECT | Classical gradient-independence with an independent centred readout. The radial term `<s, U^T w>_n -> 0`. Agrees with the old referee's accepted initialization result. |
| Thm 6 Step 3: zero initial-gradient mass for V, U (l >= 1 and l = 0 under (29)) and the readout | proved | CORRECT | The "at most two roots" is in the coordinate `Z^p` (sech^2 is even), conditional on beta, q and `Z_{-p}`. This is valid even when beta has rank 1 (L = 1). X = 0 columns are exactly frozen (Adam zero convention). |
| Thm 6 Step 4: anchor (34); cutoff (35)-(36); undamped and vanishing-damping limits | proved | CORRECT | `Hhat_s >= (1-b2) b2^{s-1} g_0^2/(1-b2^s)` (decreasing in s). On `|g_0| >= kappa` the map is bounded and globally Lipschitz in (g, e). The boundary-mass argument passes through the Portmanteau theorem (implicit). Numerics agree (s5, s5b). |
| Thm 6 remark: (29) sufficient; does not follow from phi' >= 0; linear activation fails | — | CORRECT | Consistent with the old §3.3 counterexample (phi = 0, Rademacher), which s5 reproduces. |
| Cor 7: SGD Gram universality (37) | proved | CORRECT (sketch) | O(n) equivariance of scalar-block SGD and RMSNorm holds exactly (s7b: 3e-16, Adam 9e-2). The coupling `Z_n = Y H^{-1/2} K_n^{1/2}` and Haar-frame asymptotics are standard. The limits agree across Rademacher, Gaussian and uniform inputs within about 1-2 se at n = 4096 (s7b). |
| Counterexample 8: two sign steps give a random limit law (39)-(40), and the expectation limit `b^2(sigma_a^2+y^2+b^2)` | proved | CORRECT | Executed formulas reproduced. Simulated limits 0.8093 and 0.3117 against predicted 0.8125 and 0.3125 at n = 10^6. The Adam control's gap vanishes like n^{-1/2} (s4, s4b). Failure is at budget y+b, not at arbitrarily small budget, as stated. |
| §7 "Proved extension": the earlier small-budget estimates with `rho_T = 17/49`, `c_nc = 2112/2401`, `c_sum = 32/49` now cover smooth SGD, positively damped Adam and tanh Adam | proved | MISLABELLED | No such theorem exists in p60.txt or its verification. The old trained results are one-block Rademacher/tanh (gaps 10^-3/sqrt(1+10^-6) and 1/7, coefficients 48/49 and 6/7) plus an energy-only §10.1. The same holds for the "derivative witness" and the "previously displayed deteriorating bounds". The arithmetic `1-(17/49)^2 = 2112/2401` is right, but the premise is unsupported. If true it would be the general deep small-budget theorem. It is not established here. |
| §7: first-block certificate for LayerNorm, with `E = span{1, x^p}`, d <= P+1 | proved | CORRECT | (20) is `k I` on `E^perp`. Forward `C_n x^p` lies in E. The proofs transfer, and constant-direction attainment is correctly disclaimed. |
| §7: internal blocks, all-layer depth-uniform question for alpha < 1, ReLU and sign row laws, pseudo-Lipschitz class | unproved here | CORRECT | Honestly left open. The finite-width first-block certificate does apply to ReLU and sign, as claimed. |
| Thm 9 items 1-5 (tanh Adam, (29)): joint limits; `|C_{0,t}| <= rho sqrt(q_A q_B)` with `kappa = sqrt(r_+)(1 + tau_max chi_+ S_*/sigma_-)`; c_nc, c_sum; finite-width bound; uniform in L and alpha | proved | CORRECT | `||U_0 P_E||/sigma -> sqrt(r)` (s3: 1.037 at n = 1024, r = 1; 1.440 for r = 2). The limit is passed through (11) and the Theorem 6 limits. First block only. |
| Thm 9: structural, law and obligation split; "attained part not cancelled" reading | proved | CORRECT, but scope understated | The structural check should say both conditions: (i) all forward inputs of `U_0` lie in a span fixed before training (`s_0` is untrained data: no embedding or input projection is trained), and (ii) `U_0^T`'s output feeds no parameter gradient. In P60 both hold, but (ii) means the certified cotangent has no consumer. |

## Gap-closure analysis (old referee report `verify/p60.md`)

1. **General deep trained correlation theorem: NOT closed.** What is new and proved is all-budget, all-law, all-optimizer
   control at block 0 only. For internal blocks l >= 1 the retry says "unproved here", and correctly so: there the
   transpose output `U_l^T(...)` is the cotangent at `s_l`, which trains `U_{l-1}` and `V_{l-1}`. The protected
   component then enters F, and the sigma-field argument collapses. This is the same breakage the embedding run in s1
   shows. The §7 claim of an all-layer `rho_T = 17/49` extension rests on a result absent from the record.
   Treat it as unproved.
2. **Corrected independence: CLOSED (block 0).** Theorem 1 states exactly the repaired conditional freshness:
   - conditioning on data, `U_0 P_E` and all other initializers;
   - no unconditional claim;
   - an explicit disclaimer that the stored trajectory is not the conditioning field.

   It generalises the repair to arbitrary P, L and input law, and to Adam, whose updates leave E. Numerically exact
   (s1: every trained quantity agrees to <= 9e-16 after resampling `U_0 P_{E^perp}`, while `B_0` changes by about 0.3).
   **Is the component truly untouched?** Yes, in the P60 model, because `s_0 = x` is data and `dL/ds_0` feeds no
   parameter. No otherwise: with a trainable embedding the resampled run diverges (s1: `max|df|` 8e-3 for Adam,
   2e-3 for SGD).
3. **Positivity: CLOSED by replacement (block 0).** The old error was strict `C_1 > 0` claimed at tau = 0. The retry
   does not repeat it. It needs no sign of C. Its certificate is two-sided, `|C| <= rho sqrt(q_A q_B)` with
   `rho < 1`, and the energy coefficients `1/(1+kappa^2)` and `1 - rho` are strictly positive at every budget,
   including tau = 0 and exact fitting (homogeneous; no attained scale claimed when q_A = 0). No strict positive cross
   moment is claimed anywhere, which is correct: at init `C_{0,0} = 0`.

Further facts about the retry's claims:
- **Removal of the input-law restriction.** Real for the first-block certificate, which is conditional on arbitrary
  fixed inputs. Also real for the qualitative limits (Theorem 5).
- **Undamped Adam.** Theorem 6 supplies the boundary control the old answer lacked for undamped and vanishing-damping
  Adam, under (29).
- **Sign descent.** Still has no deterministic-limit theorem, as Counterexample 8 shows.

## Numeric checks (raw output)

Scripts are in `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_p60r/`.
`net.py` holds the executed network (3)-(9), with a finite-difference-checked manual backward and the P60 rates for
SGD, Adam and sign. Each script ran alone through `ccpool run`.

s1_untouched.py (Theorem 1)
```
FD relative errors (U0,U2,V1,a,input): ['2.0e-08', '7.0e-09', '3.4e-09', '1.2e-08', '1.4e-08']
identity n dL/ds_0 = A_0 + B_0 : 1.1102230246251565e-16
adam  tanh emb=False max|df|=1.1e-16 max|dA|=1.7e-16 max|dB_l>=1|=1.1e-16 max|d(V,a,U_l>=1)|=8.9e-16 max|d DeltaU_0|=1.2e-16 | max|dB_0|=3.81e-01
adam  relu emb=False max|df|=1.1e-16 max|dA|=2.2e-16 max|dB_l>=1|=8.3e-17 max|d(V,a,U_l>=1)|=5.6e-16 max|d DeltaU_0|=8.3e-17 | max|dB_0|=2.79e-01
adam  tanh emb=False max|df|=1.7e-16 max|dA|=3.3e-16 max|dB_l>=1|=1.8e-16 max|d(V,a,U_l>=1)|=2.2e-16 max|d DeltaU_0|=9.7e-17 | max|dB_0|=3.99e-01
adam  relu emb=False max|df|=6.9e-17 max|dA|=2.2e-16 max|dB_l>=1|=8.3e-17 max|d(V,a,U_l>=1)|=2.2e-16 max|d DeltaU_0|=8.3e-17 | max|dB_0|=3.40e-01
sign  tanh emb=False max|df|=2.2e-16 max|dA|=2.5e-16 max|dB_l>=1|=1.7e-16 max|d(V,a,U_l>=1)|=0.0e+00 max|d DeltaU_0|=1.1e-16 | max|dB_0|=2.82e-01
sign  relu emb=False max|df|=8.3e-17 max|dA|=2.2e-16 max|dB_l>=1|=8.3e-17 max|d(V,a,U_l>=1)|=0.0e+00 max|d DeltaU_0|=1.1e-16 | max|dB_0|=2.65e-01
sgd   tanh emb=False max|df|=3.1e-17 max|dA|=1.7e-16 max|dB_l>=1|=1.4e-16 max|d(V,a,U_l>=1)|=2.2e-16 max|d DeltaU_0|=8.3e-17 | max|dB_0|=2.50e-01
sgd   relu emb=False max|df|=5.6e-17 max|dA|=2.2e-16 max|dB_l>=1|=1.1e-16 max|d(V,a,U_l>=1)|=2.2e-16 max|d DeltaU_0|=9.0e-17 | max|dB_0|=2.74e-01
adam  tanh emb=True  max|df|=8.3e-03 max|dA|=2.1e-02 max|dB_l>=1|=1.0e-02 max|d(V,a,U_l>=1)|=1.9e-01 max|d DeltaU_0|=3.8e-03 | max|dB_0|=1.65e-01
sgd   tanh emb=True  max|df|=2.2e-03 max|dA|=4.0e-03 max|dB_l>=1|=3.2e-03 max|d(V,a,U_l>=1)|=7.0e-03 max|d DeltaU_0|=1.3e-04 | max|dB_0|=2.13e-01
```
The Adam rows are e = 0 and e = 1 (the two Adam lines per activation).

s2_conditional.py (Theorem 2, Lemma 3; n = 128, L = 2, P = 3, T = 5, tanh; Monte Carlo over the unused component,
K = 4000)
```
adam tau=0.5: max|e8-eMC|/e8=0.002  min (E[|A+B|^2|F] / bound6)=2.632  min ratio E|A+B|^2/|A|^2=1.153 min coef6=0.4264  max |cbar|/sqrt(a b)=0.225 vs max rho_t=0.757 (min slack rho_t-|c|=0.533)  max tail freq=0.0000 vs e^(-eps^2 k/4)=0.1418  max|B_exec - C_t v - zeta_exec|=3.3e-16
adam tau=50.0: max|e8-eMC|/e8=0.001  min (E[|A+B|^2|F] / bound6)=2.714  min ratio E|A+B|^2/|A|^2=0.954 min coef6=0.0022  max |cbar|/sqrt(a b)=0.542 vs max rho_t=0.999 (min slack rho_t-|c|=0.452)  max tail freq=0.0000 vs e^(-eps^2 k/4)=0.1418  max|B_exec - C_t v - zeta_exec|=6.0e-13
sign tau=50.0: max|e8-eMC|/e8=0.002  min (E[|A+B|^2|F] / bound6)=2.598  min ratio E|A+B|^2/|A|^2=0.905 min coef6=0.0039  max |cbar|/sqrt(a b)=0.453 vs max rho_t=0.998 (min slack rho_t-|c|=0.545)  max tail freq=0.0000 vs e^(-eps^2 k/4)=0.1418  max|B_exec - C_t v - zeta_exec|=2.3e-12
sgd tau=0.5: max|e8-eMC|/e8=0.002  min (E[|A+B|^2|F] / bound6)=2.215  min ratio E|A+B|^2/|A|^2=1.104 min coef6=0.4983  max |cbar|/sqrt(a b)=0.023 vs max rho_t=0.708 (min slack rho_t-|c|=0.685)  max tail freq=0.0000 vs e^(-eps^2 k/4)=0.1418  max|B_exec - C_t v - zeta_exec|=4.4e-16
sgd tau=5.0: max|e8-eMC|/e8=0.001  min (E[|A+B|^2|F] / bound6)=2.352  min ratio E|A+B|^2/|A|^2=1.104 min coef6=0.4112  max |cbar|/sqrt(a b)=0.442 vs max rho_t=0.767 (min slack rho_t-|c|=0.325)  max tail freq=0.0000 vs e^(-eps^2 k/4)=0.1418  max|B_exec - C_t v - zeta_exec|=2.3e-16
```
The bounds hold at every budget. At tau = 50 the guaranteed coefficient drops to 0.002 while the actual ratio stays
near 1: valid, but loose.

s3_finite_width.py (Theorem 4 / Theorem 9 ingredients; undamped Adam, tanh, tau = 2, P = 2, L = 2, T = 3)
```
r=1.0 n=64: ||U0 P_E|| max=1.169 (sqrt r=1.000, K0=11.3); max||dU0||=0.977 <= cap(16)=1.418; min ratio=0.958 >= (1-eps)c_*=0.00211, c_nc(41)=0.0996; max|corr|=0.559 <= rho(41)=0.949
r=1.0 n=256: ||U0 P_E|| max=1.092 (sqrt r=1.000, K0=11.3); max||dU0||=0.883 <= cap(16)=1.418; min ratio=1.244 >= (1-eps)c_*=0.00211, c_nc(41)=0.0996; max|corr|=0.453 <= rho(41)=0.949
r=1.0 n=1024: ||U0 P_E|| max=1.037 (sqrt r=1.000, K0=11.3); max||dU0||=0.865 <= cap(16)=1.418; min ratio=1.285 >= (1-eps)c_*=0.00211, c_nc(41)=0.0996; max|corr|=0.426 <= rho(41)=0.949
r=2.0 n=64: ||U0 P_E|| max=1.623 (sqrt r=1.414, K0=13.9); max||dU0||=1.177 <= cap(16)=2.006; min ratio=1.131 >= (1-eps)c_*=0.00134, c_nc(41)=0.0524; max|corr|=0.597 <= rho(41)=0.973
r=2.0 n=256: ||U0 P_E|| max=1.475 (sqrt r=1.414, K0=13.9); max||dU0||=1.148 <= cap(16)=2.006; min ratio=1.208 >= (1-eps)c_*=0.00134, c_nc(41)=0.0524; max|corr|=0.508 <= rho(41)=0.973
r=2.0 n=1024: ||U0 P_E|| max=1.440 (sqrt r=1.414, K0=13.9); max||dU0||=1.121 <= cap(16)=2.006; min ratio=1.173 >= (1-eps)c_*=0.00134, c_nc(41)=0.0524; max|corr|=0.515 <= rho(41)=0.973
S* = 1.0030135675176852
```

s4_sign_cex.py and s4b_readout_toy.py (Counterexample 8; s4b trains the readout alone, since U and V get exactly zero
gradients when phi = 0)
```
n=3000 sign: S=-1 count=15 ||A_02||^2 mean=0.7482 sd=0.0623 predicted=0.8125 max|B|=0.0e+00
n=3000 sign: S=+1 count=25 ||A_02||^2 mean=0.2997 sd=0.0139 predicted=0.3125 max|B|=0.0e+00
n=   1000 sign: mean||A_02||^2 | S=-1: 0.7208  S=+1: 0.2886  gap=+0.4321
n=   1000 adam: mean||A_02||^2 | S=-1: 0.2833  S=+1: 0.3467  gap=-0.0634
n=  10000 sign: mean||A_02||^2 | S=-1: 0.7815  S=+1: 0.3042  gap=+0.4773
n=  10000 adam: mean||A_02||^2 | S=-1: 0.3024  S=+1: 0.3253  gap=-0.0229
n= 100000 sign: mean||A_02||^2 | S=-1: 0.8010  S=+1: 0.3102  gap=+0.4909
n= 100000 adam: mean||A_02||^2 | S=-1: 0.3104  S=+1: 0.3172  gap=-0.0068
n=1000000 sign: mean||A_02||^2 | S=-1: 0.8093  S=+1: 0.3117  gap=+0.4976
n=1000000 adam: mean||A_02||^2 | S=-1: 0.3129  S=+1: 0.3150  gap=-0.0022
Adam limit: f2 - y -> 0.3358, ||A||^2 -> 0.3139; sign limits 0.8125 (S=-1), 0.3125 (S=+1)
```

s5_tanh_adam.py and s5b_concentration.py (Theorem 6)
```
A: alternating readout damping
  y=1.0 n=3000 (even, e=0): ||A||^2 0.0229+-0.0080  <A,B> +0.0009+-0.0004  ||B||^2 0.0059+-0.0020
  y=1.0 n=3001 (odd, e=n^-1/4): ||A||^2 0.0387+-0.0128  <A,B> +0.0015+-0.0005  ||B||^2 0.0101+-0.0033
  y=0.0 n=3000 (even, e=0): ||A||^2 0.8743+-0.0548  <A,B> +0.0313+-0.0088  ||B||^2 0.2238+-0.0159
  y=0.0 n=3001 (odd, e=n^-1/4): ||A||^2 0.1699+-0.0250  <A,B> +0.0005+-0.0019  ||B||^2 0.0428+-0.0062
B: P=2 Rademacher, y=(1,1), undamped Adam, one step
  zero n=2048: per-position energy gap ||A^1||^2-||A^2||^2: mean|gap|=0.2200 max|gap|=0.2413 (phi=0 prediction 0.2344)
  tanh n=256: per-position energy gap ||A^1||^2-||A^2||^2: mean|gap|=0.0173 max|gap|=0.0453 (phi=0 prediction 0.2344)
  tanh n=1024: per-position energy gap ||A^1||^2-||A^2||^2: mean|gap|=0.0082 max|gap|=0.0183 (phi=0 prediction 0.2344)
  tanh n=2048: per-position energy gap ||A^1||^2-||A^2||^2: mean|gap|=0.0077 max|gap|=0.0199 (phi=0 prediction 0.2344)
n=500 e_a=0: f1-y -0.1306 sd 0.0636 (sd*sqrt n=1.422) | ||A||^2 0.0258 sd 0.0236
n=500 e_a=0.211: f1-y -0.2209 sd 0.0499 (sd*sqrt n=1.117) | ||A||^2 0.0577 sd 0.0219
n=2000 e_a=0: f1-y -0.1226 sd 0.0402 (sd*sqrt n=1.799) | ||A||^2 0.0206 sd 0.0123
n=2000 e_a=0.15: f1-y -0.1818 sd 0.0253 (sd*sqrt n=1.132) | ||A||^2 0.0397 sd 0.0095
n=4000 e_a=0: f1-y -0.1276 sd 0.0184 (sd*sqrt n=1.162) | ||A||^2 0.0208 sd 0.0059
n=4000 e_a=0.126: f1-y -0.1800 sd 0.0151 (sd*sqrt n=0.955) | ||A||^2 0.0389 sd 0.0059
```
How to read these:
- **y = 1, where (29) holds.** The seed spread shrinks like n^{-1/2}, consistent with a deterministic limit. The
  odd/even gap is about 0.41·e_n, so it shrinks as e_n = n^{-1/4} -> 0. That is slow convergence in the damping, not
  a second limit.
- **y = 0, where (29) fails.** Even and odd widths separate (0.87 vs 0.17), as in the question's test.
- **Old §3.3 data.** The per-position gap persists with phi = 0 and vanishes with tanh.

s6_lemmas.py
```
(30) over 30 trials: min lmin/bound=5615.8 (>=1 required); min D_pp/(sech^2(s+)/2)=12.94
Lemma 3: max [log E e^(-t(Y-EY)) - t^2 V] = -9.22e-08 (<=0 required); min (EY)^2/(kV) = 1.000
  tail k=200 eps=0.2: P(Y<(1-eps)EY)=1.70e-02 <= e^(-eps^2 k/4)=1.35e-01
ridge: min [inf_u / (lam/(|C|^2+lam) |a|^2)] = 1.0000 (>=1 required; =1 means tight)
```

s7_universality.py and s7b_equivariance.py (Corollary 7)
```
sgd: max|f - f_rot|=3.3e-16  max|<A0,B0> - rotated|=2.6e-18
adam: max|f - f_rot|=9.4e-02  max|<A0,B0> - rotated|=1.3e-03
sgd n=4096 rademacher: f_T^1=+0.5569(0.0029) ||A_0||^2=0.0205(0.0004) <A_0,B_0>=+0.00046(0.00002) ||B_0||^2=0.0032(0.0001)
sgd n=4096 gaussian  : f_T^1=+0.5578(0.0029) ||A_0||^2=0.0203(0.0005) <A_0,B_0>=+0.00057(0.00005) ||B_0||^2=0.0031(0.0001)
sgd n=4096 uniform   : f_T^1=+0.5605(0.0027) ||A_0||^2=0.0198(0.0004) <A_0,B_0>=+0.00044(0.00002) ||B_0||^2=0.0030(0.0001)
adam rademacher: f_T^1=+1.1339(0.0036) ... ||A_0||^2=0.0583(0.0007)   (n=2048)
adam gaussian  : f_T^1=+1.1798(0.0037) ... ||A_0||^2=0.0753(0.0013)   (n=2048)
```
SGD agrees across laws with the same K. Adam differs by about 10 se, consistent with "specific to SGD".

## What the engine can derive or discharge

The relevant engine statements:
- `attained change not cancelled`: `tensor_engine/assumptions.py:391`, stated by `solve._state_uncancelled`. This is
  the premise P60 targets at residual cotangent sums.
- `trained random backward independence`: `assumptions.py:626-635`, which ends "No per-use certificate". Its sum,
  `summed backward noncancellation` (`assumptions.py:615`), is the `todo.md` task-110 / 129 line.

**Per-use certificate.** The retry supplies the first per-use certificate for a trained `W_0^T g`. If a random init
matrix meets both conditions:
- (i) every forward input over the whole run lies in a span fixed before training;
- (ii) its transpose output feeds no parameter gradient;

then `W_0^T g` keeps a conditionally fresh Gaussian component. That gives, at every budget, optimizer, damping and
input law:
- the energy coefficient `sigma^2 theta/(||M_t||^2 + sigma^2 theta)`;
- the correlation cap `rho_t < 1`;
- explicit finite-width constants (14)-(15), free of depth.

Both conditions are graph-structural. An engine check would be: no trainable producer upstream of the matrix's input,
and no parameter gradient reachable from its input cotangent.

**What it discharges in practice: essentially nothing that sets a coefficient.**
- **In P60's model.** The only site meeting (i)-(ii) is the data-input cotangent `n dL/ds_0`, which no rule reads. At
  most it settles the backward Θ(1) desideratum check at that tensor.
- **In real models.** Any trainable embedding or input projection violates (i) (s1, emb=True rows).
- **At internal residual sites.** There the stream cotangent is read for `U_{l-1}`, `V_{l-1}` gradients, (ii)
  fails, and `attained change not cancelled` / `trained random backward independence` stay stated.

Usable by-products:
- **Theorem 6.** A checkable data and label condition (29) under which exactly undamped or vanishing-damping Adam has
  deterministic width limits (tanh). It could back a stated "limit exists at ε → 0" reading, but no current
  `assumptions.py` entry names it.
- **Corollary 7.** For SGD, limiting scalar and Gram moments depend on the input law only through K, so an SGD
  derivation needs no input-law information beyond the Gram. This does not hold for Adam or sign.

**Still needed for the engine's purpose.** The internal-block trained correlation theorem: a protected innovation at
`s_l` (l >= 1) that survives `U_{l-1}`'s training. Equivalently, it means substantiating, or re-proving, the claimed
all-layer `rho_T = 17/49` small-budget result.
