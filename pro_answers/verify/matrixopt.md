# Referee: `matrixopt-fable.txt` (AdaMuon step 2, SOAP at B = n)

Master 9ca8e43e5. Every cited line matches the code. The numbers below come from the engine's own executed transforms:
`ADAMUON.transform.execute` and `calculus.Rotated().execute`, float64, `DEFAULT_BETAS` (0.9, 0.99), `DEFAULT_EPS` 1e-12.
The replica for K ≠ 5 matches the executed step to 2e-16. Scripts:
`C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_matrixopt/`
(`adamuon.py`, `adamuon_k.py`, `closed.py`, `polar_sign.py`, `soap.py`, `soap_c.py`, `soap_floor.py`, `soap_s3b.py`).
The measurement's own inputs are not in the repo, so its gradient scale (eps / s_typ) is inferred.

## Verdicts

| Claim | Verdict |
|---|---|
| T1: ‖Sign M‖_op ≥ (σ₁ − o(1))n | **Correct.** The witness a = f(p), b = g(q) gives a two-sample U-statistic with mean n²⟨f,Tg⟩ and sd O(n^{3/2}), so sr(Sign M) ≤ σ₁⁻² + o(1). Measured σ₁/n at t = 2..5: 0.65 / 0.53 / 0.46 / 0.42. |
| T2: σ₁(k) = Γ(k/2)/(√π Γ((k+1)/2)), Funk–Hecke λ_ℓ, N(k,ℓ) | **Correct.** Re-derived for ℓ = 1 (E\|t\|) and for k = 2 (square-wave Fourier series). Gegenbauer quadrature matches to 6 digits for k ∈ {2,3,4,5,8}, ℓ ∈ {1,3,5}, and Σ N λ² = 1 to 2e-5. |
| T3: correlated / weighted lags | **The bound holds; its sr(A) form is heuristic.** A rigorous version also covers infinitely many geometric lags: σ₁(T) ≥ √(2/π) w₀ E[z₀²/‖Dz‖] > 0, with D = diag(w). So at fixed uses per step, momentum keeps the stable rank Θ(1) at every t. Measured at t = 60: 0.267 / 0.247 (n = 256 / 1024) against ≈ 0.25. The "(1+μ)/(1−μ)·..." text is garbled. |
| T4: k = 2 kernel identity | **Correct**, by re-derivation: (1 + (−1)^J cos((2J+2)x)) / cos x. Abel summation extends it to any nonincreasing nonnegative taper, which the answer misses. NS's p_K is not monotone on the band, so the NS case is numerical only. Exact polar of the sampled Sign(M₂): sign agreement 1.0000 at n = 256 and 1024. NS output: σ₁(sgn Q₂) = σ₁(Sign M₂) to 3 digits. Step 2 / (0.2√n) = 0.69 / 0.65 / 0.66 / 0.65 at n = 64 / 256 / 1024 / 2048. ∝ √n **confirmed**. |
| Steps 1 / 2 / 5 | Reproduced. Step 1: 1.60 / 3.20 / 6.40. Step 2: 1.10 / 2.07 / 4.25 (measured 1.02 / 2.10 / 4.08). Step 5: 0.34 / 0.36 / 0.39. |
| T5: R_K(k) | **The closed form is correct**: 599 / 4137 at K = 5, k = 2 / 3, and j*_5 = 308 / 1378. Executed ‖Q‖_F² at n = 1024 → 2048: K = 2: 14.8 / 29.4 → 29.7 (pred. 15 / 30); K = 3: 48.5 → 49.1 and 139 → 146 (pred. 50 / 153), converging from below. K = 5, k = 2: 400 → 491 against 599; the n ≫ R regime is not reached at n ≤ 2048. Consistent, but not confirmed for K = 5. |
| T6: k ≥ 3 window | **Heuristic; the numbers reproduce.** K = 5, step 3: 0.43 / 0.45 / 0.60 at n = 256 / 1024 / 2048, so it rises across j* = 1378. K = 2: 1.15 / 2.27 / 3.20 and K = 3: 0.82 / 1.45 / 1.94 (∝ √n). The n = 4096 point was not checked (n cap). "Answer to target 1" mixes units: its t ≥ 3 "Θ(1) ∈ [1, 2.5]" is ‖step‖_op / 0.2, not / (0.2√n). |
| S1: step 1 = U diag(s/(s+eps)) Vᵀ, ‖·‖_op ≤ 1 | **Correct.** eigh's column signs cancel (Q_L = U D₁, Q_R = V D₂, rotated = D₁D₂S), so the step is positive with no ±. Executed: op = 1.0000 at eps ≥ 1e-8 s_typ for both spectra, n ≤ 2048. |
| S2: the cause is eigh roundoff | **Correct.** In exact arithmetic step 1 cannot exceed 1 (S1). Evidence: an SVD-basis control removes 98% of the excess (0.69 → 0.012 at n = 2048, eps = 1e-12 s_typ); the excess falls ≈ 1/eps; it is 0 at 1e-8. Executed setup: `eigenbasis_formed = FLOAT32`, so eigh runs in float64 for float64 params (the measurement) and in float32 for float32 / bf16 params; eps is the group's absolute eps (1e-12), shared by eigh(L + eps I) and √v + eps. Replica, product G: 1.03 / 1.28 / 1.69 (median of 4 seeds at 1024: 1.50; measured 1.05 / 1.30 / 2.05). **Law partly off.** The excess ≈ C u n s_max/eps holds for the product with C ≈ 1.5–1.7 (n ≥ 256), but C is 0.3–0.6 for a Gaussian G (the answer says 1.5). Seed spread is large (0.19–0.28 at n = 512). The eps threshold for excess ≤ 0.05 grows like n^0.8–1.1. In float32 the answer's floor "≳ 1e-7·n" is understated: at eps = 1e-4 s_typ the step-1 operator is still 1.9 / 3.5 at n = 128 / 512, and at 1e-8 it is 20 / 41 (dense). |
| S3: stale basis ±√(1+β₂)/(1+β₁) | **Algebra correct; numbers reproduce exactly.** Median off-diagonal \|entry\| 0.7425; op 18.64 / 38.56; ‖·‖_F/√n 8.39 / 16.80; G₂ = G₁ gives 1.000. **It is broader than stated.** It is not a refresh-window effect: at the refresh t = 11 with independent G, op is 11.7 (n = 256); with `every = 1`, step 2 is 7.5e4 (v kept in the old coordinates, as the `Rotated` docstring notes). Signal plus only 10% noise gives op ≈ 24 at steps 2–5 (dense ≈ 0.74·2√n). Whenever off-diagonal rotated noise exceeds eps, the `_flat` U Vᵀ reading is off by √n in the operator and in the entry exponent. |

## Proposed rule changes

- **A + B (SIGN_FULL_RANK, `SignOrthogonal.resolved`): accept B, with A's text.** T1 and the rigorous T3 show momentum never makes Sign(M) full rank at fixed uses per step, so resolve "auto" from `read_rank` alone and delete `SIGN_FULL_RANK`.
  - The NS finite-K window is already the general `orthogonal saturated Newton-Schulz branch` (`rank_window`); do not add a Sign-specific R_K rule.
  - Release models: undeclared counts still read "full" under `FULL_RANK_GRADIENT`, so the hidden lr stays n^-1/2.
  - Declared Θ(1) uses flip to rank-one exponents. Yet the executed step at t ≥ 3 is flat (0.35–0.45) for n ≲ 10³. So B must report the crossover, and report it as undetermined: j* for geometric weights is not derived.
  - An `ExactRank` reading stays refused.
  - Opportunity: T3 suggests sr(Sign M) ≤ (π/2)R, so Sign may keep a cap.
- **C (`lag_count_lift` hook): reject.** It is a hook for one family (CLAUDE.md's warning sign), R_K for unequal weights is not derived, and after B it is moot (lags change the constant, not the exponent).
- **D (`ENTRY_MOMENTS_SPREAD`): accept.** It needs the hypothesis "Q's sign pattern is incoherent". Counterexample: exact polar of Sign(M₂) is flat, yet sgn P = Sign(M₂) exactly, with σ₁(sgn P)/n = 0.65 against 0.054 for a Gaussian control. ADAMUON's pinned premise then follows from B.
- **E (drop `FLAT_GRADIENT_SPECTRUM` from `Rotated`'s step, keep it for eps): accept only together with H.** Apply it to `Kronecker` too, for generality: Shampoo's step 1 is also U Vᵀ for any spectrum. Update the callers `tests/test_grown_map.py:598,685-686` and `tests/test_calculus.py:456,603`.
- **F (`DAMPING_ABOVE_ROUNDOFF` at full rank): accept the direction.** The floor is eps/‖G‖_op ≳ C u n, with C read from conformance, much larger for float32. Report it as a width crossover n* (the eps base fixed, u n growing). Drop the undefined "ρ".
- **G (`DEGENERATE_EIGENBASIS`): accept.** "Changes no exponent" holds only under F.
- **H: accept, broadened.** The premise is "the gradient is diagonal in the statistics' eigenbases to within eps": signal-dominated over 1/(1−β₂) steps and the refresh window, not only the window. The noisy regime is Adam in a rotation (dense). Deriving it (full-rank `spread = 1`) is an exponent-level design choice; it is not a premise to state forever.

## Implementation order and conformance checks

1. **SOAP premises (E with Kronecker, F, G, H).** Checks:
   - Answer's #5 and #7 as written.
   - #6 restated: median over ≥ 4 seeds; excess ≈ 1/eps; SVD-basis control excess < 0.02; product C ∈ [1, 2.5]; no Gaussian C; the float32 arm > 2 at n = 512, eps = 1e-8 (here 40.5).
   - Negative control: signal plus 10% noise gives op > 0.6·2√n at steps 2–5.
2. **AdaMuon (B + A + D).** Checks:
   - #1 with equal weights.
   - #3 (0.60–0.75, verified).
   - #4 (needs n = 4096, cloud).
   - The polar-sign counterexample.
   - #2 at K = 2, 3 only (K = 5 reaches 82% of R at 2048).
   - Update `tests/test_update_norms.py` and `EXECUTED_PINNED`.
3. **Research.**
   - SOAP's noisy full-rank regime as a derived reading.
   - The spectrum of sgn(zᵀDw) for geometric lags (the Sign crossover).
4. **Lean.** T4 in Abel form, S1 at any rank, the S3 algebra, the T1 lower bound, T2 at ℓ = 1 and at k = 2.
