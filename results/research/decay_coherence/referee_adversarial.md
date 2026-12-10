# Adversarial referee: RESULT.md (decay coherence, depth write coherence)

Read-only. Code at origin/master. Re-derived by hand: T1(b)(c)(d), T2(a)(b) incl. limit and SGD form, EMA threshold, T3(a)(b)(c)(d),
T4(b), T5, T6(a)(c)(d), T8(b)(c). Verdict: the algebra of T1-T3, T6(a)(d), T8(b)(c) is correct. The errors are in what the results
are used for (sign of the SNR asymmetry, P1, T7 label, g), not in the identities.

## Verified correct (no action)
- T1(b): E|L|^2 = lr^2|m|^2/(1-a)^2 + lr^2 G0 K_fl/(1-a^2) (double sum = (1/(1-a^2)) sum_d (2-delta_d0) a^d c(d)). Gives (b), (c), (d); theta in [0,1].
  Useful identity the note omits: K_a = (1-s) K_fl (1 + Rr) exactly.
- T2: s = r_f/(1+r_f), r_f = (Phi^2/Psi) r_1; K_fl -> Phi^2/Psi as a -> 1, so Rr -> 2 r_1/eps = 2 N_s/B_P. SGD (1+a) N_s/B_simple exact.
  EMA: (1-aβ)/((1-a)(1-β)) = N + N_β − 1 exactly, but the other factor (1+β)(1+a)/(1+aβ) is 2 only asymptotically (see NIT-1).
- T3(a),(b): c_n = 2(-1)^{n-1} He_{n-1}(√r) φ(√r); C(d) formula and Parseval check (rho=1 gives 1-s) hold. (c) 2/π efficiency and threshold hold.
  (d) rho_tot = (r+rho_d)/(1+r), Sheppard arcsin: correct.
- T4(b): sum_{p,q} a^{p+q} rho_m = K_m/(1-a^2); K_m ≲ 2 min(N,τ) only for rho_m ≥ 0 (NIT-2).
- T5: OU algebra correct: wbar = h w*/(h+λ), Var = lr σ^2/(2B(h+λ)), Rr_k as stated.
- T6(a): r_1 = B A^2/σ^2 ~ B/D (sde.py:430-437 `noise_dominated`: A ~ tokens^-1/2, step noise B^-1/2), eps ~ B/D, so Rr ∝ r_1/eps invariant; R_mean/R_fl ratio √Rr invariant.
  Exposure: A at own tokens, both B_eff and D_eff scale by x: invariant. Correct as a consequence of the stated scalings.
- T6(c): E polar(G+E) = U diag(g) V^T, |g_i| ≤ 1 by bi-orthogonal symmetry (complement blocks vanish), U^2 = min(n,m): s ≤ k/min(n,m). Stein: slope μ_1^2, μ_1 = E[x] = 8/(3π)
  (quarter circle) correct; 64/(9π^2) = 0.7205 correct; at ρ→0 the slope holds for any rank (|m|^2 = μ_1^2|G|^2/(σ^2 m)). H2_b closed form limits correct (c=1).
- T6(d): θ_X = s + (1-s)K_fl ε/2, Rr0 = 2s/((1-s)K_fl ε_0) gives s/θ_0 = Rr0/(1+Rr0): band correct, monotone for EMA K_fl. Root equation
  ε² − ζ(1−s)K_fl ε/2 − ζ s = 0 re-derived: correct.
- T8(b): e_V = L^-2 (|ΣV|=Θ(1), ρ_V ≥ c), e_I = L^-2α, ρ_T = ρ_V s_T, g = 2(1−α) = −2·exp(L^(α−1)); 1 − g/2 = α, max(1/2, α) = α. Correct, and an identity (as the note says).
- Engine facts: no non-test caller of RunCoherence (git grep: none; depth_factors only `__init__.py:32`, README:50); DecayRun and training= exclusive (parameterization.py:476-478);
  `decay_correlation_factor` (step_correlation.py:50-78) sums 1+2Σ a^d f(rho_d), no plateau/K_a mean term, only experiments/wd_momentum_equilibrium.py calls it.

## MUST-FIX

### M1. The SNR asymmetry (T4(c), section 0, step 4) is false once the gradient has a restoring force
T2's hypothesis H3 (g_t = μ + iid noise, μ frozen) is open loop. In the OU model of T5 the same note proves Rr_k = 2Bh²w*²/(lrσ²(h+λ)).
Evaluate T2's Rr = 2 B μ_eq²/(lr λ σ²) at the equilibrium mean gradient μ_eq = λ wbar = λ h w*/(h+λ): it equals
2Bλ h²w*²/(lrσ²(h+λ)²). So **Rr_true = Rr_T2(μ_eq) · (h+λ)/λ**. T2 with the equilibrium SNR UNDERestimates Rr whenever h > λ (typical: curvature
on trained directions >> wd). Consequences:
- "r_1 can certify DIFFUSIVE (an upper bound on Rr)" (T4(c), section 0 "SNR alone can certify diffusion") holds only open loop. With feedback the SNR gives a LOWER bound
  on Rr: it can certify mean-domination, never diffusion (noise is damped by h, the ball shrinks to lrσ²/(2B(h+λ)), not lrσ²/(2Bλ)).
- Step 4 "Rr_0 <= 1/M: diffusive, take eps ~ X^(2 e_s), decide DECAY_EQUILIBRIUM DERIVED" is unsound under P1 as worded.
- P1 defines B_P at the stationary state and converts with Rr = r_f(1+a)/((1-a)K_fl). Wrong in the same direction. T5's closing sentence (early SNR overstates by ((h+λ)/λ)²)
  compares r_1 only; the Rr correction is (h+λ)/λ, not squared. Reconcile.
Fix: state the asymmetry per model class (open loop: SNR upper-bounds Rr; restoring force: Rr = Rr_T2 (1+h/λ) ≥ Rr_T2); P1 must read B_P of the gradient NOISE only and add the
curvature ratio, or declare Rr directly; step 4's diffusive branch needs P5 "no restoring force on the group's learned direction" or must be dropped. T1 itself is fine (it needs only the
update's covariance function; with feedback Gamma has an anticorrelated low-frequency part, S_u << G0 K_fl): the breakage is T2/T4(c)/P1, not T1.

### M2. T7 labelled PROVED, sources say approximation, and the stated hypothesis is false for trained streams
H3_a proves rho = 0 at T = 0 only (title of its section 1); H3_b calls rho_II = 0 "DERIVED UNDER APPROXIMATION: width-limit DMFT". RESULT.md T7 says PROVED and defines I_l in D3 at the
trained stream ("stream drift included"). Hypothesis "reads measurable in the past" fails after training: earlier blocks' trained weights (hence x^{l'-1}_T) depend on the init W_{l'}^0 through the backward pass,
so E<I_l, I_l'> ≠ 0 at O(lr) (this is the I-V cross family of H7, which T8 lists as unproved). Fix: T7 = PROVED at T = 0, APPROX at T > 0 (fold into H7); T8's "rho_T = rho_V s_T + O(cross)" then rests on both.

### M3. g = 2(1−α) (T8(b)) omits the decay retention; derived g is not the engine-relevant one
T9 says e_I(T) = q² e_I(0), q = (1−lr wd)^T = e^{−c}. Then s_T = e_V/(q² e_I + e_V) and the power law needs L^-2(1−α) << q², i.e. L >> e^{c/(1−α)}.
For c = 3, α = 1/2 that is L >> 400; for c = 10, L >> 5e8. In the depth range that matters s_T ≈ Θ(1), rho_T ≈ rho_V (effective g ≈ 0), so replacing the asserted g by 2(1−α) (section 5 step 6, section 0)
would be wrong exactly where the horizon decay is large. Fix: g_eff from s_T(L) = e_V/(q² e_I + e_V), state the asymptotic range, make P4's "s_T asserted" explicit about q, and do not present "g derived" as removing an assertion; it moves the assertion to c.

### M4. "Regime-free: Decided(DERIVED)" (step 3, section 0, section 7(i)) must carry its premises
T6(a) is a corollary of `ISO_HORIZON` / `noise_dominated` (A ~ σ D^-1/2 asserted by the user, sde.py:139, :430), not a derivation from the graph. Width (exp(r_1)=0) is P3 (APPROX), depth is H_inv (not derived; sde.py:496 text
"not derived along width and depth"). Recording these as DERIVED violates CLAUDE.md "assumptions explicit". Fix: Decided only relative to the named Stated (ISO_HORIZON; P3; H_inv); the horizon reading
is regime-free unconditionally (T6(d)), the others are conditional. Section 0's "no premise is needed there" is an overclaim (premise = ISO_HORIZON, already asserted).
Also "DECAY_EQUILIBRIUM can be dropped" (7(i)): what T6(a) shows is Rr (hence K_a = (1−s)K_fl(1+Rr)) invariant on the family; DECAY_EQUILIBRIUM wants K_a = Θ(1) bounded: true, but only because Rr is invariant AND finite; say so.

## SHOULD-FIX

### S1. Stationary limit T→∞ presented as the result; the engine works at finite horizon c = lr wd steps
T1(a) "E W = −lr m/ε exactly" holds only as T→∞ (E W = a^T W_0 − lr m(1−a^T)/ε). At finite T, Rr_T = Rr_∞ (1−q)/(1+q), q = e^{−c}: at c = 1 the Rr thresholds move by 2.2x, c = 3 by 1.1x. The engine's own `DecayRun`/`holds_at`
(decay_reading.py:~190-205) exists because q is not negligible. Stationarity (H1) is also inconsistent with a run of only c e-folds and a cosine lr (T4(a) covers the latter, but T2/T3/P1 do not).
Fix: carry (1−q)/(1+q) into T1(c), T2(b), P1 ("stationary state" -> "state at the horizon"), or require c >= 3.

### S2. D1 "equivalently" is wrong in general
Rr -> 0 gives K_a = (1−s)K_fl(1+Rr) ≈ (1−s)K_fl; this is Θ(1) only if K_fl = Θ(1) (fails for slow memory, K_fl ~ 1/ε). And Rr -> 0 needs s = o(ε K_fl), not s = O(ε) (O(ε) is NEUTRAL, Rr = Θ(1)).
Fix D1: DIFFUSIVE iff s = o(ε K_fl); K_a = Θ(1) additionally needs K_fl = Θ(1). Same in D2/section 0.

### S3. P3 drops the hypothesis that makes the Muon bound true
T6(c) is proved only for G constant over the memory and bi-orthogonally invariant noise. P3's last sentence states "its mean share is at most k/min(n,m)" unconditionally. Real minibatch noise is data-aligned, low rank
(tokens per step q) or anisotropic (open problem 4): then U^2 < min(n,m) and the bound reads s ≤ k/rank, with s = k/(k+q) for disjoint support (the note's own T6(c) last line), which can exceed k/min(n,m). Add "noise bi-orthogonally invariant, full rank" to P3,
or replace by s ≤ k/rank(polar(M)). The invariance hypothesis is not realistic for token-gradient noise; label the width conclusion APPROX, not PROVED bound, in section 0 ("NOT invariant (PROVED)").

### S4. F1 is stronger than the evidence, but the code reading supports its direction
depth_law.py docstring (lines 3-10) states the maximal-update condition puts the per-block change at Q(L)^-1/2 with Q the WHOLE-write Gram, and `depth_factors` interpolates every coefficient (lr, eps, decay) by one rho
(`DepthFactor.at`, `_transfer`). rules.depth_coherence (rules.py:275-284) maps `Assumptions.depth_coherence` to the SHARED/LOCAL/PROP_GROWN channels, i.e. the blocks' own update-built changes: learned writes V_l, not I_l+V_l.
So the code does use one ratio for objects F1 says have different ratios. The direction (lr ~ L^(α−1), Depth-μP (1/2,1/2), tp6.md Claim 7.2 at docs/papers/tp6.md:147: α+γ<1 unstable) is consistent. What is unverified: the actual e_ind/e_coh of lr from `derive`
(needs running; I did not). Keep CONJ, but state the falsifiable check: `depth_factors(...).factors[(hidden, "lr")]` at RunCoherence(1/L-like) should equal L^(α−1)·const if F1; and note TRAINED_DEPTH_COHERENCE's wording (assumptions.py:977-982) is false at α<1 as worded (rho_T → 0), so the engine's default
derivation rests on a premise whose text the note itself refutes. That is a wording fix with a real consequence and deserves its own todo item, not only a sentence.

### S5. Hidden coupling to the engine's own base ratio
`noise_dominated` fixes A/σ = 1/2 "in absolute units" (sde.py:437). With B = D = 1 there, r_1 = 1/4 and eps = c, so the engine's own convention implies Rr_0 = 1/(2c) (c = lr wd steps): diffusive/neutral for c >= 1. The note says the engine "does not decide" the regime
and introduces P1 as a second source of the same number. State explicitly that P1 overrides the 1/2 convention (unit convention, not physics), or the two inputs conflict.

### S6. B_P is not B-independent for Adam
T2(d): P = diag(1/√(μ_i² + σ_i²/B)) so B_P (hence "r_1 = B/B_P") depends on B; r_P = Σ r_i/(1+r_i) / Σ 1/(1+r_i) is not ∝ B beyond weak signal. T6(a) invariance (r_1 ~ B/D) then needs the weak-signal limit r_i << 1 (noise dominated), which `noise_dominated` asserts; say so, and P1's "declared value in the batch's declared unit" is only meaningful there.

### S7. Section 5 is a soundness-critical decider written as a Python-style procedure
CLAUDE.md: soundness-critical decision procedures are written once in Lean and certified. The steps (margin M, Rr_0 thresholds, crossover n*) must be certificate-checked rows (LP/rule instance + stated premises), with the premises P1-P4 as the stated facts; otherwise the "Decided(DERIVED)" records are uncertified. Add one sentence; also "s K_lam = O(1)" (step 5) uses an undefined symbol (K_lam).

### S8. Muon consequence for the engine is overstated
Section 7 "loses up to sqrt(n/n0) of the decay radius": the engine uses the fixed-point reading only where the step share < 1 (depth, granularity; decay_reading.py:~65-79,206), not along width. Under the horizon reading the Muon width effect changes the
learned part's size relative to the init but not any coefficient. Say which coefficient changes (none today) or drop the sentence from the "what the theory adds" list.

## NIT
1. T2(b) EMA threshold "r_1 >= 1/(2(N+N_β−1))" is approximate (factor (1+β)(1+a)/(1+aβ) -> 2 only for a, β -> 1); write ≈. Exact: Rr = r_1 (N+N_β−1)(1+(a+β)/(1+aβ)).
2. T4(b) "K_m <= min(2N, 2τ_int)" needs rho_m >= 0 (else K_m can be smaller; bound still true for 2N but 2τ_int is not an upper bound if rho_m changes sign); "up to O(1)" -> "up to a factor 2".
3. T3(e): the docstring of `decay_correlation_factor` already says "a mean adds a lag-independent rho_d, and K_a grows like 1/(1-a)"; the omission is documented, not hidden. Present as "documented limitation; K_a wrong when s >> ε", not as a finding against the code.
4. T1(a) "exactly" -> "in the T→∞ limit" (S1).
5. T6(c) "Rr ~ 2kN/(nK_fl)" is leading order only (needs s << 1; exact s/(1−s)).
6. T6(a) "at fixed or slow (1−β ~ ε) memory": invariance is to leading order in ε; at ε = Θ(1) (large B/D) the finite-ε forms differ.
7. Section 0 says "Paired attempts agree on every result"; M2 (init rho label) and the sign of the "executed failure" arithmetic (H3_b) are approximations in the sources: tone down.
8. T8(e) "implied rho_V (0.40-0.50) flat" is arithmetic on a logged table; label as consistency check, not evidence (it is derived from rho_T and s_T, themselves model-dependent).
9. Literature (section 9.7): quotes via a summarising fetch; the Kosson / Wang-Aitchison attribution in section 9 item 7 is unverified against docs/papers (adamw_wd.md is Wang & Aitchison arXiv 2405.13698; I did not find Kosson there). Keep as "unverified".

## Bloat
RESULT.md is 347 lines over 2269 lines of sources; CLAUDE.md wants short docs. Section 0 duplicates sections 3-4 and 7; sections 7 and 8 repeat each other (rare-token, MoE, Muon appear three times);
T3(d),(e), T4(d), T6(c) constants for strong signal and power-law spectra, and the per-theorem "Check" bullets can go to the source files. Target about 150 lines: statements, labels, premises P1-P4 (with M1-M3 fixed), one counterexample list.

## Answers to the specific questions
- Stationarity (T1) vs regimes: T1 is an identity for any stationary covariance (including feedback); T2/P1 are not (M1); finite horizon matters (S1).
- "Mean-dominated + s invariant holds the radius": yes (T6(d) band re-derived), but only with fixed K_fl, fixed beta (slow memory breaks s invariance, as noted), and R meaning the learned part; the retained init (q) is outside it.
- T6(a) and own-batch convention: yes, it relies on A being read at the parameter's own batch/tokens (that is how exposure cancels); this is the `schedule` convention and fine, but it is a stated premise (M4).
- Muon invariance for minibatch noise: not realistic (S3).
- F1 vs code: partially supported (S4); not confirmed (I did not run `derive`; `git grep INDEPENDENT` shows only `rules.depth_coherence` routing it to SHARED/LOCAL/PROP_GROWN channels).
