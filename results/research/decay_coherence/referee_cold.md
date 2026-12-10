# Cold referee of RESULT.md (decay coherence / depth write coherence)

Read RESULT.md plus `decay_reading.py` and `depth_law.py` at origin/master (now 8c5f56541d, the note anchors 878daeeac3).
Nothing run. T1, T2 and T6(d) re-derived by hand; T5 cross-checked against T2.

Verdict: T1, T2 (open loop), T3(a,b), T6(d) algebra and the Muon bound are right. The decision procedure has two real
holes (S1, S3), one statement that does not match its theorem (S2), and a T2/T5 inconsistency that P1 inherits (M1).

## MUST-FIX

M1. T2 and T5 disagree, and P1 follows the wrong one (sections 3 T2/T5, 6 P1).
- T2 assumes H3, an exogenous gradient mu + xi, so it is open loop. T5 is closed loop (curvature h restores the weight).
- With mu taken at the stationary state, as P1 demands (|mu| = lambda wbar), T2 gives
  Rr = 2B lambda wbar^2/(lr sigma^2). T5 gives 2B (h+lambda) wbar^2/(lr sigma^2).
- So P1's number understates Rr by (h+lambda)/lambda. With mu at init (T2 literally) it overstates by the same factor.
  The "((h+lambda)/lambda)^2" in T5 applies to r_1 only.
- T1 stays exact with the true S_u of u (feedback included). It is T2's H3 that does not hold for trained groups.
- Fix: state T2's label as "PROVED for exogenous gradients; closed-loop correction in T5". Re-define P1's B_P as the
  effective low-frequency noise of the step at the stationary state, or state the (h+lambda)/lambda factor as part of
  the premise. Say which curvature the engine would transport.

M2. Step 4 certifies diffusion from the base only (section 5 step 4, T6(d)).
- In the diffusive branch the engine prescribes eps ~ X^(2 e_s). Rr ~ r_f/eps then GROWS like X^(2|e_s|) and can cross 1
  at the target, so the "diffusive" premise (Rr_0 <= 1/M) is exactly what the choice invalidates.
- "Checking the base suffices" holds only for the mean-dominated branch, where Rr rises. It fails for the diffusive one.
- Fix: check Rr at the target (or use the general root of T6(d) with s, K_fl and Rr(X)), and return Undetermined when
  Rr(X_target) enters (1/M, M).

M3. Section 0 and step 2 overstate Muon (section 0 bullet 3, T6(c)).
- PROVED is only the upper bound s <= k/min(n,m). A bound does not give "Muon is NOT invariant".
- Drift needs a lower bound, which the note has only in the weak-signal APPROX (g_i ~ mu_1 theta_i) and under
  bi-orthogonally invariant noise. Real gradient noise has rank <= tokens per step and is data-aligned (open problem 4).
- Step 2's "-1 + exp(k)" for Muon is then an assumption (stated k), not a derived exponent.
- Fix: write "s <= k/min(n,m) PROVED; s ~ k/n APPROX (weak or invariant noise)". Mark counterexample 8.2 APPROX.

M4. K_a, R, K_lam, c, k and B's unit are undefined at first use (see "Symbols" below). `K_a` drives D1, T1, T2 and step 5
but is never defined. One line fixes it: E|L_T|^2 -> lr^2 U^2 K_a/(1-a^2).

## SHOULD-FIX

S1. Step 1 and P1 pass one scalar B_P into T3 and T2(d). The sign plateau erf^2(sqrt(r_f/2)) is nonlinear per coordinate,
and Adam's r_P (T2d) is not a function of B_P alone. A single number is enough only for linear P or a uniform
per-coordinate SNR. State that P1 declares a uniform per-coordinate SNR (or a per-group distribution), and that this is a
further premise for sign/Adam.

S2. Step 3 says "Decided(DERIVED)" for width and depth under the horizon reading. Section 0 and 7(ii) say width is APPROX
under P3. Either horizon is trivially regime-free (eps held, so nothing transported: then say so and drop P3 from it) or
it needs P3 (then Decided(STATED)). Pick one. Likewise step 4 "decide DECAY_EQUILIBRIUM (DERIVED, from the base SNR)":
the base SNR is stated (P1), so it is a conditional decision.

S3. T6(a) is labelled PROVED but rests on `noise_dominated`'s hard-coded A ~ sigma D^-1/2 (stated, `sde.py`, "not derived
along width and depth"). Label: "PROVED given the engine's stated scalings". Define A and the iso-horizon family where used.

S4. T1(a): "E W = -lr m/eps exactly" holds only as T -> infinity. For finite T the factor is (1 - a^T), and E W
also carries a^T E W_0. H2 (E<W_0,u> = 0) concerns |W|^2, not L, whose definition drops W_0. Say "T >> N" for (a) and
note H2 is only needed if W instead of L is read.

S5. Inputs missing from the procedure.
- The base batch B and its unit (tokens vs sequences): `DecayRun` has lr, wd and steps but no B, yet T2 needs N_s = B/(lr wd).
- The declared margin M and where it lives.
- P1's "batch's declared unit" has no engine object.
- A recipe for P1 (see Q below).
- sign convention of e_s: it is the step-share exponent (alpha - 1 <= 0), used as eps ~ X^(e_s).
- The schedule: P1/T1 are stationary, but the release uses cosine-to-10% (7(iv)). The procedure has no step that
  consumes T4(a)'s replacement.

S6. Step 6 uses rho_V "pending F1", which is CONJ. A procedure step must not depend on an unconfirmed code claim; mark it
"disabled until F1 is checked" or move F1 to the code check before the procedure. Also T8's hypotheses assume
rho_V >= c > 0 and then T8(a) "derives" Theta(1): the second is an assumption restated. H7 is not defined in the note.

S7. T8(b) normalisation: e_I ~ L^-2alpha, e_V ~ L^-2 are absolute, whereas `RUN_DEPTH_COHERENCE` normalises "per unit
factor" and assumes sum|U_l|^2 ~ L. Show that g = 2(1-alpha) is invariant to this normalisation (it should be:
s_T is a ratio), in one line.

S8. Counterexample 8.1 (loss floor / label noise) never shows Rr < 1. It shows only that the SNR read early is biased.
With vanishing limiting mean (random labels) it is a P3 failure, not a coherence failure at the base. Say which, and
give the Rr formula at the floor. 8.1 and 8.6 cite executed runs (findings_log 2026-11-24) the note does not reproduce:
add the numbers or mark them "anecdotal, not a consequence of T1-T6".

S9. 7(v), 8.3: "Rr ~ 2 x visits per memory" needs a per-visit SNR Theta(1). State it. In 8.4 "k" is the top-k
count, colliding with the rank k of T6(c).

S10. D2 (decay-coherent) drops persistence; the fixed-point reading needs P2 as well. D2 should say "MEAN-DOMINATED
(with m_t persistent over N, P2)". As written D1's MEAN-DOMINATED (E L large) does not imply "lr|m|/eps" when tau_mu < N.

S11. T3 covers "Adam with v tracking g^2". That is ambiguous: m/sqrt(v) with v = g^2 only at beta2 -> 0 is not a sign of the
filtered sum. Define it (sign of the beta1-filtered g? v = g^2 instantaneous?) or drop it.

## Symbols (undefined or ambiguous)

- K_a: used from D1; undefined (M4). K_lam (step 5): undefined; presumably K_a (1-a)/(1+a) (the theta of T1d). K_m (T4b),
  K_fl (defined). R (T1d): undefined (R^2 = E|L|^2). S_u: defined once, inside D1, as sum_d Gamma(d) over all d (two-sided);
  say so. Gamma(d) is defined only for the fluctuation u~, but "C(d)" appears with u.
- B: unit never fixed; N_s = B/(lr wd) is "samples per memory", yet 1/eps steps x B: say the unit (tokens/sequences).
- B_P vs B_simple: B_simple appears with "P = I, H ~ I" only in T2(b). A and sigma (T6a, T5): unspecified.
- k: rank (T6c), top-k (8.4), filter index (T2a). m: mean update, matrix dim (Muon), mean-gradient (T6c). c: T6(c)'s
  c is the aspect ratio presumably; the "(c)" label and the horizon constant c = eps D/B in T6(a) clash too.
- theta: D1 uses T1d's theta; Muon uses theta_i = s_i/(sigma sqrt m); s is mean share, singular values s_i, learned share
  s_T, step share e_s. mu_1 (mean singular value of normalised noise) is defined in the same line; fine, but "map slope
  mu_1^2" is the slope of s in theta^2, not of g_i.
- n*, N_beta, N_e, rho_d, rho_m, rho_tot, rho_V, rho_T, rho (exponent of X^-rho), `Rr_0`, `r_u`, `r_P`, `M`: M (step 4 margin)
  and n* (8.2) are defined only by use; n* = 2kN/K_fl is a scale, not a threshold with constants.
- e_s sign convention (S5). "Horizon reading", "fixed-point reading", `ISO_HORIZON`, `DECAY_BOX`, `Coherence.INDEPENDENT`:
  engine names, unexplained here. One sentence each, or point to the file.
- "claim (d)" in T1 check: refers to a document the reader does not have.

Definitions precise enough to implement: D1 not for NEUTRAL/intermediate (no constant), D3 yes, D2 only with P2.

## Theorems (label check, spot checks)

- T1 PROVED: a), b), c), d) check by hand. L = -lr sum a^p u_{T-1-p}: E L = -lr m (1-a^T)/eps; mean part of E|L|^2
  = lr^2 |m|^2/eps^2 = lr^2 U^2 s (1+a)/((1-a)(1-a^2)) gives K_a as written; Gamma part = lr^2 Gamma(0) K_fl/(1-a^2);
  theta in [0,1] since 0 <= K_fl <= (1+a)/(1-a). The u in {0,2} example checks (s = 1/2, K_a = 1/(1-a)). Labelled
  correctly modulo S4.
- T2 PROVED: s = r_f/(1+r_f) with U^2 = Phi^2|P mu|^2 + Psi tr(P Sigma P)/B; K_fl = (1/Psi) sum phi_k phi_l a^|k-l| (EMA
  gives (1+a beta)/(1-a beta)); Rr -> 2B/(eps B_P); finite-eps EMA threshold 1/(2(N+N_beta-1)) reproduced at both ends.
  Correct for H3, but see M1 for closed loop. The "typical LLM" corollary (N_s ~ 3e10 tokens) is arithmetic-correct but
  its premise (B_P > B) is a stated input.
- T3: erf and Mehler series check at r_f = 0 (2/pi arcsin series: rho and rho^3/(3 pi)). PROVED fine under H5.
- T4: PROVED (formula); (b) is a bound, fine; (d) is a pointer, not a theorem: relabel REMARK.
- T5: Rr_k and the ridge point check. Label fine, but see M1.
- T6(d): bound sqrt(Rr_0/(1+Rr_0)) and the quadratic for eps both re-derived (theta = s + (1-s) K_fl eps/2 at small eps).
- T6(b): APPROX is right (TP nondegeneracy), but "PROVED where marked" for T6 overall: only (a) with S3, (d) as algebra.
- T7: PROVED as martingale-difference argument; "up to O(n^-1/2)" means it is not exact: label PROVED(asymptotic).
- T8: APPROX right. Numbers 0.84 (lazy SGD) and 0.67 (sign) are unexplained: define or cut.
- T9: APPROX; the s_T -> 1 statement is exact algebra (init forgotten by q^2); keep.
- F1: CONJ, fine; cannot be adjudicated without code.

## Decision procedure

- Implementable from engine objects: steps 1 (momentum_filter, correlation map exist), 3, 5, 7.
  Not implementable as written: 2 (Muon k, X-exponent of r_1 have no source), 4 (M, B_P, base B, margin), 6 (F1).
- Step 4's "Otherwise Undetermined, crossover read like `_crossover`" is vague: say the interval of Rr at the target.
- Certifies beyond the theorems: (i) diffusive branch from the base alone (M2), (ii) "DERIVED" from stated P1/P3 (S2),
  (iii) Muon fixed-point from an upper bound (M3).

## Premises

- P1 text is exact in what it asks but gives no way to produce the number. Add one line: "measure at the end of the base
  run (or at the stationary part of its schedule): |P mu|^2 from the preconditioned gradient averaged over >= N steps,
  tr(P Sigma P) from per-sample (or microbatch) gradient variance; report B_P in the batch's unit." Otherwise the user
  cannot supply it. Also state P1 is a stationary-state premise and that the cosine tail violates it (S5).
- P1 mismatches T2 through M1. P2 matches T4(b,c). P3 matches T6(b,c) but must name P3's Muon half as
  "k declared", with an upper bound only. P4 matches T7/T8 but only after F1.
- P1 says the engine "transports" Rr; with eps fixed (horizon) nothing is transported and P1 is unused: say P1 is needed only
  in the fixed-point reading.

## Section 7 and 8

- 7(i), (iii), (iv) follow from T6(a), T8, T4(a) given S3 and the hypothesis rho_V >= c. 7(ii) follows only under P3.
  "No coefficient changes" is an engine fact (section 1), not a theorem: fine but cite the code.
- 7 Muon paragraph: sqrt(n/n0) loss of radius comes from Rr ~ 1/n inside the T6(d) bound, so it applies only once Rr < 1.
  Say "up to sqrt(n/n*)".
- 8.2 APPROX (M3). 8.3 follows from the per-visit assumption (S9). 8.5: the three bullets follow from T2(b), T3,
  slow memory; correct (1 - s = 1 - erf^2 ~ e^{-r/2}, so r_1 >~ 2 ln(1/eps) matches). 8.7: follows from T8 as APPROX; the
  four failure cases follow from T7's hypotheses.
- 8 is titled "counterexamples to the user's declaration" but 8.1 and 8.6 are not shown to be counterexamples (S8).

## Length (347 -> under 300; cut about 55)

- Header (lines 3-6): keep one line; drop "paired attempts agree" prose (-3).
- Section 1: merge to 8 lines; the `DecayRun`/`training=` exclusivity and the correlation-factor sentence go to todo (-8).
- Section 0: delete bullets 2 and 5 (repeated in T6a and F1) and fold bullet 3 into 4 (-8).
- Section 6: P1..P4 re-state the theorems in prose; shorten P1's trailing sentence and P3's second clause (-8).
- Sections 7 and 8 overlap (rare tokens, MoE experts, loss floor appear twice): put 7(v) into 8.3/8.4 only (-6).
- Section 9: items 4 and 7 (literature fetch warnings) to one line each; item 1/2 merge (-8).
- T4(d), T6(c) strong-signal and power-law bullets, T3(d): single lines or cut (they are not used by sections 5-8) (-10).
- Symbol collisions (k, m, c, s, theta, rho) cost reader time: rename in one pass (rank k -> r, matrix dim m -> d_out,
  aspect c -> chi, top-k -> topk) at no length cost.

## NIT

- Base commit hash 878daeeac3 vs origin/master 8c5f56541d: refresh.
- "Nothing was run" + "PROVED": clarify PROVED = derived on paper, not machine checked.
- Section 3 T4(b) mentions "O(1)" in K_m <= min(2N, 2 tau_int): say the constant.
- 8.3 "a fraction >~ lr wd of coherent entries already breaks K_a = Theta(1)": write ">> lr wd".
- T3(c) "2/pi as efficient": say efficiency of what (Rr).
