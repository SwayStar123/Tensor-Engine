# Referee report: P450 round 2 / F (`round2/F_rates.md`)

Referee scripts: `P450/scripts/round2/ref_f/` (`rate_growth_check.py`, `lemmaE_check.py`, `onset_ref.py`,
`kappa_init.py`, `onset_deep_ref.py`, `meanfield_check.py`). I reran all four author scripts. Every number in the answer
reproduces exactly (same seeds): the Prop 1.3 table, both onset tables, the E sech⁴ / E tanh² constants, and the AEC numbers
1.425 / 0.406 / 0.208 and 223.8 / 830.3 / 3258.1.

Lean citations checked by grep. They all exist with the stated content: `netsor_master_rate` (Master.lean:309, hypotheses
`PhiReg`, `PivotOK lam … (usedLater …)`, `|thetaStarG| ≤ Θ`), `netsor_mlp_t_steps_rate`, `netsor_measurable_master_rate`,
`CvI`, `netsorGenM_master_I`, `encoded_scalar_rate` / `encoded_vector_rate`, `integral_centered_pow_le_of_lipschitzWith`
(‖f − Ef‖_{2r}^{2r} ≤ (rK)^{2r}, r ≥ 1), `opNorm_bad_le_subG` (‖W/√n‖ > 8√c w.p. ≤ (81e⁻⁸)ⁿ), `opNorm_I`, and
`resampleGen_law` (any forward and transposed uses, no nondegeneracy).

---

## MUST-FIX

**M1. Cor 3.5 and verdict row 3 ("T1b Thm 2.3 holds with only (C1) and (C2)", "unconditional there").** Thm 3.1 proves
AEC only under (P), (ND) and (NA_K), with (BB) at each fixed u. T1b Thm 2.3's step 2 also needs the pointwise limits
Θ_n(u) → F(u). So the corollary as written claims more than is proved:
- (ND) is a new hypothesis, not one of T1b's. It fails at stationary points, by the author's own Prop 1.3(b).
- (P) is (MB) for polynomial φ, which is OPEN (P450.md §6, L11).
- NA must hold on all of G.

Corrected Cor 3.5: in class 𝒞, under (P), (ND), and NA_u with (BB) at each u ∈ G, T1b Thm 2.3 holds without its AEC
hypothesis. Polynomially growing PL maps are allowed *after* the read. For polynomial φ *before* the read, the result is
conditional on (MB). Replace "unconditional" in the verdict table and in summary line 7 with "AEC-free, under T1b's
black box and (ND)".

**M2. Prop 1.3 / verdict row 1 / summary line 2: "A_K ≥ 10^{13K²}" is false as stated.**
- The port is verbatim. I checked every definition used against `Defs.lean`: `qAdd`, `qMul`, `qSum`, `qSmul`, `qMax`,
  `qComp`, `qCompQ`, `gm`, `rLLN`, `rDiag`, `rAdd`, `rSum`, `rMul`, `rInv`, `rSqrt`, `rMax`, `rScale`, `rUnion`, `iBd`,
  `qRowA`, `qRowGam`, `qNewG`, `qInp`, `qRes`, `qNewD`, `qSt`, `qGram`, `qZd`, `qHs`, `qMom`, `rChol`, `rPar`, `rTest`.
  All match, and the table reproduces.
- But log₁₀A_K/K² at the author's own parameters (σ = 1, L_φ = 1, Θ = 1, λ = ½, cm = 2) *decreases* with K: 13.10
  (K = 10), 12.91 (20), 12.82 (30), 12.77 (40). It drops below 13 at K ≈ 13–14 (`rate_growth_check.py`).
- The value is also parameter-specific: 15.4 at Θ = 2 (K = 40), 12.6 at σ = 0.01, 10.4 at (λ, cm) = (1, 1), and 8.5 at
  (Θ, λ, cm) = (0, 1, 2). Note that λ = ½ with Θ = 1 is admissible only if every limit pivot is ≥ 1, because Θ must bound
  the inverse pivots.
- The K² growth itself is right, and stronger than stated. The condition "γ := 4(Θ+1)|σ|L_φ > 1" is unnecessary: the
  qSum term of `qNewD` gives L(qSt(k+1)) ≥ 4(Θ+1)² min(k, cm)·L(qSt k) ≥ 4·L(qSt k) for k ≥ 1, whatever σ is. With
  A_{k+1} ≥ (16/λ²)L(qGram k)²A_k (verified), this gives ln A_K ≥ 2K² ln 4 − O(K) for every admissible parameter set
  (σL_φ ≠ 0; the parameters enter only the O(K) term).

Fix: state "ln A_K ≥ 2K² ln 4 − O(K) for all parameters; log₁₀A_K ≈ 13K² at (1, 1, 1, ½, 2) for K ≤ 12 (12.8 at K = 40)",
and the window as K = O((log n)^½). Also, the comparison "better than the log log n window T3 quotes for polynomial φ"
sets a Lipschitz-φ computation against a polynomial-φ claim. For polynomial φ the repo's degree recursion (`qCompQ`:
g ← g·c.g) gives the double-exponential window too. Say "for Lipschitz φ".

---

## SHOULD-FIX

**S1. Thm 2.2, event E_n.** With R = 8 max(1, |ξ|), B_{R/2} needs ‖W_l‖ ≤ 4 max(1, |ξ|). The cited
`opNorm_bad_le_subG` gives only ‖W_l‖ ≤ 8 (c = 1). Take R = 16 max(1, |ξ|). Only constants change.

**S2. Thm 2.1 (S): "f₀ ≠ 0 a.s." is never verified in Thm 2.3, and is not needed.** It can fail at finite n for
atomic v₀ and some φ. P(f₀ = 0) → 0 already follows from √n f₀ ⇒ ζ with P(ζ = 0) = 0 (portmanteau on {|x| ≤ δ}). Drop
the clause, or replace it by "w.p. → 1". Also, Thm 2.3's statement omits "for ε ∈ (0, ε₁]".

**S3. "ε ≤ ε₁ is necessary" (Thm 2.1, hypothesis status).** The deep-linear runs show only that *some* upper bound on ε
is necessary. ε₁ is a proof constant. My independent rerun (n = 512, 30 runs each) gives 25 / 5 / 0 non-escapes at
ε = 0.3 / 0.1 / 0.05, against the author's 26 / 5 / 0. Rephrase as "a small-ε restriction is necessary".

**S4. The deep-linear onset numerics are mostly outside the regime |f₀| ≪ ε.**
- At n = 256, n^{−½} = 0.0625 > ε = 0.05, and the mean τ is 1.95. At n = 1024 the margin is small.
- The mean τ at n = 4096 (3.95) is below the mean at n = 1024 (4.05), although ½ ln 4/ln 1.5 = 1.71 more steps are
  predicted. This is f₀ sampling over 20 runs: the τ − pred column is fine.
- `onset_deep.py` (ε = 0.01) is listed but not reported, and it is uninformative: τ is mostly 0 there.
- My implementation (`onset_deep_ref.py`, L = 1, all layers trained, implicit rank-one updates, κ* = 2.5, ε = 0.05)
  gives τ − ln(ε/|f₀|)/ln r = +0.65 (sd 1.04, 200 runs) / +0.72 (0.93, 60) / +0.30 (0.33, 16) at n = 1024 / 4096 /
  16384, with no non-escapes. This is consistent with Thm 2.2. I suggest replacing the row.
- (K) check: √n·sd(κ_n(θ₀)) = 4.76 / 4.51 / 4.83 at n = 256 / 1024 / 4096, with mean 2.50. P(κ_n < 2) = 3.5% at n = 256,
  so most of the 17/200 small-n non-escapes are self-stabilised runs, not κ_n < 2 draws.

**S5. Thm 1.1 / Cor 1.2 / Thm 4.1.**
- Thm 1.1 is the classical synchronous-coupling propagation-of-chaos bound (Sznitman; the e^{CT}/√n mean-field bounds
  of Mei–Montanari–Nguyen). This is my recollection, unchecked. It should be credited, not presented as new.
- Cor 1.2's "μP SGD" is full-batch GD.
- Thm 4.1 inherits (A1)–(A2) *uniformly over supp ν*, and needs M_t bounded uniformly over the empirical data. For the
  committee machine that means bounded data, |ξ| ≤ R a.s. State this as a hypothesis (*for convenience*).
- The math checks: my rerun (`meanfield_check.py`, tanh, d = 2, P = 3, k = 8) gives √n·e_k = 0.67 / 0.93 / 0.83 at
  n = 10³ / 4·10³ / 1.6·10⁴. This is n-stable and far below the bound of 391.

**S6. Thm 3.1, necessity of (NA_K).** The cited y₂ = y₁ + n^{−1/4}w example is listed as not re-refereed (P450.md
§8). It also concerns T1b's in-law conclusion, not AEC. Use the direct example instead: p = 1, b ≡ 1, c ≡ 1, so
Θ_n(u) = avg y(u) = sign(u), and AEC fails on every K ∋ 0.

**S7. Lemma 3.3 / proof of Thm 3.1.** State that u enters the continuation *only* through the read. The claim that
everything depends on u only through σ(u) needs this. For example, u must not be fed in as a scalar.

**S8. Scope of class 𝒞.** "Covers B = 1 loss-factor degeneracies, H_sym gates, Ex 2.4, Lean A2/A3" holds for the
*reads*. Their natural continuations (further training steps) reuse W after the read and are outside single-pass.
Say so, so that Cor 3.5 is not read as covering multi-step training after the degenerate step.

**S9. Remark (trained readout) after Cor 1.2.** The exp(O(k²)) comes from the global a-priori bound |v_t| ≤ (1 + η_v)^t,
which is a property of the method. With bounded v₀ and localisation on {|χ_s − χ̄_s| ≤ 1}, the per-step constant is
1 + c|χ̄_t|(1 + Σ_{s<t}|χ̄_s|). This gives C^k whenever the limit's loss factors are summable (converging training), and
exp(O(k log k)) when they are only bounded. "OPEN in general" is fine, but give this reason rather than leaving it
implicit. The k^{k/2} moment heuristic for Gaussian v₀ is unproved and should be marked as such.

---

## OK (checked)

- **Lemma E.** Every step was checked: the induction, the double sum Σ_{s<t}Σ_{s′≤s}|x_{s′}| ≤ ερ²/(ρ−1)², and the
  log-Lipschitz bound with both moduli ≥ ρ. An adversarial numerical test (`lemmaE_check.py`: 2·10⁵ random instances,
  multipliers at both extremes) found 0 violations, with max(lhs − rhs) = −0.005.
- **Thm 2.1.** Correct. The bound ||m_t| − r| ≤ a_n + 2bΣ_{s≤t}|f_s| is conservative, a_n ≤ (r−1)/4 holds w.p. → 1,
  τ = O_P(ln n) gives τa_n → 0, and the O(1) term is deterministic. κ* > 2 is necessary. The "rate for convenience"
  remark (replace r by r_n) is correct if r_n is bounded away from 1 w.p. → 1.
- **Thm 2.2** (apart from S1). Checked:
  - (S) is exact: √n f₀ = |h_L|_n Z.
  - The NTK formula is correct. The formula and a finite-difference first-order coefficient agree to 6 digits
    (2.238391 vs 2.238391, `onset_ref.py`).
  - The multilinear remainder b₁ and the movement bound are correct.
  - No Master Theorem beyond the init LLN and the operator norm is used. Item 2 indeed does not need item 1.
- **Thm 2.3.** The Taylor remainder bound is correct, including the (|v_i| + c_v‖φ‖)v_i² term from v′. The drift bounds
  |v_t − v₀| ≤ 1 and |a_t − a₀| ≤ c_u‖φ′‖S_t(|v₀| + 1), and |κ_n(θ_t) − κ_n(θ₀)| ≤ CS_t n⁻¹Σ(1 + |v₀|)³, are correct.
  Ev⁴ < ∞ gives (K). An independent check with explicit u_i ∈ ℝ³, |ξ| = 1.3, Rademacher v and r = 1.8 gives
  τ − ln(ε/|f₀|)/ln r = +0.505 (sd 0.28) / +0.499 (0.29) at n = 10⁴ / 10⁵. That is n-stable, which confirms the
  a-coordinate reduction.
- **Remark 2.4 and §2.4.** Correct as stated. §2.4 is honestly OPEN, and the conditional ε_n ≍ 1/√ln n,
  τ = ½ ln n/ln r − ln ln n/(2 ln r) follows from Lemma E with b = O(√ln n). The (O2) count is labelled heuristic.
- **Prop 1.3(b).** Correct. `PivotOK` requires p ≥ λ for every reused use. At a stationary limit, W₀ meets the same limit
  vector at every step, so the later pivots are 0. "Pivots decay geometrically near convergence" is a heuristic; label it.
- **Lemma 3.2.** Correct. The clamp h ≥ 1[s ≤ 0], h ≤ 1[|u·b| ≤ ρ|b| + ρ²], and the u.s.c. + Dini argument with
  (NA_K) all hold.
- **Lemma 3.3.** Correct. The sign vector is fixed by the flat V and the region in V. There are ≤ Σ_{j≤p}C(n, j) flats
  and ≤ Σ_{j≤p}C(n, j) regions (2Σ_{j<q}C(n−1, j) ≤ Σ_{j≤q}C(n, j)), so ≤ (n+1)^{2p} patterns.
- **Lemma 3.4.** Correct. G is n^{−1/q}-Lipschitz for q ≥ 2. The Lean bound (kK)^{2k} with k = ⌊n^{1/q}/2⌋ gives
  ≤ 2^{−2k} (k ≥ 1 needs n ≥ 2^q). The union bound over ≤ 2(n+1)^{4p} vectors vanishes.
- **Thm 3.1.** The induction is correct, and it closes T1b's gap (ii): L^q of every order after each fresh Gaussian
  comes from the L² input norm off an e^{−cn^{1/q}} event. Single-pass makes d(u) 𝓕*-measurable, and the E_W / Π_Y
  parts are finite combinations with (ND)-bounded coefficients. The numerics reproduce.
- **Thm 4.1 / Cor 4.2** (apart from S5). Correct: z^∞ is data-free, so the data average is an iid average with
  variance N_t²/P, and |χ̄_b − χ^∞(ξ_b)| ≤ L_ℓL_gE_z|Δ|. γ = 1 iff M_k > 0, and the upper bound max(½, 1 − 1/(2c))
  follows from rms(S)/s̄ = P|S/P|_n/s̄. The lower bound under a zero is correctly left OPEN.
- **Ex 4.3.** Exact. Monte Carlo gives Var Q_w = 4.86·10⁻⁵ against (P−1)/(P²n) = 4.90·10⁻⁵ (n = 400, P = 50).
- Literature from memory (Rush–Venkataramanan) is flagged as unchecked and used nowhere. That is fine.

---

## Corrected verdicts

| Item | Verdict |
|---|---|
| 1 | **OPEN** for n×n programs (unchanged). **PROVED:** Thm 1.1 / Cor 1.2, classical propagation of chaos (credit it). Repo constant: ln A_K ≥ 2K² ln 4 − O(K) for all parameters, and ≈ 10^{13K²} only at the computed parameters for K ≤ 12 (M2). Pivot obstruction (Prop 1.3(b)): PROVED. |
| 2 | **PROVED:** Thms 2.1, 2.2 (fix R, S1), 2.3 (fix (S), S2), and Lemma E. Deep nonlinear: OPEN. Replace the deep-linear numerics row (S4). |
| 3 | **PROVED:** Thm 3.1 under (P), (ND), (NA_K). Cor 3.5 holds only with (P), (ND), NA on G and (BB) at fixed u listed (M1). It removes AEC; it does not remove T1b's black box, and it is conditional on (MB) for polynomial φ before the read. Matrix reuse after the read: OPEN. |
| 4 | **PROVED:** Thm 4.1, Cor 4.2 (two-layer, full batch, bounded data or uniform constants, S5). Ex 4.3: PROVED (exact). Deep: OPEN. |

## Summary (10 lines)
1. All author numerics reproduce exactly; every cited Lean name exists with the stated content; the rTest port is verbatim.
2. M2: "A_K ≥ 10^{13K²}" is false as stated: log₁₀A_K/K² falls to 12.77 at K = 40 and depends on the parameters (8.5–15.4).
3. M2 (cont.): the K² growth is unconditional, ln A_K ≥ 2K² ln 4 − O(K); drop the "γ > 1" condition; window O(√log n).
4. Thm 1.1 / Cor 1.2 / Thm 4.1 / Cor 4.2 are correct but classical (credit them); Thm 4.1 needs constants uniform over supp ν.
5. Lemma E and Thm 2.1 are correct (2·10⁵ adversarial tests, 0 violations); item 2 truly needs no quantitative Master Theorem.
6. Thm 2.2 is correct up to the constant R (opNorm lemma gives 8, not 4); Thm 2.3 is correct; (S)'s "f₀ ≠ 0 a.s." is unneeded.
7. Deep-linear numerics are mostly outside |f₀| ≪ ε; my n ≤ 16384 run confirms Thm 2.2 (τ − pred = +0.30 ± 0.08).
8. Thm 3.1 (AEC, single-pass sign continuations) is correct: pattern count, e^{−n^c} tails and union bound all check.
9. M1: Cor 3.5 omits (ND), (P) ((MB), OPEN for polynomial φ) and NA on G; "unconditional" must go.
10. Verdicts stand with these fixes: items 2–4 PROVED in the stated scopes, item 1 OPEN; no REFUTED claims found.
