# P485 referee (Opus, 2026-12-15): `results/pro_answers/P485_feedback_forward_tolerance.md` (pro-answers d8dcf54f1e)

Checked against master f02e6ebbd2 (`wt-rev-thm3/.../DyckTracking/`), P483/P484 + referees, `landing2_plan.md`.

## Bottom line

The answer is sound. Both G1 corrections are real. Correction (i), program order, has a valid counterexample. Correction
(ii), keeping the coefficients, is valid against the prompt's and the plan's cap `min(rθ, 1/(2ρ^c))`. The landed
`ChkSetup.small` and `lev` already keep the coefficients (`ε·Bsm·ρ^csm ≤ 1`, `coef·ε ≤ 1/(2ρ)`). The defect is only in
the plan's `Sched.cap`, and in the fact that `chkSetup_of_poly` is pinned to ε = ν^{-3/8}. Every verdict is ACCEPT or
ACCEPT WITH FIXES. There is no REJECT. Three findings the answer misses matter for the Lean:
- **(F1) Build `ChkSetup` once at the cap**, with two tolerances, and use it at every `e ∈ [ε₀, ē]`; this removes the
  plan's upward `ChkSetup.mono` and its per-step re-proof of `gap`.
- **(F2) `Branched` is false globally for L > 0.** Theorem 3′ over all profiles cannot use `Branched` for `N = id`
  (the landed L = 0 proof gets it from `branched_of_subsingleton`). Partition by live/dead pattern, as in §9.1.
- **(F3) The inactive radius is missing from the landed `Admissible`.** `Reusable` has `PolyJet`/`PolyLip` but no
  inactive-radius field. §9.3 shows Theorem 3′ is false without one.

## Verdicts

| Item | Verdict | Notes / fix |
|---|---|---|
| G1 overall (Thm 7.1) | ACCEPT WITH FIXES | Fixes (i), (ii) below. Lean form per F1. |
| G1 corr. (i), program order (§7.1–7.2) | ACCEPT | Counterexample checked. (59) and (60) are right and complete, because `time` is `Monotone` (`BorelFeedback/Program.lean:26`). |
| G1 corr. (ii), coefficients (§5.7) | ACCEPT | The counterexample is valid against the coefficient-free cap. The landed `ChkSetup` already has the form; the plan's `Sched.cap` does not. |
| G1(a) homogeneity | ACCEPT | Already true in Lean: `ChainPkg.Claims` is `∀ ε` with B_k, c_k fixed by `exists_consts` first. |
| G1(b) weakening | ACCEPT | The "other hypotheses" are listed below. |
| G1(c) displacement | ACCEPT | Same as the plan's `poly(ρ)(Δ/rθ)·span`. With `cubeJ`, the 1/rθ even cancels; see below. |
| G1(d) thresholds/gaps | ACCEPT | `floorThr` and `gapErr` are ε-free in Lean. `gap`'s validity needs `lev` at the tolerance used. |
| Theorem 3 (D_R) | ACCEPT | Under the closed-centre dichotomy, with an existential ν₀(ε). B = K_s + ν₀^s. |
| Theorem 3′, size ρ/min(1,rθ) | ACCEPT | §9.3 counterexample checked. Needs F2 and F3. |
| G2 one θ block | ACCEPT | Only the optional (57), (59) and the "evaluation error alone" after (61) are off-diagonal. |
| G3 (§2.1–2.2) | ACCEPT | Density bound is fine with no bound on the means. The UI step is just Cauchy–Schwarz with the 4th moment. |
| G4 / Prop 2.4 / §403 | ACCEPT | FHyp must carry the closed-centre `Active ∨ Inactive` on `actLeb act`, not `Branched`. |
| §6 null set, row AC | ACCEPT WITH FIXES | Needs `lawAt ≡ actLeb` per profile (ρ form), not only on D_R. |
| §8.1 fifth chain | ACCEPT | `good_error` (PopRate) is the population ladder with an `ε·ν^{1/16}` term. Moments and the observable must go through `test_close`. |
| §8.2 probability | ACCEPT | The `Chk` event is ε-free. Only the deterministic `ChkSetup` changes. p = 2K+2+L enters `floorCap` only. |
| §8.3 uniform convergence | ACCEPT | Uses a common modulus over the compact closure on D_R, plus monotonicity. |

## G1 corrections in detail

**(i) Program order.** Example: θ₁ = Ave Z ~ N(0,1/ν), θ₂ = |θ₁|^{1/2}, θ₃ = |θ₂|^{1/2}, ω = √·, ρ = 1. The prompt's
block formula applies every map of time 1 to `C e₀`. So e₁ = O(ν^{-3/16}), while |θ̂₃ − 0| = ν^{-1/8}|G|^{1/4}.
(58) is correct, and the cap holds trivially. The failure is the missing composition ω₃∘ω₂. The plan's §1.5 Sched
("at a map e' = ω(Cθρ^{cθ} e), running max") is ambiguous. It is right only if `e` is the running value after every
earlier scalar.

(59) is complete:
- Moments read records weakened to the running e, and earlier scalars with error ≤ e (monotone).
- Maps read θ_{<ℓ} with sup-norm conversion factor 1.
- A vector step leaves e unchanged.
- Gates read θ with time ≤ k, so the record of step k is at e(after all scalars of time ≤ k).

`time` is monotone, so index order on `Fin L` is execution order. The recursion can therefore run over ℓ:
τ₀ = ε₀ and τ_{ℓ+1} = F_ℓ(τ_ℓ). The vector tolerance is ev k = τ_{#{ℓ : time ℓ ≤ k}}. (60) is the same thing.

**(ii) Coefficients.** The gate 1−4θ at θ* = 0 has q = 1 and ρ = 1. With Φ(x) = min(¼, M|x|) of a Gaussian mean,
θ̂ = ¼ w.h.p. once M ≫ √ν. Then q̂ = 0, which breaks the record's `pos` field. Yet e_end = min(¼, M C ν^{-3/8}) ≤ ½ =
1/(2ρ^c) for every c. So a cap with a bare constant 2 is insufficient. Valid.

The corrected condition, stated in Lean's own fields: for every k < K,
- `e_end · Bsm_k · X^{csm_k} ≤ 1`, the θ-extended package smallness;
- `coef_k · e_end ≤ 1/(2X)`, i.e. `lev`;
- `e_end ≤ rθ`.

Equivalently, `e_end · stepPoly_θ(k) ≤ 1` together with `e_end ≤ rθ`, with `stepPoly` as in ChkRate. Here
`Bsm_k X^{csm_k}` must dominate D′_k = 1 + XΣ_{j<k}A_j + X, the cube displacement including θ, and X·T_k.

With X = fsize = size/r and Bsm·X^csm ≥ X, the condition `e ≤ rθ` follows from the `small` field. The answer's (55)
`min(rθ, 1/(2C_sm X^{c_sm}))` is a sufficient packaging of the same thing.

Landed status:
- `ChkSetup.small : ε·(Bsm·ρ^csm) ≤ 1` and `ChkSetup.lev.1 : coef·ε ≤ 1/(2ρ)` already have the coefficient form. No
  change is needed there.
- `chkSetup_of_poly` proves them only at ε = ν^{-3/8}, from `polyBound ≤ ν^{1/16}`. It needs a free-ε
  generalisation; see S7 below.

## G1(a)–(d)

- **(a) Homogeneity.** Holds as stated, and is already the Lean quantifier order: `exists_consts`/`exists_chains_test`
  produce B, c, σ first, then `ChainPkg.Claims` quantifies over ε. Adding θ coordinates keeps this. The θ-cube
  constants depend on jets, `ctl_thetaStar` and X, never on e.
- **(b) Weakening.** `StepRecord` is monotone in ε (`slope`, `scale`, `gram`). This needs `0 ≤ B`, `0 ≤ ρ` and
  `0 ≤ span` (`span_pos`). The other fields are ε-free. Concretely, the "other hypotheses" are the arguments of
  `ChainPkg.Claims` besides `Record`:
  - `0 ≤ ε`;
  - `small` at ε;
  - `DeadFit`;
  - `LocalGood` for the 4 chains, which needs the `gap` field and hence `lev` at a tolerance the record meets;
  - `nonneg`;
  - the three plain sums ≤ ε;
  - the tagged sum ≤ ε·floorScale;
  - dead current gate ⇒ scaleHat = slopeHat = 0;
  - dead opposite ⇒ empiricalD = 0.

  With θ, add ThetaRecord(ε) for time ≤ k, the θ-cube condition, and the dead fields evaluated at θ̂ (S6). The
  answer's (47) uses per-step tolerances, but Lean's `Record` has a single ε. Use `Record.mono` with the per-step
  values weakened to the current one.
- **(c) Displacement.** Lemma 4.2/4.3 and Cor. 4.4 reproduce the plan's form `J X Δ/(2rθ)` for pivot and Gram, and
  `J^× C_path X (Δ/(2rθ)) span` for the tagged input, with the quotient (33) keeping span. Two remarks:
  - Lean's `test_close` uses one distance d for all coordinates. So the bound comes out as `p·A·B·ρ^c·d` with
    d = max(D^fit e, Δ/(2rθ)). That is the answer's weaker form.
  - Because `cubeJ` carries `(2r)^{|a|}`, the θ-axis cube derivative is 2r times the physical one. The θ contribution
    is therefore really poly·Δ, with no 1/rθ factor. The size still needs 1/rθ, but only for the cap `e ≤ rθ`, as §9.3
    shows.

  The claim "mixed order ≤ L suffices" matches `TJet`/`JReg`.
- **(d) Thresholds and gaps.** `floorThr η mL` and `gapErr` (ChkRate:50–60) contain no ε. `gapCoef` depends on
  `coef = Bρ^c`, V, q and ρ only. `gap_of_record` needs the hypotheses below; that is the qualification.
  - `hε : B ρ^c ε ≤ 1/(2ρ)` at the record's ε.
  - `hς`, which is ε-free.

## Theorem 3′ and the §9.3 counterexample

Construction: n_c = ⌈e^m⌉, n_b = m²n_c, so T* = m (the refocusing weight) and ρ = 1+m = O(log ν); H* = 0,
Ĥ ~ N(0,1/N); gate (H − e^{−T²})₊^{L+2}, zero on a ball of radius < e^{−m²} about (m,0). Then P(T̂ ≥ m/2) → 1 and
P(Ĥ > e^{−m²/4}) → ½ (√N·e^{−m²/4} → 0), so the final fresh rows are a.s. nonzero and 1{y≠0} has error 1.

Borel polynomially bounded tests are what the landed `dyck_rate_uniform` admits, so the test is allowed. (A smooth
test like y² would only see a gate² ~ N^{−(L+2)}; the indicator is essential.) X = ρ/r ≥ e^{m²} is superpolynomial in
ν, so Theorem 3′ with fsize is vacuous there. Valid. The PolyJet envelope of the gate is polynomial in ‖c‖. Fine.

Proof (80)–(83) checks: the map multiplier via `PolyLip` and `ctl_thetaStar`; C*ν^{−3/8} ≤ ½ν^{−1/8} < ν^{−κ} for
ν ≥ (2C*)^4; r^{−1} ≤ X gives the radius part of the cap.

Fixes for the Lean statement:
- **(F3)** `Admissible` needs `radius` and `inactive : pivot U n k = 0 → ∀ θ, ‖θ − θ* n k‖ ≤ r n →
  (gate U k · θ) =ᵐ[lawAt U n k] 0`, as in the plan §1.1. Landed `Reusable` lacks it.
- **(F2)** `dyck_population` needs `∀ j < K, Branched U N ρ j`. For L = 0 the proof gets it from
  `branched_of_subsingleton`. For L > 0, θ* varies with n, so `Branched` over `N = id` fails in general. Use the
  answer's §9.1 device:
  - Index families by the live pattern P ∈ 2^K, ι_P = {n | ∀ j, (pivot j = 0 ↔ j ∉ P)}. There `Branched` holds by
    definition.
  - Take maxima of the finitely many (cc, c₀, C₀, K').

## G2

P484's main chain, (56), (58), (60), (61) and (62), evaluates the free-η sup (53)/(54) only at η = θ̂ with x = x̂
(empirical) and at η = θ*, x = x* (population). The off-diagonal uses are all outside the main chain:
- (57) and (59) segment integrals, which the P484 referee already marked unused;
- the "evaluation error alone" after (61).

Lean's `test_close` already compares `emp x a (F · z)` with `∫ F · z' dΛ z'`, the same parameter on each side. So the
one-block cube (`κθ`, p = 2K+2+L) is enough. Earlier gates read only scalars with time ≤ j, which are never
overwritten, so the fitted kernel at ẑ equals the executed one. Delete nothing further from Lean (no off-diagonal
lemma exists there). Drop (57), (59) and the C^{L+1} tests from the PR notes, as the plan's §4 already does.

## G3, G4, dichotomy

- **Lemma 2.1.** The triangular Gaussian density with q_j ≥ ℓ_j has the product of (2πℓ_j)^{−1/2} as its sup,
  whatever the means. Correct.
- **Lemma 2.2.** Order of limits h → ∞ then T → ∞. DCT on the ball uses φ(u;θ*(n_h)) → φ(u;η) = 0 for a.e. u, by
  continuity (`TJet.continuousOn`). The last step is q ≤ δ² + √M₄·μ{|f|>δ}^{1/2}. Correct. M₄ needs θ* bounded on D_R
  (Prop 2.4, assertion 5).
- **Lemma 2.3.** The minorant (13) is valid ((u−m)² ≤ (|u|+|m|)², ℓ ≤ q ≤ S). J is continuous by DCT with bound h.
  Correct.
- **Prop 2.4.** Correct, given D_R ≠ ∅ and the closed-centre dichotomy. It confirms plan G5:
  `act = {j | ∃ n ∈ D_R, 0 < pivot}`.
- **§403 counterexample.** A pivot equal to θ*² = n_b/n_c → 0 is everywhere positive, so it is `Branched`, with no
  floor. The dichotomy fails at the limit centre 0. Correct.

The answer describes `Branched` as "identically zero or everywhere positive". The Lean is conditional on
`RegularLaws` and is a per-family statement. It is the right hypothesis for the ρ form, where π enters ρ, and the
wrong one for D_R. **FHyp must carry `dich : Inactive U K R k ∨ Active U K R k`** with closed centres and
`actLeb (act …)`, as in plan §1.2, and derive `region_size` from it. Lemma 2.3 also needs polynomially bounded
conditional means; on D_R this comes from (16) with refocusing ≤ R.

## §6 and §8

- **Lemma 6.1.** A countable dense subset of the closed ball, plus continuity of φ(u;·) on the ball for every u. OK.
  The plan's `common_null` signature is right.
- **Lemma 6.2.** Conditional variance q̂(1−P_ii) ≥ 1/(4X) > 0 on the successful prefix, then Fubini. OK. The empirical
  live pattern equals the population one by `pos` and the exact dead fields.
- **Fix for §6.** The null set Z comes from `=ᵐ[lawAt]` (ρ form) or `=ᵐ[actLeb]` (D_R). Moving it to empirical rows
  needs `lawAt U n k ≪ actLeb (act n)` and the converse **for every profile** under the ρ-form `Admissible`. The
  plan's `lawAt_equiv_actLeb` is stated "on D_R" only; S6 needs the per-profile version, which the same triangular
  density proves.
- **§8.1.** Confirmed in the Lean: `good_error` gives `ε + ε·ν^{1/16}·Σ stepW`. With ε := e ~ 1/log ν (a 1/|log| map
  modulus) the bound does not go to 0. Moments and the final observable must be θ-parametrised fitted chains through
  `test_close` (`theta_test_close`), whose error is `Σ(thr+ε') + p·A·B·ρ^c·d` with no energy factor. `fb_good_error`
  must not be `good_error` at ε := e.
- **§8.2.** N_F ≤ 4K+L+1 is fine (the plan's (K+1)(4+L+1) slots are looser but valid). a_new = b + d·a_old is
  h-free. `Chk ch thr En` contains no ε, so the probability bound transfers. Inside `chk_prob_rate`'s conditional step,
  the deterministic premises (ChkSetup at the cap, ThetaRecord on prefixes) must be available first.
- **§8.3.** Correct. E_r(ν) is built from the uniform M_{ℓ,R} and the common ω (finite by local boundedness on a
  compact thickening, → 0 by continuity at points of the closure). Every profile recursion is ≤ E_r by monotonicity.
  The §1.2 hypothesis "continuous on neighbourhoods" is stronger than needed: continuity at the closure points plus
  local boundedness (the plan's FHyp) suffices for (63).

## Where the answer misdescribes the Lean

- §1.1 matches `StepRecord` field for field (span = refocusSum + floorScale(outputClass k)).
- §10.6 (re-prove `gap` at a larger tolerance) is correct but suboptimal; see F1.
- §9.1 omits that the current `Admissible` has no inactive radius (F3). At master, `Record`, `ChkSetup` and `FitData`
  are still at `Usage C M 0`. The links use the P482 name (cosmetic).

## For the Lean (stage S7)

Notation:
- X = `E.ρ i.val`, taken as `fsize` = size/r (ρ form) or the D_R bound.
- ε₀ = ν^{-3/8}.
- `θerr x ℓ := |thetaHat x ℓ − θ* x.i.val k ℓ|`.

```lean
-- (1) weakening
lemma StepRecord.mono (hB : 0 ≤ B) (hρ : 0 ≤ ρ) (he : ε ≤ ε') (h : StepRecord B c ε ρ t y) : StepRecord B c ε' ρ t y
lemma Record.mono (hB : ∀ j, 0 ≤ B j) (hρ : 0 ≤ ρ) (he : ε ≤ ε') : Record B c ε ρ tt x → Record B c ε' ρ tt x

-- (2) F1: ChkSetup with two tolerances (landed = the case ε₀ = ε̄); replaces the plan's ChkSetup.mono
structure ChkSetup (ch) (i) (ε₀ ε̄ : ℝ) (thr ε') (En) : Prop where
  eps_nonneg : 0 ≤ ε₀ ; le : ε₀ ≤ ε̄
  small : ∀ k < K, ε̄ * (Bsm_k * X ^ csm_k) ≤ 1          -- Bsm_k ≥ D′_k, θ-cube included (⇒ ε̄ ≤ rθ when Bsm X^csm ≥ X)
  sums  : … ≤ ε₀ (plain) ∧ edgeRatio·Σ … ≤ ε₀ · floorScale (tagged)
  lev   : ∀ k < K, coef_k * ε̄ ≤ 1/(2X) ∧ 2X√coef_k/√width ≤ 1/2
  gap   : … StepRecord (B n') (c n') ε̄ X (tt n') y → … ≤ ε' m a n'     -- at ε̄ only
  rho, nonneg -- unchanged
lemma ChkSetup.at (S) (he : ε₀ ≤ e) (he' : e ≤ ε̄) : -- all ChainPkg.Claims premises at tolerance e:
  small at e, sums ≤ e, and LocalGood from Record at e (via Record.mono to ε̄ then S.gap)
theorem chkSetup_of_poly (… landed hyps …) {ε̄} (h0 : ν^(-3/8) ≤ ε̄) (hcap : ∀ k < K, ε̄ * stepPoly_θ k ≤ 1) :
  ChkSetup ch i (ν^(-3/8)) ε̄ (floorThr …) (gapErr …) (EnergyOk …)   -- gap via gap_of_energy at ε̄

-- (3) schedule over Fin L in index (= execution) order; ev k = τ (#{ℓ | time ℓ ≤ k})
structure Sched (X : ℝ) where
  τ : ℕ → ℝ ; τ0 : τ 0 = ν^(-3/8)
  mom : ∀ ℓ ψ, scalar ℓ = .moment ψ → τ (ℓ+1) = max (τ ℓ) (Cm ℓ * X ^ cm ℓ * τ ℓ)
  map : ∀ ℓ Φ, scalar ℓ = .map Φ → τ (ℓ+1) = max (τ ℓ) (ω ℓ (τ ℓ))   -- ω ℓ : modulus valid on [0, rθ]
  cap : τ L ≤ ε̄                                                      -- ε̄ as in ChkSetup
-- Cm, cm come from theta_test_close for ψ_ℓ (fixed before τ); ω: PolyLip → A·poly(X)·t, D_R → common compact modulus.

-- (4) one scalar, in program order (moment or map), inside the time block
theorem theta_step (S : ChkSetup ch i ε₀ ε̄ thr ε' En) (σ : Sched X) {ℓ} (k := time ℓ) (x : Sample U K R k)
  (hc : Chk ch thr En x) (hr : Record B c (σ.τ ℓ) X tt x) (hθ : ∀ ℓ' < ℓ, θerr x ℓ' ≤ σ.τ (ℓ'+1))
  (hl : LevOk tt x) : θerr x ℓ ≤ σ.τ (ℓ+1)
  -- moment: theta_test_close (fitted chain, slot ℓ) + Record.mono + cube match; map: ω ℓ, inputs within τ ℓ ≤ rθ

-- (5) Lemma 12.1 at forward tolerances
theorem fb_record (h : Admissible U K r) (S) (σ) : ∀ k ≤ K, ∀ e : StageSeed i k, Chk ch thr En ⟨i,e⟩ →
  Record B c (σ.ev k) X tt ⟨i,e⟩ ∧ (∀ ℓ, time ℓ ≤ k → θerr ⟨i,e⟩ ℓ ≤ σ.τ (ℓ+1)) ∧ LevOk tt ⟨i,e⟩ ∧ Dead tt ⟨i,e⟩
  -- vector step: ChkSetup.at (σ.ev k) + ch.claims (θ-extended) + dead_zero at θ̂ (S6); scalars: theta_step in order

-- (6) final error: fitted chain, NOT good_error at ε := e
theorem fb_good_error (…) (hc : Chk … ⟨i,e⟩) :
  |emp ⟨i,e⟩ a (F · θ̂) − ∫ F · θ* dμ*| ≤ Mf * X ^ cf * σ.τ L ∧ ∀ ℓ, θerr ⟨i,e⟩ ℓ ≤ σ.τ L
```

`theta_step`/`fb_record` also need: (S6) `inactive` with radius r and per-profile `lawAt ≡ actLeb` (`dead_zero` at θ̂);
the θ-extended `ChainPkg.Claims` (ThetaRecord(e) premise, θ in `Matches`, `Bsm` ≥ D′_k); θ-jet fitted slot chains for
each ψ_ℓ at m = time ℓ and for F at m = K.

Theorem 3′: ω from PolyLip (τ L ≤ C_e X^{c_e} ν^{-3/8}), one family per live pattern (F2). Theorem 3: uniform E_r(ν) → 0, FHyp with `dich`.
