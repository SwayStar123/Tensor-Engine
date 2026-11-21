import Mathlib.Analysis.Calculus.FDeriv.Mul
import TensorEngine.Proofs.Programs.OuterRate.Sampling
import TensorEngine.Proofs.Programs.Degenerate.Rank
import TensorEngine.Proofs.Programs.Rate.Master
import TensorEngine.Proofs.RatesGeneral.Tail
import TensorEngine.Proofs.RatesGeneral.TailRank
import TensorEngine.Proofs.LearningRateTransfer.ZeroReadoutGaussian

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

private lemma gaussian_mean_rootRate_of_growth {k : ℕ} {f : (Fin k → ℝ) → ℝ}
    (hf : Continuous f) {C : ℝ} {q : ℕ} (hg : ∀ u, |f u| ≤ C * (1 + ‖u‖) ^ q) :
    RootRate (fun n => Limits.weightLaw n k) fun n E =>
      (∑ i, f (E i)) / n - ∫ u, f u ∂(stdPi k) := by
  apply rootRate_of_even_moments
  intro p hp
  -- Raising the growth bound to the requested even power preserves Gaussian integrability.
  have hp' : 2 * p ≠ 0 := by omega
  have hmem : MemLp f (2 * p : ℕ) (stdPi k) := by
    -- The whole even exponent is a finite natural cast in ℝ≥0∞.
    apply (integrable_norm_rpow_iff hf.aestronglyMeasurable
      (Nat.cast_ne_zero.mpr hp') (ENNReal.natCast_ne_top (2 * p))).1
    simp only [ENNReal.toReal_natCast, Real.rpow_natCast, Real.norm_eq_abs]
    refine integrable_stdPi_of_growth (hf.abs.pow (2 * p)).aestronglyMeasurable
      (C := C ^ (2 * p)) (r := q * (2 * p)) fun u => ?_
    rw [abs_of_nonneg (pow_nonneg (abs_nonneg (f u)) _), pow_mul (1 + ‖u‖) q (2 * p),
      ← mul_pow C ((1 + ‖u‖) ^ q) (2 * p)]
    exact pow_le_pow_left₀ (abs_nonneg (f u)) (hg u) _
  -- The iid estimate supplies integrability and the same numerator at every positive width.
  exact ⟨(2 * p : ℝ) ^ (2 * p) * (∫ u, |f u - ∫ v, f v ∂(stdPi k)| ^ (2 * p) ∂(stdPi k)),
    fun n hn => iid_mean_even_moment (stdPi k) hp hn hmem⟩

/-- P74 (1), a locally PL Gaussian row average can read its own root-rate parameter. -/
theorem locPL_mean_rootRate {T : Type*} [SeminormedAddCommGroup T] {k : ℕ}
    {F : T → (Fin k → ℝ) → ℝ} {t : T} (hF : LocPL F t)
    {θ : ∀ n, Rows n k → T}
    (hθ : RootRate (fun n => Limits.weightLaw n k) fun n E => ‖θ n E - t‖) :
    RootRate (fun n => Limits.weightLaw n k) fun n E =>
      (∑ i, F (θ n E) (E i)) / n - ∫ ξ, F t ξ ∂(stdPi k) := by
  classical
  let avg (f : (Fin k → ℝ) → ℝ) (n : ℕ) (E : Rows n k) := (∑ i, f (E i)) / n
  let c := ∫ u, F t u ∂(stdPi k)
  obtain ⟨_, _, hfixed⟩ := hF.pl_at
  have hfrozen : RootRate (fun n => Limits.weightLaw n k) (fun n E => avg (F t) n E - c) :=
    gaussian_mean_rootRate_of_growth hfixed.continuous hfixed.growth
  -- At the same row, the local PL multiplier has a polynomial bound of its own.
  obtain ⟨L, p, hL, hloc⟩ := hF.abs
  let W (u : Fin k → ℝ) := L * (1 + ‖u‖ + ‖u‖) ^ p
  let mW := ∫ u, W u ∂(stdPi k)
  let B (n : ℕ) (E : Rows n k) := avg W n E - mW
  have hW : RootRate (fun n => Limits.weightLaw n k) B := by
    apply gaussian_mean_rootRate_of_growth (f := W) (C := L * 2 ^ p) (q := p)
      (by
        dsimp only [W]
        fun_prop)
    intro u
    dsimp only [W]
    rw [abs_of_nonneg (mul_nonneg hL (pow_nonneg (by positivity : 0 ≤ 1 + ‖u‖ + ‖u‖) p))]
    calc L * (1 + ‖u‖ + ‖u‖) ^ p ≤ L * (2 * (1 + ‖u‖)) ^ p :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) p) hL
      _ = (L * 2 ^ p) * (1 + ‖u‖) ^ p := by rw [mul_pow, mul_assoc]
  -- Shifting the allowance by one half gives order zero for the centered multiplier.
  have hB : CompleteOrder (fun n => Limits.weightLaw n k) 0 B := by
    intro ε hε δ hδ
    simpa only [show -(1 / 2 : ℝ) + (1 / 2 + ε) = 0 + ε by ring] using
      hW (1 / 2 + ε) (by positivity) δ hδ
  -- At allowance one half the parameter tail has fixed radius. Width zero adds a finite term.
  let bad (n : ℕ) : Set (Rows n k) := {E | 1 ≤ ‖θ n E - t‖}
  have hbad : Rate.SummableRate (fun n => Limits.weightLaw n k (bad n)) := by
    have hs : Rate.SummableRate (fun m => Limits.weightLaw (m + 1) k (bad (m + 1))) := by
      simpa only [bad, neg_add_cancel, Real.rpow_zero, one_mul, abs_norm] using
        hθ (1 / 2) (by norm_num) 1 one_pos
    unfold Rate.SummableRate
    rw [tsum_eq_zero_add' ENNReal.summable]
    exact ENNReal.add_ne_top.mpr ⟨measure_ne_top _ _, hs⟩
  let errors : Fin 2 → ∀ n, Rows n k → ℝ :=
    ![fun n E => ‖θ n E - t‖, fun n E => avg (F t) n E - c]
  have herr (j : Fin 2) : RootRate (fun n => Limits.weightLaw n k) (errors j) := by
    fin_cases j
    · exact hθ
    · exact hfrozen
  apply rootRate_of_polynomial_bound (C := 1 + |mW|) (q := 1) hbad hB herr
  intro n hn E hgood
  -- Outside the exceptional set the parameter lies in the unit ball of the local PL bound.
  change ¬ 1 ≤ ‖θ n E - t‖ at hgood
  have ht : ‖θ n E - t‖ ≤ 1 := (lt_of_not_ge hgood).le
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  -- Average the local inequality pathwise, keeping the shared parameter outside the row sum.
  have hdiff : |avg (F (θ n E)) n E - avg (F t) n E| ≤ avg W n E * ‖θ n E - t‖ := by
    dsimp only [avg]
    rw [← sub_div, abs_div, abs_of_pos hn', ← Finset.sum_sub_distrib,
      div_mul_eq_mul_div, Finset.sum_mul]
    refine div_le_div_of_nonneg_right ?_ hn'.le
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    simpa only [W, sub_self, norm_zero, add_zero] using hloc (θ n E) t (E i) (E i) ht (by simp)
  -- This factor bounds both the empirical multiplier and the coefficient of the frozen error.
  let A := (1 + |mW|) * (1 + |B n E|)
  have hA : 1 ≤ A := one_le_mul_of_one_le_of_one_le
    (le_add_of_nonneg_right (abs_nonneg mW)) (le_add_of_nonneg_right (abs_nonneg (B n E)))
  have hWA : avg W n E ≤ A := by
    have hdev : avg W n E - mW ≤ |B n E| := le_abs_self _
    dsimp only [A]
    nlinarith [le_abs_self mW, mul_nonneg (abs_nonneg mW) (abs_nonneg (B n E))]
  simp only [Fin.sum_univ_two, pow_one]
  change |avg (F (θ n E)) n E - c| ≤ A * (|‖θ n E - t‖| + |avg (F t) n E - c|)
  rw [abs_norm]
  calc |avg (F (θ n E)) n E - c| ≤ |avg (F (θ n E)) n E - avg (F t) n E| +
        |avg (F t) n E - c| := abs_sub_le _ _ _
    _ ≤ A * ‖θ n E - t‖ + A * |avg (F t) n E - c| := add_le_add
        (hdiff.trans (mul_le_mul_of_nonneg_right hWA (norm_nonneg _)))
        (le_mul_of_one_le_left (abs_nonneg _) hA)
    _ = _ := (mul_add _ _ _).symm

/-- The first-order bound at the limiting tuple transfers the coordinate tail estimates. -/
private theorem rootRate_differentiableAt {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} {ι : Type*} [Fintype ι] {X : ∀ n, Ω n → ι → ℝ}
    {x : ι → ℝ} {f : (ι → ℝ) → ℝ} (hf : DifferentiableAt ℝ f x)
    (hX : ∀ i, RootRate μ fun n ω => X n ω i - x i) :
    RootRate μ fun n ω => f (X n ω) - f x := by
  classical
  obtain ⟨C, hC, hnear⟩ := Asymptotics.isBigO_iff'.mp hf.isBigO_sub
  obtain ⟨r, hr, hball⟩ := Metric.eventually_nhds_iff.mp hnear
  intro ε hε δ hδ
  -- The smaller threshold keeps every good tuple inside the differentiability neighborhood.
  let η := min ε (1 / 2 : ℝ)
  let d := min r (δ / C)
  have hη : 0 < η := lt_min hε (by norm_num)
  have hd : 0 < d := lt_min hr (div_pos hδ hC)
  let w (n : ℕ) (s : ℝ) := ((n + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + s)
  let E (n : ℕ) (i : ι) : Set (Ω (n + 1)) := {ω | d * w n η ≤ |X (n + 1) ω i - x i|}
  have hE := Rate.rateIdeal_summableRate.finset_sum
    (a := fun i n => μ (n + 1) (E n i)) Finset.univ (fun i _ => hX i η hη d hd)
  refine Rate.rateIdeal_summableRate.mono (fun n => ?_) hE
  refine (measure_mono (t := ⋃ i, E n i) ?_).trans (measure_iUnion_fintype_le _ _)
  intro ω hω
  by_contra hout
  have hn : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_le_succ (Nat.zero_le n)
  have hw : 0 < w n η := Real.rpow_pos_of_pos (zero_lt_one.trans_le hn) _
  have hw1 : w n η ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hn
    (by linarith [show η ≤ 1 / 2 from min_le_right _ _])
  -- Both exponents have the same offset, and the width is at least one.
  have hwε : w n η ≤ w n ε := Real.rpow_le_rpow_of_exponent_le hn
    (add_le_add le_rfl (show η ≤ ε from min_le_left _ _))
  -- Outside the union the sup norm satisfies the same strict bound as each coordinate.
  have hnorm : ‖X (n + 1) ω - x‖ < d * w n η := by
    apply (pi_norm_lt_iff (mul_pos hd hw)).2
    intro i
    rw [Pi.sub_apply, Real.norm_eq_abs]
    exact lt_of_not_ge fun hi => hout (Set.mem_iUnion.mpr ⟨i, hi⟩)
  have hdist : dist (X (n + 1) ω) x < r := by
    rw [dist_eq_norm]
    exact hnorm.trans_le ((mul_le_of_le_one_right hd.le hw1).trans (min_le_left _ _))
  have hfbound : |f (X (n + 1) ω) - f x| ≤ C * ‖X (n + 1) ω - x‖ := by
    simpa only [Real.norm_eq_abs] using hball hdist
  have hCd : C * d ≤ δ := by
    rw [mul_comm, ← le_div_iff₀ hC]
    exact min_le_right _ _
  have hsmall : C * ‖X (n + 1) ω - x‖ < δ * w n ε := calc
    _ < C * (d * w n η) := mul_lt_mul_of_pos_left hnorm hC
    _ = (C * d) * w n η := (mul_assoc _ _ _).symm
    _ ≤ δ * w n ε := mul_le_mul hCd hwε hw.le hδ.le
  -- The output tail asserts the opposite inequality at this sample point.
  change δ * w n ε ≤ |f (X (n + 1) ω) - f x| at hω
  exact (not_lt_of_ge hω) (hfbound.trans_lt hsmall)

/-- P74 (7)–(8) in Gram–Schmidt coordinates, including the diagonal of the last use. -/
theorem cholesky_row_rootRate {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)] {m : ℕ} (c : ℕ → Fin m)
    (G : ∀ n, Ω n → ℕ → ℕ → ℝ) (S : ℕ → ℕ → ℝ) (k : ℕ)
    (hg : ∀ a ≤ k, ∀ b ≤ k, RootRate μ fun n ω => G n ω a b - S a b)
    (hz : ∀ u ≤ k, c u = c k → cholRec c S u u = 0 →
      Rate.SummableRate fun n => μ n {ω | cholRec c (G n ω) u u ≠ 0}) :
    ∀ t, RootRate μ fun n ω => cholRec c (G n ω) k t - cholRec c S k t := by
  classical
  let R (F : (ℕ → ℕ → ℝ) → ℝ) := RootRate μ fun n ω => F (G n ω) - F S
  -- Arithmetic on two entries is a differentiable map of their pair at the limiting Gram.
  have pair (A B : (ℕ → ℕ → ℝ) → ℝ) (hA : R A) (hB : R B) (f : ℝ → ℝ → ℝ)
      (hf : DifferentiableAt ℝ (fun z : Bool → ℝ => f (z false) (z true))
        (fun i => cond i (B S) (A S))) : R (fun H => f (A H) (B H)) := by
    let P (H : ℕ → ℕ → ℝ) (i : Bool) := cond i (B H) (A H)
    refine rootRate_differentiableAt (μ := μ) (X := fun n ω => P (G n ω)) (x := P S)
      (f := fun z => f (z false) (z true)) hf ?_
    intro i
    cases i with
    | false => exact hA
    | true => exact hB
  -- Both recursions subtract an inner product over the earlier same-class columns.
  let numerator (a b : ℕ) (H : ℕ → ℕ → ℝ) : ℝ :=
    H a b - ∑ t : Fin b, if c t = c a then cholRec c H b t * cholRec c H a t else 0
  have residual (a b : ℕ) (ha : a ≤ k) (hb : b ≤ k)
      (hbrow : ∀ t : Fin b, R fun H => cholRec c H b t)
      (harow : ∀ t : Fin b, R fun H => cholRec c H a t) : R (numerator a b) := by
    let term (H : ℕ → ℕ → ℝ) (t : Fin b) :=
      if c t = c a then cholRec c H b t * cholRec c H a t else 0
    have hterm (t : Fin b) : R (fun H => term H t) := by
      by_cases ht : c t = c a
      · simp only [term, if_pos ht]
        -- Use the two entries in column t as the coordinates of the product.
        exact pair (fun H => cholRec c H b t) (fun H => cholRec c H a t)
          (hbrow t) (harow t) (fun x y => x * y)
          ((differentiableAt_apply false _).mul (differentiableAt_apply true _))
      · simpa only [R, term, if_neg ht, sub_self] using rootRate_zero μ
    have hsum : R (fun H => ∑ t, term H t) :=
      rootRate_differentiableAt (X := fun n ω => term (G n ω)) (x := term S)
        (f := fun z => ∑ t, z t)
        (DifferentiableAt.fun_sum fun t _ => differentiableAt_apply t _) hterm
    exact pair (fun H => H a b) (fun H => ∑ t, term H t) (hg a ha b hb) hsum (fun x y => x - y)
      ((differentiableAt_apply false _).sub (differentiableAt_apply true _))
  -- At a zero pivot a positive-width tail is contained in the shifted exceptional event.
  have zeroPivot (b : ℕ) (hb : b ≤ k) (hc : c b = c k) (h0 : cholRec c S b b = 0)
      (F : (ℕ → ℕ → ℝ) → ℝ) (hF : ∀ H, cholRec c H b b = 0 → F H = 0) : R F := by
    intro ε hε δ hδ
    have hbad := hz b hb hc h0
    refine Rate.rateIdeal_summableRate.mono
      (b := fun n => μ (n + 1) {ω | cholRec c (G (n + 1) ω) b b ≠ 0})
      (fun n => measure_mono ?_) (ne_top_of_le_ne_top hbad
        (ENNReal.tsum_comp_le_tsum_of_injective Nat.succ_injective
          (fun n => μ n {ω | cholRec c (G n ω) b b ≠ 0})))
    intro ω hω he
    change δ * ((n + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |F (G (n + 1) ω) - F S| at hω
    rw [hF _ he, hF S h0, sub_self, abs_zero] at hω
    have hp : 0 < δ * ((n + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) := by positivity
    exact (not_le_of_gt hp) hω
  have rows : ∀ a, a ≤ k → c a = c k → ∀ b, R (fun H => cholRec c H a b) := by
    intro a
    induction a using Nat.strong_induction_on with
    | _ a iha =>
      intro ha hca b
      induction b using Nat.strong_induction_on with
      | _ b ihb =>
        rcases lt_trichotomy b a with hba | heq | hab
        · by_cases hc : c b = c a
          · have hb := hba.le.trans ha
            have hcb := hc.trans hca
            have entry (H : ℕ → ℕ → ℝ) := cholRec_lt_same c H hba hc
            by_cases h0 : cholRec c S b b = 0
            · exact zeroPivot b hb hcb h0 (fun H => cholRec c H a b)
                (fun H he => by rw [entry, he, div_zero])
            -- The quotient is differentiable at the nonzero limiting denominator.
            have hr := residual a b ha hb (fun t => iha b hba hb hcb t) (fun t => ihb t t.isLt)
            simp only [entry]
            refine pair (numerator a b) (fun H => cholRec c H b b) hr
              (iha b hba hb hcb b) (fun x y => x / y) ?_
            -- The true coordinate of the limiting pair is the nonzero pivot.
            let z₀ : Bool → ℝ := fun i => cond i (cholRec c S b b) (numerator a b S)
            simp only [div_eq_mul_inv]
            exact (differentiableAt_apply false z₀).mul
              ((differentiableAt_apply true z₀).inv (show z₀ true ≠ 0 from h0))
          · have entry (H : ℕ → ℕ → ℝ) := cholRec_lt_ne c H hba hc
            simpa only [R, entry, sub_self] using rootRate_zero μ
        · -- On the diagonal the inner induction gives every preceding entry of row a.
          subst b
          by_cases h0 : cholRec c S a a = 0
          · exact zeroPivot a ha hca h0 (fun H => cholRec c H a a) (fun _ he => he)
          let v (H : ℕ → ℕ → ℝ) := H a a - ∑ t : Fin a, if c t = c a then
            cholRec c H a t * cholRec c H a t else 0
          have diag (H : ℕ → ℕ → ℝ) : cholRec c H a a = Real.sqrt (v H) := by
            simpa only [v, pow_two] using cholRec_diag c H a
          have hv : R v := residual a a ha ha (fun t => ihb t t.isLt) (fun t => ihb t t.isLt)
          have hp : 0 < Real.sqrt (v S) :=
            lt_of_le_of_ne (Real.sqrt_nonneg _) (fun he => h0 ((diag S).trans he.symm))
          -- Multiply the tail threshold by the fixed limiting pivot before bounding the radicand.
          intro ε hε δ hδ
          refine Rate.rateIdeal_summableRate.mono (fun n => measure_mono ?_)
            (hv ε hε (δ * Real.sqrt (v S)) (mul_pos hδ hp))
          intro ω hω
          change δ * _ ≤ |cholRec c (G (n + 1) ω) a a - cholRec c S a a| at hω
          simp only [diag] at hω
          change (δ * Real.sqrt (v S)) * _ ≤ |v (G (n + 1) ω) - v S|
          rw [mul_right_comm δ (Real.sqrt (v S))]
          exact (mul_le_mul_of_nonneg_right hω hp.le).trans
            (RatesGen.abs_sqrt_sub_mul_le (Real.sqrt_pos.mp hp))
        · have entry (H : ℕ → ℕ → ℝ) := cholRec_gt c H hab
          simpa only [R, entry, sub_self] using rootRate_zero μ
  exact rows k le_rfl rfl

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

abbrev parameterRate (K k : ℕ) :=
  RootRate (fun n => Limits.weightLaw n k) fun _ E =>
    ‖GenX.thetaHatG mat tr σ φ Outer.psi0 K k E - GenX.thetaStarG mat tr σ φ Outer.psi0 K k‖

/-- A single slot of the new row in the exact conditional Gaussian simulation. -/
abbrev newSlotRate (K k : ℕ) (t : Fin (k + 1)) (q : Fin 5) :=
  RootRate (fun n => Limits.weightLaw n (k + 1)) fun _ E =>
    GenX.newRowHat mat tr σ φ Outer.psi0 K k
      (GenX.thetaHatG mat tr σ φ Outer.psi0 K k (initCol E)) E t q -
    GenX.newRowStar mat tr σ φ Outer.psi0 K k
      (GenX.thetaStarG mat tr σ φ Outer.psi0 K k) t q

private theorem rootRate_initCol {k : ℕ} {X : ∀ n, Rows n k → ℝ}
    (h : RootRate (fun n => Limits.weightLaw n k) X) :
    RootRate (fun n => Limits.weightLaw n (k + 1)) (fun n E => X n (initCol E)) := by
  intro ε hε δ hδ
  refine Rate.rateIdeal_summableRate.mono (fun m => ?_) (h ε hε δ hδ)
  -- The preimage bound also applies to tails without a measurability hypothesis.
  have ht := Measure.le_map_apply (μ := Limits.weightLaw (m + 1) (k + 1))
    (measurable_initCol (m + 1) k).aemeasurable
    {E | δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |X (m + 1) E|}
  rw [weightLaw_map_initCol (m + 1) k] at ht
  exact ht

private theorem momentFree_rowPivot_null (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ)
    {K k u : ℕ} (hk : k < K) (hu : u ≤ k)
    (h0 : cholRec (cls mat tr)
      (GenX.gramG mat tr σ φ k (GenX.thetaStarG mat tr σ φ Outer.psi0 K k)) u u = 0) (n : ℕ) :
    Limits.weightLaw n (k + 1) {E |
      let θ := GenX.thetaHatG mat tr σ φ Outer.psi0 K k (initCol E)
      cholRec (cls mat tr) (GenX.empGramM σ φ θ
        (fun i => GenX.zG mat tr σ φ k θ (Fin.init (E i)))) u u ≠ 0} = 0 := by
  -- Restrict the limit Gram block to the stage where the pivot was introduced.
  rw [cholRec_congr (cls mat tr) u
    (fun a b ha hb => GenX.gramGM_stage mat tr σ hφ hu ha hb) u] at h0
  have hdeg := GenX.degMomentFree_of_momentFree mat tr σ φ Outer.psi0 hm K
  have hψ : GenX.JointPL Outer.psi0 := fun a => ⟨0, 0, fun u v => by simp [Outer.psi0]⟩
  obtain ⟨β, hβ⟩ := GenX.exact_of_momentFree mat tr σ hφ hψ hdeg
    u (hu.trans_lt hk) h0
  -- At every width the executed inputs satisfy the exact linear relation.
  rw [GenX.rowPivot_measure_init mat tr σ hφ hψ hk.le hu]
  have he : {Ws : Idx M n → ℝ | GenX.empPivot mat tr σ φ Outer.psi0 n u Ws ≠ 0} = ∅ := by
    apply Set.eq_empty_iff_forall_notMem.mpr
    intro Ws hWs
    exact hWs (GenX.empPivot_eq_zero_of_rel mat tr σ φ Outer.psi0 Ws β (hβ n Ws))
  rw [he, measure_empty]

/-- The empirical Cholesky slots of the new resampling row use only moment-free pivots. -/
theorem momentFree_cholesky_slots (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ)
    {K k : ℕ} (hk : k < K) (ih : parameterRate mat tr σ φ K k) :
    ∀ t, newSlotRate mat tr σ φ K k t 0 := by
  let θ (n : ℕ) (E : Rows n k) := GenX.thetaHatG mat tr σ φ Outer.psi0 K k E
  let θs := GenX.thetaStarG mat tr σ φ Outer.psi0 K k
  let G (n : ℕ) (E : Rows n (k + 1)) := GenX.empGramM σ φ (θ n (initCol E))
    (fun i => GenX.zG mat tr σ φ k (θ n (initCol E)) (Fin.init (E i)))
  let S := GenX.gramG mat tr σ φ k θs
  -- Each Gram entry is a local-PL average on the first k innovation columns.
  have hG (a b : ℕ) : RootRate (fun n => Limits.weightLaw n (k + 1))
      (fun n E => G n E a b - S a b) := by
    let F (j : ℕ) (p : GenX.ParG k) (e : Fin k → ℝ) :=
      GenX.inpM σ φ p k j (GenX.zG mat tr σ φ k p e)
    have hF (j : ℕ) : LocPL (F j) θs := GenX.locPL_inp_zGM mat tr σ φ hφ θs j
    exact rootRate_initCol (X := fun n E =>
      (∑ i, F a (θ n E) (E i) * F b (θ n E) (E i)) / n - S a b)
      (locPL_mean_rootRate (θ := θ) ((hF a).mul (hF b)) ih)
  -- Exactness includes u = k, as needed for the new diagonal.
  have hL := cholesky_row_rootRate (fun n => Limits.weightLaw n (k + 1)) (cls mat tr)
    G S k (fun a _ b _ => hG a b) (fun u hu _ h0 =>
      Rate.rateIdeal_summableRate.measure_zero
        (fun n => momentFree_rowPivot_null mat tr σ φ hφ hm hk hu h0 n))
  exact fun t => hL t

private theorem orderZero_of_rootRate {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} {X : ∀ n, Ω n → ℝ} (hX : RootRate μ X) :
    CompleteOrder μ 0 X := by
  intro ε hε
  -- Shift the allowance so the two moving thresholds agree at every width.
  have h := hX (ε + 1 / 2) (by linarith)
  rwa [show -(1 / 2 : ℝ) + (ε + 1 / 2) = 0 + ε by ring] at h

private theorem rootRate_mul_error {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
    {X Y : ∀ n, Ω n → ℝ} {x y : ℝ}
    (hX : RootRate μ fun n ω => X n ω - x) (hY : RootRate μ fun n ω => Y n ω - y) :
    RootRate μ fun n ω => X n ω * Y n ω - x * y := by
  let e : Fin 2 → (∀ n, Ω n → ℝ) := ![fun n ω => X n ω - x, fun n ω => Y n ω - y]
  have he (j : Fin 2) : RootRate μ (e j) := by
    fin_cases j
    · exact hX
    · exact hY
  refine rootRate_of_polynomial_bound (bad := fun _ => ∅) (C := 1 + |x| + |y|) (q := 1)
    (Rate.rateIdeal_summableRate.measure_zero fun _ => measure_empty) (orderZero_of_rootRate hX) he ?_
  intro n _ ω _
  rw [Fin.sum_univ_two, pow_one]
  -- Expand about the limits, using the first factor's error to bound its empirical magnitude.
  let a := X n ω
  let b := Y n ω
  change |a * b - x * y| ≤ (1 + |x| + |y|) * (1 + |a - x|) * (|a - x| + |b - y|)
  have hcoef : |a| + |y| ≤ (1 + |x| + |y|) * (1 + |a - x|) := by
    nlinarith only [abs_sub_abs_le_abs_sub a x,
      mul_nonneg (add_nonneg (abs_nonneg x) (abs_nonneg y)) (abs_nonneg (a - x))]
  calc
    |a * b - x * y| = |(a - x) * y + a * (b - y)| := congrArg abs (by ring)
    _ ≤ |a - x| * |y| + |a| * |b - y| := by simpa only [abs_mul] using abs_add_le ((a - x) * y) (a * (b - y))
    _ ≤ (|a| + |y|) * (|a - x| + |b - y|) := by
      nlinarith only [mul_nonneg (abs_nonneg a) (abs_nonneg (a - x)),
        mul_nonneg (abs_nonneg y) (abs_nonneg (b - y))]
    _ ≤ _ := mul_le_mul_of_nonneg_right hcoef (add_nonneg (abs_nonneg _) (abs_nonneg _))

private theorem rootRate_sub_sum_error {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] {k : ℕ}
    {X : ∀ n, Ω n → ℝ} {x : ℝ} {Y : Fin k → ∀ n, Ω n → ℝ} {y : Fin k → ℝ}
    (hX : RootRate μ fun n ω => X n ω - x) (hY : ∀ u, RootRate μ fun n ω => Y u n ω - y u) :
    RootRate μ fun n ω => (X n ω - ∑ u, Y u n ω) - (x - ∑ u, y u) := by
  -- Put the leading mean and each correction in a single finite family of errors.
  let e : Fin (k + 1) → (∀ n, Ω n → ℝ) :=
    Fin.cons (fun n ω => X n ω - x) (fun u n ω => Y u n ω - y u)
  have he (j : Fin (k + 1)) : RootRate μ (e j) := by
    refine Fin.cases ?_ (fun u => ?_) j
    · simpa only [e, Fin.cons_zero] using hX
    · simpa only [e, Fin.cons_succ] using hY u
  refine rootRate_of_polynomial_bound (bad := fun _ => ∅) (C := 1) (q := 0)
    (Rate.rateIdeal_summableRate.measure_zero fun _ => measure_empty) (orderZero_of_rootRate hX) he ?_
  intro n _ ω _
  simp only [pow_zero, one_mul, Fin.sum_univ_succ, e, Fin.cons_zero, Fin.cons_succ]
  calc
    |(X n ω - ∑ u, Y u n ω) - (x - ∑ u, y u)| =
        |(X n ω - x) - ∑ u, (Y u n ω - y u)| := by
          rw [Finset.sum_sub_distrib]
          exact congrArg abs (by ring)
    -- Bound the difference first, then bound the absolute value of the correction sum.
    _ ≤ |X n ω - x| + |∑ u, (Y u n ω - y u)| := abs_sub _ _
    _ ≤ _ := add_le_add le_rfl (Finset.abs_sum_le_sum_abs (fun u => Y u n ω - y u) Finset.univ)

/-- P74 (4)–(7), the projected innovation and the transpose correction in empirical row coordinates. -/
theorem opposite_class_slots_rate (hφ : GenX.JointPL φ) {K k : ℕ}
    (ih : parameterRate mat tr σ φ K k) (hc : ∀ t, newSlotRate mat tr σ φ K k t 0) :
    ∀ t q, q = 1 ∨ q = 2 → newSlotRate mat tr σ φ K k t q := by
  let μ := fun n => Limits.weightLaw n (k + 1)
  let θ (n : ℕ) (E : Rows n k) := GenX.thetaHatG mat tr σ φ Outer.psi0 K k E
  let θs := GenX.thetaStarG mat tr σ φ Outer.psi0 K k
  let dir (u : ℕ) (p : GenX.ParG k) (e : Fin k → ℝ) := sg (GenX.stG mat tr σ φ k p e) 1 u
  have hS := GenX.locPL_stGM mat tr σ φ hφ k θs
  have hdir (u : ℕ) : LocPL (dir u) θs := locPL_sg hS 1 u
  rintro t q (rfl | rfl)
  · change RootRate μ fun n E => (if cls mat tr t = oppClass mat tr k then
      (∑ i, dir t (θ n (initCol E)) (Fin.init (E i)) * E i (Fin.last k)) / n else 0) - 0
    by_cases ht : cls mat tr t = oppClass mat tr k
    · -- The old direction ignores the last coordinate, so its innovation product has mean zero.
      have hp : LocPL (fun p (e : Fin (k + 1) → ℝ) => dir t p (Fin.init e)) θs :=
        (hdir t).comp_lip (g := id) rfl (fun _ _ => le_rfl)
          (r := fun e : Fin (k + 1) → ℝ => Fin.init e) norm_init_sub_le norm_init_le
      have hθ := rootRate_initCol (X := fun n E => ‖θ n E - θs‖) ih
      have h := locPL_mean_rootRate (θ := fun n E => θ n (initCol E))
        (hp.mul (LocPL.of_pl (pseudoLipschitz_coord (Fin.last k)))) hθ
      rw [integral_init_mul_last (hdir t).continuous_at₀] at h
      simpa only [if_pos ht] using h
    · simpa only [if_neg ht, sub_self] using rootRate_zero μ
  · let row (p : GenX.ParG k) (e : Fin k → ℝ) :=
      GenX.aRow mat tr p (GenX.stG mat tr σ φ k p e) (eg e) t
    let F (p : GenX.ParG k) (e : Fin k → ℝ) :=
      row p e * GenX.inpM σ φ p k k (GenX.zG mat tr σ φ k p e)
    let G (u : Fin k) (p : GenX.ParG k) (e : Fin k → ℝ) := row p e * dir u p e
    let emp (f : GenX.ParG k → (Fin k → ℝ) → ℝ) (n : ℕ) (E : Rows n (k + 1)) :=
      (∑ i, f (θ n (initCol E)) (Fin.init (E i))) / n
    let pop (f : GenX.ParG k → (Fin k → ℝ) → ℝ) := ∫ ξ, f θs ξ ∂(stdPi k)
    -- Slot zero at the embedded index is the Cholesky coefficient in each correction.
    let L (u : Fin k) (n : ℕ) (E : Rows n (k + 1)) :=
      GenX.newRowHat mat tr σ φ Outer.psi0 K k (θ n (initCol E)) E u.castSucc 0
    let l (u : Fin k) := GenX.newRowStar mat tr σ φ Outer.psi0 K k θs u.castSucc 0
    let Y (u : Fin k) (n : ℕ) (E : Rows n (k + 1)) :=
      if cls mat tr u = cls mat tr k then L u n E * emp (G u) n E else 0
    let y (u : Fin k) := if cls mat tr u = cls mat tr k then l u * pop (G u) else 0
    change RootRate μ fun n E =>
      (if cls mat tr t = oppClass mat tr k then emp F n E - ∑ u, Y u n E else 0) -
      (if cls mat tr t = oppClass mat tr k then pop F - ∑ u, y u else 0)
    by_cases ht : cls mat tr t = oppClass mat tr k
    · -- Apply the parameter LLN on the prefix and pull its tail bound back to the full array.
      have avg (f : GenX.ParG k → (Fin k → ℝ) → ℝ) (hf : LocPL f θs) :
          RootRate μ fun n E => emp f n E - pop f :=
        rootRate_initCol (X := fun n E => (∑ i, f (θ n E) (E i)) / n - pop f)
          (locPL_mean_rootRate (θ := θ) hf ih)
      have hrow : LocPL row θs :=
        GenX.locPL_aRowM mat tr (P := id) (fun q a b => GenX.locPL_pgM (m := k) θs q a b)
          hS (fun s => locPL_eg s) t
      simp only [if_pos ht]
      refine rootRate_sub_sum_error (X := emp F) (x := pop F) (Y := Y) (y := y)
        (avg F (hrow.mul (GenX.locPL_inp_zGM mat tr σ φ hφ θs k))) ?_
      intro u
      by_cases hu : cls mat tr u = cls mat tr k
      · simp only [Y, y, if_pos hu]
        exact rootRate_mul_error (X := L u) (x := l u) (Y := emp (G u)) (y := pop (G u))
          (hc u.castSucc) (avg (G u) (hrow.mul (hdir u)))
      · simpa only [Y, y, if_neg hu, sub_self] using rootRate_zero μ
    · simpa only [if_neg ht, sub_self] using rootRate_zero μ

private theorem rootRate_inv_pivot {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} {P : ∀ n, Ω n → ℝ} {p : ℝ} (hp : 0 ≤ p)
    (hP : RootRate μ fun n ω => P n ω - p)
    (hz : p = 0 → ∀ n, μ n {ω | P n ω ≠ 0} = 0) :
    RootRate μ fun n ω => (P n ω)⁻¹ - p⁻¹ := by
  intro ε hε δ hδ
  let w (m : ℕ) := ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε)
  have hw (m : ℕ) : 0 < δ * w m := by
    dsimp only [w]
    positivity
  rcases hp.eq_or_lt with h0 | hpos
  · -- A zero limiting reciprocal is exact outside a null event at each width.
    apply Rate.rateIdeal_summableRate.measure_zero (μ := fun m => μ (m + 1))
    intro m
    refine measure_mono_null ?_ (hz h0.symm (m + 1))
    intro ω hω hzero
    change δ * w m ≤ |(P (m + 1) ω)⁻¹ - p⁻¹| at hω
    rw [hzero, ← h0, sub_self, abs_zero] at hω
    exact (not_le.mpr (hw m)) hω
  · -- The half-pivot tail uses the exponent zero in the root-rate hypothesis.
    have hhalf : Rate.SummableRate fun m => μ (m + 1) {ω | p / 2 ≤ |P (m + 1) ω - p|} := by
      simpa only [neg_add_cancel, Real.rpow_zero, mul_one] using
        hP (1 / 2) (by norm_num) (p / 2) (half_pos hpos)
    have hsmall := hP ε hε (δ * p ^ 2 / 2) (by positivity)
    refine Rate.rateIdeal_summableRate.mono (fun m => ?_)
      (Rate.rateIdeal_summableRate.add hhalf hsmall)
    -- A reciprocal tail forces either a half-pivot error or a scaled moving-threshold error.
    refine (measure_mono (t := {ω | p / 2 ≤ |P (m + 1) ω - p|} ∪
      {ω | (δ * p ^ 2 / 2) * w m ≤ |P (m + 1) ω - p|}) ?_).trans (measure_union_le _ _)
    intro ω hω
    have h := LearningRateTransfer.ZeroReadout.inv_bad_subset (x := P (m + 1) ω) hpos (hw m) hω
    rcases min_le_iff.mp h with h | h
    · exact Or.inl h
    · right
      calc
        (δ * p ^ 2 / 2) * w m = δ * w m * p ^ 2 / 2 := by ring
        _ ≤ |P (m + 1) ω - p| := h

private theorem rootRate_growP {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} {k : ℕ} {θ : ∀ n, Ω n → GenX.ParG k} {θs : GenX.ParG k}
    {r : ∀ n, Ω n → Fin (k + 1) → Fin 5 → ℝ} {rs : Fin (k + 1) → Fin 5 → ℝ}
    (hold : RootRate μ fun n ω => ‖θ n ω - θs‖)
    (hrow : ∀ t q, RootRate μ fun n ω => r n ω t q - rs t q) :
    RootRate μ fun n ω => ‖GenX.growP (θ n ω) (r n ω) - GenX.growP θs rs‖ := by
  classical
  intro ε hε δ hδ
  let d (m : ℕ) := δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε)
  let A (m : ℕ) : Set (Ω (m + 1)) := {ω | d m ≤ |‖θ (m + 1) ω - θs‖|}
  let B (i : Fin (k + 1) × Fin 5) (m : ℕ) : Set (Ω (m + 1)) :=
    {ω | d m ≤ |r (m + 1) ω i.1 i.2 - rs i.1 i.2|}
  have hsum := Rate.rateIdeal_summableRate.finset_sum
    (a := fun i m => μ (m + 1) (B i m)) Finset.univ (fun i _ => hrow i.1 i.2 ε hε δ hδ)
  refine Rate.rateIdeal_summableRate.mono (fun m => ?_)
    (Rate.rateIdeal_summableRate.add (hold ε hε δ hδ) hsum)
  -- The padded entries agree, so only the old norm and the new slots contribute.
  refine (measure_mono (t := A m ∪ ⋃ i, B i m) ?_).trans
    ((measure_union_le _ _).trans (add_le_add le_rfl (measure_iUnion_fintype_le _ _)))
  intro ω hω
  by_contra hgood
  simp only [A, B, Set.mem_union, Set.mem_iUnion, Set.mem_setOf_eq, not_or, not_exists,
    not_le, abs_norm] at hgood
  change d m ≤ |‖GenX.growP (θ (m + 1) ω) (r (m + 1) ω) - GenX.growP θs rs‖| at hω
  rw [abs_norm] at hω
  have hd : 0 < d m := by
    dsimp only [d]
    positivity
  exact (not_lt_of_ge hω) (RatesGen.norm_growP_lt hd hgood.1 (fun t q => hgood.2 (t, q)))

/-- P74 (7)–(8), append the parameter row including the reciprocal on reused pivots. -/
theorem momentFree_parameters_succ (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ)
    {K k : ℕ} (hk : k < K) (ih : parameterRate mat tr σ φ K k)
    (hc : ∀ t, newSlotRate mat tr σ φ K k t 0)
    (ho : ∀ t q, q = 1 ∨ q = 2 → newSlotRate mat tr σ φ K k t q) :
    parameterRate mat tr σ φ K (k + 1) := by
  let θs := GenX.thetaStarG mat tr σ φ Outer.psi0 K k
  let θ (n : ℕ) (E : Rows n k) := GenX.thetaHatG mat tr σ φ Outer.psi0 K k E
  let p := cholRec (cls mat tr) (GenX.gramG mat tr σ φ k θs) k k
  let P (n : ℕ) (E : Rows n (k + 1)) :=
    GenX.newRowHat mat tr σ φ Outer.psi0 K k (θ n (initCol E)) E (Fin.last k) 0
  have hp : 0 ≤ p := by
    dsimp only [p]
    rw [cholRec_diag]
    exact Real.sqrt_nonneg _
  have hinv : RootRate (fun n => Limits.weightLaw n (k + 1)) (fun n E => (P n E)⁻¹ - p⁻¹) :=
    rootRate_inv_pivot (P := P) hp (hc (Fin.last k))
      (fun h0 n => momentFree_rowPivot_null mat tr σ φ hφ hm hk le_rfl h0 n)
  -- Carry the old array through the innovation marginal and append all five slots.
  apply rootRate_growP (μ := fun n => Limits.weightLaw n (k + 1))
    (θ := fun n E => θ n (initCol E)) (θs := θs)
    (r := fun n E => GenX.newRowHat mat tr σ φ Outer.psi0 K k (θ n (initCol E)) E)
    (rs := GenX.newRowStar mat tr σ φ Outer.psi0 K k θs)
    (rootRate_initCol (X := fun n E => ‖θ n E - θs‖) ih)
  intro t q
  fin_cases q
  · exact hc t
  · exact ho t 1 (Or.inl rfl)
  · exact ho t 2 (Or.inr rfl)
  · change RootRate _ (fun n E =>
      (if (t : ℕ) = k ∧ usedLater mat K k then (P n E)⁻¹ else 0) -
      (if (t : ℕ) = k ∧ usedLater mat K k then p⁻¹ else 0))
    by_cases hu : (t : ℕ) = k ∧ usedLater mat K k
    · simpa only [if_pos hu] using hinv
    · simpa only [if_neg hu, sub_self] using rootRate_zero (fun n => Limits.weightLaw n (k + 1))
  · -- The moment slot averages the identically zero readout.
    change RootRate (fun n => Limits.weightLaw n (k + 1)) (fun n _ =>
      (if (t : ℕ) = k then (∑ _i : Fin n, (0 : ℝ)) / n else 0) -
      (if (t : ℕ) = k then (∫ _x : Fin k → ℝ, (0 : ℝ) ∂(stdPi k)) else 0))
    simpa only [Finset.sum_const_zero, zero_div, integral_zero, sub_self] using
      rootRate_zero (fun n => Limits.weightLaw n (k + 1))

/-- P74 §4, empirical parameters and their deterministic counterparts on the same innovations. -/
theorem momentFree_parameters_rate (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ) (K : ℕ) :
    ∀ k, k ≤ K → parameterRate mat tr σ φ K k := by
  intro k
  induction k with
  | zero =>
    intro hk
    simpa only [parameterRate, GenX.thetaHatG, GenX.thetaStarG, sub_self, norm_zero] using
      (rootRate_zero (fun n => Limits.weightLaw n 0))
  | succ k ih =>
    intro hk
    have h := ih (Nat.le_of_succ_le hk)
    have hc := momentFree_cholesky_slots mat tr σ φ hφ hm hk h
    exact momentFree_parameters_succ mat tr σ φ hφ hm hk h hc
      (opposite_class_slots_rate mat tr σ φ hφ h hc)

/-- P74 §4.5, the empirical and limiting row maps use the very same Gaussian row. -/
theorem resampled_trace_of_parameterRate (hφ : GenX.JointPL φ) (K : ℕ)
    (hθ : parameterRate mat tr σ φ K K) :
    TraceRate (fun n => Limits.weightLaw n K)
      (fun _ E => GenX.resGen mat tr (GenX.xM σ φ Outer.psi0) K E)
      (fun _ E i => GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ Outer.psi0 K K) (E i)) := by
  classical
  let t := GenX.thetaStarG mat tr σ φ Outer.psi0 K K
  let θ (n : ℕ) (E : Rows n K) := GenX.thetaHatG mat tr σ φ Outer.psi0 K K E
  let err (n : ℕ) (E : Rows n K) := ‖θ n E - t‖
  let Z := GenX.zG mat tr σ φ K
  let gap (n : ℕ) (E : Rows n K) := traceDistance
    (fun i => Z (θ n E) (E i)) (fun i => Z t (E i))
  change RootRate (fun n => Limits.weightLaw n K) err at hθ
  -- Each simulated column uses the same innovation as its limiting column.
  have hrow (n : ℕ) (E : Rows n K) : GenX.resGen mat tr (GenX.xM σ φ Outer.psi0) K E =
      fun i => Z (θ n E) (E i) := funext (GenX.resGenM_eq_rowmap mat tr σ φ Outer.psi0 K E)
  simp only [TraceRate, hrow]
  change RootRate (fun n => Limits.weightLaw n K) gap
  choose L p hL hloc using fun c : Fin K => (GenX.locPL_stGM mat tr σ φ hφ K t c 0).abs
  let w (c : Fin K) (u : Fin K → ℝ) := (L c * 2 ^ p c) * (1 + ‖u‖) ^ (p c + 1)
  let W (u : Fin K → ℝ) := ∑ c, (w c u) ^ 2
  let avg (n : ℕ) (E : Rows n K) := (∑ i, W (E i)) / n
  let b := ∫ u, W u ∂(stdPi K)
  -- The sum of squared column multipliers is a fixed Gaussian PL test.
  have hw (c : Fin K) : LocPL (fun (_ : ℝ) u => w c u) 0 :=
    (LocPL.const (L c * 2 ^ p c)).mul
      (LocPL.of_pl (Limits.pseudoLipschitz_one_add_norm_pow (p c)))
  have hW : LocPL (fun (_ : ℝ) u => W u) 0 := by
    simpa only [W, sq] using LocPL.finset_sum Finset.univ (F := fun c (_ : ℝ) u =>
      w c u * w c u) (fun c _ => (hw c).mul (hw c))
  obtain ⟨_, _, hpl⟩ := hW.pl_at
  let weightBad (n : ℕ) := {E : Rows n K | 1 ≤ |avg n E - b|}
  have hweight : Rate.SummableRate fun m => Limits.weightLaw (m + 1) K (weightBad (m + 1)) := by
    exact ne_top_of_le_ne_top (Rate.lln_rows_I Rate.rateIdeal_summableRate hpl 1 one_pos)
      (ENNReal.tsum_comp_le_tsum_of_injective Nat.succ_injective
        (fun n => Limits.weightLaw n K (weightBad n)))
  let C := Real.sqrt (|b| + 1)
  have hC : 0 < C := Real.sqrt_pos.2 (by positivity)
  have bound (n : ℕ) (E : Rows n K) (he : err n E < 1) (hb : E ∉ weightBad n) :
      gap n E ≤ C * err n E := by
    have havg : avg n E ≤ |b| + 1 := by
      have h := (abs_lt.mp (lt_of_not_ge (show ¬ 1 ≤ |avg n E - b| from hb))).2
      linarith [le_abs_self b]
    have hpt (c : Fin K) (u : Fin K → ℝ) :
        |Z (θ n E) u c - Z t u c| ≤ w c u * err n E := by
      have h := hloc c (θ n E) t u u he.le (by simp)
      have hbase : 1 + ‖u‖ + ‖u‖ ≤ 2 * (1 + ‖u‖) := by linarith
      calc
        _ ≤ L c * (1 + ‖u‖ + ‖u‖) ^ p c * err n E := by
          -- The G-coordinate is slot zero of the state, evaluated at the same innovation.
          simpa only [Z, GenX.zG, err, sub_self, norm_zero, add_zero] using h
        _ ≤ L c * (2 * (1 + ‖u‖)) ^ p c * err n E := by
          exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
            (pow_le_pow_left₀ (by positivity) hbase _) (hL c)) (norm_nonneg _)
        _ ≤ w c u * err n E := by
          rw [mul_pow, ← mul_assoc]
          exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
            (pow_le_pow_right₀ (by linarith [norm_nonneg u]) (Nat.le_succ (p c)))
            (mul_nonneg (hL c) (by positivity))) (norm_nonneg _)
    -- Sum the squared bounds before taking the square root, keeping the full parameter rate.
    apply Real.sqrt_le_iff.mpr
    refine ⟨mul_nonneg hC.le (norm_nonneg _), ?_⟩
    calc
      _ = (∑ i, ∑ c, (Z (θ n E) (E i) c - Z t (E i) c) ^ 2) / n := by
        simp only [Stab.ms, ← Finset.sum_div]
        rw [Finset.sum_comm]
      _ ≤ (∑ i, W (E i) * err n E ^ 2) / n := by
        refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
        simp only [W, Finset.sum_mul]
        refine Finset.sum_le_sum fun c _ => ?_
        simpa only [sq_abs, mul_pow] using
          pow_le_pow_left₀ (abs_nonneg _) (hpt c (E i)) 2
      _ = avg n E * err n E ^ 2 := by
        rw [← Finset.sum_mul]
        dsimp only [avg]
        ring
      _ ≤ (|b| + 1) * err n E ^ 2 := mul_le_mul_of_nonneg_right havg (sq_nonneg _)
      _ = (C * err n E) ^ 2 := by rw [mul_pow, Real.sq_sqrt (show 0 ≤ |b| + 1 by positivity)]
  -- Pay separately for leaving the local ball and for the Gaussian weight exceeding its bound.
  intro ε hε δ hδ
  let ballBad (n : ℕ) := {E : Rows n K | 1 ≤ err n E}
  have hball : Rate.SummableRate fun m => Limits.weightLaw (m + 1) K (ballBad (m + 1)) := by
    simpa only [ballBad, err, neg_add_cancel, Real.rpow_zero, one_mul,
      abs_of_nonneg (norm_nonneg _)] using hθ (1 / 2) (by norm_num) 1 one_pos
  let tail (n : ℕ) := {E : Rows n K | δ / C * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |err n E|}
  have htail : Rate.SummableRate fun m => Limits.weightLaw (m + 1) K (tail (m + 1)) :=
    hθ ε hε (δ / C) (div_pos hδ hC)
  refine Rate.rateIdeal_summableRate.mono (fun m => ?_)
    (Rate.rateIdeal_summableRate.add (Rate.rateIdeal_summableRate.add hball hweight) htail)
  -- Split off the tail, then bound the union of the ball and weight events.
  refine (measure_mono (t := ballBad (m + 1) ∪ weightBad (m + 1) ∪ tail (m + 1)) ?_).trans
    ((measure_union_le _ _).trans
      (add_le_add (measure_union_le (μ := Limits.weightLaw (m + 1) K)
        (ballBad (m + 1)) (weightBad (m + 1))) le_rfl))
  intro E hE
  by_contra hout
  simp only [Set.mem_union, not_or] at hout
  obtain ⟨⟨h1, h2⟩, h3⟩ := hout
  change ¬ 1 ≤ err (m + 1) E at h1
  have he := bound (m + 1) E (lt_of_not_ge h1) h2
  have ht : err (m + 1) E < δ / C * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) := by
    change ¬ δ / C * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |err (m + 1) E| at h3
    exact (le_abs_self _).trans_lt (lt_of_not_ge h3)
  have hlt := mul_lt_mul_of_pos_left ht hC
  rw [← mul_assoc, mul_div_cancel₀ _ hC.ne'] at hlt
  exact (not_lt_of_ge (show _ ≤ |gap (m + 1) E| from hE))
    (by simpa only [gap, traceDistance, abs_of_nonneg (Real.sqrt_nonneg _)] using he.trans_lt hlt)

/-- P74 Prop 5.2 and Lem 4.3 give the shadow coupling for TP4b Thm 4.7.2 (`thm:scalarless_vMT`). -/
theorem momentFree_resampled_trace_rate (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ) (K : ℕ) :
    TraceRate (fun n => Limits.weightLaw n K)
      (fun _ E => GenX.resGen mat tr (GenX.xM σ φ Outer.psi0) K E)
      (fun _ E i => GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ Outer.psi0 K K) (E i)) :=
  resampled_trace_of_parameterRate mat tr σ φ hφ K
    (momentFree_parameters_rate mat tr σ φ hφ hm K K le_rfl)

end TensorEngine.Programs.OuterRate
