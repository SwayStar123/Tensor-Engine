import TensorEngine.Proofs.Programs.OuterRate.Sampling
import TensorEngine.Proofs.Programs.Degenerate.Rank
import TensorEngine.Proofs.Programs.Rate.Master

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

/-- P74 (1), a locally PL Gaussian row average can read its own root-rate parameter. -/
theorem locPL_mean_rootRate {T : Type*} [SeminormedAddCommGroup T] {k : ℕ}
    {F : T → (Fin k → ℝ) → ℝ} {t : T} (hF : LocPL F t)
    {θ : ∀ n, Rows n k → T}
    (hθ : RootRate (fun n => Limits.weightLaw n k) fun n E => ‖θ n E - t‖) :
    RootRate (fun n => Limits.weightLaw n k) fun n E =>
      (∑ i, F (θ n E) (E i)) / n - ∫ ξ, F t ξ ∂(stdPi k) := by
  sorry

/-- P74 (7)–(8) in Gram–Schmidt coordinates, including the diagonal of the last use. -/
theorem cholesky_row_rootRate {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)] {m : ℕ} (c : ℕ → Fin m)
    (G : ∀ n, Ω n → ℕ → ℕ → ℝ) (S : ℕ → ℕ → ℝ) (k : ℕ)
    (hg : ∀ a ≤ k, ∀ b ≤ k, RootRate μ fun n ω => G n ω a b - S a b)
    (hz : ∀ u ≤ k, c u = c k → cholRec c S u u = 0 →
      Rate.SummableRate fun n => μ n {ω | cholRec c (G n ω) u u ≠ 0}) :
    ∀ t, RootRate μ fun n ω => cholRec c (G n ω) k t - cholRec c S k t := by
  sorry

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

/-- The empirical Cholesky slots of the new resampling row use only moment-free pivots. -/
theorem momentFree_cholesky_slots (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ)
    {K k : ℕ} (hk : k < K) (ih : parameterRate mat tr σ φ K k) :
    ∀ t, newSlotRate mat tr σ φ K k t 0 := by
  sorry

private theorem rootRate_initCol {k : ℕ} {X : ∀ n, Rows n k → ℝ}
    (hX : RootRate (fun n => Limits.weightLaw n k) X) :
    RootRate (fun n => Limits.weightLaw n (k + 1)) (fun n E => X n (initCol E)) := by
  intro ε hε δ hδ
  refine Rate.rateIdeal_summableRate.mono (fun m => ?_) (hX ε hε δ hδ)
  -- The preimage bound also applies to tails of a possibly nonmeasurable observation.
  have h := Measure.le_map_apply (μ := Limits.weightLaw (m + 1) (k + 1))
    (measurable_initCol (m + 1) k).aemeasurable
    {E : Rows (m + 1) k | δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |X (m + 1) E|}
  rwa [weightLaw_map_initCol] at h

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
    _ ≤ _ := (abs_sub _ _).trans (add_le_add_left (Finset.abs_sum_le_sum_abs _ _) _)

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

/-- P74 (7)–(8), append the parameter row including the reciprocal on reused pivots. -/
theorem momentFree_parameters_succ (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ)
    {K k : ℕ} (hk : k < K) (ih : parameterRate mat tr σ φ K k)
    (hc : ∀ t, newSlotRate mat tr σ φ K k t 0)
    (ho : ∀ t q, q = 1 ∨ q = 2 → newSlotRate mat tr σ φ K k t q) :
    parameterRate mat tr σ φ K (k + 1) := by
  sorry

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
  sorry

/-- P74 Prop 5.2 and Lem 4.3 give the shadow coupling for TP4b Thm 4.7.2 (`thm:scalarless_vMT`). -/
theorem momentFree_resampled_trace_rate (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ) (K : ℕ) :
    TraceRate (fun n => Limits.weightLaw n K)
      (fun _ E => GenX.resGen mat tr (GenX.xM σ φ Outer.psi0) K E)
      (fun _ E i => GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ Outer.psi0 K K) (E i)) :=
  resampled_trace_of_parameterRate mat tr σ φ hφ K
    (momentFree_parameters_rate mat tr σ φ hφ hm K K le_rfl)

end TensorEngine.Programs.OuterRate
