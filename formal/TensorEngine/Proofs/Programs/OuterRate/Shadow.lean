import TensorEngine.Proofs.Programs.OuterRate.Sampling
import TensorEngine.Proofs.Programs.Degenerate.Rank
import TensorEngine.Proofs.Programs.Rate.Master
import TensorEngine.Proofs.RatesGeneral.TailRank
import TensorEngine.Proofs.LearningRateTransfer.ZeroReadoutGaussian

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

/-- P74 (4)–(7), the projected innovation and the transpose correction in empirical row coordinates. -/
theorem opposite_class_slots_rate (hφ : GenX.JointPL φ) {K k : ℕ}
    (ih : parameterRate mat tr σ φ K k) (hc : ∀ t, newSlotRate mat tr σ φ K k t 0) :
    ∀ t q, q = 1 ∨ q = 2 → newSlotRate mat tr σ φ K k t q := by
  sorry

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
  sorry

/-- P74 Prop 5.2 and Lem 4.3 give the shadow coupling for TP4b Thm 4.7.2 (`thm:scalarless_vMT`). -/
theorem momentFree_resampled_trace_rate (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ) (K : ℕ) :
    TraceRate (fun n => Limits.weightLaw n K)
      (fun _ E => GenX.resGen mat tr (GenX.xM σ φ Outer.psi0) K E)
      (fun _ E i => GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ Outer.psi0 K K) (E i)) :=
  resampled_trace_of_parameterRate mat tr σ φ hφ K
    (momentFree_parameters_rate mat tr σ φ hφ hm K K le_rfl)

end TensorEngine.Programs.OuterRate
