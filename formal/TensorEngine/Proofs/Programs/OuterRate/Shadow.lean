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

/-- P74 (4)–(7), the projected innovation and the transpose correction in empirical row coordinates. -/
theorem opposite_class_slots_rate (hφ : GenX.JointPL φ) {K k : ℕ}
    (ih : parameterRate mat tr σ φ K k) (hc : ∀ t, newSlotRate mat tr σ φ K k t 0) :
    ∀ t q, q = 1 ∨ q = 2 → newSlotRate mat tr σ φ K k t q := by
  sorry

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
