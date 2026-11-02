/- T-independence of the tanh limit output and a generic transfer lemma for in-probability limits. -/
import TensorEngine.Proofs.LearningRateTransfer.Instance.Transfer
import TensorEngine.Proofs.NetLaw.Sgd

open MeasureTheory Filter Topology
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Expansion

section Generic

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- Limits in probability are unique. -/
theorem limit_unique_of_cvp [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → ℝ} {L L' : ℝ}
    (h : CvP μ X L) (h' : CvP μ X L') : L = L' := by
  by_contra hne
  have hε : 0 < |L - L'| / 2 := half_pos (abs_pos.mpr (sub_ne_zero.mpr hne))
  have hsum := (h _ hε).add (h' _ hε)
  rw [add_zero] at hsum
  have hle : ∀ n, 1 ≤ μ n {ω | |L - L'| / 2 ≤ |X n ω - L|} + μ n {ω | |L - L'| / 2 ≤ |X n ω - L'|} := by
    intro n
    calc (1 : ENNReal) = μ n Set.univ := measure_univ.symm
      _ ≤ _ := by
        refine (measure_mono fun ω _ => ?_).trans (measure_union_le _ _)
        by_contra hω
        simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hω
        have := abs_sub_le L (X n ω) L'
        rw [abs_sub_comm L (X n ω)] at this
        linarith [hω.1, hω.2]
  have h1 : (1 : ENNReal) ≤ 0 := ge_of_tendsto' hsum hle
  exact absurd h1 (by simp)

/-- If a bound on a continuous-in-limit combination holds on events of non-vanishing probability, it holds
    for the limits. -/
theorem limit_le_of_frequently_good [∀ n, IsProbabilityMeasure (μ n)] {X Y Z : ∀ n, Ω n → ℝ} {x y z : ℝ}
    (hX : CvP μ X x) (hY : CvP μ Y y) (hZ : CvP μ Z z) (G : ∀ n, Set (Ω n))
    (hG : ∃ c : ENNReal, 0 < c ∧ ∀ᶠ n in atTop, c ≤ μ n (G n)) (s B : ℝ)
    (hB : ∀ n, ∀ ω ∈ G n, |X n ω - Y n ω - s * (Z n ω - Y n ω)| ≤ B) :
    |x - y - s * (z - y)| ≤ B := by
  by_contra hlt
  rw [not_le] at hlt
  obtain ⟨c, hc, hev⟩ := hG
  have hD : CvP μ (fun n ω => X n ω - Y n ω - s * (Z n ω - Y n ω)) (x - y - s * (z - y)) :=
    (hX.sub hY).sub ((CvP.const s).mul (hZ.sub hY))
  have hε : 0 < |x - y - s * (z - y)| - B := sub_pos.mpr hlt
  have hz := hD _ hε
  have hsub : ∀ n, G n ⊆ {ω | |x - y - s * (z - y)| - B ≤
      |X n ω - Y n ω - s * (Z n ω - Y n ω) - (x - y - s * (z - y))|} := by
    intro n ω hω
    have h1 := hB n ω hω
    have h2 := abs_sub_abs_le_abs_sub (x - y - s * (z - y)) (X n ω - Y n ω - s * (Z n ω - Y n ω))
    rw [abs_sub_comm (x - y - s * (z - y))] at h2
    change |x - y - s * (z - y)| - B ≤ |X n ω - Y n ω - s * (Z n ω - Y n ω) - (x - y - s * (z - y))|
    linarith
  have hlow : ∀ᶠ n in atTop, c ≤ μ n {ω | |x - y - s * (z - y)| - B ≤
      |X n ω - Y n ω - s * (Z n ω - Y n ω) - (x - y - s * (z - y))|} :=
    hev.mono fun n hn => hn.trans (measure_mono (hsub n))
  have := ge_of_tendsto hz hlow
  exact absurd (lt_of_lt_of_le hc this) (by simp)

end Generic

section Tanh

/-- The T-free tanh SGD output after `t` steps from the iid network. -/
def sgdOutput (y η : ℝ) (t n : ℕ)
    (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) : ℝ :=
  netOut Real.tanh (sgdRun Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) η θ t).2.1
    (sgdRun Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) η θ t).1
    (sgdRun Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) η θ t).2.2 ![1, 0]

/-- The T-free iid network output converges in probability to the T-step limit moment. -/
theorem sgd_limit_netLaw_tanh (y η : ℝ) {T t : ℕ} (ht : t ≤ T) :
    CvP (fun n => netLawD 2 n) (sgdOutput y η t)
      (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η) := by
  have hl : Lip (fun f : ℝ => f - y) := ⟨1, zero_le_one, fun x z => by simp⟩
  have hB : ∀ x, |1 - Real.tanh x ^ 2| ≤ 1 := fun x => by
    rw [abs_of_nonneg (sub_nonneg.mpr (tanh_sq_le_one x))]
    linarith [sq_nonneg (Real.tanh x)]
  exact sgd_out_limit_netLaw Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y)
    Instance.continuous_tanh.measurable (continuous_const.sub (Instance.continuous_tanh.pow 2)).measurable (by fun_prop) η T t
    (tExec_out_limit_free lip_tanh lip_dtanh hB hl (η := η) (T := T) ht)

/-- The limit output after `t` steps does not depend on the horizon T ≥ t. -/
theorem tanh_limitingOutput_indep (y η : ℝ) {T T' t : ℕ} (h : t ≤ T) (h' : t ≤ T') :
    limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η =
      limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T' t η :=
  limit_unique_of_cvp (sgd_limit_netLaw_tanh y η h) (sgd_limit_netLaw_tanh y η h')

/-- One step: the limit output is `F (η y)` for every horizon T ≥ 1. -/
theorem tanh_limitingOutput_step_one (y η : ℝ) {T : ℕ} (hT : 1 ≤ T) :
    limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T 1 η = Instance.F (η * y) := by
  rw [tanh_limitingOutput_indep y η hT le_rfl, Instance.limitingOutput_one_step]

/-- Before any step the limit output is zero, for every horizon. -/
theorem tanh_limitingOutput_zero (y η : ℝ) (T : ℕ) :
    limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T 0 η = 0 := by
  rw [tanh_limitingOutput_indep y η (Nat.zero_le T) (Nat.zero_le 1),
    ← Instance.initial_output_zero y η (m := 5) (by norm_num),
    Instance.Identification.parameter_stage (tMat 1) (tTr 1) (fun _ => 1)
      (tPhi Real.tanh Instance.d (fun f => f - y) η 1) (tPsi Real.tanh Instance.d (fun f => f - y) η 1)
      (show 5 ≤ 5 by omega) 4 (by norm_num) (by norm_num),
    Instance.Identification.parameter_row (tMat 1) (tTr 1) (fun _ => 1)
      (tPhi Real.tanh Instance.d (fun f => f - y) η 1) (tPsi Real.tanh Instance.d (fun f => f - y) η 1) 4 le_rfl]
  rfl

end Tanh

#print axioms limit_unique_of_cvp
#print axioms limit_le_of_frequently_good
#print axioms tanh_limitingOutput_indep
#print axioms tanh_limitingOutput_step_one
#print axioms tanh_limitingOutput_zero

end TensorEngine.LearningRateTransfer.Expansion
