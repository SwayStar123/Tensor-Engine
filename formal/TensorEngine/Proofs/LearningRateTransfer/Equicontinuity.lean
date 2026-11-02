/- Compact mean-square equicontinuity and empirical uniform integrability. -/
import Mathlib.Topology.MetricSpace.Pseudo.Constructions
import TensorEngine.Proofs.Programs.Stability.Inputs

open MeasureTheory Filter Topology Finset Set

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs

/-- The empirical second-moment tail of a width-indexed vector. -/
def empTail {n : ℕ} (x : Fin n → ℝ) (R : ℝ) : ℝ :=
  (∑ i, if R < |x i| then x i ^ 2 else 0) / n

/-- A deterministic mean-square modulus outside events whose probability tends to zero. -/
def MsEquicont {M : ℕ} (I : Set ℝ)
    (F : ∀ n, (Idx M n → ℝ) → ℝ → Fin n → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧
    Tendsto (fun n => matsLaw M n {Ws | ∃ η ∈ I, ∃ ζ ∈ I,
      |η - ζ| ≤ δ ∧ ε ≤ Stab.ms (fun i => F n Ws η i - F n Ws ζ i)}) atTop (nhds 0)

/-- Empirical uniform integrability simultaneously over a parameter set. -/
def UniformEmpUI {M : ℕ} (I : Set ℝ)
    (F : ∀ n, (Idx M n → ℝ) → ℝ → Fin n → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ R : ℝ, 0 ≤ R ∧
    Tendsto (fun n => matsLaw M n {Ws | ∃ η ∈ I, ε ≤ empTail (F n Ws η) R}) atTop (nhds 0)

lemma empTail_nonneg {n : ℕ} (x : Fin n → ℝ) (R : ℝ) : 0 ≤ empTail x R := by
  exact div_nonneg (sum_nonneg fun _ _ => by split_ifs <;> positivity) (Nat.cast_nonneg _)

lemma empTail_antitone {n : ℕ} (x : Fin n → ℝ) {R S : ℝ} (hRS : R ≤ S) :
    empTail x S ≤ empTail x R := by
  unfold empTail
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply sum_le_sum
  intro i _
  split_ifs with hS hR hR
  · rfl
  · exact False.elim (hR (hRS.trans_lt hS))
  · positivity
  · rfl

lemma ms_le_sq_add_empTail {n : ℕ} (x : Fin n → ℝ) {R : ℝ} (hR : 0 ≤ R) :
    Stab.ms x ≤ R ^ 2 + empTail x R := by
  have hi : ∀ i, x i ^ 2 ≤ R ^ 2 + (if R < |x i| then x i ^ 2 else 0) := by
    intro i
    split_ifs with h
    · nlinarith [sq_nonneg R]
    · have hs := pow_le_pow_left₀ (abs_nonneg (x i)) (le_of_not_gt h) 2
      simpa only [sq_abs, add_zero] using hs
  have hs := sum_le_sum fun i (_ : i ∈ (univ : Finset (Fin n))) => hi i
  by_cases hn : n = 0
  · subst n
    simp only [Stab.ms, empTail, Finset.univ_eq_empty, sum_empty, Nat.cast_zero, div_zero, add_zero]
    exact sq_nonneg _
  · have hn0 : 0 < (n : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
    unfold Stab.ms empTail
    apply (div_le_iff₀ hn0).mpr
    simp only [sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at hs
    rw [add_mul, div_mul_cancel₀ _ hn0.ne']
    nlinarith

/-- Uniform empirical tails also bound all empirical second moments on a common event. -/
theorem UniformEmpUI.uniform_ms_bound {M : ℕ} {I : Set ℝ}
    {F : ∀ n, (Idx M n → ℝ) → ℝ → Fin n → ℝ} (hF : UniformEmpUI I F) :
    ∃ C : ℝ, 0 < C ∧ Tendsto (fun n => matsLaw M n
      {Ws | ∃ η ∈ I, C ≤ Stab.ms (F n Ws η)}) atTop (nhds 0) := by
  obtain ⟨R, hR, htail⟩ := hF 1 zero_lt_one
  refine ⟨R ^ 2 + 1, by positivity, Stab.tendsto_measure_zero_of_subset' ?_ htail⟩
  rintro n Ws ⟨η, hη, hbad⟩
  exact ⟨η, hη, by linarith [ms_le_sq_add_empTail (F n Ws η) hR]⟩

/-- L2 approximation transfers empirical tails; no coordinate maximum is used. -/
lemma empTail_compare {n : ℕ} (x y : Fin n → ℝ) {R : ℝ} (hR : 0 ≤ R) :
    empTail x (2 * R) ≤ 4 * Stab.ms (fun i => x i - y i) + 2 * empTail y R := by
  have hi : ∀ i, (if 2 * R < |x i| then x i ^ 2 else 0) ≤
      4 * (x i - y i) ^ 2 + 2 * (if R < |y i| then y i ^ 2 else 0) := by
    intro i
    by_cases hx : 2 * R < |x i|
    · rw [if_pos hx]
      by_cases hy : R < |y i|
      · rw [if_pos hy]
        nlinarith [sq_nonneg (x i - 2 * y i), sq_nonneg (x i - y i)]
      · rw [if_neg hy]
        have htri : |x i| ≤ |x i - y i| + |y i| := by
          simpa using abs_sub_le (x i) (y i) 0
        have hb : |x i| ≤ 2 * |x i - y i| := by linarith [le_of_not_gt hy]
        have hs := pow_le_pow_left₀ (abs_nonneg (x i)) hb 2
        simp only [mul_pow, sq_abs] at hs
        nlinarith
    · rw [if_neg hx]
      positivity
  unfold empTail Stab.ms
  rw [mul_div_assoc', mul_div_assoc', ← add_div, mul_sum, mul_sum, ← sum_add_distrib]
  exact div_le_div_of_nonneg_right (sum_le_sum fun i _ => hi i) (Nat.cast_nonneg _)

/-- Pointwise empirical integrability becomes uniform when the family is compact in mean square. -/
theorem uniformEmpUI_of_msEquicont {M : ℕ} {I : Set ℝ}
    {F : ∀ n, (Idx M n → ℝ) → ℝ → Fin n → ℝ}
    (hI : IsCompact I) (hF : MsEquicont I F)
    (hui : ∀ η ∈ I, Stab.EmpUI (fun n Ws => F n Ws η)) : UniformEmpUI I F := by
  classical
  intro ε hε
  obtain ⟨δ, hδ, hmod⟩ := hF (ε / 8) (by positivity)
  obtain ⟨S, hSI, hS, hcover⟩ := hI.finite_cover_balls hδ
  let N := hS.toFinset
  have hN : ∀ η ∈ N, η ∈ I := fun η hη => hSI (hS.mem_toFinset.mp hη)
  have hnet : ∀ η ∈ I, ∃ ζ ∈ N, |η - ζ| ≤ δ := by
    intro η hη
    obtain ⟨ζ, hζ, hdist⟩ := mem_iUnion₂.mp (hcover hη)
    exact ⟨ζ, hS.mem_toFinset.mpr hζ, by simpa [Metric.mem_ball, Real.dist_eq] using hdist.le⟩
  have hr : ∀ η : ℝ, ∃ R : ℝ, η ∈ N →
      Tendsto (fun n => matsLaw M n {Ws | ε / 4 ≤ empTail (F n Ws η) R}) atTop (nhds 0) := by
    intro η
    by_cases hη : η ∈ N
    · obtain ⟨R, hR⟩ := hui η (hN η hη) (ε / 4) (by positivity)
      exact ⟨R, fun _ => hR⟩
    · exact ⟨0, fun h => False.elim (hη h)⟩
  choose r hr using hr
  let R := ∑ η ∈ N, |r η|
  have hR : 0 ≤ R := sum_nonneg fun _ _ => abs_nonneg _
  have hle : ∀ η ∈ N, r η ≤ R := by
    intro η hη
    exact (le_abs_self _).trans (single_le_sum (f := fun ζ => |r ζ|) (fun _ _ => abs_nonneg _) hη)
  refine ⟨2 * R, by positivity, ?_⟩
  have hsum : Tendsto (fun n => matsLaw M n {Ws | ∃ η ∈ I, ∃ ζ ∈ I,
      |η - ζ| ≤ δ ∧ ε / 8 ≤ Stab.ms (fun i => F n Ws η i - F n Ws ζ i)} +
      ∑ η ∈ N, matsLaw M n {Ws | ε / 4 ≤ empTail (F n Ws η) (r η)}) atTop (nhds 0) := by
    simpa using hmod.add (tendsto_finsetSum N fun η hη => hr η hη)
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le)
  intro n
  have hsub : {Ws | ∃ η ∈ I, ε ≤ empTail (F n Ws η) (2 * R)} ⊆
      {Ws | ∃ η ∈ I, ∃ ζ ∈ I,
        |η - ζ| ≤ δ ∧ ε / 8 ≤ Stab.ms (fun i => F n Ws η i - F n Ws ζ i)} ∪
      {Ws | ∃ η ∈ N, ε / 4 ≤ empTail (F n Ws η) (r η)} := by
    rintro Ws ⟨η, hη, hbad⟩
    obtain ⟨ζ, hζ, hdist⟩ := hnet η hη
    by_cases hms : ε / 8 ≤ Stab.ms (fun i => F n Ws η i - F n Ws ζ i)
    · exact Or.inl ⟨η, hη, ζ, hN ζ hζ, hdist, hms⟩
    · right
      refine ⟨ζ, hζ, ?_⟩
      have hc := empTail_compare (F n Ws η) (F n Ws ζ) hR
      have hm := empTail_antitone (F n Ws ζ) (hle ζ hζ)
      linarith [lt_of_not_ge hms]
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add le_rfl ?_))
  have hs : {Ws | ∃ η ∈ N, ε / 4 ≤ empTail (F n Ws η) (r η)} =
      ⋃ η ∈ N, {Ws | ε / 4 ≤ empTail (F n Ws η) (r η)} := by
    ext Ws
    simp
  rw [hs]
  exact measure_biUnion_finset_le _ _

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.uniformEmpUI_of_msEquicont
