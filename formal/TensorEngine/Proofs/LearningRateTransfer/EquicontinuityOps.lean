/- Finite sums and parameter multiplication for the training equicontinuity calculus. -/
import TensorEngine.Proofs.LearningRateTransfer.EquicontinuityAlgebra

open MeasureTheory Filter Topology Finset Set

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs Programs.Stab

variable {M : ℕ} {I : Set ℝ}
  {F G : ∀ n, (Idx M n → ℝ) → ℝ → Fin n → ℝ}

theorem MsEquicont.congr_on_event (hF : MsEquicont I F)
    {E : ∀ n, Set (Idx M n → ℝ)}
    (hE : Tendsto (fun n => matsLaw M n (E n)) atTop (nhds 0))
    (heq : ∀ n Ws, Ws ∉ E n → ∀ η ∈ I, F n Ws η = G n Ws η) : MsEquicont I G := by
  intro ε hε
  obtain ⟨δ, hδ, hm⟩ := hF ε hε
  refine ⟨δ, hδ, tendsto_measure_zero_of_subset ?_ hE hm⟩
  rintro n Ws ⟨η, hη, ζ, hζ, hd, hb⟩
  by_cases hw : Ws ∈ E n
  · exact Or.inl hw
  · right
    exact ⟨η, hη, ζ, hζ, hd, by simpa only [heq n Ws hw η hη, heq n Ws hw ζ hζ] using hb⟩

theorem MsEquicont.congr (hF : MsEquicont I F)
    (heq : ∀ n Ws, ∀ η ∈ I, F n Ws η = G n Ws η) : MsEquicont I G :=
  hF.congr_on_event (E := fun _ => ∅) (by simp) (fun n Ws _ η hη => heq n Ws η hη)

theorem MsEquicont.finset_sum {α : Type*} (s : Finset α)
    (F : α → ∀ n, (Idx M n → ℝ) → ℝ → Fin n → ℝ)
    (hF : ∀ a ∈ s, MsEquicont I (F a)) :
    MsEquicont I (fun n Ws η i => ∑ a ∈ s, F a n Ws η i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (MsEquicont.constant (I := I) (fun n Ws i => (0 : ℝ)))
  | @insert a s ha ih =>
      have h1 := hF a (mem_insert_self _ _)
      have h2 := ih (fun b hb => hF b (mem_insert_of_mem hb))
      simpa only [sum_insert ha] using h1.add h2

/-- Multiplication by the candidate learning rate preserves a mean-square modulus on bounded sets. -/
theorem MsEquicont.param_mul (hF : MsEquicont I F) (hbound : UniformMsBound I F)
    {B : ℝ} (hB : 0 ≤ B) (hI : ∀ η ∈ I, |η| ≤ B) :
    MsEquicont I (fun n Ws η i => η * F n Ws η i) := by
  obtain ⟨C, hC, hb⟩ := hbound
  intro ε hε
  let e := ε / (4 * (B ^ 2 + 1))
  have he : 0 < e := by
    dsimp [e]
    positivity
  obtain ⟨δ0, hδ0, hm⟩ := hF e he
  let δ := min δ0 (min 1 (ε / (4 * (C + 1))))
  have hδ : 0 < δ := lt_min hδ0 (lt_min zero_lt_one (by positivity))
  refine ⟨δ, hδ, tendsto_measure_zero_of_subset ?_ hb hm⟩
  rintro n Ws ⟨η, hη, ζ, hζ, hdist, hbad⟩
  by_cases hw : ∃ a ∈ I, C < ms (F n Ws a)
  · exact Or.inl hw
  · right
    refine ⟨η, hη, ζ, hζ, hdist.trans (min_le_left _ _), ?_⟩
    by_contra hsmall
    have hz : ms (F n Ws ζ) ≤ C := le_of_not_gt (fun h => hw ⟨ζ, hζ, h⟩)
    have heta : η ^ 2 ≤ B ^ 2 := by
      have h := pow_le_pow_left₀ (abs_nonneg η) (hI η hη) 2
      simpa only [sq_abs] using h
    have hi : ∀ i, (η * F n Ws η i - ζ * F n Ws ζ i) ^ 2 ≤
        2 * B ^ 2 * (F n Ws η i - F n Ws ζ i) ^ 2 +
          2 * (η - ζ) ^ 2 * F n Ws ζ i ^ 2 := by
      intro i
      have hmul := mul_le_mul_of_nonneg_right heta (sq_nonneg (F n Ws η i - F n Ws ζ i))
      nlinarith [sq_nonneg (η * (F n Ws η i - F n Ws ζ i) - (η - ζ) * F n Ws ζ i)]
    have havg : ms (fun i => η * F n Ws η i - ζ * F n Ws ζ i) ≤
        2 * B ^ 2 * ms (fun i => F n Ws η i - F n Ws ζ i) +
          2 * (η - ζ) ^ 2 * ms (F n Ws ζ) := by
      unfold ms
      rw [mul_div_assoc', mul_div_assoc', ← add_div, mul_sum, mul_sum, ← sum_add_distrib]
      exact div_le_div_of_nonneg_right (sum_le_sum fun i _ => hi i) (Nat.cast_nonneg _)
    have hd1 : |η - ζ| ≤ 1 := hdist.trans ((min_le_right _ _).trans (min_le_left _ _))
    have hd2 : |η - ζ| ≤ ε / (4 * (C + 1)) :=
      hdist.trans ((min_le_right _ _).trans (min_le_right _ _))
    have hdsq : (η - ζ) ^ 2 ≤ |η - ζ| := by nlinarith [abs_nonneg (η - ζ), sq_abs (η - ζ)]
    have hterm : 2 * (η - ζ) ^ 2 * ms (F n Ws ζ) ≤ ε / 2 := by
      have h1 := mul_le_mul_of_nonneg_left hz (show 0 ≤ 2 * (η - ζ) ^ 2 by positivity)
      have h2 := mul_le_mul_of_nonneg_right hdsq (show 0 ≤ 2 * C by positivity)
      have h3 := (le_div_iff₀ (show 0 < 4 * (C + 1) by positivity)).mp hd2
      nlinarith [abs_nonneg (η - ζ)]
    have heq : 4 * (B ^ 2 + 1) * e = ε := by
      dsimp [e]
      field_simp
    have hmnon := ms_nonneg (fun i => F n Ws η i - F n Ws ζ i)
    have hprod := mul_lt_mul_of_pos_left (lt_of_not_ge hsmall)
      (show 0 < 2 * (B ^ 2 + 1) by positivity)
    nlinarith [sq_nonneg B]

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.MsEquicont.param_mul
