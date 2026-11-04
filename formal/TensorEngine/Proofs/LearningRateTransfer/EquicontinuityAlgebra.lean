/- Algebraic closure of compact mean-square equicontinuity. -/
import TensorEngine.Proofs.LearningRateTransfer.Equicontinuity
import TensorEngine.Proofs.LearningRateTransfer.EquicontinuityProductBound
import TensorEngine.Proofs.LearningRateTransferOneStep

open MeasureTheory Filter Topology Finset Set

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs Programs.Stab LearningRateTransferOneStep

variable {M : ℕ} {I : Set ℝ}
  {F G H : ∀ n, (Idx M n → ℝ) → ℝ → Fin n → ℝ}

/-- A simultaneous deterministic second-moment bound with vanishing failure probability. -/
def UniformMsBound (I : Set ℝ)
    (F : ∀ n, (Idx M n → ℝ) → ℝ → Fin n → ℝ) : Prop :=
  ∃ B : ℝ, 0 ≤ B ∧ Tendsto (fun n => matsLaw M n
    {Ws | ∃ η ∈ I, B < ms (F n Ws η)}) atTop (nhds 0)

theorem MsEquicont.of_le_add_on (hF : MsEquicont I F) (hG : MsEquicont I G)
    {E : ∀ n, Set (Idx M n → ℝ)} {C : ℝ}
    (hE : Tendsto (fun n => matsLaw M n (E n)) atTop (nhds 0))
    (hle : ∀ n Ws, ∀ η ∈ I, ∀ ζ ∈ I, Ws ∉ E n →
      ms (fun i => H n Ws η i - H n Ws ζ i) ≤ C *
        (ms (fun i => F n Ws η i - F n Ws ζ i) +
          ms (fun i => G n Ws η i - G n Ws ζ i))) : MsEquicont I H := by
  intro ε hε
  let e := ε / (2 * (|C| + 1))
  have he : 0 < e := by
    dsimp [e]
    positivity
  obtain ⟨δF, hδF, hmodF⟩ := hF e he
  obtain ⟨δG, hδG, hmodG⟩ := hG e he
  refine ⟨min δF δG, lt_min hδF hδG, ?_⟩
  apply tendsto_measure_zero_of_subset (hA := hE)
    (hB := tendsto_measure_zero_of_subset (fun _ _ h => h) hmodF hmodG)
  rintro n Ws ⟨η, hη, ζ, hζ, hδ, hbad⟩
  by_cases hw : Ws ∈ E n
  · exact Or.inl hw
  · right
    by_cases h1 : e ≤ ms (fun i => F n Ws η i - F n Ws ζ i)
    · exact Or.inl ⟨η, hη, ζ, hζ, hδ.trans (min_le_left _ _), h1⟩
    · right
      refine ⟨η, hη, ζ, hζ, hδ.trans (min_le_right _ _), ?_⟩
      by_contra h2
      have hb := hle n Ws η hη ζ hζ hw
      have hm := add_nonneg (ms_nonneg (fun i => F n Ws η i - F n Ws ζ i))
        (ms_nonneg (fun i => G n Ws η i - G n Ws ζ i))
      have hc := mul_le_mul_of_nonneg_right (le_abs_self C) hm
      have hs : ms (fun i => F n Ws η i - F n Ws ζ i) +
          ms (fun i => G n Ws η i - G n Ws ζ i) < 2 * e :=
        by linarith [lt_of_not_ge h1, lt_of_not_ge h2]
      have ht := mul_lt_mul_of_pos_left hs (show 0 < |C| + 1 by positivity)
      have heq : (|C| + 1) * (2 * e) = ε := by
        dsimp [e]
        field_simp
      rw [heq] at ht
      nlinarith

theorem MsEquicont.of_le (hF : MsEquicont I F) {C : ℝ}
    (hle : ∀ n Ws, ∀ η ∈ I, ∀ ζ ∈ I,
      ms (fun i => H n Ws η i - H n Ws ζ i) ≤ C *
        ms (fun i => F n Ws η i - F n Ws ζ i)) : MsEquicont I H := by
  apply hF.of_le_add_on hF (E := fun _ => ∅) (C := C / 2)
    (by simp)
  intro n Ws η hη ζ hζ _
  convert hle n Ws η hη ζ hζ using 1
  ring

theorem MsEquicont.add (hF : MsEquicont I F) (hG : MsEquicont I G) :
    MsEquicont I (fun n Ws η i => F n Ws η i + G n Ws η i) := by
  apply hF.of_le_add_on hG (E := fun _ => ∅) (C := 2) (by simp)
  intro n Ws η _ ζ _ _
  have h := ms_add_le (fun i => F n Ws η i - F n Ws ζ i)
    (fun i => G n Ws η i - G n Ws ζ i)
  have he : (fun i => F n Ws η i + G n Ws η i - (F n Ws ζ i + G n Ws ζ i)) =
      (fun i => F n Ws η i - F n Ws ζ i) + (fun i => G n Ws η i - G n Ws ζ i) := by
    ext i
    simp only [Pi.add_apply]
    ring
  rw [he]
  linarith

theorem MsEquicont.const_mul (hF : MsEquicont I F) (c : ℝ) :
    MsEquicont I (fun n Ws η i => c * F n Ws η i) := by
  apply hF.of_le (C := c ^ 2)
  intro n Ws η _ ζ _
  simpa only [← mul_sub] using (ms_mul_const c (fun i => F n Ws η i - F n Ws ζ i)).le

theorem MsEquicont.neg (hF : MsEquicont I F) :
    MsEquicont I (fun n Ws η i => -F n Ws η i) := by
  simpa using hF.const_mul (-1)

theorem MsEquicont.sub (hF : MsEquicont I F) (hG : MsEquicont I G) :
    MsEquicont I (fun n Ws η i => F n Ws η i - G n Ws η i) := by
  simpa only [sub_eq_add_neg] using hF.add hG.neg

theorem MsEquicont.lipschitz (hF : MsEquicont I F) {φ : ℝ → ℝ} {L : ℝ}
    (hL : 0 ≤ L) (hφ : ∀ x y, |φ x - φ y| ≤ L * |x - y|) :
    MsEquicont I (fun n Ws η i => φ (F n Ws η i)) := by
  apply hF.of_le (C := L ^ 2)
  intro n Ws η _ ζ _
  exact ms_lip hL hφ _ _

theorem MsEquicont.constant (F : ∀ n, (Idx M n → ℝ) → Fin n → ℝ) :
    MsEquicont I (fun n Ws _ => F n Ws) := by
  intro ε hε
  refine ⟨1, by norm_num, ?_⟩
  have he : ∀ n, {Ws | ∃ η ∈ I, ∃ ζ ∈ I, |η - ζ| ≤ 1 ∧
      ε ≤ ms (fun i => F n Ws i - F n Ws i)} = ∅ := by
    intro n
    ext Ws
    simp [ms, not_le.mpr hε]
  simp only [he, measure_empty]
  exact tendsto_const_nhds

theorem MsEquicont.mul_bounded (hF : MsEquicont I F) (hG : MsEquicont I G)
    (hui : UniformEmpUI I F) {B : ℝ}
    (hb : ∀ n Ws, ∀ η ∈ I, ∀ i, |G n Ws η i| ≤ B) :
    MsEquicont I (fun n Ws η i => F n Ws η i * G n Ws η i) := by
  intro ε hε
  obtain ⟨R, _, htail⟩ := hui (ε / (3 * (8 * B ^ 2 + 1))) (by positivity)
  obtain ⟨δF, hδF, hmodF⟩ := hF (ε / (3 * (2 * B ^ 2 + 1))) (by positivity)
  obtain ⟨δG, hδG, hmodG⟩ := hG (ε / (3 * (2 * R ^ 2 + 1))) (by positivity)
  refine ⟨min δF δG, lt_min hδF hδG, ?_⟩
  apply tendsto_measure_zero_of_subset (hA := hmodF)
    (hB := tendsto_measure_zero_of_subset (fun _ _ h => h) hmodG htail)
  rintro n Ws ⟨η, hη, ζ, hζ, hδ, hbad⟩
  by_cases h1 : ε / (3 * (2 * B ^ 2 + 1)) ≤
      ms (fun i => F n Ws η i - F n Ws ζ i)
  · exact Or.inl ⟨η, hη, ζ, hζ, hδ.trans (min_le_left _ _), h1⟩
  · right
    by_cases h2 : ε / (3 * (2 * R ^ 2 + 1)) ≤
        ms (fun i => G n Ws η i - G n Ws ζ i)
    · exact Or.inl ⟨η, hη, ζ, hζ, hδ.trans (min_le_right _ _), h2⟩
    · right
      refine ⟨η, hη, ?_⟩
      by_contra h3
      have hbnd := ms_bounded_product_le (F n Ws η) (F n Ws ζ)
        (G n Ws η) (G n Ws ζ) R (hb n Ws η hη) (hb n Ws ζ hζ)
      change _ ≤ _ + _ + 8 * B ^ 2 * empTail (F n Ws η) R at hbnd
      have small : ∀ c x : ℝ, 0 ≤ c → 0 ≤ x → x < ε / (3 * (c + 1)) →
          c * x < ε / 3 := by
        intro c x hc hx hh
        have ht := (lt_div_iff₀ (show 0 < 3 * (c + 1) by positivity)).mp hh
        nlinarith
      have e1 := small (2 * B ^ 2) _ (by positivity) (ms_nonneg _) (lt_of_not_ge h1)
      have e2 := small (2 * R ^ 2) _ (by positivity) (ms_nonneg _) (lt_of_not_ge h2)
      have e3 := small (8 * B ^ 2) _ (by positivity) (empTail_nonneg _ _) (lt_of_not_ge h3)
      linarith

theorem MsEquicont.scalar_mul {c : ∀ n, (Idx M n → ℝ) → ℝ → ℝ}
    (hc : MsEquicont I (fun n Ws η _ => c n Ws η)) (hF : MsEquicont I F)
    (hcb : UniformMsBound I (fun n Ws η _ => c n Ws η)) (hFb : UniformMsBound I F) :
    MsEquicont I (fun n Ws η i => c n Ws η * F n Ws η i) := by
  obtain ⟨B, hB, hbadB⟩ := hcb
  obtain ⟨D, hD, hbadD⟩ := hFb
  apply hc.of_le_add_on hF (C := 2 * (B + D))
    (E := fun n => {Ws | ∃ η ∈ I, B < ms (fun _ : Fin n => c n Ws η)} ∪
      {Ws | ∃ η ∈ I, D < ms (F n Ws η)})
    (tendsto_measure_zero_of_subset (fun _ _ h => h) hbadB hbadD)
  intro n Ws η hη ζ hζ hgood
  by_cases hn : n = 0
  · subst n
    simp [ms]
  · have hn' := Nat.pos_of_ne_zero hn
    have hci : c n Ws η ^ 2 ≤ B := by
      by_contra hh
      apply hgood
      exact Or.inl ⟨η, hη, by simpa [ms_const_eq_square hn'] using lt_of_not_ge hh⟩
    have hfv : ms (F n Ws ζ) ≤ D := by
      by_contra hh
      exact hgood (Or.inr ⟨ζ, hζ, lt_of_not_ge hh⟩)
    have h := ms_scalar_product_sub_le (c n Ws η) (c n Ws ζ) (F n Ws η) (F n Ws ζ)
    have h1 := mul_le_mul_of_nonneg_right hci (ms_nonneg (fun i => F n Ws η i - F n Ws ζ i))
    have h2 := mul_le_mul_of_nonneg_left hfv (sq_nonneg (c n Ws η - c n Ws ζ))
    rw [ms_const_eq_square hn']
    nlinarith [mul_nonneg hB (sq_nonneg (c n Ws η - c n Ws ζ)),
      mul_nonneg hD (ms_nonneg (fun i => F n Ws η i - F n Ws ζ i))]

theorem MsEquicont.inner (hF : MsEquicont I F) (hG : MsEquicont I G)
    (hFb : UniformMsBound I F) (hGb : UniformMsBound I G) :
    MsEquicont I (fun n Ws η _ => (∑ i, F n Ws η i * G n Ws η i) / n) := by
  obtain ⟨B, hB, hbadB⟩ := hFb
  obtain ⟨D, hD, hbadD⟩ := hGb
  apply hF.of_le_add_on hG (C := 2 * (B + D))
    (E := fun n => {Ws | ∃ η ∈ I, B < ms (F n Ws η)} ∪
      {Ws | ∃ η ∈ I, D < ms (G n Ws η)})
    (tendsto_measure_zero_of_subset (fun _ _ h => h) hbadB hbadD)
  intro n Ws η hη ζ hζ hgood
  by_cases hn : n = 0
  · subst n
    simp [ms]
  · have hn' := Nat.pos_of_ne_zero hn
    have hf : ms (F n Ws η) ≤ B := by
      by_contra hh
      exact hgood (Or.inl ⟨η, hη, lt_of_not_ge hh⟩)
    have hg : ms (G n Ws ζ) ≤ D := by
      by_contra hh
      exact hgood (Or.inr ⟨ζ, hζ, lt_of_not_ge hh⟩)
    rw [ms_const_eq_square hn']
    have h := avg_inner_sub_sq_le (F n Ws η) (F n Ws ζ) (G n Ws η) (G n Ws ζ)
    have h1 := mul_le_mul_of_nonneg_right hf (ms_nonneg (fun i => G n Ws η i - G n Ws ζ i))
    have h2 := mul_le_mul_of_nonneg_left hg (ms_nonneg (fun i => F n Ws η i - F n Ws ζ i))
    nlinarith [mul_nonneg hB (ms_nonneg (fun i => F n Ws η i - F n Ws ζ i)),
      mul_nonneg hD (ms_nonneg (fun i => G n Ws η i - G n Ws ζ i))]

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.MsEquicont.mul_bounded
#print axioms TensorEngine.LearningRateTransfer.MsEquicont.scalar_mul
#print axioms TensorEngine.LearningRateTransfer.MsEquicont.inner
