/- No atom at the kink for Adam (area TrainingNoAtom), continued: the union over pattern histories. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Training.Law
import TensorEngine.Proofs.TrainingNoAtom.AdamLip
import TensorEngine.Proofs.TrainingNoAtom.AdamRows
import TensorEngine.Proofs.TrainingNoAtom.Contraction

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

open Training

variable {d : ℕ}

lemma fz_congr (β₁ β₂ ε η : ℝ) {W W' : ℕ → Fin d → ℝ} :
    ∀ t, (∀ s < t, W s = W' s) → fz β₁ β₂ ε η W t = fz β₁ β₂ ε η W' t
  | 0 => fun _ => rfl
  | t + 1 => fun h => by
      have ih := fz_congr β₁ β₂ ε η t (fun s hs => h s (by omega))
      funext Y
      simp only [fz, ih, h t (by omega)]

/-- The ℓ¹ bound of the weight vectors: ‖w_S‖₁ ≤ M γ Σ_b ‖ξ_b‖₁ / (B √d) when |ϑ_b| ≤ M. -/
def wBound (α β M : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) : ℝ :=
  M * max |α| |β| * (∑ b ∈ Finset.range B, ∑ j, |ξs b j|) / (B * Real.sqrt d)

lemma wS_l1 {α β M : ℝ} {B : ℕ} {ξs : ℕ → Fin d → ℝ} {ϑ : ℕ → ℝ} (hϑ : ∀ b < B, |ϑ b| ≤ M) (S : Finset ℕ) :
    ∑ j, |wS α β B ξs ϑ S j| ≤ wBound α β M B ξs := by
  have hM : 0 ≤ M ∨ B = 0 := by
    rcases Nat.eq_zero_or_pos B with h | h
    · exact Or.inr h
    · exact Or.inl ((abs_nonneg _).trans (hϑ 0 h))
  rcases Nat.eq_zero_or_pos B with hB | hB
  · subst hB
    simp [wS, wBound]
  have hM0 : 0 ≤ M := hM.resolve_right hB.ne'
  have hγ0 : 0 ≤ max |α| |β| := (abs_nonneg α).trans (le_max_left _ _)
  have hs0 : 0 ≤ 1 / Real.sqrt d := by positivity
  have hBp : (0 : ℝ) < B := Nat.cast_pos.2 hB
  have hc : ∀ b, |(if b ∈ S then α else β)| ≤ max |α| |β| := fun b => by
    by_cases h : b ∈ S <;> simp [h]
  have hj : ∀ j, |wS α β B ξs ϑ S j| ≤ (∑ b ∈ Finset.range B, M * max |α| |β| * (|ξs b j| * (1 / Real.sqrt d))) / B := by
    intro j
    simp only [wS]
    rw [abs_div, abs_of_pos hBp]
    refine div_le_div_of_nonneg_right ?_ hBp.le
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun b hb => ?_)
    rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg hs0]
    have := hϑ b (Finset.mem_range.1 hb)
    have := hc b
    gcongr
  calc ∑ j, |wS α β B ξs ϑ S j|
      ≤ ∑ j, (∑ b ∈ Finset.range B, M * max |α| |β| * (|ξs b j| * (1 / Real.sqrt d))) / B :=
        Finset.sum_le_sum fun j _ => hj j
    _ = wBound α β M B ξs := by
        simp only [wBound]
        rw [← Finset.sum_div, ← Finset.sum_comm]
        have : ∀ b, ∑ j, M * max |α| |β| * (|ξs b j| * (1 / Real.sqrt d))
            = M * max |α| |β| * (∑ j, |ξs b j|) * (1 / Real.sqrt d) := fun b => by
          rw [Finset.mul_sum, Finset.sum_mul]
          exact Finset.sum_congr rfl fun j _ => by ring
        rw [Finset.sum_congr rfl fun b _ => this b, ← Finset.sum_mul, ← Finset.mul_sum]
        field_simp

section
variable {α β η ε β₁ β₂ : ℝ} {B : ℕ} {ξs : ℕ → Fin d → ℝ} {θ : ℕ → ℝ}

/-- The weight vectors of a pattern history σ (zero beyond the horizon t). -/
def Wσ (α β : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (θ : ℕ → ℝ) (t : ℕ) (σ : Fin t → ↥((Finset.range B).powerset))
    (s : ℕ) : Fin d → ℝ :=
  if h : s < t then wS α β B ξs (fun b => θ (s * B + b)) (σ ⟨s, h⟩).1 else 0

/-- The frozen map of a pattern history. -/
def Fσ (α β η ε β₁ β₂ : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (θ : ℕ → ℝ) (t : ℕ) (σ : Fin t → ↥((Finset.range B).powerset))
    (x : Fin (d + 1) → ℝ) : Fin (d + 1) → ℝ :=
  (fz β₁ β₂ ε η (Wσ α β B ξs θ t σ) t (fz0 x)).z

theorem NS_Fσ (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) {M : ℝ} (t : ℕ)
    (hθ : ∀ p < t * B, |θ p| ≤ M) (σ : Fin t → ↥((Finset.range B).powerset))
    (hlip : (lipSeq (wBound α β M B ξs) η β₁ β₂ ε t).1 < 1) (hM : 0 ≤ M) :
    NS (Fσ α β η ε β₁ β₂ B ξs θ t σ) := by
  have hR : 0 ≤ wBound α β M B ξs := by
    unfold wBound
    have : 0 ≤ max |α| |β| := (abs_nonneg α).trans (le_max_left _ _)
    have : 0 ≤ ∑ b ∈ Finset.range B, ∑ j, |ξs b j| :=
      Finset.sum_nonneg fun b _ => Finset.sum_nonneg fun j _ => abs_nonneg _
    positivity
  have hW : ∀ s, ∑ j, |Wσ α β B ξs θ t σ s j| ≤ wBound α β M B ξs := by
    intro s
    by_cases h : s < t
    · simp only [Wσ, h, dite_true]
      refine wS_l1 (fun b hb => hθ _ ?_) _
      calc s * B + b < s * B + B := by omega
        _ = (s + 1) * B := by ring
        _ ≤ t * B := Nat.mul_le_mul_right B h
    · simp [Wσ, h, hR]
  have hnn := (lipSeq_nonneg (η := η) (β₂ := β₂) hR hβ₁ hβ₁' hε t).1
  have he : ∀ x y, ‖(Fσ α β η ε β₁ β₂ B ξs θ t σ x - x) - (Fσ α β η ε β₁ β₂ B ξs θ t σ y - y)‖
      ≤ (lipSeq (wBound α β M B ξs) η β₁ β₂ ε t).1 * ‖x - y‖ := fun x y => by
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
    simpa [Fσ, Real.norm_eq_abs] using
      (fz_lip (η := η) hβ₁ hβ₁' hβ₂ hβ₂' hε (Wσ α β B ξs θ t σ) hR hW x y t i).1
  have := NS_of_contraction (e := fun x => Fσ α β η ε β₁ β₂ B ξs θ t σ x - x) hlip
    (fun x y => by simpa [sub_sub_sub_comm] using he x y)
  simpa using this

/-- **No atom at the kink for Adam, t steps.** For a two-slope activation, Adam with learning rate η small enough that
    the explicit Lipschitz recursion `lipSeq` has a_t < 1 (|θ_p| ≤ M for p < tB), the row after t steps has
    no atom on any nonzero pre-activation. -/
theorem noAtom_adam (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) {M : ℝ}
    (hM : 0 ≤ M) (t : ℕ) (hθ : ∀ p < t * B, |θ p| ≤ M)
    (hlip : (lipSeq (wBound α β M B ξs) η β₁ β₂ ε t).1 < 1) {x : Fin d → ℝ} (hx : x ≠ 0) :
    stdPi (d + 1) {r | hu (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs t θ r).u x = 0} = 0 := by
  have hH := noAtom_zero x hx
  let σr : (Fin (d + 1) → ℝ) → (Fin t → ↥((Finset.range B).powerset)) := fun r s =>
    ⟨patA B ξs (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs s θ r),
      Finset.mem_powerset.2 (Finset.filter_subset _ _)⟩
  have hstate : ∀ r, pack (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs t θ r).u
      (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs t θ r).v = Fσ α β η ε β₁ β₂ B ξs θ t (σr r) r := by
    intro r
    have h1 := congrArg FS.z (rowFS_eq_fz (α := α) (β := β) (η := η) (ε := ε) (β₁ := β₁) (β₂ := β₂)
      (B := B) (ξs := ξs) θ r t)
    refine h1.trans ?_
    unfold Fσ
    rw [fz_congr β₁ β₂ ε η t (W' := Wσ α β B ξs θ t (σr r)) (fun s hs => by
      simp [rowW, Wσ, σr, hs])]
  have hsub : {r | hu (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs t θ r).u x = 0}
      ⊆ ⋃ σ : Fin t → ↥((Finset.range B).powerset),
          (Fσ α β η ε β₁ β₂ B ξs θ t σ) ⁻¹' {z | hu (Fin.init z) x = 0} := by
    intro r hr
    simp only [Set.mem_iUnion, Set.mem_preimage, Set.mem_setOf_eq]
    refine ⟨σr r, ?_⟩
    rw [← hstate r, init_pack]
    exact hr
  refine measure_mono_null hsub (measure_iUnion_null fun σ => ?_)
  exact NS_Fσ hβ₁ hβ₁' hβ₂ hβ₂' hε t hθ σ hlip hM _ hH

end

end TensorEngine.Programs.TrainNoAtom
