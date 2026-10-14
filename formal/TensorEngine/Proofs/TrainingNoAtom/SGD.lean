/- No atom at the kink at every step, batch SGD with a two-slope (relu-type) activation, and the resulting
   hypothesis-free relu limit theorem (area TrainingNoAtom).

   Every step of the limit row recursion is z ↦ (I − η K_(w_S(z))) z (`sgStep_eq_Lw`), a piecewise linear map with
   at most 2^B pieces, each invertible unless η² |w_S|² = 1 (`Lw_injective`). A piecewise linear map with
   invertible pieces maps null sets back to null sets (`NS.comp_family`), so the row after any number of steps is
   a nonsingular function of the initial Gaussian row, and the pre-activation of a nonzero input is a nonzero
   linear functional of it: no atom. The nondegeneracy condition `NonDeg` is exactly the invertibility of every
   piece, a finite list of inequalities per step on the limit loss gradients. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Training.Law
import TensorEngine.Proofs.TrainingNoAtom.Measure
import TensorEngine.Proofs.TrainingNoAtom.Piece

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

open Training

variable {d : ℕ}

/-- The nondegeneracy condition on the loss gradients θ: for every step s and every choice of slopes
    c_b ∈ {α, β} (an activation pattern), η² ‖Σ_b θ_(sB+b) c_b ξ_b‖² ≠ B² d, i.e. η |w| ≠ 1 for the vector w of
    the pattern. -/
def NonDeg (α β η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (θ : ℕ → ℝ) : Prop :=
  ∀ (s : ℕ) (c : ℕ → ℝ), (∀ b < B, c b = α ∨ c b = β) →
    η ^ 2 * ∑ j, (∑ b ∈ Finset.range B, θ (s * B + b) * c b * ξs b j) ^ 2 ≠ (B : ℝ) ^ 2 * d

/-- The nondegeneracy condition for the first T steps only. -/
def NonDegBelow (α β η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (θ : ℕ → ℝ) (T : ℕ) : Prop :=
  ∀ s < T, ∀ (c : ℕ → ℝ), (∀ b < B, c b = α ∨ c b = β) →
    η ^ 2 * ∑ j, (∑ b ∈ Finset.range B, θ (s * B + b) * c b * ξs b j) ^ 2 ≠ (B : ℝ) ^ 2 * d

lemma NonDeg.below {α β η : ℝ} {B : ℕ} {ξs : ℕ → Fin d → ℝ} {θ : ℕ → ℝ} (h : NonDeg α β η B ξs θ) (T : ℕ) :
    NonDegBelow α β η B ξs θ T := fun s _ => h s

lemma NonDegBelow.mono {α β η : ℝ} {B : ℕ} {ξs : ℕ → Fin d → ℝ} {θ : ℕ → ℝ} {T T' : ℕ}
    (h : NonDegBelow α β η B ξs θ T') (hT : T ≤ T') : NonDegBelow α β η B ξs θ T :=
  fun s hs => h s (lt_of_lt_of_le hs hT)

lemma wS_sq_sum {α β η : ℝ} {B : ℕ} {ξs : ℕ → Fin d → ℝ} {ϑ : ℕ → ℝ} (S : Finset ℕ)
    (h : η ^ 2 * ∑ j, (∑ b ∈ Finset.range B, ϑ b * (if b ∈ S then α else β) * ξs b j) ^ 2 ≠ (B : ℝ) ^ 2 * d) :
    η ^ 2 * ∑ j, wS α β B ξs ϑ S j ^ 2 ≠ 1 := by
  intro h1
  apply h
  rcases Nat.eq_zero_or_pos d with hd | hd
  · subst hd
    simp at h1
  rcases Nat.eq_zero_or_pos B with hB | hB
  · subst hB
    simp [wS] at h1
  have hd' : (0 : ℝ) < d := Nat.cast_pos.2 hd
  have hB' : (0 : ℝ) < B := Nat.cast_pos.2 hB
  have hw : ∀ j, wS α β B ξs ϑ S j
      = (∑ b ∈ Finset.range B, ϑ b * (if b ∈ S then α else β) * ξs b j) / (Real.sqrt d * B) := by
    intro j
    simp only [wS]
    have : ∑ b ∈ Finset.range B, ϑ b * (if b ∈ S then α else β) * (ξs b j * (1 / Real.sqrt d))
        = (∑ b ∈ Finset.range B, ϑ b * (if b ∈ S then α else β) * ξs b j) / Real.sqrt d := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun b _ => by ring
    rw [this, div_div]
  have hsq : Real.sqrt d ^ 2 = d := Real.sq_sqrt hd'.le
  have hs : Real.sqrt d * B ≠ 0 := by positivity
  simp only [hw, div_pow, mul_pow, hsq, ← Finset.sum_div] at h1
  field_simp at h1
  linarith

/-- **The row after t steps is a nonsingular function of the initial row** (θ with `NonDegBelow t`). -/
theorem NS_stateB {α β η : ℝ} {B : ℕ} {ξs : ℕ → Fin d → ℝ} {θ : ℕ → ℝ} (t : ℕ)
    (hθ : NonDegBelow α β η B ξs θ t) :
    NS (stateB (twoSlope α β) (slope α β) η B ξs t θ) := by
  induction t with
  | zero =>
    rw [stateB_zero]
    exact NS.id
  | succ t ih =>
    rw [stateB_succ]
    replace ih := ih (hθ.mono (Nat.le_succ t))
    refine NS.comp_family ih (ι := ↥((Finset.range B).powerset))
      (fun S => Lw η (wS α β B ξs (fun b => θ (t * B + b)) S.1)) (fun S => ?_) (fun z => ?_)
    · refine Lw_injective (wS_sq_sum S.1 ?_)
      have := hθ t (Nat.lt_succ_self t) (fun b => if b ∈ S.1 then α else β) (fun b _ => by
        by_cases hb : b ∈ S.1 <;> simp [hb])
      simpa using this
    · exact ⟨⟨pattern B ξs z, Finset.mem_powerset.2 (Finset.filter_subset _ _)⟩, sgStep_eq_Lw α β η B ξs _ z⟩

/-- **No atom at the kink after t steps.** For a nonzero input x, the limit pre-activation after t batch SGD steps
    (the per-row recursion at the loss gradients θ) has no atom at 0 under the row law N(0, I_(d+1)), when the
    nondegeneracy condition holds for the steps s < t. -/
theorem noAtom_sgd_below {α β η : ℝ} {B : ℕ} {ξs : ℕ → Fin d → ℝ} {θ : ℕ → ℝ} {t : ℕ}
    (hθ : NonDegBelow α β η B ξs θ t) {x : Fin d → ℝ} (hx : x ≠ 0) :
    stdPi (d + 1) {r | hu (rsB (twoSlope α β) (slope α β) η B ξs t θ r).1 x = 0} = 0 := by
  have h := NS_stateB t hθ _ (noAtom_zero x hx)
  convert h using 2
  ext r
  simp [stateB]

/-- **No atom at the kink, every step** (`NonDeg`). -/
theorem noAtom_sgd {α β η : ℝ} {B : ℕ} {ξs : ℕ → Fin d → ℝ} {θ : ℕ → ℝ} (hθ : NonDeg α β η B ξs θ)
    {x : Fin d → ℝ} (hx : x ≠ 0) (t : ℕ) :
    stdPi (d + 1) {r | hu (rsB (twoSlope α β) (slope α β) η B ξs t θ r).1 x = 0} = 0 :=
  noAtom_sgd_below (hθ.below t) hx

end TensorEngine.Programs.TrainNoAtom
