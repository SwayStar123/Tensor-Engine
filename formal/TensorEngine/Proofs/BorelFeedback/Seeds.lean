-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Stage

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

/-- Retained input indices in the current step's opposite class. -/
def Program.opposite (P : Program M L) (k : ℕ) : Finset ℕ :=
  retained P.mat P.tr 1 P.freeze (P.pop k).law (oppClass P.mat P.tr k)

/-- The seven P446 seed blocks: same/opposite Grams, input correlations, and opposite-row fourth-moment. -/
def SeedTest (P : Program M L) (k : ℕ) : Set (Row k × Row L → ℝ) :=
  let X := P.same k
  let U := retained P.mat P.tr 1 P.freeze (P.pop k).law (oppClass P.mat P.tr k)
  let x := fun a (p : Row k × Row L) => P.inputAt a p.1 p.2
  {F | (∃ a ∈ insert k X, ∃ b ∈ insert k X, F = fun p => x a p * x b p) ∨
    (∃ a ∈ U, ∃ b ∈ U, F = fun p => x a p * x b p) ∨
    (∃ a ∈ U, ∃ b ∈ insert k X, F = fun p => eg p.1 a * x b p) ∨
    F = fun p => (∑ a ∈ U, x a p ^ 2) ^ 2}

/-- Every seed converges on the current rank event R_k before this event is narrowed to R_(k+1). -/
def SeedRates (P : Program M L) (q : StagePolicy L) (k : ℕ) : Prop :=
  ∀ F ∈ SeedTest P k, ∀ ε > 0, resRate (k := k) fun _ =>
    (P.resampled ⁻¹' (q.event P)) ∩ {E | ε ≤ |P.stat F (P.resampled E) - P.center F|}

/-- Corrected six-product smoothing estimate, collecting every envelope cross-term into Q(D+D^(p+1)). -/
lemma smoothing_cross_terms (p : ℕ) {α D ψ W Δ τ : ℝ} (hα : α ∈ Set.Icc 0 2)
    (hD : 0 ≤ D) (hψ : 0 ≤ ψ) (hW : 0 ≤ W) (hΔ : Δ ∈ Set.Icc 0 (α * ψ + D))
    (hτ : τ ∈ Set.Icc 0 (α * ψ + D)) :
    (Δ + τ) * (W + Δ ^ p) ≤
        2 ^ (2*p + 4) * (α * (1 + ψ + W) ^ (p+2) + (1 + ψ + W) ^ (p+2) * (D + D ^ (p+1))) := by
  let R := 1 + ψ + W
  let T := max 1 D
  let B : ℝ := (4:ℝ)^p
  have hR : 1 ≤ R := by
    dsimp [R]
    linarith
  have hR₀ : 0 ≤ R := zero_le_one.trans hR
  have hT : 1 ≤ T := le_max_left _ _
  have hT₀ : 0 ≤ T := zero_le_one.trans hT
  have hB : 0 ≤ B := pow_nonneg (by norm_num) _
  have hB₁ : 1 ≤ B := one_le_pow₀ (by norm_num)
  have hψR : ψ ≤ R := by
    dsimp [R]
    linarith
  have hWR : W ≤ R := by
    dsimp [R]
    linarith
  have hRT : R ≤ R*T := le_mul_of_one_le_right hR₀ hT
  have hTR : T ≤ R*T := le_mul_of_one_le_left hT₀ hR
  have hDT : D ≤ R*T := (le_max_right _ _).trans hTR
  have hαψ : α*ψ ≤ 2*(R*T) :=
    mul_le_mul hα.2 (hψR.trans hRT) hψ (by norm_num)
  have hΔT : Δ ≤ 4*R*T := by linarith [hΔ.2]
  have hpR : R^p ≤ R^(p+1) := pow_le_pow_right₀ hR (Nat.le_succ _)
  have hpow : Δ^p ≤ B*R^(p+1)*T^p := by
    calc
      _ ≤ (4*R*T)^p := pow_le_pow_left₀ hΔ.1 hΔT _
      _ = B*R^p*T^p := by simp only [B, mul_pow]
      _ ≤ _ := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hpR hB) (pow_nonneg hT₀ _)
  have hWpow : W ≤ B*R^(p+1)*T^p := by
    calc
      W ≤ R := hWR
      _ ≤ R^(p+1) := by
        simpa only [pow_one] using pow_le_pow_right₀ hR (show 1 ≤ p+1 by omega)
      _ ≤ B*R^(p+1) := le_mul_of_one_le_left (pow_nonneg hR₀ _) hB₁
      _ ≤ _ := le_mul_of_one_le_right (by positivity) (one_le_pow₀ hT)
  have hside : W + Δ^p ≤ 2*B*R^(p+1)*T^p :=
    (add_le_add hWpow hpow).trans_eq (by ring)
  have hconstant : (2:ℝ)^(2*p+4) = 16*B := by
    simp only [pow_add, pow_mul, B]
    norm_num <;> ring
  change (Δ + τ) * (W + Δ ^ p) ≤ (2:ℝ)^(2*p+4) * (α*R^(p+2) + R^(p+2)*(D+D^(p+1)))
  rw [hconstant]
  by_cases hD₁ : D ≤ 1
  · have hT1 : T = 1 := max_eq_left hD₁
    have hsmall : Δ+τ ≤ 2*(α+D)*R := by
      linarith [hΔ.2, hτ.2, mul_le_mul_of_nonneg_left hψR hα.1, le_mul_of_one_le_right hD hR]
    have hx : W+Δ^p ≤ 2*B*R^(p+1) := by simpa only [hT1, one_pow, mul_one] using hside
    calc
      _ ≤ (2*(α+D)*R)*(2*B*R^(p+1)) :=
        mul_le_mul hsmall hx (add_nonneg hW (pow_nonneg hΔ.1 _)) (by positivity [hα.1])
      _ = 4*B*((α+D)*R^(p+2)) := by simp only [pow_add, pow_one]; ring
      _ ≤ (16*B)*((α+D+D^(p+1))*R^(p+2)) := by
        apply mul_le_mul
        · gcongr
          norm_num
        · exact mul_le_mul_of_nonneg_right (le_add_of_nonneg_right (pow_nonneg hD _)) (by positivity)
        · positivity [hα.1]
        · positivity
      _ = _ := by ring
  · have hTD : T = D := max_eq_right (le_of_not_ge hD₁)
    have hbig : Δ+τ ≤ 6*R*D := by
      rw [hTD] at hDT hαψ
      linarith [hΔ.2,hτ.2]
    have hx : W+Δ^p ≤ 2*B*R^(p+1)*D^p := by simpa only [hTD] using hside
    calc
      _ ≤ (6*R*D)*(2*B*R^(p+1)*D^p) :=
        mul_le_mul hbig hx (add_nonneg hW (pow_nonneg hΔ.1 _)) (by positivity)
      _ = 12*B*(R^(p+2)*D^(p+1)) := by
        simp only [pow_add, pow_one]
        ring
      _ ≤ (16*B)*(R^(p+2)*D^(p+1)) := by gcongr <;> norm_num
      _ ≤ _ := by
        have hh : R^(p+2)*D^(p+1) ≤ α*R^(p+2) + R^(p+2)*(D+D^(p+1)) := by
          nlinarith [mul_nonneg hα.1 (pow_nonneg hR₀ (p+2)), mul_nonneg (pow_nonneg hR₀ (p+2)) hD]
        exact mul_le_mul_of_nonneg_left hh (by positivity)

/-- From the previous common stage, apply the appropriate envelope transfer to seed integrands. -/
lemma feedback_seed_rates (h : q.Valid P K) (hk : k < K) (hs : q.Invariant P k) :
    SeedRates P q k := by
  sorry

end TensorEngine.BorelFeedback
