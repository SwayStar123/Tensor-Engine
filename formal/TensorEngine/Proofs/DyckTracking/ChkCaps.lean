/- The capacity constants of the failure rate of the good event and their nonnegativity. -/
import TensorEngine.Proofs.DyckTracking.Failure
import TensorEngine.Proofs.DyckTracking.Gap

open MeasureTheory Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

section Rates

open Programs.Measurable

/-- The constant of the stopped moment of degrees up to `H`, after `K` steps. -/
def momCap (α : ℝ) (δ K H : ℕ) : ℝ := ((1 + α + α ^ 2) ^ (δ ^ K * H) * gaussCap (δ ^ K * H)) ^ K

/-- The constant of the raw moment of order `R` of a test of degree up to `rm`. -/
def rawCap (α : ℝ) (R rm : ℕ) : ℝ := (1 + α + α ^ 2) ^ (R * (rm + 1)) * gaussCap (R * rm)

lemma boundedCost_nonneg (p r : ℕ) : 0 ≤ boundedCost p r := by
  unfold boundedCost
  positivity

lemma tailCost_nonneg (p : ℕ) : 0 ≤ tailCost p := by
  unfold tailCost
  positivity

lemma momCap_nonneg {α : ℝ} (hα : 0 ≤ α) (δ K H : ℕ) : 0 ≤ momCap α δ K H := by
  unfold momCap
  have := gaussCap_one_le (δ ^ K * H)
  positivity

lemma rawCap_nonneg {α : ℝ} (hα : 0 ≤ α) (R rm : ℕ) : 0 ≤ rawCap α R rm := by
  unfold rawCap
  have := gaussCap_one_le (R * rm)
  positivity

/-- The stopped moment of degree `h ≤ H` after `k ≤ K` steps is at most `momCap` times a power of the size. -/
lemma momConst_rate {a V S : ℕ → ℝ} {d : ℕ → ℕ} {ρ α : ℝ} {c δ K k h H : ℕ} (hρ : 1 ≤ ρ) (hα : 0 ≤ α)
    (hδ : 1 ≤ δ) (hj : ∀ j < K, (0 ≤ a j ∧ a j ≤ α * ρ ^ c) ∧ (0 ≤ V j ∧ V j ≤ α * ρ ^ c) ∧
      (0 ≤ S j ∧ S j ≤ α * ρ ^ c) ∧ 1 ≤ d j ∧ d j ≤ δ) (hk : k ≤ K) (hh : h ≤ H) :
    momConst a V S d k h ≤ momCap α δ K H * ρ ^ (2 * c * δ ^ K * K * H) := by
  refine (momConst_pow_le hρ hα k (fun j hj' => hj j (hj'.trans_le hk)) h).trans ?_
  have hX : 1 ≤ 1 + α + α ^ 2 := by nlinarith [sq_nonneg α]
  have e1 : δ ^ k * h ≤ δ ^ K * H := Nat.mul_le_mul (Nat.pow_le_pow_right hδ hk) hh
  have hA : ((1 + α + α ^ 2) ^ (δ ^ k * h) * gaussCap (δ ^ k * h)) ^ k ≤ momCap α δ K H :=
    (pow_le_pow_left₀ (by
        have := gaussCap_one_le (δ ^ k * h)
        positivity)
      (mul_le_mul (pow_le_pow_right₀ hX e1) (gaussCap_mono e1) (by linarith [gaussCap_one_le (δ ^ k * h)])
        (by positivity)) k).trans
      (pow_le_pow_right₀ (one_le_mul_of_one_le_of_one_le (one_le_pow₀ hX) (gaussCap_one_le _)) hk)
  exact mul_le_mul hA (pow_le_pow_right₀ hρ (Nat.mul_le_mul (Nat.mul_le_mul (Nat.mul_le_mul le_rfl
    (Nat.pow_le_pow_right hδ hk)) hk) hh)) (by positivity) (momCap_nonneg hα δ K H)

/-- A raw moment of controlled constants is at most `rawCap` times a power of the size. -/
lemma rawMoment_rate {A a V S ρ α : ℝ} {c q R rm : ℕ} (hρ : 1 ≤ ρ) (hα : 0 ≤ α) (hA : 0 ≤ A ∧ A ≤ α * ρ ^ c)
    (ha : 0 ≤ a ∧ a ≤ α * ρ ^ c) (hV : 0 ≤ V ∧ V ≤ α * ρ ^ c) (hS : 0 ≤ S ∧ S ≤ α * ρ ^ c) (hq : q ≤ rm) :
    rawMoment A a V S q R ≤ rawCap α R rm * ρ ^ (2 * c * (R * (rm + 1))) := by
  have hρ0 : 0 ≤ ρ := by linarith
  have h1 : 1 ≤ ρ ^ c := one_le_pow₀ hρ
  have h2 : ρ ^ c ≤ ρ ^ (2 * c) := pow_le_pow_right₀ hρ (by omega)
  have h3 : ρ ^ c * ρ ^ c = ρ ^ (2 * c) := by
    rw [← pow_add]
    ring_nf
  have hX : 1 ≤ 1 + α + α ^ 2 := by nlinarith [sq_nonneg α]
  have hY1 : 1 ≤ (1 + α + α ^ 2) * ρ ^ (2 * c) := one_le_mul_of_one_le_of_one_le hX (h1.trans h2)
  have hAY : A ≤ (1 + α + α ^ 2) * ρ ^ (2 * c) := by
    nlinarith [mul_le_mul_of_nonneg_left h2 hα, h1.trans h2, hA.2, sq_nonneg α, mul_nonneg hα (sq_nonneg α)]
  have hbY : 1 + a * V + S ≤ (1 + α + α ^ 2) * ρ ^ (2 * c) := by
    have hp : a * V ≤ α ^ 2 * ρ ^ (2 * c) := by
      calc a * V ≤ (α * ρ ^ c) * (α * ρ ^ c) := mul_le_mul ha.2 hV.2 hV.1 (by positivity)
        _ = α ^ 2 * ρ ^ (2 * c) := by
          rw [← h3]
          ring
    nlinarith [mul_le_mul_of_nonneg_left h2 hα, h1.trans h2, hS.2]
  have hb0 : 0 ≤ 1 + a * V + S := by
    have := ha.1
    have := hV.1
    have := hS.1
    positivity
  have hg := gaussCap_ge (h := R * q) (N := R * rm) (Nat.mul_le_mul le_rfl hq)
  have hg0 := gauss_moment_nonneg (R * q)
  unfold rawMoment rawCap
  calc A ^ R * (1 + a * V + S) ^ (R * q) * gaussAbsMoment (R * q)
      ≤ ((1 + α + α ^ 2) * ρ ^ (2 * c)) ^ R * ((1 + α + α ^ 2) * ρ ^ (2 * c)) ^ (R * rm) * gaussCap (R * rm) := by
        refine mul_le_mul (mul_le_mul (pow_le_pow_left₀ hA.1 hAY R) ((pow_le_pow_left₀ hb0 hbY _).trans
          (pow_le_pow_right₀ hY1 (Nat.mul_le_mul le_rfl hq))) (by positivity) (by positivity)) (by linarith)
          hg0 (by positivity)
    _ = _ := by
        rw [← pow_add, mul_pow, ← pow_mul, show R + R * rm = R * (rm + 1) by ring]
        ring

/-- The bound of the local-floor probabilities at moment order `16 s₁` and floor `η = 1 / (2 K + 2)`, over `ν^s₁`. -/
def floorCap (p K s₁ : ℕ) (α : ℝ) (rm : ℕ) : ℝ :=
  2 ^ (16 * s₁) * (boundedCost p (2 * (16 * s₁)) / (1 / (2 * (K : ℝ) + 2)) ^ (4 * (16 * s₁)) +
    tailCost p * rawCap α (4 * (16 * s₁) + 4) rm / (1 / (2 * (K : ℝ) + 2)) ^ 2)

/-- The constant of the failure rate `failConst / ν^s₁` of the good event. -/
def failConst (p K s₁ : ℕ) (α : ℝ) (δ rm : ℕ) : ℝ :=
  recConst K * (((K + 1) * 10 : ℕ) * momCap α δ K ((64 * s₁ + 4) * (δ * (rm + 1))) +
    ((K + 1) * 5 : ℕ) * floorCap p K s₁ α rm)


lemma failConst_nonneg {α : ℝ} (hα : 0 ≤ α) (p K s₁ δ rm : ℕ) : 0 ≤ failConst p K s₁ α δ rm := by
  have h1 := momCap_nonneg hα δ K ((64 * s₁ + 4) * (δ * (rm + 1)))
  have h2 := rawCap_nonneg hα (4 * (16 * s₁) + 4) rm
  have h3 := boundedCost_nonneg p (2 * (16 * s₁))
  have h4 := tailCost_nonneg p
  unfold failConst floorCap
  positivity

end Rates

end TensorEngine.DyckTracking
