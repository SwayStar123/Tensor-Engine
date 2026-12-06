import TensorEngine.Proofs.Programs.UpdateMap
import Mathlib.Algebra.BigOperators.Fin

open Finset

noncomputable section

namespace TensorEngine.Programs

/-- Scalar decay and a causal linear filter on the coherent gradient. -/
structure LinearFilter where
  decay : ℕ → ℝ
  tap : (t : ℕ) → Fin (t + 1) → ℝ

namespace LinearFilter

/-- The entry map of a linear filter. -/
def ent (u : LinearFilter) : EntMap :=
  fun t v g => u.decay t * v - ∑ r, u.tap t r * g r

/-- The matrix map of a linear filter. -/
def mat (u : LinearFilter) : MatMap :=
  fun n t W G i j => u.decay t * W i j - (∑ r, u.tap t r * G r i j) / Real.sqrt n

/-- A linear filter is a diagonal span form. -/
def span (u : LinearFilter) (B t : ℕ) : u.mat.SpanForm B t where
  c := u.decay t
  K p q _ := if p = q then -u.tap t p.1 else 0
  eq n W d h := by
    funext i j
    simp only [mat, outerHist]
    have e : (∑ p : Factor t B, ∑ q : Factor t B,
        (if p = q then -u.tap t p.1 else 0) * d p i * h q j)
        = -(∑ r, u.tap t r * ∑ b, d (r, b) i * h (r, b) j) := by
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true,
        Fintype.sum_prod_type, neg_mul, Finset.sum_neg_distrib, Finset.mul_sum, mul_assoc]
    rw [e, neg_div, sub_eq_add_neg]

/-- Initial-weight multiplier after t steps. -/
def base (u : LinearFilter) : ℕ → ℝ
  | 0 => 1
  | t + 1 => u.decay t * u.base t

/-- Accumulated coefficient of gradient r after t steps. -/
def weight (u : LinearFilter) : (t : ℕ) → Fin t → ℝ
  | 0 => Fin.elim0
  | t + 1 => Fin.lastCases (u.tap t (Fin.last t))
      (fun r => u.decay t * u.weight t r + u.tap t r.castSucc)

@[simp] theorem weight_last (u : LinearFilter) (t : ℕ) :
    u.weight (t + 1) (Fin.last t) = u.tap t (Fin.last t) := by
  simp only [weight, Fin.lastCases_last]

@[simp] theorem weight_castSucc (u : LinearFilter) (t : ℕ) (r : Fin t) :
    u.weight (t + 1) r.castSucc = u.decay t * u.weight t r + u.tap t r.castSucc := by
  simp only [weight, Fin.lastCases_castSucc]

/-- Unroll one more step of the scalar filter. -/
theorem unroll (u : LinearFilter) (t : ℕ) (v : ℝ) (g : Fin (t + 1) → ℝ) :
    u.ent t (u.base t * v - ∑ r : Fin t, u.weight t r * g r.castSucc) g =
      u.base (t + 1) * v - ∑ r, u.weight (t + 1) r * g r := by
  rw [ent, base, Fin.sum_univ_castSucc (f := fun r => u.tap t r * g r),
    Fin.sum_univ_castSucc (f := fun r => u.weight (t + 1) r * g r)]
  simp only [weight_castSucc, weight_last, add_mul, Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
  ring

/-- A constant learning rate, no decay and only the most recent gradient. -/
def sgd (η : ℝ) : LinearFilter :=
  ⟨fun _ => 1, fun t r => if r = Fin.last t then η else 0⟩

@[simp] theorem base_sgd (η : ℝ) (t : ℕ) : (sgd η).base t = 1 := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [base, ih]
    simp [sgd]

@[simp] theorem weight_sgd (η : ℝ) (t : ℕ) (r : Fin t) : (sgd η).weight t r = η := by
  induction t with
  | zero => exact Fin.elim0 r
  | succ t ih =>
    refine Fin.lastCases ?_ (fun r => ?_) r
    · simp [sgd]
    · rw [weight_castSucc, ih]
      simp [sgd, Fin.castSucc_ne_last]

theorem ent_sgd (η : ℝ) : (sgd η).ent = sgdEnt η := by
  funext t v g
  simp [ent, sgd, sgdEnt, ite_mul]

theorem mat_sgd (η : ℝ) : (sgd η).mat = sgdMat η := by
  funext n t W G i j
  simp [mat, sgd, sgdMat, ite_mul]
  ring

theorem ent_sgd_scaled (η a : ℝ) (t : ℕ) (w : ℝ) (g : Fin (t + 1) → ℝ) :
    (sgd η).ent t w (fun r => a * g r) = w - η * a * g (Fin.last t) := by
  rw [ent_sgd, sgdEnt]
  ring

theorem mat_sgd_scaled (η : ℝ) (n t : ℕ) (W : Fin n → Fin n → ℝ)
    (G : Fin (t + 1) → Fin n → Fin n → ℝ) :
    (sgd η).mat n t W (fun r i j => n * Real.sqrt n * G r i j) =
      fun i j => W i j - η * n * G (Fin.last t) i j := by
  funext i j
  rw [mat_sgd, sgdMat]
  have hs : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 i.pos)
  field_simp

/-- Heavy ball with decoupled weight decay. -/
def heavyBall (η β wd : ℝ) : LinearFilter :=
  ⟨fun _ => 1 - η * wd, fun t r => η * β ^ (t - (r : ℕ))⟩

theorem ent_heavyBall (η β wd : ℝ) : (heavyBall η β wd).ent = heavyBallEnt η β wd := by
  funext t v g
  simp only [ent, heavyBall, heavyBallEnt, Finset.mul_sum, mul_assoc]

theorem mat_heavyBall (η β wd : ℝ) : (heavyBall η β wd).mat = heavyBallMat η β wd := by
  funext n t W G i j
  simp only [mat, heavyBall, heavyBallMat, mul_assoc, ← Finset.mul_sum]
  ring

end LinearFilter
end TensorEngine.Programs
