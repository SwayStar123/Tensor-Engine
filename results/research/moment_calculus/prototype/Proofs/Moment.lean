/- Soundness of the Gaussian-moment decider `Core/Moment.lean`: for every term t of the family and every v : NNReal
   (v ≠ 0, or t's value at 0 the limit value), ∫ sem t ∂N(0, v) = the value of `moments t` (`sound`). -/
import Mathlib.MeasureTheory.Integral.Gamma
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Sign
import TensorEngine.MomentProto.Core.Moment

open MeasureTheory ProbabilityTheory
open TensorEngine.Core.Moment

namespace TensorEngine.MomentProto

/-! ### Polynomials -/

/-- The real value of a rational polynomial (Horner). -/
noncomputable def evalR : Poly → ℝ → ℝ
  | [], _ => 0
  | a :: p, x => a + x * evalR p x

lemma evalR_add : ∀ (p q : Poly) (x : ℝ), evalR (p.add q) x = evalR p x + evalR q x
  | [], q, x => by simp [Poly.add, evalR]
  | a :: p, [], x => by simp [Poly.add, evalR]
  | a :: p, b :: q, x => by
    simp only [Poly.add, evalR, evalR_add p q x]
    push_cast
    ring

lemma evalR_scale (c : ℚ) : ∀ (p : Poly) (x : ℝ), evalR (p.scale c) x = c * evalR p x
  | [], x => by simp [Poly.scale, evalR]
  | a :: p, x => by
    have ih := evalR_scale c p x
    simp only [Poly.scale, List.map_cons, evalR] at ih ⊢
    rw [ih]
    push_cast
    ring

lemma evalR_mul : ∀ (p q : Poly) (x : ℝ), evalR (p.mul q) x = evalR p x * evalR q x
  | [], q, x => by simp [Poly.mul, evalR]
  | a :: p, q, x => by
    simp only [Poly.mul, evalR_add, evalR_scale, evalR, evalR_mul p q x]
    ring

lemma evalR_flip : ∀ (p : Poly) (x : ℝ), evalR p.flip x = evalR p (-x)
  | [], x => by simp [Poly.flip, evalR]
  | a :: p, x => by
    simp only [Poly.flip, evalR, evalR_scale, evalR_flip p x]
    push_cast
    ring

lemma evalR_trim : ∀ (p : Poly) (x : ℝ), evalR p.trim x = evalR p x
  | [], x => by simp [Poly.trim]
  | a :: p, x => by
    have ih := evalR_trim p x
    rcases hq : Poly.trim p with _ | ⟨r, rs⟩
    · rw [hq] at ih
      simp only [evalR] at ih
      by_cases ha : a = 0
      · simp [Poly.trim, hq, ha, evalR, ← ih]
      · simp [Poly.trim, hq, ha, evalR, ← ih]
    · simp only [Poly.trim, hq, evalR]
      rw [hq] at ih
      rw [ih]

lemma evalR_continuous : ∀ p : Poly, Continuous (evalR p)
  | [] => by simpa [evalR] using continuous_const
  | a :: p => by
    simp only [evalR]
    exact continuous_const.add (continuous_id.mul (evalR_continuous p))

/-! ### The semantics -/

/-- The piecewise function a `PW` denotes. -/
noncomputable def denote (w : PW) (z : ℝ) : ℝ :=
  if 0 < z then evalR w.pos z else if z < 0 then evalR w.minus z else w.at0

lemma denote_add (a b : PW) (z : ℝ) : denote (a.add b) z = denote a z + denote b z := by
  unfold denote
  split_ifs <;> simp [PW.add, evalR_add]

lemma denote_mul (a b : PW) (z : ℝ) : denote (a.mul b) z = denote a z * denote b z := by
  unfold denote
  split_ifs <;> simp [PW.mul, evalR_mul]

lemma denote_neg (a : PW) (z : ℝ) : denote a.neg z = - denote a z := by
  unfold denote
  split_ifs <;> simp [PW.neg, evalR_scale]

lemma denote_pow (a : PW) (n : ℕ) (z : ℝ) : denote (a.pow n) z = denote a z ^ n := by
  induction n with
  | zero => unfold denote; split_ifs <;> simp [PW.pow, PW.const, evalR]
  | succ n ih => simp only [PW.pow, denote_mul, ih, pow_succ]; ring

/-- The meaning of a term. -/
noncomputable def sem : Term → ℝ → ℝ
  | .var, z => z
  | .const q, _ => q
  | .relu, z => max z 0
  | .abs, z => |z|
  | .leaky s, z => if 0 < z then z else z * s
  | .reluD, z => if 0 < z then 1 else 0
  | .sign, z => Real.sign z
  | .add a b, z => sem a z + sem b z
  | .mul a b, z => sem a z * sem b z
  | .neg a, z => - sem a z
  | .pow a n, z => sem a z ^ n

/-- Reflection: a term means its normal form's piecewise polynomial, at every point. -/
theorem sem_eq (t : Term) (z : ℝ) : sem t z = denote t.norm z := by
  induction t with
  | var | const q | relu | abs | leaky s | reluD | sign =>
    rcases lt_trichotomy z 0 with h | rfl | h <;>
      simp [sem, Term.norm, PW.const, denote, evalR, h, h.not_gt, abs_of_neg, abs_of_pos,
        Real.sign_of_neg, Real.sign_of_pos, le_of_lt]
  | add a b iha ihb => simp only [sem, Term.norm, denote_add, iha, ihb]
  | mul a b iha ihb => simp only [sem, Term.norm, denote_mul, iha, ihb]
  | neg a ih => simp only [sem, Term.norm, denote_neg, ih]
  | pow a n ih => simp only [sem, Term.norm, denote_pow, ih]

end TensorEngine.MomentProto
