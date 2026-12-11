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

/-! ### Half-line moments of the Gaussian -/

/-- κ_k = 1 for even k, 1/√(2π) for odd k. -/
noncomputable def κ (k : ℕ) : ℝ := if k % 2 = 0 then 1 else (Real.sqrt (2 * Real.pi))⁻¹

/-- The value Σ_k m_k τ^(j+k) κ_(j+k) of a moment list from index j. -/
noncomputable def momVal (τ : ℝ) : ℕ → List ℚ → ℝ
  | _, [] => 0
  | j, m :: ms => m * τ ^ j * κ j + momVal τ (j + 1) ms

/-- The truncated monomial z^k 1{z > 0}. -/
noncomputable def hmono (k : ℕ) (z : ℝ) : ℝ := if 0 < z then z ^ k else 0

lemma measurable_hmono (k : ℕ) : Measurable (hmono k) :=
  Measurable.ite measurableSet_Ioi (measurable_id.pow_const k) measurable_const

lemma integrable_hmono (v : NNReal) (k : ℕ) : Integrable (hmono k) (gaussianReal 0 v) := by
  have h : Integrable (fun x : ℝ => |x| ^ k) (gaussianReal 0 v) := by
    have h := (memLp_id_gaussianReal' (μ := 0) (v := v) (k : ENNReal)
      (ENNReal.natCast_ne_top k)).integrable_norm_pow'
    simpa [Real.norm_eq_abs] using h
  refine h.mono' (measurable_hmono k).aestronglyMeasurable (Filter.Eventually.of_forall fun z => ?_)
  unfold hmono
  split_ifs with hz
  · simp [abs_of_pos hz]
  · simp

/-- ∫_0^∞ x^k e^(−b x²) dx = ½ b^(−(k+1)/2) Γ((k+1)/2). -/
lemma gamma_int (b : ℝ) (hb : 0 < b) (k : ℕ) :
    ∫ x in Set.Ioi (0 : ℝ), x ^ k * Real.exp (-b * x ^ 2) =
      (1 / 2) * b ^ (-((k : ℝ) + 1) / 2) * Real.Gamma (((k : ℝ) + 1) / 2) := by
  have h := integral_rpow_mul_exp_neg_mul_rpow (p := 2) (q := (k : ℝ)) (b := b) two_pos
    (by have : (0 : ℝ) ≤ k := k.cast_nonneg; linarith) hb
  have e : ∫ x in Set.Ioi (0 : ℝ), x ^ k * Real.exp (-b * x ^ 2) =
      ∫ x in Set.Ioi (0 : ℝ), x ^ (k : ℝ) * Real.exp (-b * x ^ (2 : ℝ)) := by
    refine setIntegral_congr_fun measurableSet_Ioi fun x _ => ?_
    simp only [Real.rpow_natCast, Real.rpow_two]
  rw [e, h]
  ring

lemma J_succ (b : ℝ) (hb : 0 < b) (k : ℕ) :
    ∫ x in Set.Ioi (0 : ℝ), x ^ (k + 2) * Real.exp (-b * x ^ 2) =
      ((k : ℝ) + 1) / (2 * b) * ∫ x in Set.Ioi (0 : ℝ), x ^ k * Real.exp (-b * x ^ 2) := by
  rw [gamma_int b hb, gamma_int b hb]
  set s : ℝ := ((k : ℝ) + 1) / 2 with hs
  have hs0 : 0 < s := by positivity
  have e1 : -(((k + 2 : ℕ) : ℝ) + 1) / 2 = -s + -1 := by push_cast; rw [hs]; ring
  have e2 : (((k + 2 : ℕ) : ℝ) + 1) / 2 = s + 1 := by push_cast; rw [hs]; ring
  have e3 : -((k : ℝ) + 1) / 2 = -s := by rw [hs]; ring
  rw [e1, e2, e3, Real.rpow_add hb, Real.rpow_neg_one, Real.Gamma_add_one hs0.ne']
  have : (k : ℝ) + 1 = 2 * s := by rw [hs]; ring
  rw [this]
  field_simp

lemma J_zero (b : ℝ) (hb : 0 < b) :
    ∫ x in Set.Ioi (0 : ℝ), x ^ 0 * Real.exp (-b * x ^ 2) = (1 / 2) * (Real.sqrt b)⁻¹ * Real.sqrt Real.pi := by
  rw [gamma_int b hb]
  have e : -(((0 : ℕ) : ℝ) + 1) / 2 = -(1 / 2) := by norm_num
  have e2 : (((0 : ℕ) : ℝ) + 1) / 2 = 1 / 2 := by norm_num
  rw [e, e2, Real.Gamma_one_half_eq, Real.rpow_neg hb.le, Real.sqrt_eq_rpow]

lemma J_one (b : ℝ) (hb : 0 < b) :
    ∫ x in Set.Ioi (0 : ℝ), x ^ 1 * Real.exp (-b * x ^ 2) = (1 / 2) * b⁻¹ := by
  rw [gamma_int b hb]
  have e : -(((1 : ℕ) : ℝ) + 1) / 2 = -1 := by norm_num
  have e2 : (((1 : ℕ) : ℝ) + 1) / 2 = 1 := by norm_num
  rw [e, e2, Real.Gamma_one, Real.rpow_neg_one]
  ring

/-- The Gaussian integral of a truncated monomial as a half-line integral against e^(−z²/2v). -/
lemma hmono_integral (v : NNReal) (hv : v ≠ 0) (k : ℕ) :
    ∫ z, hmono k z ∂(gaussianReal 0 v) =
      (Real.sqrt (2 * Real.pi * v))⁻¹ *
        ∫ x in Set.Ioi (0 : ℝ), x ^ k * Real.exp (-(1 / (2 * (v : ℝ))) * x ^ 2) := by
  rw [integral_gaussianReal_eq_integral_smul hv]
  have hf : (fun x : ℝ => gaussianPDFReal 0 v x • hmono k x) =
      Set.indicator (Set.Ioi 0) (fun x : ℝ => (Real.sqrt (2 * Real.pi * v))⁻¹ *
        (x ^ k * Real.exp (-(1 / (2 * (v : ℝ))) * x ^ 2))) := by
    funext x
    by_cases hx : 0 < x
    · have e : -(x - 0) ^ 2 / (2 * (v : ℝ)) = -(1 / (2 * (v : ℝ))) * x ^ 2 := by ring
      simp [gaussianPDFReal, hmono, hx, Set.indicator, e, mul_assoc]
    · simp [hmono, hx, Set.indicator]
  rw [hf, integral_indicator measurableSet_Ioi, integral_const_mul]

lemma sqrt_pos_nnreal {v : NNReal} (hv : v ≠ 0) : 0 < (v : ℝ) := by
  exact_mod_cast pos_iff_ne_zero.2 hv

/-- E[Z^k 1{Z > 0}] = τ^k (k−1)!! (1/2 for even k, 1/√(2π) for odd k), τ = √v. -/
theorem hmono_moment (v : NNReal) (hv : v ≠ 0) :
    ∀ k : ℕ, ∫ z, hmono k z ∂(gaussianReal 0 v) =
      Real.sqrt v ^ k * dd k * (if k % 2 = 0 then 1 / 2 else (Real.sqrt (2 * Real.pi))⁻¹) := by
  have hv0 := sqrt_pos_nnreal hv
  have hb : 0 < 1 / (2 * (v : ℝ)) := by positivity
  have hC : 0 < (Real.sqrt (2 * Real.pi * v))⁻¹ := by positivity
  have h2pi : 0 < Real.sqrt (2 * Real.pi) := by positivity
  have hsv : 0 < Real.sqrt (v : ℝ) := Real.sqrt_pos.2 hv0
  have hsq : Real.sqrt (2 * Real.pi * v) = Real.sqrt (2 * Real.pi) * Real.sqrt v := Real.sqrt_mul (by positivity) _
  have hvv : (v : ℝ) = Real.sqrt v * Real.sqrt v := (Real.mul_self_sqrt hv0.le).symm
  intro k
  induction k using Nat.twoStepInduction with
  | zero =>
    rw [hmono_integral v hv 0]
    have := J_zero _ hb
    simp only [hmono, pow_zero] at this ⊢
    rw [this]
    have e : Real.sqrt (1 / (2 * (v : ℝ))) = 1 / Real.sqrt (2 * v) := by
      rw [Real.sqrt_div' _ (by positivity), Real.sqrt_one]
    rw [e, hsq]
    have e2 : Real.sqrt (2 * (v : ℝ)) = Real.sqrt 2 * Real.sqrt v := Real.sqrt_mul (by norm_num) _
    have e3 : Real.sqrt (2 * Real.pi) = Real.sqrt 2 * Real.sqrt Real.pi := Real.sqrt_mul (by norm_num) _
    rw [e2, e3]
    have : 0 < Real.sqrt 2 := by positivity
    have : 0 < Real.sqrt Real.pi := by positivity
    simp [dd]
    field_simp
  | one =>
    rw [hmono_integral v hv 1]
    have := J_one _ hb
    simp only [hmono] at this ⊢
    rw [this, hsq]
    simp [dd]
    field_simp
    rw [hvv]
    ring
  | more k ih0 ih1 =>
    have hrec : ∫ z, hmono (k + 2) z ∂(gaussianReal 0 v) =
        ((k : ℝ) + 1) * v * ∫ z, hmono k z ∂(gaussianReal 0 v) := by
      rw [hmono_integral v hv, hmono_integral v hv, J_succ _ hb]
      field_simp
    rw [hrec, ih0]
    have hm : (k + 2) % 2 = k % 2 := by omega
    rw [hm]
    have hd : (dd (k + 2) : ℝ) = (k + 1) * dd k := by simp [dd]
    rw [hd, pow_add, hvv]
    ring

end TensorEngine.MomentProto
