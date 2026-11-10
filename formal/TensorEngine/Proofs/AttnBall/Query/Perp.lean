import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.OpsReal.Norm
import TensorEngine.Proofs.AttnBall.SmallBall
import TensorEngine.Proofs.Composition.Lemmas
import TensorEngine.Proofs.Positivity.Attention
import TensorEngine.Proofs.SoftmaxMeasurable

/-! The component orthogonal to x, the query matrix and the score and RMS-norm VJP bounds. -/

open MeasureTheory ProbabilityTheory

namespace TensorEngine.AttnQuery

open Ops

/-- The component of v orthogonal to x (v itself when x = 0). -/
noncomputable def perp {d : ℕ} (x v : Fin d → ℝ) : Fin d → ℝ :=
  fun c => v c - (∑ i, v i * x i) / (∑ i, x i ^ 2) * x c

theorem perp_sq {d : ℕ} (x v : Fin d → ℝ) :
    ∑ c, perp x v c ^ 2 = ∑ c, v c ^ 2 - (∑ i, v i * x i) ^ 2 / ∑ i, x i ^ 2 := by
  by_cases hx : ∑ i, x i ^ 2 = 0
  · simp [perp, hx]
  · set t := (∑ i, v i * x i) / ∑ i, x i ^ 2 with ht
    have hexp : ∑ c, perp x v c ^ 2
        = ∑ c, v c ^ 2 - 2 * t * ∑ i, v i * x i + t ^ 2 * ∑ i, x i ^ 2 := by
      simp only [perp, ← ht, sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum]
      congr 1
      · congr 1
        exact Finset.sum_congr rfl fun c _ => by ring
      · exact Finset.sum_congr rfl fun c _ => by ring
    rw [hexp, ht]
    field_simp
    ring

theorem perp_neg {d : ℕ} (x v : Fin d → ℝ) : perp x (fun c => -v c) = fun c => -perp x v c := by
  funext c
  simp only [perp, neg_mul, Finset.sum_neg_distrib]
  ring

/-- The RMS-norm VJP keeps at least the tangent part of its cotangent: for eps >= 0,
    |perp_x u|^2 / (ms(x) + eps) <= |rmsnormVjp eps u x|^2. -/
theorem rmsnormVjp_perp_sq {n : ℕ} (eps : ℝ) (heps : 0 ≤ eps) (u x : Fin n → ℝ) :
    (∑ i, perp x u i ^ 2) / (meanSquare n x + eps) ≤ ∑ i, rmsnormVjp eps u x i ^ 2 := by
  set r2 := meanSquare n x + eps with hr2
  have hr0 : 0 ≤ r2 := add_nonneg (meanSquare_nonneg n x) heps
  rcases hr0.lt_or_eq with hr | hr
  swap
  · rw [← hr, div_zero]
    exact Finset.sum_nonneg fun _ _ => sq_nonneg _
  set r := Real.sqrt r2 with hrdef
  have hrpos : 0 < r := Real.sqrt_pos.2 hr
  have hrr : r ^ 2 = r2 := Real.sq_sqrt hr.le
  set U := ∑ j, u j * x j with hU
  set X := ∑ j, x j ^ 2 with hX
  have hX0 : 0 ≤ X := Finset.sum_nonneg fun _ _ => sq_nonneg _
  set A := 1 / r
  set B := U / (n * r ^ 3)
  have hδ : ∀ i, rmsnormVjp eps u x i = A * u i - B * x i := by
    intro i
    rw [rmsnormVjp_apply]
    simp only [A, B, ← hr2, ← hrdef, ← hU]
    ring
  have hsum : ∑ i, rmsnormVjp eps u x i ^ 2 = A ^ 2 * ∑ i, u i ^ 2 - 2 * A * B * U + B ^ 2 * X := by
    simp only [hδ, sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum, hU, hX]
    congr 1
    · congr 1
      · exact Finset.sum_congr rfl fun c _ => by ring
      · exact Finset.sum_congr rfl fun c _ => by ring
    · exact Finset.sum_congr rfl fun c _ => by ring
  rw [perp_sq, hsum, ← hU, ← hX]
  have hA : A ^ 2 = 1 / r2 := by simp only [A]; rw [div_pow, one_pow, hrr]
  rcases hX0.lt_or_eq with hXp | hXz
  · have key : 0 ≤ (A * U - B * X) ^ 2 / X := div_nonneg (sq_nonneg _) hXp.le
    have expand : (A * U - B * X) ^ 2 / X = A ^ 2 * U ^ 2 / X - 2 * A * B * U + B ^ 2 * X := by
      field_simp
      ring
    rw [div_eq_mul_one_div _ r2, ← hA]
    have hsplit : (∑ c, u c ^ 2 - U ^ 2 / X) * A ^ 2 = A ^ 2 * ∑ c, u c ^ 2 - A ^ 2 * U ^ 2 / X := by ring
    linarith [key, expand]
  · rw [← hXz, div_zero, sub_zero, div_eq_mul_one_div _ r2, ← hA]
    have hx : ∀ j, x j = 0 := fun j => by
      have := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (x j))).mp hXz.symm j (Finset.mem_univ _)
      exact pow_eq_zero_iff (two_ne_zero) |>.mp this
    have hU0 : U = 0 := by simp [hU, hx]
    rw [hU0]
    ring_nf
    linarith [mul_nonneg (sq_nonneg B) hX0]


/-- The causal softmax backward row is self-adjoint: <J a, w> = <a, J w>. -/
theorem causalSoftmaxBackRow_adjoint {T : ℕ} (q : Fin T) (s a w : Fin T → ℝ) :
    ∑ j, causalSoftmaxBackRow q s a j * w j = ∑ j, a j * causalSoftmaxBackRow q s w j := by
  have h : ∀ a w : Fin T → ℝ, ∑ j, causalSoftmaxBackRow q s a j * w j
      = ∑ j, causalSoftmaxRow q s j * a j * w j
        - (∑ i, a i * causalSoftmaxRow q s i) * ∑ i, w i * causalSoftmaxRow q s i := by
    intro a w
    simp only [causalSoftmaxBackRow, sumFin_eq_sum, mul_sub, sub_mul, Finset.sum_sub_distrib,
      Finset.mul_sum, Finset.sum_mul]
    congr 1
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
  rw [h a w, show ∑ j, a j * causalSoftmaxBackRow q s w j = ∑ j, causalSoftmaxBackRow q s w j * a j from
    Finset.sum_congr rfl fun j _ => mul_comm _ _, h w a]
  rw [mul_comm (∑ i, a i * causalSoftmaxRow q s i)]
  congr 1
  exact Finset.sum_congr rfl fun j _ => by ring

/-- `perp` is linear in the vector. -/
theorem perp_sum {d T : ℕ} (x : Fin d → ℝ) (α : Fin T → ℝ) (v : Fin T → Fin d → ℝ) (c : Fin d) :
    perp x (fun c => ∑ j, α j * v j c) c = ∑ j, α j * perp x (v j) c := by
  simp only [perp, mul_sub, Finset.sum_sub_distrib]
  congr 1
  rw [show (∑ i, (∑ j, α j * v j i) * x i) = ∑ j, α j * ∑ i, v j i * x i by
    simp_rw [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring]
  rw [Finset.sum_div, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- The query-side matrix of one causal row: entry (c, l) is sigma f (J_p w_c)_l, w_j = perp_q(k̂_j). -/
noncomputable def queryMatrix {d T : ℕ} (sigma f : ℝ) (t : Fin T) (z : Fin T → ℝ) (w : Fin T → Fin d → ℝ) :
    Fin d → Fin T → ℝ :=
  fun c l => sigma * (f * causalSoftmaxBackRow t z (fun j => w j c) l)

/-- The tangent part of the executed contract backward of a softmax backward row is linear in the probability
    cotangent a = sigma g, with matrix `queryMatrix`. -/
theorem perp_contractBack {d T : ℕ} (sigma f : ℝ) (t : Fin T) (z : Fin T → ℝ) (q : Fin d → ℝ)
    (kh : Fin T → Fin d → ℝ) (g : Fin T → ℝ) (c : Fin d) :
    perp q (Ops.contractBackA f (fun _ : Fin 1 => causalSoftmaxBackRow t z fun j => sigma * g j) kh 0) c
      = ∑ l, queryMatrix sigma f t z (fun j => perp q (kh j)) c l * g l := by
  have hy : Ops.contractBackA f (fun _ : Fin 1 => causalSoftmaxBackRow t z fun j => sigma * g j) kh 0
      = fun c => ∑ j, (causalSoftmaxBackRow t z (fun j => sigma * g j) j * f) * kh j c := by
    funext c
    simp [Ops.contractBackA, sumFin_eq_sum]
  rw [hy, perp_sum]
  have := causalSoftmaxBackRow_adjoint t z (fun j => sigma * g j) (fun j => perp q (kh j) c)
  simp only [queryMatrix]
  calc ∑ j, causalSoftmaxBackRow t z (fun j => sigma * g j) j * f * perp q (kh j) c
      = f * ∑ j, causalSoftmaxBackRow t z (fun j => sigma * g j) j * perp q (kh j) c := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
    _ = f * ∑ j, (sigma * g j) * causalSoftmaxBackRow t z (fun j => perp q (kh j) c) j := by rw [this]
    _ = _ := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring

/-- Executed qk-normed scores are bounded: |f <q̂, k̂_j>| <= |f| d |γq| |γk| (eps >= 0). -/
theorem score_abs_le {d T : ℕ} (eps f γq γk : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) (k : Fin T → Fin d → ℝ)
    (j : Fin T) :
    |Ops.contract f (fun _ : Fin 1 => Ops.rmsnormGain eps (fun _ => γq) q)
        (fun j => Ops.rmsnormGain eps (fun _ => γk) (k j)) 0 j| ≤ |f| * d * |γq| * |γk| := by
  set qh := Ops.rmsnormGain eps (fun _ => γq) q
  set kh := Ops.rmsnormGain eps (fun _ => γk) (k j)
  have hsq : ∀ (γ : ℝ) (x : Fin d → ℝ),
      ∑ i, (Ops.rmsnormGain eps (fun _ => γ) x i) ^ 2 ≤ d * γ ^ 2 := by
    intro γ x
    rcases Nat.eq_zero_or_pos d with hd | hd
    · subst hd
      simp
    have h := meanSquare_rmsnormGain_le d eps γ heps x
    rw [meanSquare_eq, div_le_iff₀ (by exact_mod_cast hd : (0 : ℝ) < d)] at h
    linarith
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ qh kh
  have hprod : (∑ i, qh i ^ 2) * (∑ i, kh i ^ 2) ≤ (d * γq ^ 2) * (d * γk ^ 2) :=
    mul_le_mul (hsq γq q) (hsq γk (k j)) (Finset.sum_nonneg fun _ _ => sq_nonneg _) (by positivity)
  simp only [contract_apply]
  rw [abs_mul, mul_comm]
  have hdot : |∑ i, qh i * kh i| ≤ d * |γq| * |γk| := by
    apply abs_le_of_sq_le_sq _ (by positivity)
    calc (∑ i, qh i * kh i) ^ 2 ≤ (d * γq ^ 2) * (d * γk ^ 2) := hcs.trans hprod
      _ = (d * |γq| * |γk|) ^ 2 := by
        simp only [mul_pow, sq_abs]
        ring
  calc |f| * |∑ i, qh i * kh i| ≤ |f| * (d * |γq| * |γk|) := mul_le_mul_of_nonneg_left hdot (abs_nonneg f)
    _ = |f| * d * |γq| * |γk| := by ring

/-- The conditional trace on a fixed draw of the scores: sum of the squared `queryMatrix` entries is at least
    sigma^2 f^2 m^2 S, S the centred spread of the visible w_j, m = exp(-2B)/K when every visible |z_j| <= B. -/
theorem queryMatrix_sq_ge {d T : ℕ} (sigma f B : ℝ) (t : Fin T) (z : Fin T → ℝ) (w : Fin T → Fin d → ℝ)
    (hB : ∀ j, j ≤ t → |z j| ≤ B) :
    sigma ^ 2 * f ^ 2 * (Real.exp (-(2 * B)) / (((t : ℕ) : ℝ) + 1)) ^ 2 *
        (∑ c, ∑ j, if j ≤ t then
          (w j c - (∑ i, if i ≤ t then w i c else 0) / (((t : ℕ) : ℝ) + 1)) ^ 2 else 0)
      ≤ ∑ c, ∑ l, queryMatrix sigma f t z w c l ^ 2 := by
  set m := Real.exp (-(2 * B)) / (((t : ℕ) : ℝ) + 1)
  have hm : 0 ≤ m := by positivity
  have hmin : ∀ j, j ≤ t → m ≤ causalSoftmaxRow t z j := fun j hj => Positivity.softmax_entry_lower t z B hB j hj
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun c _ => ?_
  have h := causalSoftmaxBackRow_sq_ge t z (fun j => w j c) m hm hmin
  simp only [queryMatrix]
  calc sigma ^ 2 * f ^ 2 * m ^ 2 * (∑ j, if j ≤ t then
          (w j c - (∑ i, if i ≤ t then w i c else 0) / (((t : ℕ) : ℝ) + 1)) ^ 2 else 0)
      = sigma ^ 2 * f ^ 2 * (m ^ 2 * ∑ j, if j ≤ t then
          (w j c - (∑ i, if i ≤ t then w i c else 0) / (((t : ℕ) : ℝ) + 1)) ^ 2 else 0) := by ring
    _ ≤ sigma ^ 2 * f ^ 2 * ∑ l, causalSoftmaxBackRow t z (fun j => w j c) l ^ 2 :=
        mul_le_mul_of_nonneg_left h (by positivity)
    _ = _ := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun l _ => by ring

end TensorEngine.AttnQuery
