/- Proofs of the generated claim statements of area Attention (`TensorEngine/Generated/Attention.lean`, generated
   from `tensor_engine/claims/attention.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Attention.lean` checks they use no
   `sorry`.

   Also here: the backward maps of `Ops/Attention.lean` are the adjoints of their forward ops' derivatives
   (`contract_vjp`, `causalSoftmax_vjp`, `attend_vjp`: the derivative of t ↦ <dOut, op(x + t dx)> at 0 is
   <backward(dOut), dx>), and the softmax map is the row's Jacobian-vector product
   (`causalSoftmaxRow_hasDerivAt`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Attention
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Sums
import TensorEngine.Proofs.AttnCalc.Softmax
import TensorEngine.Proofs.AttnCalc2.SelfContract
import TensorEngine.Proofs.AttnCond.Contract
import TensorEngine.Proofs.AttnCond.Rope
import TensorEngine.Proofs.AttnCond.Gaussian
import TensorEngine.Proofs.AttnCond.Norm

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine

open Ops

/-! ### Helper lemmas -/

/-- Σ_j (if j ≤ q then 1 else 0) = q + 1 (the number of unmasked keys of causal row q). -/
lemma sum_ite_le_one {T : ℕ} (q : Fin T) : ∑ j : Fin T, (if j ≤ q then (1 : ℝ) else 0) = (q : ℕ) + 1 := by
  rw [Finset.sum_boole, Finset.filter_ge_eq_Iic, Fin.card_Iic]
  push_cast
  ring

/-- Unnormalised causal softmax weights along the line s + t ds. -/
noncomputable def expW {T : ℕ} (q : Fin T) (s ds : Fin T → ℝ) (j : Fin T) (t : ℝ) : ℝ :=
  if j ≤ q then Real.exp (s j + t * ds j) else 0

lemma expW_nonneg {T : ℕ} (q : Fin T) (s ds : Fin T → ℝ) (j : Fin T) (t : ℝ) : 0 ≤ expW q s ds j t := by
  unfold expW
  split_ifs <;> positivity

lemma expW_sum_pos {T : ℕ} (q : Fin T) (s ds : Fin T → ℝ) (t : ℝ) : 0 < ∑ j, expW q s ds j t :=
  lt_of_lt_of_le (by simpa [expW] using Real.exp_pos (s q + t * ds q))
    (Finset.single_le_sum (f := fun j => expW q s ds j t) (fun j _ => expW_nonneg q s ds j t)
      (Finset.mem_univ q))

lemma expW_hasDerivAt {T : ℕ} (q : Fin T) (s ds : Fin T → ℝ) (j : Fin T) :
    HasDerivAt (expW q s ds j) (expW q s ds j 0 * ds j) 0 := by
  by_cases hj : j ≤ q
  · have hfun : expW q s ds j = fun t => Real.exp (s j + t * ds j) := funext fun t => by simp [expW, hj]
    have h0 : expW q s ds j 0 = Real.exp (s j) := by simp [expW, hj]
    rw [h0, hfun]
    simpa using (((hasDerivAt_id (0 : ℝ)).mul_const (ds j)).const_add (s j)).exp
  · have hfun : expW q s ds j = fun _ => 0 := funext fun t => by simp [expW, hj]
    have h0 : expW q s ds j 0 = 0 := by simp [expW, hj]
    rw [h0, hfun, zero_mul]
    exact hasDerivAt_const _ _

lemma causalSoftmaxRow_line {T : ℕ} (q : Fin T) (s ds : Fin T → ℝ) (t : ℝ) (k : Fin T) :
    causalSoftmaxRow q (fun j => s j + t * ds j) k = expW q s ds k t / ∑ j, expW q s ds j t := by
  rw [causalSoftmaxRow_eq]
  unfold expW
  split_ifs <;> simp

lemma causalSoftmaxRow_expW {T : ℕ} (q : Fin T) (s ds : Fin T → ℝ) (k : Fin T) :
    causalSoftmaxRow q s k = expW q s ds k 0 / ∑ j, expW q s ds j 0 := by
  rw [← causalSoftmaxRow_line q s ds 0 k]
  congr 1
  funext j
  simp

/-- At constant scores every unmasked key of row q gets weight 1 / (q + 1). -/
lemma causalSoftmaxRow_const {T : ℕ} (q : Fin T) (c : ℝ) (k : Fin T) :
    causalSoftmaxRow q (fun _ => c) k = if k ≤ q then 1 / (((q : ℕ) : ℝ) + 1) else 0 := by
  have hsum : ∑ j : Fin T, (if j ≤ q then Real.exp c else 0) = (((q : ℕ) : ℝ) + 1) * Real.exp c := by
    rw [← sum_ite_le_one q, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by split_ifs <;> simp
  rw [causalSoftmaxRow_eq]
  simp only [hsum]
  split_ifs
  · have : (0 : ℝ) < ((q : ℕ) : ℝ) + 1 := by positivity
    field_simp
  · rfl

/-! ### Softmax weights and derivative for any scores (spread attention) -/

lemma causalSoftmaxRow_nonneg {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (k : Fin T) :
    0 ≤ causalSoftmaxRow q s k := by
  rw [causalSoftmaxRow_eq]
  split_ifs
  · exact div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun j _ => by split_ifs <;> positivity)
  · exact le_rfl

lemma causalSoftmaxRow_masked {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (k : Fin T) (hk : ¬ k ≤ q) :
    causalSoftmaxRow q s k = 0 := by
  rw [causalSoftmaxRow_eq]; simp only [hk, ↓reduceIte]

/-- Σ_k P_k (v_k - D)² = Σ_k P_k v_k² - D², D = Σ_j v_j P_j (the weights sum to one). -/
lemma causalSoftmax_weighted_var {T : ℕ} (q : Fin T) (s v : Fin T → ℝ) :
    ∑ k, causalSoftmaxRow q s k * (v k - ∑ j, v j * causalSoftmaxRow q s j) ^ 2
      = ∑ k, causalSoftmaxRow q s k * v k ^ 2 - (∑ j, v j * causalSoftmaxRow q s j) ^ 2 := by
  have h1 : ∑ k, causalSoftmaxRow q s k = 1 := causalSoftmaxRow_sum q s
  have hpt : ∀ k, causalSoftmaxRow q s k * (v k - ∑ j, v j * causalSoftmaxRow q s j) ^ 2
      = causalSoftmaxRow q s k * v k ^ 2
        - 2 * (∑ j, v j * causalSoftmaxRow q s j) * (v k * causalSoftmaxRow q s k)
        + (∑ j, v j * causalSoftmaxRow q s j) ^ 2 * causalSoftmaxRow q s k := fun k => by ring
  simp only [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, h1]
  ring

/-- The masked sum of squared deviations from c exceeds the one from the masked mean by K (mean - c)². -/
lemma masked_sq_dev {T : ℕ} (q : Fin T) (v : Fin T → ℝ) (c : ℝ) :
    ∑ k, (if k ≤ q then (v k - c) ^ 2 else 0)
      = ∑ k, (if k ≤ q then (v k - (∑ j, if j ≤ q then v j else 0) / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0)
        + (((q : ℕ) : ℝ) + 1) * ((∑ j, if j ≤ q then v j else 0) / (((q : ℕ) : ℝ) + 1) - c) ^ 2 := by
  have hK : (0 : ℝ) < ((q : ℕ) : ℝ) + 1 := by positivity
  generalize hS : (∑ j, if j ≤ q then v j else 0) = S
  have hpt : ∀ k, (if k ≤ q then (v k - c) ^ 2 else 0)
      = (if k ≤ q then (v k - S / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0)
        + 2 * (S / (((q : ℕ) : ℝ) + 1) - c) * (if k ≤ q then v k else 0)
        - 2 * (S / (((q : ℕ) : ℝ) + 1) - c) * (S / (((q : ℕ) : ℝ) + 1)) * (if k ≤ q then (1 : ℝ) else 0)
        + (S / (((q : ℕ) : ℝ) + 1) - c) ^ 2 * (if k ≤ q then (1 : ℝ) else 0) := by
    intro k
    split_ifs <;> ring
  rw [Finset.sum_congr rfl fun k _ => hpt k]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, sum_ite_le_one q, hS]
  generalize (∑ k, if k ≤ q then (v k - S / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0) = A
  field_simp
  ring

/-- Bounded score range: s_j - s_k ≤ 2M on the unmasked keys puts every unmasked weight in
    [e^{-2M}/K, e^{2M}/K], K = q + 1. -/
theorem causalSoftmaxRow_spread {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (M : ℝ)
    (hM : ∀ j k, j ≤ q → k ≤ q → s j - s k ≤ 2 * M) (k : Fin T) (hk : k ≤ q) :
    Real.exp (-(2 * M)) / (((q : ℕ) : ℝ) + 1) ≤ causalSoftmaxRow q s k ∧
      causalSoftmaxRow q s k ≤ Real.exp (2 * M) / (((q : ℕ) : ℝ) + 1) := by
  rw [causalSoftmaxRow_eq]; simp only [hk, ↓reduceIte]
  have hK : (0 : ℝ) < ((q : ℕ) : ℝ) + 1 := by positivity
  have hZpos : 0 < ∑ j, (if j ≤ q then Real.exp (s j) else 0) :=
    lt_of_lt_of_le (by simpa using Real.exp_pos (s q))
      (Finset.single_le_sum (f := fun j => if j ≤ q then Real.exp (s j) else 0)
        (fun j _ => by split_ifs <;> positivity) (Finset.mem_univ q))
  have hup : ∑ j, (if j ≤ q then Real.exp (s j) else 0) ≤ (((q : ℕ) : ℝ) + 1) * Real.exp (s k + 2 * M) := by
    rw [← sum_ite_le_one q, Finset.sum_mul]
    refine Finset.sum_le_sum fun j _ => ?_
    split_ifs with hj
    · rw [one_mul]; exact Real.exp_le_exp.mpr (by linarith [hM j k hj hk])
    · simp
  have hlo : (((q : ℕ) : ℝ) + 1) * Real.exp (s k - 2 * M) ≤ ∑ j, (if j ≤ q then Real.exp (s j) else 0) := by
    rw [← sum_ite_le_one q, Finset.sum_mul]
    refine Finset.sum_le_sum fun j _ => ?_
    split_ifs with hj
    · rw [one_mul]; exact Real.exp_le_exp.mpr (by linarith [hM k j hk hj])
    · simp
  have e1 : Real.exp (-(2 * M)) * Real.exp (s k + 2 * M) = Real.exp (s k) := by
    rw [← Real.exp_add]; ring_nf
  have e2 : Real.exp (2 * M) * Real.exp (s k - 2 * M) = Real.exp (s k) := by
    rw [← Real.exp_add]; ring_nf
  constructor
  · rw [div_le_div_iff₀ hK hZpos]
    nlinarith [mul_le_mul_of_nonneg_left hup (Real.exp_pos (-(2 * M))).le]
  · rw [div_le_div_iff₀ hZpos hK]
    nlinarith [mul_le_mul_of_nonneg_left hlo (Real.exp_pos (2 * M)).le]

/-- Σ_k dS_k² = Σ_k P_k² (v_k - D)². -/
lemma causalSoftmaxBackRow_sq_sum {T : ℕ} (q : Fin T) (s v : Fin T → ℝ) :
    ∑ k, causalSoftmaxBackRow q s v k ^ 2
      = ∑ k, (causalSoftmaxRow q s k * causalSoftmaxRow q s k)
          * (v k - ∑ j, v j * causalSoftmaxRow q s j) ^ 2 :=
  Finset.sum_congr rfl fun k _ => by rw [causalSoftmaxBackRow_apply]; ring

/-- For any scores, Σ_k dS_k² ≤ pmax² Σ_{k≤q} v_k² when every unmasked weight is at most pmax. -/
theorem causalSoftmaxBackRow_sq_le {T : ℕ} (q : Fin T) (s v : Fin T → ℝ) (pmax : ℝ)
    (hmax : ∀ k, k ≤ q → causalSoftmaxRow q s k ≤ pmax) :
    ∑ k, causalSoftmaxBackRow q s v k ^ 2 ≤ pmax ^ 2 * ∑ k, (if k ≤ q then v k ^ 2 else 0) := by
  have hP0 := causalSoftmaxRow_nonneg q s
  have hpmax : 0 ≤ pmax := (hP0 q).trans (hmax q le_rfl)
  have hsq : ∀ k, causalSoftmaxRow q s k * causalSoftmaxRow q s k ≤ pmax * causalSoftmaxRow q s k := by
    intro k
    by_cases hk : k ≤ q
    · exact mul_le_mul_of_nonneg_right (hmax k hk) (hP0 k)
    · rw [causalSoftmaxRow_masked q s k hk]; simp
  have hD := causalSoftmax_weighted_var q s v
  calc ∑ k, causalSoftmaxBackRow q s v k ^ 2
      = ∑ k, (causalSoftmaxRow q s k * causalSoftmaxRow q s k)
          * (v k - ∑ j, v j * causalSoftmaxRow q s j) ^ 2 := causalSoftmaxBackRow_sq_sum q s v
    _ ≤ ∑ k, (pmax * causalSoftmaxRow q s k) * (v k - ∑ j, v j * causalSoftmaxRow q s j) ^ 2 :=
        Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_right (hsq k) (sq_nonneg _)
    _ = pmax * (∑ k, causalSoftmaxRow q s k * v k ^ 2 - (∑ j, v j * causalSoftmaxRow q s j) ^ 2) := by
        rw [← hD, Finset.mul_sum]
        exact Finset.sum_congr rfl fun k _ => by ring
    _ ≤ pmax * ∑ k, causalSoftmaxRow q s k * v k ^ 2 :=
        mul_le_mul_of_nonneg_left (sub_le_self _ (sq_nonneg _)) hpmax
    _ ≤ pmax * ∑ k, pmax * (if k ≤ q then v k ^ 2 else 0) := by
        refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k _ => ?_) hpmax
        by_cases hk : k ≤ q
        · simp only [hk, ↓reduceIte]; exact mul_le_mul_of_nonneg_right (hmax k hk) (sq_nonneg _)
        · simp [hk, causalSoftmaxRow_masked q s k hk]
    _ = pmax ^ 2 * ∑ k, (if k ≤ q then v k ^ 2 else 0) := by rw [← Finset.mul_sum]; ring

/-- For any scores, Σ_k dS_k² ≥ pmin² Σ_{k≤q} (v_k - mean v)² when 0 ≤ pmin ≤ every unmasked weight. -/
theorem causalSoftmaxBackRow_sq_ge {T : ℕ} (q : Fin T) (s v : Fin T → ℝ) (pmin : ℝ) (h0 : 0 ≤ pmin)
    (hmin : ∀ k, k ≤ q → pmin ≤ causalSoftmaxRow q s k) :
    pmin ^ 2 * ∑ k, (if k ≤ q then
        (v k - (∑ j, if j ≤ q then v j else 0) / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0)
      ≤ ∑ k, causalSoftmaxBackRow q s v k ^ 2 := by
  have hK : (0 : ℝ) < ((q : ℕ) : ℝ) + 1 := by positivity
  have hdev := masked_sq_dev q v (∑ j, v j * causalSoftmaxRow q s j)
  calc pmin ^ 2 * ∑ k, (if k ≤ q then
        (v k - (∑ j, if j ≤ q then v j else 0) / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0)
      ≤ pmin ^ 2 * ∑ k, (if k ≤ q then (v k - ∑ j, v j * causalSoftmaxRow q s j) ^ 2 else 0) := by
        refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
        rw [hdev]
        exact le_add_of_nonneg_right (mul_nonneg hK.le (sq_nonneg _))
    _ = ∑ k, (if k ≤ q then pmin ^ 2 * (v k - ∑ j, v j * causalSoftmaxRow q s j) ^ 2 else 0) := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun k _ => by split_ifs <;> ring
    _ ≤ ∑ k, (causalSoftmaxRow q s k * causalSoftmaxRow q s k)
          * (v k - ∑ j, v j * causalSoftmaxRow q s j) ^ 2 := by
        refine Finset.sum_le_sum fun k _ => ?_
        split_ifs with hk
        · refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
          rw [sq]
          exact mul_le_mul (hmin k hk) (hmin k hk) h0 (h0.trans (hmin k hk))
        · exact mul_nonneg (mul_self_nonneg _) (sq_nonneg _)
    _ = ∑ k, causalSoftmaxBackRow q s v k ^ 2 := (causalSoftmaxBackRow_sq_sum q s v).symm

/-! ### Adjoints of the derivatives (the backward maps are the true gradients) -/

private lemma line_hasDerivAt (x dx : ℝ) : HasDerivAt (fun t : ℝ => x + t * dx) dx 0 := by
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const dx).const_add x

/-- `contractBackA` / `contractBackB` are the gradient of <dS, contract(a, b)>: the derivative of
    t ↦ Σ_qk dS_qk contract(a + t da, b + t db)_qk at 0 is <backA dS b, da> + <backB dS a, db>. -/
theorem contract_vjp {Tq Tk d : ℕ} (factor : ℝ) (a da : Fin Tq → Fin d → ℝ) (b db : Fin Tk → Fin d → ℝ)
    (dS : Fin Tq → Fin Tk → ℝ) :
    HasDerivAt (fun t : ℝ => ∑ q, ∑ k, dS q k *
        contract factor (fun q c => a q c + t * da q c) (fun k c => b k c + t * db k c) q k)
      ((∑ q, ∑ c, contractBackA factor dS b q c * da q c)
        + ∑ k, ∑ c, contractBackB factor dS a k c * db k c) 0 := by
  simp only [contract_apply]
  have hterm : ∀ q k, HasDerivAt
      (fun t : ℝ => dS q k * ((∑ c, (a q c + t * da q c) * (b k c + t * db k c)) * factor))
      (dS q k * ((∑ c, (da q c * b k c + a q c * db k c)) * factor)) 0 := by
    intro q k
    refine ((HasDerivAt.fun_sum fun c _ => ?_).mul_const factor).const_mul (dS q k)
    simpa using (line_hasDerivAt (a q c) (da q c)).fun_mul (line_hasDerivAt (b k c) (db k c))
  refine (HasDerivAt.fun_sum fun q _ => HasDerivAt.fun_sum fun k _ => hterm q k).congr_deriv ?_
  have h1 : ∑ q, ∑ c, contractBackA factor dS b q c * da q c
      = ∑ q, ∑ k, ∑ c, dS q k * factor * (da q c * b k c) := by
    refine Finset.sum_congr rfl fun q _ => ?_
    simp only [contractBackA_apply, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun c _ => by ring
  have h2 : ∑ k, ∑ c, contractBackB factor dS a k c * db k c
      = ∑ q, ∑ k, ∑ c, dS q k * factor * (a q c * db k c) := by
    simp only [contractBackB_apply, Finset.sum_mul]
    calc ∑ k, ∑ c, ∑ q, dS q k * factor * a q c * db k c
        = ∑ k, ∑ q, ∑ c, dS q k * factor * a q c * db k c :=
          Finset.sum_congr rfl fun k _ => Finset.sum_comm
      _ = ∑ q, ∑ k, ∑ c, dS q k * factor * a q c * db k c := Finset.sum_comm
      _ = ∑ q, ∑ k, ∑ c, dS q k * factor * (a q c * db k c) :=
          Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun k _ =>
            Finset.sum_congr rfl fun c _ => by ring
  rw [h1, h2, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun c _ => by ring

/-- `attendBackP` / `attendBackV` are the gradient of <g, attend(p, v)>. -/
theorem attend_vjp {Tq Tk d : ℕ} (p dp : Fin Tq → Fin Tk → ℝ) (v dv : Fin Tk → Fin d → ℝ)
    (g : Fin Tq → Fin d → ℝ) :
    HasDerivAt (fun t : ℝ => ∑ q, ∑ c, g q c *
        attendMap (fun q k => p q k + t * dp q k) (fun k c => v k c + t * dv k c) q c)
      ((∑ q, ∑ k, attendBackP g v q k * dp q k) + ∑ k, ∑ c, attendBackV p g k c * dv k c) 0 := by
  simp only [attendMap_apply]
  have hterm : ∀ q c, HasDerivAt
      (fun t : ℝ => g q c * ∑ k, (p q k + t * dp q k) * (v k c + t * dv k c))
      (g q c * ∑ k, (dp q k * v k c + p q k * dv k c)) 0 := by
    intro q c
    refine (HasDerivAt.fun_sum fun k _ => ?_).const_mul (g q c)
    simpa using (line_hasDerivAt (p q k) (dp q k)).fun_mul (line_hasDerivAt (v k c) (dv k c))
  refine (HasDerivAt.fun_sum fun q _ => HasDerivAt.fun_sum fun c _ => hterm q c).congr_deriv ?_
  have h1 : ∑ q, ∑ k, attendBackP g v q k * dp q k = ∑ q, ∑ c, ∑ k, g q c * (dp q k * v k c) := by
    refine Finset.sum_congr rfl fun q _ => ?_
    simp only [attendBackP_apply, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun k _ => by ring
  have h2 : ∑ k, ∑ c, attendBackV p g k c * dv k c = ∑ q, ∑ c, ∑ k, g q c * (p q k * dv k c) := by
    simp only [attendBackV_apply, Finset.sum_mul]
    calc ∑ k, ∑ c, ∑ q, g q c * p q k * dv k c
        = ∑ k, ∑ q, ∑ c, g q c * p q k * dv k c := Finset.sum_congr rfl fun k _ => Finset.sum_comm
      _ = ∑ q, ∑ k, ∑ c, g q c * p q k * dv k c := Finset.sum_comm
      _ = ∑ q, ∑ c, ∑ k, g q c * p q k * dv k c := Finset.sum_congr rfl fun q _ => Finset.sum_comm
      _ = ∑ q, ∑ c, ∑ k, g q c * (p q k * dv k c) :=
          Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun c _ =>
            Finset.sum_congr rfl fun k _ => by ring
  rw [h1, h2, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun k _ => by ring

/-- The softmax map is the row's Jacobian-vector product: the derivative of t ↦ P(s + t ds)_k at 0 is
    `causalSoftmaxBackRow q s ds k` (the Jacobian is symmetric, so the backward map is also the forward one). -/
theorem causalSoftmaxRow_hasDerivAt {T : ℕ} (q : Fin T) (s ds : Fin T → ℝ) (k : Fin T) :
    HasDerivAt (fun t : ℝ => causalSoftmaxRow q (fun j => s j + t * ds j) k)
      (causalSoftmaxBackRow q s ds k) 0 := by
  have hfun : (fun t : ℝ => causalSoftmaxRow q (fun j => s j + t * ds j) k)
      = fun t => expW q s ds k t / ∑ j, expW q s ds j t :=
    funext fun t => causalSoftmaxRow_line q s ds t k
  rw [hfun]
  have hd := (expW_hasDerivAt q s ds k).div (HasDerivAt.fun_sum fun j _ => expW_hasDerivAt q s ds j)
    (expW_sum_pos q s ds 0).ne'
  convert hd using 1
  set Z := ∑ j, expW q s ds j 0 with hZ
  have hZpos : 0 < Z := expW_sum_pos q s ds 0
  rw [causalSoftmaxBackRow_apply]
  simp only [causalSoftmaxRow_expW q s ds, ← hZ]
  have hc : ∑ j, ds j * (expW q s ds j 0 / Z) = (∑ j, expW q s ds j 0 * ds j) / Z := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hc]
  field_simp

/-- `causalSoftmaxBackRow` is the gradient of <dP, P(s)>: the derivative of t ↦ Σ_k dP_k P(s + t ds)_k at 0
    is Σ_k back(dP)_k ds_k. -/
theorem causalSoftmax_vjp {T : ℕ} (q : Fin T) (s ds dP : Fin T → ℝ) :
    HasDerivAt (fun t : ℝ => ∑ k, dP k * causalSoftmaxRow q (fun j => s j + t * ds j) k)
      (∑ k, causalSoftmaxBackRow q s dP k * ds k) 0 := by
  refine (HasDerivAt.fun_sum fun k _ =>
    (causalSoftmaxRow_hasDerivAt q s ds k).const_mul (dP k)).congr_deriv ?_
  simp only [causalSoftmaxBackRow_apply]
  set P := causalSoftmaxRow q s
  have lhs : ∑ k, dP k * (P k * (ds k - ∑ j, ds j * P j))
      = ∑ k, P k * dP k * ds k - (∑ k, dP k * P k) * ∑ j, ds j * P j := by
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  have rhs : ∑ k, P k * (dP k - ∑ j, dP j * P j) * ds k
      = ∑ k, P k * dP k * ds k - (∑ k, dP k * P k) * ∑ j, ds j * P j := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  rw [lhs, rhs]

/-! ### Claims -/

theorem rope_rotation_scaling_holds : rope_rotation_scaling := by
  intro N ξ hN
  simp only [rpow_sq_eq hN]
  congr 1; ring

theorem rope_rotation_identity_holds : rope_rotation_identity := by
  intro base t h x dx
  refine ⟨?_, fun j => ?_⟩
  · rw [Fin.sum_univ_add, Fin.sum_univ_add, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [rope_left, rope_right]
    have hcs := Real.cos_sq_add_sin_sq (ropeAngle base t h i)
    linear_combination (x (Fin.castAdd h i) ^ 2 + x (Fin.natAdd h i) ^ 2) * hcs
  · refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · simp only [rope_left]; ring
    · simp only [rope_right]; ring

theorem attend_mean_plus_noise_scaling_holds : attend_mean_plus_noise_scaling := by
  intro N k w μ σ hN
  simp only [← Real.rpow_add hN, rpow_sq_eq hN]
  congr 2 <;> ring

theorem attend_mean_plus_noise_identity_holds : attend_mean_plus_noise_identity := by
  intro Ω _ _ T p m s ξ hL2 horth hmean hvar
  have h := weighted_mean_plus_noise_uncorr p (fun _ => m) s ξ hL2 horth hmean hvar
  rw [← Finset.sum_mul, mul_pow] at h
  simpa only [attend_eq] using h

/-- The round-1 statement (independent values) as a corollary. -/
theorem attend_mean_plus_noise_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] (T : ℕ) (p : Fin T → ℝ) (m s : ℝ) (ξ : Fin T → Ω → ℝ)
    (hL2 : ∀ k, MemLp (ξ k) 2) (hind : iIndepFun ξ) (hmean : ∀ k, ∫ ω, ξ k ω = 0)
    (hvar : ∀ k, ∫ ω, (ξ k ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.attend p fun k => m + ξ k ω) ^ 2 = (∑ k, p k) ^ 2 * m ^ 2 + (∑ k, p k ^ 2) * s ^ 2 :=
  attend_mean_plus_noise_identity_holds T p m s ξ hL2 (uncorrelated_of_iIndepFun ξ hL2 hind hmean) hmean hvar

theorem contract_init_forward_scaling_holds : contract_init_forward_scaling := by
  intro N t α β κ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-- The round-1..3 statement of `contract_init_forward`: the query row and the key row are independent
    UNCONDITIONALLY (e.g. rows that read independent inputs, or a deterministic input). It does not apply to a self
    score, whose q and k read the same token; the conditional claim `contract_init_forward_identity` does. -/
theorem contract_init_forward_unconditional {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (Tq Tk d : ℕ) (factor sa sb : ℝ) (a : Fin Tq → Fin d → Ω → ℝ) (b : Fin Tk → Fin d → Ω → ℝ)
    (q : Fin Tq) (k : Fin Tk) (haL2 : ∀ c, MemLp (a q c) 2) (hbL2 : ∀ c, MemLp (b k c) 2)
    (horth : ∀ c c', c ≠ c' → ∫ ω, a q c ω * a q c' ω = 0)
    (hab : IndepFun (fun ω c => a q c ω) (fun ω c => b k c ω))
    (hva : ∀ c, ∫ ω, (a q c ω) ^ 2 = sa ^ 2) (hvb : ∀ c, ∫ ω, (b k c ω) ^ 2 = sb ^ 2) :
    ∫ ω, (Ops.contract factor (fun q' c => a q' c ω) (fun k' c => b k' c ω) q k) ^ 2
      = factor ^ 2 * ((d : ℝ) * (sa ^ 2 * sb ^ 2)) := by
  simp only [contract_apply]
  -- E[(a_c a_c')(b_c b_c')] = E[a_c a_c'] E[b_c b_c'] (the vectors a_q and b_k are independent)
  have hprod : ∀ c c', ∫ ω, (a q c ω * a q c' ω) * (b k c ω * b k c' ω)
      = (∫ ω, a q c ω * a q c' ω) * ∫ ω, b k c ω * b k c' ω := by
    intro c c'
    have h := hab.comp (φ := fun x : Fin d → ℝ => x c * x c') (ψ := fun y : Fin d → ℝ => y c * y c')
      (by fun_prop)
      (by fun_prop)
    exact h.integral_fun_mul_eq_mul_integral ((haL2 c).integrable_mul (haL2 c')).aestronglyMeasurable
      ((hbL2 c).integrable_mul (hbL2 c')).aestronglyMeasurable
  have hint : ∀ c c', Integrable (fun ω => (a q c ω * a q c' ω) * (b k c ω * b k c' ω)) := by
    intro c c'
    have h := hab.comp (φ := fun x : Fin d → ℝ => x c * x c') (ψ := fun y : Fin d → ℝ => y c * y c')
      (by fun_prop)
      (by fun_prop)
    exact h.integrable_mul ((haL2 c).integrable_mul (haL2 c')) ((hbL2 c).integrable_mul (hbL2 c'))
  -- E[a_c a_c'] = sa² if c = c', else E[a_c] E[a_c'] = 0
  have hcross : ∀ c c', ∫ ω, a q c ω * a q c' ω = if c = c' then sa ^ 2 else 0 := by
    intro c c'
    split_ifs with h
    · subst h
      simpa [sq] using hva c
    · exact horth c c' h
  have hbb : ∀ c, ∫ ω, b k c ω * b k c ω = sb ^ 2 := fun c => by simpa [sq] using hvb c
  calc ∫ ω, ((∑ c, a q c ω * b k c ω) * factor) ^ 2
      = ∫ ω, ∑ c, ∑ c', ((a q c ω * a q c' ω) * (b k c ω * b k c' ω)) * factor ^ 2 := by
        congr 1
        ext ω
        rw [mul_pow, sq (∑ c, a q c ω * b k c ω), Finset.sum_mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl fun c _ => ?_
        rw [Finset.sum_mul]
        exact Finset.sum_congr rfl fun c' _ => by ring
    _ = ∑ c, ∑ c', (∫ ω, (a q c ω * a q c' ω) * (b k c ω * b k c' ω)) * factor ^ 2 := by
        rw [integral_finsetSum _ fun c _ => integrable_finsetSum _ fun c' _ => (hint c c').mul_const _]
        refine Finset.sum_congr rfl fun c _ => ?_
        rw [integral_finsetSum _ fun c' _ => (hint c c').mul_const _]
        exact Finset.sum_congr rfl fun c' _ => integral_mul_const _ _
    _ = factor ^ 2 * ((d : ℝ) * (sa ^ 2 * sb ^ 2)) := by
        simp only [hprod, hcross, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true, hbb,
          Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring

/-- The claim, conditionally on the input (the proof is `AttnCond.contract_init_forward_conditional`). -/
theorem contract_init_forward_identity_holds : contract_init_forward_identity := by
  intro X P Q _ _ _ μX μP μQ _ _ _ Tq Tk d factor sa sb A B q k hAm hBm hA2 hB2 hiso htr hint
  exact AttnCond.contract_init_forward_conditional μX μP μQ Tq Tk d factor sa sb A B q k hAm hBm hA2 hB2 hiso htr hint

theorem contract_self_diagonal_scaling_holds : contract_self_diagonal_scaling := by
  intro N t α β κ hN
  simp only [← Real.rpow_add hN]
  congr 1; ring

/-- The mean of a score whose operands are coherent coordinatewise: E[a_qc b_kc] = ρ for every c gives
    E[S_qk] = factor d ρ (no independence). -/
theorem contract_coherent_mean {Ω : Type*} [MeasureSpace Ω] {Tq Tk d : ℕ} (factor ρ : ℝ)
    (a : Fin Tq → Fin d → Ω → ℝ) (b : Fin Tk → Fin d → Ω → ℝ) (q : Fin Tq) (k : Fin Tk)
    (hint : ∀ c, Integrable (fun ω => a q c ω * b k c ω)) (hcorr : ∀ c, ∫ ω, a q c ω * b k c ω = ρ) :
    ∫ ω, Ops.contract factor (fun i c => a i c ω) (fun j c => b j c ω) q k = factor * ((d : ℝ) * ρ) := by
  simp only [contract_apply]
  rw [integral_mul_const, integral_finsetSum _ fun c _ => hint c]
  simp only [hcorr, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

theorem contract_self_diagonal_identity_holds : contract_self_diagonal_identity := by
  intro Ω _ _ T d factor s x q hint hvar
  have hint' : ∀ c, Integrable (fun ω => x q c ω * x q c ω) := fun c => by simpa [sq] using hint c
  have hvar' : ∀ c, ∫ ω, x q c ω * x q c ω = s ^ 2 := fun c => by simpa [sq] using hvar c
  refine ⟨contract_coherent_mean factor (s ^ 2) x x q q hint' hvar', ?_,
    fun κ hint4 h4 hcross => AttnCalc2.self_contract_second_moment T d factor s κ x q hint4 h4 hcross,
    fun hf ω k => AttnCalc2.self_contract_cauchy_schwarz factor hf (fun q' c => x q' c ω) q k⟩
  intro Tq Tk a b q' k ρ hab hcorr
  have hmean := contract_coherent_mean factor ρ a b q' k hab hcorr
  refine ⟨hmean, fun hL2 => ?_⟩
  -- (E S)² ≤ E S²: the variance is nonnegative
  have hv := ProbabilityTheory.variance_eq_sub hL2
  have h0 := ProbabilityTheory.variance_nonneg
    (fun ω => Ops.contract factor (fun i c => a i c ω) (fun j c => b j c ω) q' k) volume
  rw [hv] at h0
  simp only [Pi.pow_apply] at h0
  rw [← hmean]
  linarith

theorem contract_backward_keys_scaling_holds : contract_backward_keys_scaling := by
  intro N t γ κ μ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, mul_add]
  congr 2 <;> ring

theorem contract_backward_keys_identity_holds : contract_backward_keys_identity := by
  intro Ω _ _ Tq Tk d factor s dS μ ξ q c hL2 horth hmean hvar
  refine ⟨?_, Finset.sum_mul_sq_le_sq_mul_sq _ _ _⟩
  have h : ∫ ω, (∑ k, dS q k * factor * (μ k c + ξ k c ω)) ^ 2
      = (∑ k, dS q k * factor * μ k c) ^ 2 + (∑ k, (dS q k * factor) ^ 2) * s ^ 2 :=
    weighted_mean_plus_noise_uncorr (fun k => dS q k * factor) (fun k => μ k c) s (fun k => ξ k c)
      hL2 horth hmean hvar
  have e1 : ∑ k, dS q k * factor * μ k c = (∑ k, dS q k * μ k c) * factor := by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun k _ => by ring
  have e2 : ∑ k, (dS q k * factor) ^ 2 = (∑ k, dS q k ^ 2) * factor ^ 2 := by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun k _ => by ring
  simp only [contractBackA_apply]
  rw [h, e1, e2]
  ring

theorem contract_backward_queries_scaling_holds : contract_backward_queries_scaling := by
  intro N t γ κ μ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN, mul_add]
  congr 2 <;> ring

theorem contract_backward_queries_identity_holds : contract_backward_queries_identity := by
  intro Ω _ _ Tq Tk d factor s dS μ ξ k c hL2 horth hmean hvar
  refine ⟨?_, Finset.sum_mul_sq_le_sq_mul_sq _ _ _⟩
  have h : ∫ ω, (∑ q, dS q k * factor * (μ q c + ξ q c ω)) ^ 2
      = (∑ q, dS q k * factor * μ q c) ^ 2 + (∑ q, (dS q k * factor) ^ 2) * s ^ 2 :=
    weighted_mean_plus_noise_uncorr (fun q => dS q k * factor) (fun q => μ q c) s (fun q => ξ q c)
      hL2 horth hmean hvar
  have e1 : ∑ q, dS q k * factor * μ q c = (∑ q, dS q k * μ q c) * factor := by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun q _ => by ring
  have e2 : ∑ q, (dS q k * factor) ^ 2 = (∑ q, dS q k ^ 2) * factor ^ 2 := by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun q _ => by ring
  simp only [contractBackB_apply]
  rw [h, e1, e2]
  ring

theorem softmax_uniform_init_scaling_holds : softmax_uniform_init_scaling := by
  intro N t hN
  rw [← Real.rpow_neg hN.le]
  congr 1; ring

theorem softmax_uniform_init_identity_holds : softmax_uniform_init_identity := by
  refine ⟨fun T q c k => causalSoftmaxRow_const q c k, fun T q s k => ⟨causalSoftmaxRow_nonneg q s k, ?_⟩,
    fun T q s M hM k hk => causalSoftmaxRow_spread q s M hM k hk⟩
  calc causalSoftmaxRow q s k ≤ ∑ j, causalSoftmaxRow q s j :=
        Finset.single_le_sum (f := fun j => causalSoftmaxRow q s j) (fun j _ => causalSoftmaxRow_nonneg q s j)
          (Finset.mem_univ k)
    _ = 1 := causalSoftmaxRow_sum q s

theorem softmax_derivative_scaling_holds : softmax_derivative_scaling := by
  intro N t γ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_sub hN]
  congr 1; ring

theorem softmax_derivative_identity_holds : softmax_derivative_identity := by
  refine ⟨fun T q s dP => ?_, fun T q c dP => ?_, fun T q s dP pmax hmax => ?_,
    fun T q s dP pmin h0 hmin => ?_, fun T q s dP M hM => ?_,
    -- any scores (round 3, `Proofs/AttnCalc/Softmax.lean`)
    fun T q s dP => AttnCalc.softmax_back_sq_exact q s dP,
    fun T q s dP => AttnCalc.softmax_back_quarter q s dP,
    fun T q s dP k0 => AttnCalc.softmax_back_saturated q s dP k0,
    fun T q s dP k0 htop => AttnCalc.softmax_back_top q s dP k0 htop,
    fun T q s k0 hk0 => AttnCalc.softmax_back_single q s k0 hk0,
    fun T q s dP c hs hm => AttnCalc.softmax_back_attain q s dP c hs hm⟩
  · -- every row sums to zero: Σ_k P_k (dP_k - D) = D - D Σ_k P_k = 0
    simp only [causalSoftmaxBackRow_apply, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul,
      causalSoftmaxRow_sum, one_mul]
    rw [sub_eq_zero]
    exact Finset.sum_congr rfl fun k _ => mul_comm _ _
  · set K : ℝ := ((q : ℕ) : ℝ) + 1 with hK
    have hKpos : 0 < K := by positivity
    set S := ∑ j, (if j ≤ q then dP j else 0) with hS
    set Q := ∑ k, (if k ≤ q then dP k ^ 2 else 0) with hQ
    have hD : ∑ j, dP j * causalSoftmaxRow q (fun _ => c) j = S / K := by
      simp only [causalSoftmaxRow_const, hS, Finset.sum_div]
      exact Finset.sum_congr rfl fun j _ => by split_ifs <;> ring
    have hback : ∀ k, causalSoftmaxBackRow q (fun _ => c) dP k
        = if k ≤ q then (dP k - S / K) / K else 0 := by
      intro k
      rw [causalSoftmaxBackRow_apply, hD, causalSoftmaxRow_const]
      split_ifs <;> ring
    have hsq : ∑ k, causalSoftmaxBackRow q (fun _ => c) dP k ^ 2 = (Q - S ^ 2 / K) / K ^ 2 := by
      simp only [hback]
      have hpt : ∀ k, (if k ≤ q then (dP k - S / K) / K else 0) ^ 2
          = ((if k ≤ q then dP k ^ 2 else 0) - 2 * (S / K) * (if k ≤ q then dP k else 0)
              + (S / K) ^ 2 * (if k ≤ q then (1 : ℝ) else 0)) / K ^ 2 := by
        intro k
        split_ifs
        · ring_nf
        · simp
      simp only [hpt]
      rw [← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
        ← Finset.mul_sum, sum_ite_le_one q, ← hS, ← hQ, ← hK]
      field_simp
      ring
    refine ⟨hback, hsq, ?_⟩
    rw [hsq]
    apply div_le_div_of_nonneg_right _ (by positivity)
    exact sub_le_self _ (by positivity)
  · exact causalSoftmaxBackRow_sq_le q s dP pmax hmax
  · exact causalSoftmaxBackRow_sq_ge q s dP pmin h0 hmin
  · -- bounded score range: pmax = e^{2M}/K, pmin = e^{-2M}/K
    have hsp := causalSoftmaxRow_spread q s M hM
    have e4 : Real.exp (4 * M) / (((q : ℕ) : ℝ) + 1) ^ 2
        = (Real.exp (2 * M) / (((q : ℕ) : ℝ) + 1)) ^ 2 := by
      rw [div_pow, sq (Real.exp (2 * M)), ← Real.exp_add]; ring_nf
    have e4' : Real.exp (-(4 * M)) / (((q : ℕ) : ℝ) + 1) ^ 2
        = (Real.exp (-(2 * M)) / (((q : ℕ) : ℝ) + 1)) ^ 2 := by
      rw [div_pow, sq (Real.exp (-(2 * M))), ← Real.exp_add]; ring_nf
    refine ⟨?_, ?_⟩
    · rw [e4]; exact causalSoftmaxBackRow_sq_le q s dP _ fun k hk => (hsp k hk).2
    · rw [e4']; exact causalSoftmaxBackRow_sq_ge q s dP _ (by positivity) fun k hk => (hsp k hk).1

theorem attend_backward_values_scaling_holds : attend_backward_values_scaling := by
  intro N t w μ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2 <;> ring

theorem attend_backward_values_identity_holds : attend_backward_values_identity := by
  intro Ω _ _ Tq Tk d s p μ ξ k c hL2 horth hmean hvar
  refine ⟨?_, Finset.sum_mul_sq_le_sq_mul_sq _ _ _⟩
  have hcomm : ∀ ω, ∑ q, (μ q c + ξ q c ω) * p q k = ∑ q, p q k * (μ q c + ξ q c ω) :=
    fun ω => Finset.sum_congr rfl fun q _ => mul_comm _ _
  simp only [attendBackV_apply, hcomm]
  exact weighted_mean_plus_noise_uncorr (fun q => p q k) (fun q => μ q c) s (fun q => ξ q c) hL2 horth hmean hvar

theorem attend_backward_probs_scaling_holds : attend_backward_probs_scaling := by
  intro N t γ μ σ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 2 <;> ring

theorem attend_backward_probs_identity_holds : attend_backward_probs_identity := by
  intro Ω _ _ Tq Tk d s g μ ξ q k hL2 horth hmean hvar
  refine ⟨?_, Finset.sum_mul_sq_le_sq_mul_sq _ _ _⟩
  simp only [attendBackP_apply]
  exact weighted_mean_plus_noise_uncorr (fun c => g q c) (fun c => μ k c) s (ξ k) hL2 horth hmean hvar

/-! ### The round-1 (independent) statements, as corollaries of the uncorrelated ones -/

theorem contract_init_forward_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (Tq Tk d : ℕ) (factor sa sb : ℝ) (a : Fin Tq → Fin d → Ω → ℝ) (b : Fin Tk → Fin d → Ω → ℝ)
    (q : Fin Tq) (k : Fin Tk)
    (haL2 : ∀ c, MemLp (a q c) 2) (hbL2 : ∀ c, MemLp (b k c) 2) (hind : iIndepFun (a q))
    (hab : IndepFun (fun ω c => a q c ω) (fun ω c => b k c ω)) (hmean : ∀ c, ∫ ω, a q c ω = 0)
    (hva : ∀ c, ∫ ω, (a q c ω) ^ 2 = sa ^ 2) (hvb : ∀ c, ∫ ω, (b k c ω) ^ 2 = sb ^ 2) :
    ∫ ω, (Ops.contract factor (fun q' c => a q' c ω) (fun k' c => b k' c ω) q k) ^ 2
      = factor ^ 2 * ((d : ℝ) * (sa ^ 2 * sb ^ 2)) :=
  contract_init_forward_unconditional Tq Tk d factor sa sb a b q k haL2 hbL2
    (uncorrelated_of_iIndepFun (a q) haL2 hind hmean) hab hva hvb

theorem contract_backward_keys_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (Tq Tk d : ℕ) (factor s : ℝ) (dS : Fin Tq → Fin Tk → ℝ) (μ : Fin Tk → Fin d → ℝ)
    (ξ : Fin Tk → Fin d → Ω → ℝ) (q : Fin Tq) (c : Fin d)
    (hL2 : ∀ k, MemLp (ξ k c) 2) (hind : iIndepFun (fun k => ξ k c)) (hmean : ∀ k, ∫ ω, ξ k c ω = 0)
    (hvar : ∀ k, ∫ ω, (ξ k c ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.contractBackA factor dS (fun k c' => μ k c' + ξ k c' ω) q c) ^ 2
        = factor ^ 2 * ((∑ k, dS q k * μ k c) ^ 2 + (∑ k, dS q k ^ 2) * s ^ 2) ∧
      (∑ k, dS q k * μ k c) ^ 2 ≤ (∑ k, dS q k ^ 2) * ∑ k, μ k c ^ 2 :=
  contract_backward_keys_identity_holds Tq Tk d factor s dS μ ξ q c hL2
    (uncorrelated_of_iIndepFun (fun k => ξ k c) hL2 hind hmean) hmean hvar

theorem contract_backward_queries_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (Tq Tk d : ℕ) (factor s : ℝ) (dS : Fin Tq → Fin Tk → ℝ) (μ : Fin Tq → Fin d → ℝ)
    (ξ : Fin Tq → Fin d → Ω → ℝ) (k : Fin Tk) (c : Fin d)
    (hL2 : ∀ q, MemLp (ξ q c) 2) (hind : iIndepFun (fun q => ξ q c)) (hmean : ∀ q, ∫ ω, ξ q c ω = 0)
    (hvar : ∀ q, ∫ ω, (ξ q c ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.contractBackB factor dS (fun q c' => μ q c' + ξ q c' ω) k c) ^ 2
        = factor ^ 2 * ((∑ q, dS q k * μ q c) ^ 2 + (∑ q, dS q k ^ 2) * s ^ 2) ∧
      (∑ q, dS q k * μ q c) ^ 2 ≤ (∑ q, dS q k ^ 2) * ∑ q, μ q c ^ 2 :=
  contract_backward_queries_identity_holds Tq Tk d factor s dS μ ξ k c hL2
    (uncorrelated_of_iIndepFun (fun q => ξ q c) hL2 hind hmean) hmean hvar

theorem attend_backward_values_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (Tq Tk d : ℕ) (s : ℝ) (p : Fin Tq → Fin Tk → ℝ) (μ : Fin Tq → Fin d → ℝ)
    (ξ : Fin Tq → Fin d → Ω → ℝ) (k : Fin Tk) (c : Fin d)
    (hL2 : ∀ q, MemLp (ξ q c) 2) (hind : iIndepFun (fun q => ξ q c)) (hmean : ∀ q, ∫ ω, ξ q c ω = 0)
    (hvar : ∀ q, ∫ ω, (ξ q c ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.attendBackV p (fun q c' => μ q c' + ξ q c' ω) k c) ^ 2
        = (∑ q, p q k * μ q c) ^ 2 + (∑ q, p q k ^ 2) * s ^ 2 ∧
      (∑ q, p q k * μ q c) ^ 2 ≤ (∑ q, p q k ^ 2) * ∑ q, μ q c ^ 2 :=
  attend_backward_values_identity_holds Tq Tk d s p μ ξ k c hL2
    (uncorrelated_of_iIndepFun (fun q => ξ q c) hL2 hind hmean) hmean hvar

theorem attend_backward_probs_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (Tq Tk d : ℕ) (s : ℝ) (g : Fin Tq → Fin d → ℝ) (μ : Fin Tk → Fin d → ℝ)
    (ξ : Fin Tk → Fin d → Ω → ℝ) (q : Fin Tq) (k : Fin Tk)
    (hL2 : ∀ c, MemLp (ξ k c) 2) (hind : iIndepFun (ξ k)) (hmean : ∀ c, ∫ ω, ξ k c ω = 0)
    (hvar : ∀ c, ∫ ω, (ξ k c ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.attendBackP g (fun k' c => μ k' c + ξ k' c ω) q k) ^ 2
        = (∑ c, g q c * μ k c) ^ 2 + (∑ c, g q c ^ 2) * s ^ 2 ∧
      (∑ c, g q c * μ k c) ^ 2 ≤ (∑ c, g q c ^ 2) * ∑ c, μ k c ^ 2 :=
  attend_backward_probs_identity_holds Tq Tk d s g μ ξ q k hL2
    (uncorrelated_of_iIndepFun (ξ k) hL2 hind hmean) hmean hvar

end TensorEngine
