import Mathlib.Analysis.Convex.Deriv
import TensorEngine.Proofs.ErfBridge.Total
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Spec

/-! The erf mixture (p4b §3.1–§3.2): from the node checks (12), φ̃ and d̃ approximate tanh and d = sech² within
δ = 1/1024 everywhere (`approx_bound`: cell interpolation with |g″| ≤ 5 on [0, 6], Mills tails beyond, parity), and
the Gaussian smoothings of φ̃ and d̃ are the closed forms M and G (`conv_identities`). -/

open MeasureTheory ProbabilityTheory Set
open TensorEngine.Ops

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.Window

/-- One side of the interpolation bound: with g'' ≥ −M, g(x) ≤ max(g a, g b) + M (x − a)(b − x)/2 on [a, b]. -/
lemma le_max_add_of_deriv2 {g g' g'' : ℝ → ℝ} {M a b x : ℝ} (hg : ∀ t, HasDerivAt g (g' t) t)
    (hg' : ∀ t, HasDerivAt g' (g'' t) t) (hM : ∀ t, -M ≤ g'' t) (hx : x ∈ Icc a b) :
    g x ≤ max (g a) (g b) + M * ((x - a) * (b - x)) / 2 := by
  let ψ : ℝ → ℝ := fun t => g t + M * ((t - a) * (t - b)) / 2
  have hq : ∀ t, HasDerivAt (fun t => M * ((t - a) * (t - b)) / 2) (M * ((t - a) + (t - b)) / 2) t := by
    intro t
    convert ((((hasDerivAt_id' t).sub_const a).fun_mul ((hasDerivAt_id' t).sub_const b)).const_mul M).div_const 2
      using 1
    ring
  have hψ : ConvexOn ℝ univ ψ := by
    refine convexOn_of_hasDerivWithinAt2_nonneg convex_univ
      (f' := fun t => g' t + M * ((t - a) + (t - b)) / 2) (f'' := fun t => g'' t + M)
      (fun t _ => ((hg t).fun_add (hq t)).continuousAt.continuousWithinAt)
      (fun t _ => ((hg t).fun_add (hq t)).hasDerivWithinAt) (fun t _ => ?_) (fun t _ => by linarith [hM t])
    convert ((hg' t).fun_add ((((hasDerivAt_id' t).sub_const a).fun_add
      ((hasDerivAt_id' t).sub_const b)).const_mul M |>.div_const 2)).hasDerivWithinAt using 1
    ring
  have hab : a ≤ b := hx.1.trans hx.2
  have h := hψ.le_on_segment (mem_univ a) (mem_univ b) (by rwa [segment_eq_Icc hab])
  simp only [ψ, sub_self, zero_mul, mul_zero, zero_div, add_zero] at h
  linarith

/-- Interpolation on a cell: |g| ≤ ε at the ends and |g''| ≤ M give |g| ≤ ε + M (b − a)²/8 on [a, b]. -/
lemma abs_le_of_deriv2 {g g' g'' : ℝ → ℝ} {M ε a b x : ℝ} (hg : ∀ t, HasDerivAt g (g' t) t)
    (hg' : ∀ t, HasDerivAt g' (g'' t) t) (hM : ∀ t, |g'' t| ≤ M) (ha : |g a| ≤ ε) (hb : |g b| ≤ ε)
    (hx : x ∈ Icc a b) : |g x| ≤ ε + M * (b - a) ^ 2 / 8 := by
  have hup := le_max_add_of_deriv2 (M := M) hg hg' (fun t => by linarith [neg_abs_le (g'' t), hM t]) hx
  have hlo := le_max_add_of_deriv2 (M := M) (g := fun t => -g t) (fun t => (hg t).neg) (fun t => (hg' t).neg)
    (fun t => by linarith [le_abs_self (g'' t), hM t]) hx
  have hcell : (x - a) * (b - x) ≤ (b - a) ^ 2 / 4 := by nlinarith [sq_nonneg (2 * x - a - b)]
  have hMc := mul_le_mul_of_nonneg_left hcell ((abs_nonneg _).trans (hM a))
  rw [abs_le] at ha hb ⊢
  have h1 := max_le ha.2 hb.2
  have h2 := max_le (neg_le.mp ha.1) (neg_le.mp hb.1)
  constructor <;> linarith

/-! ### Derivatives and second-derivative bounds of the mixture -/

/-- (erf(k x))′ = (2k/√π) e^{−k²x²}. -/
lemma hasDerivAt_erf_mul (k x : ℝ) :
    HasDerivAt (fun x => (ScalarErf.erf (k * x) : ℝ)) (2 * k / Real.sqrt Real.pi * Real.exp (-(k ^ 2 * x ^ 2))) x := by
  have h := (((Gelu.hasDerivAt_normCdf (Real.sqrt 2 * (k * x))).comp x
    (((hasDerivAt_id' x).const_mul k).const_mul (Real.sqrt 2))).const_mul 2).sub_const 1
  convert h using 1
  · rfl
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  unfold normPdf
  have he : -(Real.sqrt 2 * (k * x)) ^ 2 / 2 = -(k ^ 2 * x ^ 2) := by
    rw [mul_pow, h2]
    ring
  rw [he, Real.sqrt_mul (by norm_num)]
  field_simp

/-- (e^{−k²x²})′ = −2k²x e^{−k²x²}. -/
lemma hasDerivAt_gauss (k x : ℝ) :
    HasDerivAt (fun x => Real.exp (-(k ^ 2 * x ^ 2))) (-(2 * k ^ 2 * x) * Real.exp (-(k ^ 2 * x ^ 2))) x := by
  convert (((hasDerivAt_pow 2 x).const_mul (k ^ 2)).fun_neg).exp using 1
  ring

/-- (−2k²x e^{−k²x²})′ = (4k⁴x² − 2k²) e^{−k²x²}. -/
lemma hasDerivAt_gauss' (k x : ℝ) :
    HasDerivAt (fun x => -(2 * k ^ 2 * x) * Real.exp (-(k ^ 2 * x ^ 2)))
      ((4 * k ^ 4 * x ^ 2 - 2 * k ^ 2) * Real.exp (-(k ^ 2 * x ^ 2))) x := by
  convert (((hasDerivAt_id' x).const_mul (2 * k ^ 2)).fun_neg).fun_mul (hasDerivAt_gauss k x) using 1
  ring

/-- |2y| e^{−y²} ≤ 1. -/
lemma abs_two_mul_exp_le (y : ℝ) : |2 * y| * Real.exp (-y ^ 2) ≤ 1 := by
  have he := Real.add_one_le_exp (y ^ 2)
  have hy : |2 * y| ≤ Real.exp (y ^ 2) := by
    rw [abs_le]
    constructor <;> nlinarith [sq_nonneg (y + 1), sq_nonneg (y - 1)]
  calc |2 * y| * Real.exp (-y ^ 2) ≤ Real.exp (y ^ 2) * Real.exp (-y ^ 2) :=
        mul_le_mul_of_nonneg_right hy (Real.exp_pos _).le
    _ = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]

/-- |4y² − 2| e^{−y²} ≤ 2. -/
lemma abs_quad_exp_le (y : ℝ) : |4 * y ^ 2 - 2| * Real.exp (-y ^ 2) ≤ 2 := by
  have he := Real.add_one_le_exp (y ^ 2 / 2)
  have hsq : Real.exp (y ^ 2) = Real.exp (y ^ 2 / 2) ^ 2 := by
    rw [← Real.exp_nat_mul]
    ring_nf
  have hy : |4 * y ^ 2 - 2| ≤ 2 * Real.exp (y ^ 2) := by
    rw [abs_le, hsq]
    constructor <;> nlinarith [sq_nonneg (y ^ 2 / 2 - 1), Real.exp_pos (y ^ 2 / 2), sq_nonneg y]
  calc |4 * y ^ 2 - 2| * Real.exp (-y ^ 2) ≤ 2 * Real.exp (y ^ 2) * Real.exp (-y ^ 2) :=
        mul_le_mul_of_nonneg_right hy (Real.exp_pos _).le
    _ = 2 := by rw [mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one]

/-- The mixture facts used: positive weights summing to one, κ_j > 1/2, and Σ w_j κ_j^r < 1 for r = 1, 2, 3. -/
lemma mix_facts :
    (∀ j, 0 < (mixW j : ℝ)) ∧ (∀ j, 1 / 2 < (mixK j : ℝ)) ∧ ∑ j, (mixW j : ℝ) = 1 ∧
      ∑ j, (mixW j : ℝ) * mixK j < 1 ∧ ∑ j, (mixW j : ℝ) * mixK j ^ 2 < 1 ∧
      ∑ j, (mixW j : ℝ) * mixK j ^ 3 < 1 := by
  refine ⟨fun j => ?_, fun j => ?_, ?_, ?_, ?_, ?_⟩
  · fin_cases j <;> norm_num [mixW]
  · fin_cases j <;> norm_num [mixK]
  all_goals simp only [Fin.sum_univ_three, mixW, mixK]
  all_goals norm_num

/-- 8/5 < √π. -/
lemma sqrt_pi_gt : 8 / 5 < Real.sqrt Real.pi := by
  rw [Real.lt_sqrt (by norm_num)]
  linarith [Real.pi_gt_three]

/-- d̃′. -/
def dT1 (x : ℝ) : ℝ :=
  ∑ j, 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * (-(2 * (mixK j : ℝ) ^ 2 * x) *
    Real.exp (-((mixK j : ℝ) ^ 2 * x ^ 2)))

/-- d̃″. -/
def dT2 (x : ℝ) : ℝ :=
  ∑ j, 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * ((4 * (mixK j : ℝ) ^ 4 * x ^ 2 - 2 * (mixK j : ℝ) ^ 2) *
    Real.exp (-((mixK j : ℝ) ^ 2 * x ^ 2)))

lemma hasDerivAt_phiT (x : ℝ) : HasDerivAt phiT (dT x) x := by
  convert HasDerivAt.fun_sum (u := Finset.univ) fun j _ => (hasDerivAt_erf_mul (mixK j) x).const_mul (mixW j : ℝ)
    using 1
  · funext y
    simp [phiT]
  · simp only [dT]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring

lemma hasDerivAt_dT (x : ℝ) : HasDerivAt dT (dT1 x) x :=
  HasDerivAt.fun_sum fun j _ => (hasDerivAt_gauss (mixK j) x).const_mul _

lemma hasDerivAt_dT1 (x : ℝ) : HasDerivAt dT1 (dT2 x) x :=
  HasDerivAt.fun_sum fun j _ => (hasDerivAt_gauss' (mixK j) x).const_mul _

/-- A termwise bound |t_j| ≤ b_j bounds the sum Σ (2 w_j κ_j / √π) t_j. -/
lemma abs_mix_sum_le (t : Fin 3 → ℝ) (b : Fin 3 → ℝ) (ht : ∀ j, |t j| ≤ b j) :
    |∑ j, 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * t j| ≤
      ∑ j, 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * b j := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  have hc : 0 ≤ 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi := by
    have := mix_facts.1 j
    have := mix_facts.2.1 j
    positivity
  rw [abs_mul, abs_of_nonneg hc]
  exact mul_le_mul_of_nonneg_left (ht j) hc

/-- Σ (2 w_j κ_j / √π) c κ_j^r ≤ 2c/√π when Σ w_j κ_j^{r+1} < 1. -/
lemma mix_sum_le {r : ℕ} {c : ℝ} (hc : 0 ≤ c) (hr : ∑ j, (mixW j : ℝ) * mixK j ^ (r + 1) < 1) :
    ∑ j, 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * (c * mixK j ^ r) ≤ 2 * c / Real.sqrt Real.pi := by
  have he : ∑ j, 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * (c * mixK j ^ r) =
      2 * c / Real.sqrt Real.pi * ∑ j, (mixW j : ℝ) * mixK j ^ (r + 1) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [he]
  exact mul_le_of_le_one_right (by positivity) hr.le

lemma abs_dT1_le (x : ℝ) : |dT1 x| ≤ 5 / 4 := by
  refine (abs_mix_sum_le _ (fun j => 1 * mixK j ^ 1) fun j => ?_).trans ?_
  · have hk := (mix_facts.2.1 j).le.trans' (by norm_num : (0 : ℝ) ≤ 1 / 2)
    have h := abs_two_mul_exp_le (mixK j * x)
    rw [mul_pow] at h
    rw [abs_mul, abs_neg, abs_of_pos (Real.exp_pos _)]
    calc |2 * (mixK j : ℝ) ^ 2 * x| * Real.exp (-((mixK j : ℝ) ^ 2 * x ^ 2)) =
          mixK j * (|2 * (mixK j * x)| * Real.exp (-((mixK j : ℝ) ^ 2 * x ^ 2))) := by
          rw [show 2 * (mixK j : ℝ) ^ 2 * x = mixK j * (2 * (mixK j * x)) by ring, abs_mul, abs_of_nonneg hk]
          ring
      _ ≤ 1 * mixK j ^ 1 := by nlinarith
  · refine (mix_sum_le zero_le_one mix_facts.2.2.2.2.1).trans ?_
    rw [div_le_iff₀ (Real.sqrt_pos.mpr Real.pi_pos)]
    linarith [sqrt_pi_gt]

lemma abs_dT2_le (x : ℝ) : |dT2 x| ≤ 5 / 2 := by
  refine (abs_mix_sum_le _ (fun j => 2 * mixK j ^ 2) fun j => ?_).trans ?_
  · have h := abs_quad_exp_le (mixK j * x)
    rw [mul_pow] at h
    rw [abs_mul, abs_of_pos (Real.exp_pos _)]
    calc |4 * (mixK j : ℝ) ^ 4 * x ^ 2 - 2 * (mixK j : ℝ) ^ 2| * Real.exp (-((mixK j : ℝ) ^ 2 * x ^ 2)) =
          mixK j ^ 2 * (|4 * ((mixK j : ℝ) ^ 2 * x ^ 2) - 2| * Real.exp (-((mixK j : ℝ) ^ 2 * x ^ 2))) := by
          rw [show 4 * (mixK j : ℝ) ^ 4 * x ^ 2 - 2 * (mixK j : ℝ) ^ 2 =
            mixK j ^ 2 * (4 * ((mixK j : ℝ) ^ 2 * x ^ 2) - 2) by ring, abs_mul, abs_of_nonneg (sq_nonneg _)]
          ring
      _ ≤ 2 * mixK j ^ 2 := by nlinarith [sq_nonneg (mixK j : ℝ)]
  · refine (mix_sum_le zero_le_two mix_facts.2.2.2.2.2).trans ?_
    rw [div_le_iff₀ (Real.sqrt_pos.mpr Real.pi_pos)]
    linarith [sqrt_pi_gt]

/-! ### The uniform approximation (11) -/

/-- Within [0, 6], an error function with |g''| ≤ 5 and the node checks (12) is at most δ. -/
lemma le_tol_of_nodes {g g' g'' : ℝ → ℝ} (hg : ∀ t, HasDerivAt g (g' t) t) (hg' : ∀ t, HasDerivAt g' (g'' t) t)
    (hM : ∀ t, |g'' t| ≤ 5) (hn : ∀ j : ℕ, j ≤ 192 → |g ((j : ℝ) / 32)| < 3 / 8192) {x : ℝ} (hx0 : 0 ≤ x)
    (hx6 : x ≤ 6) : |g x| ≤ tol := by
  set j := ⌊32 * x⌋₊
  have hjl : (j : ℝ) ≤ 32 * x := Nat.floor_le (by linarith)
  have hju : 32 * x < j + 1 := Nat.lt_floor_add_one _
  by_cases h192 : 192 ≤ j
  · have hx : x = ((192 : ℕ) : ℝ) / 32 := by
      have : (192 : ℝ) ≤ j := by exact_mod_cast h192
      push_cast
      linarith
    rw [hx]
    exact (hn 192 le_rfl).le.trans (by norm_num [tol])
  · have hj1 : j + 1 ≤ 192 := by omega
    have h := abs_le_of_deriv2 (x := x) (a := (j : ℝ) / 32) (b := ((j + 1 : ℕ) : ℝ) / 32) hg hg' hM
      (hn j (by omega)).le (hn (j + 1) hj1).le ⟨by linarith, by push_cast; linarith⟩
    refine h.trans (le_of_eq ?_)
    push_cast
    norm_num [tol]
    ring

/-- |tanh − φ̃| ≤ δ on [0, 6]: (tanh − φ̃)″ = −2 tanh d − d̃′ is at most 2 + 5/4. -/
lemma tanh_near {x : ℝ} (h : NodeBounds) (hx0 : 0 ≤ x) (hx6 : x ≤ 6) : |Real.tanh x - phiT x| ≤ tol := by
  refine le_tol_of_nodes (g := fun x => Real.tanh x - phiT x) (g' := fun x => d x - dT x)
    (g'' := fun x => -2 * Real.tanh x * d x - dT1 x) (fun t => (hasDerivAt_tanh t).fun_sub (hasDerivAt_phiT t))
    (fun t => (hasDerivAt_d t).fun_sub (hasDerivAt_dT t)) (fun t => ?_) (fun j hj => (h j hj).1) hx0 hx6
  have ht := (Real.abs_tanh_lt_one t).le
  have hd := d_bounds t
  have h1 := abs_dT1_le t
  have h2 : |-2 * Real.tanh t * d t| ≤ 2 := by
    rw [abs_mul, abs_mul, abs_of_nonneg hd.1]
    norm_num
    nlinarith [abs_nonneg (Real.tanh t)]
  calc |-2 * Real.tanh t * d t - dT1 t| ≤ |-2 * Real.tanh t * d t| + |dT1 t| := abs_sub _ _
    _ ≤ 5 := by linarith

/-- |d − d̃| ≤ δ on [0, 6]: (d − d̃)″ = 4d − 6d² − d̃″ is at most 2 + 5/2. -/
lemma d_near {x : ℝ} (h : NodeBounds) (hx0 : 0 ≤ x) (hx6 : x ≤ 6) : |d x - dT x| ≤ tol := by
  refine le_tol_of_nodes (g := fun x => d x - dT x) (g' := fun x => -2 * Real.tanh x * d x - dT1 x)
    (g'' := fun x => -2 * d x * d x + -2 * Real.tanh x * (-2 * Real.tanh x * d x) - dT2 x)
    (fun t => (hasDerivAt_d t).fun_sub (hasDerivAt_dT t))
    (fun t => (((hasDerivAt_tanh t).const_mul (-2)).fun_mul (hasDerivAt_d t)).fun_sub (hasDerivAt_dT1 t))
    (fun t => ?_) (fun j hj => (h j hj).2) hx0 hx6
  have hd := d_bounds t
  have hdt : Real.tanh t ^ 2 = 1 - d t := by
    simp only [d]
    ring
  have h2 : |-2 * d t * d t + -2 * Real.tanh t * (-2 * Real.tanh t * d t)| ≤ 2 := by
    have he : -2 * d t * d t + -2 * Real.tanh t * (-2 * Real.tanh t * d t) = 4 * d t - 6 * d t ^ 2 := by
      linear_combination (4 * d t) * hdt
    rw [he, abs_le]
    constructor <;> nlinarith
  calc |-2 * d t * d t + -2 * Real.tanh t * (-2 * Real.tanh t * d t) - dT2 t| ≤
        |-2 * d t * d t + -2 * Real.tanh t * (-2 * Real.tanh t * d t)| + |dT2 t| := abs_sub _ _
    _ ≤ 5 := by linarith [abs_dT2_le t]

/-- 1 − tanh x ≤ 2 e^{−2x}. -/
lemma one_sub_tanh_le (x : ℝ) : 1 - Real.tanh x ≤ 2 * Real.exp (-(2 * x)) := by
  have hA := Real.exp_pos x
  have hB := Real.exp_pos (-x)
  have hAB : Real.exp x * Real.exp (-x) = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have h2 : Real.exp (-(2 * x)) = Real.exp (-x) ^ 2 := by
    rw [← Real.exp_nat_mul]
    ring_nf
  have he : 1 - Real.tanh x = 2 * Real.exp (-x) / (Real.exp x + Real.exp (-x)) := by
    rw [Real.tanh_eq]
    field_simp
    ring
  rw [he, h2, div_le_iff₀ (by positivity)]
  nlinarith [mul_pos hB (mul_pos hB hB)]

/-- e^{−9} ≤ 1/8000. -/
lemma exp_neg_nine_le : Real.exp (-9) ≤ 1 / 8000 := by
  have h9 : (8000 : ℝ) ≤ Real.exp 9 := by
    have e9 : Real.exp 9 = Real.exp 1 ^ 9 := by
      rw [← Real.exp_nat_mul]
      norm_num
    rw [e9]
    exact le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_d9.le 9)
  rw [Real.exp_neg, inv_eq_one_div]
  exact one_div_le_one_div_of_le (by norm_num) h9

/-- The tail x ≥ 6: |1 − φ̃(x)| ≤ e^{−9}/3 by Mills' bound, every κ_j x being at least 3. -/
lemma one_sub_phiT_le {x : ℝ} (hx : 6 ≤ x) : |1 - phiT x| ≤ Real.exp (-9) / 3 := by
  obtain ⟨hw, hk, hw1, -⟩ := mix_facts
  have he : 1 - phiT x = ∑ j, (mixW j : ℝ) * (1 - ScalarErf.erf ((mixK j : ℝ) * x)) := by
    simp only [phiT, mul_sub, mul_one, Finset.sum_sub_distrib, hw1]
  have hp : 1 ≤ Real.sqrt Real.pi := by linarith [sqrt_pi_gt]
  have hterm : ∀ j, |1 - (ScalarErf.erf ((mixK j : ℝ) * x) : ℝ)| ≤ Real.exp (-9) / 3 := fun j => by
    have h3 : 3 ≤ (mixK j : ℝ) * x := by nlinarith [hk j]
    obtain ⟨h0, h1⟩ := ErfBridge.one_sub_erf_bounds ((mixK j : ℝ) * x) (by linarith)
    have hE : Real.exp (-((mixK j : ℝ) * x) ^ 2) ≤ Real.exp (-9) := Real.exp_le_exp.mpr (by nlinarith)
    have hD : 3 ≤ Real.sqrt Real.pi * ((mixK j : ℝ) * x) := by nlinarith
    rw [abs_of_nonneg h0]
    exact h1.trans (div_le_div₀ (Real.exp_pos _).le hE (by norm_num) hD)
  rw [he]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun j _ => ?_).trans_eq
    (by rw [← Finset.sum_mul, hw1, one_mul] : ∑ j, (mixW j : ℝ) * (Real.exp (-9) / 3) = Real.exp (-9) / 3))
  rw [abs_mul, abs_of_pos (hw j)]
  exact mul_le_mul_of_nonneg_left (hterm j) (hw j).le

/-- The tail x ≥ 6: |d̃(x)| ≤ 2 e^{−9}. -/
lemma abs_dT_le {x : ℝ} (hx : 6 ≤ x) : |dT x| ≤ 2 * Real.exp (-9) := by
  obtain ⟨-, hk, -, hk1, -⟩ := mix_facts
  refine (abs_mix_sum_le _ (fun j => Real.exp (-9) * mixK j ^ 0) fun j => ?_).trans ?_
  · have h3 : 3 ≤ (mixK j : ℝ) * x := by nlinarith [hk j]
    rw [abs_of_pos (Real.exp_pos _), pow_zero, mul_one]
    exact Real.exp_le_exp.mpr (by nlinarith)
  · refine (mix_sum_le (Real.exp_pos _).le (by simpa using hk1)).trans ?_
    rw [div_le_iff₀ (Real.sqrt_pos.mpr Real.pi_pos)]
    nlinarith [sqrt_pi_gt, Real.exp_pos (-9)]

/-- (11) on the half-line x ≥ 0. -/
lemma approx_nonneg (h : NodeBounds) {x : ℝ} (hx : 0 ≤ x) : |Real.tanh x - phiT x| ≤ tol ∧ |d x - dT x| ≤ tol := by
  by_cases h6 : x ≤ 6
  · exact ⟨tanh_near h hx h6, d_near h hx h6⟩
  rw [not_le] at h6
  have ht := one_sub_tanh_le x
  have ht0 := Real.tanh_lt_one x
  have ht1 := (Real.abs_tanh_lt_one x).le
  have hd := d_bounds x
  have hdt : d x ≤ 2 * (1 - Real.tanh x) := by
    simp only [d]
    nlinarith [abs_le.mp ht1]
  have h12 : Real.exp (-(2 * x)) ≤ Real.exp (-9) := Real.exp_le_exp.mpr (by linarith)
  have h9 := exp_neg_nine_le
  have hp := abs_le.mp (one_sub_phiT_le h6.le)
  have hq := abs_le.mp (abs_dT_le h6.le)
  constructor <;> rw [abs_le] <;> constructor <;> norm_num [tol] <;> nlinarith

lemma phiT_neg (x : ℝ) : phiT (-x) = -phiT x := by
  simp only [phiT, mul_neg, ErfBridge.erf_neg, Finset.sum_neg_distrib]

lemma dT_neg (x : ℝ) : dT (-x) = dT x := by
  simp only [dT, neg_sq]

lemma d_neg (x : ℝ) : d (-x) = d x := by
  simp only [d, Real.tanh_neg, neg_sq]

/-- **The uniform approximation (11)**, from the node checks (12). -/
theorem approx_bound (h : NodeBounds) : ApproxBound := by
  intro x
  rcases le_total 0 x with hx | hx
  · exact approx_nonneg h hx
  · have hn := approx_nonneg h (neg_nonneg.mpr hx)
    rw [Real.tanh_neg, phiT_neg, d_neg, dT_neg, neg_sub_neg, abs_sub_comm] at hn
    exact hn

/-! ### The convolution formulas (13) -/

/-- E Φ(a + bZ) = Φ(a/√(1 + b²)): with Z′ an independent standard normal, it is P(Z′ − bZ ≤ a) and
    Z′ − bZ ~ N(0, 1 + b²). -/
lemma integral_normCdf_affine (a b : ℝ) :
    ∫ z, normCdf (a + b * z) ∂γ = normCdf (a / Real.sqrt (1 + b ^ 2)) := by
  set σ := Real.sqrt (1 + b ^ 2)
  have hσ : 0 < σ := Real.sqrt_pos.mpr (by positivity)
  let f : ℝ × ℝ → ℝ := fun p => -b * p.1 + p.2
  have hf : Measurable f := by fun_prop
  have hS : MeasurableSet (f ⁻¹' Iic a) := hf measurableSet_Iic
  have hslice : ∀ z, Prod.mk z ⁻¹' (f ⁻¹' Iic a) = Iic (a + b * z) := fun z => by
    ext w
    simp only [mem_preimage, mem_Iic, f]
    constructor <;> intro <;> linarith
  have hlaw : (γ.prod γ).map f = γ.map (σ * ·) := by
    have h1 : (γ.prod γ).map f = γ.map (-b * ·) ∗ γ := by
      have hp : (γ.map (-b * ·)).prod γ = (γ.prod γ).map (Prod.map (-b * ·) id) := by
        simpa using Measure.map_prod_map γ γ (f := (-b * ·)) (by fun_prop) measurable_id
      rw [Measure.conv, hp, Measure.map_map (by fun_prop) (by fun_prop)]
      rfl
    rw [h1, gaussianReal_map_const_mul, gaussianReal_map_const_mul, gaussianReal_conv_gaussianReal]
    congr 1
    · ring
    · ext
      simp [σ, Real.sq_sqrt (by positivity : (0 : ℝ) ≤ 1 + b ^ 2)]
      ring
  have hpre : (σ * ·) ⁻¹' Iic a = Iic (a / σ) := by
    ext w
    simp only [mem_preimage, mem_Iic, le_div_iff₀ hσ]
    rw [mul_comm]
  calc ∫ z, normCdf (a + b * z) ∂γ = ∫ z, (γ (Prod.mk z ⁻¹' (f ⁻¹' Iic a))).toReal ∂γ := by
        simp_rw [hslice, normCdf, cdf_eq_real, measureReal_def]
    _ = ((γ.prod γ) (f ⁻¹' Iic a)).toReal := by
        rw [Measure.prod_apply hS, integral_toReal (measurable_measure_prodMk_left hS).aemeasurable
          (ae_of_all _ fun _ => measure_lt_top _ _)]
    _ = (γ.map (σ * ·) (Iic a)).toReal := by rw [← hlaw, Measure.map_apply hf measurableSet_Iic]
    _ = normCdf (a / σ) := by
        rw [Measure.map_apply (by fun_prop) measurableSet_Iic, hpre, normCdf, cdf_eq_real, measureReal_def]

/-- E erf(k(μ + √v Z)) = erf(kμ/√(1 + 2k²v)), from erf = 2Φ(√2 ·) − 1. -/
lemma integral_erf_affine (k μ v : ℝ) (hv : 0 ≤ v) :
    ∫ z, (ScalarErf.erf (k * (μ + Real.sqrt v * z)) : ℝ) ∂γ =
      ScalarErf.erf (k * μ / Real.sqrt (1 + 2 * k ^ 2 * v)) := by
  have hint : Integrable (fun z => normCdf (Real.sqrt 2 * k * μ + Real.sqrt 2 * k * Real.sqrt v * z)) γ :=
    integrable_bounded (B := 1) (Gelu.continuous_normCdf.comp (by fun_prop)).aestronglyMeasurable fun z => by
      rw [abs_le]
      exact ⟨by linarith [Gelu.normCdf_nonneg (Real.sqrt 2 * k * μ + Real.sqrt 2 * k * Real.sqrt v * z)],
        Gelu.normCdf_le_one _⟩
  have hb : (Real.sqrt 2 * k * Real.sqrt v) ^ 2 = 2 * k ^ 2 * v := by
    rw [mul_pow, mul_pow, Real.sq_sqrt (by norm_num), Real.sq_sqrt hv]
  have he : ∀ z, (ScalarErf.erf (k * (μ + Real.sqrt v * z)) : ℝ) =
      2 * normCdf (Real.sqrt 2 * k * μ + Real.sqrt 2 * k * Real.sqrt v * z) - 1 := fun z => by
    rw [erf_real]
    ring_nf
  simp_rw [he]
  rw [integral_sub (hint.const_mul 2) (integrable_const 1), integral_const_mul, integral_normCdf_affine, hb,
    erf_real, integral_const, probReal_univ, one_smul]
  ring_nf

/-- E e^{−k²(μ + √v Z)²} = r^{−1/2} e^{−k²μ²/r}, r = 1 + 2k²v, by completing the square. -/
lemma integral_gauss_affine (k μ v : ℝ) (hv : 0 ≤ v) :
    ∫ z, Real.exp (-(k ^ 2 * (μ + Real.sqrt v * z) ^ 2)) ∂γ =
      Real.exp (-(k ^ 2 * μ ^ 2 / (1 + 2 * k ^ 2 * v))) / Real.sqrt (1 + 2 * k ^ 2 * v) := by
  set r := 1 + 2 * k ^ 2 * v
  set s := Real.sqrt v
  have hr0 : 0 < r := by positivity
  have hs : s ^ 2 = v := Real.sq_sqrt hv
  have hpt : ∀ z, gaussianPDFReal 0 1 z • Real.exp (-(k ^ 2 * (μ + s * z) ^ 2)) =
      (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-(k ^ 2 * μ ^ 2 / r)) *
        Real.exp (-(r / 2) * (z + 2 * k ^ 2 * μ * s / r) ^ 2) := fun z => by
    rw [gaussianPDFReal, smul_eq_mul, NNReal.coe_one, mul_one, mul_assoc, ← Real.exp_add, mul_assoc,
      ← Real.exp_add]
    congr 2
    field_simp
    linear_combination (4 * k ^ 4 * μ ^ 2 - 2 * k ^ 2 * z ^ 2 * r) * hs
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero]
  simp_rw [hpt]
  rw [integral_const_mul, integral_add_right_eq_self (fun z => Real.exp (-(r / 2) * z ^ 2)), integral_gaussian,
    show Real.pi / (r / 2) = 2 * Real.pi / r by field_simp, Real.sqrt_div (by positivity)]
  have h2 : 0 < Real.sqrt (2 * Real.pi) := Real.sqrt_pos.mpr (by positivity)
  field_simp

/-- **The convolution formulas (13)**: E φ̃(μ + √v Z) = M(μ, v) and E d̃(μ + √v Z) = G(μ, v). -/
theorem conv_identities : ConvIdentities := by
  intro μ v hv
  constructor
  · rw [show (fun z => phiT (μ + Real.sqrt v * z)) = fun z => ∑ j, (mixW j : ℝ) *
        ScalarErf.erf ((mixK j : ℝ) * (μ + Real.sqrt v * z)) from rfl,
      integral_finsetSum _ fun j _ => ?_]
    · refine Finset.sum_congr rfl fun j _ => ?_
      rw [integral_const_mul, integral_erf_affine _ _ _ hv, mixR]
    refine (integrable_bounded (B := 1) (Continuous.aestronglyMeasurable ?_) fun z => ?_).const_mul _
    · exact (continuous_const.mul (Gelu.continuous_normCdf.comp (by fun_prop))).sub continuous_const
    · have := Gelu.normCdf_nonneg (Real.sqrt 2 * ((mixK j : ℝ) * (μ + Real.sqrt v * z)))
      have := Gelu.normCdf_le_one (Real.sqrt 2 * ((mixK j : ℝ) * (μ + Real.sqrt v * z)))
      rw [erf_real, abs_le]
      constructor <;> linarith
  · rw [show (fun z => dT (μ + Real.sqrt v * z)) = fun z => ∑ j, 2 * (mixW j : ℝ) * mixK j /
        Real.sqrt Real.pi * Real.exp (-((mixK j : ℝ) ^ 2 * (μ + Real.sqrt v * z) ^ 2)) from rfl,
      integral_finsetSum _ fun j _ => ?_]
    · refine Finset.sum_congr rfl fun j _ => ?_
      rw [integral_const_mul, integral_gauss_affine _ _ _ hv, mixGj, mixR]
      ring
    refine (integrable_bounded (B := 1) (by fun_prop) fun z => ?_).const_mul _
    rw [abs_of_pos (Real.exp_pos _), Real.exp_le_one_iff, neg_nonpos]
    positivity

end TensorEngine.LearningRateTransfer.Instance.Window
