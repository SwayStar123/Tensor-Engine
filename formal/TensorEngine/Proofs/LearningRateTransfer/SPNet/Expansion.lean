/- One gradient displacement of the SP MLP at any width n ≥ 1 under size bounds `Bounds`: the output expansion
   `abs_out_disp_sub_le`, the bounds after the step `Bounds.disp`, and the kernel drift `abs_kernel_disp_sub_le`. -/
import TensorEngine.Proofs.DepthRay.OpNorm
import TensorEngine.Proofs.LearningRateTransfer.SPNet.Net
import TensorEngine.Proofs.LearningRateTransfer.SPNet.Regular

open Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.SPNet

variable {φ d : ℝ → ℝ}

open Programs

variable {n : ℕ}

/-! ### Sums of squares against square bounds -/

section Sums

variable {x y : Fin n → ℝ} {X Y : ℝ}

/-- Cauchy–Schwarz. -/
lemma abs_sum_mul_le (hX : 0 ≤ X) (hY : 0 ≤ Y) (hx : ∑ i, x i ^ 2 ≤ X ^ 2) (hy : ∑ i, y i ^ 2 ≤ Y ^ 2) :
    |∑ i, x i * y i| ≤ X * Y := by
  refine abs_le_of_sq_le_sq ((sum_mul_sq_le_sq_mul_sq _ x y).trans ?_) (mul_nonneg hX hY)
  rw [mul_pow]
  exact mul_le_mul hx hy (sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _)

/-- Minkowski. -/
lemma sum_add_sq_le (hX : 0 ≤ X) (hY : 0 ≤ Y) (hx : ∑ i, x i ^ 2 ≤ X ^ 2) (hy : ∑ i, y i ^ 2 ≤ Y ^ 2) :
    ∑ i, (x i + y i) ^ 2 ≤ (X + Y) ^ 2 := by
  have e : ∑ i, (x i + y i) ^ 2 = ∑ i, x i ^ 2 + 2 * ∑ i, x i * y i + ∑ i, y i ^ 2 := by
    rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [e]
  nlinarith [(abs_le.1 (abs_sum_mul_le hX hY hx hy)).2]

lemma sum_sq_le_of_abs_le {K : ℝ} (h : ∀ i, |x i| ≤ K * |y i|) (hy : ∑ i, y i ^ 2 ≤ Y ^ 2) :
    ∑ i, x i ^ 2 ≤ (K * Y) ^ 2 :=
  calc ∑ i, x i ^ 2 ≤ ∑ i, K ^ 2 * y i ^ 2 := sum_le_sum fun i _ => by
        rw [← sq_abs (x i), ← sq_abs (y i), ← mul_pow]
        exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2
    _ = K ^ 2 * ∑ i, y i ^ 2 := (mul_sum ..).symm
    _ ≤ (K * Y) ^ 2 := by rw [mul_pow]; exact mul_le_mul_of_nonneg_left hy (sq_nonneg K)

lemma sum_sq_le_of_abs_le_abs (h : ∀ i, |x i| ≤ |y i|) (hy : ∑ i, y i ^ 2 ≤ Y ^ 2) : ∑ i, x i ^ 2 ≤ Y ^ 2 := by
  simpa using sum_sq_le_of_abs_le (K := 1) (by simpa using h) hy

lemma sum_sq_le_of_abs_le_const {K : ℝ} (h : ∀ i, |x i| ≤ K) : ∑ i, x i ^ 2 ≤ (K * √n) ^ 2 :=
  calc ∑ i, x i ^ 2 ≤ ∑ _i : Fin n, K ^ 2 := sum_le_sum fun i _ => by
        rw [← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2
    _ = (K * √n) ^ 2 := by
        rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_pow, Real.sq_sqrt (Nat.cast_nonneg n),
          mul_comm]

lemma abs_le_of_sum_sq_le (hX : 0 ≤ X) (hx : ∑ i, x i ^ 2 ≤ X ^ 2) (i : Fin n) : |x i| ≤ X :=
  abs_le_of_sq_le_sq ((single_le_sum (fun j _ => sq_nonneg (x j)) (mem_univ i)).trans hx) hX

/-- |‖x‖² − ‖y‖²| ≤ ‖x − y‖ ‖x + y‖. -/
lemma abs_sum_sq_sub_le (hX : 0 ≤ X) (hY : 0 ≤ Y) (hx : ∑ i, (x i - y i) ^ 2 ≤ X ^ 2)
    (hy : ∑ i, (x i + y i) ^ 2 ≤ Y ^ 2) : |∑ i, x i ^ 2 - ∑ i, y i ^ 2| ≤ X * Y := by
  have e : ∑ i, x i ^ 2 - ∑ i, y i ^ 2 = ∑ i, (x i - y i) * (x i + y i) := by
    rw [← sum_sub_distrib]
    exact sum_congr rfl fun _ _ => by ring
  rw [e]
  exact abs_sum_mul_le hX hY hx hy

lemma sum_sq_mulVec_le {A : Fin n → Fin n → ℝ} {α : ℝ} (hA : Stab.OpNormLe A α) (hx : ∑ j, x j ^ 2 ≤ X ^ 2) :
    ∑ i, (∑ j, A i j * x j) ^ 2 ≤ (α * X) ^ 2 :=
  (hA x).trans (by rw [mul_pow]; exact mul_le_mul_of_nonneg_left hx (sq_nonneg α))

/-- Minkowski in ℓ⁴, with weight c. -/
lemma sum_add_four_le {c : ℝ} (hc : 0 ≤ c) (hX : 0 ≤ X) (hY : 0 ≤ Y) (hx : c * ∑ i, x i ^ 4 ≤ X ^ 4)
    (hy : c * ∑ i, y i ^ 4 ≤ Y ^ 4) : c * ∑ i, (x i + y i) ^ 4 ≤ (X + Y) ^ 4 := by
  have root {s : ℝ} (hs : 0 ≤ s) : (s ^ (1 / 4 : ℝ)) ^ 4 = s := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hs]
    norm_num
  have key (z : Fin n → ℝ) : ∑ i, |c ^ (1 / 4 : ℝ) * z i| ^ (4 : ℝ) = c * ∑ i, z i ^ 4 := by
    rw [mul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [show |c ^ (1 / 4 : ℝ) * z i| ^ (4 : ℝ) = |c ^ (1 / 4 : ℝ) * z i| ^ 4 by
        exact_mod_cast Real.rpow_natCast _ 4, Even.pow_abs (by decide), mul_pow, root hc]
  have le_of_root {s T : ℝ} (hs : 0 ≤ s) (hT : 0 ≤ T) (h : s ≤ T ^ 4) : s ^ (1 / 4 : ℝ) ≤ T :=
    le_of_pow_le_pow_left₀ (n := 4) (by norm_num) hT (by rwa [root hs])
  have hm := Real.Lp_add_le univ (fun i => c ^ (1 / 4 : ℝ) * x i) (fun i => c ^ (1 / 4 : ℝ) * y i)
    (by norm_num : (1 : ℝ) ≤ 4)
  simp only [← mul_add, key] at hm
  have nn (z : Fin n → ℝ) : 0 ≤ c * ∑ i, z i ^ 4 := mul_nonneg hc (sum_nonneg fun _ _ => by positivity)
  rw [← root (nn fun i => x i + y i)]
  exact pow_le_pow_left₀ (by positivity)
    (hm.trans (add_le_add (le_of_root (nn x) hX hx) (le_of_root (nn y) hY hy))) 4

end Sums

/-! ### Size bounds and the backward quantities -/

/-- ‖A‖_op ≤ α, ‖v‖ ≤ ν, n Σ v⁴ ≤ μ⁴. -/
structure Bounds (θ : Par n) (α ν μ : ℝ) : Prop where
  α_nonneg : 0 ≤ α
  ν_nonneg : 0 ≤ ν
  μ_nonneg : 0 ≤ μ
  opNorm : Stab.OpNormLe θ.A α
  v_sq : ∑ i, θ.v i ^ 2 ≤ ν ^ 2
  v_four : (n : ℝ) * ∑ i, θ.v i ^ 4 ≤ μ ^ 4

variable {θ : Par n} {α ν μ t s : ℝ}

lemma s_nonneg (ht : n * |t| ≤ s) : 0 ≤ s := (by positivity : (0 : ℝ) ≤ n * |t|).trans ht

lemma Bounds.mono {α' ν' μ' : ℝ} (hb : Bounds θ α ν μ) (hα : α ≤ α') (hν : ν ≤ ν') (hμ : μ ≤ μ') :
    Bounds θ α' ν' μ' where
  α_nonneg := hb.α_nonneg.trans hα
  ν_nonneg := hb.ν_nonneg.trans hν
  μ_nonneg := hb.μ_nonneg.trans hμ
  opNorm := DepthRay.opNormLe_mono hb.opNorm hb.α_nonneg hα
  v_sq := hb.v_sq.trans (pow_le_pow_left₀ hb.ν_nonneg hν 2)
  v_four := hb.v_four.trans (pow_le_pow_left₀ hb.μ_nonneg hμ 4)

lemma Bounds.δ_nonneg (hb : Bounds θ α ν μ) : 0 ≤ α ^ 2 * ν + n * ν :=
  add_nonneg (mul_nonneg (sq_nonneg α) hb.ν_nonneg) (mul_nonneg (Nat.cast_nonneg n) hb.ν_nonneg)

lemma sum_act_sq_le_sqrt (hφ : Regular φ d) (x : Fin n → ℝ) : ∑ i, φ (x i) ^ 2 ≤ √(n : ℝ) ^ 2 :=
  (hφ.sum_act_sq_le x).trans_eq (Real.sq_sqrt (Nat.cast_nonneg n)).symm

lemma abs_bpre_le (hφ : Regular φ d) (θ : Par n) (i : Fin n) : |bpre φ d θ i| ≤ |θ.v i| := by
  rw [bpre, abs_mul]
  exact mul_le_of_le_one_right (abs_nonneg _) (hφ.abs_d_le_one _)

lemma sum_bpre_sq_le (hφ : Regular φ d) (θ : Par n) (hv : ∑ i, θ.v i ^ 2 ≤ ν ^ 2) : ∑ i, bpre φ d θ i ^ 2 ≤ ν ^ 2 :=
  sum_sq_le_of_abs_le_abs (abs_bpre_le hφ θ) hv

/-- Aᵀ p, so that b = d(u) ⊙ Aᵀ p. -/
def adjp (φ d : ℝ → ℝ) (θ : Par n) (j : Fin n) : ℝ := ∑ i, θ.A i j * bpre φ d θ i

lemma sum_adjp_sq_le (hφ : Regular φ d) (θ : Par n) (hA : Stab.OpNormLe θ.A α) (hv : ∑ i, θ.v i ^ 2 ≤ ν ^ 2) :
    ∑ j, adjp φ d θ j ^ 2 ≤ (α * ν) ^ 2 :=
  sum_sq_mulVec_le (Stab.opNormLe_transpose hA) (sum_bpre_sq_le hφ θ hv)

theorem bin_sq_le (hφ : Regular φ d) (θ : Par n) {α ν : ℝ} (hA : Stab.OpNormLe θ.A α) (hv : ∑ i, θ.v i ^ 2 ≤ ν ^ 2) :
    ∑ j, bin φ d θ j ^ 2 ≤ α ^ 2 * ν ^ 2 := by
  have hb : ∀ j, |bin φ d θ j| ≤ |adjp φ d θ j| := fun j => by
    rw [bin, abs_mul]
    exact mul_le_of_le_one_left (abs_nonneg _) (hφ.abs_d_le_one _)
  exact (sum_sq_le_of_abs_le_abs hb (sum_adjp_sq_le hφ θ hA hv)).trans_eq (mul_pow ..)

lemma Bounds.sum_bin_sq_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) : ∑ j, bin φ d θ j ^ 2 ≤ (α * ν) ^ 2 :=
  (bin_sq_le hφ θ hb.opNorm hb.v_sq).trans_eq (mul_pow ..).symm

/-! ### The displacement -/

lemma feat_disp (t : ℝ) (θ : Par n) (j : Fin n) : feat φ (disp φ d t θ) j = φ (θ.u j - t * bin φ d θ j) := rfl

lemma pre_disp (t : ℝ) (θ : Par n) (i : Fin n) :
    pre φ (disp φ d t θ) i = ∑ j, (θ.A i j - t * bpre φ d θ i * feat φ θ j) * feat φ (disp φ d t θ) j := rfl

/-- a' − a. -/
def dfeat (φ d : ℝ → ℝ) (t : ℝ) (θ : Par n) (j : Fin n) : ℝ := feat φ (disp φ d t θ) j - feat φ θ j

/-- δ = h' − h. -/
def dpre (φ d : ℝ → ℝ) (t : ℝ) (θ : Par n) (i : Fin n) : ℝ := pre φ (disp φ d t θ) i - pre φ θ i

lemma abs_dfeat_le (hφ : Regular φ d) (t : ℝ) (θ : Par n) (j : Fin n) : |dfeat φ d t θ j| ≤ |t| * |bin φ d θ j| := by
  rw [dfeat, feat_disp, feat, ← abs_mul]
  simpa using hφ.abs_sub_le (θ.u j - t * bin φ d θ j) (θ.u j)

lemma sum_dfeat_sq_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (t : ℝ) : ∑ j, dfeat φ d t θ j ^ 2 ≤ (|t| * (α * ν)) ^ 2 :=
  sum_sq_le_of_abs_le (abs_dfeat_le hφ t θ) (hb.sum_bin_sq_le hφ)

lemma abs_feat_dot_le (hφ : Regular φ d) (t : ℝ) (θ : Par n) : |∑ j, feat φ θ j * feat φ (disp φ d t θ) j| ≤ n :=
  calc |∑ j, feat φ θ j * feat φ (disp φ d t θ) j| ≤ ∑ j, |feat φ θ j * feat φ (disp φ d t θ) j| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j : Fin n, (1 : ℝ) := sum_le_sum fun j _ => by
        rw [abs_mul]
        exact (mul_le_mul (hφ.abs_le_one _) (hφ.abs_le_one _) (abs_nonneg _)
          zero_le_one).trans_eq (one_mul 1)
    _ = n := by simp

lemma dpre_eq (t : ℝ) (θ : Par n) (i : Fin n) :
    dpre φ d t θ i = ∑ j, θ.A i j * dfeat φ d t θ j + -(t * bpre φ d θ i * ∑ j, feat φ θ j * feat φ (disp φ d t θ) j) := by
  rw [dpre, pre_disp, pre, mul_sum, ← sum_sub_distrib, ← sum_neg_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun j _ => by rw [dfeat]; ring

lemma abs_dpre_tail_le (hφ : Regular φ d) (t : ℝ) (θ : Par n) (i : Fin n) :
    |-(t * bpre φ d θ i * ∑ j, feat φ θ j * feat φ (disp φ d t θ) j)| ≤ |t| * n * |θ.v i| := by
  rw [abs_neg, abs_mul, abs_mul, mul_right_comm]
  exact mul_le_mul (mul_le_mul_of_nonneg_left (abs_feat_dot_le hφ t θ) (abs_nonneg t))
    (abs_bpre_le hφ θ i) (abs_nonneg _) (by positivity)

lemma sum_dpre_sq_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (t : ℝ) :
    ∑ i, dpre φ d t θ i ^ 2 ≤ (|t| * (α ^ 2 * ν + n * ν)) ^ 2 := by
  have he := sum_sq_mulVec_le hb.opNorm (sum_dfeat_sq_le hφ hb t)
  have hf := sum_sq_le_of_abs_le (abs_dpre_tail_le hφ t θ) hb.v_sq
  have hα := hb.α_nonneg
  have hν := hb.ν_nonneg
  have := sum_add_sq_le (by positivity) (by positivity) he hf
  simp_rw [dpre_eq]
  exact this.trans_eq (by ring)

lemma sum_dact_sq_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (t : ℝ) :
    ∑ i, (φ (pre φ (disp φ d t θ) i) - φ (pre φ θ i)) ^ 2 ≤ (|t| * (α ^ 2 * ν + n * ν)) ^ 2 :=
  sum_sq_le_of_abs_le_abs (fun _ => hφ.abs_sub_le _ _) (sum_dpre_sq_le hφ hb t)

/-! ### The one-step expansion -/

/-- −t ⟨φ h, φ h' − φ h⟩. -/
def err1 (φ d : ℝ → ℝ) (t : ℝ) (θ : Par n) : ℝ :=
  -t * ∑ i, φ (pre φ θ i) * (φ (pre φ (disp φ d t θ) i) - φ (pre φ θ i))

/-- The second-order remainder of φ at the hidden pre-activations. -/
def err2 (φ d : ℝ → ℝ) (t : ℝ) (θ : Par n) : ℝ :=
  ∑ i, θ.v i * (φ (pre φ (disp φ d t θ) i) - φ (pre φ θ i) - d (pre φ θ i) * dpre φ d t θ i)

/-- The second-order remainder of φ at the inputs, weighted by Aᵀ p. -/
def err3 (φ d : ℝ → ℝ) (t : ℝ) (θ : Par n) : ℝ := ∑ j, adjp φ d θ j * (dfeat φ d t θ j + t * d (θ.u j) * bin φ d θ j)

/-- −t ⟨a, a' − a⟩ ‖p‖². -/
def err4 (φ d : ℝ → ℝ) (t : ℝ) (θ : Par n) : ℝ := -t * (∑ j, feat φ θ j * dfeat φ d t θ j) * ∑ i, bpre φ d θ i ^ 2

theorem out_disp_eq (t : ℝ) (θ : Par n) :
    out φ (disp φ d t θ) - out φ θ + t * kernel φ d θ = err1 φ d t θ + err2 φ d t θ + err3 φ d t θ + err4 φ d t θ := by
  have hout : out φ (disp φ d t θ) = ∑ i, θ.v i * φ (pre φ (disp φ d t θ) i)
      - t * ∑ i, φ (pre φ θ i) * φ (pre φ (disp φ d t θ) i) := by
    rw [out, mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by simp only [disp]; ring
  have h1 : err1 φ d t θ = -t * (∑ i, φ (pre φ θ i) * φ (pre φ (disp φ d t θ) i)
      - ∑ i, φ (pre φ θ i) ^ 2) := by
    rw [err1, ← sum_sub_distrib]
    exact congrArg _ (sum_congr rfl fun i _ => by ring)
  have h2 : err2 φ d t θ = ∑ i, θ.v i * φ (pre φ (disp φ d t θ) i) - ∑ i, θ.v i * φ (pre φ θ i)
      - ∑ i, bpre φ d θ i * dpre φ d t θ i := by
    rw [err2, ← sum_sub_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by rw [bpre]; ring
  have hA : ∑ i, bpre φ d θ i * ∑ j, θ.A i j * dfeat φ d t θ j = ∑ j, adjp φ d θ j * dfeat φ d t θ j := by
    simp only [adjp, mul_sum, sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  have hpδ : ∑ i, bpre φ d θ i * dpre φ d t θ i = ∑ j, adjp φ d θ j * dfeat φ d t θ j
      - t * (∑ j, feat φ θ j * feat φ (disp φ d t θ) j) * ∑ i, bpre φ d θ i ^ 2 := by
    rw [← hA, mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by rw [dpre_eq]; ring
  have h3 : err3 φ d t θ = ∑ j, adjp φ d θ j * dfeat φ d t θ j + t * ∑ j, bin φ d θ j ^ 2 := by
    rw [err3, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun j _ => by simp only [bin, adjp]; ring
  have h4 : err4 φ d t θ = -t * (∑ j, feat φ θ j * feat φ (disp φ d t θ) j - ∑ j, feat φ θ j ^ 2) * ∑ i, bpre φ d θ i ^ 2 := by
    rw [err4, ← sum_sub_distrib]
    exact congrArg (· * _) (congrArg _ (sum_congr rfl fun j _ => by rw [dfeat]; ring))
  rw [hout, h1, h2, hpδ, h3, h4, out, kernel]
  ring

lemma abs_err1_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (t : ℝ) :
    |err1 φ d t θ| ≤ |t| * (√n * (|t| * (α ^ 2 * ν + n * ν))) := by
  rw [err1, abs_mul, abs_neg]
  exact mul_le_mul_of_nonneg_left (abs_sum_mul_le (Real.sqrt_nonneg _) (mul_nonneg (abs_nonneg t) hb.δ_nonneg)
    (sum_act_sq_le_sqrt hφ _) (sum_dact_sq_le hφ hb t)) (abs_nonneg t)

lemma Bounds.sum_sq_sq_le (hb : Bounds θ α ν μ) (hn : 0 < n) : ∑ i, (θ.v i ^ 2) ^ 2 ≤ (μ ^ 2 / √n) ^ 2 := by
  rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg _), le_div_iff₀ (by exact_mod_cast hn), mul_comm, ← pow_mul]
  exact hb.v_four.trans_eq' (congrArg _ (sum_congr rfl fun _ _ => by ring))

lemma sum_abs_mul_sq_le (hb : Bounds θ α ν μ) (hn : 0 < n) : ∑ i, |θ.v i| * θ.v i ^ 2 ≤ ν * (μ ^ 2 / √n) :=
  (le_abs_self _).trans (abs_sum_mul_le hb.ν_nonneg (div_nonneg (sq_nonneg μ) (Real.sqrt_nonneg _))
    (by simpa only [sq_abs] using hb.v_sq) (hb.sum_sq_sq_le hn))

lemma abs_err2_term_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (t : ℝ) (i : Fin n) :
    |θ.v i * (φ (pre φ (disp φ d t θ) i) - φ (pre φ θ i) - d (pre φ θ i) * dpre φ d t θ i)|
      ≤ 5 * ν * (∑ j, θ.A i j * dfeat φ d t θ j) ^ 2 + 5 / 4 * (|t| * n) ^ 2 * (|θ.v i| * θ.v i ^ 2) := by
  have hT : |φ (pre φ (disp φ d t θ) i) - φ (pre φ θ i) - d (pre φ θ i) * dpre φ d t θ i| ≤ dpre φ d t θ i ^ 2 := by
    have h := hφ.abs_add_sub_le (pre φ θ i) (dpre φ d t θ i)
    rwa [show pre φ θ i + dpre φ d t θ i = pre φ (disp φ d t θ) i by rw [dpre]; ring] at h
  have hf : (-(t * bpre φ d θ i * ∑ j, feat φ θ j * feat φ (disp φ d t θ) j)) ^ 2 ≤ (|t| * n) ^ 2 * θ.v i ^ 2 := by
    rw [← sq_abs, ← sq_abs (θ.v i), ← mul_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (abs_dpre_tail_le hφ t θ i) 2
  have hδ : dpre φ d t θ i ^ 2 ≤ 5 * (∑ j, θ.A i j * dfeat φ d t θ j) ^ 2 + 5 / 4 * ((|t| * n) ^ 2 * θ.v i ^ 2) := by
    rw [dpre_eq]
    nlinarith [sq_nonneg (2 * (∑ j, θ.A i j * dfeat φ d t θ j) - -(t * bpre φ d θ i * ∑ j, feat φ θ j * feat φ (disp φ d t θ) j) / 2)]
  have hv := abs_le_of_sum_sq_le hb.ν_nonneg hb.v_sq i
  rw [abs_mul]
  calc |θ.v i| * |φ (pre φ (disp φ d t θ) i) - φ (pre φ θ i) - d (pre φ θ i) * dpre φ d t θ i|
      ≤ |θ.v i| * (5 * (∑ j, θ.A i j * dfeat φ d t θ j) ^ 2 + 5 / 4 * ((|t| * n) ^ 2 * θ.v i ^ 2)) :=
        mul_le_mul_of_nonneg_left (hT.trans hδ) (abs_nonneg _)
    _ ≤ _ := by nlinarith [mul_le_mul_of_nonneg_right hv (sq_nonneg (∑ j, θ.A i j * dfeat φ d t θ j))]

lemma abs_err2_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (hn : 0 < n) (t : ℝ) :
    |err2 φ d t θ| ≤ 5 * ν * (α * (|t| * (α * ν))) ^ 2 + 5 / 4 * (|t| * n) ^ 2 * (ν * (μ ^ 2 / √n)) := by
  have he := sum_sq_mulVec_le hb.opNorm (sum_dfeat_sq_le hφ hb t)
  calc |err2 φ d t θ| ≤ ∑ i, (5 * ν * (∑ j, θ.A i j * dfeat φ d t θ j) ^ 2
        + 5 / 4 * (|t| * n) ^ 2 * (|θ.v i| * θ.v i ^ 2)) :=
        (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => abs_err2_term_le hφ hb t i)
    _ = 5 * ν * ∑ i, (∑ j, θ.A i j * dfeat φ d t θ j) ^ 2 + 5 / 4 * (|t| * n) ^ 2 * ∑ i, |θ.v i| * θ.v i ^ 2 := by
        rw [sum_add_distrib, ← mul_sum, ← mul_sum]
    _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_left he (mul_nonneg (by norm_num) hb.ν_nonneg))
        (mul_le_mul_of_nonneg_left (sum_abs_mul_sq_le hb hn) (by positivity))

lemma abs_err3_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (t : ℝ) : |err3 φ d t θ| ≤ α * ν * (|t| * (α * ν)) ^ 2 := by
  have hαν := mul_nonneg hb.α_nonneg hb.ν_nonneg
  have hc := abs_le_of_sum_sq_le hαν (sum_adjp_sq_le hφ θ hb.opNorm hb.v_sq)
  have hb2 : ∑ j, (t * bin φ d θ j) ^ 2 ≤ (|t| * (α * ν)) ^ 2 :=
    sum_sq_le_of_abs_le (fun j => (abs_mul _ _).le) (hb.sum_bin_sq_le hφ)
  have hT : ∀ j, |dfeat φ d t θ j + t * d (θ.u j) * bin φ d θ j| ≤ (t * bin φ d θ j) ^ 2 := fun j => by
    have h := hφ.abs_add_sub_le (θ.u j) (-(t * bin φ d θ j))
    rw [neg_sq] at h
    convert h using 2
    rw [dfeat, feat_disp, feat, ← sub_eq_add_neg]
    ring
  calc |err3 φ d t θ| ≤ ∑ j, α * ν * (t * bin φ d θ j) ^ 2 :=
        (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => by
          rw [abs_mul]
          exact mul_le_mul (hc j) (hT j) (abs_nonneg _) hαν)
    _ = α * ν * ∑ j, (t * bin φ d θ j) ^ 2 := (mul_sum ..).symm
    _ ≤ _ := mul_le_mul_of_nonneg_left hb2 hαν

lemma abs_err4_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (t : ℝ) : |err4 φ d t θ| ≤ |t| * (√n * (|t| * (α * ν))) * ν ^ 2 := by
  have hY := mul_nonneg (abs_nonneg t) (mul_nonneg hb.α_nonneg hb.ν_nonneg)
  have hS := abs_sum_mul_le (x := feat φ θ) (Real.sqrt_nonneg _) hY (sum_act_sq_le_sqrt hφ θ.u) (sum_dfeat_sq_le hφ hb t)
  rw [err4, abs_mul, abs_mul, abs_neg, abs_of_nonneg (sum_nonneg fun i _ => sq_nonneg (bpre φ d θ i))]
  exact mul_le_mul (mul_le_mul_of_nonneg_left hS (abs_nonneg t)) (sum_bpre_sq_le hφ θ hb.v_sq)
    (sum_nonneg fun _ _ => sq_nonneg _) (mul_nonneg (abs_nonneg t) (mul_nonneg (Real.sqrt_nonneg _) hY))

/-- Leading coefficient of the expansion bound, per s²/√n. -/
def expLead (ν μ : ℝ) : ℝ := ν + 5 / 4 * ν * μ ^ 2

/-- Coefficient of the expansion bound per s²/n^(3/2). -/
def expP2 (α ν : ℝ) : ℝ := α ^ 2 * ν + α * ν ^ 3

/-- Coefficient of the expansion bound per s²/n². -/
def expP3 (α ν : ℝ) : ℝ := 5 * α ^ 4 * ν ^ 3 + α ^ 3 * ν ^ 3

lemma one_le_sqrt_of_pos (hn : 0 < n) : 1 ≤ √(n : ℝ) := Real.one_le_sqrt.2 (by exact_mod_cast hn)

/-- **One-step expansion.** -/
theorem abs_out_disp_sub_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (hn : 0 < n) (ht : n * |t| ≤ s) :
    |out φ (disp φ d t θ) - out φ θ + t * kernel φ d θ| ≤ s ^ 2 * (expLead ν μ + (expP2 α ν + expP3 α ν / √n) / n) / √n := by
  have hα := hb.α_nonneg
  have hν := hb.ν_nonneg
  have hμ := hb.μ_nonneg
  have hr := zero_lt_one.trans_le (one_le_sqrt_of_pos hn)
  have hn2 : (n : ℝ) = √n ^ 2 := (Real.sq_sqrt (Nat.cast_nonneg n)).symm
  set r := √(n : ℝ)
  set a := |t|
  have ha : 0 ≤ a := abs_nonneg t
  have hsum : |err1 φ d t θ + err2 φ d t θ + err3 φ d t θ + err4 φ d t θ| ≤ a * (r * (a * (α ^ 2 * ν + n * ν)))
      + (5 * ν * (α * (a * (α * ν))) ^ 2 + 5 / 4 * (a * n) ^ 2 * (ν * (μ ^ 2 / r)))
      + α * ν * (a * (α * ν)) ^ 2 + a * (r * (a * (α * ν))) * ν ^ 2 :=
    (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans
      (add_le_add (abs_err1_le hφ hb t) (abs_err2_le hφ hb hn t))) (abs_err3_le hφ hb t))) (abs_err4_le hφ hb t))
  rw [out_disp_eq]
  refine hsum.trans ?_
  rw [hn2] at ht ⊢
  have hP : 0 ≤ expLead ν μ + (expP2 α ν + expP3 α ν / r) / r ^ 2 := by
    unfold expLead expP2 expP3
    positivity
  have e : a * (r * (a * (α ^ 2 * ν + r ^ 2 * ν))) + (5 * ν * (α * (a * (α * ν))) ^ 2
      + 5 / 4 * (a * r ^ 2) ^ 2 * (ν * (μ ^ 2 / r))) + α * ν * (a * (α * ν)) ^ 2 + a * (r * (a * (α * ν))) * ν ^ 2
      = (r ^ 2 * a) ^ 2 * (expLead ν μ + (expP2 α ν + expP3 α ν / r) / r ^ 2) / r := by
    unfold expLead expP2 expP3
    field_simp
    ring
  rw [e]
  exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by positivity) ht 2) hP) hr.le

/-! ### Invariants after the displacement -/

lemma abs_mul_sqrt_le (hn : 0 < n) (ht : n * |t| ≤ s) : |t| * √n ≤ s / √n := by
  rw [le_div_iff₀ (Real.sqrt_pos.2 (by exact_mod_cast hn)), mul_assoc, Real.mul_self_sqrt (Nat.cast_nonneg _),
    mul_comm]
  exact ht

lemma opNormLe_disp (hφ : Regular φ d) (hb : Bounds θ α ν μ) (hn : 0 < n) (ht : n * |t| ≤ s) :
    Stab.OpNormLe (disp φ d t θ).A (α + s * ν / √n) := by
  intro x
  have hα := hb.α_nonneg
  have hν := hb.ν_nonneg
  set X := √(∑ j, x j ^ 2)
  have hX : ∑ j, x j ^ 2 = X ^ 2 := (Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)).symm
  have hX0 : 0 ≤ X := Real.sqrt_nonneg _
  have hdot := abs_sum_mul_le (x := feat φ θ) (Real.sqrt_nonneg _) hX0 (sum_act_sq_le_sqrt hφ θ.u) hX.le
  have hf : ∑ i, (-(t * ∑ j, feat φ θ j * x j) * bpre φ d θ i) ^ 2 ≤ (|t| * (√n * X) * ν) ^ 2 :=
    sum_sq_le_of_abs_le (fun i => by
      rw [abs_mul, abs_neg, abs_mul]
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hdot (abs_nonneg t)) (abs_nonneg _))
      (sum_bpre_sq_le hφ θ hb.v_sq)
  have hrow : ∀ i, ∑ j, (disp φ d t θ).A i j * x j
      = ∑ j, θ.A i j * x j + -(t * ∑ j, feat φ θ j * x j) * bpre φ d θ i := fun i => by
    rw [neg_mul, mul_sum, sum_mul, ← sum_neg_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun j _ => by simp only [disp]; ring
  rw [sum_congr rfl fun i _ => by rw [hrow i], hX, ← mul_pow]
  refine (sum_add_sq_le (by positivity) (by positivity) (sum_sq_mulVec_le hb.opNorm hX.le) hf).trans
    (pow_le_pow_left₀ (by positivity) ?_ 2)
  have h := mul_le_mul_of_nonneg_right (abs_mul_sqrt_le hn ht) (mul_nonneg hν hX0)
  calc α * X + |t| * (√n * X) * ν = α * X + |t| * √n * (ν * X) := by ring
    _ ≤ α * X + s / √n * (ν * X) := by linarith
    _ = (α + s * ν / √n) * X := by ring

lemma sum_sq_disp_v_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (hn : 0 < n) (ht : n * |t| ≤ s) :
    ∑ i, (disp φ d t θ).v i ^ 2 ≤ (ν + s / √n) ^ 2 := by
  have hz : ∑ i, (-t * φ (pre φ θ i)) ^ 2 ≤ (|t| * √n) ^ 2 :=
    sum_sq_le_of_abs_le_const fun i => by
      rw [abs_mul, abs_neg]
      exact mul_le_of_le_one_right (abs_nonneg t) (hφ.abs_le_one _)
  calc ∑ i, (disp φ d t θ).v i ^ 2 = ∑ i, (θ.v i + -t * φ (pre φ θ i)) ^ 2 :=
        sum_congr rfl fun i _ => by simp only [disp]; ring
    _ ≤ (ν + |t| * √n) ^ 2 := sum_add_sq_le hb.ν_nonneg (by positivity) hb.v_sq hz
    _ ≤ (ν + s / √n) ^ 2 :=
        pow_le_pow_left₀ (add_nonneg hb.ν_nonneg (by positivity)) (add_le_add le_rfl (abs_mul_sqrt_le hn ht)) 2

lemma sum_four_disp_v_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (hn : 0 < n) (ht : n * |t| ≤ s) :
    (n : ℝ) * ∑ i, (disp φ d t θ).v i ^ 4 ≤ (μ + s / √n) ^ 4 := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have h0 := s_nonneg ht
  have hn4 : √(n : ℝ) ^ 4 = (n : ℝ) ^ 2 := by
    rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, Real.sq_sqrt (Nat.cast_nonneg n)]
  have hterm : ∀ i, (-(t * φ (pre φ θ i))) ^ 4 ≤ |t| ^ 4 := fun i => by
    rw [← Even.pow_abs (by decide : Even 4), abs_neg, abs_mul]
    exact pow_le_pow_left₀ (by positivity) (mul_le_of_le_one_right (abs_nonneg t) (hφ.abs_le_one _)) 4
  have hy : (n : ℝ) * ∑ i, (-(t * φ (pre φ θ i))) ^ 4 ≤ (s / √n) ^ 4 :=
    calc (n : ℝ) * ∑ i, (-(t * φ (pre φ θ i))) ^ 4 ≤ n * (n * |t| ^ 4) := by
          gcongr
          exact (sum_le_sum fun i _ => hterm i).trans_eq (by simp)
      _ = (n * |t|) ^ 4 / √n ^ 4 := by
          rw [hn4]
          field_simp
      _ ≤ (s / √n) ^ 4 := by
          rw [div_pow]
          gcongr
  have e : ∑ i, (disp φ d t θ).v i ^ 4 = ∑ i, (θ.v i + -(t * φ (pre φ θ i))) ^ 4 :=
    sum_congr rfl fun i _ => by simp only [disp]; ring
  rw [e]
  exact sum_add_four_le hn0.le hb.μ_nonneg (by positivity) hb.v_four hy

/-- The size bounds after one displacement. -/
theorem Bounds.disp (hφ : Regular φ d) (hb : Bounds θ α ν μ) (hn : 0 < n) (ht : n * |t| ≤ s) :
    Bounds (disp φ d t θ) (α + s * ν / √n) (ν + s / √n) (μ + s / √n) where
  α_nonneg := by have := s_nonneg ht; have := hb.α_nonneg; have := hb.ν_nonneg; positivity
  ν_nonneg := by have := s_nonneg ht; have := hb.ν_nonneg; positivity
  μ_nonneg := by have := s_nonneg ht; have := hb.μ_nonneg; positivity
  opNorm := opNormLe_disp hφ hb hn ht
  v_sq := sum_sq_disp_v_le hφ hb hn ht
  v_four := sum_four_disp_v_le hφ hb hn ht

lemma kernel_nonneg (θ : Par n) : 0 ≤ kernel φ d θ := by
  unfold kernel
  positivity

lemma abs_sum_act_sq_disp_sub_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (t : ℝ) :
    |∑ i, φ (pre φ (disp φ d t θ) i) ^ 2 - ∑ i, φ (pre φ θ i) ^ 2|
      ≤ |t| * (α ^ 2 * ν + n * ν) * (2 * √n) :=
  abs_sum_sq_sub_le (mul_nonneg (abs_nonneg t) hb.δ_nonneg) (by positivity) (sum_dact_sq_le hφ hb t)
    (sum_sq_le_of_abs_le_const fun i => (abs_add_le _ _).trans (by
      linarith [(hφ.abs_le_one (pre φ (disp φ d t θ) i)), (hφ.abs_le_one (pre φ θ i))]))

lemma abs_sum_feat_sq_disp_sub_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (t : ℝ) :
    |∑ j, feat φ (disp φ d t θ) j ^ 2 - ∑ j, feat φ θ j ^ 2| ≤ |t| * (α * ν) * (2 * √n) :=
  abs_sum_sq_sub_le (mul_nonneg (abs_nonneg t) (mul_nonneg hb.α_nonneg hb.ν_nonneg)) (by positivity)
    (sum_dfeat_sq_le hφ hb t) (sum_sq_le_of_abs_le_const fun j => (abs_add_le _ _).trans (by
      have h1 : |feat φ (disp φ d t θ) j| ≤ 1 := (hφ.abs_le_one _)
      have h2 : |feat φ θ j| ≤ 1 := (hφ.abs_le_one _)
      linarith))

lemma abs_sum_bpre_sq_disp_sub_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (hb' : Bounds (disp φ d t θ) α ν μ) (hn : 0 < n) :
    |∑ i, bpre φ d (disp φ d t θ) i ^ 2 - ∑ i, bpre φ d θ i ^ 2|
      ≤ |t| * √n * (2 * ν) + μ ^ 2 / √n * (2 * (|t| * (α ^ 2 * ν + n * ν))) := by
  have hν := hb.ν_nonneg
  have e : ∑ i, bpre φ d (disp φ d t θ) i ^ 2 - ∑ i, bpre φ d θ i ^ 2
      = ∑ i, ((disp φ d t θ).v i - θ.v i) * (((disp φ d t θ).v i + θ.v i) * d (pre φ (disp φ d t θ) i) ^ 2)
        + ∑ i, θ.v i ^ 2 * (d (pre φ (disp φ d t θ) i) ^ 2 - d (pre φ θ i) ^ 2) := by
    rw [← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by simp only [bpre]; ring
  have hdv : ∑ i, ((disp φ d t θ).v i - θ.v i) ^ 2 ≤ (|t| * √n) ^ 2 :=
    sum_sq_le_of_abs_le_const fun i => by
      simp only [disp, sub_sub_cancel_left, abs_neg, abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg t) (hφ.abs_le_one _)
  have hsv : ∑ i, (((disp φ d t θ).v i + θ.v i) * d (pre φ (disp φ d t θ) i) ^ 2) ^ 2 ≤ (ν + ν) ^ 2 :=
    sum_sq_le_of_abs_le_abs (y := fun i => (disp φ d t θ).v i + θ.v i) (fun i => by
      rw [abs_mul, abs_pow]
      exact mul_le_of_le_one_right (abs_nonneg _) (pow_le_one₀ (abs_nonneg _) (hφ.abs_d_le_one _)))
      (sum_add_sq_le hν hν hb'.v_sq hb.v_sq)
  have hdd : ∑ i, (d (pre φ (disp φ d t θ) i) ^ 2 - d (pre φ θ i) ^ 2) ^ 2 ≤ (2 * (|t| * (α ^ 2 * ν + n * ν))) ^ 2 :=
    sum_sq_le_of_abs_le (y := dpre φ d t θ) (fun i => hφ.abs_d_sq_sub_le _ _) (sum_dpre_sq_le hφ hb t)
  rw [e]
  refine (abs_add_le _ _).trans (add_le_add ((abs_sum_mul_le (by positivity) (by positivity) hdv hsv).trans_eq
    (by ring)) (abs_sum_mul_le (div_nonneg (sq_nonneg μ) (Real.sqrt_nonneg _))
      (mul_nonneg zero_le_two (mul_nonneg (abs_nonneg t) hb.δ_nonneg)) (hb.sum_sq_sq_le hn) hdd))

/-- Leading coefficient of the kernel drift, per s √n. -/
def kerLead (ν μ : ℝ) : ℝ := 2 * ν * (2 + μ ^ 2)

/-- Coefficient of the kernel drift per s/√n. -/
def kerHi (α ν μ : ℝ) : ℝ := 2 * α * ν * (α + μ ^ 2 * α + ν ^ 2)

/-- **Kernel drift** of one displacement between two points with the same size bounds. -/
theorem abs_kernel_disp_sub_le (hφ : Regular φ d) (hb : Bounds θ α ν μ) (hb' : Bounds (disp φ d t θ) α ν μ) (hn : 0 < n)
    (ht : n * |t| ≤ s) :
    |kernel φ d (disp φ d t θ) - kernel φ d θ| ≤ s * √n * (kerLead ν μ + kerHi α ν μ / n) + α ^ 2 * ν ^ 2 := by
  have hα := hb.α_nonneg
  have hν := hb.ν_nonneg
  have hμ := hb.μ_nonneg
  have hr := zero_lt_one.trans_le (one_le_sqrt_of_pos hn)
  have hn2 : (n : ℝ) = √n ^ 2 := (Real.sq_sqrt (Nat.cast_nonneg n)).symm
  have ha2 : ∑ j, feat φ (disp φ d t θ) j ^ 2 ≤ n := hφ.sum_act_sq_le _
  have e : kernel φ d (disp φ d t θ) - kernel φ d θ = (∑ i, φ (pre φ (disp φ d t θ) i) ^ 2 - ∑ i, φ (pre φ θ i) ^ 2)
      + ((∑ i, bpre φ d (disp φ d t θ) i ^ 2 - ∑ i, bpre φ d θ i ^ 2) * ∑ j, feat φ (disp φ d t θ) j ^ 2
        + (∑ i, bpre φ d θ i ^ 2) * (∑ j, feat φ (disp φ d t θ) j ^ 2 - ∑ j, feat φ θ j ^ 2))
      + (∑ j, bin φ d (disp φ d t θ) j ^ 2 - ∑ j, bin φ d θ j ^ 2) := by
    unfold kernel
    ring
  have hB : |∑ j, bin φ d (disp φ d t θ) j ^ 2 - ∑ j, bin φ d θ j ^ 2| ≤ α ^ 2 * ν ^ 2 := by
    have h1 := hb'.sum_bin_sq_le hφ
    have h2 := hb.sum_bin_sq_le hφ
    have h3 := sum_nonneg fun j (_ : j ∈ univ) => sq_nonneg (bin φ d (disp φ d t θ) j)
    have h4 := sum_nonneg fun j (_ : j ∈ univ) => sq_nonneg (bin φ d θ j)
    rw [abs_le, mul_pow] at *
    constructor <;> linarith
  have hP : |(∑ i, bpre φ d (disp φ d t θ) i ^ 2 - ∑ i, bpre φ d θ i ^ 2) * ∑ j, feat φ (disp φ d t θ) j ^ 2|
      ≤ (|t| * √n * (2 * ν) + μ ^ 2 / √n * (2 * (|t| * (α ^ 2 * ν + n * ν)))) * n := by
    have h := abs_sum_bpre_sq_disp_sub_le hφ hb hb' hn
    rw [abs_mul, abs_of_nonneg (sum_nonneg fun j _ => sq_nonneg (feat φ (disp φ d t θ) j))]
    exact mul_le_mul h ha2 (sum_nonneg fun _ _ => sq_nonneg _) ((abs_nonneg _).trans h)
  have hA : |(∑ i, bpre φ d θ i ^ 2) * (∑ j, feat φ (disp φ d t θ) j ^ 2 - ∑ j, feat φ θ j ^ 2)|
      ≤ ν ^ 2 * (|t| * (α * ν) * (2 * √n)) := by
    rw [abs_mul, abs_of_nonneg (sum_nonneg fun i _ => sq_nonneg (bpre φ d θ i))]
    exact mul_le_mul (sum_bpre_sq_le hφ θ hb.v_sq) (abs_sum_feat_sq_disp_sub_le hφ hb t) (abs_nonneg _) (sq_nonneg ν)
  rw [e]
  refine ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add (abs_sum_act_sq_disp_sub_le hφ hb t)
    ((abs_add_le _ _).trans (add_le_add hP hA)))) hB)).trans (add_le_add ?_ le_rfl)
  set r := √(n : ℝ)
  set a := |t|
  have ha : 0 ≤ a := abs_nonneg t
  rw [hn2] at ht ⊢
  have hL : 0 ≤ kerLead ν μ := by unfold kerLead; positivity
  have hH : 0 ≤ kerHi α ν μ := by unfold kerHi; positivity
  have e2 : a * (α ^ 2 * ν + r ^ 2 * ν) * (2 * r) + ((a * r * (2 * ν) + μ ^ 2 / r * (2 * (a * (α ^ 2 * ν
      + r ^ 2 * ν)))) * r ^ 2 + ν ^ 2 * (a * (α * ν) * (2 * r)))
      = r ^ 2 * a * r * kerLead ν μ + r ^ 2 * a * kerHi α ν μ / r := by
    unfold kerLead kerHi
    field_simp
    ring
  have e3 : s * r * (kerLead ν μ + kerHi α ν μ / r ^ 2) = s * r * kerLead ν μ + s * kerHi α ν μ / r := by
    field_simp
  rw [e2, e3]
  exact add_le_add (by gcongr) (by gcongr)

end TensorEngine.LearningRateTransfer.SPNet
