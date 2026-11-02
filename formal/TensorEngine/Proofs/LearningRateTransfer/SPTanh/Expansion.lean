/- One gradient displacement of the SP tanh MLP, deterministically, at any width n ≥ 1, under the size bounds
   `Bounds θ α ν μ` (‖A‖_op ≤ α, ‖v‖ ≤ ν, n Σ v⁴ ≤ μ²) and n|t| ≤ s:
   - expansion: |out (disp t θ) − out θ + t Θ| ≤ s² expPoly(α, ν, μ) / √n (`abs_out_disp_sub_le`), from the exact
     split into four error terms (`out_disp_eq`), each bounded in its own lemma;
   - invariants: the bounds after the displacement (`Bounds.disp`), Θ ≤ n (1 + ν² + α²ν²) (`kernel_le`) and
     |Θ(disp t θ) − Θ(θ)| ≤ (s + 1) √n kerPoly(α, ν, μ) for s ≤ √n (`abs_kernel_disp_sub_le`). -/
import TensorEngine.Proofs.LearningRateTransfer.SPTanh.Tanh
import TensorEngine.Proofs.Programs.Stability.Basic

open Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.SPTanh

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

lemma opNormLe_mono {A : Fin n → Fin n → ℝ} {α β : ℝ} (hA : Stab.OpNormLe A α) (hα : 0 ≤ α) (h : α ≤ β) :
    Stab.OpNormLe A β := fun x =>
  (hA x).trans (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hα h 2) (sum_nonneg fun _ _ => sq_nonneg _))

end Sums

/-! ### Size bounds and the backward quantities -/

/-- ‖A‖_op ≤ α, ‖v‖ ≤ ν, n Σ v⁴ ≤ μ². -/
structure Bounds (θ : Par n) (α ν μ : ℝ) : Prop where
  α_nonneg : 0 ≤ α
  ν_nonneg : 0 ≤ ν
  μ_nonneg : 0 ≤ μ
  opNorm : Stab.OpNormLe θ.A α
  v_sq : ∑ i, θ.v i ^ 2 ≤ ν ^ 2
  v_four : (n : ℝ) * ∑ i, θ.v i ^ 4 ≤ μ ^ 2

variable {θ : Par n} {α ν μ t s : ℝ}

lemma Bounds.mono {α' ν' μ' : ℝ} (hb : Bounds θ α ν μ) (hα : α ≤ α') (hν : ν ≤ ν') (hμ : μ ≤ μ') :
    Bounds θ α' ν' μ' where
  α_nonneg := hb.α_nonneg.trans hα
  ν_nonneg := hb.ν_nonneg.trans hν
  μ_nonneg := hb.μ_nonneg.trans hμ
  opNorm := opNormLe_mono hb.opNorm hb.α_nonneg hα
  v_sq := hb.v_sq.trans (pow_le_pow_left₀ hb.ν_nonneg hν 2)
  v_four := hb.v_four.trans (pow_le_pow_left₀ hb.μ_nonneg hμ 2)

lemma Bounds.δ_nonneg (hb : Bounds θ α ν μ) : 0 ≤ α ^ 2 * ν + n * ν :=
  add_nonneg (mul_nonneg (sq_nonneg α) hb.ν_nonneg) (mul_nonneg (Nat.cast_nonneg n) hb.ν_nonneg)

lemma sum_tanh_sq_le (x : Fin n → ℝ) : ∑ i, Real.tanh (x i) ^ 2 ≤ √n ^ 2 :=
  (sum_sq_le_of_abs_le_const (x := fun i => Real.tanh (x i)) fun i => (Real.abs_tanh_lt_one _).le).trans_eq
    (by rw [one_mul])

lemma abs_bpre_le (θ : Par n) (i : Fin n) : |bpre θ i| ≤ 1 * |θ.v i| := by
  rw [bpre, abs_mul, one_mul]
  exact mul_le_of_le_one_right (abs_nonneg _) (abs_d_le_one _)

lemma sum_bpre_sq_le (θ : Par n) (hv : ∑ i, θ.v i ^ 2 ≤ ν ^ 2) : ∑ i, bpre θ i ^ 2 ≤ ν ^ 2 :=
  (sum_sq_le_of_abs_le (abs_bpre_le θ) hv).trans_eq (by rw [one_mul])

/-- Aᵀ p, so that b = d(u) ⊙ Aᵀ p. -/
def adjp (θ : Par n) (j : Fin n) : ℝ := ∑ i, θ.A i j * bpre θ i

lemma sum_adjp_sq_le (θ : Par n) (hA : Stab.OpNormLe θ.A α) (hv : ∑ i, θ.v i ^ 2 ≤ ν ^ 2) :
    ∑ j, adjp θ j ^ 2 ≤ (α * ν) ^ 2 :=
  sum_sq_mulVec_le (Stab.opNormLe_transpose hA) (sum_bpre_sq_le θ hv)

theorem bin_sq_le {n : ℕ} (θ : Par n) {α ν : ℝ} (_hα : 0 ≤ α) (_hν : 0 ≤ ν)
    (hA : Stab.OpNormLe θ.A α) (hv : ∑ i, θ.v i ^ 2 ≤ ν ^ 2) : ∑ j, bin θ j ^ 2 ≤ α ^ 2 * ν ^ 2 := by
  have hb : ∀ j, |bin θ j| ≤ 1 * |adjp θ j| := fun j => by
    rw [bin, abs_mul, one_mul]
    exact mul_le_of_le_one_left (abs_nonneg _) (abs_d_le_one _)
  exact (sum_sq_le_of_abs_le hb (sum_adjp_sq_le θ hA hv)).trans_eq (by rw [one_mul, mul_pow])

lemma Bounds.sum_bin_sq_le (hb : Bounds θ α ν μ) : ∑ j, bin θ j ^ 2 ≤ (α * ν) ^ 2 :=
  (bin_sq_le θ hb.α_nonneg hb.ν_nonneg hb.opNorm hb.v_sq).trans_eq (mul_pow ..).symm

/-! ### The displacement -/

lemma feat_disp (t : ℝ) (θ : Par n) (j : Fin n) : feat (disp t θ) j = Real.tanh (θ.u j - t * bin θ j) := rfl

lemma pre_disp (t : ℝ) (θ : Par n) (i : Fin n) :
    pre (disp t θ) i = ∑ j, (θ.A i j - t * bpre θ i * feat θ j) * feat (disp t θ) j := rfl

/-- a' − a. -/
def dfeat (t : ℝ) (θ : Par n) (j : Fin n) : ℝ := feat (disp t θ) j - feat θ j

/-- δ = h' − h. -/
def dpre (t : ℝ) (θ : Par n) (i : Fin n) : ℝ := pre (disp t θ) i - pre θ i

lemma abs_dfeat_le (t : ℝ) (θ : Par n) (j : Fin n) : |dfeat t θ j| ≤ |t| * |bin θ j| := by
  rw [dfeat, feat_disp, feat, ← abs_mul]
  simpa using abs_tanh_sub_le (θ.u j - t * bin θ j) (θ.u j)

lemma sum_dfeat_sq_le (hb : Bounds θ α ν μ) (t : ℝ) : ∑ j, dfeat t θ j ^ 2 ≤ (|t| * (α * ν)) ^ 2 :=
  sum_sq_le_of_abs_le (abs_dfeat_le t θ) hb.sum_bin_sq_le

lemma abs_feat_dot_le (t : ℝ) (θ : Par n) : |∑ j, feat θ j * feat (disp t θ) j| ≤ n :=
  calc |∑ j, feat θ j * feat (disp t θ) j| ≤ ∑ j, |feat θ j * feat (disp t θ) j| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j : Fin n, (1 : ℝ) := sum_le_sum fun j _ => by
        rw [abs_mul]
        exact (mul_le_mul (Real.abs_tanh_lt_one _).le (Real.abs_tanh_lt_one _).le (abs_nonneg _)
          zero_le_one).trans_eq (one_mul 1)
    _ = n := by simp

lemma dpre_eq (t : ℝ) (θ : Par n) (i : Fin n) :
    dpre t θ i = ∑ j, θ.A i j * dfeat t θ j + -(t * bpre θ i * ∑ j, feat θ j * feat (disp t θ) j) := by
  rw [dpre, pre_disp, pre, mul_sum, ← sum_sub_distrib, ← sum_neg_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun j _ => by rw [dfeat]; ring

lemma abs_dpre_tail_le (t : ℝ) (θ : Par n) (i : Fin n) :
    |-(t * bpre θ i * ∑ j, feat θ j * feat (disp t θ) j)| ≤ |t| * n * |θ.v i| := by
  rw [abs_neg, abs_mul, abs_mul, mul_right_comm]
  exact mul_le_mul (mul_le_mul_of_nonneg_left (abs_feat_dot_le t θ) (abs_nonneg t))
    ((abs_bpre_le θ i).trans_eq (one_mul _)) (abs_nonneg _) (by positivity)

lemma sum_dpre_sq_le (hb : Bounds θ α ν μ) (t : ℝ) :
    ∑ i, dpre t θ i ^ 2 ≤ (|t| * (α ^ 2 * ν + n * ν)) ^ 2 := by
  have he := sum_sq_mulVec_le hb.opNorm (sum_dfeat_sq_le hb t)
  have hf := sum_sq_le_of_abs_le (abs_dpre_tail_le t θ) hb.v_sq
  have hα := hb.α_nonneg
  have hν := hb.ν_nonneg
  have := sum_add_sq_le (by positivity) (by positivity) he hf
  simp_rw [dpre_eq]
  exact this.trans_eq (by ring)

lemma sum_dtanh_sq_le (hb : Bounds θ α ν μ) (t : ℝ) :
    ∑ i, (Real.tanh (pre (disp t θ) i) - Real.tanh (pre θ i)) ^ 2 ≤ (|t| * (α ^ 2 * ν + n * ν)) ^ 2 :=
  (sum_sq_le_of_abs_le (fun i => (abs_tanh_sub_le _ _).trans_eq (one_mul _).symm) (sum_dpre_sq_le hb t)).trans_eq
    (by rw [one_mul])

/-! ### The one-step expansion -/

/-- −t ⟨tanh h, tanh h' − tanh h⟩. -/
def err1 (t : ℝ) (θ : Par n) : ℝ :=
  -t * ∑ i, Real.tanh (pre θ i) * (Real.tanh (pre (disp t θ) i) - Real.tanh (pre θ i))

/-- The second-order remainder of tanh at the hidden pre-activations. -/
def err2 (t : ℝ) (θ : Par n) : ℝ :=
  ∑ i, θ.v i * (Real.tanh (pre (disp t θ) i) - Real.tanh (pre θ i) - d (pre θ i) * dpre t θ i)

/-- The second-order remainder of tanh at the inputs, weighted by Aᵀ p. -/
def err3 (t : ℝ) (θ : Par n) : ℝ := ∑ j, adjp θ j * (dfeat t θ j + t * d (θ.u j) * bin θ j)

/-- −t ⟨a, a' − a⟩ ‖p‖². -/
def err4 (t : ℝ) (θ : Par n) : ℝ := -t * (∑ j, feat θ j * dfeat t θ j) * ∑ i, bpre θ i ^ 2

theorem out_disp_eq (t : ℝ) (θ : Par n) :
    out (disp t θ) - out θ + t * kernel θ = err1 t θ + err2 t θ + err3 t θ + err4 t θ := by
  have hout : out (disp t θ) = ∑ i, θ.v i * Real.tanh (pre (disp t θ) i)
      - t * ∑ i, Real.tanh (pre θ i) * Real.tanh (pre (disp t θ) i) := by
    rw [out, mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by simp only [disp]; ring
  have h1 : err1 t θ = -t * (∑ i, Real.tanh (pre θ i) * Real.tanh (pre (disp t θ) i)
      - ∑ i, Real.tanh (pre θ i) ^ 2) := by
    rw [err1, ← sum_sub_distrib]
    exact congrArg _ (sum_congr rfl fun i _ => by ring)
  have h2 : err2 t θ = ∑ i, θ.v i * Real.tanh (pre (disp t θ) i) - ∑ i, θ.v i * Real.tanh (pre θ i)
      - ∑ i, bpre θ i * dpre t θ i := by
    rw [err2, ← sum_sub_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by rw [bpre]; ring
  have hA : ∑ i, bpre θ i * ∑ j, θ.A i j * dfeat t θ j = ∑ j, adjp θ j * dfeat t θ j := by
    simp only [adjp, mul_sum, sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  have hpδ : ∑ i, bpre θ i * dpre t θ i = ∑ j, adjp θ j * dfeat t θ j
      - t * (∑ j, feat θ j * feat (disp t θ) j) * ∑ i, bpre θ i ^ 2 := by
    rw [← hA, mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by rw [dpre_eq]; ring
  have h3 : err3 t θ = ∑ j, adjp θ j * dfeat t θ j + t * ∑ j, bin θ j ^ 2 := by
    rw [err3, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun j _ => by simp only [bin, adjp]; ring
  have h4 : err4 t θ = -t * (∑ j, feat θ j * feat (disp t θ) j - ∑ j, feat θ j ^ 2) * ∑ i, bpre θ i ^ 2 := by
    rw [err4, ← sum_sub_distrib]
    exact congrArg (· * _) (congrArg _ (sum_congr rfl fun j _ => by rw [dfeat]; ring))
  rw [hout, h1, h2, hpδ, h3, h4, out, kernel]
  ring

lemma abs_err1_le (hb : Bounds θ α ν μ) (t : ℝ) :
    |err1 t θ| ≤ |t| * (√n * (|t| * (α ^ 2 * ν + n * ν))) := by
  rw [err1, abs_mul, abs_neg]
  exact mul_le_mul_of_nonneg_left (abs_sum_mul_le (Real.sqrt_nonneg _) (mul_nonneg (abs_nonneg t) hb.δ_nonneg)
    (sum_tanh_sq_le _) (sum_dtanh_sq_le hb t)) (abs_nonneg t)

lemma Bounds.sum_sq_sq_le (hb : Bounds θ α ν μ) (hn : 0 < n) : ∑ i, (θ.v i ^ 2) ^ 2 ≤ (μ / √n) ^ 2 := by
  rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg _), le_div_iff₀ (by exact_mod_cast hn), mul_comm]
  exact hb.v_four.trans_eq' (congrArg _ (sum_congr rfl fun _ _ => by ring))

lemma sum_abs_mul_sq_le (hb : Bounds θ α ν μ) (hn : 0 < n) : ∑ i, |θ.v i| * θ.v i ^ 2 ≤ ν * (μ / √n) :=
  (le_abs_self _).trans (abs_sum_mul_le hb.ν_nonneg (div_nonneg hb.μ_nonneg (Real.sqrt_nonneg _))
    (by simpa only [sq_abs] using hb.v_sq) (hb.sum_sq_sq_le hn))

lemma abs_err2_term_le (hb : Bounds θ α ν μ) (t : ℝ) (i : Fin n) :
    |θ.v i * (Real.tanh (pre (disp t θ) i) - Real.tanh (pre θ i) - d (pre θ i) * dpre t θ i)|
      ≤ 2 * ν * (∑ j, θ.A i j * dfeat t θ j) ^ 2 + 2 * (|t| * n) ^ 2 * (|θ.v i| * θ.v i ^ 2) := by
  have hT : |Real.tanh (pre (disp t θ) i) - Real.tanh (pre θ i) - d (pre θ i) * dpre t θ i| ≤ dpre t θ i ^ 2 := by
    have h := abs_tanh_add_sub_le (pre θ i) (dpre t θ i)
    rwa [show pre θ i + dpre t θ i = pre (disp t θ) i by rw [dpre]; ring] at h
  have hf : (-(t * bpre θ i * ∑ j, feat θ j * feat (disp t θ) j)) ^ 2 ≤ (|t| * n) ^ 2 * θ.v i ^ 2 := by
    rw [← sq_abs, ← sq_abs (θ.v i), ← mul_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (abs_dpre_tail_le t θ i) 2
  have hδ : dpre t θ i ^ 2 ≤ 2 * (∑ j, θ.A i j * dfeat t θ j) ^ 2 + 2 * ((|t| * n) ^ 2 * θ.v i ^ 2) := by
    rw [dpre_eq]
    nlinarith [sq_nonneg ((∑ j, θ.A i j * dfeat t θ j) - -(t * bpre θ i * ∑ j, feat θ j * feat (disp t θ) j))]
  have hv := abs_le_of_sum_sq_le hb.ν_nonneg hb.v_sq i
  rw [abs_mul]
  calc |θ.v i| * |Real.tanh (pre (disp t θ) i) - Real.tanh (pre θ i) - d (pre θ i) * dpre t θ i|
      ≤ |θ.v i| * (2 * (∑ j, θ.A i j * dfeat t θ j) ^ 2 + 2 * ((|t| * n) ^ 2 * θ.v i ^ 2)) :=
        mul_le_mul_of_nonneg_left (hT.trans hδ) (abs_nonneg _)
    _ ≤ _ := by nlinarith [mul_le_mul_of_nonneg_right hv (sq_nonneg (∑ j, θ.A i j * dfeat t θ j))]

lemma abs_err2_le (hb : Bounds θ α ν μ) (hn : 0 < n) (t : ℝ) :
    |err2 t θ| ≤ 2 * ν * (α * (|t| * (α * ν))) ^ 2 + 2 * (|t| * n) ^ 2 * (ν * (μ / √n)) := by
  have he := sum_sq_mulVec_le hb.opNorm (sum_dfeat_sq_le hb t)
  calc |err2 t θ| ≤ ∑ i, (2 * ν * (∑ j, θ.A i j * dfeat t θ j) ^ 2 + 2 * (|t| * n) ^ 2 * (|θ.v i| * θ.v i ^ 2)) :=
        (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => abs_err2_term_le hb t i)
    _ = 2 * ν * ∑ i, (∑ j, θ.A i j * dfeat t θ j) ^ 2 + 2 * (|t| * n) ^ 2 * ∑ i, |θ.v i| * θ.v i ^ 2 := by
        rw [sum_add_distrib, ← mul_sum, ← mul_sum]
    _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_left he (mul_nonneg zero_le_two hb.ν_nonneg))
        (mul_le_mul_of_nonneg_left (sum_abs_mul_sq_le hb hn) (by positivity))

lemma abs_err3_le (hb : Bounds θ α ν μ) (t : ℝ) : |err3 t θ| ≤ α * ν * (|t| * (α * ν)) ^ 2 := by
  have hαν := mul_nonneg hb.α_nonneg hb.ν_nonneg
  have hc := abs_le_of_sum_sq_le hαν (sum_adjp_sq_le θ hb.opNorm hb.v_sq)
  have hb2 : ∑ j, (t * bin θ j) ^ 2 ≤ (|t| * (α * ν)) ^ 2 :=
    sum_sq_le_of_abs_le (fun j => (abs_mul _ _).le) hb.sum_bin_sq_le
  have hT : ∀ j, |dfeat t θ j + t * d (θ.u j) * bin θ j| ≤ (t * bin θ j) ^ 2 := fun j => by
    have h := abs_tanh_add_sub_le (θ.u j) (-(t * bin θ j))
    rw [neg_sq] at h
    convert h using 2
    rw [dfeat, feat_disp, feat, ← sub_eq_add_neg]
    ring
  calc |err3 t θ| ≤ ∑ j, α * ν * (t * bin θ j) ^ 2 :=
        (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => by
          rw [abs_mul]
          exact mul_le_mul (hc j) (hT j) (abs_nonneg _) hαν)
    _ = α * ν * ∑ j, (t * bin θ j) ^ 2 := (mul_sum ..).symm
    _ ≤ _ := mul_le_mul_of_nonneg_left hb2 hαν

lemma abs_err4_le (hb : Bounds θ α ν μ) (t : ℝ) : |err4 t θ| ≤ |t| * (√n * (|t| * (α * ν))) * ν ^ 2 := by
  have hY := mul_nonneg (abs_nonneg t) (mul_nonneg hb.α_nonneg hb.ν_nonneg)
  have hS := abs_sum_mul_le (x := feat θ) (Real.sqrt_nonneg _) hY (sum_tanh_sq_le θ.u) (sum_dfeat_sq_le hb t)
  rw [err4, abs_mul, abs_mul, abs_neg, abs_of_nonneg (sum_nonneg fun i _ => sq_nonneg (bpre θ i))]
  exact mul_le_mul (mul_le_mul_of_nonneg_left hS (abs_nonneg t)) (sum_bpre_sq_le θ hb.v_sq)
    (sum_nonneg fun _ _ => sq_nonneg _) (mul_nonneg (abs_nonneg t) (mul_nonneg (Real.sqrt_nonneg _) hY))

/-- The polynomial of the expansion bound. -/
def expPoly (α ν μ : ℝ) : ℝ := (α ^ 2 * ν + α * ν ^ 3) + (ν + 2 * ν * μ) + (2 * α ^ 4 * ν ^ 3 + α ^ 3 * ν ^ 3)

lemma one_le_sqrt_of_pos (hn : 0 < n) : 1 ≤ √(n : ℝ) := Real.one_le_sqrt.2 (by exact_mod_cast hn)

/-- **One-step expansion.** -/
theorem abs_out_disp_sub_le (hb : Bounds θ α ν μ) (hn : 0 < n) (ht : n * |t| ≤ s) :
    |out (disp t θ) - out θ + t * kernel θ| ≤ s ^ 2 * expPoly α ν μ / √n := by
  have hα := hb.α_nonneg
  have hν := hb.ν_nonneg
  have hμ := hb.μ_nonneg
  have hr := one_le_sqrt_of_pos hn
  have hn2 : (n : ℝ) = √n ^ 2 := (Real.sq_sqrt (Nat.cast_nonneg n)).symm
  set r := √(n : ℝ)
  set a := |t|
  have ha : 0 ≤ a := abs_nonneg t
  have hsum : |err1 t θ + err2 t θ + err3 t θ + err4 t θ| ≤ a * (r * (a * (α ^ 2 * ν + n * ν)))
      + (2 * ν * (α * (a * (α * ν))) ^ 2 + 2 * (a * n) ^ 2 * (ν * (μ / r)))
      + α * ν * (a * (α * ν)) ^ 2 + a * (r * (a * (α * ν))) * ν ^ 2 :=
    (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans
      (add_le_add (abs_err1_le hb t) (abs_err2_le hb hn t))) (abs_err3_le hb t))) (abs_err4_le hb t))
  rw [out_disp_eq, le_div_iff₀ (zero_lt_one.trans_le hr)]
  refine (mul_le_mul_of_nonneg_right hsum (by positivity)).trans ?_
  rw [hn2] at ht ⊢
  have e : (a * (r * (a * (α ^ 2 * ν + r ^ 2 * ν))) + (2 * ν * (α * (a * (α * ν))) ^ 2
      + 2 * (a * r ^ 2) ^ 2 * (ν * (μ / r))) + α * ν * (a * (α * ν)) ^ 2 + a * (r * (a * (α * ν))) * ν ^ 2) * r
      = a ^ 2 * (r ^ 2 * (α ^ 2 * ν + α * ν ^ 3) + r ^ 4 * (ν + 2 * ν * μ)
        + r * (2 * α ^ 4 * ν ^ 3 + α ^ 3 * ν ^ 3)) := by
    field_simp
    ring
  have hr2 : r ^ 2 ≤ r ^ 4 := pow_le_pow_right₀ hr (by norm_num)
  have hr1 : r ≤ r ^ 4 := le_self_pow₀ hr (by norm_num)
  rw [e, expPoly]
  calc a ^ 2 * (r ^ 2 * (α ^ 2 * ν + α * ν ^ 3) + r ^ 4 * (ν + 2 * ν * μ) + r * (2 * α ^ 4 * ν ^ 3 + α ^ 3 * ν ^ 3))
      ≤ a ^ 2 * (r ^ 4 * ((α ^ 2 * ν + α * ν ^ 3) + (ν + 2 * ν * μ) + (2 * α ^ 4 * ν ^ 3 + α ^ 3 * ν ^ 3))) := by
        refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg a)
        nlinarith [mul_le_mul_of_nonneg_right hr2 (by positivity : (0 : ℝ) ≤ α ^ 2 * ν + α * ν ^ 3),
          mul_le_mul_of_nonneg_right hr1 (by positivity : (0 : ℝ) ≤ 2 * α ^ 4 * ν ^ 3 + α ^ 3 * ν ^ 3)]
    _ = (r ^ 2 * a) ^ 2 * ((α ^ 2 * ν + α * ν ^ 3) + (ν + 2 * ν * μ) + (2 * α ^ 4 * ν ^ 3 + α ^ 3 * ν ^ 3)) := by
        ring
    _ ≤ s ^ 2 * _ := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by positivity) ht 2) (by positivity)

lemma expPoly_nonneg (hα : 0 ≤ α) (hν : 0 ≤ ν) (hμ : 0 ≤ μ) : 0 ≤ expPoly α ν μ := by
  unfold expPoly
  positivity

/-! ### Invariants after the displacement -/

lemma abs_mul_sqrt_le (hn : 0 < n) (ht : n * |t| ≤ s) : |t| * √n ≤ s / √n := by
  rw [le_div_iff₀ (Real.sqrt_pos.2 (by exact_mod_cast hn)), mul_assoc, Real.mul_self_sqrt (Nat.cast_nonneg _),
    mul_comm]
  exact ht

lemma opNormLe_disp (hb : Bounds θ α ν μ) (hn : 0 < n) (ht : n * |t| ≤ s) :
    Stab.OpNormLe (disp t θ).A (α + s * ν / √n) := by
  intro x
  have hα := hb.α_nonneg
  have hν := hb.ν_nonneg
  set X := √(∑ j, x j ^ 2)
  have hX : ∑ j, x j ^ 2 = X ^ 2 := (Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)).symm
  have hX0 : 0 ≤ X := Real.sqrt_nonneg _
  have hdot := abs_sum_mul_le (x := feat θ) (Real.sqrt_nonneg _) hX0 (sum_tanh_sq_le θ.u) hX.le
  have hf : ∑ i, (-(t * ∑ j, feat θ j * x j) * bpre θ i) ^ 2 ≤ (|t| * (√n * X) * ν) ^ 2 :=
    sum_sq_le_of_abs_le (fun i => by
      rw [abs_mul, abs_neg, abs_mul]
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hdot (abs_nonneg t)) (abs_nonneg _))
      (sum_bpre_sq_le θ hb.v_sq)
  have hrow : ∀ i, ∑ j, (disp t θ).A i j * x j
      = ∑ j, θ.A i j * x j + -(t * ∑ j, feat θ j * x j) * bpre θ i := fun i => by
    rw [neg_mul, mul_sum, sum_mul, ← sum_neg_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun j _ => by simp only [disp]; ring
  rw [sum_congr rfl fun i _ => by rw [hrow i], hX, ← mul_pow]
  refine (sum_add_sq_le (by positivity) (by positivity) (sum_sq_mulVec_le hb.opNorm hX.le) hf).trans
    (pow_le_pow_left₀ (by positivity) ?_ 2)
  have h := mul_le_mul_of_nonneg_right (abs_mul_sqrt_le hn ht) (mul_nonneg hν hX0)
  calc α * X + |t| * (√n * X) * ν = α * X + |t| * √n * (ν * X) := by ring
    _ ≤ α * X + s / √n * (ν * X) := by linarith
    _ = (α + s * ν / √n) * X := by ring

lemma sum_sq_disp_v_le (hb : Bounds θ α ν μ) (hn : 0 < n) (ht : n * |t| ≤ s) :
    ∑ i, (disp t θ).v i ^ 2 ≤ (ν + s / √n) ^ 2 := by
  have hz : ∑ i, (-t * Real.tanh (pre θ i)) ^ 2 ≤ (|t| * √n) ^ 2 :=
    sum_sq_le_of_abs_le_const fun i => by
      rw [abs_mul, abs_neg]
      exact mul_le_of_le_one_right (abs_nonneg t) (Real.abs_tanh_lt_one _).le
  calc ∑ i, (disp t θ).v i ^ 2 = ∑ i, (θ.v i + -t * Real.tanh (pre θ i)) ^ 2 :=
        sum_congr rfl fun i _ => by simp only [disp]; ring
    _ ≤ (ν + |t| * √n) ^ 2 := sum_add_sq_le hb.ν_nonneg (by positivity) hb.v_sq hz
    _ ≤ (ν + s / √n) ^ 2 :=
        pow_le_pow_left₀ (add_nonneg hb.ν_nonneg (by positivity)) (add_le_add le_rfl (abs_mul_sqrt_le hn ht)) 2

lemma sub_pow_four_le (a b : ℝ) : (a - b) ^ 4 ≤ 8 * a ^ 4 + 8 * b ^ 4 := by
  have h1 : (a - b) ^ 2 ≤ 2 * a ^ 2 + 2 * b ^ 2 := by nlinarith [sq_nonneg (a + b)]
  have h2 : (a - b) ^ 4 ≤ (2 * a ^ 2 + 2 * b ^ 2) ^ 2 := by
    rw [show (a - b) ^ 4 = ((a - b) ^ 2) ^ 2 by ring]
    exact pow_le_pow_left₀ (sq_nonneg _) h1 2
  nlinarith [sq_nonneg (a ^ 2 - b ^ 2)]

lemma sum_four_disp_v_le (hb : Bounds θ α ν μ) (hn : 0 < n) (ht : n * |t| ≤ s) :
    (n : ℝ) * ∑ i, (disp t θ).v i ^ 4 ≤ 8 * μ ^ 2 + 8 * (s ^ 4 / n ^ 2) := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hterm : ∀ i, (disp t θ).v i ^ 4 ≤ 8 * θ.v i ^ 4 + 8 * |t| ^ 4 := fun i => by
    have hz : |t * Real.tanh (pre θ i)| ≤ |t| := by
      rw [abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg t) (Real.abs_tanh_lt_one _).le
    have h4 : (t * Real.tanh (pre θ i)) ^ 4 ≤ |t| ^ 4 := by
      rw [← Even.pow_abs (by decide : Even 4)]
      exact pow_le_pow_left₀ (abs_nonneg _) hz 4
    have := sub_pow_four_le (θ.v i) (t * Real.tanh (pre θ i))
    simp only [disp]
    linarith
  calc (n : ℝ) * ∑ i, (disp t θ).v i ^ 4 ≤ n * ∑ i, (8 * θ.v i ^ 4 + 8 * |t| ^ 4) :=
        mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => hterm i) hn0.le
    _ = 8 * (n * ∑ i, θ.v i ^ 4) + 8 * ((n * |t|) ^ 4 / n ^ 2) := by
        rw [sum_add_distrib, ← mul_sum, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp
    _ ≤ 8 * μ ^ 2 + 8 * (s ^ 4 / n ^ 2) := by
        gcongr
        exact hb.v_four

/-- The size bounds survive a displacement with s ν ≤ √n and s ≤ √n, at the next fourth-moment level μ'. -/
theorem Bounds.disp (hb : Bounds θ α ν μ) (hn : 0 < n) (ht : n * |t| ≤ s) (hsν : s * ν ≤ √n) (hs : s ≤ √n)
    {μ' : ℝ} (hμ' : 0 ≤ μ') (hμ : 8 * μ ^ 2 + 8 ≤ μ' ^ 2) : Bounds (disp t θ) (α + 1) (ν + 1) μ' where
  α_nonneg := by linarith [hb.α_nonneg]
  ν_nonneg := by linarith [hb.ν_nonneg]
  μ_nonneg := hμ'
  opNorm := by
    have h0 : 0 ≤ s := (by positivity : (0 : ℝ) ≤ n * |t|).trans ht
    refine opNormLe_mono (opNormLe_disp hb hn ht) (add_nonneg hb.α_nonneg (by have := hb.ν_nonneg; positivity))
      (add_le_add le_rfl ?_)
    rw [div_le_one (Real.sqrt_pos.2 (by exact_mod_cast hn))]
    exact hsν
  v_sq := (sum_sq_disp_v_le hb hn ht).trans (pow_le_pow_left₀ (add_nonneg hb.ν_nonneg
    (div_nonneg ((by positivity : (0 : ℝ) ≤ n * |t|).trans ht) (Real.sqrt_nonneg _)))
    (add_le_add le_rfl (div_le_one_of_le₀ hs (Real.sqrt_nonneg _))) 2)
  v_four := by
    have h0 : 0 ≤ s := (by positivity : (0 : ℝ) ≤ n * |t|).trans ht
    have hs4 : s ^ 4 / (n : ℝ) ^ 2 ≤ 1 := by
      have hn4 : √(n : ℝ) ^ 4 = (n : ℝ) ^ 2 := by
        rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, Real.sq_sqrt (Nat.cast_nonneg n)]
      rw [div_le_one (by positivity), ← hn4]
      exact pow_le_pow_left₀ h0 hs 4
    linarith [sum_four_disp_v_le hb hn ht]

lemma kernel_nonneg (θ : Par n) : 0 ≤ kernel θ := by
  unfold kernel
  positivity

lemma kernel_le (hb : Bounds θ α ν μ) (hn : 0 < n) : kernel θ ≤ n * (1 + ν ^ 2 + α ^ 2 * ν ^ 2) := by
  have h1 := sum_tanh_sq_le (pre θ)
  have h3 : ∑ j, feat θ j ^ 2 ≤ √n ^ 2 := sum_tanh_sq_le θ.u
  rw [Real.sq_sqrt (Nat.cast_nonneg n)] at h1 h3
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  calc kernel θ ≤ n + ν ^ 2 * n + (α * ν) ^ 2 :=
        add_le_add (add_le_add h1 (mul_le_mul (sum_bpre_sq_le θ hb.v_sq) h3 (sum_nonneg fun _ _ => sq_nonneg _)
          (sq_nonneg ν))) hb.sum_bin_sq_le
    _ ≤ n * (1 + ν ^ 2 + α ^ 2 * ν ^ 2) := by
        nlinarith [mul_le_mul_of_nonneg_right hn1 (sq_nonneg (α * ν))]

lemma abs_sum_tanh_sq_disp_sub_le (hb : Bounds θ α ν μ) (t : ℝ) :
    |∑ i, Real.tanh (pre (disp t θ) i) ^ 2 - ∑ i, Real.tanh (pre θ i) ^ 2|
      ≤ |t| * (α ^ 2 * ν + n * ν) * (2 * √n) :=
  abs_sum_sq_sub_le (mul_nonneg (abs_nonneg t) hb.δ_nonneg) (by positivity) (sum_dtanh_sq_le hb t)
    (sum_sq_le_of_abs_le_const fun i => (abs_add_le _ _).trans (by
      linarith [(Real.abs_tanh_lt_one (pre (disp t θ) i)).le, (Real.abs_tanh_lt_one (pre θ i)).le]))

lemma abs_sum_feat_sq_disp_sub_le (hb : Bounds θ α ν μ) (t : ℝ) :
    |∑ j, feat (disp t θ) j ^ 2 - ∑ j, feat θ j ^ 2| ≤ |t| * (α * ν) * (2 * √n) :=
  abs_sum_sq_sub_le (mul_nonneg (abs_nonneg t) (mul_nonneg hb.α_nonneg hb.ν_nonneg)) (by positivity)
    (sum_dfeat_sq_le hb t) (sum_sq_le_of_abs_le_const fun j => (abs_add_le _ _).trans (by
      have h1 : |feat (disp t θ) j| ≤ 1 := (Real.abs_tanh_lt_one _).le
      have h2 : |feat θ j| ≤ 1 := (Real.abs_tanh_lt_one _).le
      linarith))

lemma abs_sum_bpre_sq_disp_sub_le (hb : Bounds θ α ν μ) (hn : 0 < n) (ht : n * |t| ≤ s) (hs : s ≤ √n) :
    |∑ i, bpre (disp t θ) i ^ 2 - ∑ i, bpre θ i ^ 2|
      ≤ |t| * √n * (2 * ν + 1) + μ / √n * (2 * (|t| * (α ^ 2 * ν + n * ν))) := by
  have hν := hb.ν_nonneg
  have e : ∑ i, bpre (disp t θ) i ^ 2 - ∑ i, bpre θ i ^ 2
      = ∑ i, ((disp t θ).v i - θ.v i) * (((disp t θ).v i + θ.v i) * d (pre (disp t θ) i) ^ 2)
        + ∑ i, θ.v i ^ 2 * (d (pre (disp t θ) i) ^ 2 - d (pre θ i) ^ 2) := by
    rw [← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by simp only [bpre]; ring
  have hdv : ∑ i, ((disp t θ).v i - θ.v i) ^ 2 ≤ (|t| * √n) ^ 2 :=
    sum_sq_le_of_abs_le_const fun i => by
      simp only [disp, sub_sub_cancel_left, abs_neg, abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg t) (Real.abs_tanh_lt_one _).le
  have hv' : ∑ i, (disp t θ).v i ^ 2 ≤ (ν + 1) ^ 2 :=
    (sum_sq_disp_v_le hb hn ht).trans (pow_le_pow_left₀ (add_nonneg hν
      (div_nonneg ((by positivity : (0 : ℝ) ≤ n * |t|).trans ht) (Real.sqrt_nonneg _)))
      (add_le_add le_rfl (div_le_one_of_le₀ hs (Real.sqrt_nonneg _))) 2)
  have hsv : ∑ i, (((disp t θ).v i + θ.v i) * d (pre (disp t θ) i) ^ 2) ^ 2 ≤ (1 * (ν + 1 + ν)) ^ 2 :=
    sum_sq_le_of_abs_le (y := fun i => (disp t θ).v i + θ.v i) (fun i => by
      rw [abs_mul, one_mul, abs_pow]
      exact mul_le_of_le_one_right (abs_nonneg _) (pow_le_one₀ (abs_nonneg _) (abs_d_le_one _)))
      (sum_add_sq_le (by positivity) hν hv' hb.v_sq)
  have hdd : ∑ i, (d (pre (disp t θ) i) ^ 2 - d (pre θ i) ^ 2) ^ 2 ≤ (2 * (|t| * (α ^ 2 * ν + n * ν))) ^ 2 :=
    sum_sq_le_of_abs_le (y := dpre t θ) (fun i => abs_d_sq_sub_le _ _) (sum_dpre_sq_le hb t)
  rw [e]
  refine (abs_add_le _ _).trans (add_le_add ((abs_sum_mul_le (by positivity) (by positivity) hdv hsv).trans_eq
    (by ring)) (abs_sum_mul_le (div_nonneg hb.μ_nonneg (Real.sqrt_nonneg _))
      (mul_nonneg zero_le_two (mul_nonneg (abs_nonneg t) hb.δ_nonneg)) (hb.sum_sq_sq_le hn) hdd))

lemma sum_bin_disp_sq_le (hb : Bounds θ α ν μ) (hn : 0 < n) (ht : n * |t| ≤ s) (hs : s ≤ √n) :
    ∑ j, bin (disp t θ) j ^ 2 ≤ (α + ν) ^ 2 * (ν + 1) ^ 2 := by
  have hα := hb.α_nonneg
  have hν := hb.ν_nonneg
  have hr := Real.sqrt_pos.2 (by exact_mod_cast hn : (0 : ℝ) < n)
  have h0 : 0 ≤ s := (by positivity : (0 : ℝ) ≤ n * |t|).trans ht
  have hs1 : s / √n ≤ 1 := div_le_one_of_le₀ hs hr.le
  refine (bin_sq_le _ (by positivity) (by positivity) (opNormLe_disp hb hn ht) (sum_sq_disp_v_le hb hn ht)).trans ?_
  gcongr
  · rw [mul_div_right_comm]
    exact mul_le_of_le_one_left hν hs1

/-- The polynomial of the kernel-drift bound. -/
def kerPoly (α ν μ : ℝ) : ℝ :=
  2 * α * ν * (α + μ * α + ν ^ 2) + (4 * ν + 1 + 2 * μ * ν) + ((α + ν) ^ 2 * (ν + 1) ^ 2 + α ^ 2 * ν ^ 2)

lemma kerPoly_nonneg (hα : 0 ≤ α) (hν : 0 ≤ ν) (hμ : 0 ≤ μ) : 0 ≤ kerPoly α ν μ := by
  unfold kerPoly
  positivity

private lemma drift_alg {a r s C₁ C₂ C₃ : ℝ} (ha : a ≤ s) (har : a * r ^ 2 ≤ s) (hr : 1 ≤ r) (h0 : 0 ≤ s)
    (h₁ : 0 ≤ C₁) (h₂ : 0 ≤ C₂) (h₃ : 0 ≤ C₃) :
    a * r * C₁ + a * r ^ 2 * r * C₂ + C₃ ≤ (s + 1) * r * (C₁ + C₂ + C₃) := by
  have hr0 : 0 ≤ r := zero_le_one.trans hr
  nlinarith [mul_le_mul_of_nonneg_right ha (mul_nonneg hr0 h₁), mul_le_mul_of_nonneg_right har (mul_nonneg hr0 h₂),
    mul_le_mul_of_nonneg_right hr h₃, mul_nonneg (mul_nonneg h0 hr0) h₃, mul_nonneg hr0 h₁, mul_nonneg hr0 h₂]

/-- **Kernel drift** of one displacement. -/
theorem abs_kernel_disp_sub_le (hb : Bounds θ α ν μ) (hn : 0 < n) (ht : n * |t| ≤ s) (hs : s ≤ √n) :
    |kernel (disp t θ) - kernel θ| ≤ (s + 1) * √n * kerPoly α ν μ := by
  have hα := hb.α_nonneg
  have hν := hb.ν_nonneg
  have hμ := hb.μ_nonneg
  have hr := one_le_sqrt_of_pos hn
  have hn2 : (n : ℝ) = √n ^ 2 := (Real.sq_sqrt (Nat.cast_nonneg n)).symm
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have h0 : 0 ≤ s := (mul_nonneg (Nat.cast_nonneg n) (abs_nonneg t)).trans ht
  have ha : |t| ≤ s := (le_mul_of_one_le_left (abs_nonneg t) hn1).trans ht
  have har : |t| * √n ^ 2 ≤ s := by rw [← hn2, mul_comm]; exact ht
  have ha2 : ∑ j, feat (disp t θ) j ^ 2 ≤ n := (sum_tanh_sq_le _).trans_eq (Real.sq_sqrt (Nat.cast_nonneg n))
  have e : kernel (disp t θ) - kernel θ = (∑ i, Real.tanh (pre (disp t θ) i) ^ 2 - ∑ i, Real.tanh (pre θ i) ^ 2)
      + ((∑ i, bpre (disp t θ) i ^ 2 - ∑ i, bpre θ i ^ 2) * ∑ j, feat (disp t θ) j ^ 2
        + (∑ i, bpre θ i ^ 2) * (∑ j, feat (disp t θ) j ^ 2 - ∑ j, feat θ j ^ 2))
      + (∑ j, bin (disp t θ) j ^ 2 - ∑ j, bin θ j ^ 2) := by
    unfold kernel
    ring
  have hB : |∑ j, bin (disp t θ) j ^ 2 - ∑ j, bin θ j ^ 2| ≤ (α + ν) ^ 2 * (ν + 1) ^ 2 + α ^ 2 * ν ^ 2 := by
    have h1 := sum_bin_disp_sq_le hb hn ht hs
    have h2 := hb.sum_bin_sq_le
    have h3 := sum_nonneg fun j (_ : j ∈ univ) => sq_nonneg (bin (disp t θ) j)
    have h4 := sum_nonneg fun j (_ : j ∈ univ) => sq_nonneg (bin θ j)
    rw [abs_le, mul_pow] at *
    constructor <;> linarith
  have hP : |(∑ i, bpre (disp t θ) i ^ 2 - ∑ i, bpre θ i ^ 2) * ∑ j, feat (disp t θ) j ^ 2|
      ≤ (|t| * √n * (2 * ν + 1) + μ / √n * (2 * (|t| * (α ^ 2 * ν + n * ν)))) * n := by
    have h := abs_sum_bpre_sq_disp_sub_le hb hn ht hs
    rw [abs_mul, abs_of_nonneg (sum_nonneg fun j _ => sq_nonneg (feat (disp t θ) j))]
    exact mul_le_mul h ha2 (sum_nonneg fun _ _ => sq_nonneg _) ((abs_nonneg _).trans h)
  have hA : |(∑ i, bpre θ i ^ 2) * (∑ j, feat (disp t θ) j ^ 2 - ∑ j, feat θ j ^ 2)|
      ≤ ν ^ 2 * (|t| * (α * ν) * (2 * √n)) := by
    rw [abs_mul, abs_of_nonneg (sum_nonneg fun i _ => sq_nonneg (bpre θ i))]
    exact mul_le_mul (sum_bpre_sq_le θ hb.v_sq) (abs_sum_feat_sq_disp_sub_le hb t) (abs_nonneg _) (sq_nonneg ν)
  have e2 : |t| * (α ^ 2 * ν + n * ν) * (2 * √n) + ((|t| * √n * (2 * ν + 1) + μ / √n * (2 * (|t| * (α ^ 2 * ν
      + n * ν)))) * n + ν ^ 2 * (|t| * (α * ν) * (2 * √n))) = |t| * √n * (2 * α * ν * (α + μ * α + ν ^ 2))
        + |t| * √n ^ 2 * √n * (4 * ν + 1 + 2 * μ * ν) := by
    have hr0 : √(n : ℝ) ≠ 0 := (zero_lt_one.trans_le hr).ne'
    set r := √(n : ℝ)
    rw [hn2]
    field_simp
    ring
  rw [e]
  refine ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add (abs_sum_tanh_sq_disp_sub_le hb t)
    ((abs_add_le _ _).trans (add_le_add hP hA)))) hB)).trans ?_
  rw [e2, kerPoly]
  exact drift_alg ha har hr h0 (by positivity) (by positivity) (by positivity)

end TensorEngine.LearningRateTransfer.SPTanh
