/- The random-stream attention layer at initialisation (the initial network of `trainSpec`, S = 2 positions): the stream
   vectors x_0, x_1 are rows of the base program (embedding matrices on the constant 1: iid N(0, 1) rows), and q_p = Q x_p,
   k_p = K x_p are fresh dense matrices applied to those RANDOM vectors. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.TrainWit
import TensorEngine.Proofs.Blocks.GqaWit

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

section Rows

variable {dh : ℕ} (hdh : 0 < dh)

/-- The program. -/
abbrev Rs (dh : ℕ) (hdh : 0 < dh) : Spec dh := trainSpec 2 dh hdh

lemma rs_binp_stream (m : ℕ) {k : ℕ} (hk : k < 2) (G : Fin m → Fin k → Fin dh → ℝ) :
    binp (Rs dh hdh) m G = fun _ _ => 1 := by
  funext j b
  unfold binp
  show (1:ℝ) * (if k < 2 then (1:ℝ) else (if k < 4 * 2 then rdc _ (k % 2) b else if k = 4 * 2 then 1 else 0)) = 1
  rw [if_pos hk, mul_one]

lemma rs_tr_false {k : ℕ} (hk : k < 8) : (Rs dh hdh).tr k = false := by
  show decide (k = 4 * 2) = false
  simp only [decide_eq_false_iff_not]
  omega

/-- The stream vector p at head j, channel b: a normalised sum of the m dI weights of its row of its embedding matrix. -/
lemma rs_stream (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ) (p : Fin 2) (j : Fin m) (b : Fin dh) :
    bvars (Rs dh hdh) m W 9 j ⟨p, by omega⟩ b
      = (∑ q : Fin (m * (Rs dh hdh).dI ((Rs dh hdh).mat p)),
          W ⟨(Rs dh hdh).mat p, finProdFinEquiv (j, b), q⟩)
        / Real.sqrt ((m * (Rs dh hdh).dI ((Rs dh hdh).mat p) : ℕ) : ℝ) := by
  rw [bvars_col _ m W (by omega : (p : ℕ) < 9) j]
  unfold bnext
  simp only [rs_tr_false hdh (by have := p.isLt; omega : (p : ℕ) < 8), Bool.false_eq_true, if_false]
  have hb : (b : ℕ) < (Rs dh hdh).dO ((Rs dh hdh).mat p) := b.isLt
  unfold readOut
  rw [dif_pos hb, Ops.linear_apply, rs_binp_stream hdh m p.isLt]
  have hf : flatIn (D := dh) m ((Rs dh hdh).dI ((Rs dh hdh).mat p)) (fun _ _ => (1 : ℝ)) = fun _ => 1 := by
    funext i
    unfold flatIn
    rw [dif_pos (lt_of_lt_of_le (Fin.isLt _) ((Rs dh hdh).hI _))]
  rw [hf]
  simp only [wblk, mul_one, div_eq_mul_inv, one_mul]
  rfl

/-- The flat stream vector p (m dh coordinates). -/
def xvec (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ) (p : Fin 2) : Fin (m * dh) → ℝ := fun i =>
  bvars (Rs dh hdh) m W 9 (finProdFinEquiv.symm i).1 ⟨p, by omega⟩ (finProdFinEquiv.symm i).2

lemma rs_flat_stream (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ) (p : Fin 2) (t : ℕ) (hp : (p : ℕ) = t % 2) (ht : 2 ≤ t) (ht6 : t < 6)
    (i : Fin (m * dh)) :
    flatIn (D := dh) m dh (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W t)) i = xvec hdh m W p i := by
  unfold flatIn
  rw [dif_pos (Fin.isLt _)]
  unfold binp xvec
  show (1 : ℝ) * (if t < 2 then (1 : ℝ) else if t < 4 * 2 then rdc _ (t % 2) _ else if t = 4 * 2 then 1 else 0) = _
  rw [if_neg (by omega), if_pos (by omega), one_mul]
  unfold rdc
  have h1 : t % 2 < t := by omega
  rw [dif_pos h1, dif_pos (Fin.isLt _)]
  have := congrFun (congrFun (bvars_restrict (Rs dh hdh) m W (by omega : t ≤ 9)) (finProdFinEquiv.symm i).1)
    ⟨t % 2, h1⟩
  have e9 : (⟨(p : ℕ), by omega⟩ : Fin 9) = Fin.castLE (by omega : t ≤ 9) ⟨t % 2, h1⟩ := Fin.ext hp
  rw [e9]
  exact (congrFun this _).symm

/-- Query of position 0: channel b of head j of vector 2 reads the stream vector 0 through the dense matrix Q. -/
lemma rs_q0 (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ) (j : Fin m) (b : Fin dh) :
    bvars (Rs dh hdh) m W 9 j ⟨2, by omega⟩ b
      = (∑ i : Fin (m * dh), W ⟨(Rs dh hdh).mat 2, finProdFinEquiv (j, b), i⟩ * xvec hdh m W 0 i)
        / Real.sqrt ((m * dh : ℕ) : ℝ) := by
  rw [bvars_col _ m W (by omega : 2 < 9) j]
  unfold bnext
  simp only [rs_tr_false hdh (by omega : 2 < 8), Bool.false_eq_true, if_false]
  have hb : (b : ℕ) < (Rs dh hdh).dO ((Rs dh hdh).mat 2) := b.isLt
  unfold readOut
  rw [dif_pos hb, Ops.linear_apply]
  have hf : flatIn (D := dh) m dh (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 2)) = xvec hdh m W 0 :=
    funext (rs_flat_stream hdh m W 0 2 rfl (by omega) (by omega))
  rw [show (flatIn (D := dh) m ((Rs dh hdh).dI ((Rs dh hdh).mat 2)) (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 2)))
      = xvec hdh m W 0 from hf]
  simp only [wblk, div_eq_mul_inv, one_mul]
  rfl

/-- Query of position 1. -/
lemma rs_q1 (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ) (j : Fin m) (b : Fin dh) :
    bvars (Rs dh hdh) m W 9 j ⟨3, by omega⟩ b
      = (∑ i : Fin (m * dh), W ⟨(Rs dh hdh).mat 3, finProdFinEquiv (j, b), i⟩ * xvec hdh m W 1 i)
        / Real.sqrt ((m * dh : ℕ) : ℝ) := by
  rw [bvars_col _ m W (by omega : 3 < 9) j]
  unfold bnext
  simp only [rs_tr_false hdh (by omega : 3 < 8), Bool.false_eq_true, if_false]
  have hb : (b : ℕ) < (Rs dh hdh).dO ((Rs dh hdh).mat 3) := b.isLt
  unfold readOut
  rw [dif_pos hb, Ops.linear_apply]
  have hf : flatIn (D := dh) m dh (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 3)) = xvec hdh m W 1 :=
    funext (rs_flat_stream hdh m W 1 3 rfl (by omega) (by omega))
  rw [show (flatIn (D := dh) m ((Rs dh hdh).dI ((Rs dh hdh).mat 3)) (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 3)))
      = xvec hdh m W 1 from hf]
  simp only [wblk, div_eq_mul_inv, one_mul]
  rfl

/-- Key of position 0 (the matrix K). -/
lemma rs_k0 (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ) (j : Fin m) (b : Fin dh) :
    bvars (Rs dh hdh) m W 9 j ⟨4, by omega⟩ b
      = (∑ i : Fin (m * dh), W ⟨(Rs dh hdh).mat 4, finProdFinEquiv (j, b), i⟩ * xvec hdh m W 0 i)
        / Real.sqrt ((m * dh : ℕ) : ℝ) := by
  rw [bvars_col _ m W (by omega : 4 < 9) j]
  unfold bnext
  simp only [rs_tr_false hdh (by omega : 4 < 8), Bool.false_eq_true, if_false]
  have hb : (b : ℕ) < (Rs dh hdh).dO ((Rs dh hdh).mat 4) := b.isLt
  unfold readOut
  rw [dif_pos hb, Ops.linear_apply]
  have hf : flatIn (D := dh) m dh (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 4)) = xvec hdh m W 0 :=
    funext (rs_flat_stream hdh m W 0 4 rfl (by omega) (by omega))
  rw [show (flatIn (D := dh) m ((Rs dh hdh).dI ((Rs dh hdh).mat 4)) (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 4)))
      = xvec hdh m W 0 from hf]
  simp only [wblk, div_eq_mul_inv, one_mul]
  rfl

/-- Key of position 1. -/
lemma rs_k1 (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ) (j : Fin m) (b : Fin dh) :
    bvars (Rs dh hdh) m W 9 j ⟨5, by omega⟩ b
      = (∑ i : Fin (m * dh), W ⟨(Rs dh hdh).mat 5, finProdFinEquiv (j, b), i⟩ * xvec hdh m W 1 i)
        / Real.sqrt ((m * dh : ℕ) : ℝ) := by
  rw [bvars_col _ m W (by omega : 5 < 9) j]
  unfold bnext
  simp only [rs_tr_false hdh (by omega : 5 < 8), Bool.false_eq_true, if_false]
  have hb : (b : ℕ) < (Rs dh hdh).dO ((Rs dh hdh).mat 5) := b.isLt
  unfold readOut
  rw [dif_pos hb, Ops.linear_apply]
  have hf : flatIn (D := dh) m dh (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 5)) = xvec hdh m W 1 :=
    funext (rs_flat_stream hdh m W 1 5 rfl (by omega) (by omega))
  rw [show (flatIn (D := dh) m ((Rs dh hdh).dI ((Rs dh hdh).mat 5)) (binp (Rs dh hdh) m (bvars (Rs dh hdh) m W 5)))
      = xvec hdh m W 1 from hf]
  simp only [wblk, div_eq_mul_inv, one_mul]
  rfl

end Rows

section GS
variable {n : ℕ}

/-- Euclidean inner product on `Fin n → ℝ`. -/
def ipv (a b : Fin n → ℝ) : ℝ := ∑ i, a i * b i

/-- Gram-Schmidt of two vectors (zero convention): u0 = x0 / |x0|, w = x1 - <x1, u0> u0, u1 = w / |w|. -/
def gsU0 (x0 : Fin n → ℝ) : Fin n → ℝ := fun i => x0 i / Real.sqrt (ipv x0 x0)
def gsC (x0 x1 : Fin n → ℝ) : ℝ := ipv x1 (gsU0 x0)
def gsW (x0 x1 : Fin n → ℝ) : Fin n → ℝ := fun i => x1 i - gsC x0 x1 * gsU0 x0 i
def gsU1 (x0 x1 : Fin n → ℝ) : Fin n → ℝ := fun i => gsW x0 x1 i / Real.sqrt (ipv (gsW x0 x1) (gsW x0 x1))

lemma ipv_comm (a b : Fin n → ℝ) : ipv a b = ipv b a := by
  unfold ipv; exact Finset.sum_congr rfl fun i _ => mul_comm _ _

lemma ipv_nonneg (a : Fin n → ℝ) : 0 ≤ ipv a a := Finset.sum_nonneg fun i _ => mul_self_nonneg _

lemma ipv_u0_u0 {x0 : Fin n → ℝ} (h : 0 < ipv x0 x0) : ipv (gsU0 x0) (gsU0 x0) = 1 := by
  unfold ipv gsU0
  have hs : 0 < Real.sqrt (ipv x0 x0) := Real.sqrt_pos.2 h
  have : ∀ i, x0 i / Real.sqrt (ipv x0 x0) * (x0 i / Real.sqrt (ipv x0 x0)) = x0 i * x0 i / ipv x0 x0 := by
    intro i
    rw [div_mul_div_comm, Real.mul_self_sqrt h.le]
  simp_rw [this]
  rw [← Finset.sum_div]
  exact div_self h.ne'

lemma ipv_u0_w {x0 : Fin n → ℝ} (x1 : Fin n → ℝ) (h : 0 < ipv x0 x0) : ipv (gsU0 x0) (gsW x0 x1) = 0 := by
  have h1 := ipv_u0_u0 h
  have : ipv (gsU0 x0) (gsW x0 x1) = ipv (gsU0 x0) x1 - gsC x0 x1 * ipv (gsU0 x0) (gsU0 x0) := by
    unfold ipv gsW
    simp only [mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [this, h1, mul_one, ipv_comm (gsU0 x0) x1]
  unfold gsC
  ring

lemma ipv_u1_u1 {x0 x1 : Fin n → ℝ} (h : 0 < ipv (gsW x0 x1) (gsW x0 x1)) :
    ipv (gsU1 x0 x1) (gsU1 x0 x1) = 1 := by
  unfold ipv gsU1
  have hs : 0 < Real.sqrt (ipv (gsW x0 x1) (gsW x0 x1)) := Real.sqrt_pos.2 h
  have : ∀ i, gsW x0 x1 i / Real.sqrt (ipv (gsW x0 x1) (gsW x0 x1)) * (gsW x0 x1 i / Real.sqrt (ipv (gsW x0 x1) (gsW x0 x1)))
      = gsW x0 x1 i * gsW x0 x1 i / ipv (gsW x0 x1) (gsW x0 x1) := by
    intro i
    rw [div_mul_div_comm, Real.mul_self_sqrt h.le]
  simp_rw [this]
  rw [← Finset.sum_div]
  exact div_self h.ne'

lemma ipv_u0_u1 {x0 x1 : Fin n → ℝ} (h0 : 0 < ipv x0 x0) : ipv (gsU0 x0) (gsU1 x0 x1) = 0 := by
  have h := ipv_u0_w x1 h0
  have e : ∀ i, gsU0 x0 i * gsU1 x0 x1 i
      = gsU0 x0 i * gsW x0 x1 i / Real.sqrt (ipv (gsW x0 x1) (gsW x0 x1)) := fun i => by
    unfold gsU1
    ring
  calc ipv (gsU0 x0) (gsU1 x0 x1) = ∑ i, gsU0 x0 i * gsU1 x0 x1 i := rfl
    _ = ∑ i, gsU0 x0 i * gsW x0 x1 i / Real.sqrt (ipv (gsW x0 x1) (gsW x0 x1)) := Finset.sum_congr rfl fun i _ => e i
    _ = (∑ i, gsU0 x0 i * gsW x0 x1 i) / Real.sqrt (ipv (gsW x0 x1) (gsW x0 x1)) := (Finset.sum_div _ _ _).symm
    _ = 0 := by
        have : (∑ i, gsU0 x0 i * gsW x0 x1 i) = 0 := h
        rw [this, zero_div]

lemma x0_eq {x0 : Fin n → ℝ} (h : 0 < ipv x0 x0) (i : Fin n) : x0 i = Real.sqrt (ipv x0 x0) * gsU0 x0 i := by
  unfold gsU0
  have hs : 0 < Real.sqrt (ipv x0 x0) := Real.sqrt_pos.2 h
  field_simp

lemma x1_eq {x0 x1 : Fin n → ℝ} (h : 0 < ipv (gsW x0 x1) (gsW x0 x1)) (i : Fin n) :
    x1 i = gsC x0 x1 * gsU0 x0 i + Real.sqrt (ipv (gsW x0 x1) (gsW x0 x1)) * gsU1 x0 x1 i := by
  unfold gsU1
  have hs : 0 < Real.sqrt (ipv (gsW x0 x1) (gsW x0 x1)) := Real.sqrt_pos.2 h
  have : Real.sqrt (ipv (gsW x0 x1) (gsW x0 x1)) * (gsW x0 x1 i / Real.sqrt (ipv (gsW x0 x1) (gsW x0 x1))) = gsW x0 x1 i := by
    field_simp
  rw [this]
  unfold gsW
  ring

lemma gsC_eq (x0 x1 : Fin n → ℝ) : gsC x0 x1 = ipv x0 x1 / Real.sqrt (ipv x0 x0) := by
  have e : ∀ i, x1 i * gsU0 x0 i = x0 i * x1 i / Real.sqrt (ipv x0 x0) := fun i => by
    unfold gsU0
    ring
  calc gsC x0 x1 = ∑ i, x1 i * gsU0 x0 i := rfl
    _ = ∑ i, x0 i * x1 i / Real.sqrt (ipv x0 x0) := Finset.sum_congr rfl fun i _ => e i
    _ = (∑ i, x0 i * x1 i) / Real.sqrt (ipv x0 x0) := (Finset.sum_div _ _ _).symm

lemma gsC_sq {x0 : Fin n → ℝ} (x1 : Fin n → ℝ) (h : 0 < ipv x0 x0) :
    gsC x0 x1 ^ 2 = (ipv x0 x1) ^ 2 / ipv x0 x0 := by
  rw [gsC_eq, div_pow, Real.sq_sqrt h.le]

lemma ipv_w {x0 : Fin n → ℝ} (x1 : Fin n → ℝ) (h : 0 < ipv x0 x0) :
    ipv (gsW x0 x1) (gsW x0 x1) = ipv x1 x1 - (ipv x0 x1) ^ 2 / ipv x0 x0 := by
  have e : ipv (gsW x0 x1) (gsW x0 x1)
      = ipv x1 x1 - 2 * gsC x0 x1 * ipv x1 (gsU0 x0) + gsC x0 x1 ^ 2 * ipv (gsU0 x0) (gsU0 x0) := by
    have e1 : ∀ i, gsW x0 x1 i * gsW x0 x1 i
        = x1 i * x1 i - 2 * gsC x0 x1 * (x1 i * gsU0 x0 i) + gsC x0 x1 ^ 2 * (gsU0 x0 i * gsU0 x0 i) := fun i => by
      unfold gsW
      ring
    calc ipv (gsW x0 x1) (gsW x0 x1) = ∑ i, gsW x0 x1 i * gsW x0 x1 i := rfl
      _ = ∑ i, (x1 i * x1 i - 2 * gsC x0 x1 * (x1 i * gsU0 x0 i) + gsC x0 x1 ^ 2 * (gsU0 x0 i * gsU0 x0 i)) :=
          Finset.sum_congr rfl fun i _ => e1 i
      _ = _ := by
          rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
          rfl
  rw [e, ipv_u0_u0 h]
  have h1 : ipv x1 (gsU0 x0) = gsC x0 x1 := rfl
  rw [h1, mul_one]
  have := gsC_sq x1 h
  nlinarith [this]

/-- The Cholesky coefficients of the Gram matrix [[g00, g01], [g01, g11]] (lower triangular L with L L^T = G). -/
def chol00 (g00 : ℝ) : ℝ := Real.sqrt g00
def chol10 (g00 g01 : ℝ) : ℝ := g01 / Real.sqrt g00
def chol11 (g00 g01 g11 : ℝ) : ℝ := Real.sqrt (g11 - g01 ^ 2 / g00)

lemma gs_chol00 {x0 : Fin n → ℝ} (hn : 0 < n) :
    Real.sqrt (ipv x0 x0) / Real.sqrt n = chol00 (ipv x0 x0 / n) := by
  unfold chol00
  rw [Real.sqrt_div (ipv_nonneg x0)]

lemma gs_chol10 {x0 : Fin n → ℝ} (x1 : Fin n → ℝ) (hn : 0 < n) (h : 0 < ipv x0 x0) :
    gsC x0 x1 / Real.sqrt n = chol10 (ipv x0 x0 / n) (ipv x0 x1 / n) := by
  unfold chol10
  rw [gsC_eq, Real.sqrt_div h.le]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have h1 : 0 < Real.sqrt (ipv x0 x0) := Real.sqrt_pos.2 h
  have h2 : 0 < Real.sqrt n := Real.sqrt_pos.2 hn'
  have h3 : Real.sqrt (n : ℝ) ^ 2 = n := Real.sq_sqrt hn'.le
  field_simp
  rw [h3]

lemma gs_chol11 {x0 : Fin n → ℝ} (x1 : Fin n → ℝ) (hn : 0 < n) (h : 0 < ipv x0 x0) :
    Real.sqrt (ipv (gsW x0 x1) (gsW x0 x1)) / Real.sqrt n
      = chol11 (ipv x0 x0 / n) (ipv x0 x1 / n) (ipv x1 x1 / n) := by
  unfold chol11
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have e : ipv x1 x1 / n - (ipv x0 x1 / n) ^ 2 / (ipv x0 x0 / n) = ipv (gsW x0 x1) (gsW x0 x1) / n := by
    rw [ipv_w x1 h]
    field_simp
  rw [e, Real.sqrt_div (ipv_nonneg _)]

/-- A normalised pairing of a (Gaussian) coefficient vector with a stream vector. -/
def rowOf (Zs x : Fin n → ℝ) : ℝ := (∑ i, Zs i * x i) / Real.sqrt n

lemma rowOf_x0 {x0 : Fin n → ℝ} (hn : 0 < n) (h : 0 < ipv x0 x0) (Zs : Fin n → ℝ) :
    rowOf Zs x0 = chol00 (ipv x0 x0 / n) * ∑ i, Zs i * gsU0 x0 i := by
  rw [← gs_chol00 hn]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have h2 : 0 < Real.sqrt n := Real.sqrt_pos.2 hn'
  unfold rowOf
  have e : ∑ i, Zs i * x0 i = Real.sqrt (ipv x0 x0) * ∑ i, Zs i * gsU0 x0 i := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by rw [x0_eq h i]; ring
  rw [e]
  field_simp

lemma rowOf_x1 {x0 : Fin n → ℝ} (x1 : Fin n → ℝ) (hn : 0 < n) (h0 : 0 < ipv x0 x0)
    (h1 : 0 < ipv (gsW x0 x1) (gsW x0 x1)) (Zs : Fin n → ℝ) :
    rowOf Zs x1 = chol10 (ipv x0 x0 / n) (ipv x0 x1 / n) * (∑ i, Zs i * gsU0 x0 i)
      + chol11 (ipv x0 x0 / n) (ipv x0 x1 / n) (ipv x1 x1 / n) * ∑ i, Zs i * gsU1 x0 x1 i := by
  rw [← gs_chol10 x1 hn h0, ← gs_chol11 x1 hn h0]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have h2 : 0 < Real.sqrt n := Real.sqrt_pos.2 hn'
  unfold rowOf
  have e : ∑ i, Zs i * x1 i = gsC x0 x1 * (∑ i, Zs i * gsU0 x0 i)
      + Real.sqrt (ipv (gsW x0 x1) (gsW x0 x1)) * ∑ i, Zs i * gsU1 x0 x1 i := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [x1_eq h1 i]; ring
  rw [e]
  field_simp

end GS

section CG

variable {dh n : ℕ}

/-- Orthonormal coefficient rows give iid N(0, 1) coordinates. -/
lemma map_orth_family {A ι : Type*} [Fintype A] [DecidableEq A] [Fintype ι] [DecidableEq ι] (U : ι → A → ℝ)
    (hU : ∀ i j, ∑ a, U i a * U j a = if i = j then 1 else 0) :
    (stdG A).map (fun (x : A → ℝ) (i : ι) => ∑ a, U i a * x a) = stdG ι := by
  let L : (A → ℝ) →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun x i => ∑ a, U i a * x a
      map_add' := fun x y => by
        funext i
        simp [mul_add, Finset.sum_add_distrib]
      map_smul' := fun c x => by
        funext i
        simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
        exact Finset.sum_congr rfl fun a _ => by ring }
  have hcoef : ∀ i a, coefOf L i a = U i a := by
    intro i a
    simp only [coefOf, L, LinearMap.coe_mk, AddHom.coe_mk]
    rw [Finset.sum_eq_single a]
    · simp
    · intro b _ hb
      simp [Pi.single_apply, hb]
    · intro h
      exact absurd (Finset.mem_univ _) h
  exact map_linear_orthonormal L (fun i j => by simp_rw [hcoef]; exact hU i j)

/-- The index of the Gaussian array: (query/key, channel, stream coordinate). -/
abbrev Jt (dh n : ℕ) : Type := Fin 2 × Fin dh × Fin n

def mqOf (r : Fin 4) : Fin 2 := ⟨r.val / 2, by omega⟩
def ppOf (r : Fin 4) : Fin 2 := ⟨r.val % 2, by omega⟩

/-- The coefficient rows: row (r, b) is the orthonormal vector u_(r mod 2) placed on the weights (r div 2, b, ·). -/
def zetaFam (u : Fin 2 → Fin n → ℝ) : Fin 4 × Fin dh → Jt dh n → ℝ :=
  fun rb a => if a.1 = mqOf rb.1 ∧ a.2.1 = rb.2 then u (ppOf rb.1) a.2.2 else 0

lemma fin4_eq_iff (r r' : Fin 4) : r = r' ↔ mqOf r = mqOf r' ∧ ppOf r = ppOf r' := by
  unfold mqOf ppOf
  simp only [Fin.mk.injEq, Fin.ext_iff]
  omega

lemma zetaFam_orth (u : Fin 2 → Fin n → ℝ) (hu : ∀ p p', ipv (u p) (u p') = if p = p' then 1 else 0)
    (rb rb' : Fin 4 × Fin dh) :
    ∑ a, zetaFam u rb a * zetaFam u rb' a = if rb = rb' then 1 else 0 := by
  obtain ⟨r, b⟩ := rb
  obtain ⟨r', b'⟩ := rb'
  have key : ∑ a, zetaFam u (r, b) a * zetaFam u (r', b') a
      = if mqOf r = mqOf r' ∧ b = b' then ipv (u (ppOf r)) (u (ppOf r')) else 0 := by
    unfold zetaFam ipv
    rw [Fintype.sum_prod_type]
    simp only [Fintype.sum_prod_type]
    simp only [ite_and, mul_ite, ite_mul, mul_zero, zero_mul]
    by_cases h1 : mqOf r = mqOf r'
    · by_cases h2 : b = b'
      · simp [h1, h2]
      · simp [h1, h2]
        intro e
        exact absurd e.symm h2
    · simp [h1]
      intro e
      exact absurd e.symm h1
  rw [key]
  by_cases hr : mqOf r = mqOf r' ∧ b = b'
  · rw [if_pos hr, hu]
    have : (ppOf r = ppOf r') ↔ ((r, b) = (r', b')) := by
      rw [Prod.mk.injEq, fin4_eq_iff]
      tauto
    by_cases hp : ppOf r = ppOf r'
    · rw [if_pos hp, if_pos (this.1 hp)]
    · rw [if_neg hp, if_neg (fun h => hp (this.2 h))]
  · rw [if_neg hr, if_neg]
    intro h
    apply hr
    rw [Prod.mk.injEq] at h
    exact ⟨(fin4_eq_iff _ _).1 h.1 |>.1, h.2⟩


/-- The Gaussian coordinates: the pairing of the weights with the orthonormal vectors. -/
def zeta (u : Fin 2 → Fin n → ℝ) (Z : Jt dh n → ℝ) : Fin 4 × Fin dh → ℝ := fun rb => ∑ a, zetaFam u rb a * Z a

lemma measurable_zeta (u : Fin 2 → Fin n → ℝ) : Measurable (zeta (dh := dh) u) :=
  measurable_pi_iff.2 fun rb => Finset.measurable_sum _ fun a _ => (measurable_pi_apply a).const_mul _

lemma zeta_eq (u : Fin 2 → Fin n → ℝ) (Z : Jt dh n → ℝ) (r : Fin 4) (b : Fin dh) :
    zeta u Z (r, b) = ∑ i, Z (mqOf r, b, i) * u (ppOf r) i := by
  unfold zeta zetaFam
  rw [Fintype.sum_prod_type]
  simp only [Fintype.sum_prod_type]
  simp only [ite_and, ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  simp [mul_comm]

/-- The rows of the queries and keys at fixed Gaussian weights Z and stream vectors x. -/
def rowsFrom (Z : Jt dh n → ℝ) (x : Fin 2 → Fin n → ℝ) :
    (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) :=
  (fun p b => rowOf (fun i => Z (0, b, i)) (x p), fun p b => rowOf (fun i => Z (1, b, i)) (x p))

/-- The rows as a lower-triangular combination of the Gaussian coordinates. -/
def asm (c00 c10 c11 : ℝ) (ζ : Fin 4 × Fin dh → ℝ) : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) :=
  (fun p b => if p = 0 then c00 * ζ (0, b) else c10 * ζ (0, b) + c11 * ζ (1, b),
   fun p b => if p = 0 then c00 * ζ (2, b) else c10 * ζ (2, b) + c11 * ζ (3, b))

lemma rowsFrom_eq_asm {x0 x1 : Fin n → ℝ} (hn : 0 < n) (h0 : 0 < ipv x0 x0)
    (h1 : 0 < ipv (gsW x0 x1) (gsW x0 x1)) (Z : Jt dh n → ℝ) :
    rowsFrom Z ![x0, x1] = asm (chol00 (ipv x0 x0 / n)) (chol10 (ipv x0 x0 / n) (ipv x0 x1 / n))
      (chol11 (ipv x0 x0 / n) (ipv x0 x1 / n) (ipv x1 x1 / n)) (zeta ![gsU0 x0, gsU1 x0 x1] Z) := by
  have z0 : ∀ (mq : Fin 2) (r : Fin 4) (b : Fin dh), mqOf r = mq → ppOf r = 0 →
      ∑ i, Z (mq, b, i) * gsU0 x0 i = zeta ![gsU0 x0, gsU1 x0 x1] Z (r, b) := by
    intro mq r b hmq hpp
    rw [zeta_eq, hmq, hpp]
    rfl
  have z1 : ∀ (mq : Fin 2) (r : Fin 4) (b : Fin dh), mqOf r = mq → ppOf r = 1 →
      ∑ i, Z (mq, b, i) * gsU1 x0 x1 i = zeta ![gsU0 x0, gsU1 x0 x1] Z (r, b) := by
    intro mq r b hmq hpp
    rw [zeta_eq, hmq, hpp]
    rfl
  refine Prod.ext (funext fun p => funext fun b => ?_) (funext fun p => funext fun b => ?_)
  · fin_cases p
    · show rowOf (fun i => Z (0, b, i)) x0 = _
      rw [rowOf_x0 hn h0, z0 0 0 b rfl rfl]
      simp [asm]
    · show rowOf (fun i => Z (0, b, i)) x1 = _
      rw [rowOf_x1 x1 hn h0 h1, z0 0 0 b rfl rfl, z1 0 1 b rfl rfl]
      simp [asm]
  · fin_cases p
    · show rowOf (fun i => Z (1, b, i)) x0 = _
      rw [rowOf_x0 hn h0, z0 1 2 b rfl rfl]
      simp [asm]
    · show rowOf (fun i => Z (1, b, i)) x1 = _
      rw [rowOf_x1 x1 hn h0 h1, z0 1 2 b rfl rfl, z1 1 3 b rfl rfl]
      simp [asm]

/-- **Conditional Gaussian representation.** For a fixed pair of stream vectors with nonsingular Gram, the Gaussian
    integral of a function of the query and key rows (fresh matrices applied to the stream vectors) is the integral over
    iid N(0, 1) coordinates of the same function of the Cholesky-mixed coordinates: the rows are N(0, G) with G the
    stream Gram, independent over channels and over queries and keys. -/
theorem cond_gauss {x0 x1 : Fin n → ℝ} (hn : 0 < n) (h0 : 0 < ipv x0 x0)
    (h1 : 0 < ipv (gsW x0 x1) (gsW x0 x1))
    (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Measurable H) :
    ∫ Z, H (rowsFrom Z ![x0, x1]) ∂(stdG (Jt dh n))
      = ∫ ζ, H (asm (chol00 (ipv x0 x0 / n)) (chol10 (ipv x0 x0 / n) (ipv x0 x1 / n))
          (chol11 (ipv x0 x0 / n) (ipv x0 x1 / n) (ipv x1 x1 / n)) ζ) ∂(stdG (Fin 4 × Fin dh)) := by
  set u : Fin 2 → Fin n → ℝ := ![gsU0 x0, gsU1 x0 x1] with hu
  have huo : ∀ p p', ipv (u p) (u p') = if p = p' then 1 else 0 := by
    intro p p'
    fin_cases p <;> fin_cases p'
    · exact ipv_u0_u0 h0
    · exact ipv_u0_u1 h0
    · rw [ipv_comm]
      exact ipv_u0_u1 h0
    · exact ipv_u1_u1 h1
  have hlaw : (stdG (Jt dh n)).map (zeta u) = stdG (Fin 4 × Fin dh) := by
    have := map_orth_family (zetaFam (dh := dh) u) (fun i j => zetaFam_orth u huo i j)
    exact this
  have hmeasasm : Measurable (fun ζ : Fin 4 × Fin dh → ℝ => H (asm (chol00 (ipv x0 x0 / n))
      (chol10 (ipv x0 x0 / n) (ipv x0 x1 / n)) (chol11 (ipv x0 x0 / n) (ipv x0 x1 / n) (ipv x1 x1 / n)) ζ)) := by
    refine hH.comp ?_
    refine Measurable.prodMk ?_ ?_
    · refine measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun b => ?_
      fin_cases p
      · exact (measurable_pi_apply _).const_mul _
      · exact (((measurable_pi_apply _).const_mul _).add ((measurable_pi_apply _).const_mul _))
    · refine measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun b => ?_
      fin_cases p
      · exact (measurable_pi_apply _).const_mul _
      · exact (((measurable_pi_apply _).const_mul _).add ((measurable_pi_apply _).const_mul _))
  rw [← hlaw, integral_map (measurable_zeta u).aemeasurable hmeasasm.aestronglyMeasurable]
  refine integral_congr_ae (Eventually.of_forall fun Z => ?_)
  show H (rowsFrom Z ![x0, x1]) = H (asm _ _ _ (zeta u Z))
  rw [rowsFrom_eq_asm hn h0 h1]

end CG


section Joint

variable {dh : ℕ} (hdh : 0 < dh) (m : ℕ)

/-- The weight of the Gaussian array: (query/key, channel, stream coordinate) of head j. -/
def idxZ (j : Fin m) : Jt dh (m * dh) → DIdx (Rs dh hdh) m := fun x =>
  if x.1 = 0 then ⟨(Rs dh hdh).mat 2, finProdFinEquiv (j, x.2.1), x.2.2⟩
  else ⟨(Rs dh hdh).mat 4, finProdFinEquiv (j, x.2.1), x.2.2⟩

lemma idxZ_zero (j : Fin m) (b : Fin dh) (i : Fin (m * dh)) :
    idxZ hdh m j (0, b, i) = ⟨(Rs dh hdh).mat 2, finProdFinEquiv (j, b), i⟩ := by
  simp [idxZ]

lemma idxZ_one (j : Fin m) (b : Fin dh) (i : Fin (m * dh)) :
    idxZ hdh m j (1, b, i) = ⟨(Rs dh hdh).mat 4, finProdFinEquiv (j, b), i⟩ := by
  simp [idxZ]

lemma rs_mat2 : (((Rs dh hdh).mat 2 : Fin (Rs dh hdh).M) : ℕ) = 2 := rfl
lemma rs_mat3 : (((Rs dh hdh).mat 3 : Fin (Rs dh hdh).M) : ℕ) = 2 := rfl
lemma rs_mat4 : (((Rs dh hdh).mat 4 : Fin (Rs dh hdh).M) : ℕ) = 3 := rfl
lemma rs_mat5 : (((Rs dh hdh).mat 5 : Fin (Rs dh hdh).M) : ℕ) = 3 := rfl
lemma rs_mat0 : (((Rs dh hdh).mat 0 : Fin (Rs dh hdh).M) : ℕ) = 0 := rfl
lemma rs_mat1 : (((Rs dh hdh).mat 1 : Fin (Rs dh hdh).M) : ℕ) = 1 := rfl

lemma idxZ_injective (j : Fin m) : Function.Injective (idxZ hdh m j) := by
  rintro ⟨mq, b, i⟩ ⟨mq', b', i'⟩ h
  by_cases h0 : mq = 0 <;> by_cases h0' : mq' = 0
  · subst h0 h0'
    rw [idxZ_zero, idxZ_zero] at h
    simp only [Sigma.mk.inj_iff, heq_eq_eq, Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at h
    obtain ⟨h1, h2⟩ := Prod.mk.inj h.2
    have hb := (Prod.mk.inj (finProdFinEquiv.injective h1)).2
    simp [hb, h2]
  · subst h0
    rw [Fin.eq_one_of_ne_zero mq' h0'] at h
    rw [idxZ_zero, idxZ_one] at h
    have := congrArg (fun a : DIdx (Rs dh hdh) m => (a.1 : ℕ)) h
    simp only [rs_mat2 hdh, rs_mat4 hdh] at this
    omega
  · subst h0'
    rw [Fin.eq_one_of_ne_zero mq h0] at h
    rw [idxZ_zero, idxZ_one] at h
    have := congrArg (fun a : DIdx (Rs dh hdh) m => (a.1 : ℕ)) h
    simp only [rs_mat2 hdh, rs_mat4 hdh] at this
    omega
  · rw [Fin.eq_one_of_ne_zero mq h0, Fin.eq_one_of_ne_zero mq' h0'] at h
    rw [idxZ_one, idxZ_one] at h
    simp only [Sigma.mk.inj_iff, heq_eq_eq, Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at h
    obtain ⟨h1, h2⟩ := Prod.mk.inj h.2
    have hb := (Prod.mk.inj (finProdFinEquiv.injective h1)).2
    rw [Fin.eq_one_of_ne_zero mq h0, Fin.eq_one_of_ne_zero mq' h0']
    simp [hb, h2]

lemma rs_dI_pos (w : Fin (Rs dh hdh).M) : 0 < (Rs dh hdh).dI w := by
  show 0 < trDI 2 dh w
  unfold trDI
  split_ifs <;> omega

/-- The weights summed into the normalised coordinates of the joint array: the stream coordinates (p, i) and the
    selected Gaussian weights of head j. -/
def Tset (j : Fin m) : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh) → Finset (DIdx (Rs dh hdh) m)
  | .inl (p, i) => (Finset.univ : Finset (Fin (m * (Rs dh hdh).dI ((Rs dh hdh).mat p)))).image
      (fun q => ⟨(Rs dh hdh).mat p, i, q⟩)
  | .inr x => {idxZ hdh m j x}

lemma Tset_inl_card (j : Fin m) (p : Fin 2) (i : Fin (m * dh)) :
    (Tset hdh m j (.inl (p, i))).card = m * (Rs dh hdh).dI ((Rs dh hdh).mat p) := by
  unfold Tset
  rw [Finset.card_image_of_injective _ (fun a b h => by
    simp only [Sigma.mk.inj_iff, heq_eq_eq] at h
    exact (Prod.mk.inj h.2).2)]
  simp

lemma Tset_card_pos (hm : 0 < m) (j : Fin m) (ι : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh)) :
    0 < (Tset hdh m j ι).card := by
  rcases ι with ⟨p, i⟩ | x
  · rw [Tset_inl_card]
    exact Nat.mul_pos hm (rs_dI_pos hdh _)
  · simp [Tset]

lemma mat_val_stream (p : Fin 2) : (((Rs dh hdh).mat p : Fin (Rs dh hdh).M) : ℕ) = p := by
  fin_cases p <;> rfl

lemma idxZ_mat_val (j : Fin m) (x : Jt dh (m * dh)) :
    (((idxZ hdh m j x).1 : Fin (Rs dh hdh).M) : ℕ) = if x.1 = 0 then 2 else 3 := by
  unfold idxZ
  split_ifs
  · exact rs_mat2 hdh
  · exact rs_mat4 hdh

lemma Tset_disjoint (j : Fin m) (ι ι' : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh)) (h : ι ≠ ι') :
    Disjoint (Tset hdh m j ι) (Tset hdh m j ι') := by
  rw [Finset.disjoint_left]
  intro a ha ha'
  rcases ι with ⟨p, i⟩ | x <;> rcases ι' with ⟨p', i'⟩ | x'
  · unfold Tset at ha ha'
    obtain ⟨q1, _, rfl⟩ := Finset.mem_image.1 ha
    obtain ⟨q2, _, h2⟩ := Finset.mem_image.1 ha'
    have hv := congrArg (fun a : DIdx (Rs dh hdh) m => (((a.1 : Fin (Rs dh hdh).M) : ℕ), ((a.2.1 : ℕ)))) h2
    simp only [mat_val_stream hdh, Prod.mk.injEq] at hv
    have hp : p = p' := Fin.ext hv.1.symm
    subst hp
    exact h (by rw [Sum.inl.injEq, Prod.mk.injEq]; exact ⟨rfl, Fin.ext hv.2.symm⟩)
  · unfold Tset at ha ha'
    obtain ⟨q1, _, rfl⟩ := Finset.mem_image.1 ha
    rw [Finset.mem_singleton] at ha'
    have h1 := congrArg (fun a : DIdx (Rs dh hdh) m => ((a.1 : Fin (Rs dh hdh).M) : ℕ)) ha'
    simp only [mat_val_stream hdh, idxZ_mat_val] at h1
    have := p.isLt
    split_ifs at h1 <;> omega
  · unfold Tset at ha ha'
    obtain ⟨q1, _, rfl⟩ := Finset.mem_image.1 ha'
    rw [Finset.mem_singleton] at ha
    have h1 := congrArg (fun a : DIdx (Rs dh hdh) m => ((a.1 : Fin (Rs dh hdh).M) : ℕ)) ha
    simp only [mat_val_stream hdh, idxZ_mat_val] at h1
    have := p'.isLt
    split_ifs at h1 <;> omega
  · unfold Tset at ha ha'
    rw [Finset.mem_singleton] at ha ha'
    exact h (by rw [Sum.inr.injEq]; exact idxZ_injective hdh m j (ha.symm.trans ha'))

lemma xvec_eq_sum (W : DIdx (Rs dh hdh) m → ℝ) (p : Fin 2) (i : Fin (m * dh)) :
    xvec hdh m W p i = (∑ q : Fin (m * (Rs dh hdh).dI ((Rs dh hdh).mat p)), W ⟨(Rs dh hdh).mat p, i, q⟩)
      / Real.sqrt ((m * (Rs dh hdh).dI ((Rs dh hdh).mat p) : ℕ) : ℝ) := by
  unfold xvec
  rw [rs_stream hdh m W p _ _]
  have hrow : (finProdFinEquiv ((finProdFinEquiv.symm i).1, (finProdFinEquiv.symm i).2) :
      Fin (m * (Rs dh hdh).dO ((Rs dh hdh).mat p))) = i :=
    Fin.ext (by simp only [finProdFinEquiv_apply_val, Equiv.apply_symm_apply]; exact Nat.mod_add_div _ _)
  refine congrArg (· / _) (Finset.sum_congr rfl fun q _ => ?_)
  rw [hrow]

/-- The stream coordinates and the selected Gaussian weights of head j. -/
def Theta (j : Fin m) (W : DIdx (Rs dh hdh) m → ℝ) :
    (Fin 2 × Fin (m * dh) → ℝ) × (Jt dh (m * dh) → ℝ) :=
  (fun pi => xvec hdh m W pi.1 pi.2, fun x => W (idxZ hdh m j x))

lemma Theta_eq (hm : 0 < m) (j : Fin m) (W : DIdx (Rs dh hdh) m → ℝ) :
    Theta hdh m j W = MeasurableEquiv.sumPiEquivProdPi (fun _ : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh) => ℝ)
      (fun ι => (∑ a ∈ Tset hdh m j ι, W a) / Real.sqrt (Tset hdh m j ι).card) := by
  refine Prod.ext (funext fun pi => ?_) (funext fun x => ?_)
  · obtain ⟨p, i⟩ := pi
    show xvec hdh m W p i = (∑ a ∈ Tset hdh m j (.inl (p, i)), W a) / Real.sqrt (Tset hdh m j (.inl (p, i))).card
    rw [Tset_inl_card, xvec_eq_sum]
    congr 1
    unfold Tset
    rw [Finset.sum_image (fun a _ b _ h => by
      simp only [Sigma.mk.inj_iff, heq_eq_eq] at h
      exact (Prod.mk.inj h.2).2)]
  · show W (idxZ hdh m j x) = (∑ a ∈ Tset hdh m j (.inr x), W a) / Real.sqrt (Tset hdh m j (.inr x)).card
    simp [Tset]

/-- **The stream coordinates and the Gaussian weights of a head are independent iid N(0, 1) arrays.** -/
theorem rs_joint_law (hm : 0 < m) (j : Fin m) :
    (denseLaw (Rs dh hdh) m).map (Theta hdh m j)
      = (stdG (Fin 2 × Fin (m * dh))).prod (stdG (Jt dh (m * dh))) := by
  have h1 := map_sel_sum_var (A := DIdx (Rs dh hdh) m) (ι := (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh))
    (Tset hdh m j) (Tset_card_pos hdh m hm j) (Tset_disjoint hdh m j)
  have hflat : Measurable (fun (x : DIdx (Rs dh hdh) m → ℝ) (ι : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh)) =>
      (∑ a ∈ Tset hdh m j ι, x a) / Real.sqrt (Tset hdh m j ι).card) :=
    measurable_pi_iff.2 fun ι => (Finset.measurable_sum _ fun a _ => measurable_pi_apply a).div_const _
  have hsplit : MeasurePreserving
      (MeasurableEquiv.sumPiEquivProdPi (fun _ : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh) => ℝ))
      (stdG ((Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh))) ((stdG (Fin 2 × Fin (m * dh))).prod (stdG (Jt dh (m * dh)))) :=
    measurePreserving_sumPiEquivProdPi (X := fun _ : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh) => ℝ)
      (fun _ => gaussianReal 0 1)
  have e : Theta hdh m j = (MeasurableEquiv.sumPiEquivProdPi (fun _ : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh) => ℝ)) ∘
      (fun (x : DIdx (Rs dh hdh) m → ℝ) (ι : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh)) =>
        (∑ a ∈ Tset hdh m j ι, x a) / Real.sqrt (Tset hdh m j ι).card) := by
    funext W
    exact Theta_eq hdh m hm j W
  rw [e, ← Measure.map_map hsplit.measurable hflat]
  have hd : denseLaw (Rs dh hdh) m = stdG (DIdx (Rs dh hdh) m) := rfl
  rw [hd, h1, hsplit.map_eq]

/-- The two stream vectors of a stream-coordinate array. -/
def xs {n : ℕ} (X : Fin 2 × Fin n → ℝ) : Fin 2 → Fin n → ℝ := ![fun i => X (0, i), fun i => X (1, i)]

/-- The query and key rows (positions 0, 1) of a block of the program. -/
def qkRows (r : Fin 9 → Fin dh → ℝ) : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) :=
  (fun p b => r ⟨2 + (p : ℕ), by omega⟩ b, fun p b => r ⟨4 + (p : ℕ), by omega⟩ b)

lemma rs_rows (j : Fin m) (W : DIdx (Rs dh hdh) m → ℝ) :
    qkRows (bvars (Rs dh hdh) m W 9 j) = rowsFrom (Theta hdh m j W).2 (xs (Theta hdh m j W).1) := by
  have hx : ∀ p : Fin 2, xs (Theta hdh m j W).1 p = xvec hdh m W p := by
    intro p
    fin_cases p <;> rfl
  refine Prod.ext (funext fun p => funext fun b => ?_) (funext fun p => funext fun b => ?_)
  · fin_cases p
    · show bvars (Rs dh hdh) m W 9 j ⟨2, by omega⟩ b = rowOf _ _
      rw [rs_q0 hdh m W j b]
      unfold rowOf
      rw [hx]
      simp only [Theta, idxZ_zero]
      rfl
    · show bvars (Rs dh hdh) m W 9 j ⟨3, by omega⟩ b = rowOf _ _
      rw [rs_q1 hdh m W j b]
      unfold rowOf
      rw [hx]
      simp only [Theta, idxZ_zero]
      rfl
  · fin_cases p
    · show bvars (Rs dh hdh) m W 9 j ⟨4, by omega⟩ b = rowOf _ _
      rw [rs_k0 hdh m W j b]
      unfold rowOf
      rw [hx]
      simp only [Theta, idxZ_one]
      rfl
    · show bvars (Rs dh hdh) m W 9 j ⟨5, by omega⟩ b = rowOf _ _
      rw [rs_k1 hdh m W j b]
      unfold rowOf
      rw [hx]
      simp only [Theta, idxZ_one]
      rfl

lemma continuous_xs {n : ℕ} (p : Fin 2) (i : Fin n) : Continuous (fun X : Fin 2 × Fin n → ℝ => xs X p i) := by
  fin_cases p <;> exact continuous_apply _

lemma continuous_rowsFrom {n : ℕ} :
    Continuous (fun x : (Jt dh n → ℝ) × (Fin 2 × Fin n → ℝ) => rowsFrom x.1 (xs x.2)) := by
  refine Continuous.prodMk ?_ ?_
  · refine continuous_pi fun p => continuous_pi fun b => ?_
    unfold rowOf
    refine Continuous.div_const (continuous_finsetSum _ fun i _ => Continuous.mul ?_ ?_) _
    · exact (continuous_apply _).comp continuous_fst
    · exact (continuous_xs p i).comp continuous_snd
  · refine continuous_pi fun p => continuous_pi fun b => ?_
    unfold rowOf
    refine Continuous.div_const (continuous_finsetSum _ fun i _ => Continuous.mul ?_ ?_) _
    · exact (continuous_apply _).comp continuous_fst
    · exact (continuous_xs p i).comp continuous_snd

lemma measurable_Theta (j : Fin m) : Measurable (Theta hdh m j) := by
  refine Measurable.prodMk ?_ ?_
  · refine measurable_pi_iff.2 fun pi => ?_
    show Measurable fun W : DIdx (Rs dh hdh) m → ℝ => xvec hdh m W pi.1 pi.2
    simp_rw [xvec_eq_sum]
    exact (Finset.measurable_sum _ fun q _ =>
      measurable_pi_apply (⟨(Rs dh hdh).mat pi.1, pi.2, q⟩ : DIdx (Rs dh hdh) m)).div_const _
  · exact measurable_pi_iff.2 fun x => measurable_pi_apply (idxZ hdh m j x)

/-- **One block of the random-stream program: stream coordinates outside, Gaussian coordinates inside.** -/
theorem rs_block_integral (hm : 0 < m) (j : Fin m)
    (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Continuous H) {B : ℝ} (hB : ∀ y, |H y| ≤ B) :
    ∫ W, H (qkRows (bvars (Rs dh hdh) m W 9 j)) ∂(denseLaw (Rs dh hdh) m)
      = ∫ X, ∫ Z, H (rowsFrom Z (xs X)) ∂(stdG (Jt dh (m * dh))) ∂(stdG (Fin 2 × Fin (m * dh))) := by
  haveI : IsProbabilityMeasure (stdG (Fin 2 × Fin (m * dh))) := by unfold stdG; infer_instance
  haveI : IsProbabilityMeasure (stdG (Jt dh (m * dh))) := by unfold stdG; infer_instance
  let G : (Fin 2 × Fin (m * dh) → ℝ) × (Jt dh (m * dh) → ℝ) → ℝ := fun x => H (rowsFrom x.2 (xs x.1))
  have hG : Continuous G := hH.comp (continuous_rowsFrom.comp (continuous_snd.prodMk continuous_fst))
  have e : ∀ W, H (qkRows (bvars (Rs dh hdh) m W 9 j)) = G (Theta hdh m j W) := fun W => by
    rw [rs_rows hdh m j W]
  simp_rw [e]
  rw [← integral_map (measurable_Theta hdh m j).aemeasurable hG.aestronglyMeasurable,
    show denseLaw (Rs dh hdh) m = stdG (DIdx (Rs dh hdh) m) from rfl]
  rw [show (stdG (DIdx (Rs dh hdh) m)) = denseLaw (Rs dh hdh) m from rfl, rs_joint_law hdh m hm j]
  have hi : Integrable G ((stdG (Fin 2 × Fin (m * dh))).prod (stdG (Jt dh (m * dh)))) :=
    Integrable.of_bound hG.aestronglyMeasurable B (Eventually.of_forall fun x => by
      rw [Real.norm_eq_abs]; exact hB _)
  exact integral_prod _ hi

end Joint

section Gram

variable {dh : ℕ}

/-- The empirical stream Gram entry. -/
def gram (n : ℕ) (p q : Fin 2) (X : Fin 2 × Fin n → ℝ) : ℝ := (∑ i, X (p, i) * X (q, i)) / n

lemma stream_array_law (n : ℕ) :
    (stdG (Fin 2 × Fin n)).map (fun (X : Fin 2 × Fin n → ℝ) (i : Fin n) (l : Fin 2) => X (l, i))
      = Limits.weightLaw n 2 := by
  have h1 : (stdG (Fin 2 × Fin n)).map (fun (X : Fin 2 × Fin n → ℝ) (a : Fin n × Fin 2) => X (a.2, a.1))
      = stdG (Fin n × Fin 2) :=
    stdG_map_comp (g := fun a : Fin n × Fin 2 => (a.2, a.1)) (fun a b h => by
      simp only [Prod.mk.injEq] at h
      exact Prod.ext h.2 h.1)
  have hm1 : Measurable (fun (X : Fin 2 × Fin n → ℝ) (a : Fin n × Fin 2) => X (a.2, a.1)) :=
    measurable_pi_iff.2 fun a => measurable_pi_apply _
  have hm2 : Measurable (fun (x : Fin n × Fin 2 → ℝ) (i : Fin n) (l : Fin 2) => x (i, l)) :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun l => measurable_pi_apply _
  have := Measure.map_map hm2 hm1 (μ := stdG (Fin 2 × Fin n))
  rw [h1, stdG_nested] at this
  exact this.symm

/-- **The stream Gram converges to the identity** (the stream coordinates are iid N(0, 1)). -/
theorem gram_cvp (hdh : 0 < dh) (p q : Fin 2) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun m : ℕ => (stdG (Fin 2 × Fin (m * dh))) {X | ε ≤ |gram (m * dh) p q X - if p = q then 1 else 0|})
      atTop (𝓝 0) := by
  have hf : PseudoLipschitz (fun u : Fin 2 → ℝ => u p * u q) _ _ :=
    PseudoLipschitz.mul' (pseudoLipschitz_coord p) (pseudoLipschitz_coord q)
  have hl := lln_rows hf ε hε
  rw [integral_coord_mul] at hl
  have hn : Tendsto (fun m : ℕ => m * dh) atTop atTop :=
    tendsto_atTop_mono (fun m => Nat.le_mul_of_pos_right m hdh) tendsto_id
  refine (hl.comp hn).congr' (Eventually.of_forall fun m => ?_)
  simp only [Function.comp]
  have hmeas : Measurable (fun (X : Fin 2 × Fin (m * dh) → ℝ) (i : Fin (m * dh)) (l : Fin 2) => X (l, i)) :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun l => measurable_pi_apply _
  rw [← stream_array_law (m * dh), Measure.map_apply hmeas]
  · congr 1
  · refine measurableSet_le measurable_const ?_
    refine Measurable.abs (Measurable.sub ?_ measurable_const)
    have hc : ∀ (i : Fin (m * dh)) (l : Fin 2), Measurable (fun E : Fin (m * dh) → Fin 2 → ℝ => E i l) :=
      fun i l => (measurable_pi_apply l).comp (measurable_pi_apply i)
    exact (Finset.measurable_sum _ fun i _ => (hc i p).mul (hc i q)).div_const _

end Gram

/-- Bounded convergence in probability implies convergence of expectations. -/
theorem integral_tendsto_of_cvp {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)] (μ : ∀ m, Measure (Ω m))
    [∀ m, IsProbabilityMeasure (μ m)] (f : ∀ m, Ω m → ℝ) (hmeas : ∀ m, Measurable (f m)) {B L : ℝ} (hB0 : 0 ≤ B)
    (hB : ∀ m ω, |f m ω| ≤ B) (hcvp : ∀ ε > 0, Tendsto (fun m => μ m {ω | ε ≤ |f m ω - L|}) atTop (𝓝 0)) :
    Tendsto (fun m => ∫ ω, f m ω ∂(μ m)) atTop (𝓝 L) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  set C : ℝ := B + |L| + 1 with hC
  have hCpos : 0 < C := by positivity
  have hpos : 0 < ε / (2 * C) := by positivity
  have h1 : ∀ᶠ m in atTop, (μ m {ω | ε / 2 ≤ |f m ω - L|}).toReal < ε / (2 * C) := by
    have := hcvp (ε / 2) (half_pos hε)
    filter_upwards [this.eventually (gt_mem_nhds (ENNReal.ofReal_pos.2 hpos))] with m hm
    exact ENNReal.toReal_lt_of_lt_ofReal hm
  obtain ⟨N, hN⟩ := eventually_atTop.1 h1
  refine ⟨N, fun m hm => ?_⟩
  rw [Real.dist_eq]
  set S : Set (Ω m) := {ω | ε / 2 ≤ |f m ω - L|} with hS
  have hSm : MeasurableSet S := measurableSet_le measurable_const (((hmeas m).sub measurable_const).abs)
  have hfi : Integrable (f m) (μ m) :=
    Integrable.of_bound (hmeas m).aestronglyMeasurable B (Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]; exact hB m ω)
  have hI : ∫ ω, f m ω ∂(μ m) - L = ∫ ω, (f m ω - L) ∂(μ m) := by
    rw [integral_sub hfi (integrable_const _)]
    simp
  have hpt : ∀ ω, |f m ω - L| ≤ ε / 2 + C * S.indicator (fun _ => (1 : ℝ)) ω := by
    intro ω
    by_cases h : ω ∈ S
    · rw [Set.indicator_of_mem h]
      have h1 := abs_sub (f m ω) L
      have h2 := hB m ω
      nlinarith [abs_nonneg L, abs_nonneg (f m ω - L)]
    · rw [Set.indicator_of_notMem h]
      simp only [hS, Set.mem_setOf_eq, not_le] at h
      linarith
  have hind : Integrable (fun ω => S.indicator (fun _ => (1 : ℝ)) ω) (μ m) :=
    (integrable_const (1 : ℝ)).indicator hSm
  have hint : ∫ ω, (ε / 2 + C * S.indicator (fun _ => (1 : ℝ)) ω) ∂(μ m) = ε / 2 + C * (μ m S).toReal := by
    rw [integral_add (integrable_const _) (hind.const_mul C), integral_const_mul, integral_indicator_const (1 : ℝ) hSm]
    simp [Measure.real]
  have hle : |∫ ω, (f m ω - L) ∂(μ m)| ≤ ∫ ω, |f m ω - L| ∂(μ m) := by
    simpa [Real.norm_eq_abs] using norm_integral_le_integral_norm (μ := μ m) (fun ω => f m ω - L)
  have hle2 : ∫ ω, |f m ω - L| ∂(μ m) ≤ ε / 2 + C * (μ m S).toReal := by
    rw [← hint]
    refine integral_mono (hfi.sub (integrable_const L)).abs ((integrable_const _).add (hind.const_mul C)) hpt
  have hbad := hN m hm
  rw [hI]
  calc |∫ ω, (f m ω - L) ∂(μ m)| ≤ ε / 2 + C * (μ m S).toReal := hle.trans hle2
    _ < ε / 2 + C * (ε / (2 * C)) := by
        have := mul_lt_mul_of_pos_left hbad hCpos
        linarith
    _ = ε := by field_simp; ring


section Limit

variable {dh : ℕ}

/-- The Gaussian integral of H on the Cholesky-mixed coordinates. -/
def Psi (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (c : ℝ × ℝ × ℝ) : ℝ :=
  ∫ ζ, H (asm c.1 c.2.1 c.2.2 ζ) ∂(stdG (Fin 4 × Fin dh))

lemma continuous_asm : Continuous (fun x : (ℝ × ℝ × ℝ) × (Fin 4 × Fin dh → ℝ) => asm (dh := dh) x.1.1 x.1.2.1 x.1.2.2 x.2) := by
  have hz : ∀ (r : Fin 4) (b : Fin dh), Continuous (fun x : (ℝ × ℝ × ℝ) × (Fin 4 × Fin dh → ℝ) => x.2 (r, b)) :=
    fun r b => (continuous_apply _).comp continuous_snd
  have h1 : Continuous (fun x : (ℝ × ℝ × ℝ) × (Fin 4 × Fin dh → ℝ) => x.1.1) := continuous_fst.comp continuous_fst
  have h2 : Continuous (fun x : (ℝ × ℝ × ℝ) × (Fin 4 × Fin dh → ℝ) => x.1.2.1) :=
    (continuous_fst.comp continuous_snd).comp continuous_fst
  have h3 : Continuous (fun x : (ℝ × ℝ × ℝ) × (Fin 4 × Fin dh → ℝ) => x.1.2.2) :=
    (continuous_snd.comp continuous_snd).comp continuous_fst
  refine Continuous.prodMk ?_ ?_
  · refine continuous_pi fun p => continuous_pi fun b => ?_
    fin_cases p
    · exact h1.mul (hz 0 b)
    · exact (h2.mul (hz 0 b)).add (h3.mul (hz 1 b))
  · refine continuous_pi fun p => continuous_pi fun b => ?_
    fin_cases p
    · exact h1.mul (hz 2 b)
    · exact (h2.mul (hz 2 b)).add (h3.mul (hz 3 b))

lemma continuous_Psi (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Continuous H) {B : ℝ}
    (hB : ∀ y, |H y| ≤ B) : Continuous (Psi H) := by
  unfold Psi
  refine continuous_of_dominated (bound := fun _ => B) (fun c => ?_) (fun c => ?_) (integrable_const _)
    (Eventually.of_forall fun ζ => ?_)
  · have h := hH.comp (continuous_asm.comp ((continuous_const (y := c)).prodMk continuous_id))
    exact h.aestronglyMeasurable
  · exact Eventually.of_forall fun ζ => by rw [Real.norm_eq_abs]; exact hB _
  · have h := hH.comp (continuous_asm.comp (continuous_id.prodMk (continuous_const (y := ζ))))
    exact h

/-- The conditional expectation over the Gaussian weights at fixed stream coordinates. -/
def inner (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (n : ℕ) (X : Fin 2 × Fin n → ℝ) : ℝ :=
  ∫ Z, H (rowsFrom Z (xs X)) ∂(stdG (Jt dh n))

lemma continuous_inner (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Continuous H) {B : ℝ}
    (hB : ∀ y, |H y| ≤ B) (n : ℕ) : Continuous (inner H n) := by
  haveI : IsProbabilityMeasure (stdG (Jt dh n)) := by unfold stdG; infer_instance
  unfold inner
  refine continuous_of_dominated (bound := fun _ => B) (fun X => ?_) (fun X => ?_) (integrable_const _)
    (Eventually.of_forall fun Z => ?_)
  · have h := hH.comp (continuous_rowsFrom.comp ((continuous_id.prodMk (continuous_const (y := X))) :
      Continuous fun Z : Jt dh n → ℝ => (Z, X)))
    exact h.aestronglyMeasurable
  · exact Eventually.of_forall fun Z => by rw [Real.norm_eq_abs]; exact hB _
  · have h := hH.comp (continuous_rowsFrom.comp ((continuous_const (y := Z)).prodMk continuous_id))
    exact h

lemma abs_inner_le (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) {B : ℝ} (hB : ∀ y, |H y| ≤ B) (n : ℕ)
    (X : Fin 2 × Fin n → ℝ) : |inner H n X| ≤ B := by
  haveI : IsProbabilityMeasure (stdG (Jt dh n)) := by unfold stdG; infer_instance
  unfold inner
  have := norm_integral_le_of_norm_le_const (μ := stdG (Jt dh n)) (f := fun Z => H (rowsFrom Z (xs X))) (C := B)
    (Eventually.of_forall fun Z => by rw [Real.norm_eq_abs]; exact hB _)
  simpa using this

/-- At stream coordinates with nonsingular Gram, the inner expectation is the Cholesky-mixed Gaussian integral. -/
lemma inner_eq_Psi (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Continuous H) {n : ℕ} (hn : 0 < n)
    (X : Fin 2 × Fin n → ℝ) (h0 : 0 < gram n 0 0 X) (h1 : 0 < gram n 1 1 X - gram n 0 1 X ^ 2 / gram n 0 0 X) :
    inner H n X = Psi H (chol00 (gram n 0 0 X), chol10 (gram n 0 0 X) (gram n 0 1 X),
      chol11 (gram n 0 0 X) (gram n 0 1 X) (gram n 1 1 X)) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  set x0 : Fin n → ℝ := fun i => X (0, i) with hx0
  set x1 : Fin n → ℝ := fun i => X (1, i) with hx1
  have e00 : ipv x0 x0 / n = gram n 0 0 X := rfl
  have e01 : ipv x0 x1 / n = gram n 0 1 X := rfl
  have e11 : ipv x1 x1 / n = gram n 1 1 X := rfl
  have hp0 : 0 < ipv x0 x0 := by
    have : ipv x0 x0 = n * gram n 0 0 X := by rw [← e00]; field_simp
    rw [this]; positivity
  have hp1 : 0 < ipv (gsW x0 x1) (gsW x0 x1) := by
    rw [ipv_w x1 hp0]
    have : ipv x1 x1 - ipv x0 x1 ^ 2 / ipv x0 x0 = n * (gram n 1 1 X - gram n 0 1 X ^ 2 / gram n 0 0 X) := by
      rw [← e00, ← e01, ← e11]
      field_simp
    rw [this]; positivity
  unfold inner
  have := cond_gauss (dh := dh) hn hp0 hp1 H hH.measurable
  rw [e00, e01, e11] at this
  exact this

lemma chol_star : (chol00 1, chol10 1 0, chol11 1 0 1) = ((1 : ℝ), (0 : ℝ), (1 : ℝ)) := by
  simp [chol00, chol10, chol11]

/-- The Cholesky map is continuous at the identity Gram matrix. -/
lemma continuousAt_chol_psi (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Continuous H) {B : ℝ}
    (hB : ∀ y, |H y| ≤ B) :
    ContinuousAt (fun g : ℝ × ℝ × ℝ => Psi H (chol00 g.1, chol10 g.1 g.2.1, chol11 g.1 g.2.1 g.2.2)) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) := by
  have hg1 : ContinuousAt (fun g : ℝ × ℝ × ℝ => g.1) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) := continuousAt_fst
  have hg2 : ContinuousAt (fun g : ℝ × ℝ × ℝ => g.2.1) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) :=
    (continuous_fst.comp continuous_snd).continuousAt
  have hg3 : ContinuousAt (fun g : ℝ × ℝ × ℝ => g.2.2) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) :=
    (continuous_snd.comp continuous_snd).continuousAt
  have hs : ContinuousAt (fun g : ℝ × ℝ × ℝ => Real.sqrt g.1) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) :=
    Real.continuous_sqrt.continuousAt.comp hg1
  have h00 : ContinuousAt (fun g : ℝ × ℝ × ℝ => chol00 g.1) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) := hs
  have h10 : ContinuousAt (fun g : ℝ × ℝ × ℝ => chol10 g.1 g.2.1) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) :=
    hg2.div hs (by simp)
  have h11 : ContinuousAt (fun g : ℝ × ℝ × ℝ => chol11 g.1 g.2.1 g.2.2) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) := by
    have : ContinuousAt (fun g : ℝ × ℝ × ℝ => g.2.2 - g.2.1 ^ 2 / g.1) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) :=
      hg3.sub ((hg2.pow 2).div hg1 (by simp))
    exact Real.continuous_sqrt.continuousAt.comp this
  have hmap : ContinuousAt (fun g : ℝ × ℝ × ℝ => (chol00 g.1, chol10 g.1 g.2.1, chol11 g.1 g.2.1 g.2.2))
      ((1 : ℝ), (0 : ℝ), (1 : ℝ)) := h00.prodMk (h10.prodMk h11)
  exact (continuous_Psi H hH hB).continuousAt.comp hmap

/-- **The block expectation converges to the Gaussian integral at the identity kernel.** -/
theorem inner_tendsto (hdh : 0 < dh) (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Continuous H) {B : ℝ}
    (hB0 : 0 ≤ B) (hB : ∀ y, |H y| ≤ B) :
    Tendsto (fun m : ℕ => ∫ X, inner H (m * dh) X ∂(stdG (Fin 2 × Fin (m * dh)))) atTop
      (𝓝 (Psi H ((1 : ℝ), (0 : ℝ), (1 : ℝ)))) := by
  have hprob : ∀ m : ℕ, IsProbabilityMeasure (stdG (Fin 2 × Fin (m * dh))) := fun m => by
    unfold stdG; infer_instance
  refine integral_tendsto_of_cvp (fun m : ℕ => stdG (Fin 2 × Fin (m * dh))) (fun m X => inner H (m * dh) X)
    (fun m => (continuous_inner H hH hB (m * dh)).measurable) hB0 (fun m X => abs_inner_le H hB (m * dh) X) ?_
  intro ε hε
  have hc := continuousAt_chol_psi H hH hB
  rw [Metric.continuousAt_iff] at hc
  obtain ⟨δ, hδ, hcδ⟩ := hc ε hε
  set η : ℝ := min δ (1 / 4) with hη
  have hηpos : 0 < η := lt_min hδ (by norm_num)
  have hηδ : η ≤ δ := min_le_left _ _
  have hη4 : η ≤ 1 / 4 := min_le_right _ _
  -- the three gram events
  have h00 := gram_cvp hdh 0 0 hηpos
  have h01 := gram_cvp hdh 0 1 hηpos
  have h11 := gram_cvp hdh 1 1 hηpos
  have hsum := (h00.add h01).add h11
  rw [add_zero, add_zero] at hsum
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
    (Eventually.of_forall fun m => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with m hm
  have hn : 0 < m * dh := Nat.mul_pos hm hdh
  have hsub : {X : Fin 2 × Fin (m * dh) → ℝ | ε ≤ |inner H (m * dh) X - Psi H ((1 : ℝ), (0 : ℝ), (1 : ℝ))|}
      ⊆ ({X | η ≤ |gram (m * dh) 0 0 X - if (0 : Fin 2) = 0 then 1 else 0|}
          ∪ {X | η ≤ |gram (m * dh) 0 1 X - if (0 : Fin 2) = 1 then 1 else 0|})
        ∪ {X | η ≤ |gram (m * dh) 1 1 X - if (1 : Fin 2) = 1 then 1 else 0|} := by
    intro X hX
    simp only [Set.mem_setOf_eq, Set.mem_union] at hX ⊢
    by_contra hcon
    push_neg at hcon
    obtain ⟨⟨c00, c01⟩, c11⟩ := hcon
    simp only [if_true] at c00 c11
    have e01 : ((if (0 : Fin 2) = 1 then (1 : ℝ) else 0)) = 0 := by simp
    rw [e01, sub_zero] at c01
    set g00 := gram (m * dh) 0 0 X with hg00
    set g01 := gram (m * dh) 0 1 X with hg01
    set g11 := gram (m * dh) 1 1 X with hg11
    have a00 : |g00 - 1| < η := c00
    have a01 : |g01| < η := c01
    have a11 : |g11 - 1| < η := c11
    have b00 := abs_lt.1 a00
    have b01 := abs_lt.1 a01
    have b11 := abs_lt.1 a11
    have hg0 : 0 < g00 := by linarith [b00.1]
    have hg1 : 0 < g11 - g01 ^ 2 / g00 := by
      have h34 : 3 / 4 < g00 := by linarith [b00.1]
      have hsq : g01 ^ 2 ≤ (1 / 4) ^ 2 := by
        have : |g01| ≤ 1 / 4 := by linarith
        nlinarith [abs_nonneg g01, sq_abs g01]
      have : g01 ^ 2 / g00 ≤ (1 / 16) / (3 / 4) := by
        rw [div_le_div_iff₀ hg0 (by norm_num)]
        nlinarith
      linarith [b11.1]
    have hinner := inner_eq_Psi H hH hn X hg0 hg1
    have hdist : dist (g00, g01, g11) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) < δ := by
      rw [Prod.dist_eq, Prod.dist_eq, Real.dist_eq, Real.dist_eq, Real.dist_eq]
      simp only [sub_zero]
      exact max_lt (lt_of_lt_of_le a00 hηδ) (max_lt (lt_of_lt_of_le a01 hηδ) (lt_of_lt_of_le a11 hηδ))
    have hres := hcδ hdist
    rw [Real.dist_eq] at hres
    simp only [chol_star] at hres
    have : ε ≤ |inner H (m * dh) X - Psi H ((1 : ℝ), (0 : ℝ), (1 : ℝ))| := hX
    rw [hinner] at this
    linarith
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl))

end Limit

section Main

variable {dh : ℕ}

/-- **The limit of the random-stream layer at initialisation.** For a bounded continuous function H of the query and key
    rows (positions 0, 1) whose block statistic is pseudo-Lipschitz, the master-theorem limit of the real network (stream
    vectors = rows of the base program, queries and keys = fresh dense matrices applied to those RANDOM vectors) is the
    Gaussian integral of H over iid N(0, 1) coordinates, i.e. the limit depends on the stream only through its limit Gram
    matrix, here the identity (the stream coordinates are iid N(0, 1)): the same limit as for a deterministic orthogonal
    stream. -/
theorem rs_block_limit (hdh : 0 < dh) (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Continuous H)
    {B : ℝ} (hB0 : 0 ≤ B) (hB : ∀ y, |H y| ≤ B)
    (hPL : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat (fun r : Fin 9 → Fin dh → ℝ => H (qkRows r))) L p) :
    blockLimit (Rs dh hdh) 9 (fun r : Fin 9 → Fin dh → ℝ => H (qkRows r))
      = Psi H ((1 : ℝ), (0 : ℝ), (1 : ℝ)) := by
  haveI : ∀ m, IsProbabilityMeasure (denseLaw (Rs dh hdh) m) := fun m => denseLaw_prob _ m
  set L := blockLimit (Rs dh hdh) 9 (fun r : Fin 9 → Fin dh → ℝ => H (qkRows r)) with hL
  have hmeasJ : ∀ (m : ℕ) (j : Fin m), Measurable (fun W : DIdx (Rs dh hdh) m → ℝ =>
      H (qkRows (bvars (Rs dh hdh) m W 9 j))) := by
    intro m j
    have e : (fun W : DIdx (Rs dh hdh) m → ℝ => H (qkRows (bvars (Rs dh hdh) m W 9 j)))
        = (fun x : (Fin 2 × Fin (m * dh) → ℝ) × (Jt dh (m * dh) → ℝ) => H (rowsFrom x.2 (xs x.1))) ∘ Theta hdh m j :=
      funext fun W => by simp only [Function.comp]; rw [rs_rows]
    rw [e]
    exact (hH.comp (continuous_rowsFrom.comp (continuous_snd.prodMk continuous_fst))).measurable.comp
      (measurable_Theta hdh m j)
  have hbound : ∀ (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ), |(∑ j, H (qkRows (bvars (Rs dh hdh) m W 9 j))) / m| ≤ B := by
    intro m W
    rcases Nat.eq_zero_or_pos m with h0 | hm
    · subst h0
      simpa using hB0
    · have hm' : (0 : ℝ) < m := by exact_mod_cast hm
      rw [abs_div, abs_of_pos hm', div_le_iff₀ hm']
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      calc ∑ j, |H (qkRows (bvars (Rs dh hdh) m W 9 j))| ≤ ∑ _j : Fin m, B := Finset.sum_le_sum fun j _ => hB _
        _ = B * m := by simp [mul_comm]
  -- (1) the master theorem and bounded convergence
  have h1 : Tendsto (fun m : ℕ => ∫ W, (∑ j, H (qkRows (bvars (Rs dh hdh) m W 9 j))) / m ∂(denseLaw (Rs dh hdh) m))
      atTop (𝓝 L) := by
    refine integral_tendsto_of_cvp (fun m : ℕ => denseLaw (Rs dh hdh) m)
      (fun m W => (∑ j, H (qkRows (bvars (Rs dh hdh) m W 9 j))) / m)
      (fun m => (Finset.measurable_sum _ fun j _ => hmeasJ m j).div_const _) hB0 hbound ?_
    intro ε hε
    exact block_master_free (Rs dh hdh) (trainSpec_blockPL 2 dh hdh) (trainSpec_momentFree 2 dh hdh) 9
      (fun r : Fin 9 → Fin dh → ℝ => H (qkRows r)) hPL ε hε
  -- (2) the explicit evaluation
  have h2 : Tendsto (fun m : ℕ => ∫ W, (∑ j, H (qkRows (bvars (Rs dh hdh) m W 9 j))) / m ∂(denseLaw (Rs dh hdh) m))
      atTop (𝓝 (Psi H ((1 : ℝ), (0 : ℝ), (1 : ℝ)))) := by
    refine (inner_tendsto hdh H hH hB0 hB).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with m hm
    have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
    have hint : ∀ j : Fin m, Integrable (fun W : DIdx (Rs dh hdh) m → ℝ => H (qkRows (bvars (Rs dh hdh) m W 9 j)))
        (denseLaw (Rs dh hdh) m) := fun j =>
      Integrable.of_bound (hmeasJ m j).aestronglyMeasurable B (Eventually.of_forall fun W => by
        rw [Real.norm_eq_abs]; exact hB _)
    rw [integral_div, integral_finsetSum _ fun j _ => hint j]
    simp_rw [rs_block_integral hdh m hm _ H hH hB]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
    rfl
  exact tendsto_nhds_unique h1 h2

end Main

section Attention

variable {dh : ℕ}

/-- The head statistic of the queries and keys (rows of positions 0, 1): (w - 1/2)², w the softmax weight of position 1
    on key 0. -/
def attnH (dh : ℕ) (τ : ℝ) (y : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ)) : ℝ :=
  headStat dh τ (y.1 1) (fun i => y.2 i.1 i.2)

lemma continuous_attnH (τ : ℝ) : Continuous (attnH dh τ) := by
  have h1 : Continuous (fun y : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) => y.1 1) :=
    (continuous_apply 1).comp continuous_fst
  have h2 : Continuous (fun y : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) => fun i : Fin 2 × Fin dh => y.2 i.1 i.2) :=
    continuous_pi fun i => (continuous_apply i.2).comp ((continuous_apply i.1).comp continuous_snd)
  have h := (continuous_headStat (dh := dh) τ).comp (f := fun y : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) =>
    (y.1 1, fun i : Fin 2 × Fin dh => y.2 i.1 i.2)) (h1.prodMk h2)
  exact h

lemma abs_attnH_le (τ : ℝ) (y : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ)) : |attnH dh τ y| ≤ 1 :=
  headStat_bound τ _ _

/-- The pseudo-Lipschitz regularity of the random-stream head statistic as a function of the block rows. -/
lemma plx_attnH (τ : ℝ) : PLx (blockFlat (fun r : Fin 9 → Fin dh → ℝ => attnH dh τ (qkRows r))) := by
  have hs : ∀ k : Fin 2, PLx (fun v : Fin (9 * dh) → ℝ =>
      (∑ c : Fin dh, v (finProdFinEquiv ((⟨2 + ((1 : Fin 2) : ℕ), by omega⟩ : Fin 9), c)) *
        v (finProdFinEquiv ((⟨4 + (k : ℕ), by have := k.isLt; omega⟩ : Fin 9), c))) * τ) :=
    fun k => PLx.mul_const (PLx.sum _ fun c _ => (PLx.coord _).mul (PLx.coord _)) τ
  have hw := PLx.comp_lip (g := fun s : Fin 2 → ℝ => Ops.causalSoftmaxRow (1 : Fin 2) s 0)
    (s := fun k v => (∑ c : Fin dh, v (finProdFinEquiv ((⟨2 + ((1 : Fin 2) : ℕ), by omega⟩ : Fin 9), c)) *
      v (finProdFinEquiv ((⟨4 + (k : ℕ), by have := k.isLt; omega⟩ : Fin 9), c))) * τ)
    2 (fun u u' => AttnNet.softmaxRow_lip 1 0 u' u) hs
  have h2 := (hw.add (PLx.const (-(1 / 2)))).mul (hw.add (PLx.const (-(1 / 2))))
  convert h2 using 2
  rename_i v
  unfold blockFlat attnH qkRows headStat
  ring

/-- The head statistic of the random-stream layer as a function of the block rows. -/
def rsStat (dh : ℕ) (τ : ℝ) (r : Fin 9 → Fin dh → ℝ) : ℝ := attnH dh τ (qkRows r)

/-- The coordinates (t, c), t < 4, of a block of six rows. -/
def selIdx (dh : ℕ) : Fin 4 × Fin dh → Fin (6 * dh) := fun x => finProdFinEquiv ((⟨x.1.val, by omega⟩ : Fin 6), x.2)

lemma selIdx_injective (dh : ℕ) : Function.Injective (selIdx dh) := by
  intro a b h
  unfold selIdx at h
  obtain ⟨h1, h2⟩ := Prod.mk.inj (finProdFinEquiv.injective h)
  exact Prod.ext (Fin.ext (Fin.mk.inj h1)) h2

lemma Psi_attn_eq (τ : ℝ) :
    Psi (attnH dh τ) ((1 : ℝ), (0 : ℝ), (1 : ℝ))
      = ∫ ξ, blockFlat (attnTest dh τ) ξ ∂(stdPi (6 * dh)) := by
  haveI : IsProbabilityMeasure (stdG (Fin 4 × Fin dh)) := by unfold stdG; infer_instance
  have hlaw : (stdG (Fin (6 * dh))).map (fun (x : Fin (6 * dh) → ℝ) b => x (selIdx dh b)) = stdG (Fin 4 × Fin dh) :=
    stdG_map_comp (selIdx_injective dh)
  have hsel : Measurable (fun (x : Fin (6 * dh) → ℝ) (b : Fin 4 × Fin dh) => x (selIdx dh b)) :=
    measurable_pi_iff.2 fun b => measurable_pi_apply _
  let G : (Fin 4 × Fin dh → ℝ) → ℝ := fun ζ =>
    headStat dh τ (fun c => ζ (1, c)) (fun i => ζ (⟨2 + i.1.val, by omega⟩, i.2))
  have hG : Continuous G := by
    have h1 : Continuous (fun ζ : Fin 4 × Fin dh → ℝ => fun c : Fin dh => ζ (1, c)) :=
      continuous_pi fun c => continuous_apply _
    have h2 : Continuous (fun ζ : Fin 4 × Fin dh → ℝ => fun i : Fin 2 × Fin dh => ζ (⟨2 + i.1.val, by omega⟩, i.2)) :=
      continuous_pi fun i => continuous_apply _
    have h := (continuous_headStat (dh := dh) τ).comp (f := fun ζ : Fin 4 × Fin dh → ℝ =>
      ((fun c : Fin dh => ζ (1, c)), (fun i : Fin 2 × Fin dh => ζ (⟨2 + i.1.val, by omega⟩, i.2)))) (h1.prodMk h2)
    exact h
  have e1 : Psi (attnH dh τ) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) = ∫ ζ, G ζ ∂(stdG (Fin 4 × Fin dh)) := by
    unfold Psi
    refine integral_congr_ae (Eventually.of_forall fun ζ => ?_)
    show attnH dh τ (asm 1 0 1 ζ) = G ζ
    have hq : (asm 1 0 1 ζ).1 1 = fun c => ζ (1, c) := by
      funext c
      simp [asm]
    have hk : (fun i : Fin 2 × Fin dh => (asm 1 0 1 ζ).2 i.1 i.2)
        = fun i : Fin 2 × Fin dh => ζ (⟨2 + i.1.val, by omega⟩, i.2) := by
      funext i
      obtain ⟨i1, c⟩ := i
      fin_cases i1 <;> simp [asm]
    unfold attnH
    rw [hq, hk]
  have e2 : ∀ ξ : Fin (6 * dh) → ℝ, blockFlat (attnTest dh τ) ξ = G (fun b => ξ (selIdx dh b)) := by
    intro ξ
    have := gqaStat_flat (dh := dh) τ 0 1 ξ
    rw [gqaStat_attnTest] at this
    rw [this]
    unfold G headStat qOf keyOf selIdx
    congr 3
    funext k
    congr 1
    refine Finset.sum_congr rfl fun c _ => ?_
    fin_cases k <;> rfl
  rw [e1]
  simp_rw [e2]
  rw [← hlaw, integral_map hsel.aemeasurable hG.aestronglyMeasurable]
  rfl

/-- **Random stream versus deterministic stream.** The master-theorem limit of the real random-stream attention layer at
    initialisation equals that of the deterministic orthogonal-stream witness `attnWit`: both are the Gaussian integral
    of the head statistic over iid N(0, 1) rows, because both streams have the identity Gram matrix. -/
theorem rs_attention_limit (hdh : 2 ≤ dh) (τ : ℝ) :
    blockLimit (Rs dh (by omega)) 9 (rsStat dh τ) = blockLimit (attnWit dh hdh) 6 (attnTest dh τ) := by
  rw [attnWit_blockLimit dh hdh _ (plx_attnTest dh τ), ← Psi_attn_eq]
  exact rs_block_limit (by omega) (attnH dh τ) (continuous_attnH τ) zero_le_one (abs_attnH_le τ) (plx_attnH τ)

/-- The common limit is strictly positive for every logit scale τ ≠ 0. -/
theorem rs_attention_limit_pos (hdh : 2 ≤ dh) {τ : ℝ} (hτ : τ ≠ 0) :
    0 < blockLimit (Rs dh (by omega)) 9 (rsStat dh τ) := by
  rw [rs_attention_limit hdh τ]
  exact attnWit_limit_pos dh hdh hτ

end Attention

end TensorEngine.Blocks
