/- `softmax_hessian_lipschitz`: for a probability vector p, H = diag p - p pᵀ is the covariance form
   vᵀ H v = Σ p (v - p⬝v)², at most |v|² / 2; Cauchy-Schwarz for that form gives |H v| <= |v| / 2. The softmax's
   derivative along a segment is H, so the mean value theorem makes it 1/2-Lipschitz, and H(f) - H(g) is three rank-one
   or diagonal terms in p(f) - p(g). -/
import TensorEngine.Generated.KappaKernel
import TensorEngine.Proofs.KappaKernel.Uniform
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

open Finset

namespace TensorEngine
namespace KappaKernel

variable {K : ℕ}

/-- The covariance form diag p - p pᵀ. -/
noncomputable def cov (p : Fin K → ℝ) : Matrix (Fin K) (Fin K) ℝ := Matrix.diagonal p - Matrix.vecMulVec p p

lemma cov_apply (p v : Fin K → ℝ) (i : Fin K) :
    Matrix.mulVec (cov p) v i = p i * v i - p i * ∑ j, p j * v j := by
  simp only [cov, Matrix.mulVec, dotProduct, Matrix.sub_apply, Matrix.diagonal_apply, Matrix.vecMulVec_apply,
    sub_mul, Finset.sum_sub_distrib, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true, Finset.mul_sum]
  exact congrArg _ (Finset.sum_congr rfl fun j _ => by ring)

lemma cov_form (p w v : Fin K → ℝ) :
    w ⬝ᵥ Matrix.mulVec (cov p) v = ∑ i, p i * w i * v i - (∑ i, p i * w i) * ∑ i, p i * v i := by
  simp only [dotProduct, cov_apply, mul_sub, Finset.sum_sub_distrib, Finset.sum_mul]
  congr 1
  · exact Finset.sum_congr rfl fun i _ => by ring
  · exact Finset.sum_congr rfl fun i _ => by ring

variable {p : Fin K → ℝ}

/-- For a probability vector the form is the weighted variance Σ p (v - p⬝v)². -/
lemma cov_centred (hp : ∑ i, p i = 1) (w v : Fin K → ℝ) :
    w ⬝ᵥ Matrix.mulVec (cov p) v
      = ∑ i, p i * ((w i - ∑ j, p j * w j) * (v i - ∑ j, p j * v j)) := by
  rw [cov_form]
  have e : ∀ i, p i * ((w i - ∑ j, p j * w j) * (v i - ∑ j, p j * v j))
      = p i * w i * v i - p i * w i * (∑ j, p j * v j) - p i * (∑ j, p j * w j) * v i
        + p i * ((∑ j, p j * w j) * ∑ j, p j * v j) := fun i => by ring
  simp only [e, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, hp]
  have h : ∑ i, p i * (∑ j, p j * w j) * v i = (∑ j, p j * w j) * ∑ i, p i * v i := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [h]
  ring

lemma cov_nonneg (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1) (v : Fin K → ℝ) :
    0 ≤ v ⬝ᵥ Matrix.mulVec (cov p) v := by
  rw [cov_centred hp]
  exact Finset.sum_nonneg fun i _ => mul_nonneg (hp0 i) (mul_self_nonneg _)

/-- vᵀ H v <= 2 Σ p (1 - p) v² <= |v|² / 2 (P77b (8)). -/
lemma cov_le (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1) (v : Fin K → ℝ) :
    v ⬝ᵥ Matrix.mulVec (cov p) v ≤ 1 / 2 * (v ⬝ᵥ v) := by
  rw [cov_form]
  -- Σ_{i ≠ j} p_i p_j (v_i + v_j)² >= 0 bounds the cross term
  have hcross : 4 * ∑ i, p i ^ 2 * v i ^ 2 ≤ ∑ i, ∑ j, p i * p j * (v i + v j) ^ 2 := by
    have hdiag : ∀ i, ∑ j, p i * p j * (v i + v j) ^ 2
        = 4 * (p i ^ 2 * v i ^ 2) + ∑ j, (if j = i then 0 else p i * p j * (v i + v j) ^ 2) := by
      intro i
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), ← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
      simp only [ite_true]
      rw [Finset.sum_congr rfl fun j hj => ite_eq_right_iff.mpr fun h => absurd h (Finset.ne_of_mem_erase hj)]
      ring
    simp only [hdiag, Finset.sum_add_distrib, ← Finset.mul_sum]
    have : 0 ≤ ∑ i, ∑ j, (if j = i then (0 : ℝ) else p i * p j * (v i + v j) ^ 2) :=
      Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => by
        split_ifs
        · exact le_refl 0
        · exact mul_nonneg (mul_nonneg (hp0 i) (hp0 j)) (sq_nonneg _)
    linarith
  have hexp : ∑ i, ∑ j, p i * p j * (v i + v j) ^ 2 = 2 * ∑ i, p i * v i ^ 2 + 2 * (∑ i, p i * v i) ^ 2 := by
    have e : ∀ i j, p i * p j * (v i + v j) ^ 2
        = p j * (p i * v i ^ 2) + p i * (p j * v j ^ 2) + 2 * ((p i * v i) * (p j * v j)) := fun i j => by ring
    simp only [e, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, hp]
    ring
  have hp1 : ∀ i, p i ≤ 1 := fun i => hp ▸ Finset.single_le_sum (fun j _ => hp0 j) (Finset.mem_univ i)
  have hq : ∀ i, 2 * (p i * v i ^ 2) - 2 * (p i ^ 2 * v i ^ 2) ≤ 1 / 2 * (v i * v i) := fun i => by
    nlinarith [sq_nonneg (2 * p i - 1), sq_nonneg (v i), mul_nonneg (sq_nonneg (2 * p i - 1)) (sq_nonneg (v i))]
  have hsum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hq i
  simp only [Finset.sum_sub_distrib, ← Finset.mul_sum] at hsum
  have e2 : ∑ i, p i * v i * v i = ∑ i, p i * v i ^ 2 := Finset.sum_congr rfl fun i _ => by ring
  simp only [dotProduct, e2]
  nlinarith

/-- Cauchy-Schwarz for the form: (wᵀ H v)² <= (wᵀ H w)(vᵀ H v). -/
lemma cov_cs (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1) (w v : Fin K → ℝ) :
    (w ⬝ᵥ Matrix.mulVec (cov p) v) ^ 2
      ≤ (w ⬝ᵥ Matrix.mulVec (cov p) w) * (v ⬝ᵥ Matrix.mulVec (cov p) v) := by
  simp only [cov_centred hp]
  exact Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun i _ => mul_nonneg (hp0 i) (mul_self_nonneg _))
    (fun i _ => mul_nonneg (hp0 i) (mul_self_nonneg _)) (fun _ _ => le_of_eq (by ring))

/-- |H v|² <= |v|² / 4 (P77b (8): ||H||_op <= 1/2). -/
lemma cov_op (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1) (v : Fin K → ℝ) :
    Matrix.mulVec (cov p) v ⬝ᵥ Matrix.mulVec (cov p) v ≤ 1 / 4 * (v ⬝ᵥ v) := by
  set w := Matrix.mulVec (cov p) v
  have hcs := cov_cs hp0 hp w v
  have hw := cov_le hp0 hp w
  have hv := cov_le hp0 hp v
  have hw0 := cov_nonneg hp0 hp w
  have hv0 := cov_nonneg hp0 hp v
  have hww : 0 ≤ w ⬝ᵥ w := Finset.sum_nonneg fun i _ => mul_self_nonneg _
  rcases hww.eq_or_lt with h | h
  · rw [← h]
    exact mul_nonneg (by norm_num) (Finset.sum_nonneg fun i _ => mul_self_nonneg _)
  · -- (w⬝w)² <= (w⬝w / 2)(v⬝v / 2)
    have : (w ⬝ᵥ w) ^ 2 ≤ (1 / 2 * (w ⬝ᵥ w)) * (1 / 2 * (v ⬝ᵥ v)) :=
      hcs.trans (mul_le_mul hw hv hv0 (by linarith))
    nlinarith

lemma dot_cs (a b : Fin K → ℝ) : (a ⬝ᵥ b) ^ 2 ≤ (a ⬝ᵥ a) * (b ⬝ᵥ b) := by
  simpa [dotProduct, sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ a b

/-- The softmax. -/
noncomputable def smax (z : Fin K → ℝ) : Fin K → ℝ := fun i => Real.exp (z i) / ∑ j, Real.exp (z j)

lemma smax_pos (z : Fin K → ℝ) (i : Fin K) : 0 < smax z i :=
  div_pos (Real.exp_pos _) (Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, Finset.mem_univ i⟩)

lemma smax_sum (z : Fin K → ℝ) [NeZero K] : ∑ i, smax z i = 1 := by
  have hS : 0 < ∑ j, Real.exp (z j) := Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty
  simp only [smax, ← Finset.sum_div]
  exact div_self hS.ne'

/-- Along z(t) = g + t d the softmax moves with derivative H(z(t)) d. -/
lemma smax_deriv [NeZero K] (g d : Fin K → ℝ) (t : ℝ) (i : Fin K) :
    HasDerivAt (fun s => smax (fun j => g j + s * d j) i)
      (Matrix.mulVec (cov (smax fun j => g j + t * d j)) d i) t := by
  have hN : ∀ j, HasDerivAt (fun s => Real.exp (g j + s * d j)) (Real.exp (g j + t * d j) * d j) t := by
    intro j
    have h := (((hasDerivAt_id t).mul_const (d j)).const_add (g j)).exp
    simp only [id, one_mul] at h
    exact h
  have hS : HasDerivAt (fun s => ∑ j, Real.exp (g j + s * d j)) (∑ j, Real.exp (g j + t * d j) * d j) t :=
    HasDerivAt.fun_sum fun j _ => hN j
  have hS0 : (∑ j, Real.exp (g j + t * d j)) ≠ 0 :=
    (Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty).ne'
  refine ((hN i).div hS hS0).congr_deriv ?_
  rw [cov_apply]
  simp only [smax]
  have h : ∑ j, Real.exp (g j + t * d j) / (∑ k, Real.exp (g k + t * d k)) * d j
      = (∑ j, Real.exp (g j + t * d j) * d j) / ∑ k, Real.exp (g k + t * d k) := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [h]
  field_simp

/-- |p(f) - p(g)|² <= |f - g|² / 4 (P77b (9), P79 (1.9)): the mean value theorem along the segment. -/
lemma smax_lip [NeZero K] (f g : Fin K → ℝ) :
    (smax f - smax g) ⬝ᵥ (smax f - smax g) ≤ 1 / 4 * ((f - g) ⬝ᵥ (f - g)) := by
  set w := smax f - smax g
  set d := f - g
  let φ : ℝ → ℝ := fun s => ∑ i, w i * smax (fun j => g j + s * d j) i
  have hφ : ∀ t, HasDerivAt φ (w ⬝ᵥ Matrix.mulVec (cov (smax fun j => g j + t * d j)) d) t := fun t =>
    HasDerivAt.fun_sum fun i _ => (smax_deriv g d t i).const_mul (w i)
  obtain ⟨c, -, hc⟩ := exists_hasDerivAt_eq_slope φ _ zero_lt_one
    (fun x _ => (hφ x).continuousAt.continuousWithinAt) (fun x _ => hφ x)
  have e1 : (fun j => g j + 1 * d j) = f := by
    funext j
    simp [d]
  have e0 : (fun j => g j + 0 * d j) = g := by
    funext j
    simp
  have h1 : φ 1 - φ 0 = w ⬝ᵥ w := by
    simp only [φ, e1, e0, ← Finset.sum_sub_distrib, ← mul_sub, dotProduct]
    rfl
  rw [h1, sub_zero, div_one] at hc
  set q := smax fun j => g j + c * d j
  have hcs := dot_cs w (Matrix.mulVec (cov q) d)
  have hop := cov_op (fun i => (smax_pos _ i).le) (smax_sum (fun j => g j + c * d j)) d
  rw [hc] at hcs
  have hww : 0 ≤ w ⬝ᵥ w := Finset.sum_nonneg fun i _ => mul_self_nonneg _
  have hdd : 0 ≤ d ⬝ᵥ d := Finset.sum_nonneg fun i _ => mul_self_nonneg _
  rcases hww.eq_or_lt with h | h
  · rw [← h]
    positivity
  · nlinarith

lemma dot_self_nonneg (v : Fin K → ℝ) : 0 ≤ v ⬝ᵥ v := Finset.sum_nonneg fun _ _ => mul_self_nonneg _

/-- |p|² <= 1 for a probability vector. -/
lemma prob_dot_le (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1) : p ⬝ᵥ p ≤ 1 := by
  have hp1 : ∀ i, p i ≤ 1 := fun i => hp ▸ Finset.single_le_sum (fun j _ => hp0 j) (Finset.mem_univ i)
  calc p ⬝ᵥ p ≤ ∑ i, p i := Finset.sum_le_sum fun i _ => by nlinarith [hp0 i, hp1 i]
    _ = 1 := hp

/-- |(H(p) - H(q)) v|² <= 9 |p - q|² |v|² (P77b (10), P79 (1.10): three terms, each at most |p - q| |v|). -/
lemma cov_sub {q : Fin K → ℝ} (hp0 : ∀ i, 0 ≤ p i) (hp : ∑ i, p i = 1) (hq0 : ∀ i, 0 ≤ q i)
    (hq : ∑ i, q i = 1) (v : Fin K → ℝ) :
    Matrix.mulVec (cov p - cov q) v ⬝ᵥ Matrix.mulVec (cov p - cov q) v ≤ 9 * ((p - q) ⬝ᵥ (p - q)) * (v ⬝ᵥ v) := by
  set Δ := p - q
  set P := ∑ j, p j * v j
  set D := ∑ j, Δ j * v j
  have e : ∀ i, Matrix.mulVec (cov p - cov q) v i = Δ i * v i - Δ i * P - q i * D := by
    intro i
    simp only [Matrix.sub_mulVec, Pi.sub_apply, cov_apply, Δ, D, P, sub_mul, Finset.sum_sub_distrib]
    ring
  have hvv := dot_self_nonneg v
  have hΔ := dot_self_nonneg Δ
  have hvi : ∀ i, v i ^ 2 ≤ v ⬝ᵥ v := fun i => by
    have := Finset.single_le_sum (fun j (_ : j ∈ Finset.univ) => mul_self_nonneg (v j)) (Finset.mem_univ i)
    simpa [dotProduct, sq] using this
  have ha : ∑ i, (Δ i * v i) ^ 2 ≤ (Δ ⬝ᵥ Δ) * (v ⬝ᵥ v) := by
    rw [dotProduct, Finset.sum_mul]
    exact Finset.sum_le_sum fun i _ => by
      rw [mul_pow, ← sq]
      exact mul_le_mul_of_nonneg_left (hvi i) (sq_nonneg _)
  have hP : P ^ 2 ≤ v ⬝ᵥ v := by
    have := dot_cs p v
    have hpp := prob_dot_le hp0 hp
    calc P ^ 2 = (p ⬝ᵥ v) ^ 2 := rfl
      _ ≤ (p ⬝ᵥ p) * (v ⬝ᵥ v) := this
      _ ≤ 1 * (v ⬝ᵥ v) := mul_le_mul_of_nonneg_right hpp hvv
      _ = v ⬝ᵥ v := one_mul _
  have hb : ∑ i, (Δ i * P) ^ 2 = (Δ ⬝ᵥ Δ) * P ^ 2 := by
    simp only [dotProduct, Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hD : D ^ 2 ≤ (Δ ⬝ᵥ Δ) * (v ⬝ᵥ v) := dot_cs Δ v
  have hc : ∑ i, (q i * D) ^ 2 = (q ⬝ᵥ q) * D ^ 2 := by
    simp only [dotProduct, Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hqq := prob_dot_le hq0 hq
  have hqq0 := dot_self_nonneg q
  have h3 : ∀ i, (Δ i * v i - Δ i * P - q i * D) ^ 2 ≤ 3 * ((Δ i * v i) ^ 2 + (Δ i * P) ^ 2 + (q i * D) ^ 2) :=
    fun i => by
      nlinarith [sq_nonneg (Δ i * v i + Δ i * P), sq_nonneg (Δ i * v i + q i * D), sq_nonneg (Δ i * P - q i * D)]
  have hsum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => h3 i
  rw [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_add_distrib, hb, hc] at hsum
  have hlhs : Matrix.mulVec (cov p - cov q) v ⬝ᵥ Matrix.mulVec (cov p - cov q) v
      = ∑ i, (Δ i * v i - Δ i * P - q i * D) ^ 2 := by
    simp only [dotProduct, e, sq]
  rw [hlhs]
  have hb' : (Δ ⬝ᵥ Δ) * P ^ 2 ≤ (Δ ⬝ᵥ Δ) * (v ⬝ᵥ v) := mul_le_mul_of_nonneg_left hP hΔ
  have hc' : (q ⬝ᵥ q) * D ^ 2 ≤ (Δ ⬝ᵥ Δ) * (v ⬝ᵥ v) :=
    calc (q ⬝ᵥ q) * D ^ 2 ≤ 1 * D ^ 2 := mul_le_mul_of_nonneg_right hqq (sq_nonneg _)
      _ ≤ (Δ ⬝ᵥ Δ) * (v ⬝ᵥ v) := by rw [one_mul]; exact hD
  nlinarith

theorem softmax_hessian_lipschitz : softmax_hessian_lipschitz_identity := by
  refine ⟨?_, ?_⟩
  · intro K f g v p H
    rcases Nat.eq_zero_or_pos K with hK | hK
    · subst hK
      simp [dotProduct]
    have : NeZero K := ⟨hK.ne'⟩
    have h0 : ∀ (z : Fin K → ℝ) i, 0 ≤ smax z i := fun z i => (smax_pos z i).le
    have hlip := smax_lip f g
    have hsub := cov_sub (h0 f) (smax_sum f) (h0 g) (smax_sum g) v
    refine ⟨cov_nonneg (h0 f) (smax_sum f) v, cov_le (h0 f) (smax_sum f) v, cov_op (h0 f) (smax_sum f) v, hlip,
      hsub, hsub.trans ?_⟩
    have := dot_self_nonneg v
    nlinarith
  · intro K hK u H0
    have hKR : (K : ℝ) ≠ 0 := by exact_mod_cast hK.ne'
    refine ⟨?_, ?_, ?_⟩
    · funext i
      simp [u]
    · intro v
      set c := (K : ℝ)⁻¹ * ∑ j, v j
      have e : ∀ i, Matrix.mulVec H0 v i = (K : ℝ)⁻¹ * (v i - c) := by
        intro i
        rw [show H0 = cov u from rfl, cov_apply]
        simp only [u, c]
        rw [← Finset.mul_sum]
        ring
      have hs : ∑ i, (v i - c) * (v i - c) = v ⬝ᵥ v - K * c ^ 2 := by
        have e2 : ∀ i, (v i - c) * (v i - c) = v i * v i - 2 * c * v i + c ^ 2 := fun i => by ring
        simp only [e2, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_const,
          Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, dotProduct]
        have : ∑ j, v j = K * c := by
          simp only [c]
          field_simp
        rw [this]
        ring
      have hlhs : Matrix.mulVec H0 v ⬝ᵥ Matrix.mulVec H0 v = ((K : ℝ) ^ 2)⁻¹ * ∑ i, (v i - c) * (v i - c) := by
        simp only [dotProduct, e, Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by field_simp
      rw [hlhs, hs]
      have : 0 ≤ (K : ℝ) * c ^ 2 := by positivity
      have : 0 ≤ ((K : ℝ) ^ 2)⁻¹ := by positivity
      nlinarith
    · intro hK2
      let v : Fin K → ℝ := Pi.single ⟨0, by omega⟩ 1 - Pi.single ⟨1, by omega⟩ 1
      have hv : ∑ i, v i = 0 := by simp [v, Finset.sum_sub_distrib]
      refine ⟨v, fun h => ?_, ?_⟩
      · have := congrFun h ⟨0, by omega⟩
        simp [v] at this
      · rw [show H0 = Matrix.diagonal (fun _ => (K : ℝ)⁻¹) - Matrix.vecMulVec (fun _ => (K : ℝ)⁻¹)
          (fun _ => (K : ℝ)⁻¹) from rfl, H0_mulVec hv, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
        field_simp

end KappaKernel
end TensorEngine
