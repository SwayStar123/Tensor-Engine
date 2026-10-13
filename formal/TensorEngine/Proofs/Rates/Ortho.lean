/- The law of a pair of rows (w ⬝ u, w ⬝ u') of an iid N(0, 1) vector w ∈ ℝ^d (d ≥ 2): it is the Cholesky image
   of a standard Gaussian in ℝ² for the Gram matrix of (u, u') (`map_pair`). Proof: an orthonormal pair (e1, e2)
   with u = √a e1 and u' = (c/√a) e1 + √(b − c²/a) e2 (Gram–Schmidt, with the degenerate cases), and the
   rotation invariance of the standard Gaussian (`Programs.map_linear_orthonormal`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Rates.PairDefs

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.Rates

lemma dot_self_nonneg {d : ℕ} (v : Fin d → ℝ) : 0 ≤ v ⬝ᵥ v :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

/-- (u ⬝ v)² ≤ (u ⬝ u)(v ⬝ v). -/
lemma dot_sq_le {d : ℕ} (u v : Fin d → ℝ) : (u ⬝ᵥ v) ^ 2 ≤ (u ⬝ᵥ u) * (v ⬝ᵥ v) := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u v
  have e : ∀ w : Fin d → ℝ, w ⬝ᵥ w = ∑ i, w i ^ 2 := fun w => by simp only [dotProduct, sq]
  rw [e, e]
  exact h

lemma dot_single_self {d : ℕ} (i : Fin d) : Pi.single i (1 : ℝ) ⬝ᵥ Pi.single i 1 = 1 := by
  rw [single_dotProduct, one_mul, Pi.single_eq_same]

/-- In ℝ^d, d ≥ 2, every unit vector has a unit vector orthogonal to it. -/
lemma exists_unit_perp {d : ℕ} (hd : 2 ≤ d) (e : Fin d → ℝ) (he : e ⬝ᵥ e = 1) :
    ∃ e' : Fin d → ℝ, e' ⬝ᵥ e' = 1 ∧ e ⬝ᵥ e' = 0 := by
  set i0 : Fin d := ⟨0, by omega⟩
  set i1 : Fin d := ⟨1, by omega⟩
  have hne : i0 ≠ i1 := by simp [i0, i1, Fin.ext_iff]
  -- some coordinate has e_i² < 1
  obtain ⟨i, hi⟩ : ∃ i, e i ^ 2 < 1 := by
    by_contra h
    push Not at h
    have h2 : e i0 * e i0 + e i1 * e i1 ≤ e ⬝ᵥ e := by
      have := Finset.sum_le_sum_of_subset_of_nonneg (f := fun j => e j * e j)
        (Finset.subset_univ {i0, i1}) (fun j _ _ => mul_self_nonneg (e j))
      rwa [Finset.sum_pair hne] at this
    nlinarith [h i0, h i1]
  set g : Fin d → ℝ := Pi.single i 1
  set r : Fin d → ℝ := g - e i • e
  have hge : g ⬝ᵥ e = e i := by rw [single_dotProduct, one_mul]
  have heg : e ⬝ᵥ g = e i := by rw [dotProduct_comm, hge]
  have hrr : r ⬝ᵥ r = 1 - e i ^ 2 := by
    simp only [r, sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, hge, heg,
      he, dot_single_self, g]
    ring
  have her : e ⬝ᵥ r = 0 := by
    simp only [r, dotProduct_sub, dotProduct_smul, smul_eq_mul, heg, he]
    ring
  have hpos : 0 < 1 - e i ^ 2 := by linarith
  refine ⟨(Real.sqrt (1 - e i ^ 2))⁻¹ • r, ?_, ?_⟩
  · rw [smul_dotProduct, dotProduct_smul, hrr, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq, inv_pow,
      Real.sq_sqrt hpos.le, inv_mul_cancel₀ hpos.ne']
  · rw [dotProduct_smul, her, smul_zero]

lemma exists_unit {d : ℕ} (hd : 1 ≤ d) : ∃ e : Fin d → ℝ, e ⬝ᵥ e = 1 :=
  ⟨Pi.single ⟨0, by omega⟩ 1, dot_single_self _⟩

/-- **Gram–Schmidt for a pair**, d ≥ 2: an orthonormal pair (e1, e2) with u = √a e1 and
    u' = (c/√a) e1 + √(b − c²/a) e2, where a = u ⬝ u, c = u ⬝ u', b = u' ⬝ u' (Lean's x/0 = 0 covers u = 0). -/
lemma pair_orthonormal {d : ℕ} (hd : 2 ≤ d) (u u' : Fin d → ℝ) :
    ∃ e1 e2 : Fin d → ℝ, e1 ⬝ᵥ e1 = 1 ∧ e2 ⬝ᵥ e2 = 1 ∧ e1 ⬝ᵥ e2 = 0 ∧
      u = Real.sqrt (u ⬝ᵥ u) • e1 ∧
      u' = ((u ⬝ᵥ u') / Real.sqrt (u ⬝ᵥ u)) • e1
        + Real.sqrt (u' ⬝ᵥ u' - (u ⬝ᵥ u') ^ 2 / (u ⬝ᵥ u)) • e2 := by
  set a := u ⬝ᵥ u with ha
  set c := u ⬝ᵥ u' with hc
  set b := u' ⬝ᵥ u' with hb
  have ha0 : 0 ≤ a := dot_self_nonneg u
  rcases ha0.lt_or_eq with hapos | hazero
  · -- u ≠ 0: e1 = u / √a
    have hsa : 0 < Real.sqrt a := Real.sqrt_pos.mpr hapos
    set e1 : Fin d → ℝ := (Real.sqrt a)⁻¹ • u
    have he1 : e1 ⬝ᵥ e1 = 1 := by
      simp only [e1, smul_dotProduct, dotProduct_smul, smul_eq_mul, ← ha]
      rw [← mul_assoc, ← sq, inv_pow, Real.sq_sqrt ha0, inv_mul_cancel₀ hapos.ne']
    have hu : u = Real.sqrt a • e1 := by
      simp only [e1, smul_smul, mul_inv_cancel₀ hsa.ne', one_smul]
    set α := c / Real.sqrt a
    set r : Fin d → ℝ := u' - α • e1
    have he1u' : e1 ⬝ᵥ u' = α := by
      simp only [e1, smul_dotProduct, smul_eq_mul, ← hc, α]
      ring
    have hu'e1 : u' ⬝ᵥ e1 = α := by rw [dotProduct_comm, he1u']
    have hα2 : α ^ 2 = c ^ 2 / a := by
      simp only [α, div_pow, Real.sq_sqrt ha0]
    have hrr : r ⬝ᵥ r = b - c ^ 2 / a := by
      simp only [r, sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, he1u',
        hu'e1, he1, ← hb]
      rw [← hα2]
      ring
    have he1r : e1 ⬝ᵥ r = 0 := by
      simp only [r, dotProduct_sub, dotProduct_smul, smul_eq_mul, he1u', he1]
      ring
    have hr0 : 0 ≤ r ⬝ᵥ r := dot_self_nonneg r
    rcases hr0.lt_or_eq with hrpos | hrzero
    · have hsr : 0 < Real.sqrt (r ⬝ᵥ r) := Real.sqrt_pos.mpr hrpos
      refine ⟨e1, (Real.sqrt (r ⬝ᵥ r))⁻¹ • r, he1, ?_, ?_, hu, ?_⟩
      · rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq, inv_pow,
          Real.sq_sqrt hr0, inv_mul_cancel₀ hrpos.ne']
      · rw [dotProduct_smul, he1r, smul_zero]
      · have hrr' : Real.sqrt (r ⬝ᵥ r) • (Real.sqrt (r ⬝ᵥ r))⁻¹ • r = r := by
          rw [smul_smul, mul_inv_cancel₀ hsr.ne', one_smul]
        rw [← hrr, hrr']
        simp only [r]
        abel
    · obtain ⟨e2, he2, he12⟩ := exists_unit_perp hd e1 he1
      have hr : r = 0 := dotProduct_self_eq_zero.mp hrzero.symm
      refine ⟨e1, e2, he1, he2, he12, hu, ?_⟩
      rw [← hrr, ← hrzero, Real.sqrt_zero, zero_smul, add_zero]
      have : u' = r + α • e1 := by simp only [r]; abel
      rw [this, hr, zero_add]
  · -- u = 0
    have hu0 : u = 0 := dotProduct_self_eq_zero.mp hazero.symm
    have hc0 : c = 0 := by rw [hc, hu0, zero_dotProduct]
    rw [← hazero, hc0]
    simp only [Real.sqrt_zero, zero_smul, div_zero, zero_pow two_ne_zero, sub_zero, zero_add]
    have hb0 : 0 ≤ b := dot_self_nonneg u'
    rcases hb0.lt_or_eq with hbpos | hbzero
    · have hsb : 0 < Real.sqrt b := Real.sqrt_pos.mpr hbpos
      set e2 : Fin d → ℝ := (Real.sqrt b)⁻¹ • u'
      have he2 : e2 ⬝ᵥ e2 = 1 := by
        simp only [e2, smul_dotProduct, dotProduct_smul, smul_eq_mul, ← hb]
        rw [← mul_assoc, ← sq, inv_pow, Real.sq_sqrt hb0, inv_mul_cancel₀ hbpos.ne']
      obtain ⟨e1, he1, he21⟩ := exists_unit_perp hd e2 he2
      refine ⟨e1, e2, he1, he2, by rw [dotProduct_comm, he21], hu0, ?_⟩
      simp only [e2, smul_smul, mul_inv_cancel₀ hsb.ne', one_smul]
    · obtain ⟨e1, he1⟩ := exists_unit (d := d) (by omega)
      obtain ⟨e2, he2, he12⟩ := exists_unit_perp hd e1 he1
      refine ⟨e1, e2, he1, he2, he12, hu0, ?_⟩
      rw [← hbzero, Real.sqrt_zero, zero_smul]
      exact dotProduct_self_eq_zero.mp hbzero.symm

/-- The Gram data of a pair of vectors as a `Cov2`. -/
def gram {d : ℕ} (u u' : Fin d → ℝ) : Cov2 := ⟨u ⬝ᵥ u, u ⬝ᵥ u', u' ⬝ᵥ u'⟩

lemma measurable_chol (S : Cov2) : Measurable (chol S) := by
  unfold chol
  fun_prop

/-- **The law of a pair of rows.** For w with iid N(0, 1) entries (d ≥ 2), (w ⬝ u, w ⬝ u') has the law of the
    Cholesky image of a standard Gaussian in ℝ² for the Gram matrix of (u, u'). -/
theorem map_pair {d : ℕ} (hd : 2 ≤ d) (u u' : Fin d → ℝ) :
    (Programs.stdG (Fin d)).map (fun w => (w ⬝ᵥ u, w ⬝ᵥ u'))
      = (Programs.stdG (Fin 2)).map (chol (gram u u')) := by
  obtain ⟨e1, e2, he1, he2, he12, hu, hu'⟩ := pair_orthonormal hd u u'
  set E : Matrix (Fin 2) (Fin d) ℝ := Matrix.of ![e1, e2]
  set L : (Fin d → ℝ) →ₗ[ℝ] (Fin 2 → ℝ) := Matrix.mulVecLin E
  have hcoef : ∀ i a, Programs.coefOf L i a = E i a := by
    intro i a
    simp only [Programs.coefOf, L, Matrix.mulVecLin_apply, mulVec_single_one, Matrix.col_apply]
  have hon : ∀ i j, ∑ a, Programs.coefOf L i a * Programs.coefOf L j a = if i = j then 1 else 0 := by
    intro i j
    simp only [hcoef]
    fin_cases i <;> fin_cases j <;> simp [E, dotProduct] at he1 he2 he12 ⊢
    · exact he1
    · exact he12
    · rw [← he12]
      exact Finset.sum_congr rfl fun a _ => mul_comm _ _
    · exact he2
  have hmap := Programs.map_linear_orthonormal L hon
  have hfun : (fun w : Fin d → ℝ => (w ⬝ᵥ u, w ⬝ᵥ u')) = chol (gram u u') ∘ L := by
    funext w
    have h0 : L w 0 = e1 ⬝ᵥ w := rfl
    have h1 : L w 1 = e2 ⬝ᵥ w := rfl
    have hA : w ⬝ᵥ u = Real.sqrt (u ⬝ᵥ u) * (e1 ⬝ᵥ w) := by
      conv_lhs => rw [hu]
      rw [dotProduct_smul, smul_eq_mul, dotProduct_comm w e1]
    have hB : w ⬝ᵥ u' = (u ⬝ᵥ u') / Real.sqrt (u ⬝ᵥ u) * (e1 ⬝ᵥ w)
        + Real.sqrt (u' ⬝ᵥ u' - (u ⬝ᵥ u') ^ 2 / (u ⬝ᵥ u)) * (e2 ⬝ᵥ w) := by
      conv_lhs => rw [hu']
      rw [dotProduct_add, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul, dotProduct_comm w e1,
        dotProduct_comm w e2]
    simp only [Function.comp, chol, gram, h0, h1]
    rw [hA, hB]
  rw [hfun, ← Measure.map_map (measurable_chol _) (LinearMap.continuous_of_finiteDimensional L).measurable, hmap]

end TensorEngine.Rates
