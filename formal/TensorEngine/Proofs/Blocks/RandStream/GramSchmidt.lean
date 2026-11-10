import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.GqaWit
import TensorEngine.Proofs.Blocks.Train

/-! Gram-Schmidt of the two stream vectors and the conditional Gaussian law of the dense rows given them. -/

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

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

end TensorEngine.Blocks
