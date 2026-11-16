/- Hoeffding variance of the distinct-particle estimator (P115 (27)). -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Probability.Independence.Integration

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace KappaEstimator

lemma ustat_sum_offDiag {V : ℕ} (a : Fin V → Fin V → ℝ) :
    ∑ p, ∑ q, (if p = q then 0 else a p q)
      = (∑ p, ∑ q, a p q) - ∑ p, a p p := by
  classical
  calc
    _ = ∑ p, ((∑ q, a p q) - a p p) := by
      apply Finset.sum_congr rfl
      intro p hp
      calc
        _ = ∑ q, (a p q - if p = q then a p q else 0) := by
          apply Finset.sum_congr rfl
          intro q hq
          by_cases h : p = q
          · simp only [h, ite_true, sub_self]
          · simp only [h, ite_false, sub_zero]
        _ = _ := by simp only [Finset.sum_sub_distrib, Finset.sum_ite_eq,
          Finset.mem_univ, ite_true]
    _ = _ := Finset.sum_sub_distrib (fun p => ∑ q, a p q) (fun p => a p p)

lemma ustat_sum_offDiag_left {V : ℕ} (f : Fin V → ℝ) :
    ∑ p, ∑ q, (if p = q then 0 else f p) = ((V : ℝ) - 1) * ∑ p, f p := by
  rw [ustat_sum_offDiag]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [← Finset.mul_sum]
  ring

lemma ustat_sum_offDiag_right {V : ℕ} (f : Fin V → ℝ) :
    ∑ p : Fin V, ∑ q, (if p = q then 0 else f q) = ((V : ℝ) - 1) * ∑ q, f q := by
  rw [Finset.sum_comm]
  simpa only [eq_comm] using ustat_sum_offDiag_left f

lemma ustat_dotProduct_center {D : ℕ} (x y μ : Fin D → ℝ) :
    x ⬝ᵥ y = μ ⬝ᵥ μ + (x - μ) ⬝ᵥ μ + (y - μ) ⬝ᵥ μ
      + (x - μ) ⬝ᵥ (y - μ) := by
  simp only [dotProduct, Pi.sub_apply, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i hi
  ring

lemma ustat_pair_sum_center {V D : ℕ} (x : Fin V → Fin D → ℝ) (μ : Fin D → ℝ) :
    ∑ p, ∑ q, (if p = q then 0 else x p ⬝ᵥ x q)
      = (V : ℝ) * (V - 1) * (μ ⬝ᵥ μ)
        + 2 * (V - 1) * (∑ p, (x p - μ) ⬝ᵥ μ)
        + ∑ p, ∑ q, (if p = q then 0 else (x p - μ) ⬝ᵥ (x q - μ)) := by
  have hexpand : ∀ p q : Fin V,
      (if p = q then 0 else x p ⬝ᵥ x q)
        = (if p = q then 0 else μ ⬝ᵥ μ)
          + (if p = q then 0 else (x p - μ) ⬝ᵥ μ)
          + (if p = q then 0 else (x q - μ) ⬝ᵥ μ)
          + (if p = q then 0 else (x p - μ) ⬝ᵥ (x q - μ)) := by
    intro p q
    by_cases h : p = q
    · simp only [h, ite_true, add_zero]
    · simp only [h, ite_false]
      exact ustat_dotProduct_center (x p) (x q) μ
  simp_rw [hexpand, Finset.sum_add_distrib]
  rw [ustat_sum_offDiag_left, ustat_sum_offDiag_left, ustat_sum_offDiag_right]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

lemma ustat_centered_decomposition {V D : ℕ} (hV : 2 ≤ V)
    (x : Fin V → Fin D → ℝ) (μ : Fin D → ℝ) :
    ((V : ℝ) * (V - 1))⁻¹ * ∑ p, ∑ q, (if p = q then 0 else x p ⬝ᵥ x q)
        - μ ⬝ᵥ μ
      = (2 / V) * (∑ p, (x p - μ) ⬝ᵥ μ)
        + ((V : ℝ) * (V - 1))⁻¹ *
          ∑ p, ∑ q, (if p = q then 0 else (x p - μ) ⬝ᵥ (x q - μ)) := by
  have hVreal : (2 : ℝ) ≤ V := by exact_mod_cast hV
  have hV0 : (V : ℝ) ≠ 0 := by linarith
  have hVm1 : (V : ℝ) - 1 ≠ 0 := by linarith
  rw [ustat_pair_sum_center]
  field_simp [hV0, hVm1]
  ring

lemma ustat_dotProduct_sq_expand {D : ℕ} (x y : Fin D → ℝ) :
    (x ⬝ᵥ y) ^ 2 = ∑ i, ∑ j, (x i * x j) * (y i * y j) := by
  simp only [pow_two, dotProduct, Finset.sum_mul_sum]
  apply Finset.sum_congr rfl
  intro i hi
  apply Finset.sum_congr rfl
  intro j hj
  ring

lemma ustat_trace_sq {D : ℕ} (S : Matrix (Fin D) (Fin D) ℝ)
    (hS : ∀ i j, S i j = S j i) :
    (S * S).trace = ∑ i, ∑ j, S i j * S i j := by
  change (∑ i, (S * S) i i) = _
  simp only [Matrix.mul_apply]
  apply Finset.sum_congr rfl
  intro i hi
  apply Finset.sum_congr rfl
  intro j hj
  rw [← hS i j]

section Moments

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

lemma ustat_centered_memLp {D : ℕ} (X : Ω → Fin D → ℝ) (μ : Fin D → ℝ)
    (hX : ∀ i, MemLp (fun ω => X ω i) 2) (i : Fin D) :
    MemLp (fun ω => X ω i - μ i) 2 :=
  (hX i).sub (memLp_const (μ i))

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_mean_identDistrib {D : ℕ} (X Y : Ω → Fin D → ℝ)
    (hXY : IdentDistrib X Y) (i : Fin D) :
    ∫ ω, X ω i = ∫ ω, Y ω i :=
  (hXY.comp (measurable_pi_apply i)).integral_eq

lemma ustat_integral_centered {D : ℕ} (X Y : Ω → Fin D → ℝ)
    (hX : ∀ i, MemLp (fun ω => X ω i) 2) (hXY : IdentDistrib X Y) (i : Fin D) :
    ∫ ω, (X ω i - ∫ η, Y η i) = 0 := by
  rw [integral_sub ((hX i).integrable (by norm_num)) (integrable_const _)]
  rw [ustat_mean_identDistrib X Y hXY i]
  simp

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_covariance_identDistrib {D : ℕ} (X Y : Ω → Fin D → ℝ)
    (μ : Fin D → ℝ) (hXY : IdentDistrib X Y) (i j : Fin D) :
    ∫ ω, (X ω i - μ i) * (X ω j - μ j)
      = ∫ ω, (Y ω i - μ i) * (Y ω j - μ j) := by
  exact (hXY.comp (((measurable_pi_apply i).sub measurable_const).mul
    ((measurable_pi_apply j).sub measurable_const))).integral_eq

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_covariance_symm {D : ℕ} (X : Ω → Fin D → ℝ) (μ : Fin D → ℝ)
    (i j : Fin D) :
    ∫ ω, (X ω i - μ i) * (X ω j - μ j)
      = ∫ ω, (X ω j - μ j) * (X ω i - μ i) := by
  simp only [mul_comm]

lemma ustat_integral_centered_product_of_ne {V D : ℕ}
    (F : Fin V → Ω → Fin D → ℝ)
    (hF : ∀ p i, MemLp (fun ω => F p ω i) 2)
    (hind : iIndepFun F) (hid : ∀ p q, IdentDistrib (F p) (F q))
    (p0 p q : Fin V) (hpq : p ≠ q) (i j : Fin D) :
    ∫ ω, (F p ω i - ∫ η, F p0 η i) * (F q ω j - ∫ η, F p0 η j) = 0 := by
  let μ : Fin D → ℝ := fun i => ∫ ω, F p0 ω i
  have hpi := ustat_centered_memLp (F p) μ (hF p) i
  have hqj := ustat_centered_memLp (F q) μ (hF q) j
  have hind' : IndepFun (fun ω => F p ω i - μ i) (fun ω => F q ω j - μ j) :=
    (hind.indepFun hpq).comp ((measurable_pi_apply i).sub measurable_const)
      ((measurable_pi_apply j).sub measurable_const)
  change (∫ ω, (F p ω i - μ i) * (F q ω j - μ j)) = 0
  rw [hind'.integral_fun_mul_eq_mul_integral hpi.aestronglyMeasurable
    hqj.aestronglyMeasurable]
  rw [ustat_integral_centered (F p) (F p0) (hF p) (hid p p0) i, zero_mul]

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_integral_linear_product {D : ℕ} (X Y : Ω → Fin D → ℝ)
    (hX : ∀ i, MemLp (fun ω => X ω i) 2)
    (hY : ∀ i, MemLp (fun ω => Y ω i) 2) (μ : Fin D → ℝ) :
    ∫ ω, (X ω ⬝ᵥ μ) * (Y ω ⬝ᵥ μ)
      = ∑ i, ∑ j, ((∫ ω, X ω i * Y ω j) * μ i) * μ j := by
  have hexpand : ∀ ω, (X ω ⬝ᵥ μ) * (Y ω ⬝ᵥ μ)
      = ∑ i, ∑ j, (X ω i * Y ω j) * μ i * μ j := by
    intro ω
    simp only [dotProduct, Finset.sum_mul_sum]
    apply Finset.sum_congr rfl
    intro i hi
    apply Finset.sum_congr rfl
    intro j hj
    ring
  simp_rw [hexpand]
  have hint : ∀ i j, Integrable (fun ω => (X ω i * Y ω j) * μ i * μ j) := by
    intro i j
    exact (((hX i).integrable_mul (hY j)).mul_const (μ i)).mul_const (μ j)
  rw [integral_finsetSum _ (fun i hi => integrable_finsetSum _ (fun j hj => hint i j))]
  apply Finset.sum_congr rfl
  intro i hi
  rw [integral_finsetSum _ (fun j hj => hint i j)]
  simp only [integral_mul_const]

lemma ustat_integral_centered_linear_product {V D : ℕ}
    (F : Fin V → Ω → Fin D → ℝ)
    (hF : ∀ p i, MemLp (fun ω => F p ω i) 2)
    (hind : iIndepFun F) (hid : ∀ p q, IdentDistrib (F p) (F q))
    (p0 p q : Fin V) :
    let μ : Fin D → ℝ := fun i => ∫ ω, F p0 ω i
    let S : Matrix (Fin D) (Fin D) ℝ := Matrix.of fun i j =>
      ∫ ω, (F p0 ω i - μ i) * (F p0 ω j - μ j)
    ∫ ω, ((F p ω - μ) ⬝ᵥ μ) * ((F q ω - μ) ⬝ᵥ μ)
      = if p = q then μ ⬝ᵥ Matrix.mulVec S μ else 0 := by
  intro μ S
  rw [ustat_integral_linear_product (fun ω => F p ω - μ) (fun ω => F q ω - μ)
    (ustat_centered_memLp (F p) μ (hF p)) (ustat_centered_memLp (F q) μ (hF q)) μ]
  by_cases hpq : p = q
  · subst q
    simp only [dotProduct, Matrix.mulVec, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i hi
    apply Finset.sum_congr rfl
    intro j hj
    change ((∫ ω, (F p ω i - μ i) * (F p ω j - μ j)) * μ i) * μ j
      = μ i * ((∫ ω, (F p0 ω i - μ i) * (F p0 ω j - μ j)) * μ j)
    rw [ustat_covariance_identDistrib (F p) (F p0) μ (hid p p0) i j]
    ring
  · have hzero : ∀ i j : Fin D,
        ∫ ω, (F p ω i - μ i) * (F q ω j - μ j) = 0 := fun i j =>
      ustat_integral_centered_product_of_ne F hF hind hid p0 p q hpq i j
    simp only [ite_eq_right hpq, Pi.sub_apply, hzero, zero_mul, Finset.sum_const_zero]

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_integral_indep_dotProduct_sq {D : ℕ} (X Y : Ω → Fin D → ℝ)
    (hX : ∀ i, MemLp (fun ω => X ω i) 2)
    (hY : ∀ i, MemLp (fun ω => Y ω i) 2) (hind : IndepFun X Y) :
    ∫ ω, (X ω ⬝ᵥ Y ω) ^ 2
      = ∑ i, ∑ j, (∫ ω, X ω i * X ω j) * (∫ ω, Y ω i * Y ω j) := by
  have hind' : ∀ i j, IndepFun (fun ω => X ω i * X ω j)
      (fun ω => Y ω i * Y ω j) := by
    intro i j
    exact hind.comp ((measurable_pi_apply i).mul (measurable_pi_apply j))
      ((measurable_pi_apply i).mul (measurable_pi_apply j))
  have hint : ∀ i j, Integrable (fun ω => (X ω i * X ω j) * (Y ω i * Y ω j)) := by
    intro i j
    exact (hind' i j).integrable_mul ((hX i).integrable_mul (hX j))
      ((hY i).integrable_mul (hY j))
  simp_rw [ustat_dotProduct_sq_expand]
  rw [integral_finsetSum _ (fun i hi => integrable_finsetSum _ (fun j hj => hint i j))]
  apply Finset.sum_congr rfl
  intro i hi
  rw [integral_finsetSum _ (fun j hj => hint i j)]
  apply Finset.sum_congr rfl
  intro j hj
  exact (hind' i j).integral_fun_mul_eq_mul_integral
    ((hX i).aestronglyMeasurable.mul (hX j).aestronglyMeasurable)
    ((hY i).aestronglyMeasurable.mul (hY j).aestronglyMeasurable)

lemma ustat_integral_centered_kernel_sq {V D : ℕ} (F : Fin V → Ω → Fin D → ℝ)
    (hF : ∀ p i, MemLp (fun ω => F p ω i) 2)
    (hind : iIndepFun F) (hid : ∀ p q, IdentDistrib (F p) (F q))
    (p0 p q : Fin V) (hpq : p ≠ q) :
    let μ : Fin D → ℝ := fun i => ∫ ω, F p0 ω i
    let S : Matrix (Fin D) (Fin D) ℝ := Matrix.of fun i j =>
      ∫ ω, (F p0 ω i - μ i) * (F p0 ω j - μ j)
    ∫ ω, ((F p ω - μ) ⬝ᵥ (F q ω - μ)) ^ 2 = (S * S).trace := by
  intro μ S
  have hcenter : Measurable (fun x : Fin D → ℝ => x - μ) := by
    exact Measurable.of_eval (fun i => (measurable_pi_apply i).sub measurable_const)
  have hind' : IndepFun (fun ω => F p ω - μ) (fun ω => F q ω - μ) :=
    (hind.indepFun hpq).comp hcenter hcenter
  rw [ustat_integral_indep_dotProduct_sq (fun ω => F p ω - μ) (fun ω => F q ω - μ)
    (ustat_centered_memLp (F p) μ (hF p)) (ustat_centered_memLp (F q) μ (hF q)) hind']
  rw [ustat_trace_sq S (ustat_covariance_symm (F p0) μ)]
  apply Finset.sum_congr rfl
  intro i hi
  apply Finset.sum_congr rfl
  intro j hj
  change (∫ ω, (F p ω i - μ i) * (F p ω j - μ j)) *
      (∫ ω, (F q ω i - μ i) * (F q ω j - μ j)) = S i j * S i j
  rw [ustat_covariance_identDistrib (F p) (F p0) μ (hid p p0) i j,
    ustat_covariance_identDistrib (F q) (F p0) μ (hid q p0) i j]
  rfl

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_indep_mul_memLp (X Y : Ω → ℝ) (hX : MemLp X 2) (hY : MemLp Y 2)
    (hind : IndepFun X Y) : MemLp (fun ω => X ω * Y ω) 2 := by
  apply (memLp_two_iff_integrable_sq
    (hX.aestronglyMeasurable.mul hY.aestronglyMeasurable)).mpr
  have hs : Integrable (fun ω => X ω ^ 2 * Y ω ^ 2) :=
    (hind.comp (measurable_id.pow_const (2 : ℕ))
      (measurable_id.pow_const (2 : ℕ))).integrable_mul hX.integrable_sq hY.integrable_sq
  change Integrable (fun ω => (X ω * Y ω) ^ 2)
  simpa only [mul_pow] using hs

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_coordinate_pair_memLp {V D : ℕ} (e : Fin V → Ω → Fin D → ℝ)
    (he : ∀ p i, MemLp (fun ω => e p ω i) 2) (hind : iIndepFun e)
    (p q : Fin V) (hpq : p ≠ q) (i j : Fin D) :
    MemLp (fun ω => e p ω i * e q ω j) 2 :=
  ustat_indep_mul_memLp _ _ (he p i) (he q j)
    ((hind.indepFun hpq).comp (measurable_pi_apply i) (measurable_pi_apply j))

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_linear_memLp {D : ℕ} (X : Ω → Fin D → ℝ)
    (hX : ∀ i, MemLp (fun ω => X ω i) 2) (μ : Fin D → ℝ) :
    MemLp (fun ω => X ω ⬝ᵥ μ) 2 :=
  memLp_finsetSum _ (fun i _ => (hX i).mul_const (μ i))

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_kernel_memLp {V D : ℕ} (e : Fin V → Ω → Fin D → ℝ)
    (he : ∀ p i, MemLp (fun ω => e p ω i) 2) (hind : iIndepFun e)
    (p q : Fin V) (hpq : p ≠ q) : MemLp (fun ω => e p ω ⬝ᵥ e q ω) 2 :=
  memLp_finsetSum _ (fun i _ => ustat_coordinate_pair_memLp e he hind p q hpq i i)

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_integral_sum_mul {ι κ : Type*} [Fintype ι] [Fintype κ]
    (X : ι → Ω → ℝ) (Y : κ → Ω → ℝ)
    (hXY : ∀ i j, Integrable (fun ω => X i ω * Y j ω)) :
    ∫ ω, (∑ i, X i ω) * (∑ j, Y j ω) = ∑ i, ∑ j, ∫ ω, X i ω * Y j ω := by
  simp_rw [Finset.sum_mul_sum]
  rw [integral_finsetSum _ (fun i hi => integrable_finsetSum _ (fun j hj => hXY i j))]
  apply Finset.sum_congr rfl
  intro i hi
  exact integral_finsetSum _ (fun j hj => hXY i j)

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_integral_singleton_mul {V D : ℕ} (e : Fin V → Ω → Fin D → ℝ)
    (he : ∀ p i, MemLp (fun ω => e p ω i) 2) (hind : iIndepFun e)
    (hmean : ∀ p i, ∫ ω, e p ω i = 0) (t : Fin V) (A : Finset (Fin V))
    (ht : t ∉ A) (i : Fin D) (g : (A → Fin D → ℝ) → ℝ) (hg : Measurable g) :
    ∫ ω, e t ω i * g (fun a => e a ω) = 0 := by
  classical
  have hmeas : ∀ p, AEMeasurable (e p) := fun p =>
    aemeasurable_pi_iff.mpr (fun j => (he p j).aestronglyMeasurable.aemeasurable)
  have hd : Disjoint ({t} : Finset (Fin V)) A := by
    apply Finset.disjoint_left.mpr
    intro a ha hA
    have hat : a = t := Finset.mem_singleton.mp ha
    subst a
    exact ht hA
  have htuple := iIndepFun.indepFun_finset₀ {t} A hd hind hmeas
  have hsingle : Measurable (fun x : ({t} : Finset (Fin V)) → Fin D → ℝ =>
      x ⟨t, Finset.mem_singleton_self t⟩ i) :=
    (measurable_pi_apply i).comp (measurable_pi_apply _)
  have hsplit : IndepFun (fun ω => e t ω i) (fun ω => g (fun a => e a ω)) :=
    htuple.comp hsingle hg
  have hg' : AEStronglyMeasurable (fun ω => g (fun a => e a ω)) :=
    (hg.comp_aemeasurable (aemeasurable_pi_iff.mpr (fun a => hmeas a))).aestronglyMeasurable
  rw [hsplit.integral_fun_mul_eq_mul_integral (he t i).aestronglyMeasurable hg',
    hmean t i, zero_mul]

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_integral_triple_of_unique {V D : ℕ} (e : Fin V → Ω → Fin D → ℝ)
    (he : ∀ p i, MemLp (fun ω => e p ω i) 2) (hind : iIndepFun e)
    (hmean : ∀ p i, ∫ ω, e p ω i = 0) (t a b : Fin V)
    (hta : t ≠ a) (htb : t ≠ b) (i j k : Fin D) :
    ∫ ω, e t ω i * (e a ω j * e b ω k) = 0 := by
  classical
  let A : Finset (Fin V) := {a, b}
  let a' : A := ⟨a, by simp [A]⟩
  let b' : A := ⟨b, by simp [A]⟩
  have ha' : Measurable (fun x : A → Fin D → ℝ => x a' j) :=
    (measurable_pi_apply j).comp (measurable_pi_apply a')
  have hb' : Measurable (fun x : A → Fin D → ℝ => x b' k) :=
    (measurable_pi_apply k).comp (measurable_pi_apply b')
  exact ustat_integral_singleton_mul e he hind hmean t A (by simp [A, hta, htb]) i
    (fun x => x a' j * x b' k) (ha'.mul hb')

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_integral_quad_of_unique {V D : ℕ} (e : Fin V → Ω → Fin D → ℝ)
    (he : ∀ p i, MemLp (fun ω => e p ω i) 2) (hind : iIndepFun e)
    (hmean : ∀ p i, ∫ ω, e p ω i = 0) (t a b c : Fin V)
    (hta : t ≠ a) (htb : t ≠ b) (htc : t ≠ c) (i j k l : Fin D) :
    ∫ ω, e t ω i * (e a ω j * e b ω k * e c ω l) = 0 := by
  classical
  let A : Finset (Fin V) := {a, b, c}
  let a' : A := ⟨a, by simp [A]⟩
  let b' : A := ⟨b, by simp [A]⟩
  let c' : A := ⟨c, by simp [A]⟩
  have ha' : Measurable (fun x : A → Fin D → ℝ => x a' j) :=
    (measurable_pi_apply j).comp (measurable_pi_apply a')
  have hb' : Measurable (fun x : A → Fin D → ℝ => x b' k) :=
    (measurable_pi_apply k).comp (measurable_pi_apply b')
  have hc' : Measurable (fun x : A → Fin D → ℝ => x c' l) :=
    (measurable_pi_apply l).comp (measurable_pi_apply c')
  exact ustat_integral_singleton_mul e he hind hmean t A (by simp [A, hta, htb, htc]) i
    (fun x => x a' j * x b' k * x c' l) ((ha'.mul hb').mul hc')

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_integral_linear_kernel {V D : ℕ} (e : Fin V → Ω → Fin D → ℝ)
    (he : ∀ p i, MemLp (fun ω => e p ω i) 2) (hind : iIndepFun e)
    (hmean : ∀ p i, ∫ ω, e p ω i = 0) (μ : Fin D → ℝ)
    (r p q : Fin V) (hpq : p ≠ q) :
    ∫ ω, (e r ω ⬝ᵥ μ) * (e p ω ⬝ᵥ e q ω) = 0 := by
  change (∫ ω, (∑ i, e r ω i * μ i) * (∑ j, e p ω j * e q ω j)) = 0
  rw [ustat_integral_sum_mul _ _ (fun i j =>
    ((he r i).mul_const (μ i)).integrable_mul
      (ustat_coordinate_pair_memLp e he hind p q hpq j j))]
  apply Finset.sum_eq_zero
  intro i hi
  apply Finset.sum_eq_zero
  intro j hj
  have hzero : ∫ ω, e r ω i * (e p ω j * e q ω j) = 0 := by
    by_cases hrp : r = p
    · subst r
      calc
        _ = ∫ ω, e q ω j * (e p ω i * e p ω j) := by
          congr 1
          funext ω
          ring
        _ = 0 := ustat_integral_triple_of_unique e he hind hmean q p p
          hpq.symm hpq.symm j i j
    · calc
        _ = ∫ ω, e p ω j * (e r ω i * e q ω j) := by
          congr 1
          funext ω
          ring
        _ = 0 := ustat_integral_triple_of_unique e he hind hmean p r q
          (fun h => hrp h.symm) hpq j i j
  calc
    _ = (∫ ω, e r ω i * (e p ω j * e q ω j)) * μ i := by
      rw [← integral_mul_const]
      congr 1
      funext ω
      ring
    _ = 0 := by rw [hzero, zero_mul]

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_integral_kernel_unmatched {V D : ℕ} (e : Fin V → Ω → Fin D → ℝ)
    (he : ∀ p i, MemLp (fun ω => e p ω i) 2) (hind : iIndepFun e)
    (hmean : ∀ p i, ∫ ω, e p ω i = 0) (p q r s : Fin V)
    (hpq : p ≠ q) (hrs : r ≠ s) (hmatch : ¬ (p = r ∧ q = s))
    (hswap : ¬ (p = s ∧ q = r)) :
    ∫ ω, (e p ω ⬝ᵥ e q ω) * (e r ω ⬝ᵥ e s ω) = 0 := by
  change (∫ ω, (∑ i, e p ω i * e q ω i) * (∑ j, e r ω j * e s ω j)) = 0
  rw [ustat_integral_sum_mul _ _ (fun i j =>
    (ustat_coordinate_pair_memLp e he hind p q hpq i i).integrable_mul
      (ustat_coordinate_pair_memLp e he hind r s hrs j j))]
  apply Finset.sum_eq_zero
  intro i hi
  apply Finset.sum_eq_zero
  intro j hj
  by_cases hpr : p = r
  · subst r
    have hqs : q ≠ s := fun h => hmatch ⟨rfl, h⟩
    calc
      _ = ∫ ω, e q ω i * (e p ω i * e p ω j * e s ω j) := by
        congr 1
        funext ω
        ring
      _ = 0 := ustat_integral_quad_of_unique e he hind hmean q p p s
        hpq.symm hpq.symm hqs i i j j
  · by_cases hps : p = s
    · subst s
      have hqr : q ≠ r := fun h => hswap ⟨rfl, h⟩
      calc
        _ = ∫ ω, e q ω i * (e p ω i * e r ω j * e p ω j) := by
          congr 1
          funext ω
          ring
        _ = 0 := ustat_integral_quad_of_unique e he hind hmean q p r p
          hpq.symm hqr hpq.symm i i j j
    · calc
        _ = ∫ ω, e p ω i * (e q ω i * e r ω j * e s ω j) := by
          congr 1
          funext ω
          ring
        _ = 0 := ustat_integral_quad_of_unique e he hind hmean p q r s
          hpq hpr hps i i j j

omit [IsProbabilityMeasure (volume : Measure Ω)] in
lemma ustat_integral_sq_add (X Y : Ω → ℝ) (hX : MemLp X 2) (hY : MemLp Y 2)
    (a b : ℝ) :
    ∫ ω, (a * X ω + b * Y ω) ^ 2
      = a ^ 2 * (∫ ω, X ω ^ 2) + (2 * a * b) * (∫ ω, X ω * Y ω)
        + b ^ 2 * (∫ ω, Y ω ^ 2) := by
  have hexpand : ∀ ω, (a * X ω + b * Y ω) ^ 2
      = a ^ 2 * X ω ^ 2 + (2 * a * b) * (X ω * Y ω) + b ^ 2 * Y ω ^ 2 := by
    intro ω
    ring
  simp_rw [hexpand]
  have hXX : Integrable (fun ω => a ^ 2 * X ω ^ 2) :=
    hX.integrable_sq.const_mul (a ^ 2)
  have hXY : Integrable (fun ω => (2 * a * b) * (X ω * Y ω)) :=
    (hX.integrable_mul hY).const_mul (2 * a * b)
  have hYY : Integrable (fun ω => b ^ 2 * Y ω ^ 2) :=
    hY.integrable_sq.const_mul (b ^ 2)
  rw [integral_add
      (f := fun ω => a ^ 2 * X ω ^ 2 + (2 * a * b) * (X ω * Y ω))
      (hXX.add hXY) hYY,
    integral_add hXX hXY]
  simp only [integral_const_mul]

end Moments

lemma ustat_matching_sum {V : ℕ} (T : ℝ) :
    ∑ a : Fin V × Fin V, ∑ b : Fin V × Fin V,
      (if a.1 = a.2 then 0 else
        (if b = a then T else 0) + (if b = (a.2, a.1) then T else 0))
      = 2 * (V : ℝ) * (V - 1) * T := by
  classical
  have hinner : ∀ a : Fin V × Fin V,
      (∑ b : Fin V × Fin V, if a.1 = a.2 then 0 else
        (if b = a then T else 0) + (if b = (a.2, a.1) then T else 0))
        = if a.1 = a.2 then 0 else 2 * T := by
    intro a
    by_cases ha : a.1 = a.2
    · simp only [ite_eq_left ha, Finset.sum_const_zero]
    · simp only [ite_eq_right ha, Finset.sum_add_distrib, Finset.sum_ite_eq',
        Finset.mem_univ, ite_true]
      ring
  simp_rw [hinner]
  rw [Fintype.sum_prod_type, ustat_sum_offDiag_left]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

theorem ustat_variance :
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {V D : ℕ} (F : Fin V → Ω → Fin D → ℝ), 2 ≤ V →
    (∀ p i, MemLp (fun ω => F p ω i) 2) → iIndepFun F → (∀ p q, IdentDistrib (F p) (F q)) → ∀ p0 : Fin V,
    let μ : Fin D → ℝ := fun i => ∫ ω, F p0 ω i
    let S : Matrix (Fin D) (Fin D) ℝ := Matrix.of fun i j => ∫ ω, (F p0 ω i - μ i) * (F p0 ω j - μ j)
    let B : Ω → ℝ := fun ω => ((V : ℝ) * (V - 1))⁻¹ * ∑ p, ∑ q, (if p = q then 0 else F p ω ⬝ᵥ F q ω)
    ∫ ω, (B ω - μ ⬝ᵥ μ) ^ 2
      = 4 / V * (μ ⬝ᵥ Matrix.mulVec S μ) + 2 / ((V : ℝ) * (V - 1)) * (S * S).trace) := by
  classical
  intro Ω _ _ V D F hV hF hind hid p0 μ S B
  let e : Fin V → Ω → Fin D → ℝ := fun p ω => F p ω - μ
  let H : Fin V → Ω → ℝ := fun p ω => e p ω ⬝ᵥ μ
  let K : (Fin V × Fin V) → Ω → ℝ := fun a ω =>
    if a.1 = a.2 then 0 else e a.1 ω ⬝ᵥ e a.2 ω
  let X : Ω → ℝ := fun ω => ∑ p, H p ω
  let Y : Ω → ℝ := fun ω => ∑ a, K a ω
  have he : ∀ p i, MemLp (fun ω => e p ω i) 2 := fun p =>
    ustat_centered_memLp (F p) μ (hF p)
  have hcenter : Measurable (fun x : Fin D → ℝ => x - μ) :=
    Measurable.of_eval (fun i => (measurable_pi_apply i).sub measurable_const)
  have hinde : iIndepFun e := hind.comp (fun _ x => x - μ) (fun _ => hcenter)
  have hmean : ∀ p i, ∫ ω, e p ω i = 0 := fun p i =>
    ustat_integral_centered (F p) (F p0) (hF p) (hid p p0) i
  have hH : ∀ p, MemLp (H p) 2 := fun p => ustat_linear_memLp (e p) (he p) μ
  have hK : ∀ a, MemLp (K a) 2 := by
    intro a
    by_cases ha : a.1 = a.2
    · simpa only [K, ite_eq_left ha] using
        (memLp_const (0 : ℝ) : MemLp (fun _ : Ω => (0 : ℝ)) 2)
    · simpa only [K, ite_eq_right ha] using ustat_kernel_memLp e he hinde a.1 a.2 ha
  have hX : MemLp X 2 := memLp_finsetSum _ (fun p hp => hH p)
  have hY : MemLp Y 2 := memLp_finsetSum _ (fun a ha => hK a)
  have hHH : ∀ p q, ∫ ω, H p ω * H q ω
      = if p = q then μ ⬝ᵥ Matrix.mulVec S μ else 0 := fun p q =>
    ustat_integral_centered_linear_product F hF hind hid p0 p q
  have hXX : ∫ ω, X ω ^ 2 = (V : ℝ) * (μ ⬝ᵥ Matrix.mulVec S μ) := by
    change (∫ ω, (∑ p, H p ω) ^ 2) = _
    simp only [pow_two]
    rw [ustat_integral_sum_mul H H (fun p q => (hH p).integrable_mul (hH q))]
    simp_rw [hHH]
    simp only [Finset.sum_ite_eq, Finset.mem_univ, ite_true, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hHK : ∀ p a, ∫ ω, H p ω * K a ω = 0 := by
    intro p a
    by_cases ha : a.1 = a.2
    · simp only [K, ite_eq_left ha, mul_zero, integral_zero]
    · simp only [H, K, ite_eq_right ha]
      exact ustat_integral_linear_kernel e he hinde hmean μ p a.1 a.2 ha
  have hXY : ∫ ω, X ω * Y ω = 0 := by
    change (∫ ω, (∑ p, H p ω) * (∑ a, K a ω)) = 0
    rw [ustat_integral_sum_mul H K (fun p a => (hH p).integrable_mul (hK a))]
    simp only [hHK, Finset.sum_const_zero]
  have hsq : ∀ p q, p ≠ q → ∫ ω, (e p ω ⬝ᵥ e q ω) ^ 2 = (S * S).trace :=
    fun p q hpq => ustat_integral_centered_kernel_sq F hF hind hid p0 p q hpq
  have hKK : ∀ a b : Fin V × Fin V, ∫ ω, K a ω * K b ω
      = if a.1 = a.2 then 0 else
        (if b = a then (S * S).trace else 0)
          + (if b = (a.2, a.1) then (S * S).trace else 0) := by
    intro a b
    by_cases ha : a.1 = a.2
    · simp only [K, ite_eq_left ha, zero_mul, integral_zero]
    · simp only [K, ite_eq_right ha]
      by_cases hba : b = a
      · subst b
        have hswap : a ≠ (a.2, a.1) := fun h => ha (congrArg Prod.fst h)
        simp only [ite_eq_right ha, ite_eq_right hswap, ite_true, add_zero]
        simpa only [pow_two] using hsq a.1 a.2 ha
      · by_cases hbs : b = (a.2, a.1)
        · subst b
          have hswap : (a.2, a.1) ≠ a := fun h => ha (congrArg Prod.fst h).symm
          have harev : a.2 ≠ a.1 := fun h => ha h.symm
          simp only [ite_eq_right harev, ite_eq_right hswap, ite_true, zero_add]
          have hcomm : ∀ ω, e a.2 ω ⬝ᵥ e a.1 ω = e a.1 ω ⬝ᵥ e a.2 ω :=
            fun ω => dotProduct_comm _ _
          simp_rw [hcomm]
          simpa only [pow_two] using hsq a.1 a.2 ha
        · rw [ite_eq_right hba, ite_eq_right hbs, add_zero]
          by_cases hb : b.1 = b.2
          · simp only [ite_eq_left hb, mul_zero, integral_zero]
          · simp only [ite_eq_right hb]
            apply ustat_integral_kernel_unmatched e he hinde hmean a.1 a.2 b.1 b.2 ha hb
            · intro h
              exact hba (Prod.ext h.1.symm h.2.symm)
            · intro h
              exact hbs (Prod.ext h.2.symm h.1.symm)
  have hYY : ∫ ω, Y ω ^ 2 = 2 * (V : ℝ) * (V - 1) * (S * S).trace := by
    change (∫ ω, (∑ a, K a ω) ^ 2) = _
    simp only [pow_two]
    rw [ustat_integral_sum_mul K K (fun a b => (hK a).integrable_mul (hK b))]
    simp_rw [hKK]
    exact ustat_matching_sum (S * S).trace
  have hdecomp : ∀ ω, B ω - μ ⬝ᵥ μ
      = (2 / V) * X ω + ((V : ℝ) * (V - 1))⁻¹ * Y ω := by
    intro ω
    simpa only [B, X, Y, H, K, e, Fintype.sum_prod_type] using
      ustat_centered_decomposition hV (fun p => F p ω) μ
  simp_rw [hdecomp]
  rw [ustat_integral_sq_add X Y hX hY, hXX, hXY, hYY]
  have hVreal : (2 : ℝ) ≤ V := by exact_mod_cast hV
  have hV0 : (V : ℝ) ≠ 0 := by linarith
  have hVm1 : (V : ℝ) - 1 ≠ 0 := by linarith
  field_simp [hV0, hVm1]
  ring

end KappaEstimator
end TensorEngine
