/- limit_readout_class_identities and iid_label_integration (P115 (1)-(2), step 2): the limit readout's class compression and its label integration. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Probability.Independence.Integration
import TensorEngine.Proofs.KappaKernel.Batch

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace KappaEstimator

lemma class_residual_dot {K : ℕ} (hK : 0 < K) (c d : Fin K) :
    ((fun _ => (K : ℝ)⁻¹) - Pi.single c (1 : ℝ)) ⬝ᵥ
        ((fun _ => (K : ℝ)⁻¹) - Pi.single d (1 : ℝ))
      = (if c = d then 1 else 0) - (K : ℝ)⁻¹ := by
  have hK0 : (K : ℝ) ≠ 0 := by exact_mod_cast hK.ne'
  have huu : (fun _ : Fin K => (K : ℝ)⁻¹) ⬝ᵥ (fun _ : Fin K => (K : ℝ)⁻¹)
      = (K : ℝ)⁻¹ := by
    simp only [dotProduct, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    calc
      (K : ℝ) * ((K : ℝ)⁻¹ * (K : ℝ)⁻¹)
          = ((K : ℝ) * (K : ℝ)⁻¹) * (K : ℝ)⁻¹ := by ring
      _ = (K : ℝ)⁻¹ := by rw [mul_inv_cancel₀ hK0, one_mul]
  simp only [sub_dotProduct, dotProduct_sub, dotProduct_single, single_dotProduct,
    one_mul, mul_one, huu]
  by_cases hcd : c = d
  · subst d
    simp only [Pi.sub_apply, Pi.single_apply, eq_self_iff_true, ite_true]
    ring
  · simp only [Pi.sub_apply, Pi.single_apply, if_neg hcd, if_neg (Ne.symm hcd)]
    ring

lemma class_label_moments {K : ℕ} {π : Fin K → ℝ} (hπ : ∑ c, π c = 1) (t : ℝ) :
    (∑ c, ∑ d, π c * π d * ((if c = d then 1 else 0) - t) = ∑ c, π c ^ 2 - t) ∧
      ∑ c, π c * (1 - t) = 1 - t := by
  have hinner : ∀ c, ∑ d, π c * π d * ((if c = d then 1 else 0) - t)
      = π c ^ 2 - π c * t := by
    intro c
    simp only [mul_sub, mul_ite, mul_one, mul_zero, Finset.sum_sub_distrib,
      Finset.sum_ite_eq, Finset.mem_univ, ite_true]
    rw [← Finset.sum_mul, ← Finset.mul_sum, hπ, mul_one]
    ring
  constructor
  · simp only [hinner, Finset.sum_sub_distrib, ← Finset.sum_mul, hπ, one_mul]
  · rw [← Finset.sum_mul, hπ, one_mul]

lemma iidE_two_coords {K n : ℕ} {π : Fin K → ℝ} (hπ : ∑ c, π c = 1)
    {i j : Fin n} (hij : i ≠ j) (g : Fin K → Fin K → ℝ) :
    KappaKernel.iidE π n (fun y => g (y i) (y j))
      = ∑ c, ∑ d, π c * π d * g c d := by
  have hexpand : (fun y : Fin n → Fin K => g (y i) (y j)) =
      fun y => ∑ c, (if y i = c then 1 else 0) * g c (y j) := by
    funext y
    simp only [ite_mul, one_mul, zero_mul, Finset.sum_ite_eq,
      Finset.mem_univ, ite_true]
  rw [hexpand, KappaKernel.iidE_sum]
  have hproduct : ∀ c, KappaKernel.iidE π n
      (fun y => (if y i = c then 1 else 0) * g c (y j)) =
        (∑ d, π d * (if d = c then 1 else 0)) * ∑ d, π d * g c d :=
    fun c => KappaKernel.iidE_pair hπ hij (fun d => if d = c then 1 else 0) (g c)
  simp only [hproduct, mul_ite, mul_one, mul_zero,
    Finset.sum_ite_eq', Finset.mem_univ, ite_true, Finset.mul_sum]
  exact Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun d _ => by ring

/-- A function of a finite-valued random variable is integrable (bounded). -/
lemma label_fun_integrable {Ω α : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    [Fintype α] [MeasurableSpace α] [DiscreteMeasurableSpace α] {y : Ω → α} (hy : Measurable y) (g : α → ℝ) :
    Integrable fun ω => g (y ω) := by
  refine (integrable_const (∑ c, |g c|)).mono' (Measurable.of_discrete.comp hy).aestronglyMeasurable
    (ae_of_all _ fun ω => ?_)
  rw [Real.norm_eq_abs]
  exact Finset.single_le_sum (f := fun c => |g c|) (fun c _ => abs_nonneg (g c)) (Finset.mem_univ (y ω))

/-- Two independent labels of law π agree with probability |π|². -/
lemma label_agree_integral {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {K : ℕ} (π : Fin K → ℝ) {y z : Ω → Fin K} (hy : Measurable y) (hz : Measurable z) (hyz : IndepFun y z)
    (hly : ∀ d, ∫ ω, (if y ω = d then (1 : ℝ) else 0) = π d)
    (hlz : ∀ d, ∫ ω, (if z ω = d then (1 : ℝ) else 0) = π d) :
    ∫ ω, (if y ω = z ω then (1 : ℝ) else 0) = ∑ c, π c ^ 2 := by
  have hsplit : ∀ ω, (if y ω = z ω then (1 : ℝ) else 0)
      = ∑ c, (if y ω = c then (1 : ℝ) else 0) * (if z ω = c then 1 else 0) := by
    intro ω
    by_cases h : y ω = z ω <;> simp [h]
  simp only [hsplit]
  rw [integral_finsetSum _ fun c _ => label_fun_integrable (hy.prodMk hz)
    (fun p => (if p.1 = c then (1 : ℝ) else 0) * (if p.2 = c then 1 else 0))]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [hyz.integral_fun_comp_mul_comp (f := fun d => if d = c then (1 : ℝ) else 0)
    (g := fun d => if d = c then (1 : ℝ) else 0) hy.aemeasurable hz.aemeasurable
    Measurable.of_discrete.aestronglyMeasurable Measurable.of_discrete.aestronglyMeasurable, hly, hlz, pow_two]

/-- E (∑ x_i e_i)² = ∑ x_i² for pairwise independent, centred, unit-variance e_i: the cross terms vanish. -/
lemma centred_sum_sq {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {n : ℕ}
    (e : Fin n → Ω → ℝ) (x : Fin n → ℝ) (hL2 : ∀ i, MemLp (e i) 2)
    (hind : ∀ i j, i ≠ j → IndepFun (e i) (e j)) (hmean : ∀ i, ∫ ω, e i ω = 0)
    (hvar : ∀ i, ∫ ω, e i ω ^ 2 = 1) :
    ∫ ω, (∑ i, x i * e i ω) ^ 2 = ∑ i, x i ^ 2 := by
  have hpair : ∀ i j, ∫ ω, e i ω * e j ω = if i = j then 1 else 0 := by
    intro i j
    by_cases hij : i = j
    · subst j
      rw [if_pos rfl]
      simpa only [pow_two] using hvar i
    · rw [if_neg hij, (hind i j hij).integral_fun_mul_eq_mul_integral (hL2 i).aestronglyMeasurable
        (hL2 j).aestronglyMeasurable]
      simp only [hmean, mul_zero]
  have hexpand : ∀ ω, (∑ i, x i * e i ω) ^ 2 = ∑ i, ∑ j, x i * x j * (e i ω * e j ω) := by
    intro ω
    rw [pow_two, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  simp only [hexpand]
  have hint : ∀ i j, Integrable fun ω => x i * x j * (e i ω * e j ω) := fun i j =>
    ((hL2 i).integrable_mul (hL2 j)).const_mul _
  rw [integral_finsetSum Finset.univ (f := fun i ω => ∑ j, x i * x j * (e i ω * e j ω))
    fun i _ => integrable_finsetSum _ fun j _ => hint i j]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum Finset.univ (f := fun j ω => x i * x j * (e i ω * e j ω)) fun j _ => hint i j]
  simp only [integral_const_mul, hpair, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq, Finset.mem_univ,
    ite_true, pow_two]

theorem limit_readout_class_identities :
  ∀ {K : ℕ}, 0 < K →
    let u : Fin K → ℝ := fun _ => (K : ℝ)⁻¹
    let r0 : Fin K → Fin K → ℝ := fun y => u - Pi.single y 1
    let H0 : Matrix (Fin K) (Fin K) ℝ := Matrix.diagonal u - Matrix.vecMulVec u u
    (∀ c d : Fin K, r0 c ⬝ᵥ r0 d = (if c = d then 1 else 0) - (K : ℝ)⁻¹) ∧
    (∀ d : Fin K, Matrix.mulVec H0 (r0 d) = (K : ℝ)⁻¹ • r0 d) ∧
    (∀ c d : Fin K, r0 c ⬝ᵥ Matrix.mulVec H0 (r0 d) = (K : ℝ)⁻¹ * ((if c = d then 1 else 0) - (K : ℝ)⁻¹)) ∧
    (∀ {D : ℕ} (cls : Fin D → Fin K), Function.Injective cls →
      let C : Matrix (Fin D) (Fin D) ℝ := Matrix.of fun i j => r0 (cls i) ⬝ᵥ r0 (cls j)
      C = 1 - (K : ℝ)⁻¹ • Matrix.of (fun _ _ => (1 : ℝ)) ∧
        Matrix.mulVec C (fun _ => 1) = (1 - (D : ℝ) / K) • (fun _ => (1 : ℝ)) ∧
        ∀ x : Fin D → ℝ, ∑ i, x i = 0 → Matrix.mulVec C x = x) ∧
    ∀ {NH NT : ℕ} (lam : ℝ) (k : Matrix (Fin NH) (Fin NT) ℝ) (q : Fin NT → ℝ) (v : Fin NH → ℝ)
        (yH : Fin NH → Fin K) (yT : Fin NT → Fin K),
      let fdot : Fin NH → Fin K → ℝ := fun a => -(lam • ∑ i, (q i * k a i) • r0 (yT i))
      lam * ∑ a, ∑ i, v a * q i * k a i * ((if yH a = yT i then 1 else 0) - (K : ℝ)⁻¹)
          = -(∑ a, v a * (r0 (yH a) ⬝ᵥ fdot a)) ∧
        ∑ a, v a * (fdot a ⬝ᵥ Matrix.mulVec H0 (fdot a))
          = lam ^ 2 / K * ∑ a, ∑ i, ∑ j, v a * q i * q j * k a i * k a j *
              ((if yT i = yT j then 1 else 0) - (K : ℝ)⁻¹) := by
  intro K hK u r0 H0
  have hr : ∀ c d : Fin K, r0 c ⬝ᵥ r0 d =
      (if c = d then 1 else 0) - (K : ℝ)⁻¹ := class_residual_dot hK
  have hH : ∀ d : Fin K, Matrix.mulVec H0 (r0 d) = (K : ℝ)⁻¹ • r0 d :=
    fun d => KappaKernel.H0_mulVec (KappaKernel.sum_r0 hK d)
  have hrH : ∀ c d : Fin K, r0 c ⬝ᵥ Matrix.mulVec H0 (r0 d) =
      (K : ℝ)⁻¹ * ((if c = d then 1 else 0) - (K : ℝ)⁻¹) := by
    intro c d
    rw [hH, dotProduct_smul, smul_eq_mul, hr]
  refine ⟨hr, hH, hrH, ?_, ?_⟩
  · intro D cls hcls C
    have hentry : ∀ i j : Fin D, C i j = (if i = j then 1 else 0) - (K : ℝ)⁻¹ := by
      intro i j
      change r0 (cls i) ⬝ᵥ r0 (cls j) = _
      rw [hr]
      by_cases hij : i = j
      · subst j
        simp only [eq_self_iff_true, ite_true]
      · have hne : cls i ≠ cls j := fun h => hij (hcls h)
        simp only [hne, hij, ite_false]
    refine ⟨?_, ?_, ?_⟩
    · ext i j
      change C i j = (1 : Matrix (Fin D) (Fin D) ℝ) i j - (K : ℝ)⁻¹ * 1
      rw [hentry, Matrix.one_apply, mul_one]
    · funext i
      change ∑ j, C i j * 1 = (1 - (D : ℝ) / K) * 1
      simp only [hentry, mul_one, Finset.sum_sub_distrib, Finset.sum_ite_eq,
        Finset.mem_univ, ite_true, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul, div_eq_mul_inv]
    · intro x hx
      funext i
      change ∑ j, C i j * x j = x i
      simp only [hentry, sub_mul, ite_mul, one_mul, zero_mul, Finset.sum_sub_distrib,
        Finset.sum_ite_eq, Finset.mem_univ, ite_true, ← Finset.mul_sum, hx,
        mul_zero, sub_zero]
  · intro NH NT lam k q v yH yT fdot
    constructor
    · simp only [fdot, dotProduct_neg, dotProduct_smul, dotProduct_sum,
        smul_eq_mul, hr, Finset.mul_sum, mul_neg, Finset.sum_neg_distrib, neg_neg]
      exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun i _ => by ring
    · simp only [fdot, Matrix.mulVec_neg, neg_dotProduct_neg, Matrix.mulVec_smul,
        Matrix.mulVec_sum, smul_dotProduct, dotProduct_smul, sum_dotProduct,
        dotProduct_sum, hrH, smul_eq_mul, Finset.mul_sum, div_eq_mul_inv]
      exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun i _ =>
        Finset.sum_congr rfl fun j _ => by
          simp only [eq_comm (a := yT j) (b := yT i)]
          ring

theorem iid_label_integration :
  (∀ {K NH NT : ℕ} (π : Fin K → ℝ), 0 < K → (∀ c, 0 ≤ π c) → ∑ c, π c = 1 →
    let u : Fin K → ℝ := fun _ => (K : ℝ)⁻¹
    let r0 : Fin K → Fin K → ℝ := fun y => u - Pi.single y 1
    let H0 : Matrix (Fin K) (Fin K) ℝ := Matrix.diagonal u - Matrix.vecMulVec u u
    let P : (n : ℕ) → (Fin n → Fin K) → ℝ := fun n y => ∏ i, π (y i)
    let C : (n : ℕ) → Fin n → Fin n → ℝ := fun _ i j => if i = j then 1 - (K : ℝ)⁻¹ else ∑ c, π c ^ 2 - (K : ℝ)⁻¹
    (∑ c, ∑ d, π c * π d * (r0 c ⬝ᵥ r0 d) = ∑ c, π c ^ 2 - (K : ℝ)⁻¹ ∧
      ∑ c, π c * (r0 c ⬝ᵥ r0 c) = 1 - (K : ℝ)⁻¹) ∧
    (∀ (lam : ℝ) (k : Matrix (Fin NH) (Fin NT) ℝ) (q : Fin NT → ℝ) (v : Fin NH → ℝ),
      let fdot : (Fin NT → Fin K) → Fin NH → Fin K → ℝ := fun yT a => -(lam • ∑ i, (q i * k a i) • r0 (yT i))
      ∑ yH : Fin NH → Fin K, ∑ yT : Fin NT → Fin K,
          P NH yH * P NT yT * -(∑ a, v a * (r0 (yH a) ⬝ᵥ fdot yT a))
        = lam * (∑ c, π c ^ 2 - (K : ℝ)⁻¹) * ∑ a, ∑ i, v a * q i * k a i ∧
      ∑ yT : Fin NT → Fin K, P NT yT * ∑ a, v a * (fdot yT a ⬝ᵥ Matrix.mulVec H0 (fdot yT a))
        = lam ^ 2 / K * ∑ a, ∑ i, ∑ j, v a * q i * q j * k a i * k a j * C NT i j) ∧
    ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {n : ℕ} (y : Fin n → Ω → Fin K),
      (∀ i, Measurable (y i)) →
      (∀ i j, i ≠ j → IndepFun (y i) (y j)) → (∀ i d, ∫ ω, (if y i ω = d then (1 : ℝ) else 0) = π d) →
      ∀ w : Matrix (Fin n) (Fin n) ℝ,
        ∫ ω, ∑ i, ∑ j, w i j * (r0 (y i ω) ⬝ᵥ r0 (y j ω)) = ∑ i, ∑ j, w i j * C n i j) ∧
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {n : ℕ} (e : Fin n → Ω → ℝ)
    (x : Fin n → ℝ), (∀ i, MemLp (e i) 2) →
    (∀ i j, i ≠ j → IndepFun (e i) (e j)) → (∀ i, ∫ ω, e i ω = 0) → (∀ i, ∫ ω, e i ω ^ 2 = 1) →
    ∫ ω, (∑ i, x i * e i ω) ^ 2 = ∑ i, x i ^ 2) := by
  refine ⟨?_, fun e x hL2 hind hmean hvar => centred_sum_sq e x hL2 hind hmean hvar⟩
  intro K NH NT π hK _ hπ u r0 H0 P C
  have hr : ∀ c d : Fin K, r0 c ⬝ᵥ r0 d =
      (if c = d then 1 else 0) - (K : ℝ)⁻¹ := class_residual_dot hK
  obtain ⟨_, _, _, _, hab⟩ := limit_readout_class_identities hK
  obtain ⟨hmean, hdiag⟩ := class_label_moments hπ (K : ℝ)⁻¹
  refine ⟨?_, ?_, ?_⟩
  · simpa only [hr, eq_self_iff_true, ite_true] using And.intro hmean hdiag
  · intro lam k q v fdot
    have ha : ∀ (yH : Fin NH → Fin K) (yT : Fin NT → Fin K),
        -(∑ a, v a * (r0 (yH a) ⬝ᵥ fdot yT a))
          = lam * ∑ a, ∑ i, v a * q i * k a i *
              ((if yH a = yT i then 1 else 0) - (K : ℝ)⁻¹) :=
      fun yH yT => (hab lam k q v yH yT).1.symm
    have hb : ∀ yT : Fin NT → Fin K,
        ∑ a, v a * (fdot yT a ⬝ᵥ Matrix.mulVec H0 (fdot yT a))
          = lam ^ 2 / K * ∑ a, ∑ i, ∑ j, v a * q i * q j * k a i * k a j *
              ((if yT i = yT j then 1 else 0) - (K : ℝ)⁻¹) := by
      intro yT
      exact (hab lam k q v (fun _ => ⟨0, hK⟩) yT).2
    have hcross : ∀ (a : Fin NH) (i : Fin NT),
        KappaKernel.iidE π NH (fun yH => KappaKernel.iidE π NT (fun yT =>
          (if yH a = yT i then 1 else 0) - (K : ℝ)⁻¹))
          = ∑ c, π c ^ 2 - (K : ℝ)⁻¹ := by
      intro a i
      have hinner : ∀ yH : Fin NH → Fin K,
          KappaKernel.iidE π NT (fun yT => (if yH a = yT i then 1 else 0) - (K : ℝ)⁻¹)
            = ∑ d, π d * ((if yH a = d then 1 else 0) - (K : ℝ)⁻¹) :=
        fun yH => KappaKernel.iidE_coord hπ i
          (fun d => (if yH a = d then 1 else 0) - (K : ℝ)⁻¹)
      calc
        _ = ∑ c, ∑ d, π c * π d * ((if c = d then 1 else 0) - (K : ℝ)⁻¹) := by
          simp only [hinner]
          rw [KappaKernel.iidE_coord hπ a
            (fun c => ∑ d, π d * ((if c = d then 1 else 0) - (K : ℝ)⁻¹))]
          simp only [Finset.mul_sum, mul_assoc]
        _ = _ := hmean
    have hpair : ∀ i j : Fin NT,
        KappaKernel.iidE π NT (fun yT => (if yT i = yT j then 1 else 0) - (K : ℝ)⁻¹) = C NT i j := by
      intro i j
      by_cases hij : i = j
      · subst j
        simp only [C, ite_true]
        exact (KappaKernel.iidE_coord hπ i (fun _ => 1 - (K : ℝ)⁻¹)).trans hdiag
      · rw [iidE_two_coords hπ hij
          (fun c d => (if c = d then 1 else 0) - (K : ℝ)⁻¹)]
        simp only [C, if_neg hij]
        exact hmean
    constructor
    · calc
        _ = KappaKernel.iidE π NH (fun yH => KappaKernel.iidE π NT (fun yT =>
            lam * ∑ a, ∑ i, v a * q i * k a i *
              ((if yH a = yT i then 1 else 0) - (K : ℝ)⁻¹))) := by
          simp only [KappaKernel.iidE, P, Finset.mul_sum, mul_assoc, ha]
        _ = _ := by
          simp only [KappaKernel.iidE_mul, KappaKernel.iidE_sum, hcross, Finset.mul_sum]
          exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun i _ => by ring
    · calc
        _ = KappaKernel.iidE π NT (fun yT => lam ^ 2 / K *
            ∑ a, ∑ i, ∑ j, v a * q i * q j * k a i * k a j *
              ((if yT i = yT j then 1 else 0) - (K : ℝ)⁻¹)) := by
          simp only [KappaKernel.iidE, P, hb]
        _ = _ := by
          simp only [KappaKernel.iidE_mul, KappaKernel.iidE_sum, hpair]
  · intro Ω _ _ n y hy hind hlaw w
    have hgram : ∀ i j, ∫ ω, r0 (y i ω) ⬝ᵥ r0 (y j ω) = C n i j := by
      intro i j
      simp only [hr]
      by_cases hij : i = j
      · subst j
        simp only [C, ite_true, integral_const, probReal_univ, smul_eq_mul, one_mul]
      · rw [integral_sub (label_fun_integrable ((hy i).prodMk (hy j))
            (fun p => if p.1 = p.2 then (1 : ℝ) else 0)) (integrable_const _),
          label_agree_integral π (hy i) (hy j) (hind i j hij) (hlaw i) (hlaw j)]
        simp only [C, if_neg hij, integral_const, probReal_univ, smul_eq_mul, one_mul]
    have hint : ∀ i j, Integrable fun ω => w i j * (r0 (y i ω) ⬝ᵥ r0 (y j ω)) := fun i j =>
      (label_fun_integrable ((hy i).prodMk (hy j)) (fun p => r0 p.1 ⬝ᵥ r0 p.2)).const_mul _
    rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_finsetSum _ fun j _ => hint i j]
    simp only [integral_const_mul, hgram]

end KappaEstimator
end TensorEngine
