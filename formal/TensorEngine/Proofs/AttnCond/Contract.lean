/- The score contraction at init, conditionally on the block's input (claim `contract_init_forward`).

   The probability space is a product: (the input x) × (the randomness of the query projection) × (the randomness of
   the key projection), with the product measure. The query row is a function A x p of the input and its own
   randomness p, the key row a function B x w of the input and its own randomness w. Given x, the two rows are
   independent (they read the same x, but through independent weights); unconditionally they are not (q = W_q x and
   k = W_k x have squared norms that move together with x).

   * `prod_sum_sq`: for fixed x, E[(Σ_c a_c b_c)²] = Σ_{c,c'} E[a_c a_c'] E[b_c b_c'] for independent rows in L².
   * `contract_init_forward_conditional`: with the query's second-moment matrix sa(x)² I and the key row's squared
     norm d sb(x)² given x, E[S²] = factor² d E_x[sa(x)² sb(x)²], for every pair (q, k), the self score included.
-/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.AttnCond

open Ops

/-- Independent L² rows a(p), b(w): the square of their inner product is integrable over the product measure and its
    expectation is Σ_{c,c'} E[a_c a_c'] E[b_c b_c'] (only independence of the two rows is used). -/
theorem prod_sum_sq {P Q : Type*} [MeasurableSpace P] [MeasurableSpace Q] (μP : Measure P) (μQ : Measure Q)
    [IsProbabilityMeasure μP] [IsProbabilityMeasure μQ] {d : ℕ} (a : P → Fin d → ℝ) (b : Q → Fin d → ℝ)
    (ha : ∀ c, MemLp (fun p => a p c) 2 μP) (hb : ∀ c, MemLp (fun w => b w c) 2 μQ) :
    Integrable (fun z : P × Q => (∑ c, a z.1 c * b z.2 c) ^ 2) (μP.prod μQ) ∧
      ∫ z, (∑ c, a z.1 c * b z.2 c) ^ 2 ∂(μP.prod μQ)
        = ∑ c, ∑ c', (∫ p, a p c * a p c' ∂μP) * ∫ w, b w c * b w c' ∂μQ := by
  have hexp : ∀ z : P × Q, (∑ c, a z.1 c * b z.2 c) ^ 2
      = ∑ c, ∑ c', (a z.1 c * a z.1 c') * (b z.2 c * b z.2 c') := by
    intro z
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun c' _ => by ring
  have hterm : ∀ c c', Integrable (fun z : P × Q => (a z.1 c * a z.1 c') * (b z.2 c * b z.2 c')) (μP.prod μQ) :=
    fun c c' => ((ha c).integrable_mul (ha c')).mul_prod ((hb c).integrable_mul (hb c'))
  simp_rw [hexp]
  refine ⟨integrable_finset_sum _ fun c _ => integrable_finset_sum _ fun c' _ => hterm c c', ?_⟩
  rw [integral_finset_sum _ fun c _ => integrable_finset_sum _ fun c' _ => hterm c c']
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [integral_finset_sum _ fun c' _ => hterm c c']
  exact Finset.sum_congr rfl fun c' _ =>
    integral_prod_mul (μ := μP) (ν := μQ) (fun p => a p c * a p c') (fun w => b w c * b w c')

/-- **The score at init, conditionally on the input.** -/
theorem contract_init_forward_conditional
    {X P Q : Type*} [MeasurableSpace X] [MeasurableSpace P] [MeasurableSpace Q]
    (μX : Measure X) (μP : Measure P) (μQ : Measure Q)
    [IsProbabilityMeasure μX] [IsProbabilityMeasure μP] [IsProbabilityMeasure μQ]
    (Tq Tk d : ℕ) (factor : ℝ) (sa sb : X → ℝ)
    (A : X → P → Fin Tq → Fin d → ℝ) (B : X → Q → Fin Tk → Fin d → ℝ) (q : Fin Tq) (k : Fin Tk)
    (hAm : ∀ c, Measurable fun z : X × P => A z.1 z.2 q c)
    (hBm : ∀ c, Measurable fun z : X × Q => B z.1 z.2 k c)
    (hA2 : ∀ x c, MemLp (fun p => A x p q c) 2 μP)
    (hB2 : ∀ x c, MemLp (fun w => B x w k c) 2 μQ)
    (hiso : ∀ x c c', ∫ p, A x p q c * A x p q c' ∂μP = if c = c' then sa x ^ 2 else 0)
    (htr : ∀ x, ∑ c, ∫ w, B x w k c ^ 2 ∂μQ = d * sb x ^ 2)
    (hint : Integrable (fun x => sa x ^ 2 * sb x ^ 2) μX) :
    Integrable (fun z : X × P × Q =>
        (Ops.contract factor (fun i c => A z.1 z.2.1 i c) (fun j c => B z.1 z.2.2 j c) q k) ^ 2)
        (μX.prod (μP.prod μQ)) ∧
      ∫ z, (Ops.contract factor (fun i c => A z.1 z.2.1 i c) (fun j c => B z.1 z.2.2 j c) q k) ^ 2
          ∂(μX.prod (μP.prod μQ))
        = factor ^ 2 * ((d : ℝ) * ∫ x, sa x ^ 2 * sb x ^ 2 ∂μX) ∧
      ∀ ca Ca cb Cb : ℝ, 0 ≤ ca → 0 ≤ cb → (∀ x, ca ≤ sa x ^ 2 ∧ sa x ^ 2 ≤ Ca) →
        (∀ x, cb ≤ sb x ^ 2 ∧ sb x ^ 2 ≤ Cb) →
        factor ^ 2 * ((d : ℝ) * (ca * cb))
            ≤ ∫ z, (Ops.contract factor (fun i c => A z.1 z.2.1 i c) (fun j c => B z.1 z.2.2 j c) q k) ^ 2
                ∂(μX.prod (μP.prod μQ)) ∧
          ∫ z, (Ops.contract factor (fun i c => A z.1 z.2.1 i c) (fun j c => B z.1 z.2.2 j c) q k) ^ 2
              ∂(μX.prod (μP.prod μQ)) ≤ factor ^ 2 * ((d : ℝ) * (Ca * Cb)) := by
  set S : X × P × Q → ℝ := fun z =>
    (Ops.contract factor (fun i c => A z.1 z.2.1 i c) (fun j c => B z.1 z.2.2 j c) q k) ^ 2 with hSdef
  -- for fixed x: the inner integral over (p, w)
  have hinner : ∀ x, Integrable (fun y : P × Q => S (x, y)) (μP.prod μQ) ∧
      ∫ y, S (x, y) ∂(μP.prod μQ) = factor ^ 2 * ((d : ℝ) * (sa x ^ 2 * sb x ^ 2)) := by
    intro x
    obtain ⟨hI, hV⟩ := prod_sum_sq μP μQ (fun p c => A x p q c) (fun w c => B x w k c) (hA2 x) (hB2 x)
    have hS : ∀ y : P × Q, S (x, y) = (∑ c, A x y.1 q c * B x y.2 k c) ^ 2 * factor ^ 2 := by
      intro y
      simp only [hSdef, contract_apply]
      ring
    simp_rw [hS]
    refine ⟨hI.mul_const _, ?_⟩
    rw [integral_mul_const, hV]
    simp only [hiso, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
    have hb : ∀ c, ∫ w, B x w k c * B x w k c ∂μQ = ∫ w, B x w k c ^ 2 ∂μQ := fun c => by
      simp only [sq]
    simp_rw [hb]
    rw [← Finset.mul_sum, htr x]
    ring
  -- measurability on the whole product
  have hmeas : Measurable S := by
    have hA : ∀ c, Measurable fun z : X × P × Q => A z.1 z.2.1 q c := fun c =>
      (hAm c).comp (measurable_fst.prodMk (measurable_fst.comp measurable_snd))
    have hB : ∀ c, Measurable fun z : X × P × Q => B z.1 z.2.2 k c := fun c =>
      (hBm c).comp (measurable_fst.prodMk (measurable_snd.comp measurable_snd))
    have hsum : Measurable fun z : X × P × Q => ∑ c, A z.1 z.2.1 q c * B z.1 z.2.2 k c :=
      Finset.measurable_sum _ fun c _ => (hA c).mul (hB c)
    have : S = fun z => ((∑ c, A z.1 z.2.1 q c * B z.1 z.2.2 k c) * factor) ^ 2 := by
      funext z
      simp only [hSdef, contract_apply]
    rw [this]
    exact (hsum.mul_const _).pow_const 2
  have hSint : Integrable S (μX.prod (μP.prod μQ)) := by
    refine (integrable_prod_iff hmeas.aestronglyMeasurable).2 ⟨ae_of_all _ fun x => (hinner x).1, ?_⟩
    have hnorm : ∀ x, ∫ y, ‖S (x, y)‖ ∂(μP.prod μQ) = factor ^ 2 * ((d : ℝ) * (sa x ^ 2 * sb x ^ 2)) := by
      intro x
      rw [← (hinner x).2]
      refine integral_congr_ae (ae_of_all _ fun y => ?_)
      exact Real.norm_of_nonneg (sq_nonneg _)
    simp_rw [hnorm]
    exact (hint.const_mul (d : ℝ)).const_mul (factor ^ 2)
  have hval : ∫ z, S z ∂(μX.prod (μP.prod μQ))
      = factor ^ 2 * ((d : ℝ) * ∫ x, sa x ^ 2 * sb x ^ 2 ∂μX) := by
    rw [integral_prod S hSint]
    simp_rw [(hinner _).2]
    rw [integral_const_mul, integral_const_mul]
  refine ⟨hSint, hval, fun ca Ca cb Cb hca hcb ha hb => ?_⟩
  have hprod_le : ∀ x, ca * cb ≤ sa x ^ 2 * sb x ^ 2 ∧ sa x ^ 2 * sb x ^ 2 ≤ Ca * Cb := by
    intro x
    obtain ⟨ha1, ha2⟩ := ha x
    obtain ⟨hb1, hb2⟩ := hb x
    exact ⟨mul_le_mul ha1 hb1 hcb (sq_nonneg _),
      mul_le_mul ha2 hb2 (sq_nonneg _) ((sq_nonneg _).trans ha2)⟩
  have hlow : ca * cb ≤ ∫ x, sa x ^ 2 * sb x ^ 2 ∂μX := by
    have := integral_mono (integrable_const (ca * cb)) hint fun x => (hprod_le x).1
    simpa using this
  have hup : ∫ x, sa x ^ 2 * sb x ^ 2 ∂μX ≤ Ca * Cb := by
    have := integral_mono hint (integrable_const (Ca * Cb)) fun x => (hprod_le x).2
    simpa using this
  have hf : 0 ≤ factor ^ 2 * (d : ℝ) := by positivity
  rw [hval]
  constructor
  · calc factor ^ 2 * ((d : ℝ) * (ca * cb)) = factor ^ 2 * (d : ℝ) * (ca * cb) := by ring
      _ ≤ factor ^ 2 * (d : ℝ) * ∫ x, sa x ^ 2 * sb x ^ 2 ∂μX := mul_le_mul_of_nonneg_left hlow hf
      _ = _ := by ring
  · calc factor ^ 2 * ((d : ℝ) * ∫ x, sa x ^ 2 * sb x ^ 2 ∂μX)
        = factor ^ 2 * (d : ℝ) * ∫ x, sa x ^ 2 * sb x ^ 2 ∂μX := by ring
      _ ≤ factor ^ 2 * (d : ℝ) * (Ca * Cb) := mul_le_mul_of_nonneg_left hup hf
      _ = _ := by ring

/-- **The same on an abstract probability space.** If the input x and the two projections' randomness (w_q, w_k) are
    random elements of any probability space with x independent of the pair and w_q independent of w_k (mutual
    independence), the claim holds for the rows A(x, w_q), B(x, w_k): their joint law is the product measure. The
    hypotheses are on the laws of x, w_q, w_k. -/
theorem contract_init_forward_of_indep
    {Ω X P Q : Type*} [MeasurableSpace Ω] (μΩ : Measure Ω) [IsProbabilityMeasure μΩ]
    [MeasurableSpace X] [MeasurableSpace P] [MeasurableSpace Q]
    (x : Ω → X) (wq : Ω → P) (wk : Ω → Q) (hx : Measurable x) (hq : Measurable wq) (hk : Measurable wk)
    (hind1 : IndepFun x (fun ω => (wq ω, wk ω)) μΩ) (hind2 : IndepFun wq wk μΩ)
    (Tq Tk d : ℕ) (factor : ℝ) (sa sb : X → ℝ)
    (A : X → P → Fin Tq → Fin d → ℝ) (B : X → Q → Fin Tk → Fin d → ℝ) (q : Fin Tq) (k : Fin Tk)
    (hAm : ∀ c, Measurable fun z : X × P => A z.1 z.2 q c)
    (hBm : ∀ c, Measurable fun z : X × Q => B z.1 z.2 k c)
    (hA2 : ∀ x' c, MemLp (fun p => A x' p q c) 2 (μΩ.map wq))
    (hB2 : ∀ x' c, MemLp (fun w => B x' w k c) 2 (μΩ.map wk))
    (hiso : ∀ x' c c', ∫ p, A x' p q c * A x' p q c' ∂(μΩ.map wq) = if c = c' then sa x' ^ 2 else 0)
    (htr : ∀ x', ∑ c, ∫ w, B x' w k c ^ 2 ∂(μΩ.map wk) = d * sb x' ^ 2)
    (hint : Integrable (fun x' => sa x' ^ 2 * sb x' ^ 2) (μΩ.map x)) :
    Integrable (fun ω => (Ops.contract factor (fun i c => A (x ω) (wq ω) i c) (fun j c => B (x ω) (wk ω) j c) q k) ^ 2) μΩ ∧
      ∫ ω, (Ops.contract factor (fun i c => A (x ω) (wq ω) i c) (fun j c => B (x ω) (wk ω) j c) q k) ^ 2 ∂μΩ
        = factor ^ 2 * ((d : ℝ) * ∫ x', sa x' ^ 2 * sb x' ^ 2 ∂(μΩ.map x)) := by
  have hpair : μΩ.map (fun ω => (wq ω, wk ω)) = (μΩ.map wq).prod (μΩ.map wk) :=
    (indepFun_iff_map_prod_eq_prod_map_map hq.aemeasurable hk.aemeasurable).1 hind2
  have hlaw : μΩ.map (fun ω => (x ω, (wq ω, wk ω))) = (μΩ.map x).prod ((μΩ.map wq).prod (μΩ.map wk)) := by
    rw [← hpair]
    exact (indepFun_iff_map_prod_eq_prod_map_map hx.aemeasurable (hq.prodMk hk).aemeasurable).1 hind1
  have hmain := contract_init_forward_conditional (μΩ.map x) (μΩ.map wq) (μΩ.map wk) Tq Tk d factor sa sb A B q k
    hAm hBm hA2 hB2 hiso htr hint
  have htrip : Measurable fun ω => (x ω, (wq ω, wk ω)) := hx.prodMk (hq.prodMk hk)
  set S : X × P × Q → ℝ := fun z =>
    (Ops.contract factor (fun i c => A z.1 z.2.1 i c) (fun j c => B z.1 z.2.2 j c) q k) ^ 2 with hS
  have hSm : AEStronglyMeasurable S (μΩ.map (fun ω => (x ω, (wq ω, wk ω)))) := by
    rw [hlaw]; exact hmain.1.aestronglyMeasurable
  have hSint : Integrable S (μΩ.map (fun ω => (x ω, (wq ω, wk ω)))) := by rw [hlaw]; exact hmain.1
  refine ⟨?_, ?_⟩
  · exact (integrable_map_measure hSm htrip.aemeasurable).1 hSint
  · have := integral_map htrip.aemeasurable hSm
    rw [hlaw] at this
    exact this.symm.trans hmain.2.1

end TensorEngine.AttnCond
