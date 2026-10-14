/- Round 3, composition: the pre-norm attention stream at init (the theorem; the deterministic and measurability
   lemmas are in `AttnStream.lean`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.Push
import Mathlib.Tactic.Measurability
import TensorEngine.Proofs.Composition3.AttnStream
import TensorEngine.Proofs.Composition3.Layer

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace Comp3

open Ops

set_option linter.unusedSectionVars false

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- The block map (stream, (WQ, (WK, (WV, WO)))) ↦ next stream, with the value projection moved through the
    attention average (`attendMap_linear`). -/
theorem measurable_attn_block (T n dq d : ℕ) (a kq kk kv ko f eps γ : ℝ) :
    Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) ×
        ((Fin d → Fin n → ℝ) × (Fin n → Fin d → ℝ)))) =>
      fun t i => q.1 t i + a * ((∑ c, q.2.2.2.2 i c *
        ((∑ j, q.2.2.2.1 c j * attnZeta kq kk f eps γ q.2.1 q.2.2.1 q.1 t j) * kv)) * ko)) := by
  have hZ : Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) ×
      ((Fin d → Fin n → ℝ) × (Fin n → Fin d → ℝ)))) => attnZeta kq kk f eps γ q.2.1 q.2.2.1 q.1) := by
    have hsel : Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) ×
        ((Fin d → Fin n → ℝ) × (Fin n → Fin d → ℝ)))) => (q.1, (q.2.1, q.2.2.1))) := by fun_prop
    exact (measurable_attnZeta T n dq kq kk f eps γ).comp hsel
  refine Measurable.of_eval fun t => Measurable.of_eval fun i => ?_
  have h0 : Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) ×
      ((Fin d → Fin n → ℝ) × (Fin n → Fin d → ℝ)))) => q.1 t i) := by fun_prop
  refine h0.add (Measurable.const_mul ((Finset.measurable_sum _ fun c _ => ?_).mul_const ko) a)
  have h1 : Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) ×
      ((Fin d → Fin n → ℝ) × (Fin n → Fin d → ℝ)))) => q.2.2.2.2 i c) := by fun_prop
  refine h1.mul ((Finset.measurable_sum _ fun j _ => ?_).mul_const kv)
  have h2 : Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) ×
      ((Fin d → Fin n → ℝ) × (Fin n → Fin d → ℝ)))) => q.2.2.2.1 c j) := by fun_prop
  exact h2.mul ((measurable_pi_apply j).comp ((measurable_pi_apply t).comp hZ))

/-- The pre-norm stream with one causal attention head at init. -/
theorem attn_stream_init (T n dq d : ℕ) (a kq kk kv ko f sV sO eps γ : ℝ) (x0 : Fin T → Fin n → ℝ)
    (WQ WK : ℕ → Ω → Fin dq → Fin n → ℝ) (WV : ℕ → Ω → Fin d → Fin n → ℝ) (WO : ℕ → Ω → Fin n → Fin d → ℝ)
    (x : ℕ → Ω → Fin T → Fin n → ℝ) (heps : 0 ≤ eps)
    (hQm : ∀ l, Measurable (WQ l)) (hKm : ∀ l, Measurable (WK l)) (hVm : ∀ l, Measurable (WV l))
    (hOm : ∀ l, Measurable (WO l))
    (hind : iIndepFun (fun l ω => (WQ l ω, WK l ω, WV l ω, WO l ω)))
    (hQKV : ∀ l, IndepFun (fun ω => (WQ l ω, WK l ω)) (WV l))
    (hQKVO : ∀ l, IndepFun (fun ω => (WQ l ω, WK l ω, WV l ω)) (WO l))
    (hV2 : ∀ l c j, MemLp (fun ω => WV l ω c j) 2) (hVrow : ∀ l c, iIndepFun (fun j ω => WV l ω c j))
    (hVmean : ∀ l c j, ∫ ω, WV l ω c j = 0) (hVvar : ∀ l c j, ∫ ω, (WV l ω c j) ^ 2 = sV ^ 2)
    (hO2 : ∀ l i c, MemLp (fun ω => WO l ω i c) 2) (hOrow : ∀ l i, iIndepFun (fun c ω => WO l ω i c))
    (hOmean : ∀ l i c, ∫ ω, WO l ω i c = 0) (hOvar : ∀ l i c, ∫ ω, (WO l ω i c) ^ 2 = sO ^ 2)
    (hx0 : ∀ ω, x 0 ω = x0)
    (hrec : ∀ l ω t i, x (l + 1) ω t i = Ops.residualAdd (x l ω t i)
      (Ops.linear ko (WO l ω) (Ops.attendMap (Ops.causalSoftmax (Ops.contract f
        (fun s => Ops.linear kq (WQ l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s)))
        (fun s => Ops.linear kk (WK l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s)))))
        (fun s => Ops.linear kv (WV l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s))) t) i) a) :
    (∀ l t i, MemLp (fun ω => x l ω t i) 2) ∧
    (∀ l, IndepFun (fun ω => (WQ l ω, WK l ω, WV l ω, WO l ω)) (x l)) ∧
    (∀ l, IndepFun (fun ω => (x l ω, WQ l ω, WK l ω)) (WV l)) ∧
    (∀ l, IndepFun (fun ω => (x l ω, WQ l ω, WK l ω, WV l ω)) (WO l)) ∧
    (∀ l t, ∫ ω, ∑ i, x l ω t i * (Ops.linear ko (WO l ω) (Ops.attendMap (Ops.causalSoftmax (Ops.contract f
        (fun s => Ops.linear kq (WQ l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s)))
        (fun s => Ops.linear kk (WK l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s)))))
        (fun s => Ops.linear kv (WV l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω s))) t) i) = 0) ∧
    (∀ l t, ∫ ω, Ops.meanSquare n (x (l + 1) ω t)
      = (∫ ω, Ops.meanSquare n (x l ω t))
        + a ^ 2 * (ko ^ 2 * (sO ^ 2 * ((d : ℝ) * (kv ^ 2 * (sV ^ 2
          * ∫ ω, ∑ j, (attnZeta kq kk f eps γ (WQ l ω) (WK l ω) (x l ω) t j) ^ 2)))))) ∧
    (∀ (L : ℕ) t, ∫ ω, Ops.meanSquare n (x L ω t)
      ≤ Ops.meanSquare n (x0 t) + (L : ℝ) * (a ^ 2 * (ko ^ 2 * (sO ^ 2 * ((d : ℝ) * (kv ^ 2 * (sV ^ 2
          * ((n : ℝ) * γ ^ 2)))))))) := by
  set G : (Fin n → ℝ) → Fin n → ℝ := fun v => Ops.rmsnormGain eps (fun _ => γ) v with hGdef
  set Cn : ℝ := Real.sqrt (n * γ ^ 2) with hCdef
  have hCn : 0 ≤ Cn := Real.sqrt_nonneg _
  have hGb : ∀ v j, |G v j| ≤ Cn := fun v j => Real.abs_le_sqrt (rmsnormGain_sq_le n eps γ heps v j)
  -- the block as one random element, and the stream as its recursion
  set B : ℕ → Ω → (Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin d → Fin n → ℝ) × (Fin n → Fin d → ℝ))) :=
    fun l ω => (WQ l ω, WK l ω, WV l ω, WO l ω) with hBdef
  have hBm : ∀ l, Measurable (B l) := fun l => (hQm l).prodMk ((hKm l).prodMk ((hVm l).prodMk (hOm l)))
  set Z : ℕ → Fin T → Fin n → Ω → ℝ := fun l t j ω => attnZeta kq kk f eps γ (WQ l ω) (WK l ω) (x l ω) t j
    with hZdef
  set Ov : ℕ → Fin T → Fin d → Ω → ℝ := fun l t c ω => (∑ j, WV l ω c j * Z l t j ω) * kv with hOvdef
  have hstep : ∀ l ω t i, x (l + 1) ω t i = x l ω t i + a * ((∑ c, WO l ω i c * Ov l t c ω) * ko) := by
    intro l ω t i
    rw [hrec l ω t i]
    simp only [Ops.residualAdd, linear_apply, attendMap_linear, hOvdef, hZdef, attnZeta]
  set F := fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) ×
        ((Fin d → Fin n → ℝ) × (Fin n → Fin d → ℝ)))) =>
      fun t i => q.1 t i + a * ((∑ c, q.2.2.2.2 i c *
        ((∑ j, q.2.2.2.1 c j * attnZeta kq kk f eps γ q.2.1 q.2.2.1 q.1 t j) * kv)) * ko) with hFdef
  have hFm : Measurable F := measurable_attn_block T n dq d a kq kk kv ko f eps γ
  have hrec' : ∀ l ω, x (l + 1) ω = F (x l ω, B l ω) := fun l ω => funext fun t => funext fun i => by
    rw [hstep l ω t i]
  have hpast := measurable_past B x F hFm x0 hx0 hrec'
  have hBx : ∀ l, IndepFun (B l) (x l) := fun l => indepFun_of_past B hBm hind (x l) l (hpast l)
  have hxm : ∀ l, Measurable (x l) := fun l => (hpast l).mono (iSup₂_le fun j _ => (hBm j).comap_le) le_rfl
  -- (x, (WQ, WK)) ⟂ WV and (x, (WQ, (WK, WV))) ⟂ WO
  have hVind : ∀ l, IndepFun (fun ω => (x l ω, WQ l ω, WK l ω)) (WV l) := by
    intro l
    have hg : Measurable (fun b : (Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin d → Fin n → ℝ) ×
        (Fin n → Fin d → ℝ))) => ((b.1, b.2.1), b.2.2.1)) := by fun_prop
    exact indepFun_pair_of_indep (x l) (fun ω => (WQ l ω, WK l ω)) (WV l) (hxm l) ((hQm l).prodMk (hKm l))
      (hVm l) ((hBx l).symm.comp measurable_id hg) (hQKV l)
  have hOind : ∀ l, IndepFun (fun ω => (x l ω, WQ l ω, WK l ω, WV l ω)) (WO l) := by
    intro l
    have hg : Measurable (fun b : (Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin d → Fin n → ℝ) ×
        (Fin n → Fin d → ℝ))) => ((b.1, b.2.1, b.2.2.1), b.2.2.2)) := by fun_prop
    exact indepFun_pair_of_indep (x l) (fun ω => (WQ l ω, WK l ω, WV l ω)) (WO l) (hxm l)
      ((hQm l).prodMk ((hKm l).prodMk (hVm l))) (hOm l) ((hBx l).symm.comp measurable_id hg) (hQKVO l)
  -- ζ: bounded and measurable
  have hZfun : ∀ t, Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × (Fin dq → Fin n → ℝ)) =>
      attnZeta kq kk f eps γ q.2.1 q.2.2 q.1 t) := fun t =>
    (measurable_pi_apply t).comp (measurable_attnZeta T n dq kq kk f eps γ)
  have hZm : ∀ l t j, Measurable (Z l t j) := fun l t j =>
    (measurable_pi_apply j).comp ((hZfun t).comp ((hxm l).prodMk ((hQm l).prodMk (hKm l))))
  have hZb : ∀ l t j ω, |Z l t j ω| ≤ Cn := fun l t j ω => by
    show |attnZeta kq kk f eps γ (WQ l ω) (WK l ω) (x l ω) t j| ≤ Cn
    unfold attnZeta
    exact attend_abs_le _ _ Cn (fun s j' => hGb _ j') t j
  have hZ2 : ∀ l t j, MemLp (Z l t j) 2 := fun l t j =>
    (memLp_const Cn).of_le (hZm l t j).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => by
      simp only [Real.norm_eq_abs, abs_of_nonneg hCn]
      exact hZb l t j ω)
  -- the value layer: row c of WV against ζ_t
  have hVZ : ∀ l t c, IndepFun (fun ω j => WV l ω c j) (fun ω j => Z l t j ω) := fun l t c =>
    (hVind l).symm.comp (φ := fun M : Fin d → Fin n → ℝ => M c) (measurable_pi_apply c) (hZfun t)
  have hVunc : ∀ l c, ∀ j j', j ≠ j' → ∫ ω, WV l ω c j * WV l ω c j' = 0 := fun l c =>
    uncorrelated_of_iIndep (fun j ω => WV l ω c j) (hV2 l c) (hVrow l c) (hVmean l c)
  have hOv2 : ∀ l t c, MemLp (Ov l t c) 2 := fun l t c =>
    layer_memLp kv (fun j ω => WV l ω c j) (Z l t) (hV2 l c) (hZ2 l t) (hVZ l t c)
  have hOvm : ∀ l t c, ∫ ω, (Ov l t c ω) ^ 2 = kv ^ 2 * (sV ^ 2 * ∑ j, ∫ ω, Z l t j ω ^ 2) := fun l t c =>
    layer_second_moment kv sV (fun j ω => WV l ω c j) (Z l t) (hV2 l c) (hZ2 l t) (hVZ l t c) (hVunc l c)
      (hVvar l c)
  -- the output layer: row i of WO against the value output
  have hOvfun : ∀ t, Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) ×
      (Fin d → Fin n → ℝ))) => fun c => (∑ j, q.2.2.2 c j * attnZeta kq kk f eps γ q.2.1 q.2.2.1 q.1 t j) * kv) := by
    intro t
    have hZq : Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) ×
        (Fin d → Fin n → ℝ))) => attnZeta kq kk f eps γ q.2.1 q.2.2.1 q.1 t) :=
      (hZfun t).comp (measurable_fst.prodMk
        ((measurable_fst.comp measurable_snd).prodMk (measurable_fst.comp (measurable_snd.comp measurable_snd))))
    refine Measurable.of_eval fun c => (Finset.measurable_sum _ fun j _ => ?_).mul_const kv
    have h1 : Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) ×
        (Fin d → Fin n → ℝ))) => q.2.2.2 c j) := by fun_prop
    exact h1.mul ((measurable_pi_apply j).comp hZq)
  have hOO : ∀ l t i, IndepFun (fun ω c => WO l ω i c) (fun ω c => Ov l t c ω) := fun l t i =>
    (hOind l).symm.comp (φ := fun M : Fin n → Fin d → ℝ => M i) (measurable_pi_apply i) (hOvfun t)
  have hOunc : ∀ l i, ∀ c c', c ≠ c' → ∫ ω, WO l ω i c * WO l ω i c' = 0 := fun l i =>
    uncorrelated_of_iIndep (fun c ω => WO l ω i c) (hO2 l i) (hOrow l i) (hOmean l i)
  have hf : ∀ l t i, MemLp (fun ω => (∑ c, WO l ω i c * Ov l t c ω) * ko) 2 := fun l t i =>
    layer_memLp ko (fun c ω => WO l ω i c) (Ov l t) (hO2 l i) (hOv2 l t) (hOO l t i)
  have hf2 : ∀ l t i, ∫ ω, ((∑ c, WO l ω i c * Ov l t c ω) * ko) ^ 2 = ko ^ 2 * (sO ^ 2 * ∑ c, ∫ ω, Ov l t c ω ^ 2) :=
    fun l t i => layer_second_moment ko sO (fun c ω => WO l ω i c) (Ov l t) (hO2 l i) (hOv2 l t) (hOO l t i)
      (hOunc l i) (hOvar l i)
  have hx2 : ∀ l t i, MemLp (fun ω => x l ω t i) 2 := by
    intro l
    induction l with
    | zero => intro t i; simp_rw [hx0]; exact memLp_const _
    | succ l ih =>
      intro t i
      simp_rw [hstep l]
      exact (ih t i).add ((hf l t i).const_mul a)
  -- the branch is uncorrelated with the stream
  have hcorr : ∀ l t i, ∫ ω, x l ω t i * ((∑ c, WO l ω i c * Ov l t c ω) * ko) = 0 := by
    intro l t i
    have hI : ∀ c, IndepFun (fun ω => WO l ω i c) (fun ω => Ov l t c ω * x l ω t i) := by
      intro c
      have hψ : Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) ×
          (Fin d → Fin n → ℝ))) =>
          (∑ j, q.2.2.2 c j * attnZeta kq kk f eps γ q.2.1 q.2.2.1 q.1 t j) * kv * q.1 t i) := by
        have h1 : Measurable (fun q : (Fin T → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) × ((Fin dq → Fin n → ℝ) ×
            (Fin d → Fin n → ℝ))) => q.1 t i) := by fun_prop
        exact ((measurable_pi_apply c).comp (hOvfun t)).mul h1
      exact (hOind l).symm.comp (φ := fun M : Fin n → Fin d → ℝ => M i c)
        ((measurable_pi_apply c).comp (measurable_pi_apply i)) hψ
    have hOx : ∀ c, Integrable (fun ω => Ov l t c ω * x l ω t i) := fun c => (hOv2 l t c).integrable_mul (hx2 l t i)
    have hint : ∀ c, Integrable (fun ω => WO l ω i c * (Ov l t c ω * x l ω t i)) := fun c =>
      (hI c).integrable_mul ((hO2 l i c).integrable one_le_two) (hOx c)
    calc ∫ ω, x l ω t i * ((∑ c, WO l ω i c * Ov l t c ω) * ko)
        = ∫ ω, ∑ c, ko * (WO l ω i c * (Ov l t c ω * x l ω t i)) := by
          congr 1; ext ω
          rw [Finset.sum_mul, Finset.mul_sum]
          exact Finset.sum_congr rfl fun c _ => by ring
      _ = 0 := by
          rw [integral_finsetSum _ fun c _ => (hint c).const_mul ko]
          refine Finset.sum_eq_zero fun c _ => ?_
          rw [integral_const_mul, (hI c).integral_fun_mul_eq_mul_integral
            (hO2 l i c).aestronglyMeasurable (hOx c).aestronglyMeasurable, hOmean l i c, zero_mul, mul_zero]
  -- E Σ_j ζ² as the integral of the sum
  have hZsum : ∀ l t, ∑ j, ∫ ω, Z l t j ω ^ 2 = ∫ ω, ∑ j, (Z l t j ω) ^ 2 := fun l t =>
    (integral_finsetSum _ fun j _ => (hZ2 l t j).integrable_sq).symm
  -- the one-step identity, per token
  have hms : ∀ l t, ∫ ω, Ops.meanSquare n (x (l + 1) ω t)
      = (∫ ω, Ops.meanSquare n (x l ω t)) + a ^ 2 * (ko ^ 2 * (sO ^ 2 * ((d : ℝ) * (kv ^ 2 * (sV ^ 2
          * ∫ ω, ∑ j, (Z l t j ω) ^ 2))))) := by
    intro l t
    simp only [Ops.meanSquare_eq]
    rw [integral_div, integral_div,
      integral_finsetSum _ fun i _ => (hx2 (l + 1) t i).integrable_sq,
      integral_finsetSum _ fun i _ => (hx2 l t i).integrable_sq]
    have hbr : ko ^ 2 * (sO ^ 2 * ∑ c, ∫ ω, Ov l t c ω ^ 2)
        = ko ^ 2 * (sO ^ 2 * ((d : ℝ) * (kv ^ 2 * (sV ^ 2 * ∫ ω, ∑ j, (Z l t j ω) ^ 2)))) := by
      simp only [hOvm l t, ← hZsum l t]
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hi : ∀ i, ∫ ω, x (l + 1) ω t i ^ 2
        = (∫ ω, x l ω t i ^ 2) + a ^ 2 * (ko ^ 2 * (sO ^ 2 * ((d : ℝ) * (kv ^ 2 * (sV ^ 2
          * ∫ ω, ∑ j, (Z l t j ω) ^ 2))))) := by
      intro i
      simp_rw [hstep l]
      have h1 : Integrable (fun ω => x l ω t i ^ 2) := (hx2 l t i).integrable_sq
      have h2 : Integrable (fun ω => (2 * a) * (x l ω t i * ((∑ c, WO l ω i c * Ov l t c ω) * ko))) :=
        ((hx2 l t i).integrable_mul (hf l t i)).const_mul _
      have h3 : Integrable (fun ω => a ^ 2 * ((∑ c, WO l ω i c * Ov l t c ω) * ko) ^ 2) :=
        (hf l t i).integrable_sq.const_mul _
      have h12 : Integrable (fun ω => x l ω t i ^ 2 + (2 * a) * (x l ω t i * ((∑ c, WO l ω i c * Ov l t c ω) * ko))) :=
        h1.add h2
      calc ∫ ω, (x l ω t i + a * ((∑ c, WO l ω i c * Ov l t c ω) * ko)) ^ 2
          = ∫ ω, (x l ω t i ^ 2 + (2 * a) * (x l ω t i * ((∑ c, WO l ω i c * Ov l t c ω) * ko)))
              + a ^ 2 * ((∑ c, WO l ω i c * Ov l t c ω) * ko) ^ 2 := by
            congr 1; ext ω; ring
        _ = _ := by
            rw [integral_add h12 h3, integral_add h1 h2, integral_const_mul, integral_const_mul,
              hcorr l t i, hf2 l t i, hbr]
            ring
    simp only [hi]
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rcases Nat.eq_zero_or_pos n with hn | hn
    · subst hn; simp
    · have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
      field_simp
  -- |ζ_t|² ≤ n γ² pointwise, hence the bound
  have hZle : ∀ l t, ∫ ω, ∑ j, (Z l t j ω) ^ 2 ≤ (n : ℝ) * γ ^ 2 := by
    intro l t
    calc ∫ ω, ∑ j, (Z l t j ω) ^ 2 ≤ ∫ _ω : Ω, (n : ℝ) * γ ^ 2 :=
          integral_mono (integrable_finsetSum _ fun j _ => (hZ2 l t j).integrable_sq) (integrable_const _)
            fun ω => by
              show ∑ j, (attnZeta kq kk f eps γ (WQ l ω) (WK l ω) (x l ω) t j) ^ 2 ≤ (n : ℝ) * γ ^ 2
              unfold attnZeta
              exact attend_sq_le _ _ γ (fun s => meanSquare_rmsnormGain_le n eps γ heps _) t
      _ = (n : ℝ) * γ ^ 2 := by simp
  have hbound : ∀ (L : ℕ) t, ∫ ω, Ops.meanSquare n (x L ω t)
      ≤ Ops.meanSquare n (x0 t) + (L : ℝ) * (a ^ 2 * (ko ^ 2 * (sO ^ 2 * ((d : ℝ) * (kv ^ 2 * (sV ^ 2
          * ((n : ℝ) * γ ^ 2))))))) := by
    intro L t
    induction L with
    | zero => simp [hx0]
    | succ L ih =>
      rw [hms L t]
      have hc : 0 ≤ a ^ 2 * (ko ^ 2 * (sO ^ 2 * ((d : ℝ) * (kv ^ 2 * sV ^ 2)))) := by positivity
      have := mul_le_mul_of_nonneg_left (hZle L t) hc
      push_cast
      nlinarith
  refine ⟨hx2, hBx, hVind, hOind, fun l t => ?_, fun l t => ?_, hbound⟩
  · have hint : ∀ i, Integrable (fun ω => x l ω t i * ((∑ c, WO l ω i c * Ov l t c ω) * ko)) :=
      fun i => (hx2 l t i).integrable_mul (hf l t i)
    have h0 : ∫ ω, ∑ i, x l ω t i * ((∑ c, WO l ω i c * Ov l t c ω) * ko) = 0 := by
      rw [integral_finsetSum _ fun i _ => hint i]
      exact Finset.sum_eq_zero fun i _ => hcorr l t i
    simpa only [linear_apply, attendMap_linear, hOvdef, hZdef, attnZeta] using h0
  · exact hms l t

end Comp3
end TensorEngine
