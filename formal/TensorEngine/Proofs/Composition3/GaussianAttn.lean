/- Round 3, composition: non-vacuity of the attention stream theorem (`attn_stream_init`): independent Gaussian
   matrices WQ, WK, WV, WO per block, blocks independent, on an infinite product space. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FunProp
import TensorEngine.Proofs.Composition3.AttnStreamInit
import TensorEngine.Proofs.Composition3.Gaussian

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace Comp3

/-- One block's coordinates: ((WQ, WK), WV), WO, each indexed by (row, column). -/
abbrev AttnBlockSpace (n dq d : ℕ) : Type :=
  (((Fin dq × Fin n → ℝ) × (Fin dq × Fin n → ℝ)) × (Fin d × Fin n → ℝ)) × (Fin n × Fin d → ℝ)

/-- Gaussian init of the attention stream: iid N(0, vQ), N(0, vK), N(0, vV), N(0, vO) entries, the four matrices
    independent, the blocks independent over l. -/
noncomputable def attnGaussianInit (n dq d : ℕ) (vQ vK vV vO : NNReal) : Measure (ℕ → AttnBlockSpace n dq d) :=
  Measure.infinitePi fun _ => (((Measure.pi fun _ => gaussianReal 0 vQ).prod (Measure.pi fun _ => gaussianReal 0 vK)).prod
    (Measure.pi fun _ => gaussianReal 0 vV)).prod (Measure.pi fun _ => gaussianReal 0 vO)

instance (n dq d : ℕ) (vQ vK vV vO : NNReal) : IsProbabilityMeasure (attnGaussianInit n dq d vQ vK vV vO) := by
  unfold attnGaussianInit; infer_instance

/-- The stream on the space of `attnGaussianInit`. -/
noncomputable def gaussianAttnStream (T n dq d : ℕ) (a kq kk kv ko f eps γ : ℝ) (x0 : Fin T → Fin n → ℝ) :
    ℕ → (ℕ → AttnBlockSpace n dq d) → Fin T → Fin n → ℝ
  | 0 => fun _ => x0
  | l + 1 => fun ω t i => Ops.residualAdd (gaussianAttnStream T n dq d a kq kk kv ko f eps γ x0 l ω t i)
      (Ops.linear ko (fun i' c => (ω l).2 (i', c)) (Ops.attendMap (Ops.causalSoftmax (Ops.contract f
        (fun s => Ops.linear kq (fun c j => (ω l).1.1.1 (c, j))
          (Ops.rmsnormGain eps (fun _ => γ) (gaussianAttnStream T n dq d a kq kk kv ko f eps γ x0 l ω s)))
        (fun s => Ops.linear kk (fun c j => (ω l).1.1.2 (c, j))
          (Ops.rmsnormGain eps (fun _ => γ) (gaussianAttnStream T n dq d a kq kk kv ko f eps γ x0 l ω s)))))
        (fun s => Ops.linear kv (fun c j => (ω l).1.2 (c, j))
          (Ops.rmsnormGain eps (fun _ => γ) (gaussianAttnStream T n dq d a kq kk kv ko f eps γ x0 l ω s))) t) i) a

end Comp3

open Comp3

/-- Non-vacuity of the attention stream theorem: under `attnGaussianInit` every hypothesis holds (sV² = vV,
    sO² = vO), so the stream is square-integrable, each block is independent of the stream entering it, and the
    per-token depth bound holds. -/
theorem residual_attention_stream_gaussian (T n dq d : ℕ) (vQ vK vV vO : NNReal) (a kq kk kv ko f eps γ : ℝ)
    (x0 : Fin T → Fin n → ℝ) (heps : 0 ≤ eps) :
    (∀ l t i, MemLp (fun ω => gaussianAttnStream T n dq d a kq kk kv ko f eps γ x0 l ω t i) 2
      (attnGaussianInit n dq d vQ vK vV vO)) ∧
    (∀ l, IndepFun (fun ω => ((fun c j => (ω l).1.1.1 (c, j) : Fin dq → Fin n → ℝ),
        (fun c j => (ω l).1.1.2 (c, j) : Fin dq → Fin n → ℝ), (fun c j => (ω l).1.2 (c, j) : Fin d → Fin n → ℝ),
        (fun i c => (ω l).2 (i, c) : Fin n → Fin d → ℝ)))
      (gaussianAttnStream T n dq d a kq kk kv ko f eps γ x0 l) (attnGaussianInit n dq d vQ vK vV vO)) ∧
    (∀ (L : ℕ) t, ∫ ω, Ops.meanSquare n (gaussianAttnStream T n dq d a kq kk kv ko f eps γ x0 L ω t)
        ∂(attnGaussianInit n dq d vQ vK vV vO)
      ≤ Ops.meanSquare n (x0 t) + (L : ℝ) * (a ^ 2 * (ko ^ 2 * ((vO : ℝ) * ((d : ℝ) * (kv ^ 2 * ((vV : ℝ)
          * ((n : ℝ) * γ ^ 2)))))))) := by
  set S := ℕ → AttnBlockSpace n dq d
  set μ := attnGaussianInit n dq d vQ vK vV vO with hμ
  let ms : MeasureSpace S := ⟨μ⟩
  have hprob : @IsProbabilityMeasure S _ (@volume S ms) := (inferInstance : IsProbabilityMeasure μ)
  set WQ : ℕ → S → Fin dq → Fin n → ℝ := fun l ω c j => (ω l).1.1.1 (c, j)
  set WK : ℕ → S → Fin dq → Fin n → ℝ := fun l ω c j => (ω l).1.1.2 (c, j)
  set WV : ℕ → S → Fin d → Fin n → ℝ := fun l ω c j => (ω l).1.2 (c, j)
  set WO : ℕ → S → Fin n → Fin d → ℝ := fun l ω i c => (ω l).2 (i, c)
  have hQm : ∀ l, Measurable (WQ l) := fun l => by fun_prop
  have hKm : ∀ l, Measurable (WK l) := fun l => by fun_prop
  have hVm : ∀ l, Measurable (WV l) := fun l => by fun_prop
  have hOm : ∀ l, Measurable (WO l) := fun l => by fun_prop
  have hX : ∀ _l : ℕ, Measurable (fun (q : AttnBlockSpace n dq d) =>
      ((fun c j => q.1.1.1 (c, j) : Fin dq → Fin n → ℝ), (fun c j => q.1.1.2 (c, j) : Fin dq → Fin n → ℝ),
        (fun c j => q.1.2 (c, j) : Fin d → Fin n → ℝ), (fun i c => q.2 (i, c) : Fin n → Fin d → ℝ))) :=
    fun _ => by fun_prop
  have hind : iIndepFun (fun l ω => (WQ l ω, WK l ω, WV l ω, WO l ω)) μ := iIndepFun_infinitePi hX
  have hev : ∀ l, μ.map (fun ω : S => ω l) = (((Measure.pi fun _ => gaussianReal 0 vQ).prod
      (Measure.pi fun _ => gaussianReal 0 vK)).prod (Measure.pi fun _ => gaussianReal 0 vV)).prod
      (Measure.pi fun _ => gaussianReal 0 vO) := fun l => Measure.infinitePi_map_eval _ l
  have hev1 : ∀ l, μ.map (fun ω : S => (ω l).1) = ((Measure.pi fun _ => gaussianReal 0 vQ).prod
      (Measure.pi fun _ => gaussianReal 0 vK)).prod (Measure.pi fun _ => gaussianReal 0 vV) := fun l => by
    rw [show (fun ω : S => (ω l).1) = Prod.fst ∘ (fun ω : S => ω l) from rfl,
      ← Measure.map_map measurable_fst (measurable_pi_apply l), hev l, Measure.map_fst_prod, measure_univ, one_smul]
  have hQKV : ∀ l, IndepFun (fun ω => (WQ l ω, WK l ω)) (WV l) μ := fun l =>
    indepFun_of_map_eq_prod (fun ω : S => (ω l).1) (measurable_fst.comp (measurable_pi_apply l)) _ _ (hev1 l)
      (fun (q : (Fin dq × Fin n → ℝ) × (Fin dq × Fin n → ℝ)) =>
        ((fun c j => q.1 (c, j) : Fin dq → Fin n → ℝ), (fun c j => q.2 (c, j) : Fin dq → Fin n → ℝ)))
      (fun (b : Fin d × Fin n → ℝ) (c : Fin d) (j : Fin n) => b (c, j)) (by fun_prop) (by fun_prop)
  have hQKVO : ∀ l, IndepFun (fun ω => (WQ l ω, WK l ω, WV l ω)) (WO l) μ := fun l =>
    indepFun_of_map_eq_prod (fun ω : S => ω l) (measurable_pi_apply l) _ _ (hev l)
      (fun (q : ((Fin dq × Fin n → ℝ) × (Fin dq × Fin n → ℝ)) × (Fin d × Fin n → ℝ)) =>
        ((fun c j => q.1.1 (c, j) : Fin dq → Fin n → ℝ), (fun c j => q.1.2 (c, j) : Fin dq → Fin n → ℝ),
          (fun c j => q.2 (c, j) : Fin d → Fin n → ℝ)))
      (fun (b : Fin n × Fin d → ℝ) (i : Fin n) (c : Fin d) => b (i, c)) (by fun_prop) (by fun_prop)
  have hmapV : ∀ l, μ.map (fun ω : S => (ω l).1.2) = Measure.pi fun _ => gaussianReal 0 vV := fun l => by
    rw [show (fun ω : S => (ω l).1.2) = Prod.snd ∘ (fun ω : S => (ω l).1) from rfl,
      ← Measure.map_map measurable_snd (show Measurable (fun ω : S => (ω l).1) from
        measurable_fst.comp (measurable_pi_apply l)), hev1 l, Measure.map_snd_prod,
      measure_univ, one_smul]
  have hmapO : ∀ l, μ.map (fun ω : S => (ω l).2) = Measure.pi fun _ => gaussianReal 0 vO := fun l => by
    rw [show (fun ω : S => (ω l).2) = Prod.snd ∘ (fun ω : S => ω l) from rfl,
      ← Measure.map_map measurable_snd (measurable_pi_apply l), hev l, Measure.map_snd_prod, measure_univ, one_smul]
  have hcV := fun l => coords_of_map_eq_pi (μ := μ) (fun ω : S => (ω l).1.2)
    (measurable_snd.comp (measurable_fst.comp (measurable_pi_apply l))) _ (hmapV l)
  have hcO := fun l => coords_of_map_eq_pi (μ := μ) (fun ω : S => (ω l).2)
    (measurable_snd.comp (measurable_pi_apply l)) _ (hmapO l)
  have hVrow : ∀ l c, iIndepFun (fun j (ω : S) => WV l ω c j) μ :=
    fun l c => (hcV l).1.precomp (pair_right_injective' c)
  have hOrow : ∀ l i, iIndepFun (fun c (ω : S) => WO l ω i c) μ :=
    fun l i => (hcO l).1.precomp (pair_right_injective' i)
  have GV := fun l c => @gaussian_row_hypotheses S ms hprob n vV 0 (fun j ω => WV l ω c j) (fun _ => 0)
    (fun j => (hcV l).2 (c, j)) (hVrow l c)
  have GO := fun l i => @gaussian_row_hypotheses S ms hprob d vO 0 (fun c ω => WO l ω i c) (fun _ => 0)
    (fun c => (hcO l).2 (i, c)) (hOrow l i)
  have key := @attn_stream_init S ms hprob T n dq d a kq kk kv ko f (Real.sqrt vV) (Real.sqrt vO) eps γ x0
    WQ WK WV WO (gaussianAttnStream T n dq d a kq kk kv ko f eps γ x0) heps hQm hKm hVm hOm hind hQKV hQKVO
    (fun l c j => (GV l c).1 j) hVrow (fun l c j => (GV l c).2.1 j)
    (fun l c j => by rw [Real.sq_sqrt vV.coe_nonneg]; exact (GV l c).2.2.1 j)
    (fun l i c => (GO l i).1 c) hOrow (fun l i c => (GO l i).2.1 c)
    (fun l i c => by rw [Real.sq_sqrt vO.coe_nonneg]; exact (GO l i).2.2.1 c) (fun _ => rfl) (fun _ _ _ _ => rfl)
  obtain ⟨h0, h1, _, _, _, _, h6⟩ := key
  refine ⟨h0, h1, fun L t => ?_⟩
  have := h6 L t
  rw [Real.sq_sqrt vV.coe_nonneg, Real.sq_sqrt vO.coe_nonneg] at this
  exact this

end TensorEngine
