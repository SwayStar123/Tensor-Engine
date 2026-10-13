/- Round 3, composition: per-layer lemmas with a RANDOM input that is independent of the layer's weights.

   * `indepFun_pair_of_indep`: P ⟂ (B, C) and B ⟂ C give (P, B) ⟂ C (three independent pieces: the past stream,
     a block's first matrix and its second matrix);
   * `integral_flip_of_indep`: a random vector U with a symmetric law, independent of Z, can be flipped inside any
     expectation E ψ(U, Z);
   * `layer_memLp` / `layer_second_moment`: the per-op CLT lemma `linear_init_forward` with a random input Y that is
     independent of the row (E[((Σ R_j Y_j) k)²] = k² s² Σ E Y_j²) and square-integrability of the output;
   * `act_memLp_of_sq_le` / `act_sq_le_of_sq_le`: an activation with act(z)² ≤ C z² keeps L² and the bound;
   * `act_sq_of_flip`: an activation with act(z)² + act(-z)² = c z² (relu: c = 1; leaky relu: 1 + slope²;
     identity / abs: 2) has E act(H)² = (c / 2) E H² for a pre-activation H whose sign flip preserves the law of
     act(H)². -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Sign
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import TensorEngine.Proofs.Composition.Lemmas

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace Comp3

set_option linter.unusedSectionVars false

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-! ### Independence of three pieces -/

/-- P ⟂ (B, C) and B ⟂ C give (P, B) ⟂ C. -/
theorem indepFun_pair_of_indep {α β γ : Type*} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (P : Ω → α) (B : Ω → β) (C : Ω → γ) (hP : Measurable P) (hB : Measurable B) (hC : Measurable C)
    (h1 : IndepFun P (fun ω => (B ω, C ω))) (h2 : IndepFun B C) :
    IndepFun (fun ω => (P ω, B ω)) C := by
  have hBC : Measurable (fun ω => (B ω, C ω)) := hB.prodMk hC
  have hPB : Measurable (fun ω => (P ω, B ω)) := hP.prodMk hB
  have e1 := (indepFun_iff_map_prod_eq_prod_map_map hP.aemeasurable hBC.aemeasurable).mp h1
  have e2 := (indepFun_iff_map_prod_eq_prod_map_map hB.aemeasurable hC.aemeasurable).mp h2
  have h3 : IndepFun P B := h1.comp measurable_id measurable_fst
  have e3 := (indepFun_iff_map_prod_eq_prod_map_map hP.aemeasurable hB.aemeasurable).mp h3
  rw [indepFun_iff_map_prod_eq_prod_map_map hPB.aemeasurable hC.aemeasurable, e3]
  have hassoc := (measurePreserving_prodAssoc ((volume : Measure Ω).map P) ((volume : Measure Ω).map B)
    ((volume : Measure Ω).map C)).symm
  rw [← hassoc.map_eq, ← e2, ← e1,
    Measure.map_map MeasurableEquiv.prodAssoc.symm.measurable (hP.prodMk hBC)]
  rfl

/-! ### Flipping a symmetric vector that is independent of the rest -/

/-- If U has a symmetric law and is independent of Z, then E ψ(-U, Z) = E ψ(U, Z) for every measurable ψ. -/
theorem integral_flip_of_indep {a : ℕ} {γ : Type*} [MeasurableSpace γ] (U : Ω → Fin a → ℝ) (Z : Ω → γ)
    (hU : Measurable U) (hZ : Measurable Z)
    (hsym : Measure.map (fun ω => -U ω) volume = Measure.map U volume) (hUZ : IndepFun U Z)
    (ψ : (Fin a → ℝ) × γ → ℝ) (hψ : Measurable ψ) :
    ∫ ω, ψ (-U ω, Z ω) = ∫ ω, ψ (U ω, Z ω) := by
  have hn : IndepFun (fun ω => -U ω) Z := hUZ.comp measurable_neg measurable_id
  have hUn : Measurable (fun ω => -U ω) := hU.neg
  have e1 : Measure.map (fun ω => (-U ω, Z ω)) volume
      = (Measure.map (fun ω => -U ω) volume).prod (Measure.map Z volume) :=
    (indepFun_iff_map_prod_eq_prod_map_map hUn.aemeasurable hZ.aemeasurable).mp hn
  have e2 : Measure.map (fun ω => (U ω, Z ω)) volume = (Measure.map U volume).prod (Measure.map Z volume) :=
    (indepFun_iff_map_prod_eq_prod_map_map hU.aemeasurable hZ.aemeasurable).mp hUZ
  have hlaw : Measure.map (fun ω => (-U ω, Z ω)) volume = Measure.map (fun ω => (U ω, Z ω)) volume := by
    rw [e1, e2, hsym]
  calc ∫ ω, ψ (-U ω, Z ω) = ∫ y, ψ y ∂(Measure.map (fun ω => (-U ω, Z ω)) volume) :=
        (integral_map (hUn.prodMk hZ).aemeasurable hψ.aestronglyMeasurable).symm
    _ = ∫ y, ψ y ∂(Measure.map (fun ω => (U ω, Z ω)) volume) := by rw [hlaw]
    _ = ∫ ω, ψ (U ω, Z ω) := integral_map (hU.prodMk hZ).aemeasurable hψ.aestronglyMeasurable

/-- A row of independent entries with symmetric marginal laws has a symmetric joint law (as a vector). -/
theorem row_symmetric {a : ℕ} (R : Fin a → Ω → ℝ) (hR : ∀ j, Measurable (R j)) (hind : iIndepFun R)
    (hsym : ∀ j, Measure.map (fun ω => -R j ω) volume = Measure.map (R j) volume) :
    Measure.map (fun ω => -(fun j => R j ω)) volume = Measure.map (fun ω j => R j ω) volume := by
  have h := map_neg_eq_of_iIndep R (fun j => (hR j).aemeasurable) hind hsym
  exact h

/-! ### Products of independent square-integrable variables -/

theorem memLp_two_mul_of_indep (f g : Ω → ℝ) (hf : MemLp f 2) (hg : MemLp g 2) (h : IndepFun f g) :
    MemLp (fun ω => f ω * g ω) 2 := by
  have hm : AEStronglyMeasurable (fun ω => f ω * g ω) := hf.aestronglyMeasurable.mul hg.aestronglyMeasurable
  have hi : IndepFun (fun ω => f ω ^ 2) (fun ω => g ω ^ 2) :=
    h.comp (φ := fun z : ℝ => z ^ 2) (ψ := fun z : ℝ => z ^ 2) (measurable_id.pow_const 2)
      (measurable_id.pow_const 2)
  have h2 : Integrable ((fun ω => f ω ^ 2) * (fun ω => g ω ^ 2)) :=
    hi.integrable_mul hf.integrable_sq hg.integrable_sq
  have h3 : Integrable (fun ω => (f ω * g ω) ^ 2) :=
    h2.congr (Filter.Eventually.of_forall fun ω => by simp only [Pi.mul_apply, mul_pow])
  exact (memLp_two_iff_integrable_sq hm).mpr h3

/-! ### One linear layer with a random input independent of its row -/

/-- The output (Σ_j R_j Y_j) k of a row R acting on a random input Y independent of it is square-integrable. -/
theorem layer_memLp {a : ℕ} (k : ℝ) (R Y : Fin a → Ω → ℝ) (hR : ∀ j, MemLp (R j) 2) (hY : ∀ j, MemLp (Y j) 2)
    (hRY : IndepFun (fun ω j => R j ω) (fun ω j => Y j ω)) :
    MemLp (fun ω => (∑ j, R j ω * Y j ω) * k) 2 := by
  have hj : ∀ j, MemLp (fun ω => R j ω * Y j ω) 2 := fun j =>
    memLp_two_mul_of_indep (R j) (Y j) (hR j) (hY j)
      (hRY.comp (φ := fun v : Fin a → ℝ => v j) (ψ := fun v : Fin a → ℝ => v j) (measurable_pi_apply j)
        (measurable_pi_apply j))
  exact (memLp_finsetSum _ fun j _ => hj j).mul_const k

/-- `linear_init_forward` with a random input: E[((Σ_j R_j Y_j) k)²] = k² s² Σ_j E Y_j² when the row R (entries
    uncorrelated with second moment s²) is independent of the input vector Y. -/
theorem layer_second_moment {a : ℕ} (k s : ℝ) (R Y : Fin a → Ω → ℝ) (hR : ∀ j, MemLp (R j) 2)
    (hY : ∀ j, MemLp (Y j) 2) (hRY : IndepFun (fun ω j => R j ω) (fun ω j => Y j ω))
    (hunc : ∀ j j', j ≠ j' → ∫ ω, R j ω * R j' ω = 0) (hvar : ∀ j, ∫ ω, (R j ω) ^ 2 = s ^ 2) :
    ∫ ω, ((∑ j, R j ω * Y j ω) * k) ^ 2 = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, Y j ω ^ 2) := by
  have key := second_moment_indep_uncorrelated Y R hY hR hRY.symm hunc
  calc ∫ ω, ((∑ j, R j ω * Y j ω) * k) ^ 2
      = ∫ ω, k ^ 2 * (∑ j, Y j ω * R j ω) ^ 2 := by
        congr 1; ext ω
        rw [Finset.sum_congr rfl fun j _ => mul_comm (R j ω) _]
        ring
    _ = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, Y j ω ^ 2) := by
        rw [integral_const_mul, key]
        simp only [hvar]
        rw [← Finset.sum_mul]
        ring

/-! ### Activations -/

theorem act_memLp_of_sq_le (act : ℝ → ℝ) (hact : Measurable act) (C : ℝ) (hC : ∀ z, act z ^ 2 ≤ C * z ^ 2)
    (H : Ω → ℝ) (hH : MemLp H 2) : MemLp (fun ω => act (H ω)) 2 := by
  have hm : AEStronglyMeasurable (fun ω => act (H ω)) := (hact.comp_aemeasurable hH.aemeasurable).aestronglyMeasurable
  refine (memLp_two_iff_integrable_sq hm).mpr ?_
  refine (hH.integrable_sq.const_mul C).mono (hm.pow 2) (Filter.Eventually.of_forall fun ω => ?_)
  have h0 : 0 ≤ act (H ω) ^ 2 := sq_nonneg _
  have h1 := hC (H ω)
  simp only [Real.norm_eq_abs, abs_of_nonneg h0]
  exact h1.trans (le_abs_self _)

theorem act_sq_le_of_sq_le (act : ℝ → ℝ) (hact : Measurable act) (C : ℝ) (hC : ∀ z, act z ^ 2 ≤ C * z ^ 2)
    (H : Ω → ℝ) (hH : MemLp H 2) : ∫ ω, act (H ω) ^ 2 ≤ C * ∫ ω, H ω ^ 2 := by
  rw [← integral_const_mul]
  exact integral_mono (act_memLp_of_sq_le act hact C hC H hH).integrable_sq (hH.integrable_sq.const_mul C)
    fun ω => hC (H ω)

/-- The flip class implies the square bound with the same constant. -/
theorem sq_le_of_flip (act : ℝ → ℝ) (c : ℝ) (hflip : ∀ z, act z ^ 2 + act (-z) ^ 2 = c * z ^ 2) :
    ∀ z, act z ^ 2 ≤ c * z ^ 2 := fun z => by
  have := hflip z
  nlinarith [sq_nonneg (act (-z))]

/-- E act(H)² = (c / 2) E H² when act(z)² + act(-z)² = c z² and E act(-H)² = E act(H)². -/
theorem act_sq_of_flip (act : ℝ → ℝ) (hact : Measurable act) (c : ℝ)
    (hflip : ∀ z, act z ^ 2 + act (-z) ^ 2 = c * z ^ 2) (H : Ω → ℝ) (hH : MemLp H 2)
    (heq : ∫ ω, act (-H ω) ^ 2 = ∫ ω, act (H ω) ^ 2) :
    ∫ ω, act (H ω) ^ 2 = c / 2 * ∫ ω, H ω ^ 2 := by
  have hb := sq_le_of_flip act c hflip
  have h1 := (act_memLp_of_sq_le act hact c hb H hH).integrable_sq
  have h2 := (act_memLp_of_sq_le act hact c hb (fun ω => -H ω) hH.neg).integrable_sq
  have hsum : ∫ ω, c * H ω ^ 2 = (∫ ω, act (H ω) ^ 2) + ∫ ω, act (-H ω) ^ 2 := by
    rw [← integral_add h1 h2]
    exact integral_congr_ae (Filter.Eventually.of_forall fun ω => (hflip (H ω)).symm)
  rw [integral_const_mul, heq] at hsum
  linarith

/-- The pre-activation of a row R with symmetric law acting (through a measurable Φ) on Z independent of R:
    E act(H)² = (c / 2) E H² for H = (Σ_j R_j Φ(Z)_j) k and act in the flip class. -/
theorem act_sq_of_flip_layer {a : ℕ} {γ : Type*} [MeasurableSpace γ] (act : ℝ → ℝ) (hact : Measurable act) (c : ℝ)
    (hflip : ∀ z, act z ^ 2 + act (-z) ^ 2 = c * z ^ 2) (k : ℝ) (R : Fin a → Ω → ℝ) (Z : Ω → γ)
    (Φ : γ → Fin a → ℝ) (hR : ∀ j, Measurable (R j)) (hZ : Measurable Z) (hΦ : Measurable Φ)
    (hsym : Measure.map (fun ω => -(fun j => R j ω)) volume = Measure.map (fun ω j => R j ω) volume)
    (hRZ : IndepFun (fun ω j => R j ω) Z) (hH : MemLp (fun ω => (∑ j, R j ω * Φ (Z ω) j) * k) 2) :
    ∫ ω, act ((∑ j, R j ω * Φ (Z ω) j) * k) ^ 2 = c / 2 * ∫ ω, ((∑ j, R j ω * Φ (Z ω) j) * k) ^ 2 := by
  refine act_sq_of_flip act hact c hflip _ hH ?_
  have hψ : Measurable (fun q : (Fin a → ℝ) × γ => act ((∑ j, q.1 j * Φ q.2 j) * k) ^ 2) := by
    have hΦj : ∀ j, Measurable (fun q : (Fin a → ℝ) × γ => Φ q.2 j) :=
      fun j => (measurable_pi_apply j).comp (hΦ.comp measurable_snd)
    have hs : Measurable (fun q : (Fin a → ℝ) × γ => (∑ j, q.1 j * Φ q.2 j) * k) :=
      (Finset.measurable_sum _ fun j _ => ((measurable_pi_apply j).comp measurable_fst).mul (hΦj j)).mul_const k
    exact (hact.comp hs).pow_const 2
  have hUm : Measurable (fun ω j => R j ω) := Measurable.of_eval hR
  have h := integral_flip_of_indep (fun ω j => R j ω) Z hUm hZ hsym hRZ _ hψ
  simp only [Pi.neg_apply, neg_mul, Finset.sum_neg_distrib] at h
  exact h

end Comp3
end TensorEngine
