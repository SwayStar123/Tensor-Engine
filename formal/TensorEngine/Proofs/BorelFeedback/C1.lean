import TensorEngine.Proofs.BorelFeedback.ExactReduction
import TensorEngine.Proofs.BorelFeedback.FirstColumn
import TensorEngine.Proofs.BorelFeedback.ScalarInstructions

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

/-- A Gaussian sample mean exposes the need for parameter control of the terminal test. -/
def c1 : Program 1 1 where
  mat := fun _ => 0
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun _ => .moment (fun x => x.1 0)
  φ := fun _ _ => 1

/-- The bounded discontinuity which detects a nonzero sample mean. -/
def c1Test : Row 1 × Row 1 → ℝ := fun x => if x.2 0 ≠ 0 then 1 else 0

private lemma c1_standing : Standing c1 1 := by
  refine ⟨fun _ _ => measurable_const, fun _ _ => Programs.Measurable.PolyBounded.const 1,
    fun _ => le_rfl, ?_⟩
  intro j
  exact ⟨(measurable_pi_apply 0).comp measurable_fst,
    ⟨1, 1, fun u => by simpa [← Real.norm_eq_abs] using
      (norm_le_pi_norm u (0 : Fin 1)).trans (le_add_of_nonneg_left zero_le_one)⟩⟩

private lemma c1_theta_zero : (c1.pop 1).θ = 0 := by
  funext j
  rw [population_instruction (P := c1) j (k := 1) rfl]
  exact first_pop_mean c1 rfl

private lemma c1_eval_mean {n : ℕ} (G : Fin n → Row 1) (j : Fin 1) :
    c1.evalScalars G j = avg fun i => G i 0 := by
  have hj : j = 0 := Subsingleton.elim _ _
  subst j
  simp [Program.evalScalars, Program.sampleFold, Fin.foldl_succ, c1, GenX.restrRow]

private lemma c1_mean_ne_zero {n : ℕ} (hn : 0 < n) :
    ∀ᵐ W ∂matsLaw 1 n, c1.evalScalars (c1.run n 1 W) 0 ≠ 0 :=
  first_sample_mean_ne_zero c1 hn rfl (fun _ _ => rfl) (fun _ => c1_eval_mean _ _)

lemma not_h1_jump_at_zero {d : ℕ} (ν : Measure (Row d)) [IsProbabilityMeasure ν]
    (a b : ℝ) (hab : a ≠ b) :
    ¬ H1 ν (0 : Row 1) (fun x => if x.2 0 ≠ 0 then a else b) := by
  rintro ⟨_, r₀, D, hD, N, hNm, hN, hosc⟩
  have hr : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
  have hrr : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ r₀ :=
    nhdsWithin_le_nhds (Iic_mem_nhds hD.positive)
  have hPos : 0 < |a-b| := abs_pos.mpr (sub_ne_zero.mpr hab)
  have hlt := (tendsto_order.1 hD.vanishes).2 |a-b| hPos
  obtain ⟨r, ⟨hr', hrr'⟩, hlt'⟩ := ((hr.and hrr).and hlt).exists
  have he : ∀ᵐ u ∂ν, |a-b| ≤ D r u := by
    filter_upwards [ae_iff.2 (show ν {u | ¬ u ∉ N} = 0 by simpa using hN)] with u hu
    have ht : ‖(fun _ : Fin 1 => r) - (0 : Row 1)‖ ≤ r := by
      rw [sub_zero]
      exact (pi_norm_le_iff_of_nonneg hr'.le).2 fun _ => by simp [Real.norm_eq_abs, abs_of_pos hr']
    simpa [hr'.ne'] using hosc r hr' hrr' u hu _ ht
  have hlo := integral_mono_ae (integrable_const _) (hD.integrable r hr' hrr') he
  simp only [integral_const, probReal_univ, one_smul] at hlo
  exact (not_lt_of_ge hlo) hlt'

theorem counterexample_c1 : ConstantHyp c1 1 ∧ 0 < c1.pivot 0 ∧ Measurable c1Test ∧
    ¬ H1 (c1.pop 1).law (c1.pop 1).θ c1Test ∧ c1.center c1Test = 0 ∧
    ∀ n > 0, ∀ᵐ W ∂matsLaw 1 n, c1.stat c1Test (c1.run n 1 W) = 1 := by
  have hp : 0 < c1.pivot 0 := by
    rw [pivot_zero_of_const_one c1 (fun _ => rfl)]
    exact one_pos
  have hset : MeasurableSet {x : Row 1 × Row 1 | x.2 0 ≠ 0} :=
    (measurableSet_eq_fun ((measurable_pi_apply 0).comp measurable_snd) measurable_const).compl
  have hm : Measurable c1Test := Measurable.ite hset measurable_const measurable_const
  refine ⟨⟨c1_standing, ⟨?_, ?_⟩, ?_⟩, hp, hm, ?_, ?_, ?_⟩
  · intro k hk
    exact h1_const _ _ 1
  · intro j
    change H1 (c1.pop 1).law (c1.pop 1).θ (fun x : Row 1 × Row 1 => x.1 0)
    refine h1_parameterFree (measurable_pi_apply 0) ⟨1, 1, fun u => ?_⟩ _ _
    rw [← Real.norm_eq_abs, pow_one, one_mul]
    exact (norm_le_pi_norm u (0 : Fin 1)).trans (le_add_of_nonneg_left zero_le_one)
  · intro k hk hz
    have hk0 : k = 0 := by omega
    subst k
    exact (hp.ne' hz).elim
  · letI := (probability_moments_pop c1_standing 1 le_rfl).1
    rw [c1_theta_zero]
    exact not_h1_jump_at_zero _ 1 0 one_ne_zero
  · simp [Program.center, c1Test, c1_theta_zero]
  · intro n hn
    filter_upwards [c1_mean_ne_zero hn] with W hw
    simp [Program.stat, c1Test, hw, Programs.Measurable.winAvg, Fin.isLt, hn.ne']

end TensorEngine.BorelFeedback
