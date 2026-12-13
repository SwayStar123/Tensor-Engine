import TensorEngine.Proofs.AttnBall.SmallBall
import TensorEngine.Proofs.DyckConverse.Stein
import TensorEngine.Proofs.L2Basics

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.PosPoly

open Programs SignCube

variable {ι : Type} [Fintype ι] {d e : ℕ} {f g : (ι → ℝ) → ℝ}

private lemma signed_moments (hf : PosPoly d f) (hg : PosPoly e g) (c : ℝ) (p : ℕ) :
    Integrable (fun x => (f x + c * g x)^p) (stdG ι) ∧
    Tendsto (fun n => av (fun x : Cube (ι × Fin n) => (f (blocks n x) + c * g (blocks n x))^p))
      atTop (𝓝 (∫ x, (f x + c * g x)^p ∂stdG ι)) := by
  have aux {a : ℕ} {u : (ι → ℝ) → ℝ} (hu : PosPoly a u) :
      Integrable (fun x => (f x + c * g x)^p * u x) (stdG ι) ∧
      Tendsto (fun n => av (fun x : Cube (ι × Fin n) => (f (blocks n x) + c * g (blocks n x))^p * u (blocks n x)))
        atTop (𝓝 (∫ x, (f x + c * g x)^p * u x ∂stdG ι)) := by
    induction p generalizing a u with
    | zero => simpa only [pow_zero, one_mul] using And.intro hu.integrable (blocks_converge hu)
    | succ p ih =>
      obtain ⟨hi,hl⟩ := ih (hf.mul hu)
      obtain ⟨hj,hk⟩ := ih (hg.mul hu)
      have he (x) : (f x + c * g x)^(p+1) * u x =
          (f x + c * g x)^p * (f x * u x) + c * ((f x + c * g x)^p * (g x * u x)) := by ring
      simp only [he, integral_add hi (hj.const_mul c), integral_const_mul, av_add, av_scale]
      exact ⟨hi.add (hj.const_mul _), hl.add (hk.const_mul _)⟩
  simpa only [mul_one] using aux .one

/-- Sign-cube transfer permits subtraction, including an arbitrary deterministic centre. -/
lemma fourth_signed (hf : PosPoly d f) (hg : PosPoly e g) (c : ℝ) :
    (∫ x, (f x + c * g x)^4 ∂stdG ι) ≤ 9^(max d e) * (∫ x, (f x + c * g x)^2 ∂stdG ι)^2 := by
  have hd (n : ℕ) : Degree Finset.univ (max d e)
      (fun x : Cube (ι × Fin n) => f (blocks n x) + c * g (blocks n x)) := by
    exact ((blocks_degree hf n).weaken (le_max_left d e)).add
      (((blocks_degree hg n).weaken (le_max_right d e)).scale c)
  have hl := le_of_tendsto_of_tendsto' (hf.signed_moments hg c 4).2
    (((hf.signed_moments hg c 2).2.const_mul ((3 : ℝ)^max d e)).pow 2) (fun n => (hd n).fourth)
  rwa [mul_pow, ← pow_mul, mul_comm (max d e), pow_mul, show (3 : ℝ)^2 = 9 by norm_num] at hl

/-- A unit variance floor excludes concentration about *any* centre, not just the population prediction. -/
lemma miss (hf : PosPoly d f) (hv : 1 ≤ Var[f; stdG ι]) (c : ℝ) :
    ENNReal.ofReal ((1 - 1/4)^2 / 9^d) ≤ stdG ι {x | 1/2 ≤ |f x - c|} := by
  let μ := stdG ι
  let _ : MeasureSpace (ι → ℝ) := ⟨μ⟩
  let _ : IsProbabilityMeasure (volume : Measure (ι → ℝ)) :=
    inferInstanceAs (IsProbabilityMeasure (stdG ι))
  let Y (x : ι → ℝ) := (f x - c)^2
  have hm : Measurable Y := (hf.diff.continuous.measurable.sub measurable_const).pow_const _
  have h4 : Integrable (fun x => Y x ^ 2) μ ∧
      (∫ x, Y x ^ 2 ∂μ) ≤ 9^d * (∫ x, Y x ∂μ)^2 := by
    simpa only [μ, Y, ← pow_mul, show 2*2 = 4 from rfl, mul_one, sub_eq_add_neg,
      max_eq_left (Nat.zero_le d)] using
        And.intro (hf.signed_moments .one (-c) 4).1 (hf.fourth_signed .one (-c))
  have hl := (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2 h4.1
  have h1 : 1 ≤ ∫ x, Y x ∂μ := by
    rw [← variance_sub_const hf.lp.aestronglyMeasurable c] at hv
    exact hv.trans (variance_le_expectation_sq (hf.lp.sub (memLp_const c)).aestronglyMeasurable)
  have hp := paley_zygmund_identity_holds Y (1/4) hm.stronglyMeasurable hl (fun x => sq_nonneg _)
    (zero_lt_one.trans_le h1) (by norm_num) (by norm_num)
  let m := ∫ x, Y x ∂μ
  let v := ∫ x, Y x^2 ∂μ
  have hv' : 0 < v := (sq_pos_of_pos (zero_lt_one.trans_le h1)).trans_le (L2.sq_integral_le hl)
  have ht : {x | (1/4 : ℝ) * m ≤ Y x} ⊆ {x | 1/2 ≤ |f x - c|} := by
    intro x hx
    change 1/2 ≤ |f x - c|
    apply le_of_sq_le_sq _ (abs_nonneg _)
    rw [sq_abs]
    change 1/4 * m ≤ (f x - c)^2 at hx
    change 1 ≤ m at h1
    linarith
  refine le_trans ?_ (measure_mono (μ := μ) ht)
  apply (ENNReal.ofReal_le_iff_le_toReal (measure_ne_top _ _)).2
  refine le_trans ?_ hp
  change _ ≤ (1-1/4)^2 * m^2 / v
  rw [div_le_div_iff₀ (by positivity) hv']
  have hv4 : v ≤ 9^d * m^2 := h4.2
  linarith

end TensorEngine.BorelFeedback.VarDim.PosPoly
