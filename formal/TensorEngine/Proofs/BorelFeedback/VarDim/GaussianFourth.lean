import TensorEngine.Proofs.AttnBall.SmallBall
import TensorEngine.Proofs.L2Basics
import TensorEngine.Proofs.BorelFeedback.VarDim.SignMoments

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs

namespace SignCube

variable {ι : Type} [Fintype ι] [DecidableEq ι] {d : ℕ} {f : (ι → ℝ) → ℝ}

/-- Disjoint blocks approximate one Gaussian per matrix entry without increasing degree. -/
def blocks (n : ℕ) (x : Cube (ι × Fin n)) (i : ι) := block n (fun j => x (i,j))

omit [DecidableEq ι] in
lemma blocks_degree (hf : PosPoly d f) (n : ℕ) :
    Degree Finset.univ d (fun x : Cube (ι × Fin n) => f (blocks n x)) := by
  induction hf with
  | zero => exact .const _ _
  | one => exact .const _ _
  | add _ _ h₁ h₂ => exact .add h₁ h₂
  | scale _ _ ih => exact ih.scale _
  | @step d f i _ ih =>
    have h : Degree Finset.univ 1 (fun x : Cube (ι × Fin n) => blocks n x i) := by
      unfold blocks block
      apply Degree.scale
      apply Degree.sum
      intro j _
      simpa only [mul_one] using (Degree.step (Finset.mem_univ (i,j))
        (Degree.const (s := Finset.univ) 0 1))
    rw [Nat.add_comm]
    exact h.mul ih

lemma av_blocks (n : ℕ) (a : ι → ℕ) :
    av (fun x : Cube (ι × Fin n) => powerProduct a (blocks n x)) =
      ∏ i, moment (a i) n := by
  let e : Cube (ι × Fin n) ≃ (ι → Cube (Fin n)) := Equiv.curry _ _ _
  let F (i : ι) (x : Cube (Fin n)) := block n x ^ (a i)
  have he : (∑ x : Cube (ι × Fin n), powerProduct a (blocks n x)) =
      ∏ i, ∑ y, F i y := by
    rw [Fintype.prod_sum F]
    exact Equiv.sum_comp e (fun x => ∏ i, F i (x i))
  rw [av,he,Fintype.card_congr e,Fintype.card_fun,Nat.cast_pow,← inv_pow]
  simp only [moment,av,Finset.prod_mul_distrib,Finset.prod_const,Finset.card_univ]
  rfl

lemma blocks_converge (hf : PosPoly d f) :
    Tendsto (fun n => av (fun x : Cube (ι × Fin n) => f (blocks n x))) atTop
      (𝓝 (∫ x, f x ∂stdG ι)) := by
  refine (hf.cone (fun u => Integrable u (stdG ι) ∧
    Tendsto (fun n => av (fun x : Cube (ι × Fin n) => u (blocks n x))) atTop
      (𝓝 (∫ x, u x ∂stdG ι))) ?_ ?_ ?_ ?_).2
  · exact ⟨integrable_zero _ _ _,by simp [av_const]⟩
  · intro a
    refine ⟨powerProduct_integrable a,?_⟩
    simp only [av_blocks,powerProduct_integral]
    exact tendsto_finsetProd Finset.univ fun i _ => moment_limit (a i)
  · intro u v hu hv
    refine ⟨hu.1.add hv.1,?_⟩
    simp only [av_add,integral_add hu.1 hv.1]
    exact hu.2.add hv.2
  · intro c u _ hu
    refine ⟨hu.1.const_mul _,?_⟩
    simp only [av_scale,integral_const_mul]
    exact hu.2.const_mul c

end SignCube

namespace PosPoly

open SignCube

variable {ι : Type} [Fintype ι] {d e : ℕ} {f g : (ι → ℝ) → ℝ}

omit [Fintype ι] in
lemma power (hf : PosPoly d f) (p : ℕ) : PosPoly (d*p) (fun x => f x ^ p) := by
  induction p with
  | zero => simpa using (PosPoly.one (ι := ι))
  | succ p ih =>
    simp only [Nat.mul_succ, pow_succ]
    exact ih.mul hf

omit [Fintype ι] in
lemma sq (hf : PosPoly d f) : PosPoly (d+d) (fun x => f x ^ 2) := by
  simpa only [Nat.mul_two] using hf.power 2

lemma differentiable (hf : PosPoly d f) : Differentiable ℝ f := by
  induction hf with
  | zero => exact differentiable_const _
  | one => exact differentiable_const _
  | step i _ ih => exact (differentiable_apply i).mul ih
  | scale _ _ ih => exact ih.const_mul _
  | add _ _ h₁ h₂ => exact h₁.add h₂

lemma memLp_two (hf : PosPoly d f) : MemLp f 2 (stdG ι) :=
  (memLp_two_iff_integrable_sq hf.differentiable.continuous.aestronglyMeasurable).2 hf.sq.integrable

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
theorem fourth (hf : PosPoly d f) (hg : PosPoly e g) (c : ℝ) :
    (∫ x, (f x + c * g x)^4 ∂stdG ι) ≤ 9^(max d e) * (∫ x, (f x + c * g x)^2 ∂stdG ι)^2 := by
  have hd (n : ℕ) : Degree Finset.univ (max d e)
      (fun x : Cube (ι × Fin n) => f (blocks n x) + c * g (blocks n x)) := by
    exact ((blocks_degree hf n).weaken (le_max_left d e)).add
      (((blocks_degree hg n).weaken (le_max_right d e)).scale c)
  have hl := le_of_tendsto_of_tendsto' (hf.signed_moments hg c 4).2
    (((hf.signed_moments hg c 2).2.const_mul ((3 : ℝ)^max d e)).pow 2) (fun n => (hd n).fourth)
  rwa [mul_pow, ← pow_mul, mul_comm (max d e), pow_mul, show (3 : ℝ)^2 = 9 by norm_num] at hl

/-- Paley–Zygmund for deviations from a deterministic centre, including the unshifted lower tail. -/
lemma deviation (hf : PosPoly d f) (c : ℝ) {b : ℝ} (hb : 0 < b)
    (h1 : b^2 ≤ ∫ x, (f x - c)^2 ∂stdG ι) :
    ENNReal.ofReal ((3/4)^2 / 9^d) ≤ stdG ι {x | b/2 ≤ |f x - c|} := by
  let μ := stdG ι
  let _ : MeasureSpace (ι → ℝ) := ⟨μ⟩
  let _ : IsProbabilityMeasure (volume : Measure (ι → ℝ)) :=
    inferInstanceAs (IsProbabilityMeasure (stdG ι))
  let Y (x : ι → ℝ) := (f x - c)^2
  have hm : Measurable Y := (hf.differentiable.continuous.measurable.sub measurable_const).pow_const _
  have h4 : Integrable (fun x => Y x ^ 2) μ ∧
      (∫ x, Y x ^ 2 ∂μ) ≤ 9^d * (∫ x, Y x ∂μ)^2 := by
    simpa only [μ, Y, ← pow_mul, show 2*2 = 4 from rfl, mul_one, sub_eq_add_neg,
      max_eq_left (Nat.zero_le d)] using
        And.intro (hf.signed_moments .one (-c) 4).1 (hf.fourth .one (-c))
  have hl := (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2 h4.1
  have hp := paley_zygmund_identity_holds Y (1/4) hm.stronglyMeasurable hl (fun x => sq_nonneg _)
    ((sq_pos_of_pos hb).trans_le h1) (by norm_num) (by norm_num)
  let m := ∫ x, Y x ∂μ
  let v := ∫ x, Y x^2 ∂μ
  have hv' : 0 < v := (sq_pos_of_pos ((sq_pos_of_pos hb).trans_le h1)).trans_le (L2.sq_integral_le hl)
  have ht : {x | (1/4 : ℝ) * m ≤ Y x} ⊆ {x | b/2 ≤ |f x - c|} := by
    intro x hx
    change b/2 ≤ |f x - c|
    apply le_of_sq_le_sq _ (abs_nonneg _)
    rw [sq_abs]
    change 1/4 * m ≤ (f x - c)^2 at hx
    change b^2 ≤ m at h1
    linarith
  refine le_trans ?_ (measure_mono (μ := μ) ht)
  apply (ENNReal.ofReal_le_iff_le_toReal (measure_ne_top _ _)).2
  refine le_trans ?_ hp
  change _ ≤ (1-1/4)^2 * m^2 / v
  rw [div_le_div_iff₀ (by positivity) hv']
  have hv4 : v ≤ 9^d * m^2 := h4.2
  linarith

end PosPoly

end TensorEngine.BorelFeedback.VarDim
