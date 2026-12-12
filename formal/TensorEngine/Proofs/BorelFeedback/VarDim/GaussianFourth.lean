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

variable {ι : Type} [Fintype ι] {d : ℕ} {f : (ι → ℝ) → ℝ}

lemma PosPoly.sq (hf : PosPoly d f) : PosPoly (d+d) (fun x => f x ^ 2) := by
  simpa only [pow_two] using hf.mul hf

/-- Dimension-free Gaussian fourth moment, obtained by transfer of the sign-cube inequality. -/
theorem PosPoly.fourth (hf : PosPoly d f) :
    (∫ x, f x ^ 4 ∂stdG ι) ≤ 9^d * (∫ x, f x ^ 2 ∂stdG ι)^2 := by
  classical
  have hh : PosPoly ((d+d)+(d+d)) (fun x => f x ^ 4) := by
    simpa only [← pow_mul,show 2*2 = 4 from rfl] using hf.sq.sq
  have h₄ := SignCube.blocks_converge hh
  have h₂ := ((SignCube.blocks_converge hf.sq).const_mul ((3:ℝ)^d)).pow 2
  have he := le_of_tendsto_of_tendsto' h₄ h₂ (fun n => (SignCube.blocks_degree hf n).fourth)
  rwa [mul_pow,← pow_mul,mul_comm d, pow_mul,show (3:ℝ)^2 = 9 by norm_num] at he

#print axioms PosPoly.fourth

end TensorEngine.BorelFeedback.VarDim
