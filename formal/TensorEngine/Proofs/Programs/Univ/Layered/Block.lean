/- One block step of the layered universality proof (task 41), abstractly. Rows i = 1..n of an iid block array a (law
   `blockLaw μ n`) act on inputs X_j ∈ ℝ^B that depend on an independent sample ω: S_i = Σ_j a_ij X_j = `rowS X (a i)`.
   For test functions f_i(S) (C³ with bounded derivatives, depending on ω and i) the average (1/n) Σ_i f_i(S_i)
   converges in probability to c as soon as (1) the Gram matrix of X tends to that of a reference array Xs, (2)
   Σ_j ‖X_j‖³ → 0, (3) the average of E f_i(rowS Xs g), g ~ N(0, I), tends to c. Route: conditional LLN over the rows
   (`rows_lln`), Lindeberg replacement by Gaussian weights (`lindeberg_sum`), and the Gaussian interpolation
   `gauss_gram_lip`. -/
import TensorEngine.Proofs.Programs.Univ.Layered.Interp
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Sum
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

variable {B : ℕ}

/-- If |Y| ≤ Z and Z → 0 in probability then Y → 0 in probability. -/
lemma CvP.of_abs_le {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {P : ∀ n, Measure (Ω n)}
    {Y Z : ∀ n, Ω n → ℝ} (hZ : CvP P Z 0) (h : ∀ n ω, |Y n ω| ≤ Z n ω) : CvP P Y 0 := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hZ ε hε)
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => measure_mono fun ω hω => ?_)
  have := (h n ω)
  simp only [Set.mem_setOf_eq, sub_zero] at hω ⊢
  exact hω.trans (this.trans (le_abs_self _))

/-- A partial second derivative is bounded by the norm of the second Fréchet derivative. -/
lemma abs_hess_le {f : (Fin B → ℝ) → ℝ} (c a : Fin B) (x : Fin B → ℝ) :
    |hess f c a x| ≤ ‖iteratedFDeriv ℝ 2 f x‖ := by
  have h := (iteratedFDeriv ℝ 2 f x).le_opNorm ![Pi.single c 1, Pi.single a 1]
  rw [iteratedFDeriv_two_apply] at h
  simp only [Fin.prod_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, Pi.norm_single, norm_one, mul_one,
    Real.norm_eq_abs] at h
  exact h

lemma measurable_rowS_joint {Ω : Type*} [MeasurableSpace Ω] {n : ℕ} {X : Ω → Fin n → Fin B → ℝ}
    (hX : Measurable X) : Measurable fun q : Ω × (Fin n → ℝ) => rowS (X q.1) q.2 := by
  refine measurable_pi_iff.2 fun b => Finset.measurable_sum _ fun j _ => ?_
  exact ((measurable_pi_apply j).comp measurable_snd).mul
    (((measurable_pi_apply b).comp (measurable_pi_apply j)).comp (hX.comp measurable_fst))

end TensorEngine.Programs.Univ
