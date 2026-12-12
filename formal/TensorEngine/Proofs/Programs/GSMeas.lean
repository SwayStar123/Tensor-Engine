/- Measurability of Gram-Schmidt directions. -/
import TensorEngine.Proofs.Programs.GS

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

variable {n : ℕ}

lemma measurable_vec_smul {Ω : Type*} [MeasurableSpace Ω] {c : Ω → ℝ} {u : Ω → Fin n → ℝ}
    (hc : Measurable c) (hu : Measurable u) : Measurable fun ω => c ω • u ω := by
  rw [measurable_pi_iff]
  intro j
  simp only [Pi.smul_apply, smul_eq_mul]
  exact hc.mul ((measurable_pi_apply j).comp hu)

lemma measurable_vec_sub {Ω : Type*} [MeasurableSpace Ω] {u v : Ω → Fin n → ℝ}
    (hu : Measurable u) (hv : Measurable v) : Measurable fun ω => u ω - v ω := by
  rw [measurable_pi_iff]
  intro j
  simp only [Pi.sub_apply]
  exact ((measurable_pi_apply j).comp hu).sub ((measurable_pi_apply j).comp hv)

lemma measurable_vec_sum {Ω ι : Type*} [MeasurableSpace Ω] (S : Finset ι) {f : ι → Ω → Fin n → ℝ}
    (hf : ∀ i ∈ S, Measurable (f i)) : Measurable fun ω => ∑ i ∈ S, f i ω := by
  rw [measurable_pi_iff]
  intro j
  simp only [Finset.sum_apply]
  exact Finset.measurable_sum (f := fun i ω => f i ω j) _ fun i hi => (measurable_pi_apply j).comp (hf i hi)

lemma measurable_ip {Ω : Type*} [MeasurableSpace Ω] {f g : Ω → Fin n → ℝ} (hf : Measurable f)
    (hg : Measurable g) : Measurable fun ω => ip (f ω) (g ω) := by
  unfold ip
  exact (Finset.measurable_sum (f := fun i ω => f ω i * g ω i) _ fun i _ =>
    ((measurable_pi_apply i).comp hf).mul ((measurable_pi_apply i).comp hg)).div_const _

variable {M : ℕ} (mat : ℕ → Fin M)

lemma measurable_gsDirs {Ω : Type*} [MeasurableSpace Ω] {x : Ω → ℕ → Fin n → ℝ}
    (hx : ∀ a, Measurable fun ω => x ω a) : ∀ t s, Measurable fun ω => gsDirs mat (x ω) t s
  | 0, _ => measurable_const
  | t + 1, s => by
      have ih := measurable_gsDirs hx t
      simp only [gsDirs, Function.update_apply]
      by_cases hs : s = t
      · simp only [hs, ite_true]
        unfold gsStep
        have hu : Measurable fun ω => x ω t - ∑ s ∈ range t,
            (if mat s = mat t then ip (x ω t) (gsDirs mat (x ω) t s) else 0) • gsDirs mat (x ω) t s := by
          refine measurable_vec_sub (hx t) (measurable_vec_sum _ fun s _ => ?_)
          refine measurable_vec_smul ?_ (ih s)
          by_cases hm : mat s = mat t
          · simp only [hm, ite_true]
            exact measurable_ip (hx t) (ih s)
          · simp only [hm, ite_false]
            exact measurable_const
        exact measurable_vec_smul (measurable_ip hu hu).sqrt.inv hu
      · simp only [hs, ite_false]
        exact ih s

lemma measurable_gsDir {Ω : Type*} [MeasurableSpace Ω] {x : Ω → ℕ → Fin n → ℝ}
    (hx : ∀ a, Measurable fun ω => x ω a) (t : ℕ) : Measurable fun ω => gsDir mat (x ω) t :=
  measurable_gsDirs mat hx (t + 1) t

end TensorEngine.Programs
