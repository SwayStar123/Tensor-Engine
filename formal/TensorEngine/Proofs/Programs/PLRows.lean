/- Pseudo-Lipschitz functions of rows and their Gaussian averages. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Defs
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Rate.Rows

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

/-! ### Matrix-vector products and pseudo-Lipschitz functions -/

lemma norm_mv_le {k : ℕ} (C : Fin k → Fin k → ℝ) (u : Fin k → ℝ) :
    ‖mv C u‖ ≤ (∑ a, ∑ b, |C a b|) * ‖u‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun a => ?_
  rw [Real.norm_eq_abs]
  calc |mv C u a| = |∑ b, C a b * u b| := rfl
    _ ≤ ∑ b, |C a b * u b| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ b, |C a b| * ‖u‖ := sum_le_sum fun b _ => by
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (by simpa [Real.norm_eq_abs] using norm_le_pi_norm u b) (abs_nonneg _)
    _ = (∑ b, |C a b|) * ‖u‖ := by rw [sum_mul]
    _ ≤ (∑ a, ∑ b, |C a b|) * ‖u‖ :=
        mul_le_mul_of_nonneg_right (single_le_sum (f := fun a => ∑ b, |C a b|)
          (fun a _ => sum_nonneg fun b _ => abs_nonneg _) (mem_univ a)) (norm_nonneg _)

lemma mv_sub_left {k : ℕ} (C D : Fin k → Fin k → ℝ) (u : Fin k → ℝ) : mv C u - mv D u = mv (C - D) u := by
  funext a
  simp only [mv, Pi.sub_apply, sub_mul, sum_sub_distrib]

lemma mv_sub_right {k : ℕ} (C : Fin k → Fin k → ℝ) (u v : Fin k → ℝ) : mv C u - mv C v = mv C (u - v) := by
  funext a
  simp only [mv, Pi.sub_apply, mul_sub, sum_sub_distrib]

lemma PseudoLipschitz.comp_mv {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p)
    (C : Fin k → Fin k → ℝ) :
    PseudoLipschitz (fun u => ψ (mv C u)) (|L| * max 1 (∑ a, ∑ b, |C a b|) ^ p * (∑ a, ∑ b, |C a b|)) p := by
  intro u u'
  set A := ∑ a, ∑ b, |C a b|
  have hA : 0 ≤ A := by positivity
  have h := hψ.abs_const (mv C u) (mv C u')
  have h1 := norm_mv_le C u
  have h2 := norm_mv_le C u'
  have h3 : ‖mv C u - mv C u'‖ ≤ A * ‖u - u'‖ := by rw [mv_sub_right]; exact norm_mv_le C _
  have hm : 1 + ‖mv C u‖ + ‖mv C u'‖ ≤ max 1 A * (1 + ‖u‖ + ‖u'‖) := by
    have := le_max_left 1 A
    have := le_max_right 1 A
    nlinarith [norm_nonneg u, norm_nonneg u']
  calc |ψ (mv C u) - ψ (mv C u')| ≤ |L| * (1 + ‖mv C u‖ + ‖mv C u'‖) ^ p * ‖mv C u - mv C u'‖ := h
    _ ≤ |L| * (max 1 A * (1 + ‖u‖ + ‖u'‖)) ^ p * (A * ‖u - u'‖) := by gcongr
    _ = |L| * max 1 A ^ p * A * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ := by rw [mul_pow]; ring

lemma PseudoLipschitz.mul' {k : ℕ} {f g : (Fin k → ℝ) → ℝ} {Lf Lg : ℝ} {pf pg : ℕ}
    (hf : PseudoLipschitz f Lf pf) (hg : PseudoLipschitz g Lg pg) :
    PseudoLipschitz (fun u => f u * g u) ((|f 0| + |Lf|) * |Lg| + (|g 0| + |Lg|) * |Lf|) (pf + pg + 1) := by
  intro u u'
  set s := 1 + ‖u‖ + ‖u'‖
  have hs1 : 1 ≤ s := by have := norm_nonneg u; have := norm_nonneg u'; linarith
  have hfu : |f u| ≤ (|f 0| + |Lf|) * s ^ (pf + 1) :=
    (hf.growth u).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith [norm_nonneg u']) _) (by positivity))
  have hgu : |g u'| ≤ (|g 0| + |Lg|) * s ^ (pg + 1) :=
    (hg.growth u').trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith [norm_nonneg u]) _) (by positivity))
  have hdf := hf.abs_const u u'
  have hdg := hg.abs_const u u'
  calc |f u * g u - f u' * g u'| = |f u * (g u - g u') + g u' * (f u - f u')| := by ring_nf
    _ ≤ |f u| * |g u - g u'| + |g u'| * |f u - f u'| := by
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul]
    _ ≤ ((|f 0| + |Lf|) * s ^ (pf + 1)) * (|Lg| * s ^ pg * ‖u - u'‖)
        + ((|g 0| + |Lg|) * s ^ (pg + 1)) * (|Lf| * s ^ pf * ‖u - u'‖) := by
        gcongr
    _ = ((|f 0| + |Lf|) * |Lg| + (|g 0| + |Lg|) * |Lf|) * s ^ (pf + pg + 1) * ‖u - u'‖ := by
        ring

lemma norm_comp_castLE_le {k a : ℕ} (h : a ≤ k) (u : Fin k → ℝ) : ‖(fun i : Fin a => u (Fin.castLE h i))‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_le_pi_norm u _

lemma norm_append_le {a b : ℕ} (u : Fin a → ℝ) (v : Fin b → ℝ) : ‖Fin.append u v‖ ≤ ‖u‖ + ‖v‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · simp only [Fin.append_left, Real.norm_eq_abs]
    have := norm_le_pi_norm u j
    simp only [Real.norm_eq_abs] at this
    linarith [norm_nonneg v]
  · simp only [Fin.append_right, Real.norm_eq_abs]
    have := norm_le_pi_norm v j
    simp only [Real.norm_eq_abs] at this
    linarith [norm_nonneg u]

lemma pseudoLipschitz_inp {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
    (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) (k a : ℕ) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (inp σ φ k a) L p := by
  by_cases h : a ≤ k
  · obtain ⟨L, p, hL⟩ := hφ a
    refine ⟨|σ a| * |L|, p, fun u u' => ?_⟩
    simp only [inp, dif_pos h]
    have hb := hL.abs_const (fun i => u (Fin.castLE h i)) (fun i => u' (Fin.castLE h i))
    have hd : ‖(fun i : Fin a => u (Fin.castLE h i)) - (fun i => u' (Fin.castLE h i))‖ ≤ ‖u - u'‖ :=
      norm_comp_castLE_le h (u - u')
    rw [← mul_sub, abs_mul]
    calc |σ a| * |φ a (fun i => u (Fin.castLE h i)) - φ a (fun i => u' (Fin.castLE h i))|
        ≤ |σ a| * (|L| * (1 + ‖(fun i : Fin a => u (Fin.castLE h i))‖ + ‖(fun i : Fin a => u' (Fin.castLE h i))‖) ^ p
            * ‖(fun i : Fin a => u (Fin.castLE h i)) - (fun i => u' (Fin.castLE h i))‖) :=
          mul_le_mul_of_nonneg_left hb (abs_nonneg _)
      _ ≤ |σ a| * (|L| * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖) := by
          gcongr
          · exact norm_comp_castLE_le h u
          · exact norm_comp_castLE_le h u'
      _ = |σ a| * |L| * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ := by ring
  · refine ⟨0, 0, fun u u' => ?_⟩
    simp [inp, dif_neg h]

lemma pseudoLipschitz_coord {k : ℕ} (a : Fin k) : PseudoLipschitz (fun u : Fin k → ℝ => u a) 1 0 := by
  intro u u'
  simp only [pow_zero, one_mul]
  have := norm_le_pi_norm (u - u') a
  rwa [Pi.sub_apply, Real.norm_eq_abs] at this

/-! ### Laws of large numbers for the rows of an iid Gaussian array -/

lemma weightLaw_eq_pi (n k : ℕ) : Limits.weightLaw n k = Measure.pi fun _ : Fin n => stdPi k := rfl

lemma memLp_two_of_pl {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    MemLp f 2 (stdPi k) := by
  rw [memLp_two_iff_integrable_sq hf.continuous.aestronglyMeasurable]
  exact Limits.integrable_pi_gaussian hf.sq (fun _ => 1)

/-- LLN for the rows: (1/n) Σ_i f(E i) → E f(ξ) in probability, f pseudo-Lipschitz. -/
lemma lln_rows {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    CvP (fun n => Limits.weightLaw n k) (fun n E => (∑ i, f (E i)) / n) (∫ ξ, f ξ ∂(stdPi k)) :=
  Rate.lln_rows_I Rate.rateIdeal_probRate hf

end TensorEngine.Programs
