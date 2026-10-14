/- Second moment of a linear form in independent standard Gaussians whose coefficients do not depend on them
   (area TrainedAttention, the Gaussian witness): E[(Σ_a c_a Z_(idx a))²] = Σ_a E[c_a²] when each coefficient c_a is
   square-integrable and depends only on the coordinates outside the range of `idx`. This is the CLT step of the
   base point's forward claims (scores, logits) and of the non-cancellation bound for the residual sum. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.WitnessSpace

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.TrainedAttn.Gw

open Trained.Witness

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-- **Second moment of a linear form in independent standard Gaussians with independent coefficients.** -/
theorem glin {α : Type} [Fintype α] [DecidableEq α] (idx : α → ι) (hidx : Function.Injective idx)
    (c : α → (ι → ℝ) → ℝ) (hm : ∀ a, Measurable (c a)) (h2 : ∀ a, MemLp (c a) 2 (gaussPi ι))
    (hdep : ∀ a (x y : ι → ℝ), (∀ s, s ∉ Set.range idx → x s = y s) → c a x = c a y) :
    Integrable (fun x => (∑ a, c a x * x (idx a)) ^ 2) (gaussPi ι) ∧
      ∫ x, (∑ a, c a x * x (idx a)) ^ 2 ∂(gaussPi ι) = ∑ a, ∫ x, c a x ^ 2 ∂(gaussPi ι) := by
  have hexp : ∀ x : ι → ℝ, (∑ a, c a x * x (idx a)) ^ 2 =
      ∑ a, ∑ b, (c a x * c b x) * (x (idx a) * x (idx b)) := by
    intro x
    rw [sq, Finset.sum_mul_sum]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
  -- independence and integrability of each term
  have hterm : ∀ a b, Integrable (fun x => (c a x * c b x) * (x (idx a) * x (idx b))) (gaussPi ι) ∧
      ∫ x, (c a x * c b x) * (x (idx a) * x (idx b)) ∂(gaussPi ι)
        = (∫ x, c a x * c b x ∂(gaussPi ι)) * (if a = b then 1 else 0) := by
    intro a b
    have hphi : Integrable (fun x => c a x * c b x) (gaussPi ι) := (h2 a).integrable_mul (h2 b)
    have hpsi : Integrable (fun x : ι → ℝ => x (idx a) * x (idx b)) (gaussPi ι) :=
      (memLp_coord (idx a)).integrable_mul (memLp_coord (idx b))
    have hind : IndepFun (fun x => c a x * c b x) (fun x : ι → ℝ => x (idx a) * x (idx b)) (gaussPi ι) := by
      refine indep_of_depends_on (Finset.univ.image idx)ᶜ ({idx a, idx b} : Finset ι) ?_ _ _
        ((hm a).mul (hm b)) ((measurable_pi_apply _).mul (measurable_pi_apply _)) ?_ ?_
      · rw [Finset.disjoint_left]
        intro s hs hs'
        simp only [Finset.mem_compl, Finset.mem_image, Finset.mem_univ, true_and, Finset.mem_insert,
          Finset.mem_singleton] at hs hs'
        rcases hs' with rfl | rfl
        · exact hs ⟨a, rfl⟩
        · exact hs ⟨b, rfl⟩
      · intro x y hxy
        simp only [hdep a x y (fun s hs => hxy s (by simpa using hs)),
          hdep b x y (fun s hs => hxy s (by simpa using hs))]
      · intro x y hxy
        simp only [hxy (idx a) (by simp), hxy (idx b) (by simp)]
    refine ⟨hind.integrable_mul hphi hpsi, ?_⟩
    have := hind.integral_mul_eq_mul_integral hphi.aestronglyMeasurable hpsi.aestronglyMeasurable
    simp only [Pi.mul_apply] at this
    rw [this]
    congr 1
    by_cases hab : a = b
    · subst hab
      simp only [if_true, ← sq]
      exact integral_coord_sq _
    · rw [if_neg hab]
      exact integral_coord_mul (fun h => hab (hidx h))
  refine ⟨?_, ?_⟩
  · simp_rw [hexp]
    exact integrable_finset_sum _ fun a _ => integrable_finset_sum _ fun b _ => (hterm a b).1
  · simp_rw [hexp]
    rw [integral_finset_sum _ fun a _ => integrable_finset_sum _ fun b _ => (hterm a b).1]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [integral_finset_sum _ fun b _ => (hterm a b).1]
    simp_rw [(hterm a _).2]
    simp [sq]

end TensorEngine.Rules.TrainedAttn.Gw
