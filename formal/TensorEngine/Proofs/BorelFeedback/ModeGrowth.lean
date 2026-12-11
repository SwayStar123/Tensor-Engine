-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.ModeModel

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- The operator-norm recursion gives finite moments with at most polynomial width growth. -/
lemma joint_growth_coarse (h : HybridHyp P K ∅ c) (hg : GlobalProgram P K)
    (hp : IsProbabilityMeasure (P.pop K).law) (p q : ℕ) :
    let D := P.modeModel K hp
    ∃ C : ℝ, ∃ m : ℕ, ∀ n, 1 ≤ n →
      Integrable (fun W => D.average (fun u => (1 + ‖u‖) ^ p) n W ^ q) (D.law n) ∧
      (∫ W, D.average (fun u => (1 + ‖u‖) ^ p) n W ^ q ∂D.law n) ≤ C * (n : ℝ) ^ m := by
  sorry

/-- The deterministic augmented norm test is admitted by parameter continuity of the exact reconstruction. -/
lemma joint_growth_envelope_admitted (h : HybridHyp P K ∅ c) (p : ℕ) :
    H1 (P.reducedLaw K) (P.pop K).θ
      (P.comp c (fun x => (1 + ‖Fin.append x.1 x.2‖) ^ p)) := by
  sorry

/-- Tail truncation upgrades coarse growth and every-order concentration to the shared moment property. -/
lemma joint_growth_upgrade (h : Standing P K) (hp : IsProbabilityMeasure (P.pop K).law) (p : ℕ)
    (hcoarse : ∀ q : ℕ,
      let D := P.modeModel K hp
      ∃ C : ℝ, ∃ m : ℕ, ∀ n, 1 ≤ n →
        Integrable (fun W => D.average (fun u => (1 + ‖u‖) ^ p) n W ^ q) (D.law n) ∧
        (∫ W, D.average (fun u => (1 + ‖u‖) ^ p) n W ^ q ∂D.law n) ≤ C * (n : ℝ) ^ m)
    (hr : TestRate (k := K) P (fun _ => Set.univ) (fun x => (1 + ‖Fin.append x.1 x.2‖) ^ p)) :
    (P.modeModel K hp).PolyRowMoments p := by
  sorry

lemma packed_norm_test_measurable (p : ℕ) :
    Measurable (fun x : Row K × Row L => (1 + ‖Fin.append x.1 x.2‖)^p) := by
  sorry

lemma joint_growth_moments (h : HybridHyp P K ∅ c) (hg : GlobalProgram P K)
    (hp : IsProbabilityMeasure (P.pop K).law) :
    ∀ p, (P.modeModel K hp).PolyRowMoments p :=
  fun p => joint_growth_upgrade h.standing hp p (joint_growth_coarse h hg hp p)
    (borel_feedback_master.{0} h (packed_norm_test_measurable p) (joint_growth_envelope_admitted h p)).1

end TensorEngine.BorelFeedback
