-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PrefixRank

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K d : ℕ} {P : Program M L} {c : Coefficients L}

/-- A Gram matrix inherits the assumed lifted kernel by exact rowwise relation transfer. -/
lemma gram_kernel_inclusion (h : HybridHyp P K ∅ c) (hs : (StagePolicy.hybrid ∅ c).Invariant P K)
    {Y : Row K × Row L → Row d} (hm : Measurable Y) {r : ℕ}
    {v : Fin r → Row L → Row d} (hv : KernelLifts P c Y v) :
    P.badRate K fun _ => {G |
      ¬ Submodule.span ℝ (Set.range fun a => v a (P.evalScalars G)) ≤ matrixKer (empiricalGram P Y G)} := by
  sorry

/-- Entrywise Gram convergence prevents the empirical rank from falling below the limiting rank. -/
lemma gram_rank_lower_rate (h : HybridHyp P K ∅ c) (hs : (StagePolicy.hybrid ∅ c).Invariant P K)
    {Y : Row K × Row L → Row d} (hm : Measurable Y)
    (hg : ∀ j, (StagePolicy.hybrid ∅ c).Test P (fun x => Y x j)) :
    P.badRate K fun _ => {G | (empiricalGram P Y G).rank < (populationGram P Y).rank} := by
  sorry

/-- Combine rank lower bound, inclusion, and continuity of the independent lifts. -/
lemma gram_rank_of_inclusion (h : HybridHyp P K ∅ c) (hs : (StagePolicy.hybrid ∅ c).Invariant P K)
    {Y : Row K × Row L → Row d} {r : ℕ} {v : Fin r → Row L → Row d} (hv : KernelLifts P c Y v)
    (hlower : P.badRate K fun _ => {G | (empiricalGram P Y G).rank < (populationGram P Y).rank})
    (hker : P.badRate K fun _ => {G |
      ¬ Submodule.span ℝ (Set.range fun a => v a (P.evalScalars G)) ≤ matrixKer (empiricalGram P Y G)}) :
    LiftedGramRate P Y v := by
  sorry

lemma lifted_gram_stability (h : HybridHyp P K ∅ c) (hs : (StagePolicy.hybrid ∅ c).Invariant P K)
    {Y : Row K × Row L → Row d} (hm : Measurable Y)
    (hg : ∀ j, (StagePolicy.hybrid ∅ c).Test P (fun x => Y x j)) {r : ℕ}
    {v : Fin r → Row L → Row d} (hv : KernelLifts P c Y v) : LiftedGramRate P Y v :=
  gram_rank_of_inclusion h hs hv (gram_rank_lower_rate h hs hm hg) (gram_kernel_inclusion h hs hm hv)

lemma truncated_borel_gram (h : ConstantHyp P K) (hs : (StagePolicy.hybrid ∅ (fun j _ => P.coef j)).Invariant P K)
    {Y : Row K → Row d} (hY : Measurable Y) :
    P.badRate K fun _ => {G |
      matrixKer (empiricalGram P (fun x => Y x.1) G) ≠ borelKernel P Y ∨
      (empiricalGram P (fun x => Y x.1) G).rank ≠ d - Module.finrank ℝ (borelKernel P Y)} := by
  sorry

end TensorEngine.BorelFeedback
