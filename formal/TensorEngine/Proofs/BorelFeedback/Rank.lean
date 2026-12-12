import TensorEngine.Proofs.BorelFeedback.VarDim.SquareRank

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K d : ℕ} {P : Program M L} {c : Coefficients L}

/-- Prefix rank stability, transfer of uniform relations and recovery of lifted Gram kernels. -/
theorem borel_feedback_rank_stability (h : HybridHyp P K ∅ c) :
    PrefixRankStable P K ∧
    (∀ (d : ℕ) (y : Row K × Row L → ℝ) (Y : Row K × Row L → Row d) (b : Row L → Row d),
      UniformRelation P c y Y b → RelationRate P y Y b) ∧
    (∀ (d r : ℕ) (Y : Row K × Row L → Row d), Measurable Y →
      (∀ j, (StagePolicy.hybrid ∅ c).Test P (fun x => Y x j)) → ∀ v : Fin r → Row L → Row d,
      KernelLifts P c Y v → LiftedGramRate P Y v) ∧
    (ConstantHyp P K → ∀ (d : ℕ) (Y : Row K → Row d), Measurable Y →
      P.badRate K fun _ => {G |
        matrixKer (empiricalGram P (fun x => Y x.1) G) ≠ borelKernel P Y ∨
        (empiricalGram P (fun x => Y x.1) G).rank ≠ d - Module.finrank ℝ (borelKernel P Y)}) := by
  exact ⟨VarDim.square_prefix_stable h,
    fun _ _ _ _ hrel => VarDim.square_relation_rate h hrel,
    fun _ _ _ hY ht _ hl => VarDim.square_lifted h hY ht hl,
    fun hc _ Y hm => VarDim.square_borel_gram hc Y hm⟩

end TensorEngine.BorelFeedback
