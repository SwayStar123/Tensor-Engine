import TensorEngine.Proofs.BorelFeedback.VarDim.MomentFreeBasic
import TensorEngine.Proofs.BorelFeedback.VarDim.RankBox

open Set Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ}
variable (c : C)

/-- Balanced moment-free null/linear/Gram stability, using AE-zero for nonnegative zero tests. -/
theorem vardim_borel_rank_box (P₀ : Program C M 0) {R : ℝ} (hR : 1 ≤ R)
    (hm : ∀ k < K, Measurable (fun u => P₀.gate k u 0))
    (hg : ∀ k < K, PolyBounded (fun u => P₀.gate k u 0)) :
    ZeroStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) ∧
    RelationsStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) ∧
    GramStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) := by
  have hc (r : C → ℝ) (hr : r ∈ ratioBox R) : ConstantHyp P₀ (P₀.balanced r) K :=
    moment_free_constant P₀ _ hm hg (balanced_class_scales P₀
      (fun a => zero_lt_one.trans_le (hr.1 a).1))
  obtain ⟨_,hz,hr,hg,_⟩ := vardim_feedback_rank_box P₀ c hR hc
  exact ⟨hz,hr,hg⟩

end TensorEngine.BorelFeedback.VarDim
