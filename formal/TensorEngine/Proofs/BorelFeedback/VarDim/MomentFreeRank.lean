import TensorEngine.Proofs.BorelFeedback.VarDim.MomentFreeSupport
import TensorEngine.Proofs.BorelFeedback.VarDim.RankGeometry

open Set Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ}
variable (c : C)

/-- P446 2.3: balanced moment-free null/linear/Gram stability, using AE-zero for nonnegative zero tests. -/
theorem vardim_borel_rank_box (P₀ : Program C M 0) {R : ℝ} (hR : 1 ≤ R)
    (hm : ∀ k < K, Measurable (fun u => P₀.gate k u 0))
    (hg : ∀ k < K, PolyBounded (fun u => P₀.gate k u 0)) :
    ZeroStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) ∧
    RelationsStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) ∧
    GramStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) := by
  obtain ⟨hm', hg'⟩ := moment_free_design_hyps P₀ hm hg
  have hΩ : ∀ r ∈ ratioBox R, ∀ s, LocalPrefixSupport P₀.toMomentFreeSpec K r s := by
    intro r hr s
    exact vardim_local_prefix_event hm' (fun b => zero_lt_one.trans_le (hr.1 b).1)
      (polyClass (measurable_rowGate P₀.toMomentFreeSpec hm') hg') s
  have hz := moment_free_zero_from_prefix c P₀ hR hm hg hΩ
  have h1 : (1 : C → ℝ) ∈ ratioBox R := ⟨fun _ => ⟨le_rfl,hR⟩, Classical.choice ‹Nonempty C›, rfl⟩
  have he (r : C → ℝ) (hr : r ∈ ratioBox R) :
      SameNull (P₀.classLaw (P₀.balanced r) K c) (P₀.classLaw (P₀.balanced 1) K c) :=
    moment_free_class_null c P₀ (K := K) hm hg
      (fun j => zero_lt_one.trans_le (hr.1 j).1) (fun _ => one_pos)
  exact ⟨hz,relations_from_zero P₀ .source c hz, gram_from_box_of_null P₀ .source c P₀.balanced
    (fun n => minimumRatios n.1) h1 (balanced_geometry (C := C) R).1 (balanced_geometry (C := C) R).2.1
    he hz (moment_free_box_test c P₀ hm hg)⟩

#print axioms vardim_borel_rank_box

end TensorEngine.BorelFeedback.VarDim
