-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.RankModel
import TensorEngine.Proofs.BorelFeedback.PrefixProjection
import TensorEngine.Proofs.BorelFeedback.PopulationRetained

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L}

/-- On the prefix rank event, the positive inputs already span their full empirical class. -/
lemma finiteInputSpan_eq_span_positive (h : Standing P K) {n k : ℕ} (hk : k ≤ K)
    (w : Fin (2*M)) {G : Fin n → Row k} (hG : G ∈ P.rankEvent) :
    finiteInputSpan P w G =
      Submodule.span ℝ {x | ∃ a < k, cls P.mat P.tr a = w ∧ 0 < P.pivot a ∧ x = GenX.xin P.X G a} := by
  let B : Set (Row n) :=
    {x | ∃ a < k, cls P.mat P.tr a = w ∧ 0 < P.pivot a ∧ x = GenX.xin P.X G a}
  have hpos (a : ℕ) (ha : a < k) (hw : cls P.mat P.tr a = w) (hp : 0 < P.pivot a) :
      GenX.xin P.X G a ∈ Submodule.span ℝ B := Submodule.subset_span ⟨a,ha,hw,hp,rfl⟩
  refine le_antisymm (Submodule.span_le.2 ?_) (Submodule.span_mono ?_)
  · rintro x ⟨a,ha,hw,rfl⟩
    rcases (integral_nonneg fun _ => sq_nonneg _ : 0 ≤ P.pivot a).eq_or_lt with hz | hp
    · obtain ⟨c,hc⟩ := hG a ha hz.symm
      rw [hc]
      exact Submodule.sum_mem _ fun j hj => Submodule.smul_mem _ _ (by
        obtain ⟨hja,hjw,hp⟩ := (mem_retained_population h (ha.trans_le hk)).1 hj
        exact hpos j (hja.trans ha) (hjw.trans hw) hp)
    · exact hpos a ha hw hp
  · rintro x ⟨a,ha,hw,_,rfl⟩
    exact ⟨a,ha,hw,rfl⟩

end TensorEngine.BorelFeedback
