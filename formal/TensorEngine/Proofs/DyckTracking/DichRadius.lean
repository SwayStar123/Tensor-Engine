/- Under the dichotomy of each gate the profiles of the Dyck region share one inactivity radius: around the compact
centres an inactive gate vanishes almost everywhere on a common ball, and an active step has no zero pivot. -/
import TensorEngine.Proofs.DyckTracking.NullSet
import TensorEngine.Proofs.DyckTracking.Uniform
import TensorEngine.Proofs.GramFloor

open MeasureTheory Metric

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} {R : ℝ} {U : Usage C M L}

/-- On the Dyck region, with each gate inactive or active, the profiles share one inactivity radius. -/
theorem inactive_radius_of_dich (h : Admissible U K) (hl : LocalJets U K R) (hd : Dich U K R) :
    ∃ r > 0, InactiveRadius U K (fun i : Region U K R => i.val) (fun _ => r) := by
  have step (k : ℕ) (hk : k < K) : ∃ r > 0, ∀ i : Region U K R, pivot U i.val k = 0 →
      ∀ θ ∈ closedBall (thetaStar U i.val k) r, (fun u => gate U k u θ) =ᵐ[lawAt U i.val k] 0 := by
    obtain ⟨hB, hag, w, hw⟩ := (region_size h hl (fun j hj => hd j (hj.trans hk)) hk.le).2
    rcases hd k hk with ⟨O, hO, hsub, hz⟩ | hA
    · obtain ⟨r, hr, hball⟩ := (centres_compact hB).exists_cthickening_subset_open hO hsub
      exact ⟨r, hr, fun i _ θ hθ => (lawAt_equiv_actLeb h (hl.frozenPoly) hk.le hag i.2).1.ae_le
        (hz θ (hball (closedBall_subset_cthickening (subset_centres i.2) r hθ)))⟩
    · obtain ⟨δ, hδ, hl⟩ := pivot_floor_of_active h hl hk hw hB hA
      exact ⟨1, one_pos, fun i hp => ((hδ.trans_le (hl i.val i.2)).ne' hp).elim⟩
  choose r hr hdead using fun k : Fin K => step k k.isLt
  obtain ⟨δ, hδ, hle⟩ := exists_pos_le_fin r hr
  have hp := lt_min hδ one_pos
  exact ⟨min δ 1, hp, fun _ => ⟨hp, min_le_right _ _⟩, fun i k hk hz θ hθ =>
    hdead ⟨k, hk⟩ i hz θ (closedBall_subset_closedBall ((min_le_left _ _).trans (hle ⟨k, hk⟩)) hθ)⟩

end TensorEngine.DyckTracking
