/- Under the dichotomy of each gate the profiles of the Dyck region share one inactivity radius: around the compact
centres an inactive gate vanishes almost everywhere on a common ball, and an active step has no zero pivot. -/
import TensorEngine.Proofs.DyckTracking.NullSet
import TensorEngine.Proofs.DyckTracking.Uniform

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
  have ind : ∀ m ≤ K, ∃ r > 0, r ≤ 1 ∧ ∀ k < m, ∀ i : Region U K R, pivot U i.val k = 0 →
      ∀ θ ∈ closedBall (thetaStar U i.val k) r, (fun u => gate U k u θ) =ᵐ[lawAt U i.val k] 0 := by
    intro m
    induction m with
    | zero => exact fun _ => ⟨1, one_pos, le_rfl, fun k hk => (Nat.not_lt_zero _ hk).elim⟩
    | succ m ih =>
      intro hm
      obtain ⟨r, hr, hr1, hk⟩ := ih (Nat.le_of_succ_le hm)
      obtain ⟨r', hr', hk'⟩ := step m hm
      refine ⟨min r r', lt_min hr hr', (min_le_left _ _).trans hr1, fun k hkm i hz θ hθ => ?_⟩
      rcases Nat.lt_succ_iff_lt_or_eq.mp hkm with hkm | rfl
      · exact hk k hkm i hz θ (closedBall_subset_closedBall (min_le_left _ _) hθ)
      · exact hk' i hz θ (closedBall_subset_closedBall (min_le_right _ _) hθ)
  obtain ⟨r, hr, hr1, hdead⟩ := ind K le_rfl
  exact ⟨r, hr, ⟨fun _ => ⟨hr, hr1⟩, fun i k hk => hdead k hk i⟩⟩

end TensorEngine.DyckTracking
