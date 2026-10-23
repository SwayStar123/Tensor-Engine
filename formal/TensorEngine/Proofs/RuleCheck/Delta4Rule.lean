/- The part of `Proofs/RuleCheck/Delta4.lean` with the results about the rule model's records and helpers. -/
import TensorEngine.Proofs.RuleCheck.Forward3Basic
import TensorEngine.Proofs.RuleCheck.ScaleRule

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 1000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- `sum_gains` (claims.EQUICORRELATED_SUM): K = N^size unit terms with correlation c = 1/K_eff sum to
    E[(Σ)²] ≤ K' (K²/K_eff + K) (`hid`; K_eff = N^eff the model's effective count, `heff`); the pruned terms bound it. -/
theorem sumGains_sound (hr : ∀ a, 0 ≤ r a) (size eff dil : Exp) (how : String)
    (heff : effectiveCount size how dil = pure eff) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (sumGains size how dil).run s = .ok (ts, s')) (D L Ke : ℝ → ℝ)
    (hL : ∀ N : ℝ, 1 ≤ N → L N = N ^ val A r size) (hKe : ∀ N : ℝ, 1 ≤ N → Ke N = N ^ val A r eff) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → D N ≤ K * (L N ^ 2 / Ke N + L N)) : UpperSum A r D ts := by
  have heq : (sumGains size how dil).run s
      = (prune <$> EQUICORRELATED_SUM.exponent [("size", size), ("effective", eff)]).run s := by
    simp [sumGains, heff]
  rw [heq] at h
  obtain ⟨ts0, h0', rfl⟩ := run_map_ok _ _ _ _ _ h
  let Q : String → ℝ → ℝ := fun nm => if nm = "size" then (fun N => L N ^ 2) else (fun N => Ke N ^ 2)
  refine upperSum_prune hr (exponent_sound _ _ ts0 s s' h0' Q ?_ ?_ D ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩)
  · intro _ _ p _ N _; simp only [Q]; split_ifs <;> exact sq_nonneg _
  · simp only [EQUICORRELATED_SUM, List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false, forall_eq_or_imp,
      forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp
    exact ⟨⟨upper_count hL, fun _ => lower_count hKe⟩, upper_count hL⟩
  · have hL0 : 0 ≤ L N := by rw [hL N hN]; exact Real.rpow_nonneg (by linarith) _
    have hK0 : 0 < Ke N := by rw [hKe N hN]; exact Real.rpow_pos_of_pos (by linarith) _
    have hA : (Ke N ^ 2) ^ (-1 / 2 : ℝ) = (Ke N)⁻¹ := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hK0.le]; norm_num; exact Real.rpow_neg_one _
    have hB : (L N ^ 2) ^ (2⁻¹ : ℝ) = L N := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hL0]; norm_num
    congr 1
    simp [claimSum, termProd, EQUICORRELATED_SUM, Q]
    rw [hA, hB]
    ring

end TensorEngine.Rules
