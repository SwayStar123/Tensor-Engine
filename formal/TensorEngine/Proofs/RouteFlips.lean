/- Proofs of the RouteFlips claims (`tensor_engine/claims/route_flips.py`): the identity of each claim is the tuple of
   the theorems in `Proofs/RouteFlips/` it states. -/
import TensorEngine.Generated.RouteFlips
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.RouteFlips.Exposure
import TensorEngine.Proofs.RouteFlips.FirstStep
import TensorEngine.Proofs.RouteFlips.FlipRms

namespace TensorEngine

open scoped BigOperators

theorem route_change_split_identity_holds : route_change_split_identity :=
  ⟨RouteFlips.change_eq_smooth_add_flip, RouteFlips.smooth_part_le, RouteFlips.flip_part_le,
    RouteFlips.flip_part_le_diam, RouteFlips.boundary_jump, RouteFlips.boundary_weight_bounds,
    RouteFlips.single_swap, RouteFlips.single_swap_top1, RouteFlips.route_exp_eq_routed,
    RouteFlips.routeSel_exp_topK, RouteFlips.route_exp_change_split⟩

theorem convex_combination_diameter_identity_holds : convex_combination_diameter_identity := by
  intro E V _ _ p q F D hp hq hp1 hq1 hD
  cases E with
  | zero => simp at hp1
  | succ E =>
    have hD₀ : 0 ≤ D := (norm_nonneg _).trans (hD 0 0)
    have hl1 : (∑ i, |p i - q i|) ≤ 2 := calc
      _ ≤ ∑ i, (p i + q i) := Finset.sum_le_sum fun i _ =>
        abs_le.mpr ⟨by linarith [hp i], by linarith [hq i]⟩
      _ = 2 := by norm_num [Finset.sum_add_distrib, hp1, hq1]
    rw [← Finset.sum_sub_distrib]
    simp_rw [← sub_smul]
    calc
      _ ≤ D / 2 * ∑ i, |p i - q i| := RouteFlips.norm_sum_sub_le p q hp1 hq1 F D hD
      _ ≤ D / 2 * 2 := mul_le_mul_of_nonneg_left hl1 (div_nonneg hD₀ (by norm_num))
      _ = D := by ring

theorem route_flip_rms_identity_holds : route_flip_rms_identity :=
  ⟨RouteFlips.flip_rms_bounds, RouteFlips.flip_moment_le, RouteFlips.flip_part_sq_bounds,
    RouteFlips.token_flip_rms_bounds, RouteFlips.routed_flip_moment_le, RouteFlips.routed_flip_sq_moment_bounds,
    RouteFlips.onehot_gram, RouteFlips.route_exp_flip_sq_moment_bounds⟩

theorem route_flip_probability_identity_holds : route_flip_probability_identity :=
  ⟨RouteFlips.flip_iff, RouteFlips.flip_gap_lt, RouteFlips.oscillation_le_two_mul_maxAbs,
    RouteFlips.conditional_flip_exponent, RouteFlips.route_flip_probability_actual⟩

theorem route_flip_identity_holds : route_flip_identity :=
  ⟨fun _ _ _ _ _ => Finset.sum_sdiff_sub_sum_sdiff.symm, fun S K hS => RouteFlips.infDist_le_of_ne S K hS,
    fun μ _ _ S K x u r hS => RouteFlips.flip_measure_le μ S K x u r hS,
    fun _ _ hk => ⟨RouteFlips.sel_eventually_eq hk,
      RouteFlips.infDist_le_of_ne _ _ (RouteFlips.sel_eventually_eq hk)⟩,
    route_change_split_identity_holds,
    route_flip_rms_identity_holds, route_flip_probability_identity_holds⟩

theorem route_two_scale_identity_holds : route_two_scale_identity :=
  ⟨fun k S c w γ B ρ r φ hφ hS hw hlex hc hρ hm =>
    ⟨RouteFlips.strictTopK_multiScale k S c w γ B ρ r hS hw hlex hc hρ hm,
      RouteFlips.routeSel_multiScale k S c w γ B ρ r φ hφ hS hw hlex hc hρ hm⟩,
    @RouteFlips.routeSel_twoScale⟩

theorem route_flip_scaling_holds : route_flip_scaling := by
  intro N j r τ β hN hβ
  have hN0 : 0 < N := one_pos.trans_le hN
  -- the swapped fraction min(1, (r / tau)^beta) is N to beta min(0, r - tau)
  have hfrac : min 1 ((N ^ r / N ^ τ) ^ β) = N ^ (β * min 0 (r - τ)) := by
    rw [← Real.rpow_sub hN0, ← Real.rpow_mul hN0.le, mul_comm (r - τ) β, mul_min_of_nonneg _ _ hβ.le, mul_zero]
    rcases le_total 0 (β * (r - τ)) with h | h
    · rw [min_eq_left h, Real.rpow_zero, min_eq_left (Real.one_le_rpow hN h)]
    · rw [min_eq_right h, min_eq_right (Real.rpow_le_one_of_one_le_of_nonpos hN h)]
  rw [hfrac, rpow_sq_eq hN0, rpow_sq_eq hN0, ← Real.rpow_add hN0]
  congr 1
  ring

end TensorEngine
