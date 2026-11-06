import TensorEngine.OpsReal.Route
import TensorEngine.Proofs.RouteFlips.Gate

/-!
# The executed route is the restricted softmax gate (ties `Gate.lean` to `Ops.route`)

`Ops.route` (`torch_ops.route`) on positive scores `exp s` with `normalize = true` weights the
selected members by `exp s_e / Σ_sel exp s`, i.e. `gate sel s`, and selects a top-`k` set of `s`
(the exponential is increasing). So the smooth/flip decomposition and bounds apply verbatim to the
executed op, feature by feature.
-/

namespace TensorEngine.RouteFlips

open Finset

/-- The executed normalised route on `exp s` is `routed` over its selection, feature by feature. -/
theorem route_exp_eq_routed {N D : ℕ} (s : Fin N → ℝ) (v : Fin N → Fin D → ℝ) (k : ℕ) (scale : ℝ)
    (c : Fin D) :
    Ops.route (fun e => Real.exp (s e)) v k true scale none c =
      scale * routed (Ops.routeSel (fun e => Real.exp (s e)) k none) s (fun e => v e c) := by
  rw [Ops.route_apply]
  unfold Ops.routeWeight routed gate
  rw [Ops.route_foldl_sum]
  · simp only [↓reduceIte, smul_eq_mul]
    unfold Ops.routeSel
    rw [← Finset.sum_subset (Finset.subset_univ
      (Ops.routeIndices (fun e => Real.exp (s e)) k none).toFinset)]
    · apply congrArg (scale * ·)
      apply Finset.sum_congr rfl
      intro e he
      simp only [List.mem_toFinset] at he
      simp [he]
    · intro e _ he
      simp [he]
  · exact Ops.routeIndices_nodup _ _ _

/-- The executed selection on `exp s` is a top-`k` set of `s` (for `k ≤ N`). -/
theorem routeSel_exp_topK {N : ℕ} (s : Fin N → ℝ) (k : ℕ) (hk : k ≤ N) :
    TopK k (Ops.routeSel (fun e => Real.exp (s e)) k none) s := by
  constructor
  · rw [Ops.routeSel_card, Nat.min_eq_left hk]
  · intro i hi j hj
    have h := Ops.routeSel_key_ge (fun e => Real.exp (s e)) k none i hi j hj
    simp only [add_zero] at h
    exact (Real.exp_le_exp).mp h


/-- An executed exp-score route step is exactly smooth plus flip, with a diameter bound per feature. -/
theorem route_exp_change_split {N D : ℕ} (s s' : Fin N → ℝ) (v v' : Fin N → Fin D → ℝ)
    (k : ℕ) (hk0 : 0 < k) (hkN : k ≤ N) (scale diam : ℝ) (c : Fin D)
    (hdiam : ∀ a b, |v' a c - v' b c| ≤ diam) :
    let A := Ops.routeSel (fun e => Real.exp (s e)) k none
    let B := Ops.routeSel (fun e => Real.exp (s' e)) k none
    Ops.route (fun e => Real.exp (s' e)) v' k true scale none c -
        Ops.route (fun e => Real.exp (s e)) v k true scale none c =
      scale * (routed A s' (fun e => v' e c) - routed A s (fun e => v e c)) +
        scale * (routed B s' (fun e => v' e c) - routed A s' (fun e => v' e c)) ∧
      |scale * (routed B s' (fun e => v' e c) - routed A s' (fun e => v' e c))| ≤
        |scale| * (if A = B then 0 else diam) := by
  dsimp only
  rw [route_exp_eq_routed, route_exp_eq_routed]
  constructor
  · rw [change_eq_smooth_add_flip]
    ring
  · rw [abs_mul]
    apply mul_le_mul_of_nonneg_left _ (abs_nonneg scale)
    simpa [Real.norm_eq_abs] using flip_part_le_diam k
      (Ops.routeSel (fun e => Real.exp (s e)) k none)
      (Ops.routeSel (fun e => Real.exp (s' e)) k none) s' (fun e => v' e c) diam hk0
      (Ops.routeSel_card _ _ _ |>.trans (Nat.min_eq_left hkN)) (routeSel_exp_topK s' k hkN)
      (fun a b => by simpa [Real.norm_eq_abs] using hdiam a b)

end TensorEngine.RouteFlips
