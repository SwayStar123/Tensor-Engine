import TensorEngine.OpsReal.Route
import TensorEngine.Proofs.RouteFlips.Gate

/-!
# The executed route is the restricted softmax gate (ties `Gate.lean` to `Ops.route`)

`Ops.route` (`torch_ops.route`) on positive scores `exp s` with `normalize = true` weights the
selected members by `exp s_e / Σ_sel exp s`, i.e. `gate sel s`, and selects a top-`k` set of `s`
(the exponential is increasing). So p22's smooth/flip decomposition and bounds apply verbatim to the
executed op, feature by feature.
-/

namespace TensorEngine.RouteFlips

open Finset

/-- The executed normalised route on `exp s` is `routed` over its selection, feature by feature. -/
theorem route_exp_eq_routed {N D : ℕ} (s : Fin N → ℝ) (v : Fin N → Fin D → ℝ) (k : ℕ) (scale : ℝ)
    (c : Fin D) :
    Ops.route (fun e => Real.exp (s e)) v k true scale none c =
      scale * routed (Ops.routeSel (fun e => Real.exp (s e)) k none) s (fun e => v e c) := by
  sorry

/-- The executed selection on `exp s` is a top-`k` set of `s` (for `k ≤ N`). -/
theorem routeSel_exp_topK {N : ℕ} (s : Fin N → ℝ) (k : ℕ) (hk : k ≤ N) :
    TopK k (Ops.routeSel (fun e => Real.exp (s e)) k none) s := by
  sorry

end TensorEngine.RouteFlips
