# HDEPTH Lean report

## Forced-response exactness (partial)

`forced_response_exact_norm_identity_holds` states that for a continuous linear map `T` from a nontrivial finite-dimensional real normed space, every input satisfies `‖T x‖ ≤ ‖T‖ ‖x‖` and a unit input attains `‖T x‖ = ‖T‖`. Thus it bounds the finite-dimensional forcing-to-state response operator, not an asymptotic limit or the executed network. Its witness is nondegenerate (unit norm), including when `T = 0`. The hypotheses hold for every fixed finite Euclidean forcing space. The present formal statement does **not** yet identify `T T*` with the propagator Gram sum, prove the `sqrt 2 * exp K` corollary, or establish a uniform-in-depth response bound; claiming the whole external Theorem 2 would overstate it.

The single-source claim is `claims.FORCED_RESPONSE_EXACT_NORM`. It is read as the exact-operator-norm foundation for `rules.depth_coherence` / `rules.sum_gains` and documents `assumptions.DEPTH_COHERENCE`: coherent `O(1/L)` own-map channels are compatible with a bounded response operator. It does not verify the init-map propagated channel for gradient histories, which remains a stated assumption.

## Adam and trained stacks

`abs_adamDir_le_cs` / `adamCS` already prove the external finite-horizon Cauchy–Schwarz bound for arbitrary gradient sequences, `0 ≤ β₁ < 1`, `0 < β₂ < 1`, and `ε ≥ 0`; `actions_of_adam_cs` already feeds it into the finite-horizon action theorem without `β₁² < β₂`. This change does not claim the trained-stack hypotheses have all been weakened: their `PNAdam` path still uses the older uniform `adamBound`, so removing that hypothesis remains open.

Theorem 4 and Theorem 5 were not duplicated: the existing trained-stack results concern the engine's channel model and conditional HDEPTH statements, while the external executed-network and prefix hypotheses do not presently have the missing engine bridge.

## Verification

- `lake build TensorEngine.Proofs.RuleBundles`: interrupted while rebuilding the invalidated import closure; the theorem compiled in an isolated Lean check before cache invalidation.
- `python -m pytest tests/test_claims_rule_bundles.py -q`: 28 passed; `tests/test_claims.py` reached 41% before its Lake subprocess hung and was interrupted.
- `#print axioms TensorEngine.forced_response_exact_norm_identity_holds`: not completed because the targeted import closure rebuild was interrupted; the generated check is present but remains unverified in this run.
