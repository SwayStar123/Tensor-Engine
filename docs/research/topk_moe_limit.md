# Width limits of top-k MoE: what the release models need, what is proved, what is open

Width n → ∞; N experts, top-k, tokens and steps fixed (Regime I of `docs/papers/moe_mss.md`). Statements:
`formal/TensorEngine/Generated/TopKLimit.lean` (claims `tensor_engine/claims/topk_limit.py`, objects
`Proofs/TopKLimit/Defs.lean`). The deferred targets B2, B3 and B6 were Lean statements in
`Proofs/TopKLimit/Deferred.lean` at commit 8e095f95d2 (B6 also on branch `topk-b6plan`).

## Which case the release models are in

- **Router parameterisation.** DeepSeek-V4.1 (the release MoE model) and the Kimi K3 replica each have one
  `nn.Linear(d, N)` router over the full width on a normed stream, normalised top-k, and a zero `balance` buffer that
  no replica updates. The engine holds both routers' init at std n^-1 (not derived) with Adam lr n^-1, so the logits
  are Θ(n^-1/2) at init: the readout-like router of μP-for-MoE and of MSS Regime I's μP column, not a router with
  nondegenerate Θ(1) Gaussian logits.
- **Axes.** Width at fixed N and k is Regime I. The experts-only axis (N grows at fixed k) lies outside MSS's three
  regimes; granularity (N and k grow) is fine-grained. Neither is covered.

## The structure of the limit

1. **Init.** Top-k reads only the order of the scores, so the vanishing logits select by the top-k of a Gaussian field
   with kernel K ⊗ I_N, tie-free when K(x, x) > 0, with gates 1/k. Proved on the single-router layer: B1
   (`moe_topk_init`).
2. **Step 1 ties.** The router's first gradient is the readout's fresh readout of the members' outputs. After one SGD
   or ε-Adam step every logit is still o(1): B4 (`moe_router_first_step_tie`, one layer). Experts with the same
   frozen history have equal coarse keys, and a subset selected alone keeps a zero coarse router gradient, so ties at
   the coarse scale persist.
3. **The fine scale decides.** Paper proof (P420, refereed by P422 / P423; Lean deferred as B6): under SGD the frozen
   fluctuation field is jointly centred Gaussian at every horizon for weighted C^{1,1} maps (fixed-ε Adam needs a
   recursive retained-span condition). Its cutoff is strict iff no L² class is split on a reachable prefix (proved:
   `no_reachable_split_iff`), and under both the executed history transfers (proved: B5, `moe_topk_sgd_two_scale`).
   Strictness always holding is false: P420 sol §3 (T = 2, a non-differentiable ℓ') and P420 astra §5 (T = 6, all
   smooth, two experts equal at both scales). P421 / P424 give pointwise strictness for the release scores on the
   one-layer model under activity and spanning conditions (paper).
4. **A Θ(1)-logit router at fixed N** would dominate the stream gradient by √n once g correlates with the experts
   (heuristic), so nondegenerate ranking keys need per-token selection noise (deferred B2 / B3).

## Proved (Lean, standard axioms only)

A1 coarse finite-history transfer, A2 two-scale transfer, A3 fresh readouts, `gaussian_contrast_null`,
`no_reachable_split_iff`, B1 the init forward pass, B4 the step-1 tie, B5 the executed history under the CLT and no
reachable split.

## Open

- B6, the Gaussian frozen-field CLT in Lean (decomposed on branch `topk-b6plan`).
- Strictness and the step-1 tie for the full release MoEs, beyond the one-layer model.
- The fixed-ε Adam CLT's retained-span condition; Adam at ε = 0 (sign).
- A trained selection bias (none in the replicas); the fine-grained and experts-only regimes.
- Which branch the n^-1 router init should take: it is held, not derived.
