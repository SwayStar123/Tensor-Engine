# Width limits of top-k MoE: what the release models need, what is proved, what is open

Width n → ∞; N experts, top-k, tokens and steps fixed (Regime I of `docs/papers/moe_mss.md`). Statements:
`formal/TensorEngine/Generated/TopKLimit.lean` (claims `tensor_engine/claims/topk_limit.py`, objects
`Proofs/TopKLimit/Defs.lean`). The deferred targets B2 and B3 were Lean statements in
`Proofs/TopKLimit/Deferred.lean` at commit 8e095f95d2.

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
3. **The fine scale decides.** Under SGD the frozen fluctuations converge jointly to a centred Gaussian at every
   horizon: B6 (`moe_frozen_gaussian_clt`) requires weighted C^{1,1} activation and positive scores, weighted
   C^{1,1} for their first derivatives, and weighted C^{1,1} loss derivatives
   (P420, refereed by P422 / P423). No Adam CLT is proved (P422's fixed-ε argument assumes a recursive retained span;
   P423 §1 sketches another). Its cutoff is strict iff no L² class is split on a reachable prefix
   (`no_reachable_split_iff`). With strictly increasing scores and k ≤ N, the executed selection history then
   converges in law to the lexicographic one (B5, `moe_topk_sgd_two_scale`). Strictness can fail under a valid CLT: P420 astra §5 (T = 6, all smooth, two
   experts equal at both scales). Without a C^{1,1} ℓ' the CLT can fail: P420 sol §3 (T = 2, a Lipschitz ℓ' with an
   oscillating cusp). P421 / P424 give pointwise strictness for the ideal release scores (not torch's thresholded
   sqrt-softplus) on the one-layer model under activity and spanning conditions (paper). None of this discharges
   `TWO_SCALE_SELECTION` for the release models.
4. **A Θ(1)-logit router at fixed N** would dominate the stream gradient by √n once g correlates with the experts
   (heuristic), so nondegenerate ranking keys need per-token selection noise (deferred B2 / B3).

## Proved (Lean, standard axioms only)

A1 coarse finite-history transfer, A2 two-scale transfer, A3 fresh readouts, `gaussian_contrast_null`,
`no_reachable_split_iff`, B1 the init forward pass, B4 the step-1 tie, B6 the Gaussian frozen-field CLT at every
horizon, B5 the executed history under no reachable split.

## Open

- Strictness and the step-1 tie for the full release MoEs, beyond the one-layer model.
- A fixed-ε Adam CLT; Adam at ε = 0 (sign).
- A trained selection bias (none in the replicas); the fine-grained and experts-only regimes.
- Which branch the n^-1 router init should take: it is held, not derived.
