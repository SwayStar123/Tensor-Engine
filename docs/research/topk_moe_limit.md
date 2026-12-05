# Width limits of top-k MoE: what the release models need, what is provable, what is open

Scope note for the top-k MoE limit task (2026-12-05). Width n → ∞; N experts, top-k, tokens and steps fixed (Regime I
of `docs/papers/moe_mss.md`) unless stated. Statements: `formal/TensorEngine/Proofs/TopKLimit/Statements.lean`.

## Which case the release models are in

- **Router parameterisation.** DeepSeek-V4.1 (`experiments/models/deepseek.py`, sqrt-softplus scores) and the Kimi K3
  replica (`experiments/models/kimi.py`, sigmoid scores) both have a single `nn.Linear(d, N)` router over the full
  width on a normed stream, normalised top-k, and a zero `balance` buffer that no replica updates. The engine gives
  both routers init std n^-1 and Adam lr n^-1 (`tests/golden/propagation_preregistered.json`); the init is held
  (`HELD_INIT_ISSUE` / `UNCERTIFIED_INIT_ISSUE`), not derived. So the logits are Θ(n^-1/2) at init: the readout-like
  router of μP-for-MoE (`docs/papers/mup_moe.md`) and of MSS Regime I's μP column. It is **not** the "nondegenerate
  Θ(1) Gaussian logits" case.
- **Axes.** Along width at fixed N and k, this is Regime I. The experts axis (N grows, k fixed) and the granularity
  axis (N and k grow) are fine-grained regimes; nothing here covers them.
- `RELEASE_MODELS` (`tests/known_misses.py`) lists only `deepseek_v41`; Kimi K3 is a frontier replica with the same
  router law.

## The structure of the limit

1. **At init the vanishing logits do no harm to the selection.** Top-k is invariant under strictly increasing score
   maps and positive rescaling. With zero bias, S_0 = top-k(G_n), G_n = √n ψ_0 = n^-1/2 ⟨q̃_e, h⟩ (q̃ = n q iid
   N(0,1)), exactly Gaussian with covariance Gram_n ⊗ I_N given the stream. So S_0 converges in law to the top-k of a
   Gaussian field with kernel K ⊗ I_N, tie-free when K(x,x) > 0; the gates tend to 1/k. The Θ(1) router is the same
   with G_n = ψ_0. Not yet in Lean: `block_moe_topk` has a router per block, `block_moe_shared_router` fixes d.
2. **After a step the coarse limit ties.** In a NETSOR⊤ limit the logits are deterministic given the frozen selection
   history, and experts with the same history (membership pattern over tokens and steps) are exchangeable, so their
   coarse logits are equal.
   - **Every expert ties at step 1** (B4, on the one-layer model). The router's gradient at init is the readout's
     fresh readout of the expert outputs, O(n^-1/2); SGD and ε-Adam (fixed ε at the coherent gradient scale) move the
     logits by that much. So the engine's aligned Θ(1) router change (`ROUTER_MAXIMALITY`) does not hold at step 0.
     For k ≥ 2 a sign step (ε = o(n^-1/2)) would move them by a random Θ(1); at k = 1 the router gets no gradient.
     Consistent with the listed router miss (todo O21: measured n^-0.43 against 0), not shown to explain it.
   - **A class selected alone stays tied.** Exchangeable selected experts with normalised gates have equal r_e, so
     their coarse router gradient φ'/D (r_e − Σ g r) is 0: with one token, or one subset selected at every token, the
     coarse limit never moves (MSS: without symmetry breaking the router stays uniform).
   - **Hence the selection is decided at the n^-1/2 scale.** At step 1 the fluctuation field is jointly Gaussian per
     frozen history (fresh readouts of init rows, plus first-step responses with deterministic coefficients), so the
     step-1 selection converges in law (B6). From step 2 on it needs a CLT for fluctuations of trained Tensor-Program
     quantities, which nobody has proved; p34 Counterexample 3 shows that scale can tie too. The engine states this
     inside `BOUNDARY_AVOIDANCE` / `TWO_SCALE_SELECTION`.
3. **The Θ(1)-logit router is not the μP router at fixed N** (heuristic). Through a router of init std n^-1/2 the
   stream gradient is n^-1/2 ⟨g, v_e⟩ against μP's n^-1, so it dominates once training correlates g with the expert
   outputs. Nondegenerate ranking keys therefore come from per-token selection noise frozen over training (noisy
   top-k; B2/B3). A token-shared noise selects one subset everywhere, which stays tied (item 2).

## Targets

- **Pure probability on `Ops.routeSel`:** A1 coarse finite-history transfer (p22 Theorem 14), A2 two-scale transfer
  (p34 Lemma 3 / Theorem 4), A3 the fresh-readout CLT (p34 Lemma 6).
- **The single-router layer:**
  - B1, the init forward pass for any router scale with √n cR → c0 < ∞;
  - B2/B3, T SGD / Adam steps with per-token noise (frozen-program convergence from
    `netsor_piecewise_master_frozen` / `adam_mlp_pw_limit` after a construction like `netsor_relu_mlp_t_steps`; that
    the frozen MoE program meets their hypotheses is to be checked: the large piece of work);
  - B4, the step-1 tie;
  - B5, transfer under the fluctuation CLT (`MoeFluctuationCLT`);
  - B6, that CLT at T = 1.

## Open

- `MoeFluctuationCLT` for T ≥ 2 (a cutoff splitting a trained class).
- Adam at ε = 0 (sign) beyond one step.
- A trained selection bias (none in the replicas).
- The fine-grained regimes (N, k → ∞ with n: an empirical-quantile threshold).
- Which branch the n^-1 router init should take: it is held, not derived.
