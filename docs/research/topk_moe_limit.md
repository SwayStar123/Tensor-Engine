# Width limits of top-k MoE: what the release models need, what is provable, what is open

Scope note for the top-k MoE limit task (2026-12-05). Width n → ∞; N experts, top-k, tokens and steps fixed (Regime I
of `docs/papers/moe_mss.md`) unless stated.

## Which case the release models are in

- **Router parameterisation.** DeepSeek-V4.1 (`experiments/models/deepseek.py`, sqrt-softplus scores) and the Kimi K3
  replica (`experiments/models/kimi.py`, sigmoid scores) both have a single `nn.Linear(d, N)` router over the full
  width on a normed stream. Both are normalised top-k with a zero `balance` buffer that no replica updates. The engine
  gives both routers init std n^-1 and Adam lr n^-1 (`tests/golden/propagation_preregistered.json`). The init is held
  (`HELD_INIT_ISSUE` / `UNCERTIFIED_INIT_ISSUE`), not derived. So the logits are Θ(n^-1/2) at init. The engine reads
  the per-step change as Θ(1) (`ROUTER_MAXIMALITY`), but the first step moves them only by Θ(n^-1/2) (item 2). This is the readout-like router of μP-for-MoE (`docs/papers/mup_moe.md`, router as an output weight)
  and of the μP column of MSS Regime I (init std N^-1). It is **not** the "nondegenerate Θ(1) Gaussian logits" case.
- **Axes.** Along width at fixed N and k, this is Regime I. The experts axis (N grows, k fixed) and the granularity
  axis (N and k grow) are fine-grained regimes. Nothing below covers them.
- `RELEASE_MODELS` (`tests/known_misses.py`) lists only `deepseek_v41`. Kimi K3 is a frontier replica with the same
  router law.

## The structure of the limit (arithmetic and known results, checked against the code)

1. **At init the vanishing logits do no harm to the selection.** Top-k is invariant under strictly increasing score
   maps and under positive rescaling. With zero bias, S_0 = top-k(G_n) with G_n = √n ψ_0 = n^-1/2 ⟨q̃_e, h⟩
   (q̃ = n q, iid N(0,1)). Given the stream, G_n is exactly Gaussian with covariance Gram_n ⊗ I_N. So S_0 converges in
   law to the top-k of a Gaussian field with kernel K ⊗ I_N, which has no ties when K(x,x) > 0. The gates converge to
   1/k (φ(0) > 0 for sqrt-softplus and sigmoid). The routed output is a mixture over S_0, independent of the experts in
   the limit. The Θ(1) router is the same with G_n = ψ_0. **Provable now** (p34 Lemma 6 at t = 0, "fresh readouts").
   The real single-router layer is not in Lean: `block_moe_topk` has a router per block, and `block_moe_shared_router`
   fixes d and leaves d → ∞ open.
2. **After a step, the coarse limit ties by symmetry.** In a NETSOR⊤ limit, scalars (logits, a 1/n readout) are
   deterministic given the frozen selection history. Two experts with the same history (membership pattern over
   tokens and steps) are exchangeable in the frozen program, so their coarse logits are *equal*: ties have positive
   probability. A tie matters only where the k-th cutoff splits a class.
   - **Every expert ties at step 1.** The router's gradient at init is the readout's fresh readout of the expert
     outputs, Θ(n^-1/2) (the readout is independent of them). SGD and ε-Adam (fixed ε at the coherent gradient scale)
     therefore move the logits by Θ(n^-1/2), and the coarse limit ties all N experts at step 1 (B4). A sign step
     (ε → 0) would move them by a random Θ(1). Consistent with the engine's listed router miss (todo O21: measured
     n^-0.43 against 0), not yet shown to explain it.
   - **A class selected alone stays tied.** Exchangeable selected experts with normalised gates have equal r_e, so
     their coarse router gradient φ'/D (r_e − Σ g r) is 0. With one token, or one subset selected at every token,
     the coarse limit never moves (MSS: without symmetry breaking the router stays uniform).
   - **Never-selected class.** These rows get no gradient (a zero-state optimizer keeps them at init). The class is
     resolved by fresh Gaussian readouts of the current stream: p34 Theorem 8, "protected unused-block transfer".
     Unverified gpt-pro; the engine states it as `TWO_SCALE_SELECTION`. **Provable** given frozen-program convergence.
   - **Trained class split by the cutoff.** This happens when equal-history experts straddle the k-th slot. The
     selection is then decided by the n^-1/2 fluctuations of *trained* quantities. That needs a CLT for Tensor-Program
     fluctuations, which nobody has proved. p34 Counterexample 3 shows even that scale can tie, so n^-1 is needed.
     **Open.** The engine states it inside `BOUNDARY_AVOIDANCE`.
3. **The Θ(1)-logit router is not the μP router at fixed N.** This is heuristic arithmetic. Through a router of init
   std n^-1/2, the stream gradient is n^-1/2 ⟨g, v_e⟩, against μP's n^-1, so once training correlates g with the
   expert outputs it dominates. Regime I "with nondegenerate ranking keys" therefore has a clean limit at init, or with
   width-independent selection noise per token (noisy top-k with frozen noise; B2/B3). A token-shared noise does not
   do: it selects one subset everywhere, which then stays tied (item 2). MSS's footnote asks for routing randomness
   only with a zero router init.

## Targets (`formal/TensorEngine/Proofs/TopKLimit/Statements.lean`)

A1 coarse transfer, A2 two-scale transfer, A3 fresh readouts (probability on `Ops.routeSel`); B1 the init forward
pass for any router scale; B2/B3 T SGD / Adam steps with per-token selection noise; B4 the step-1 tie; B5 transfer
under the fluctuation CLT (`MoeFluctuationCLT`, open for T ≥ 1); B6 the step-1 fluctuation field's convergence.

## Provable with the existing machinery

- The abstract transfer theorems, stated on the executed `Ops.routeSel`. Pure probability over a finite tree of frozen
  histories:
  - coarse (p22 Theorem 14): convergent frozen scores plus strict visited margins give convergence of the history and
    the observable;
  - two-scale (p34 Lemma 3 / Theorem 4): an expansion a + n^-1/2 b with a strict lexicographic cutoff;
  - the conditional bridge: a fluctuation CLT gives transfer.
- The fresh-readout CLT, and the init forward pass of the real single-router layer, for any router scale.
- The frozen-history T-step programs: `netsor_piecewise_master_theorem` / `netsor_piecewise_master_frozen` for SGD and
  `adam_mlp_pw_limit` (ε > 0) for Adam, after a construction like `netsor_relu_mlp_t_steps`. This is the large piece
  of work.

## Open

- A cutoff inside a trained class (fluctuation CLT).
- Adam at ε = 0 (sign) beyond one step.
- A trained selection bias (none in the replicas).
- The fine-grained regimes (N, k → ∞ with n: an empirical-quantile threshold).
- Which branch the n^-1 init should take: the init is held, not derived.
