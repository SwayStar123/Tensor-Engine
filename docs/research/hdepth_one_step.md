# HDEPTH after one and two gradient steps (external unverified arguments, 2026-10-12)

Unverified transcription of a gpt-6-astra-pro result (its proofs are not in the repo); numbers are the source's.

## Model and correspondence

A pre-norm residual MLP stack like `PNNet`: RMS norm without gain (eps ≥ 0 inside), untied Gaussian blocks
x_{l+1} = x_l + c B_l φ(A_l N(x_l)), c = c0 L^−½, m/n → ρ, fixed nonzero input, Gaussian embedding (coordinate
variance q0 > 0), readout V/n with fixed output dimension, loss gradient bounded, continuous at 0, ∇ℓ(0) ≠ 0;
tanh or ReLU; one SGD step (μP rates) or one first-step Adam step (ε_n = c e/n, e ≥ 0, sign included). It differs
from `prenorm_adam_trained_alpha_half` (ReLU, Adam histories, channel decomposition at a hybrid base point) in being
a width-first limit of one executed step, and in the quantity bounded: only the initial-weight part of the
propagated change, P_l = c B_l^0 [φ(A_l^0 N(x_l^1)) − φ(A_l^0 N(x_l^0))]; the follow-up below covers an executed-network
analogue containing the grown-A and grown-B pieces; transfer to the engine's dB_l,P remains open.

## Result

- **Initial-weight part.** The width-limit Gram Γ^L of the P_l satisfies, for every j ≤ L,
  Σ_{i,k<j} Γ_ik ≤ (1 + (j − 1)c²/(q0 + ε)) Σ_{i<j} Γ_ii, so the ratio is at most 1 + c0²/(q0 + ε) uniformly in L;
  cross-depth correlations are O(1/L), not zero.
- **How.** Each Gaussian block is conditioned on the adaptive forward/backward transcript; each P_l splits into a
  fresh term (independent across untied blocks) and a drift along the initial backward process, whose relative
  correlation is O(1/L). Gradient dependence on later blocks is kept, not assumed away.
- **Trained HORTH is false** (both arguments after the step; explicit SGD and sign-Adam examples); the source bounds
  it by O(1/L) in the stream energy. The engine's HORTH is an initialisation hypothesis and is not affected.
- **Checks (source):** κ ≈ 1.20 at L = 16, n = 512 (48 seeds; quadrature 1.195); joint ray n = m = L ≤ 128:
  1.14–1.23; three steps at n = L = 64: 0.98 (SGD), 0.95 (Adam), empirical only.

## Follow-up: the full trained-weight channel (same source, unverified)

- **Source claims (full channel):** for the executed-network analogue of the engine's propagated channel,
  c B_l^1 [φ(A_l^1 u_l^1) − φ(A_l^1 u_l^0)] (grown-A and grown-B parts included; not reconciled with the hybrid
  base point and event truncation of `prenorm_adam_trained_alpha_half`), same model plus a positive embedding learning
  rate, width first, one SGD or first-step Adam step (sign included), tanh or ReLU: the width-limit Gram ratio is at
  most 1 + c0² R*² uniformly in L, with an explicit R* that depends on the learning-rate multipliers and does not blow
  up as ε → 0. The source attributes it to a fresh / drift decomposition; proof not checked.
- **Source claims (grown pieces):** an untied genuine-SGD witness (tanh, small c0) where the grown-B piece alone has
  κ = Θ(L); its amplitude is O(c²), so the full channel still has a depth-uniform
  Gram-ratio bound in the claimed width-first limit. Source reports full κ ≈ 1.01–1.09 and
  grown-only 12–53 (n = L ≤ 128), and full κ ≈ 8.8 at base SGD rate 5, L = 64.
- **Source claims (fixed unscaled Adam ε):** raw hidden changes are O(1/n); the n²-rescaled channel has an
  infinitesimal-SGD limit with the rate-free bound.

## Second follow-up: two SGD steps (same source, unverified; raw text `external/2026-10-12:staged/results/hdepth_two_step.txt`)

- **Source claims (two-step SGD):** in the width-first tanh model with untied Gaussian blocks, fixed positive RMS ε,
  a positive embedding rate, and a loss gradient nonzero at 0 and bounded away from 0 and ∞ at the first trained output
  (linear, logistic, positive-ε normalised probe), both the total (0 → 2) and incremental (1 → 2) full-channel Gram
  ratios are bounded uniformly in depth, for fixed finite nonnegative rate multipliers; no small-rate assumption.
- **Mechanism (source):** fresh noise in the second backward sweep stops the second embedding update cancelling, which
  gives fresh forward noise and a per-layer variance floor, so the O(c) drift bound becomes relative.
- **Not covered:** second-step loss gradients vanishing with depth, Adam's full channel, three or more steps.
- **Source claims (finite width):** an exact transfer κ_n ≤ (K2 + e)/(1 − d) from relative Gram errors (d diagonal,
  e total), event-truncated; the depth-uniform error rate it needs is not established. Parameter-snapshot hybrids
  c B^s [φ(A^r U^2) − φ(A^r U^a)] are covered; a separately recomputed hybrid input adds a channel needing its own
  bound, and changing the base point has no universal domination (scalar counterexample).
- **Source claims (joint-ray rate H3 is false as posed):** for two losses with ℓ'(0) = −1 and Lipschitz gradients,
  ℓ'±(y) = −(1 ± λ min(|y|, 1)), the full-channel Gram contrast is Θ(n^−½), so a 1/n weak-Gram rate fails for
  at least one; with merely continuous gradients there is no polynomial rate. A correct finite-width statement needs a
  loss-modulus term E ω(|y_n|). This refutes the route, not joint-ray HDEPTH.
- **Source claims (Adam):** for real bias-corrected moments and arbitrary histories, |m̂_t|/(√v̂_t + ε) ≤
  A_t = (Σ_s a_ts²/b_ts)^½, so the grown-B part keeps its extra residual factor c after any fixed number of Adam steps;
  the full channel through B^0 is not controlled (Adam breaks the Gaussian closure).
- **Source reports:** two-step κ at L = 16, n = 512 (32 seeds): 0.90 total, 1.25 increment, matching its Gaussian
  recursion (0.89, 1.26); n = L ≤ 128: SGD 0.86–1.40, Adam 0.93–1.17; four steps empirical only; base rate 5 grows
  (9.5 → 16.5, no plateau at the tested depths).

## Third follow-up: two actual-Adam steps on a ReLU stack (same source, unverified)

Raw text `external/2026-10-12b:staged/results/hdepth_adam_relu_two_step.txt` (commit aec2d407). Checked here: the indicator-variance identity E Var(1{G1>0} | G0) = arccos(r²)/(2π) and the
counterexample ratio 1 + (L − 1)2/π.

- **Source claims (two Adam steps, ReLU, width first):** untied pre-norm ReLU stack, loss −y, actual bias-corrected
  Adam moments (0 ≤ β1 < 1, 0 < β2 < 1), raw epsilons zero or matched positive (mixed allowed), positive embedding
  rate, no weight decay or learned gains: the total and incremental full trained-weight channels have a depth-uniform
  Gram-ratio bound with explicit (very conservative) constants, for every fixed finite rate choice.
- **Mechanism:** no Gaussian closure. The second adjoint is a Gaussian linear part plus bounded univariate BV functions
  of the initial Gaussian history plus fresh Gaussian noise of uniformly positive variance; the two-step Adam ratio
  has total variation ≤ 6A2 along any line, so the fresh noise smooths it. ReLU's kink: the weak mean correction is
  O(c) (bulk delta and old-kink jump terms), the strong gate perturbation O(√c).
- **Finite width:** inserting the operator-norm event costs ≤ c² H4² √δ_E with δ_E exponentially small (any fixed number
  of Adam steps); the finite-width-to-limit Gram error is still uncontrolled, so no explicit L ≤ n^γ ray.
- **Fixed unscaled positive Adam ε, frozen readout:** for the channel from step a to step t (t > a, any fixed t), the
  width limit is (t − a) times the one-step tangent-SGD channel, so it keeps the bound 1 + c0²/(q0 + ε_RMS) (ε_RMS the
  RMS-norm epsilon). Feature-learning t > 2 is not proved (multihistory smoothing missing).
- **Counterexample:** bounded histories and sign-conditioning do not give incoherence (c ζ |G_l| has ratio 1 + (L−1)2/π).
- **Source reports:** n = m = L ≤ 128, two Adam steps, ε 0 or 0.1: total 0.86–0.94, increment 0.96–1.06; four steps
  1.16–1.20 (empirical only).

## Fourth follow-up: learned norm gains, decay, finite-width projection error (same source, unverified)

Raw text `external/2026-10-13:staged/results/hdepth_learned_gains.txt` (commit c2f48db9; condensed transcription).
Spot-checked: the score example (42), the softmax bound (43) and A_t² for fixed betas (38).

- **Learned gains break HDEPTH at an order-one gain step:** per-coordinate gains after the RMS norm, one actual Adam
  step, every group's rate positive (gain rate λ_γ fixed, matrices λc/n), gains staying in [0.5, 1.5]: κ_L = Θ(L) for
  the post-step channel
  P_l = c B_l^1 [ReLU(A_l^1 (γ_l^1 ⊙ U_l^1)) − ReLU(A_l^1 (γ_l^1 ⊙ U_l^0))], which uses the trained gain,
  A and B at both operands, and E(X_L)² = Θ(√L). This differs from the pre-step-parameter channel, which uses γ^0,
  A^0 and B^0 at both operands. The gain's own gradient update makes A's input respond at order one
  to A's backward query (projection λ_γ(2/π)√(q/(q + ε)), no factor c).
- **Gain rate ∝ c restores it (one step):** η_γ = λ_γ c with any fixed finite normalised gain / embedding ε and bounded
  retentions gives a depth-uniform κ bound (explicit, coarse ≈ 5.4·10⁵ in the example). For c = c0 L^−α, ½ ≤ α < 1,
  a gain rate L^−β with β < 1 − α gives κ_L ≳ L^(1−2β), beyond the allowance L^(2α−1). The effective gain ε is
  e_γ = n ε_raw / c; the mechanism is Θ(λ_γ/(1 + e_γ)), so the executed response, not the raw lr alone, sets the
  regime.
- **Engine (derivation golden, `rules mup None`):** `deep / adam` (residual L^−1, α = 1) gives the norm gains lr 1 =
  L^(α−1) and ε L^−1 n^−1 (e_γ = Θ(1)), the boundary. `deep_alpha_half / adam` (residual folded into W_o / W_down's
  L^−½ init) gives the gains lr 1 and ε L^−1 n^−1, so e_γ = L^−½ → 0 and the gain rate is Θ(1): the source's divergent
  regime, if the parametrisations correspond. Its in-branch matrices (W_q, W_up) also get lr n^−1, not the source's
  c/n, so the map needs checking before this is called an engine error.
- **Decay:** decoupled AdamW unrolls to W^t = p_t W⁰ − Σ η_s(Π d_r)R_s; bounded raw-lr-coupled decay on A, B and
  readout (embedding undecayed) leaves the gain-free two-step width-limit Grams unchanged.
- **Finite width (H5, one component):** replacing only the transpose-query-projected part of B⁰'s fresh noise is a
  martingale-difference error with prefix energy (c²/n) Σ E[σ_l² r_l], r_l ≤ t (no factor L). Finite-width
  conditional means, covariances and inputs remain uncontrolled; no explicit (L, n) region.
- **Multihistory (H7):** a projection-contraction lemma (safe for singular history Grams) and a conditional-Gaussian
  score bound reduce t-step HDEPTH to two local estimates: backward-span projections of the channel inputs O(c), and a
  final-forward noise floor. Neither is proved for the executed network; the gain counterexample violates the first.
- **Attention:** projection and AdamW bounds survive; the lower bound needs an observable value-feature floor (row-
  constant logits and equal value rows are invisible) and the head regime. No attention theorem.
- **Source reports (empirical):** n = 64, L = 256, gain rate 0.5: κ = 4.84 (step 1), 7.54 (step 2); gain rate 0.5/√L
  with decay 0.1: 1.01, 0.98. Frozen matrices, gains and embedding at 0.5: κ 1.36 / 4.18 / 20.26 at L = 64 / 256 /
  1024, matching width-limit quadrature 1.37 / 4.11 / 19.12.

## Fifth follow-up: the optimizer-gauge map, G0, boundary rates (same source, unverified)

Raw text `external/2026-10-13b:staged/results/hdepth_g0_gauge.txt` (commit 3f3e19b1; condensed transcription).
Supersedes the fourth follow-up's "Engine" bullet.

- **Gauge map (exact, finite width, multistep):** storing C = cB scales Adam's state (m_B = c m_C, v_B = c² v_C), so the
  same training needs η_B = η_C / c, ε_B = c ε_C, decay w_B = c w_C (SGD: η_B = η_C / c²).
- **G0's rates are outside the restored regime:** stored W_a lr a/n, W_b lr b c/n (c = L^−½), gains
  lr Θ(1) and gain ε c²/n unfold to matrix multipliers a/c, b/c (√L larger than the earlier theorem's c/n) and a
  sign-like gain step. Theorem A (one step, width first, ReLU, loss −y, a = b = 10⁻³, gain and embedding rates ½, raw ε
  c²/n): κ_L = Θ(L) for the full trained channel. Theorem B: fixing only the gain rate (∝ c) still gives Θ(L) with
  W_a lr ½/n. Neither says every base constant diverges.
- **Boundary sufficiency (Theorem C, one step, α ∈ [½, 1]):** stored η_A ∝ L^(α−1)/n, η_C ∝ L^−1/n, η_γ ∝ L^(α−1)
  give κ_L ≤ K L^(2α−1) with K explicit and independent of L, n, α. Under C = L^−α B these are CompleteP's hidden
  L^(α−1)/n and pre-LN L^(α−1) rates (`docs/papers/completep.md`).
- **Source's float64 (n = 64, pooled seeds):** Theorem A instance κ 1.23 / 4.01 / 18.3 / 89.3 at L = 64 / 256 /
  1024 / 4096; a = b = ½: 4.24 / 20.6 / 94.6 at L = 64 / 256 / 1024; boundary rates 0.99 (L = 64), 1.04 (L = 256).
- **G0 was not the engine's α = ½ rule** (findings 2026-10-13): it was read off `deep_alpha_half / adam`, which is
  derived without `init_independent_of=("depth",)`; the solver then adds L^−½ to W_o / W_down's init on top of the
  imposed L^−½ multiplier, an α = 1 network (CompleteP's α = 1 rules in a folded storage, κ ≤ L allowed). With
  depth-independent init the engine gives the boundary rates above; an unmerged shipped-model measurement of them
  (branch `w-gainhd`) is pending review.
- **Open (source):** two corrected learned-gain steps, gain-free t = 3, a quantitative finite-width transfer (relative
  entrywise error must be O(L^(2α−2))).

## Sixth follow-up: non-laziness at the boundary rates, Adam's storage covariance (same source, unverified)

Raw text `external/2026-10-13c:staged/results/hdepth_nonlazy_gauge.txt` (condensed transcription).

- **Non-lazy (one step, width first, ReLU, loss −y, explicit residual c = c0 L^−α, h = L^(α−1), rates A, B ∝ h/n, gains
  ∝ h, bounded normalised ε):** split x_L¹ − x_L⁰ = Δe + Σ O_ℓ + Σ P_ℓ exactly (O: own update at the old input, P:
  propagated). The direct pieces are Θ(1/L) each and coherent (κ_own = Θ(L)), so Σ O_ℓ = Θ(1); the final stream and its
  normalised features move Θ(1), also with a frozen embedding. At α = ½ the propagated sum is Θ(1) with κ_P = O(1).
  HDEPTH constrains the propagated channel only.
- **Maximal direct update:** the source lower-bounds ‖Σ O_ℓ‖ by a sum of per-group terms c·(d_A n η_A + d_B n η_B +
  d_γ η_γ) with d_A, d_B, d_γ > 0 (its sign argument: every group's descent projection has the same sign), so for
  uniform schedules and bounded normalised ε, bounded direct movement requires n η_A, n η_B, η_γ = O((Lc)^−1), and at
  equality each group with a positive base rate contributes: A, B lr L^(α−1)/n, gains L^(α−1), matched ε L^−α/n (stored C = cB: lr 1/(Ln)).
  These are the engine's depth-independent-init α = ½ rules.
- **Local linearisation:** for α < 1 each block is linear in its own increment up to O(√h) (summed), not globally lazy;
  at α = 1 not forced (the CompleteP paper's complete-feature-learning distinction).
- **Adam storage covariance (exact, every step):** W = sV needs η_V = η_W/|s|, ε_V = |s| ε_W (s² inside the sqrt),
  decoupled decay w_V = |s| w_W, init σ_V = σ_W/|s|; SGD η/s²; coupled L2 λ s². The linear symmetry group is coordinate
  scalings and permutations only (dense rotations are not Adam symmetries). Exponent invariants for a compiler test:
  p+i, p+ℓ, e−p, d−p, ℓ+d (p = exponent of s; i, ℓ, e, d of init, lr, ε, decay).
- **Source's float64 (n = 64, α = ½, pooled):** final-change mean square 0.83–0.88 at L = 16 … 1024; direct κ 6.9 / 25.8 /
  102 / 400; propagated κ 1.02–1.05; two steps at L = 256: propagated κ 0.93 (total), 1.13 (increment), numerical only.

## Seventh follow-up: two steps with learned gains (same source, unverified)

Raw text `external/2026-10-13f:staged/results/hdepth_h2_two_step.txt` (condensed transcription).

- **Not closed.** No unconditional two-step theorem and no counterexample. Numerically (α = ½, n = 64–128,
  L = 64–1024, eight seeds, rate constants 0.2) the step-2 propagated coherence is 0.91–1.06 and the direct channel
  stays coherent (κ_O ≈ 0.4 L); α = ¾ and 1 give 2.2 and 22 at L = 1024.
- **Source claims (setting of the sixth follow-up: ReLU stack, loss −y, rates ∝ L^(α−1)/n and L^(α−1), bounded
  normalised ε, gain retention 1):** bias-corrected Adam's step-s response is bounded by an explicit C_s for any
  gradient history, so after t steps every own update is O(1/L); an exact decomposition of the step-2 propagated change on the executed history
  into reused-forward, backward-correction, Adam-increment and fresh-Gaussian-innovation parts, with the innovation's
  conditional covariance an explicit activation-history Schur complement (checked to 0.3%); and, CONDITIONAL on the
  missing bounds below (M bounding the non-innovation parts' sum, ν the per-layer innovation floor), κ_P ≤
  (2 + 2M²/(c0² ν)) L^(2α−1), with a finite-width version (probability 1 − δ) for width n ≳ t + log(L/δ).
- **Missing:** a depth-uniform lower bound ν on the fresh innovation energy (the new hidden difference outside the old
  activation span), the step-2 backward-projection bound (‖Proj ΔU‖ = O(h + c)), a temporal Gram lower bound, and a
  lower bound keeping the direct channel coherent at step 2.

## Eighth follow-up: the attention sublayer's bounds (same source, unverified)

Raw text `external/2026-10-13f:staged/results/attention_a1_bounds.txt` (condensed transcription).

- **Source claims, fixed head count (deterministic, given operator-norm bounds on W_q, W_k, W_v, W_o, a gain bound G
  and RMS ε_R > 0; constants depend on H, G, ε_R and those bounds):** the four bounds of the depth recursion (forward F,
  own changes U0 / U1, propagated Lipschitz Λ) for causal pre-norm attention, independent of n, L and T, globally in the input
  (RMSNorm with ε_R > 0 is globally Lipschitz; softmax is globally 1-Lipschitz from ∞-norm to 1-norm), in a
  prefix-maximum norm (a bound in the query position's own movement is false). Bias-corrected Adam's history-free
  update bound and the quintic's invariant interval [0, 1.21] keep the operator-norm envelopes for any fixed number of
  steps (the initial bounds hold on a Gaussian event of probability ≥ 1 − 4L e^(−n/2)); the own-change telescope over
  O, V, Q, K, gains is exact.
- **Depth:** at α = 1 the recursion closes without a smallness condition. At α = ½ it needs propagated coherence at
  every partial depth and position, or the weaker input-normalised Gram bound λ_max(B) ≤ B0 (a designed example has
  κ = Θ(L) but λ_max ≤ 1/8); the one-step Gaussian-attention coherence is not proved (measured ≤ 2.04).
- **Formalised** (fixed heads, α = 1; `attention_*`, `mlp_sublayer_bounds`, `prenorm_transformer_trained_alpha_one`): the
  op inequalities, the telescope and the four bounds, plain or QK-norm; F and Λ are attained up to factors 1 and 2
  (tested). The envelopes are linked to Gaussian init and AdamW (§5's Adam half; Muon's is not).
- **Growing head count at fixed head size is different:** at Gaussian init the propagated Lipschitz constant grows at
  least like log n (one of n heads has an extreme value difference), with or without QK-norm; normalising values per
  head as well gives constants uniform in n, H, d, T and L.

## Ninth follow-up: normalised streams with learned steps (same source, unverified)

Raw text `external/2026-10-13h:staged/results/p2_normalized_stream.txt` (condensed transcription). Setting: nGPT-style
h_{l+1} = Norm(h_l + c a_l ⊙ (Norm(F_l(h_l)) − h_l)), c = L^−α, a_l a learned per-coordinate step.

- **Source claims:** depth-independent a_l(0) is compatible with stable, nonzero stream learning at α = ½. Three
  requirements are distinct: bounded activations (easy under normalisation, even at depth-independent rates); a
  non-saturating response to the base lr (η_a ~ L^(α−1), η_W ~ L^(α−1)/n, matched ε ~ L^−α/n); order-one own-block
  change at fixed input, which needs effective exponent 1 (a_l(0) ~ L^−½ at imposed α = ½).
- The normalisation cancels the first-order −s·h drift (N((1−s)h + su) = N(h + s/(1−s)·u)) but leaves a coherent
  second-order curvature term, which matters at α = ½. Direct sources stay coherent (κ ~ L), as for pre-norm.
- The source claims a proof for structured skew-orthogonal linear blocks under actual Adam at α ∈ {½, 1} (with
  a_l(0) ~ 1): the one-step stream movement lies between depth-independent multiples of the base lr λ, and the second
  step stays bounded. Ordinary MLP stacks are conditional on a pathwise transport bound. A saturating bound
  (‖Δh‖ ≤ 2) must not be read as infeasibility.
- **Checked here (2026-10-14), exponent level.** Init overlap A^L = exp(−Ls²/2 + O(Ls³)) (a0 = 1: 0.597 at L = 4096
  vs e^−½ = 0.607); (2) has an O(s³) remainder (n = 4096); C2, d* and the λ bound reproduce. With δ_F ~ nη_W per block
  and a coherent own channel, a bounded, lr-linear stream response needs Lc(a0 nη_W + η_a) = Θ(1): the α = ½ rates;
  matched ε is the gradient size c/n of both groups; a0 ~ L^−½ gives Θ(1) own change. Imposed α = 1 reproduces the
  α = 1 column. **Structured numerical check (2026-10-23):**
  `experiments/normalized_stream_depth.py --structured` hand-codes the first Adam direction g/(|g|+ε) with the source's
  rates (λ k_L/n, λ k_L, ε = e c/n; same exponents as the engine's α = ½ / α = 1 rules) on skew-orthogonal blocks
  through the shipped `torch_ops.normalized_residual` (float64; L ∈ {4,16,64}, n ∈ {16,64}, both α, seed 0, λ = 0.01):
  max ratios 0.1930 to (11), 0.001897 to (12). Evidence, not a proof. Lean parked 2026-10-23 after three rounds;
  missing: the parameter-to-block estimate (16): for W = R + ΔW, a = a0 + Δa with ‖ΔW‖_op ≤ λ k_L, ‖Δa‖_∞ ≤ λ k_L,
  ‖Φ(h) − Q h‖ ≤ C c k_L λ uniformly on the unit sphere. The MLP transport bound is unchecked (an engine assumption).
- **Shipped path** (`experiments/normalized_stream_depth.py`, MLP stack, n = 64 / 128, L = 16 / 64 / 256, three
  seeds): the α = ½ rules give own-change slopes −0.49 / −0.50 and depth-stable movement. At base lr 0.5 the
  preregistered lr-linearity (halving ratio ≥ 1.8) failed in every arm (α = ½: 1.37–1.56, α = 1: 1.56–1.60; movement
  ≈ 0.8 on the unit sphere); post hoc at base lr 0.05 (preregistered before that run): α = ½ 1.94–1.98 at every L,
  depth-independent rates 1.72 → 1.32 at L = 16 → 256 with movement 0.50 → 0.92 (saturation). α = ½ movement
  L = 256 / L = 16: 0.95 / 0.84 at base lr 0.5, 0.74 / 0.70 at 0.05 (inside [0.67, 1.5], but drifting down).


### Alpha-half movement drift: finite-depth test (2026-10-22)

For init, let `s=L^-1/2`, `rho²=(1-s)²+s²`, `A=(1-s)/rho`, and `B=s/rho`.  In the width-first law a coordinate obeys
`H_{l+1}=A H_l+B Z_l`, where the ReLU-MLP Gaussian `Z_l` is obtained by two successive Gaussian covariance maps (the
first followed by the exact ReLU kernel).  Thus the input overlap is exactly `A^L`; since
`log A=-s²/2-s³+O(s⁴)`, it is `exp(-1/2-L^-1/2+O(L^-1))`.  The trained recursion is not a covariance recursion: a
matrix-gradient coordinate is a product of its input and cotangent coordinates, and Adam applies `g/(|g|+epsilon)`
before the updated matrix is reused, so the weight, input, and cotangent law is non-Gaussian (in engine units
`epsilon=BASE_EPS L^-1/2/n`). The shipped TP calculator (`LimitModel`) is the width-first executor for this law; the
first-order closed form of `m(L)` is in "Closed form of the drift" below.

Measured first-step movement of the final stream at base lr 0.05 (128 seeds, indices 0..127, mean±sd; the standard
error is sd/√128; seeds 0..4 reproduce the earlier five-seed table exactly; `drift_measurement`, per-seed samples in
gitignored `results/drift/n{n}_L{L}.json` of the measurement worktree, written by `--out`):

| n | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | .1646±.027 | .1509±.023 | .1461±.021 | .1349±.018 | .1301±.017 | .1272±.013 | .1237±.013 |
| 128 | .1629±.018 | .1511±.014 | .1403±.013 | .1342±.012 | .1297±.011 | .1251±.010 | .1253±.011 |
| 256 | .1630±.013 | .1497±.009 | .1399±.009 | .1331±.007 | .1283±.007 | .1254±.008 | — |

(Base lr 0.5, five seeds, n=64: .807 .805 .804 .794 .759 .819 .774 at L=16..1024, saturated and flat; the n=512 five-seed
row, .143 / .130 at L=64 / 256, is not part of the new analysis.)

Calibration (`verdict_calibration`, fixed before the new data, 150 synthetic trials per cell): data drawn from `m∞+C/√L`
or from `a L^b` fitted to the five-seed means, with the table's depths and per-depth sd. Wrong verdicts are 0-5% at
every seed count (at most 5% of 150 trials; 0 of 150 finite verdicts under the power null at 128 seeds), conditional
on the truth being one of the two registered laws. A third law `m∞+C/L` (fitted to the n=128 means at L ≤ 512; n=128
sds, L = 16..1024, 128 seeds, 150 trials) is called finite in 35 of 150 (23%) and inconclusive otherwise, never power:
a 1/L truth is mislabelled finite about a quarter of the time. The calibration takes the width criterion as met, so
the correct-firing rates are upper bounds. Correct firing at 5 / 16 / 32 / 64 / 128
seeds, finite null: n=64 1/3/9/41/45%, n=128 1/1/18/52/61%, n=256 3/8/38/54/81%; power null: 0/0/1/8/50%,
1/1/17/47/69%, 3/17/47/65/86%. The five-seed analysis could not have fired (1-3%), so its "inconclusive" was
uninformative; 128 seeds was the preregistered choice. The sd inputs were themselves five-seed estimates (the 128-seed
sds are 0.007 to 0.027, comparable).

Reproduce: `verdict_calibration(depths, means, sds, seeds, trials=150, resamples=1000, seed=0)` with the five-seed
table's depths (L=16..1024; 16..512 at n=256), means and sds and `seeds` in 5, 16, 32, 64, 128. Third law: the same
call at the n=128 depths, means and sds of the 128-seed table, `seeds=128`, `laws={"1/L": inverse_depth_law(depths,
means)}`.

Preregistered analysis (`--analyse`, unchanged; 2000 seed bootstraps; the fits use all depths but the largest, `finite`
and `power` are absolute errors of `m∞+C/√L` and `a L^b` at the held-out largest depth, `boot` the fraction of
bootstraps in which that fit has at most half the other's error):

| n | held-out L | finite | power | finite boot | power boot | m∞ | exponent | verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 64 | 1024 | .00153 | .00556 | 0.692 | 0.014 | .1195 | -.075 | inconclusive |
| 128 | 1024 | .00180 | .00866 | 1.000 | 0.000 | .1178 | -.075 | finite-depth correction |
| 256 | 512 | .00041 | .00637 | 0.998 | 0.000 | .1168 | -.086 | finite-depth correction |

The width criterion holds: the 256/16 ratios are .790, .796, .787 (span .009 < 0.1), and the movement changes by at most
.006 (L=64) and .002 (L=256) from n=64 to n=256. So the depth trend is not a width effect (an O(1/n) offset of 1-2% at n = 128 exists, below), and on the two series where
the rule has power the registered verdict is a finite-depth correction with limit about 0.117 to 0.118, not a power
law. n=64 is inconclusive (0.692), as expected at a 45% calibrated firing rate. "Finite-depth correction" is the
registered comparison of these two laws only: the 1/√L coefficient is fitted here (the closed form below derives it
heuristically), and the measured L=1024 values (.124, .125) sit 1 to 2 standard errors above the fitted limit's
prediction, so laws between the two (for example `m∞+C/L`) are not excluded. Base lr 0.5 is saturated near 0.8 and flat
in L (lr-linearity failure of 2026-10-14), so it is not evidence about a small-rate law.

`Trace.movement_rms` exposes the general RMS change observable and the TP path accepts an explicit loss cotangent
(`width_limit_movement(depth, base_lr)`; the rate is a required argument and `compare_width_limit` takes it from the
measured record). TP, base lr 0.05, virtual width 128, Adam sample 512, calculator seeds 0..N−1 (mean±sd, SE = sd/√N; z
against the 128-seed n=128 measurement with both SEs, and against the closed form λ·slope and λ·slope·r0 with the TP SE;
per-seed JSON in gitignored `results/tpmem/sweep/` of the tpmem worktree; base lr 0.5: earlier three to ten seeds):

| L | N | TP, base lr 0.05 | SE | measured n=128 | z | λ·slope / ×r0 | z / z | TP, base lr 0.5 | measured 0.5, n=64 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 32 | .1652±.026 | .0045 | .1629 | +0.5 | .1679 / .1609 | −0.6 / +1.0 | 0.8755±0.047 | 0.807 |
| 32 | 32 | .1499±.023 | .0041 | .1511 | −0.3 | .1529 / .1472 | −0.7 / +0.7 | 0.7913±0.052 | 0.805 |
| 64 | 32 | .1409±.016 | .0029 | .1403 | +0.2 | .1426 / .1382 | −0.6 / +1.0 | 0.8021±0.010 | 0.804 |
| 128 | 20 | .1325±.014 | .0032 | .1342 | −0.5 | .1357 / .1318 | −1.0 / +0.2 | 0.807±0.084 | 0.794 |
| 256 | 20 | .1297±.015 | .0034 | .1297 | +0.0 | .1310 / .1278 | −0.4 / +0.6 | 0.797±0.055 | 0.759 |
| 512 | 16 | .1229±.016 | .0039 | .1251 | −0.6 | .1279 / .1245 | −1.3 / −0.4 | — | 0.819 |
| 1024 | 16 | .1266±.014 | .0034 | .1253 | +0.4 | .1257 / .1226 | +0.3 / +1.2 | — | 0.774 |

TP agrees with the measurements at every depth (|z| ≤ 0.6; the SE is from 16 to 32 seeds, so the z are t-like) and
with the closed form within 1.3 SE. The z are not independent: calculator seeds 0..N−1 are shared across depths
(per-seed correlation +.6 between L = 256 and 512), and Σz² = 1.0 on 7 dof is under-dispersed (p ≈ .005 for
independent z), so it is no extra confirmation. The earlier deficits were seed noise
of a calculator whose per-seed sd (.014 to .026) was underestimated by three seeds: seeds 0..2 reproduce the old L=512
value (.108) exactly, and with 16 seeds the L=512 deficit is −0.6 SE. TP cannot separate λ·slope from λ·slope·r0 (their
gap, .003 to .007, is one to two TP SEs). Virtual width at L=1024, paired by seed (0..15): virtual 64 gives .1247±.018,
virtual 128 .1266±.014, paired difference −.002±.006 (the seeds' draws differ with the width, correlation −.18, so the
pairing removes no variance); at L=256 (five seeds) virtual 64 / 96 / 128 gave 0.144 / 0.129 / 0.125, within
noise; the Adam sample has no effect beyond the virtual width (L=64, sample 256 and 512 identical). That the depth
trend is not a width effect rests on the measured n-independence above, not on TP; the O(1/n) offset at n = 128 is
measured in "Closed form of the drift". Cost: every series term holds a parity and a set of Gaussian-family
dependencies with O(L) entries, so the trace's bookkeeping is O(L²). As dicts and frozensets it dominated (peak RSS 0.98
/ 2.06 GB at L = 128 / 256, virtual 128, one seed per process); as bit masks (`provenance.Parity`,
`tp.series.Families`; bit-identical runs) the O(L²) has a bit-per-entry constant and memory is near-linear up to
L = 1024: peak RSS (`ru_maxrss` of the sweep process, all seeds of one depth, imports included) 1.1 / 1.2 / 2.0 / 3.75 GB
at L = 128 / 256 / 512 / 1024 (virtual 64 at 1024: 1.4 GB), about 50 s CPU per seed at L=1024.

### Closed form of the drift (2026-10-25, this repo's own derivation)

This section is the repo's own derivation, not part of the external transcription.

Verdict: the drift is a finite-depth correction to a positive limit that does not depend on depth, so the α = ½ rules
miss no exponent or log. The verdict rests on:
- a heuristic width-first Z-dot calculation (sign and the ReLU mask are not pseudo-Lipschitz);
- first order in the base lr λ (the |λ| and λ² corrections are below), for the batch-1, single-token first step;
- numerical agreement on the shipped path at L ≤ 64, and with the drift table at L ≤ 1024 within +2.6% (the O(1/n) offset below).

The lr non-linearity m = |λ|·slope·(1 + k(L)|λ| + j(L)λ² + O(|λ|³)): k is derived ("lr non-linearity" below); j
comes from the same heuristic law, j_flip by the recursion and j_x evaluated numerically, with no closed form ("The
O(λ²) term j").

`m(L)/λ = 2.4111 + 3.1767 L^-1/2 + 2.90 L^-1 + O(L^-3/2)`.

**Exact at finite n.** `BASE_EPS = 1e-12` makes the first `EngineOptimizer` step `−lr·sign(g)`; the shipped step
matches it to 1e-13, with 0 where g = 0. So an ε crossover cannot be the cause. With batch 1, every matrix gradient
is rank one: `sign(δ xᵀ) = sign δ · sign xᵀ`, so `ΔW x' = −η⟨sign x, x'⟩ sign δ`. The Adam map of the
input × cotangent product therefore factors, and no 2-D product law is needed:
- `ΔW_b r = −λs(2π)^-½ sign G_{l+1}`;
- `ΔW_a h = −λs√(2/π)·1[U>0] sign Q`.

**Width-first (heuristic).** This uses the Z-dot calculus. `sign` and the ReLU mask are not pseudo-Lipschitz, so the
TP master theorems in `docs/papers/tp3.md` do not cover the step. At init:
- `H_{l+1} = A H_l + B Z_l` and `G_l = A G_{l+1} + B X_l`, all standard Gaussians.
- Forward and backward are independent. The backward Z-dot terms vanish at init, so GIA holds here.

To first order:
`δH_{l+1} = A δH_l + B(N_l + γ_l G_{l+1} − λs π^-½ S_l) − (λs²/ρ)|Z_l − H_l| S_l`,
with:
- `S_l = sign G_{l+1}`;
- `N_l` fresh Gaussian noise with variance `E δH_l² + 2γ_l² + (2/π − 4/π²)λ²s²`;
- `γ_l = c_l − √2λs/π`.

The two Z-dot terms are leading order, and dropping them lowers m(4) by 57%:
- `W_b` acting on `1[U>0] sign Q` gives `−√2λs/π·G_{l+1}` (Stein).
- `W_a` acting on `δh_l` gives `√2 c_l·1[U>0] Q̄`, with `c_l = E[δH_l X_l] = −4√2λs³l/(πρ²)`. This is exact within the
  first-order recursion, because `A² + B² = 1`.

The non-Gaussian pieces enter the second moment only through `(2/π)arcsin` for sign–sign pairs, `E|X||Y|`, and Stein.
`movement_slope_recursion` evaluates the result exactly in O(L²).
The slope recursion, the kink and the width-limit evaluators live in `experiments/normalized_stream_drift_theory.py`;
the by-hand sign step and its Monte-Carlo estimators in `experiments/normalized_stream_sign_step.py`.

**Depth limit.** Write `K(u,w) = (2/π²)(1+4u)(1+4w)r + (√2/π)(2+4u+4w)κr + (5/π + 2E|X||Y|_{r/2})(2/π)arcsin r`, with
`r = e^{−|u−w|/2}` and `κ = 3√2/π`. The coherent part is `coh(t) = ∫∫_{[0,t]²} e^{−(2t−u−w)/2} K`. The fresh-noise
part f obeys `f' = coh`, so `m∞²/λ² = coh(1) + ∫₀¹ coh` (`movement_slope_depth_limit`). The two coefficients come
from different routes:
- **L^-1/2 coefficient (3.1767):** the s-derivative of the continuum with the O(s) coefficient corrections.
- **1/L coefficient (2.90):** a fit to the recursion at L = 1024–8192.

The recursion's fitted L^-1/2 coefficient (L = 1024–4096) is 3.17662, against 3.17665 from the continuum; the test
asserts agreement to 2e-4. Every L^-1/2 term comes from the normalisation `ρ = |(1−s)h + sb| = 1 − s + O(s²)`. The
shares below are the s-derivatives of `movement_slope_depth_limit` with one correction switched on
(`corrections=("amplitude",)` and so on); they sum to C:

| source of the L^-1/2 term | contribution |
|---|---|
| per-layer amplitudes `B = s/ρ` and `s²/ρ` (`amplitude`) | +2.411 |
| Z-dot accumulation `∝ ρ^-2` (`zdot`) | +1.514 |
| fresh-noise weight `B²` (`fresh`) | +0.593 |
| init overlap `A^L = e^{−½−s}` (`overlap`) | −1.311 |
| correlation of `\|Z−H\|` (`abs_correlation`) | −0.031 |

C/m∞ = 1.32 is large, which is why L = 16 sits 33% above the limit. The second-order terms enter only
through the lr non-linearity: its |λ| (ReLU kink) part is derived below, its O(λ²) part up to a measured remainder. The non-linearity r0(L) = m(0.05)/(100 m(0.0005))
(`paired_movements`, `ratio_of_means`) is measured at width n = 128 on 128 seeds, the same models at all three
rates (ratio of means, delta-method SE from the paired residuals). q = m(λ)/(λ·slope) compares the shipped path with `movement_slope_recursion`:

| L | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|
| r0 | .9581±.0021 | .9629±.0019 | .9689±.0015 | .9710±.0015 | .9755±.0014 | .9734±.0014 | .9755±.0012 |
| m(.05)/(10 m(.005)) | .9605 | .9658 | .9715 | .9735 | .9766 | .9758 | .9764 |
| q(.0005) − 1 (%) | +1.2±1.1 | +2.6±0.9 | +1.5±0.8 | +1.9±0.8 | +1.5±0.7 | +0.5±0.7 | +2.2±0.8 |

- r0 rises with depth and is flat within SE for L ≥ 256 (.9748 mean of the three).
- Width (n = 256, 64 seeds): r0 = .9590±.0022 at L = 16 and .9742±.0013 at L = 256, against .9581±.0021 and
  .9755±.0014 at n = 128, so r0 is width-independent within SE.
- Null at L=64, n = 128 (m(.05) / m(.005), 128 seeds): the paired SE is .0014; the same seeds treated as independent
  samples give .011, 8× larger, so the pairing matters. Ratio of means from independent seed sets (m(.05) seeds
  0..127, m(.005) seeds 128..255): .962±.012, consistent with the paired .972.
- The q row is the closed form against the shipped path at λ = 0.0005: all seven q − 1 are positive, mean +1.6%,
  about 5σ pooled (depths are independent models), at n = 128. Width dependence of q − 1 at λ = 0.0005 (SE from the seed
  sd, seeds 0..N−1, N in brackets; fit `inverse_width_fit`):

| L | n | 128 | 256 | 512 | 1024 | fit a + b/n |
|---|---|---|---|---|---|---|
| 16 | q − 1 (%) | +1.70±0.38 (1000) | +1.55±0.36 (500) | +0.28±0.35 (256) | +0.93±0.39 (128) | a = +0.48±0.32%, χ² 4.2/2 (p .12) |
| 64 | q − 1 (%) | +2.17±0.43 (512) | +0.72±0.40 (256) | +0.08±0.42 (128) | +0.64±0.42 (64) | a = −0.08±0.36%, χ² 2.5/2 (p .29) |

  No constant offset detected: pooled a = +0.2±0.24% (below +0.7% at 95%), 1σ ±0.3 to 0.5% per depth, and a moves by up
  to 0.6% when an end width is dropped. A constant fit is worse (χ² 9.6 and 13.3 on 3 dof, p .02 and .004), with
  b/n at n = 128 of +1.3% and +2.1%. So the closed form is consistent with being the width limit and the n = 128 offset
  with O(1/n) finite width; a small constant (below 1%) is not excluded. The earlier n = 256 to 2048 check (L ≤ 64,
  within 2.5 SE, 3 to 8 seeds per cell) is too coarse to bear on this. b is decomposed below, not fully derived.
  Reproduce: `paired_movements(n, L, range(N), (0.0005,))[0]`, q = mean / (0.0005 · `movement_slope_recursion(L)[-1]`),
  then `inverse_width_fit`; raw per-seed arrays in the gitignored `results/width/` (n, L) and `results/lr/`
  (rates 0.05, 0.005, 0.0005, n = 128, 256) of the lrnl worktree.

**Finite-width offset b (decomposed, not derived, 2026-10-28).** To O(1/n), q − 1 = (μ − v)/(2n) with
μ = n(E m²/m∞² − 1) and v = n·Var m/(E m)² (Jensen). `linear_movement` computes the lr → 0 movement of a `build_case`
model by hand (forward, gradient signs, tangent of the sign step; equal to `movement_profile` at lr = 1e-7 to 1e-6
relative, tested) and can replace finite-n quantities by their width limits, in the tangent and/or the gradient:
"branch" (branch RMS and projection), "stream" (stream RMS and projection), and "overlaps" (⟨sign h, h⟩/n, mean relu).
n = 128, `build_case` seeds 0..3999 (L = 16) and 0..1999 (L = 64), in units of 1/n; a group's entry is the drop of
E m²/m∞² when it alone is replaced:

| L | b | μ | v/2 | branch | stream | overlaps | all three | μ with all replaced |
|---|---|---|---|---|---|---|---|---|
| 16 | 1.74±0.24 | 5.3±0.5 | 0.86 | 5.6±0.3 | 2.6±0.3 | −0.73±0.04 | 6.6±0.4 | −1.3±0.3 |
| 64 | 2.02±0.27 | 5.2±0.6 | 0.55 | 4.3±0.2 | 2.0±0.4 | −0.75±0.03 | 5.1±0.4 | +0.1±0.3 |

- b agrees with the shipped table's fits (1.70±0.72, 2.66±0.81).
- The finite-n fluctuations of the two RMS normalisations carry about all of μ; Jensen (v/2) and the overlaps are
  smaller and negative. The groups may not add (5.6 + 2.6 − 0.7 = 7.5 against 6.6 together at L = 16, about 2 SE), so the
  split is only indicative.
- Reproduce: `linear_movements(128, L, range(N), cases)` with the cases `{}`, `{"replace": ("branch_rms",
  "branch_projection")}`, `{"replace": ("stream_rms", "stream_projection")}`, `{"replace": ("overlaps",)}`,
  `{"replace": REPLACEMENTS}`.

**RMS terms of b (delta method, 2026-10-29; heuristic Z-dot, batch 1).** `finite_width_offsets` derives the drops of
the three RMS replacements to leading order in 1/n, with `_first_step_variances` scaled per layer (`scales`: the
tangent's branch and stream amplitudes and step term, the gradient's branch amplitude G_l ∝ A G_{l+1} + α B X_l):
- Branch: 1/(√2 RMS b) = (XY)^{−1/2}, X = 2|relu a|²/n = 2χ²_K/n (K ~ Bin(n, ½)), Y = χ²_n/n: mean 1 + 21/(8n),
  variance 7/(4n). It is the same variable in the tangent and the gradient (cross term), and through the mask it
  covaries with the layer's other mask-weighted averages: Cov(X, E_n[M f]/E[M f]) = 1/n for f free of U, 3/n for the
  mean relu, i.e. −1/4, −1/2, −3/2, −1/4 (over n) with the log amplitudes of the fresh noise, the G coefficient, the
  W_b sign step and the gradient's |M Q|.
- Stream: ρ/RMS v = (1 + 2s(1−s)cos(h, u)/ρ²)^{−1/2}, E cos² = 1/n, covarying with the step term's RMS √(1 − cos).
  In the gradient the stream RMS rescales every lower gradient, so its replacement changes no sign (exact; tested).

Measured drops (n units, n = 128; L = 4: `init_parameters` seeds 0..3999; L = 16: `build_case` seeds 0..3999) against the prediction at leading order / with the branch factor's moments
exact at n = 128 (`finite_width_offsets(L, 128)`; the covariances stay leading order):

| L | μ | branch, tangent | branch, gradient | stream, tangent |
|---|---|---|---|---|
| 4 | 7.3±0.7 | 9.89±.46 / 8.78 / 9.44 | 1.70±.08 / 1.45 / 1.59 | 3.66±.31 / 3.11 / 3.11 |
| 16 | 5.3±0.5 | 9.63±.23 / 9.01 / 9.67 | 2.60±.06 / 2.13 / 2.36 | 3.54±.31 / 3.46 / 3.46 |

- Tangent terms agree within 1.8 SE with the n = 128 moments (L = 16: −0.2, +0.2 SE).
- The gradient term misses an O(1/n) piece in its active-unit factor (2026-10-29; L = 16, `init_parameters` seeds
  0..N−1). `control_variate_drop` uses each layer's X^{−1/2}, X^{−1}, Y^{−1/2}, Y^{−1} about their exact means at n
  as control variates (SE 1.4–5.6× smaller). Drop / prediction (`finite_width_offsets(16, n, factor=...)`):

| n, N | gradient | gradient, X | gradient, Y | tangent | tangent, X | tangent, Y |
|---|---|---|---|---|---|---|
| 128, 4000 | 2.60±.05 / 2.36 | 1.82±.04 / 1.57 | .78±.03 / .80 | 9.58±.08 / 9.67 | 6.33±.07 / 6.29 | 3.50±.05 / 3.48 |
| 512, 3000 | 2.42±.05 / 2.19 | — | — | 9.19±.08 / 9.17 | — | — |

  The gradient gap, .24±.05 and .23±.05 in n units, does not shrink with n, so it is not a higher order in 1/n; it
  sits in X (the active units: K and relu a), not in W_b's χ² Y, and the earlier candidates (W_a^T's χ², the backward
  projection) are independent of X at O(1/n). Everything else agrees within 1.1 SE. One mask-level candidate (the
  |MQ| normalisation of W_a's Z-dot term changing its covariance with the branch factor) was tested and is rejected
  because it would shift the tangent too. Open: +0.24±0.035 (n units) in the gradient term, about 10% of it and 4%
  of μ.
- Reproduce: `samples = branch_rms_samples(n, 16, range(N), cases)` with cases `{"replace": (name,), "where":
  (place,)}` for name in "branch_rms", "branch_rms_relu", "branch_rms_wb" (n = 512: "branch_rms" only) and place in
  "gradient", "tangent"; then `control_variate_drop(samples, case, n, 16)` for each case row (1, 2, ...).
- The other replacements at L = 16 (same seeds): projections in the tangent −2.43±.06, in the gradient +3.81±.08.

Not derived: the projections, the overlaps, the missing gradient-side term and the next order, so b as a whole is
still not derived. Tests: `test_finite_width_offsets_match_the_tangent_rms_replacements` (L = 4, 2000 seeds),
`test_branch_factor_moments_match_the_network_and_split_additively`, `test_control_variate_drop_removes_the_branch_factor_noise`.
Raw arrays: the gitignored `results/kink/switch*` of the measurement worktree; the control-variate samples in
`results/r4drift/cv_n*` of the r4drift worktree.

**lr non-linearity (derived 2026-10-28; same heuristic Z-dot framework, batch 1).**
- Symmetry: flipping W_out flips every gradient, so the sign step maps λ to −λ; W_out's law is symmetric, so E m²
  (any n) and the width-limit m² are even in λ. Every analytic second-order term (curvature of the stream and branch
  norms, Δa·Δu, ΔW acting on δh, the shifts of ⟨sign h, h'⟩ and mean relu) is even in the update and uncorrelated with
  the odd first-order movement, so it enters m² only at λ⁴. The λ³ term of m² is therefore non-analytic, |λ|³: the
  leading non-linearity of m is O(|λ|) and comes from ReLU mask flips alone (the sign is taken at init).
- Mechanism: an active unit's pre-activation moves by λD, D = N + √2 c Q − s√(2/π) sign Q, an inactive one's by λN,
  with N ~ N(0, m_l²/λ²) the W_a image of the stream movement so far. Units crossing zero (probability O(|λ|)) lower the
  Stein coefficient E[relu(U')Q] of b' on G_{l+1} (smooth part −c E|D|/(2√π), jump at Q = 0
  (E relu(e+N)² − E relu(−e+N)²)/(4π), e = s√(2/π), per λ|λ|) and change the fresh-noise variance by
  2φ(0)(E|N|³/6 − E|D|³/3)|λ|³ in u-space (`_kink_terms`). The flips are driven by N, the accumulated movement, not by
  the layer's own O(s) step, so k stays O(1) at every depth.
- `movement_kink_coefficient` adds these to the recursion; its variance is quadratic in the added terms, so a central
  difference gives k exactly, O(L²). Depth limit (`movement_kink_depth_limit`): the G source shifts by
  (√2/π²)(m(t)(1+4t) + ∫₀ᵗ m(u)(1+4u)du) and the fresh-noise rate by −(2/(3π))m(t)³ (m the first-order profile):
  k∞ = −0.3238 (Z-dot −0.2658, noise −0.0580); the recursion extrapolated over L = 1024–16384 gives −0.32377.
- Tests: the kink terms equal exact layer integrals as λ → 0 (including N ≠ 0, c ≠ 0); an independent exact-in-λ
  width-limit computation at L = 1, where N = 0 and c = 0, gives the same k; the recursion's large-L values reach the
  continuum limit; the whole recursion with N ≠ 0 (L = 2–4) against finite-width Monte Carlo is below.

Shipped path, n = 128, seeds 0..127 (0..63 at L = 1024), rates 0.0005, 0.005, 0.01, 0.02, 0.05 on the same models.
`kink_fit` fits y = (r − 1)/Δλ = k + j(λ + λ₀) by GLS on the seed-bootstrap covariance of the four y (1000
resamples), and the j-free constant k over λ ≤ 0.01; r0 theory = (1 + .05k + .0025j)/(1 + .0005k), j = 0 or derived,
or to all orders in λ (evaluator, below; at L = 512, 1024 subject to its ~1% particle bias in k, about 2e-4 in r0):

| L | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|
| k theory | −0.624 | −0.522 | −0.455 | −0.412 | −0.384 | −0.365 | −0.352 |
| k (GLS, with j) | −0.61±0.08 | — | −0.44±0.05 | — | −0.37±0.06 | — | −0.37±0.07 |
| k (λ ≤ 0.01) | −0.57±0.08 | — | −0.50±0.06 | — | −0.40±0.05 | — | −0.45±0.07 |
| j | −4.7±1.1 | — | −3.8±0.8 | — | −2.5±0.8 | — | −2.2±1.1 |
| r0 theory, k only | .9691 | .9741 | .9775 | .9796 | .9810 | .9819 | .9826 |
| r0 z, k only | −5.2 | −5.9 | −5.7 | −5.7 | −3.9 | −6.1 | −5.9 |
| r0 theory, k and j | .9586 | .9654 | .9698 | .9726 | .9744 | .9756 | .9764 |
| r0 z, k and j | −0.2 | −1.3 | −0.6 | −1.1 | +0.8 | −1.6 | −0.7 |
| r0 width limit, all orders in λ (evaluator) | .9599 | .9662 | .9706 | .9731 | .9751 | .9763 | .9770 |
| r0 z, evaluator | −0.8 | −1.7 | −1.1 | −1.4 | +0.3 | −2.1 | −1.2 |

- The GLS k is consistent with the theory at every measured depth (z = +0.2, +0.3, +0.3, −0.3; λ ≤ 0.01: +0.8, −0.7,
  −0.3, −1.4). The GLS z are under-dispersed (Σz² ≈ 0.3 on 4 dof, p ≈ .01), but not because the SE is conservative: on
  regenerated L = 16 and 64 data (same seeds; k reproduced exactly), 400 null fits each from seed-resampled and from
  Gaussian data with the measured covariance give sd(z) 1.02–1.10 and 95% coverage 92–96% for k, j and the λ ≤ 0.01 k,
  and the two depths' k correlate at −.19 under a joint seed bootstrap. The small Σz² is consistent with chance. k = 0
  is rejected (χ² 203 on 4 dof); a depth-constant k (−0.43) is only weakly disfavoured (χ² 8.0 on 3 dof, p = 0.045), so
  the depth dependence of k is not itself established.
- r0 at λ = 0.05 is 4 to 6 SE below the k-only value; with the derived j ("The O(λ²) term j" below, j_x evaluated
  from the law) every depth is within 1.6 SE (Σz² 6.9 on 7 dof). j_flip and j_x nearly cancel at every L ≥ 16, so this
  mostly confirms k and the chord term (chord alone: Σz² 7.7). The evaluator adds the O(|λ|³) and higher terms, +.0005
  to +.0013 in r0. Against it the n = 128 values sit low: 6 of 7 z negative, Σz = −8.1, weighted mean offset
  −.0017±.0006 (SE as if the depths were independent; they share seed indices). Unexplained; an untested candidate is
  the O(1/n) shift of k at n = 128 (about .0025 in r0 if as at L = 4, n = 256); the n = 256 values (L = 16, 256) sit
  −0.4 and −0.7 SE low. The
  fitted j agree with the derived ones (−4.20, −3.06, −2.64, −2.47) within 0.9 SE, though a fit linear in λ is biased
  by y's λ² term (+1.4 in j at L = 2, below). The r0 rows and the λ = 0.05 point use the same seeds and models.
- Reproduce the evaluator row: r0 = √(m²[2]/m²[1])/100 with m² = `width_limit_sign_step(L, [0, .0005, .05], 100_000,
  seed)`, seeds 0..N−1, N = 8, 6, 4, 3, 3, 2, 2 at L = 16..1024.
- Reproduce: `kink_fit(paired_movements(128, L, range(N), rates), rates)` with N = 128 (64 at L = 1024); raw arrays in
  the gitignored `results/lr2/` of the drift2 worktree.

**Independent check of k with N ≠ 0 (2026-10-29).** `sign_step_movements` takes the exact first sign step of an
n-wide model at any lr of either sign (equal to `movement_profile` to 1e-11 here, tested to 1e-10; a negative lr is
the step with W_out flipped, so E m² is unchanged) and shares no code with the recursion. On `init_parameters` models
`kink_samples` and `symmetric_kink_fit` fit y = (E[m²(λ) + m²(−λ)]/(2 E m0²) − 1)/(2λ) = k + (k²/2 + j)λ + O(λ²) as a
quadratic over λ = .0025, .005, .01, .02, .04 (GLS, seed bootstrap; the ±λ average cancels the odd terms; m0 from
`linear_movement`). Seed batches of 400 have sd .042, .054, .068 against mean bootstrap SE .041, .054, .059 at
L = 2, 3, 4 (13% low at L = 4). The λ² term of y is needed: a linear fit moves k by −0.02 and j by +1.4 at L = 2.

| L | 2 | 3 | 4 |
|---|---|---|---|
| k recursion | −.413 | −.662 | −.763 |
| n = 256, 4000 seeds | −.405±.013 (z +0.6) | −.656±.017 (+0.4) | −.817±.020 (−2.7; SE 13% up: −2.4) |
| n = 512, 2000 seeds | −.409±.012 (+0.3) | — | −.764±.018 (−0.0) |
| n = 1024, 1000 seeds | — | — | −.781±.017 (−1.1) |

The n = 256 deviation at L = 4 is not seen at n = 512 or 1024 (a 2.7 SE fluctuation or an O(1/n) shift ≈ −0.05).

Dropping the noise or the Stein kink term moves k to −.205 / −.207 (L = 2), −.367 / −.295 (L = 3), −.458 / −.306
(L = 4), at least 15 SE from the measurements. Test: `test_kink_coefficient_matches_a_finite_width_monte_carlo` (n = 256, 400 to 600 seeds).
Reproduce: `symmetric_kink_fit(kink_samples(n, L, range(N), lrs), lrs)`; per-seed arrays in the gitignored
`results/kink/` of the measurement worktree.

**The O(λ²) term j (2026-10-29; heuristic Z-dot, batch 1).** j = −(3/8)·slope² + j_flip + j_x:
- Chord: h_L' = Norm(v_L'), so m² = 2 − 2/√(1 + x²) exactly, with x the tangent (gnomonic) displacement of the final
  normalisation; m = x(1 − 3x²/8 + …) gives −(3/8)slope² for x linear in λ.
- j_flip (`movement_flip_curvature`): the flips' λ² terms, (P − k²)/2 with P the λ² coefficient of the recursion
  when each layer's kink shifts are evaluated at its own kinked input moments (kink × kink and kink on kink) and the
  active units' flips raise the W_b step's mean relu by λ² E D²/4 (relative: φ(0)w²/2 per active unit with w < 0, even
  in λ; missed in the |λ| analysis because it is not |λ|-odd). Odd-in-λ cross terms vanish by the W_out symmetry.
- j_x: the λ² coefficient of x without flips (curvature of the intermediate norms, the step × branch product, overlap
  shifts), evaluated exactly in λ below (a number from the law, no closed form for L ≥ 2; L = 1: −0.1961, test helper).

**Exact-in-λ width limit (2026-10-29).** `width_limit_sign_step` evaluates the same Z-dot law exactly in λ and shares
no modelling code with the recursion (only quadrature nodes and constants). Per coordinate every state is linear in independent Gaussians (H_0; per layer Z_l, a fresh
ξ_l and the backward pair G_{l+1} = A G_l + B Y_l, X_l = B G_l − A Y_l), with scalar coefficients and the init sign
patterns as factors. The coefficients come from four integrals per layer over (U_l, Q_l, the fresh part of W_a h_l'),
done by quadrature split where an active unit's moved mean crosses zero. The ReLU flips live only in those integrals, so
they add no sampling noise; on networks they were the noise that hid j_flip. The remaining Gaussians are sampled
(M particles, eightfold antithetic: odd moments vanish, so k = 0 exactly without flips; normalisations use the sample).
`width_limit_lr_coefficients` interpolates E m²/λ² at λ = .001–.006 (within 1e-4 of .002–.012) and returns k, j,
j_flip = j − j_free and j_x = j_free + (3/8)slope² (the sample's own slope). Errors are seed SEs over N samples:

| L | 1 | 2 | 3 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N × M | 10×1e5 | 200×4e5 | 40×4e5, 40×2e5 | 10×1.6e6 | 20×1e5 | 12×1e5 | 8×1e5 | 6×1e5 | 4×1e5 | 4×1e5, 2×4e5 | 2×1e5 | 2×1e5 |
| j_flip, recursion | .0325 | .1040 | .3294 | .5231 | .6697 | .5441 | .4233 | .3458 | .2982 | .2683 | .2491 | .2363 |
| z (evaluator) | +1.1 | +1.2 | +2.1, +0.4 | −0.3 | −0.4 | −0.6 | +0.4 | −0.1 | −0.8 | ‡ | ‡ | ‡ |
| k z (evaluator) | −0.2 | −1.2 | −2.6, +0.1 | −0.3 | +0.3 | +0.5 | −0.6 | +0.1 | +0.7 | ‡ | ‡ | ‡ |
| j_x, evaluator | −.1955±.0018 | −.1061±.0005 | −.403, −.398 (±.002) | −.616±.003 | −.685±.008 | −.515±.005 | −.407±.004 | −.355±.002 | −.341±.001 | −.335±.002 | −.334±.003 | −.333±.002 |
| j_x, measured | — | −.1±.07 | −.36±.07 | −.63±.05 | — | −.5±.1 | −.56±.09* | −.48±.07 | −.38±.06* | −.34±.07* | −.45±.13* | −.31±.12* |
| j | −2.281 | −4.558 | −5.845 | −6.124 | −5.290 | −4.200 | −3.490 | −3.061 | −2.805 | −2.643 | −2.537 | −2.466 |

- j_flip and k: the recursion's flip bookkeeping is complete at O(λ²) within the framework. At L = 2 the evaluator
  gives j_flip = .10400±.00005 (also .1040±.0001 at M = 1e5: no particle-count bias in j_flip at L = 2 at 0.1%).
  Without its mean-relu term, or with the kinks at the first-order input moments, the recursion's j_flip is .081 /
  −.020 (L = 2) and .062 / .154 (L = 3), excluded by the evaluator (tested; `movement_flip_curvature(L, terms=...)`).
  Seeds 0..39 at M = 4e5 (whose early draws L = 2–4 share) gave z +2.8, +2.1, +2.7 for j_flip and −2.4, −2.6, −2.2
  for k; 200 samples at L = 2, the M = 2e5 run at L = 3 and ten at M = 1.6e6, L = 4 do not repeat it. ‡: deep
  stacks carry an O(1/M) particle bias: at L = 256, M = 1e5 / 4e5 give j_flip .2647 / .2673 and k −.3804 / −.3830,
  which extrapolate in 1/M to .2682 and −.3839 (recursion .2683, −.3839); at L = 64 the two M agree within 1 SE.
  L = 512, 1024 were run only at M = 1e5 (z −0.9, −0.7 for j_flip; +0.9, +1.1 for k, 2 samples each) and are not
  counted as agreement; their j_x may be off by about 1% (L = 256: −.3325 / −.3349 at M = 1e5 / 4e5). Tests:
  `test_width_limit_sign_step_matches_the_one_layer_closed_forms` (m(λ) up to λ = 0.3 with and without flips, k, j_flip,
  j_x), `test_flip_curvature_matches_the_exact_in_lr_width_limit` (L = 2, 3; 16 samples).
- j_x: the measured values (finite-width networks with the init masks kept, `flip_free_remainder(kink_samples(n, L,
  range(N), [.0025], flips=False), .0025, L)`; L = 4: a + b/n over n = 256–2048, L = 2, 16: a + b/n or the mean over
  n = 256–2048, L = 3: n = 1024, 2048, L = 64: n = 256–1024; *: one width, biased by O(1/n)) agree within 1.8 SE
  (Σz² 7.9 on 10 dof). j_x is −0.333 to −0.336 from L = 256 to 1024 (within the particle bias), its depth limit to
  that precision if it stays flat.
- Depth limit: j∞ ≈ −2.180 + 0.21 − 0.33 = −2.30, to about 1% (chord −(3/8)·2.4111², j_flip extrapolated from the recursion at
  L = 256, 1024, 4096).
- The exact one-layer step (L = 1) has j = −2.2813, the closed forms' −2.1175 − 0.1961 + 0.0325 = −2.2811 (tested).
- Reproduce: `width_limit_lr_coefficients(L, M, seed)` for seeds 0..N−1 (L = 2: also 0..199 at M = 1e5; M = 1.6e6 at
  L = 4: seeds 1000..1009; M = 4e5 at L = 64, 256: seeds 100..103, 100..101); per-sample rows in the gitignored `results/r4drift/` of the r4drift worktree.

**Shipped path, small lr (`movement_profile`, base lr 0.005, float64).** Mean±sd over seeds of m/λ:

| L | theory | n=256 | n=512 | n=1024 | n=2048 |
|---:|---:|---:|---:|---:|---:|
| 2 | 3.485 | 3.509±0.191 (8) | — | — | 3.503±0.070 (8) |
| 4 | 4.010 | 4.00±0.42 (8) | 3.76±0.17 (3) | 4.00±0.25 (6) | 4.04±0.19 (8) |
| 16 | 3.358 | 3.63±0.46 (3) | 3.34±0.05 (3) | 3.32±0.11 (6) | — |
| 64 | 2.852 | 3.05±0.27 (3) | 2.92±0.10 (3) | — | — |

- Every cell is within 2.5 standard errors.
- The seed sd shrinks like n^-½: 2.7× from n = 256 to 2048 at L = 2. Its constant grows with depth.
- The per-layer profiles agree too. For example, the first five states at L = 16, n = 512 measure 0.185, 0.356, 0.531,
  0.718, 0.911 against theory 0.188, 0.353, 0.523, 0.701, 0.885.

**Against the drift table (base lr 0.05).** Theory λ·slope, then × r0(L) (measured, n = 128; L ≥ 256 uses .9748):

| L | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | ∞ |
|---|---|---|---|---|---|---|---|---|
| λ·slope | .1679 | .1529 | .1426 | .1357 | .1310 | .1279 | .1257 | .1206 |
| × r0 | .1609 | .1472 | .1382 | .1318 | .1278 | .1245 | .1226 | .1175 |
| measured n = 128 | .1629 | .1511 | .1403 | .1342 | .1297 | .1251 | .1253 | — |

- Measured over `λ·slope·r0`: +1.2, +2.6, +1.5, +1.9, +1.5, +0.5, +2.2%. On the shared seeds this equals the
  q(.0005) − 1 row above up to the pooled r0 at L ≥ 256, so it is not an independent check. r at λ = 0.005 sits 0.2 to
  0.3% above the λ = 0.0005 value; the residual is the small-lr n = 128 offset (above), not the non-linearity.
- The n = 256 means from the drift table (128 seeds; L ≤ 512) are .1630, .1497, .1399, .1331, .1283, .1254, 0.1 to 1.1%
  below the n = 128 means (L=256: −1.1%), the sign the O(1/n) offset predicts; r0 is width-independent within SE (checked at L = 16, 256).
- The fitted limits (.1168 to .1195) bracket the predicted .1175. TP agrees with both at L = 16..1024 (16 to 32 seeds,
  above).
- The theory ratio for L = 256/16 is 0.780; the measured ratio is .787 to .796 (128 seeds). The earlier 0.70
  (n = 64/128, three seeds, 2026-10-14) was noise.
- The preregistered verdicts are decided above (finite-depth correction at n = 128, 256); the closed form supplies the
  coefficients the fit left free.

## Tenth follow-up: attention coherence at α = ½ (same source, unverified)

Raw text `external/2026-10-13h:staged/results/p3_attention_coherence.txt` (condensed transcription).

- **Source claims:** split the propagated change into the initial map on the actual moved inputs (Q_j) and a remainder
  from the changed Q/K/V/O and gains (E_j). Actual Adam's update bounds and attention's smoothness give
  ‖E_j‖ ≤ (C_E/L) D_j pathwise at finite width, so E's input-normalised Gram is O(1/L). Remaining:
  ‖Σ_j Q_j‖² ≤ (K0/L) Σ_j D_j² for nonzero Gaussian init (unproved; weights reused through transposes can align).
- The useful certificate is λ_max(B) ≤ K/L (bounded λ_max alone is automatic and does not close the recursion);
  κ_P = O(1) is stronger than stability needs: a zero-O-init example has κ_P = Θ(L) with λ_max(B) = O(1/L).
- Float64 (n = 256, T = 4, nonzero Gaussian init): κ_P ≤ 1.49 and L·λ_max(B) ≤ 1.53 up to L = 128, with and without
  QK-norm.
- **Checked here (2026-10-14)** (Lean claims in `tensor_engine/claims/trained_stack.py`; numbers in findings
  2026-10-14):
  - The recursion needs only the prefix bound k² mxs(Σ_{j<J} P_j) ≤ (K/L) Σ_{j<J} mxs s_j on the executed prop channel
    P; with O(1) own-change depth sums it bounds the AdamW-trained transformer (`prenorm_transformer_alpha_half_trained`,
    network hypotheses witnessed). Finite-range measurements through depth 128 are consistent with both bounds;
    neither is established depth-uniform.
  - The certificate λ_max(B) ≤ K/L fails at fixed T n once L > K T n / tr B (rank, `alpha_half_certificate_depth`).
    Per-block and cumulative cross bounds (`alpha_half_prefix_from_cross`, which with the proved Lipschitz bounds gives
    the prefix bound) are consistent with the width-first drift picture but also grow at fixed width: their first terms
    fluctuate like √(aL)/J. The measurements do not establish a depth-uniform condition.
  - When the history ignores each block's W_o / W_down, the init maps' cross terms vanish in expectation at each token
    (`prenorm_transformer_alpha_half_sym_prefix`; not P, not pathwise). Sketch for gradient histories, not formalised:
    by Gaussian conditioning on W_o^j's adaptive probes (its outputs W z and backward inputs Wᵀ g along training;
    `gaussian_conditioning_two_sided` covers fixed probes), E⟨S_j, k W a_j⟩ = E⟨S_j, k M_j a_j⟩ with M_j = W P_Z +
    P_G W P_Z^⊥, so only that drift correlates blocks. It says nothing once the probes span the width.
  - The external E_j bound fails under the engine's α = ½ decay (lr·wd depth-independent): decaying W_o, W_v alone adds
    exactly (P_o P_v − 1) Q_j, the decay of W_q, W_k and the norm gains is O(1) and not a multiple of Q_j, and the
    measured per-block remainder grows like L while P's prefix ratio stays flat.

## Eleventh follow-up: finite-Sinkhorn mHC mixing (same source, unverified)

Raw text `external/2026-10-13h:staged/results/p1_finite_sinkhorn.txt` (condensed transcription).

- Source map: Z ∈ ℝ^{r×r} (r streams), ‖Z‖_∞ ≤ H, A = exp(Z); K rounds of row then column division by sum + ε (ε ≥ 0);
  a final exact column division, so M is column-stochastic and P = Mᵀ row-stochastic.
- **Source claims:** copy deviations obey D_{l+1} = Q P_l Q D_l + c Q U_l (Q = I − 11ᵀ/r). Every entry of M is
  ≥ 1/(r e^{4H}) for any K, ε (diagonal-scaling ratio invariance), so P's Dobrushin coefficient is ≤ 1 − e^{−4H} =: 1 − γ,
  which needs only P1 = 1: d(D_L) ≤ (W/γ) L^−α pathwise. Row defects δ_l = M_l1 − 1 leak into the mean
  (‖E_L‖ ≤ Δ W L^(1−α)/(2γ), sharp), so a separate budget c Σ ‖δ_l‖ = O(1) is needed; δ decays geometrically in K,
  so K = O(log L) suffices.
- The maximal mixing-gate lr (B_res, α_res) is undetermined: it depends on the executed propagated coefficient,
  which can vanish; an upper-safe rule exists (lr factor L^−½ at α = ½, 1 at α = 1 with D = O(c)). A small row defect
  does not bound its derivative. Subtracting δ1ᵀ/r restores both marginals without changing the centred mixing.
- `torch_ops.sinkhorn` executes a different map: softmax(Z) + ε entrywise (the source covers this initialiser),
  then one column division and iters − 1 row / column pairs, each dividing by sum + ε, so it ends on an ε-regularised
  column step. That last step
  is not column-stochastic and adds mean-to-difference forcing, so the bound above does not apply to it. The engine's
  generalisation to the executed map (column sums 1 - eta_k, forcing (eta_hi - eta_lo) |mean|, the leak, eps read
  within eps L = O(1)) is proved in Lean and implemented (findings 2026-10-14); this note's mixing-gate lr analysis
  stays unverified.

## Multi-step (external, gpt-pro 2026-10-15, unverified)
Raw text `external/2026-10-15c:staged/results/q5_hdepth_multistep.txt`.
- **An adversarial loss family gives κ = Θ(L) after three steps.** $\kappa^{s\to t}=\|\sum_lP_l^{s\to t}\|_n^2/
  \sum_l\|P_l^{s\to t}\|_n^2$ with $P_l^{s\to t}=c[F_l^t(h_l^t)-F_l^t(h_l^s)]$, $c=L^{-1/2}$. Setting: $F=B\tanh(AN(x))$,
  iid $N(0,1/n)$ $A,B$, fixed gains, $h_0=\mathbf1$; three SGD steps at any prescribed positive stored lr
  $\eta^{\rm SGD}_{n,L}$ (its width and depth factors included), or three bias-corrected Adam steps (zero initial
  moments) with matrix lr $\eta_0c/n$, $\eta_0>0$ fixed, fixed $\beta_1,\beta_2\in[0,1)$ and any $\epsilon_{n,L}>0$. For each $L$ the loss is a different, initialisation-dependent
  parameter objective, locally affine in the $B_l$ (smooth, bounded below): it prescribes $h_l+a_LJ_l^\top v$ with
  $a_L=e^{-L^2}/L$ and $q_L=0$ (the output returns to its initial value). Constant gradients make Adam reproduce the
  same checkpoints. Then, with $b_0,C,\gamma>0$ independent of $n,L$ and for $n,L$ large,
  $P(\kappa^{0\to3},\kappa^{2\to3}\ge b_0L)\ge1-CLe^{-\gamma n}-CL^2e^{C\sqrt L-2L^2}$ ($\kappa\le L$ always): width-first
  ($n\to\infty$, then $L\to\infty$) and on $L\asymp n$; the alignment ($caJ_lJ_l^\top v$ projects positively on $v$) is
  already in the initial-map channel. This is a coherence statement about tiny, stable updates, not instability; a
  fixed-data terminal loss excludes the construction but is not proved to give κ = O(1).
- **Stability does not need κ = O(1).** Per-block energy $L^{-2}$ with coherence $L$ sums to $L^{-1}$.
- **Criterion.** $\|S_m\|^2=V_m+2\sum_{l<m}\langle S_l,P_l\rangle$. If $P_{l,t}=\xi+b$, with a martingale-difference
  innovation $\xi$ and predictable drift $b$ satisfying $\sum\mathbb E\|b\|^2\le(B_T/L)\sum\mathbb E\|\xi\|^2$, then
  $\mathbb E\|\sum P\|^2\le(1+\sqrt{B_T})^2\sum\mathbb E\|P\|^2$. That is a ratio of expectations: $\mathbb E\kappa$ also
  needs self-averaging. The criterion does not follow from lr exponents. Alternatively, an input-normalised upper bound
  plus a separate response lower bound give $\kappa\le K_T/\nu_T$.
- **Joint ray.** Needs $L\,\epsilon_{n,L,T}=O(1)$ for the Gram error.

## Ordinary-training depth theory (external, gpt-pro 2026-10-15, unverified)
External, unverified (gpt-pro 2026-10-15; raw text `external/2026-10-15d:staged/results/qA_depth_theory_ordinary_training.txt`).
Constants depend on a fixed horizon $T$, the data, optimizer constants and the stated regularity.

**Proved (source's statements).**
- **A fixed-loss counterexample to κ = O(1).** One example, $h_0=e$, $h_{l+1}=h_l+cB_l\mathrm{ReLU}(A_lN_\nu(h_l))$,
  $c=L^{-\alpha}$, $\alpha\in[\tfrac12,1]$, $N_\nu(x)=x/\sqrt{\nu+\|x\|_n^2}$, $\nu\in(0,1]$, $f=v^\top h_L/n$, squared-error loss
  against label 1, $A_l\sim N(0,1/n)$, **$B_l=0$ (zero-initialised residual outputs)**, one SGD step, $\eta_B=bL^{2\alpha-1}$
  ($A$'s first gradient is zero). Then $\kappa=\Theta(L)$ at $\alpha=\tfrac12$ already: $L(\delta_-/\delta_+)^2\le\kappa\le L$ in
  the width limit, and at finite width $\kappa\ge(\delta_*^2/4)L$ with probability $\ge1-10(L+1)e^{-n\delta_*^2/73728}$.
  The stream stays bounded; each propagated term is $\Theta(1/L)$. Valid width-first and on $L\sim n$. This closes the
  multi-step section's "fixed-data terminal loss not proved to give κ = O(1)" in the negative, but only for zero-init
  $B$; nonzero Gaussian $B$ is untouched. Consequence: per-layer Θ contributions and κ = O(1) at α = ½ need a
  response-energy lower bound, not an lr exponent.
- **Exact robust propagation.** For $u_{l+1}=A_lu_l+d_l$ with forcing norm $\|u_0\|^2+L\sum\|d_l\|^2$, the smallest constant
  $R_L$ in $\max_m\|u_m\|\le R_L\|(u_0,d)\|$ satisfies $R_L^2=\max_m\|\Phi_{m,0}\Phi_{m,0}^*+L^{-1}\sum_{j<m}\Phi_{m,j+1}\Phi_{m,j+1}^*\|_{op}$;
  uniform stability iff $\sup_LR_L<\infty$. $A_l=I+C_l/L$, $\|C_l\|\le K$ gives $R_L\le\sqrt2e^K$: coherent small channels
  are allowed. For a network $A_l$ is the frozen secant recurrence (random propagators need pathwise or joint moment bounds).
- **Adam own-change bounds.** Zero initial moments, $0\le\beta_1<1$, $0<\beta_2<1$, $\epsilon>0$: the preconditioned step is
  $\le M_T$ (Cauchy–Schwarz; no $\beta_1^2<\beta_2$). For a block $B\phi(A\Gamma N_\nu(x))$ with $\phi(0)=0$ $\rho$-Lipschitz,
  initial norms bounded, matrix and gain lrs $\le a\,r_L/n$, $a_g r_L$ ($r_L=L^{\alpha-1}$): $\|F^t-F^0\|\le U_Tr_L$ for every
  input, width, depth and $t\le T$, learned gains included; at $\alpha=1$ the stream is bounded. SGD and Muon need their own bounds.
- **Reduction.** If the prefix bound $\mathbb E\|\sum_{l<m}Q_l\|^2\le(C/L)\sum\mathbb E\|h^t_l-h^0_l\|^2$ and residual own-change $U/L$
  hold, $\sup\mathbb E\|h^t_m-h^0_m\|^2\le2(E+U)^2e^{2C}$ ($E$ the embedding movement).

**Open.**
- **Causal-proxy lemma** (sufficient for the prefix bound; sharpens `attention_prefix_bound.md`'s gap): a nested
  filtration with proxies $\xi_l$, $\mathbb E[\xi_l\mid\mathcal F_l]=0$, $\mathbb E\|\xi_l\|^2\le V_Td_l^2$, $\mathbb E\|Y_l-\xi_l\|^2\le(A_T^2/L+\varepsilon_{n,L,T})d_l^2$
  ($Y_l=F^0(h^t)-F^0(h^s)$) gives the constant $(\sqrt{V_T}+\sqrt{A_T^2+L\varepsilon})^2$. Per-layer leave-one-out is not
  enough without joint orthogonality. Finite width needs $\varepsilon\le E_T/n$ and $L\le\rho n$; $O(n^{-1/2})$
  fluctuations do not give an $O(1/n)$ covariance error.
- Ordinary training of a nonzero-Gaussian multi-matrix MLP or attention under Adam / Muon, and a uniform $O(1/n)$ error.
- **Non-laziness certificate** (separate from lr exponents): telescope a block over its physical groups, response Gram
  $G_{pq}=r_L^{-2}\mathbb E\langle v_{lp},v_{lq}\rangle$, require $0<m^2\le\mathbf 1^\top G\mathbf 1\le M^2$. Universal response margins
  are refuted by the zero-init class.

**Side facts.** ReLU: small parameter movement does not give small $\mathrm{Lip}(F^t-F^0)$. Adam cancellation: $w_0=0$,
$\ell=(w+r)^2/2$, $\eta=(1+\beta_1)(r+\epsilon)$ gives $m_2=0$ with $g_1\ne0$. SGD $L^2$ stability needs loss-growth
assumptions ($\ell=e^{f^4}$ has an infinite-second-moment embedding update).

## Nonzero-init prefix bound and role non-degeneracy (external, gpt-pro 2026-10-16, unverified)
External, unverified (gpt-pro 2026-10-16; raw text `external/2026-10-16a:staged/results/qF_causal_proxy_lemma.txt`,
`external/2026-10-16b:staged/results/qG_role_nondegeneracy.txt`). Condensed transcriptions; width-first limits throughout.

**F: prefix bound at α = ½, nonzero-init MLP (proved for one input and one SGD step; the source's statement).**
Hypotheses: $h_{l+1}=h_l+cB_l\phi(A_lN_\nu(h_l))$, $c=L^{-1/2}$, $A,B$ iid $N(0,1/n)$ (nonzero), $\phi$ = tanh or ReLU, embedding
rows iid centred Gaussian, squared loss, readout $v^\top h_L/n$, SGD with $\eta_{A,B}=b$, $\eta_E=an$, $\eta_v=dn$, $P=1$ input, $t=1$.
($D_l^2=\lim_n\mathbb E\|h^1_l-h^0_l\|^2$; $v$ iid $N(0,1)$; $\phi'(0)=0$ for ReLU; uniform integrability at each fixed $L$.)
Then $\lim_n\mathbb E\|\sum_{l<m}Q^1_l\|^2\le\tfrac1L(\tfrac1\nu+\tfrac{m+1}{L\nu^2})\sum_{l<m}D_l^2$, so the prefix bound of the
previous section holds with $C=1/\nu+2/\nu^2$ uniformly in $L$. No finite-width rate. The proof uses Gaussian-conditioning
proxies $\xi_l$ (martingale differences on the width-limit space) and a correction $\rho_l$ with $\mathbb E\rho_l^2\le(c^2/\nu^2)D_l^2$;
ReLU uses weak derivatives.
- **Reduced, not proved.** $P>1$ needs $rK_lr^\top\le K_*D^2$ (28); general steps need the whitened transpose-reuse bound
  $m^\top\Sigma^+m\le(K_T/L)D^2$ (29), which gives $C_T=(2/\sqrt\nu+\sqrt{K_T})^2$. The source found no counterexample in the class.
  Tanh later steps use the moment-extended TP theorem; ReLU later steps need a nonsmooth justification.
- **Adam.** The conditioning step holds for adaptive histories, but the exact history identities are SGD ones (needs the TP
  adaptive formalism). A fixed raw $\epsilon>0$ with $\eta=a_Wc/n$ makes hidden updates vanish, so the SGD theorem covers it
  with $b=0$, $a\to a/\epsilon$; $\epsilon$ at the raw-gradient scale is not covered.

**G: per-role lower bounds are false (counterexample; the source's statement).** Hypotheses: tanh, $P=2$, inputs $x=\pm1$, equal
labels $y_+=y_-=\sqrt\rho$, nonzero Gaussian $A,B$, nonzero inputs, learned gains, positive rates. By oddness $f(-1)=-f(1)$, so the
residual energy $f^2+\rho\ge\rho$ sits in a symmetry-forbidden output direction, and the last-block role Gram
$G_{L-1,BB}^{0\to1}\le C(n+2)/n^2\to0$ for SGD (all $L$, $\alpha\in\{\tfrac12,1\}$) and for first-step Adam with $\epsilon$ at the
gradient scale ($\eta=br_L/n$, $\epsilon=\bar\epsilon c/n$: bound $(b^2/\bar\epsilon^2)(1+L^{1-2\alpha})(n+2)/n^2$). For $L=1$ with all groups trained, the $\gamma$, $A$, $B$ role Grams tend to 0 and step-2 SGD gives
$O(\log^2n/n)$. Hence the universal constants $m_\gamma=m_A=m_B=0$, and a.s. nonvanishing at finite width is not a margin
(the width limit is 0). Pure sign Adam ($\epsilon=0$) is not refuted by this example.
- **Needed for a margin (the source's list, unproved).** (a) residual-to-role excitation, (b) updated tested-use non-degeneracy,
  (c) a coercive transported sum; diagonal transported energies are $O(1/L)$, so an order-one margin needs coherent cross terms.
- **Identities (tanh, invertible Gaussian $A$, $B$).** $V_\gamma=0$ iff $(\Gamma^1-\Gamma^0)U=0$, $V_A=0$ iff $\Delta A\,\Gamma^1U=0$,
  $V_B=0$ iff $\Delta B\,W^1=0$. Adam's tangent progress is positive but has no lower bound from residual energy (source remark).
- **Scope.** The source gives the degenerate label set ($y_{\rm odd}=0$) but no positive result for generic data; the example also defeats step-2 SGD and transported margins.

## Open
- Three or more feature-learning steps for fixed-data terminal losses (unrestricted losses and zero-init $B$ fail, above): the drift
  budget; the two local estimates of the fourth follow-up; learned gains beyond one step and at α ≠ ½; other losses
  for Adam.
- The joint ray L ≍ n: a depth-uniform relative Gram error with a loss-modulus term (the 1/n route is false).
- Transfer from the width-limit analogue to the engine's finite-width, event-truncated HDEPTH.
- Verification of the argument; a Lean version would need the Gaussian-conditioning width limit.

## Normalised-stream transport obstruction (2026-10-23)

The α = ½ rule requires, for fixed Adam step count and every interpolation point, depth-uniform lower bounds on branch
RMS and pre-normalisation RMS, plus `sup_{l<m} ||P_{h_m}(D h_m/D h_l)P_{h_l}||op = O(1)`. Here `P_h` is projection onto
the sphere tangent space at stream state `h`; the probabilistic reading is width first, high probability, uniformly in
depth and a stated small base-lr interval. An expected bound for one tangent vector is strictly weaker.

The fixed-point example of the external source (ninth follow-up) explains why normalisation alone cannot prove this, but it is not tied to the
engine's Gaussian initialization or Adam path and does not refute the trained Gaussian MLP or attention claim. The missing lemma must control coherent Jacobian changes after training:
`D_h Phi_l` can move by `O(L^-1/2)` per block when the input moves by `O(1)`, so the linear skew-orthogonal `O(1/L)`
perturbation argument does not transfer without width-limit cancellation or an `O(l lambda/L)` path estimate.

### Perturbation reduction and executable probe (2026-10-23)

Let `A_j` be the initial tangent map of block `j` and `A_j + E_j` its trained tangent map. These maps act between
tangent spaces at different states, so any projection mismatch between the initial and trained states is absorbed into
`E_j`. Suppose every contiguous initial product, including the empty one, has operator norm at most `K >= 1`.
Expanding a trained suffix by the locations at which `E_j` is selected, each term with `r` selections has norm at most
`K^(r+1)` times the corresponding product of `||E_j||`. Summing the elementary symmetric polynomials gives
`||prod_j (A_j + E_j)|| <= K prod_j (1 + K ||E_j||) <= K exp(K sum_j ||E_j||)`.
Thus the coherent route requires `sum_j ||E_j|| <= M`. Lean (any normed ring, `Proofs/StreamTransport/Insertion.lean`):
`TensorEngine.StreamTransport.seg_add_eq_sum_powerset` (expansion), `norm_insertion_part_le` (`K^(r+1) e_r`),
`norm_seg_add_le`, `norm_seg_add_le_exp`, `norm_seg_add_interval_le`.

An interval bound on an *unweighted* sum of the `E_j` does not bound the product (each `E_j` is weighted by different
prefixes and suffixes); the incoherent route needs the total norm `B_r` of all ordered `r`-insertion terms, giving
`K + sum_(r>=1) B_r` (Lean: `TensorEngine.StreamTransport.norm_seg_add_le_insertion_parts`). Its status is in the
weighted-insertion section below.

`experiments.normalized_stream_transport` measures the exact shipped alpha = 1/2 MLP/Adam path in float64 (single
sample, so the tangent projection on the flattened state is exact). At init and at `t = 0, 1/2, 1` on each of two Adam
steps it forms every block Jacobian once with `jacfwd`, restricts it to the stream tangent spaces, composes the products
for every interval and takes their SVD operator norms; it also reports minimum raw branch RMS and minimum
pre-normalisation RMS. Mean +- sample sd over three seeds on the complete grid (widths 32/64/128,
depths 16/64/256, base lr 0.05/0.5; `max` over every interval, `med-full` and `max-full` over `||T_{L<-l}||`, `growth`
= log(max norm)/(m - l) for its attaining interval):

| n | L | lr | point | max | med-full | max-full | growth |
|--:|--:|--:|:--|--:|--:|--:|--:|
|32|16|.05|init|3.704 ± .797|2.013 ± .246|3.587 ± .954|.105 ± .024|
|32|16|.05|step 1 / 2|3.497 ± .618 / 3.413 ± .451|2.014 ± .267 / 1.956 ± .204|3.368 ± .797 / 3.242 ± .645|.128 ± .031 / .107 ± .028|
|32|16|.5|step 1 / 2|2.601 ± .380 / 2.334 ± .082|1.521 ± .176 / 1.273 ± .314|1.960 ± .293 / 1.780 ± .256|.396 ± .345 / .389 ± .364|
|32|64|.05|init|3.318 ± .578|2.480 ± .403|3.152 ± .627|.027 ± .007|
|32|64|.05|step 1 / 2|3.285 ± .806 / 3.140 ± .604|2.468 ± .421 / 2.374 ± .284|3.164 ± .814 / 3.025 ± .587|.032 ± .008 / .032 ± .008|
|32|64|.5|step 1 / 2|2.348 ± .381 / 1.926 ± .074|1.659 ± .156 / 1.481 ± .168|2.097 ± .216 / 1.807 ± .024|.045 ± .025 / .028 ± .007|
|32|256|.05|init|3.474 ± .822|2.399 ± .136|3.362 ± .650|.005 ± .001|
|32|256|.05|step 1 / 2|3.561 ± .746 / 3.548 ± .572|2.558 ± .221 / 2.593 ± .273|3.400 ± .511 / 3.356 ± .304|.006 ± .001 / .007 ± .001|
|32|256|.5|step 1 / 2|2.891 ± .429 / 2.370 ± .413|1.755 ± .242 / 1.400 ± .136|2.254 ± .400 / 1.788 ± .262|.006 ± .001 / .006 ± .002|
|64|16|.05|init|3.225 ± .521|2.304 ± .234|3.143 ± .653|.099 ± .036|
|64|16|.05|step 1 / 2|3.111 ± .408 / 2.999 ± .444|2.199 ± .151 / 2.122 ± .131|2.993 ± .610 / 2.896 ± .587|.097 ± .037 / .098 ± .029|
|64|16|.5|step 1 / 2|2.162 ± .250 / 1.855 ± .070|1.429 ± .093 / 1.227 ± .094|1.652 ± .068 / 1.552 ± .150|.113 ± .029 / .333 ± .208|
|64|64|.05|init|3.408 ± .974|2.340 ± .585|3.291 ± 1.084|.025 ± .004|
|64|64|.05|step 1 / 2|3.408 ± .964 / 3.361 ± .878|2.316 ± .562 / 2.317 ± .680|3.287 ± 1.090 / 3.221 ± 1.020|.023 ± .001 / .023 ± .001|
|64|64|.5|step 1 / 2|2.225 ± .304 / 1.866 ± .187|1.628 ± .363 / 1.412 ± .240|1.923 ± .537 / 1.640 ± .242|.020 ± .004 / .024 ± .006|
|64|256|.05|init|2.600 ± .210|2.007 ± .011|2.527 ± .187|.004 ± .000|
|64|256|.05|step 1 / 2|2.668 ± .187 / 2.698 ± .220|2.032 ± .025 / 1.977 ± .056|2.550 ± .216 / 2.543 ± .249|.004 ± .000 / .005 ± .001|
|64|256|.5|step 1 / 2|2.008 ± .069 / 1.723 ± .036|1.526 ± .062 / 1.309 ± .035|1.705 ± .046 / 1.534 ± .080|.006 ± .002 / .008 ± .002|
|128|16|.05|init|3.447 ± .110|2.619 ± .153|3.447 ± .110|.077 ± .002|
|128|16|.05|step 1 / 2|3.371 ± .209 / 3.286 ± .192|2.617 ± .181 / 2.606 ± .187|3.364 ± .206 / 3.278 ± .186|.092 ± .019 / .087 ± .013|
|128|16|.5|step 1 / 2|2.276 ± .129 / 1.926 ± .211|1.667 ± .108 / 1.508 ± .081|1.822 ± .075 / 1.640 ± .071|.095 ± .026 / .148 ± .076|
|128|64|.05|init|2.823 ± .143|2.114 ± .067|2.730 ± .090|.019 ± .004|
|128|64|.05|step 1 / 2|2.786 ± .167 / 2.721 ± .190|2.104 ± .028 / 2.050 ± .037|2.708 ± .145 / 2.623 ± .148|.018 ± .004 / .021 ± .004|
|128|64|.5|step 1 / 2|2.077 ± .084 / 1.799 ± .027|1.519 ± .064 / 1.351 ± .008|1.633 ± .095 / 1.557 ± .044|.022 ± .001 / .038 ± .004|
|128|256|.05|init|2.977 ± .356|2.311 ± .332|2.958 ± .364|.005 ± .001|
|128|256|.05|step 1 / 2|2.903 ± .384 / 2.862 ± .238|2.310 ± .320 / 2.260 ± .331|2.874 ± .385 / 2.799 ± .262|.005 ± .001 / .004 ± .000|
|128|256|.5|step 1 / 2|1.961 ± .049 / 1.708 ± .028|1.559 ± .153 / 1.309 ± .047|1.688 ± .111 / 1.511 ± .053|.005 ± .000 / .007 ± .001|

On the full grid (2 CPU threads, about 1.5 h; exact all-pairs SVD, code unchanged) the supremum does not grow from
L = 16 to 64 at widths 32 and 64. From L = 64 to 256, difference of means / pooled SE (three seeds) of `max`:
n = 32: +.27 (init), +.85 (lr .05 step 2), +1.83 (lr .5 step 2); n = 64: -1.4, -1.3, -1.3; n = 128: +.7, +.8, -4.1
(a decrease; tiny sd). No width grows beyond the seed spread, and per-block `growth` falls ~1/L, so the supremum is flat
in L. At lr .05 trained endpoints stay within init seed variation; lr .5 reduces the norms. Boundedness in L at init is
proved at fixed n for stream ε = 0 and, with the per-block bounds (P), with high probability for small stream ε > 0
(next two sections; constants explicit since 2026-10-28, `C_2` at stream ε > 0 since 2026-10-29). The numbers are
observations (three seeds).

### Init suffix bound (2026-10-25)

Shipped α = ½ MLP stack at init, one sample: `a = 1`, `W_a, W_b ~ N(0, 1/n)` i.i.d., `c = L^-1/2 < 1/2`, branch-norm
`ε > 0`, stream and embedding renormalisation with `ε = 0` (states exactly on the radius-√n sphere, so
`|z|^2/n >= (1-2c)^2`); stream ε > 0 is the next section.
`A_j` is block `j`'s tangent map, `T_{m<-l} = A_{m-1}...A_l`.

1. **Moving frame (proof).** The block law is O(n)-equivariant (tested; a non-constant `a` breaks it). With
   `Q_{j+1} = R_j Q_j`, `R_j` the minimal rotation from `h_j` to `h_{j+1}`, the maps `Ã_j = Q_{j+1}^T A_j Q_j` on
   `e_1^⊥` are i.i.d., `||T_{m<-l}|| = ||Ã_{m-1}...Ã_l||` for all `l < m`, and Schur over `O(n-1)` gives
   `E Ã = λ I` (the norm identity and the scalar mean are tested on the shipped path; independence is not). An adapted unit tangent's `|T v|` is a product of i.i.d. copies of
   `|Ãe|`, so `E ||T_{L<-0}||_F^2 = (n-1) (E|Ãe|^2)^L`.
   Lean (`Proofs/StreamTransport/{MovingFrame,FrameLaw,BlockFrame}.lean`): the norm identity for any isometric frames
   (`stream_transport_frame_change`); the scalar mean from invariance under conjugation by line reflections alone, no
   Haar measure (`stream_transport_scalar_mean`); a past-driven reframing that keeps the weight law keeps i.i.d.
   weights i.i.d. (`iIndepFun_reframe`); and, composed with item 2, `stream_transport_moving_frame`: on an abstract
   block model whose weight law is `O(n)`-invariant and whose block map, tangent map and `R` are `O(n)`-equivariant,
   the `Ã_j` are i.i.d. with mean `λ I` and Doob over intervals holds for `||T_{m<-l}||` on `h_l^⊥`. Not proved for
   the shipped code: those hypotheses are tested (block and tangent maps, `R`), `R` must be extended to antipodal
   pairs (`-I`, or the Householder reflection across `h^⊥`; the code raises there, a null event) and to zero
   vectors, `F` to a zero pre-normalisation state (NaN in the code at `ε = 0`), `h_0` is fixed (a random embedding
   needs conditioning on it), and stream `ε = 0` (`R h = h'` needs `|h| = |h'|`).
2. **Doob over intervals (proof).** For independent integrable matrices with `E Ã_j = λ I ≠ 0` let
   `f(l,m) = |λ|^-(m-l) ||Ã_{m-1}...Ã_l||` and `Y = sup_l f(l,L)`. Jensen gives `f(l,m) <= E[Y | Ã_<m]` and
   `f(l,L) <= E[f(0,L) | Ã_>=l]`; Doob in `m`, then reversed Doob for `Y`:
   `E sup_{l<=m<=L} f(l,m)^p <= (p/(p-1))^{2p} E f(0,L)^p`, `p > 1`. Depth enters only through the endpoint.
   Lean, every real `p > 1` (empty intervals included):
   `TensorEngine.StreamTransport.lintegral_sup_interval_rpow_le_of_iIndep` (independent integrable factors, mean
   `λ 1`, in a second-countable Banach algebra with its Borel σ-algebra, e.g. finite-dimensional operators, or matrices
   with an operator norm and `borel`), via `lintegral_runMax_rpow_le` (Doob's Lᵖ inequality, derived from Mathlib's
   weak one by the layer cake and Hölder) and `lintegral_sup_interval_rpow_le`.
3. **Per-block moments (proof, 2026-10-28; certified sums 2026-10-29; constants in
   `experiments/normalized_stream_constants.py`).** One block in its frame: `|h|^2 = n`, unit `e ⊥ h`, `c' = c/(1-c)`,
   branch output `b` (`|b|^2 = nβ^2 <= n`), `g = Db e`, `a = <e,g>`, `ρ = <h,b>/n`, `σ = <b,e>`, `τ = <h,g>`,
   `ν = <b,g>`, `N' = 1 + 2c'ρ + c'^2β^2 >= (1-c')^2`, `G_p = E|g|^p`, `μ_2 = E|Ãe|^2`.
   1. *Exact forms* (tested to 1e-12 on the shipped block): `|Ãe|^2 = (|e + c'g|^2 - c'^2ζ^2/(nN'))/N'`,
      `ζ = σ + τ + c'ν`. With `d` the unit normal to `h` in span(h, b), `p = <d,e>`, `C = cos θ = (1+c'ρ)/√N'` and
      `S = sin θ = c'√(β^2-ρ^2)/√N'`: `<Re, Ae> = (1 + c'a + (C-1)p(p + c'<d,g>) - S p c'<h,g>/√n)/√N'`. It is
      affine in the only unbounded scalars `a, <d,g>, <h,g>/√n` (each `<= |g|`).
   2. *Flip and Haar (proof; transformations tested on the shipped block).* `W_b -> -W_b` keeps the law and
      negates `b, g`; by item 3.1 it maps each per-sample form at `c'` to its value at `-c'`. So `μ_2` and `λ` are
      even in `c'`: each is the mean of its even part `(F(c') + F(-c'))/2`, and no odd order survives. `W_b -> QW_b`
      (Q orthogonal) also keeps the law and maps `b, g -> Qb, Qg`. Averaging over all Q, over the stabiliser of
      `h`, or over the reflection `S` across `e^⊥` (it negates `a, σ, p` and keeps `ρ, β, |g|, τ, ν, <d,g>`) gives
      `E[ρ² | β, |g|] = β²/n` (`b̂` is uniform given the invariants), `E[ρ⁴ | β] = 3β⁴/(n(n+2))`, `Eσ² = Eβ²`,
      `Eτ² = G_2`, `E[p² | ρ] = 1/(n-1)`, and mean 0 for every `S`-odd term (`E aρ = E στ = 0`).
   3. *Upper (`c' < 1`):* `|Ãe|^2 = W/N' - c'^2ζ^2/(nN'^2)`, `W = |e + c'g|^2`. The even part of `W/N'` is exactly
      `1 + c'^2(m_2 + c'^2(|g|^2-β^2)β^2)/D`, with `m_2 = |g|^2 - β^2 - 4ρ(a-ρ)` and
      `D = N'(c')N'(-c') >= (1-c'^2)^2`. Drop to `N' <= (1+c')^2` in the ζ term, where `Eζ^2 >= Eβ^2 + G_2`. Then
      `μ_2 <= 1 + c'^2(M_2 + c'M_3 + c'^2M_4)` with
      - `M_2 = G_2(1-1/n) - Eβ^2(1-3/n)`, the exact `c'^2` coefficient;
      - `c'M_3 = (Eβ^2 + G_2)(1 - (1+c')^-4)/n`, the only odd term, from `N' <= (1+c')^2`;
      - `M_4 = 1 + c'^2 + c'^2(2+c'^2)(3(G_2+1) + 4(2+c'^2)(G_1+1))/(1-c'^2)^2` (`n >= 4`). The remainder is
        `c'^4 E[Q/D]` with `Q = (|g|^2-β^2)(4ρ^2-β^2-c'^2β^4) + 4ρ(ρ-a)(4ρ^2-2β^2-c'^2β^4)`. Item 3.2 gives
        `E Q <= 1 + c'^2` (the `ρa` part is `S`-odd; `|g|^2 >= 0`, so `-(|g|^2-β^2)k <= β^2k` for `k >= 0`), and
        `|1/D - 1| <= c'^2(2+c'^2)/(1-c'^2)^2`.
   4. *Lower (`c' < 1`):* `<Re, Ae> = f P_1 + f^2 P_2`, with
      - `f = N'^-1/2`, `P_1 = 1 - p^2 + c'(a - p<d,g>)`, `P_2 = (1+c'ρ)(p^2 + c'p<d,g>) - c'^2 q p t`;
      - `q = √(β^2-ρ^2)`, `t = <h,g>/√n`.

      Its even part is exact: `u^-1/2((1-p^2)φ(x) + c'(a - p<d,g>)ψ(x)) + (p^2 + c'^2κ_2 + c'^4κ_4)/D`. Here
      `u = 1 + c'^2β^2`, `x = 2c'ρ/u`, `φ, ψ` are the even and odd parts of `(1+x)^-1/2`, and `κ_2, κ_4` are
      polynomials in the scalars. The `c'^2` coefficient is `(3ρ²-β²)/2 - aρ - σ²/(2n) - στ/n`, with mean
      `-(1/2 - 1/n)Eβ^2`. The remainder is `T_A + T_B + T_C`:
      - `T_A >= -(15/4)c'^4ρ^2β^2`, since `φ - 1` has positive coefficients and `(1+w)^-1/2 >= 1 - w/2`;
      - `T_B` is `S`-odd, so its mean is 0 (integrable: `|x| <= 2c'/(1+c'^2) < 1`);
      - the `S`-even part of `T_C` is `>= -c'^4(8+2c'^2)p^2ρ^2/(1-c'^2)^2`.

      So `λ >= 1 - c'^2(Λ_2 + c'^2Λ_4)`, with `Λ_2 = 1/2 - 1/n` and
      `Λ_4 = 15/(4n) + (8+2c'^2)/(n(n-1)(1-c'^2)^2)`. Neither depends on `g`, so the window never enters `λ`.
      The exact even forms, the decomposition and its pointwise bounds are tested on shipped scalars and on the
      whole constraint set.
   5. *Moments:* given `k` active units, the activation `R = |relu(W_a h)|^2 ~ χ²_k` and `V ~ χ²_n`, the Gaussian
      reduction gives `E[|g|^2 | k,R,V] = (k-1)(n-1)/(n²s²) + ε²(V+k-1)/(n²s⁶)`, `s² = RV/n² + ε` (matches shipped
      samples). Every integrand is decreasing in `(R, V)` times 1 or `V`, so left-edge Riemann sums over a partition
      of `[0,∞)²` with exact χ² cell masses and partial means are upper bounds, with no truncation (floating point
      aside; the right-edge lower sums are within 1.5%, 3% for the k = 2 part). k >= 3 terms below probability
      1e-18 enter through `E[1/s² | k] <= n²/((k-2)(n-2))`. So every moment used is finite for `ε > 0`, and `G_1`
      is bounded uniformly in ε.
      `G_2` is not. Its k = 1 part, one active unit with pre-activation within `~√(nε)` of 0, is the *window*: `b`
      jumps from 0 to `±√n ŵ`, contributing `→ 2^-n E√V (3π/8)/√(2πε)`. The k = 2 part is `O(n² 2^-n log 1/ε)`, and
      for `k >= 3` the term is `(n-1)(k-1)/((n-2)(k-2))` at ε = 0.
   6. *Assembly:* `E sup_{l<m} ||T_{m<-l}||^2 <= 16 w μ_2^L max(1, λ^-2L)`, which is at most
      `16 w exp(Lc'^2(M_2 + c'M_3 + c'^2M_4) + 2Lx/(1-x))` for `x = c'^2(Λ_2 + c'^2Λ_4) < 1`, with
      `Lc'^2 = (1-c)^-2`. Here `w = n - 1` (Frobenius), or the product factor of the width-uniform section when that
      is smaller (`width_factor`). For the L where this is loose, use the Frobenius sum
      `(n-1) Σ_{l<m} μ_2^(m-l)`. The minimum of the two is finite for every `L >= 5` and tends to
      `K_∞ = 16 w e^{M_2 + 2Λ_2}`.
   7. *Operator norm, uniform in `n >= n_0(ε)` (`P_op`, proof).* `R^T P_{ĥ'} = P_h R^T` (R maps `ĥ` to `ĥ'`), so
      `Ã - λI = P(R^T - I)P/√N' + (1/√N' - 1)P + (1-λ)P + c' R^T P_{ĥ'} Db P/√N'`. Minkowski in L² over the four
      terms, with `N' >= (1 - c'|ρ|)²` and `ρ = βu`, `u` a uniform sphere coordinate independent of every
      rotation-invariant scalar (`W_b -> QW_b`; `sphere_mean`, certified upper sums):
      - `||P(R^T-I)P|| = 1 - cos θ <= sin²θ <= c'²/N'`;
      - `|1/√N' - 1| <= |N'-1|/(√N'(1+√N'))`, `|N'-1| <= c'(2|u| + c')`;
      - `|1-λ| <= c'^2 Γ`, `Γ = max(Λ_2 + c'^2Λ_4, (M_2 + c'M_3 + c'^2M_4)/2)` (item 3.4 and `λ <= √μ_2`);
      - `E[X²/N'] <= H_2 E(1-c'|u|)^-2`, `X = ||Db P_h||`, `H_2 >= E X²`.

      With `x = relu(W_a h)` and `u_b = W_b x`, `Db P_h = s^-1 M W_b D W_a P_h` with `||M|| <= 1`, and
      `W_b D W_a P_h = u_b (x^T W_a P_h)/R + (W_b P_x^⊥)(P_x^⊥ W_a P_h)`. The rank-one part has
      `E[· | k,R,V] = ε²(n-1)V/(n²s⁶)` (`M u_b = (ε/s²)u_b`). The rest is a product of independent Gaussian blocks
      `G_1` (n × (k-1)) and `G_2` ((k-1) × (n-1)), independent of `(R, V)`. Given `G_2`, Sudakov–Fernique against
      `||G_2||<g, v> + <g', G_2 w>` (v on the sphere, so Chevet's cross term vanishes) and Poincaré give
      `E[||G_1G_2||² | G_2] <= (||G_2|| + ||G_2||_F/√n)² + ||G_2||²/n`; Cauchy–Schwarz with Gordon's `E||G_2||²` and
      `E||G_2||_F² = (k-1)(n-1)/n` ends it (`_product_operator`). The two parts join by Minkowski. So
      `E||Ã - λI||² <= κ c² λ²` (`operator_variance`, `operator_constant`), with `κ → (n^-1/2 + √H_2)²` as L → ∞.
      `H_2` is bounded uniformly in `n >= n_0(ε)`: the product bound is `<= 9 + O(1/n)`, `Σ_k P(k) n²/((k-2)(n-2))` is
      bounded, and the k <= 2 parts are `O(n^3 2^-n (ε^{-1/2} + log 1/ε))`. `H_2 = 15.1, 12.7, 12.2` at
      n = 32, 64, 128 (Gordon on both blocks and `(a+b)² <= 2a²+2b²` gave 41, 37, 35), so `κ <= 26, 22, 20` at
      L = 64 and `16.5, 13.6, 12.8` as L → ∞ (were 356–316 and 191–168). At n = 16 the window gives `H_2 = 624`
      (truncated 19.5). Against the shipped path (`--operator`, `λ` by `tr Ã/(n-1)`; 3 seeds, SE <= .8): the
      proved `E||Ã-λI||²/c'^2` is 25 / 19 at L = 16 and 18 / 14 at L = 256 (n = 32 / 128), measured 6.7–7.6 and
      7.9–8.4, flat in n = 16–128. So `P_op` holds, 2.5–3.7× loose at L = 16 and 1.7–2.3× at L = 256 for
      n = 32 / 128, about 5× at n = 16 truncated (was 20–40×). The rest is the product bound (1.4–1.65× the sampled
      `E||G_1G_2||²`) and, at L = 16, `1/√N'` and Γ.

   **Window truncation (proof).** `B_j` = {block j has one active unit, pre-activation `< ε^{1/4}`} is a `W_a`
   event, flip- and frame-invariant, so conditioning on `∩ B_j^c` keeps items 1–2. `P(B_j) <= √(2/π) n 2^-n ε^{1/4}`,
   and on `B_j^c` the window contributes at most `n 2^-n √ε n⁴/((n-2)(n-4))` (`s² >= RV/n²`).
   Then `P(sup > t) <= K^trunc/t² + L √(2/π) n 2^-n ε^{1/4}`. The k = 2 part `O(n² 2^-n log 1/ε)` stays, so the
   truncated constant is free of ε only up to that log term.

   Branch ε = 1e-12, certified values (`python -m experiments.normalized_stream_constants`; `L_0` =
   first L with bound `<= 2K_∞`; `sup_L` over `L >= 16`: every L <= 1e5 is evaluated, and beyond it the Doob form is
   non-increasing in L because `Lc'^2 = (1-c)^-2` and every per-block bound fall with c):

   | n | G_2 (window) | G_1 | H_2 | M_2 | M_3, M_4, Λ_4 at c' = 1/3 | K_∞ | L_0 | sup_L bound |
   |--:|--:|--:|--:|--:|--:|--:|--:|--:|
   | 16 | 29.7 (28.4) | 1.060 | 624 | 27.1 | 3.94, 33.6, .278 | 3.3e14 | 8667 | 8.6e27 |
   | 16, truncated | 1.309 (9.5e-8) | 1.060 | 19.5 | 0.415 | .296, 8.33, .278 | 872 | 49 | 1.8e4 |
   | 32 | 1.115 (6.2e-4) | 1.027 | 15.1 | 0.174 | .136, 8.08, .128 | 1.5e3 | 40 | 2.2e4 |
   | 64 | 1.053 (2.0e-13) | 1.013 | 12.7 | 0.083 | .066, 7.99, .061 | 2.9e3 | 37 | 3.7e4 |
   | 128 | 1.026 (1.6e-32) | 1.007 | 12.2 | 0.041 | .032, 7.95, .030 | 5.7e3 | 35 | 6.9e4 |

   `Λ_2 = 1/2 - 1/n`. Every entry is a bound (upper Riemann sums), not an estimate. `μ_2` and `λ` carry
   only `O(c'^4)` remainders (and the `O(G_2/n)` term `c'M_3`), so `sup_L` is 12–21× `K_∞` (n = 16 untruncated
   aside). `K_∞` grows like `16(n-1)` (Frobenius). Any proof through the endpoint second moment pays
   `μ_2^L <= E||T_{L<-0}||^2`, and the window enters `μ_2 - 1` at order `c'^2` (sketch: on the window `g` lies
   along one column of `W_b`, almost orthogonal to `h`). So at n = 16 the untruncated constant carries `e^{27}` from
   an event of probability `~1e-9` per block. The truncated statement is the useful one there (it needs `n >= 5`).
   Measured on the shipped path (`--per-block`; mean ± SE over 3 seeds' pooled rows, antithetic `W_b` pairs):
   `(μ_2 - 1)/c'^2` and `(λ - 1)/c'^2` against the sampled exact `c'^2` coefficients of item 3.1,
   `M_2^ex = |g|^2 - β^2 - 4ρ(a-ρ) - (σ+τ)^2/n` and `Λ_2^ex = (3ρ²-β²)/2 - aρ - σ²/(2n) - στ/n` (the rotation gives
   the `+σ²/(2n)`), and the paired remainders. Sampling never reaches the window.

   | n | L | (μ_2 - 1)/c'^2 | M_2^ex | remainder | (λ - 1)/c'^2 | Λ_2^ex | remainder | proved M_2 + c'M_3 + c'²M_4 | proved -(Λ_2 + c'²Λ_4) |
   |--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
   | 16 | 16 | 0.351 ± 0.013 | 0.388 ± 0.015 | -0.037 ± 0.001 | -0.415 ± 0.001 | -0.438 ± 0.001 | 0.023 ± 0.0001 | 32.1 | -0.468 |
   | 16 | 256 | 0.405 ± 0.011 | 0.407 ± 0.011 | -0.0016 ± 4e-05 | -0.436 ± 0.001 | -0.437 ± 0.001 | 0.00094 ± 5e-06 | 27.5 | -0.439 |
   | 32 | 16 | 0.148 ± 0.004 | 0.167 ± 0.004 | -0.019 ± 0.0004 | -0.439 ± 0.000 | -0.469 ± 0.000 | 0.03 ± 6e-05 | 1.12 | -0.483 |
   | 32 | 256 | 0.160 ± 0.004 | 0.161 ± 0.004 | -0.00083 ± 2e-05 | -0.468 ± 0.000 | -0.469 ± 0.000 | 0.0013 ± 3e-06 | 0.194 | -0.469 |
   | 64 | 16 | 0.068 ± 0.003 | 0.077 ± 0.003 | -0.0097 ± 0.0003 | -0.451 ± 0.000 | -0.485 ± 0.000 | 0.034 ± 3e-05 | 0.993 | -0.491 |
   | 64 | 256 | 0.077 ± 0.003 | 0.077 ± 0.003 | -0.00044 ± 1e-05 | -0.483 ± 0.000 | -0.484 ± 0.000 | 0.0015 ± 2e-06 | 0.096 | -0.485 |
   | 128 | 16 | 0.037 ± 0.002 | 0.042 ± 0.002 | -0.0054 ± 0.0002 | -0.456 ± 0.000 | -0.492 ± 0.000 | 0.036 ± 2e-05 | 0.935 | -0.496 |
   | 128 | 256 | 0.038 ± 0.002 | 0.038 ± 0.002 | -0.00023 ± 8e-06 | -0.491 ± 0.000 | -0.492 ± 0.000 | 0.0016 ± 8e-07 | 0.050 | -0.492 |

   The remainders fall about 20× from L = 16 to 256 (c' from 1/3 to 1/15). They are `O(c'^2)`, not `O(c')`,
   because the flip makes `μ_2` and `λ` even in c'. `M_2^ex` matches the exact `M_2 = G_2(1-1/n) - Eβ²(1-3/n)`
   and `Λ_2^ex` matches `-(1/2 - 1/n)`. The proved bounds hold everywhere. At
   L = 256 they are within 1.2–1.3× (`μ_2 - 1`) and 1.004× (`1 - λ`) for n >= 32. At L = 16 the `c'^4 M_4` term leaves
   7–25× on `μ_2 - 1`. At n = 16 the true `M_2` adds the window's 28.

**Scope.** At each fixed n, for stream ε = 0, boundedness in L at init is a theorem with explicit constants
(stream ε > 0: next section); the explicit constants need `n >= 4`, the truncated statement `n >= 5`
(`E V^-2` needs `n > 4`). **n(L):** none is needed for it. A constant free of the branch ε, up to a
`n² 2^-n log 1/ε` term from k = 2, needs the window truncation, i.e. `L n 2^-n ε^{1/4}` small. The branch-RMS
lower bound needs `n >= log₂(L/δ)` (below). Its constant grows with n
(`16(n-1)`); the product bound below removes that up to an `n^{o(1)}` factor (width-uniform constant). Leading terms
(sketch, n → ∞): `λ = (1-c)/√(1-2c+2c^2)`, `λ^L → e^-1/2`, cancelled in mean square (`|Ãe| → 1` at every `c`):
one tangent vector is moved almost isometrically, and the O(1) operator norm is the singular-value spread of a
Ginibre multiplicative walk at time `L c^2 = 1`.

Where finite width enters:
- **Branch RMS (proof):** `ρ_u^2 = (|relu(x)|^2/n)(χ²_n/n)` is i.i.d. over blocks, and `ρ_u = 0` with probability
  `2^-n`. So `P(min_j ρ_u > 0) <= e^{-L 2^-n}`, and a lower bound with probability `1-δ` needs
  `n >= log₂(L/δ')`, `δ' = -log(1-δ)`. Chernoff on both factors gives the matching sufficient condition:
  `P(min_j ρ_u^2 < t) <= L(q_t^n + (√t e^{1-√t})^{n/2})`, `q_t = inf_λ e^{λ√t}(1 + (1+2λ)^-1/2)/2`. For
  `ρ_u >= 1/8` this is `n >= 8.9 log(2L/δ)`. Both fail at fixed n as L → ∞.
- **Degenerate ReLU patterns:** see item 3.5. One active unit gives `G_2 ∝ ε^{-1/2}`, with tails
  `P(||A_j|| > t) ~ t^{-1/3}` up to `~c/√ε` (scaling sketch). Two give `P(||Db|| > t) ~ t^-2` and `log 1/ε`.
- **Batch:** the MLP Jacobian is block-diagonal over per-sample spheres, so the norm is a max of B single-sample laws
  (union bound with item 2); the probe's flattened projection is exact only for `B = 1`.

Open: the trained case; an n-uniform `E||T_{L<-0}||^2` is the width-uniform constant below.

`--init-only` (shipped path, float64; mean ± sd, seeds 0–2). `drift` is `sum_j (||A_j||_F^2/(n-1) - 1)`, an
estimate of `L(E|Ãe|^2 - 1)`. Nulls on `R^(n-1)`: the large-n block `((1-c+cξ)I + cG)/√(1-2c+2c²)` with the shipped
first-order covariance and `E|Av|^2 = 1` exactly, at `c = L^-1/2` (`ginibre`) and at `c = 1/4` (`fixed_step`, an α = 0 analogue).

| n | L | sup over intervals | drift | λ̂^L (closed form) | min branch RMS (predicted median) | null ginibre | null fixed_step |
|--:|--:|--:|--:|--:|--:|--:|--:|
|16|16|3.69 ± 1.49|0.31 ± 1.06|0.44 ± 0.20 (0.43)|0.36 ± 0.14 (0.31)|3.16 ± 1.65|3.16 ± 1.65|
|16|64|3.43 ± 0.50|0.25 ± 0.73|0.51 ± 0.24 (0.52)|0.24 ± 0.08 (0.22)|2.98 ± 0.60|6.81 ± 2.87|
|16|256|3.82 ± 2.77|0.47 ± 1.17|0.68 ± 0.40 (0.57)|0.16 ± 0.00 (0.15)|3.07 ± 0.93|22.44 ± 23.94|
|32|16|3.70 ± 0.80|0.32 ± 0.69|0.46 ± 0.09 (0.43)|0.39 ± 0.09 (0.42)|2.87 ± 0.64|2.87 ± 0.64|
|32|64|3.32 ± 0.58|0.19 ± 0.50|0.55 ± 0.12 (0.52)|0.36 ± 0.05 (0.35)|2.52 ± 0.10|4.17 ± 0.43|
|32|256|3.47 ± 0.82|0.49 ± 0.30|0.67 ± 0.10 (0.57)|0.26 ± 0.02 (0.30)|2.48 ± 0.35|8.86 ± 3.91|
|64|16|3.22 ± 0.52|0.03 ± 0.14|0.44 ± 0.02 (0.43)|0.53 ± 0.04 (0.51)|2.90 ± 0.43|2.90 ± 0.43|
|64|64|3.41 ± 0.97|0.16 ± 0.53|0.56 ± 0.15 (0.52)|0.43 ± 0.07 (0.45)|2.72 ± 0.47|5.03 ± 1.68|
|64|256|2.60 ± 0.21|-0.18 ± 0.23|0.50 ± 0.06 (0.57)|0.40 ± 0.02 (0.41)|2.90 ± 0.28|11.22 ± 3.27|
|128|16|3.45 ± 0.11|0.26 ± 0.18|0.49 ± 0.07 (0.43)|0.57 ± 0.03 (0.56)|3.59 ± 0.40|3.59 ± 0.40|
|128|64|2.82 ± 0.14|-0.15 ± 0.13|0.49 ± 0.04 (0.52)|0.54 ± 0.02 (0.52)|3.22 ± 0.22|6.55 ± 0.53|
|128|256|2.98 ± 0.36|0.02 ± 0.17|0.57 ± 0.04 (0.57)|0.50 ± 0.02 (0.49)|2.72 ± 0.05|10.18 ± 0.17|

The supremum stays at 2.6–3.8 from L = 16 to 256 at every width, while the fixed-c null grows. λ̂^L tracks the closed
form, and the minimum branch RMS falls with L at fixed n as its per-block law predicts. At n >= 64 the shipped supremum is within or
below the ginibre null's seed spread (n = 128, L = 64: 2.82 ± .14 vs 3.22 ± .22). At n = 32 it is 29–40% above; at
n = 16 the gap is inside the seed sd. The drift column is not significantly nonzero with three seeds.

### Stream ε > 0 (2026-10-27)

Same setting with stream and embedding renormalisation `ε > 0` (shipped `1e-12`). Write `h_j = r_j d_j`, `|d_j|^2 = n`,
so `r_(j+1)^2 = m_j/(m_j + ε)` with `m_j` the pre-normalisation mean square.

1. **Factorisation (proof; tested on the shipped block to 1e-12 at ε = .05).** `P_z DN_ε(z) = P_z/√(ms(z)+ε)` and the
   ReLU branch is homogeneous, so `A_j = (r_(j+1)/r_j) Ψ_j`: `Ψ_j` is the ε = 0 block's tangent map at `d_j` with step
   `γ_j = ca/((1-ca) r_j + ca)` and the branch read at `r_j d_j` (branch-norm `ε_b/r_j²`). The radius factors
   telescope, `||T_(m<-l)|| = (r_m/r_l) ||Ψ_(m-1)...Ψ_l||`. In init-suffix item 1's moving frame
   `Ψ_j = Ψ(r_j, ω_j)` with i.i.d. frame weights `ω_j` and `r_(j+1) = g(r_j, ω_j)`: the modulation is the scalar
   radius chain alone. It breaks init-suffix item 2's reversed step, since the suffix law depends on `r_l`.
2. **Radius (proof).** `|z|/√n >= (1-c) r - c`. For `L >= 16`, `ε <= 10^-3` and `r_0 >= 1/2`, `r_j ∈ [1-η, 1]` for
   `j >= 1` with `η = 64ε`, and `[1-η, 1]` is invariant. On it `m >= 1/5`, and `g(·, ω)` is `ℓ`-Lipschitz with
   `ℓ = 40ε` (`|∂_r m| <= 2`, `∂_m g <= ε/2m²`). So radius chains driven by the same `ω` from starts in `[1-η, 1]`
   merge: `|r_j - r'_j| <= ℓ^(j-a) η`.
3. **Suffix bound (proof given (P)).** Let `Ψ^(a)_(m<-a)` be the frozen suffix: radius reset to 1 at `a`, same `ω`. It
   is `σ(ω_[a,m))`-measurable, so `E[Ψ^(a)_(m<-a) Ψ_(a<-0) | ω_[a,m)] = Λ_a Ψ^(a)_(m<-a)`, where `E Ψ_(a<-0) = Λ_a I`
   by Schur; its `j = 0` factor uses `|λ(r_0) - λ(1)| = O(c²)`. Window `a = 0` needs no frozen suffix. For `a >= 1`,
   telescoping makes `Ψ_(m<-a) - Ψ^(a)_(m<-a)` a sum with weights decaying like `ℓ^(j-a)`. Its norm is at most
   `Δ_(a,m) η Z_a`, where `Δ_(a,m)` is the sup over start radii in `[1-η, 1]` of the products inside the window.
   `Δ_(a,m)` is `σ(ω_[a,m))`-measurable and at most `X`. Here `X` is the sup of all window products over starts in
   `[1-η, 1]` (and `r_0` at `a = 0`). It is finite a.s. because L is finite and Ψ is continuous on a compact r-range.
   `Z_a = Σ_k ℓ^k D_(a+k) Π_(i<k) N_(a+i)`, `D = sup_r ||∂_r Ψ||` and `N = sup_r ||Ψ||`. Forward,
   `E[Ψ_(L<-m) | F_m] = Λ_(m,L)(r_m) I`. Cairoli's two-parameter Doob applies over the windows `σ(ω_[a,m))`, whose
   coordinates are independent. This gives `X <= C_Λ S + X η Z* (1 + B)`, where
   - `S = sup_(a<m) E[||Ψ_(L<-0)|| | ω_[a,m)]` satisfies `E S² <= 16 E||Ψ_(L<-0)||_F² <= 16 (n-1) Π_j sup_r μ_2(r)`;
   - `C_Λ = sup 1/(Λ_a Λ_(m,L))` and `B = sup_a E||Ψ_(a<-0)||/Λ_a`.

   (P) is the following per-block bounds (proof, 2026-10-28, tightened 2026-10-29; `stream_eps_bounds`; `η = 64ε`,
   `ℓ = 40ε` from item 2). On `r ∈ [1-η, 1]`, `Ψ(r)` is init-suffix item 3's block with step
   `γ ∈ [c, c/((1-c)(1-η)+c)]` (`γ' = c'/(1-η)`) and branch `ε' = ε_b/r² ∈ [ε_b, ε_b(1-η)^-2]`. Item 3 applies with
   only the `ε²`-parts of its moments widened by `(1-η)^-4` (`1/s²` falls in ε and `ε'^2/s'^6 <= (ε'/ε)² ε²/s⁶`;
   `widened`), `G_1` by `(1-η)^-2 - 1` times the root of the `ε²`-part of `G_2`, and the `β` defect by `(1-η)^-2`.
   The start block is the same with `η_0 = √ε` in place of `η` (`r_0 ∈ [1-√ε, 1]`, theorem below): this gives
   `μ_0 = sup μ_2(r_0)` and a lower bound `λ_0` on `λ(r_0)`.
   - `sup_r μ_2 <= 1 + γ'^2(M_2 + γ'M_3 + γ'^2M_4)` (item 3.3), so `μ_2 <= 1 + κc²`; likewise `λ(r)` from item 3.4.
   - `|λ(r) - λ(1)| <= (γ'-c')γ' K_c + η γ'^2 K_ε = O(c²η)` (`drift_bounds`). Item 3.1 gives
     `λ - 1 = E(T_1 + ... + T_4)` with `T_1 = (1 + (C-1)p²)/√N' - 1 + c'ρ`, `T_2 = c'a(1/√N' - 1)`,
     `T_3 = c'p<d,g>(C-1)/√N'` and `T_4 = -c'pS<h,g>/√(nN')` (`E a = E ρ = 0`). Each `T_i'` vanishes at 0, and
     `sup |Σ T_i'| <= c'(k(|ρ|) + k'(|ρ|)|g|)` (`drift_terms`), from `N' >= (1-c'|ρ|)²`, `|C| <= 1`, `1-C <= S²`,
     `|f-1| <= c' max(|ρ|f_0, |ρ| + c'/2)` and bounds on `f = N'^-1/2`, `C`, `S` and their first two
     `c'`-derivatives, all increasing in `|ρ|`. `|ρ| <= |u|` with `u` independent of `|g|`, so
     `K_c = E k(|u|) + G_1 E k'(|u|)`: averaging over `ρ` instead of `|ρ| <= 1` cuts `K_c` from 242 to 11 at
     `c' = 1/3` and from 20 to 5 as `c' → 0` (n = 32). Changing `ε'` rescales `b` by `ϰ = s/s' ∈ [1-η, 1]`, so
     `F(ε') = F(ϰc'; g'/ϰ)`: the `ϰc'` change costs `ηc'^2 K_c` (its `c'(a-ρ)` part has mean 0: `a` is `S`-odd,
     `ρ` flip-odd, `ϰ` even under both), and `|g'/ϰ - g| <= ((1-η)^-2 - 1)|<û_b, g>|` moves
     `a, <d,g>, <h,g>/√n`, whose coefficients in `T_2 + T_3 + T_4` sum to `<= c'^2 k''(|ρ|)` (the bare `c'a` term
     has mean 0 at both: `a` is `S`-odd, `ϰ` `S`-even). So `K_ε = K_c + ((1-η)^-2-1)/η · G_1 E k''(|u|)`. Both are linear in `G_1`, so the window
     does not enter.
   - `E sup_r ||Ψ||² <= (1+γ√H_2)²/(1-2γ)²` and `E sup_r ||∂_r Ψ||² <= (α_0 + α_1√H_2)² = O(c²)` (Minkowski on the
     pointwise bounds, with `sup_r ||Db P_h|| <=` the main part plus `(1-η)^-2` times the rank-one part of
     item 3.7). This uses `||∂_γΨ|| <= ((1+X) + 6(1+γX)/ν)/ν`, `||ε'∂_ε'Ψ|| <= γ(1.5X + 1.5(1+γX)/ν)/ν`,
     `X = ||Db P_h||`, `ν >= 1-2γ`, and `||ε∂_ε Db|| <= 1.5||Db||`.

   **Mean products (proof).** Let `λ` be a lower bound on `λ(1)`, `μ̄ = sup_r μ_2(r)`, and
   `B_0 = √(n-1) max(1, (√μ̄/λ)^L) max(1, √μ_0/λ_0)/λ`. Conditioning on `F_j`, Schur gives
   `E[Ψ_j | F_j] = λ(r_j) I`. Also `E[Ψ^T Ψ | r] = μ_2(r) I`, so `E||Ψ_(j<-0)|| <= √(n-1) √μ_0 μ̄^((j-1)/2)`. Peel
   the last block: `|Λ_(j+1) - λ(1) Λ_j| <= sup_r|λ(r)-λ(1)| E||Ψ_(j<-0)||` for `j >= 1`, with `Λ_1 = λ(r_0)`.
   Summing the relative errors gives
   `Λ_a >= λ(1)^(a-1) λ(r_0)(1 - L sup_r|λ(r)-λ(1)| B_0) >= (3/4) λ(1)^(a-1) λ(r_0)` once the budget
   `L sup_r|λ(r)-λ(1)| B_0 <= 1/4`. The forward means `Λ_(m,L)(r)` (`r = r_m ∈ [1-η, 1]`) peel the same way, from
   `Λ_(m,m) = 1` with errors `<= drift √(n-1) μ̄^((k-m)/2)`, so `Λ_(m,L) >= (3/4) λ(1)^(L-m)`. So `C_Λ` and
   `B <= 2B_0` are finite, and `P(η Z* (1+B) > 1/2) <= 4 η² (1+B)² Σ_a E Z_a² = O(L c² η²) = O(ε²)`.

   **Theorem.** (P) holds (above). Take `n >= 4` (`n >= 5` truncated), `L >= L_*(n, ε_b)` and
   `ε <= ε_0(n, ε_b)` (free of L; values below), conditionally on an embedding with `r_0 >= 1 - √ε`. Let
   `G = {η Z* (1+B) <= 1/2}`. Then `P(G^c) <= C_1(n, ε_b) ε²` and `E[sup_(l<m) ||T_(m<-l)||² ; G] <= C_2(n, ε_b)`.
   So `P(sup > t) <= C_2/t² + C_1 ε² + P(r_0 < 1-√ε)` uniformly in L, with no `ε √L` condition. For the shipped
   one-sample embedding (`r_0² = m/(m+ε)`, `m = σ²|x|²χ²_n/n`), `P(r_0 < 1-√ε) = P(m < ε(1-√ε)²/(√ε(2-√ε)))` is
   `O(ε^{n/4})`, so `O(ε²)` for `n >= 8` (`embedding_probability`; 1.6e-48 at n = 16, ε = 1e-12, `σ|x| = 1`).
   An embedding ε below the stream ε only shrinks `{r_0 < 1-√ε}`, so the same bound holds (the `--stream-eps`
   runs keep it at 1e-12). At ε = 0, `G = Ω` and this is init-suffix item 2's bound.

   **C_2 (proof, 2026-10-29).** On `G`, `X <= 2 C_Λ S`. With `||T_(m<-l)|| <= 2X` (`r_l >= 1/2`) and Cairoli,
   `C_2 = 256 C_Λ² w μ_0 μ̄^(L-1)`. The mean products give
   `C_Λ <= (16/9) max(1, 1/λ_0) max(1, λ^-(L-1))`, and `E||Ψ_(L<-0)||² <= w μ_0 μ̄^(L-1)`, where `w = n - 1`
   (Frobenius, conditional `E[Ψ^TΨ | r] = μ_2(r) I`) or the adapted product factor (width-uniform section below).

   **Window truncation inside the theorem (proof, 2026-10-29).** As at ε = 0 (above), except:
   - *Read at `d_j`.* `B_j` asks `(W_a d_j)_i < ε_b^{1/4}` for the one active unit: a function of `ω_j` through `W_a`,
     free of `r_j` (ReLU patterns are scale-free), with `P(B_j) <= p_w = √(2/π) n 2^-n ε_b^{1/4}`.
   - *Radius chain.* The ω_j stay i.i.d. on `∩ B_j^c` (a product set) and `B_j` is also invariant under the frame
     rotations fixing `e_1` and `W_b -> QW_b`, so the Schur means, item 3.2's averages, the mean-product peeling,
     Cairoli over windows and the radius item 2 hold unchanged.
   - *Widening.* At `ε' = ε_b/r² <= (1-√ε)^-2 ε_b` the k = 1 part off `B_j` is `<= ε'^2 n⁴/(R³V²) <= (ε'/ε_b)² √ε_b n⁴/V²`
     (`R >= √ε_b`), the truncated moment widened by `(ε'/ε_b)²` as in (P). So every constant changes only through
     `truncated_moments` and `(1 - p_w)^-1` (`G_2, H_2` and with them `M_2–M_4, μ̄, μ_0, N², D², B_0`, the budget,
     `C_1`, `C_2`; `Λ_2, Λ_4` do not depend on `g`).
   - *Statement (`n >= 5`).* `P(sup > t) <= C_2^trunc/t² + C_1^trunc ε² + L p_w`, uniform in L except through
     `L p_w` (1.95e-7 per block at n = 16, 5.9e-12 at n = 32; ε_b = 1e-12).

   **Explicit ε_0 and the shipped 1e-12.** `C_1`, `C_2` and the conditions are explicit. The conditions are:
   - `ε <= 1e-3` (radius);
   - `λ, λ_0 > 0`;
   - `ℓ√(E N²) <= 1/2`;
   - the budget `L sup_r |λ(r) - λ(1)| B_0 <= 1/4` (it replaces the old `ηκ√n e^κ <= 1/4`).

   Then `P(G^c) <= 4η²(1+2B_0)² L E D²/(1-ℓ√E N²)²`. `ε_0` is the largest ε for which every condition holds on the
   given L range, found by bisection (`stream_eps_scan`). `L_*` is the first L from which every condition holds at
   1e-12. Every L <= 2000 is evaluated. Beyond it `stream_eps_tail` bounds all L at once (with `w = n - 1`): every
   per-block bound grows with c', and the L-weighted factors (`L(γ'-c')γ'`, `Lγ'^2`, `Lc'^2`, so `L·drift`,
   `L·E D²` and the exponents of `(√μ̄/λ)^L` and `μ̄^L λ^-2L`) are non-increasing in L, so their value at L = 2001
   bounds the rest. That value is within about 1% of the exact one there. The start block (`μ_0`, `λ_0`) falls
   with c too. Values
   (`python -m experiments.normalized_stream_constants`):

   | n | L_* | ε_0 over L >= L_* | ε_0 over L >= 256 | P(G^c) bound at 1e-12, L >= L_* | C_2, L >= L_* / L >= 256 |
   |--:|--:|--:|--:|--:|--:|
   | 16 | 16 | 8.8e-12 | 1.2e-11 | 0.79 (useless) | 2.6e17 / 2.2e17 |
   | 16, truncated | 16 | 1.9e-6 | 2.5e-5 | 1.1e-12 | 7.2e5 / 5.5e4 |
   | 32 | 16 | 2.1e-6 | 2.3e-5 | 1.2e-12 | 9.5e5 / 9.1e4 |
   | 64 | 16 | 1.9e-6 | 1.8e-5 | 1.8e-12 | 1.6e6 / 1.7e5 |
   | 128 | 16 | 1.6e-6 | 1.4e-5 | 3.3e-12 | 3.1e6 / 3.3e5 |

   (Before 2026-10-29: `ε_0` 6.0e-9–1.1e-8 over L >= 16, `P(G^c)` 3–9e-10, `C_2` 1e8–3e8.) So the shipped 1e-12
   satisfies the hypotheses at n >= 16 truncated and n >= 32 for every `L >= 16`, with a margin of 1.6–2.1e6×
   (from L = 256 on, 1.4–2.5e7×). The binding condition is still the budget at small L: at L = 16, n = 32,
   `B_0 = 40` (`√(n-1)`, `(√μ̄/λ)^L = 6`, the `c'^4M_4` terms at `c' = 1/3`) and `K_c, K_ε ≈ 11, 15`. The
   start block no longer binds (`μ_0 = μ̄ = 1.12`, `λ_0 = λ = .95`; with `r_0 >= 1/2` it gave `μ_0 = 83`).
   `B_0`'s Frobenius `√(n-1)` makes the margin fall slowly with n. At n = 16 untruncated the window's `e^{G_2/2}`
   leaves the `P(G^c)` bound useless; the truncation fixes it at a cost of `L p_w`. Not reached: an expectation
   bound on `G^c` (Cauchy–Schwarz needs `E sup ||T||⁴`, i.e. `E|Ãe|⁴ <= 1 + O(c'^2)`, which brings in `G_4`
   (window `∝ ε_b^{-3/2}`) and a fourth-moment version of the adapted chain), and ε of order one.

`--stream-eps` (shipped path with the residual's ε replaced; embedding and branch ε stay 1e-12; float64, seeds 0–2,
paired with the ε = 0 run on the same weights; `Δ` is the change of the interval sup):

| n | L | sup, ε = 0 | max(1 - r_j)/ε at 1e-12 | Δ/(sup ε), 1e-12 | 1e-6 | 1e-2 | 1e-1 |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 16 | 3.69 ± 1.49 | 1.06 ± 0.10 | 0.10 ± 0.27 | 0.10 ± 0.27 | 0.49 ± 0.24 | 0.33 ± 0.25 |
| 16 | 64 | 3.43 ± 0.50 | 0.75 ± 0.01 | 0.46 ± 0.90 | 0.46 ± 0.90 | 1.60 ± 1.82 | 1.07 ± 0.74 |
| 16 | 256 | 3.82 ± 2.77 | 0.62 ± 0.01 | 0.71 ± 1.10 | 0.71 ± 1.10 | -0.15 ± 1.65 | 1.38 ± 1.02 |
| 32 | 16 | 3.70 ± 0.80 | 0.98 ± 0.11 | -0.35 ± 0.62 | -0.34 ± 0.62 | 1.61 ± 1.83 | -0.27 ± 0.33 |
| 32 | 64 | 3.32 ± 0.58 | 0.72 ± 0.01 | 0.62 ± 0.13 | 0.62 ± 0.13 | 1.09 ± 0.35 | 0.55 ± 0.91 |
| 32 | 256 | 3.47 ± 0.82 | 0.60 ± 0.00 | 0.52 ± 0.35 | 0.51 ± 0.35 | -1.00 ± 1.60 | 0.06 ± 0.42 |
| 64 | 16 | 3.22 ± 0.52 | 0.89 ± 0.03 | -0.32 ± 0.16 | -0.32 ± 0.16 | -0.53 ± 0.74 | 0.19 ± 0.57 |
| 64 | 64 | 3.41 ± 0.97 | 0.70 ± 0.01 | 0.46 ± 0.60 | 0.46 ± 0.60 | 0.00 ± 1.31 | 0.50 ± 0.54 |
| 64 | 256 | 2.60 ± 0.21 | 0.59 ± 0.00 | 0.34 ± 0.16 | 0.35 ± 0.16 | 0.51 ± 0.37 | 0.61 ± 0.52 |

The radius defect is `ε/2m` (`m ≈ 1 - 2c + 2c²`, within the radius bound). The paired change of the sup is linear in ε
(1e-12 and 1e-6 agree to two digits) and O(ε) relative, up to 1.6ε in mean with seed sd ≈ ε. No growth from L = 16
to 256 is significant at any width or ε up to .1; a `√L ε` effect would grow 4× over that range. At n = 16 the means
rise (ε = .1: .33 → 1.07 → 1.38; 1e-12: .10 → .46 → .71), and with three seeds and sd ≈ 1 the `√L` alternative is not
excluded there. The shipped 1e-12 moves the
sup by about 1e-12 relative. Unconditionally, `P(r_0 < 1/2) = P(ms(W_e x) < ε/3) = O(ε^(n/2))`.

**Width-uniform constant (2026-10-28; proof, stream ε > 0 since 2026-10-29; (P_op) from init-suffix item 3.7).**
Item 2 needs only `E f(0,L)^2`, and the product bound of Huang, Niles-Weed, Tropp and Ward
(`docs/papers/products_random_matrices.md`,
Theorem 5.1, q = 2, `C_p = p - 1`) gives it without the Frobenius factor `n - 1`: for independent `Y_i` with `||E Y_i|| <= m` and
`(E||Y_i - E Y_i||^2)^(1/2) <= σ_i m`, `(E||Y_L...Y_1||_(S_p)^2)^(1/2) <= e^((p-1)v/2) d^(1/p) m^L`, `v = Σ σ_i²`,
`p >= 2`. On the i.i.d. moving-frame maps (`m = |λ|`, `d = n - 1`, `p = max(2, (2 log n / v)^(1/2))`) with item 2:
`E sup_(l<m) ||T_(m<-l)||^2 <= 16 max(1, λ^2L) exp(2 max((2 v log n)^(1/2), 2v))`.
(P_op): `E||Ã - λI||^2 <= κ c² λ²` and `λ^L <= e^κ`, κ free of L and bounded uniformly in `n >= n_0(ε)`
(item 3.7; `λ^L <= e^((1-c)^-2 Γ)` with `(1-c)^-2 Γ` far below κ), so `v <= κ` and the constant is
`exp(O((κ log n)^(1/2)))`: subpolynomial in n, which is all an exponent sees; no strong convergence or log-free
concentration is needed. It is numerically useless: the sampled `v = Σ_j ||Ã_j - λ(c)I||²/λ²` (`--init-only`, column
`operator_variance`, seeds 0–2; n = 256 at L = 64 seed 0 only) is 13.3 / 14.4 / 14.3 / 15.0 / 15.7 at L = 16 and
10.6 / 10.2 / 10.8 / 10.6 / 11.3 at L = 64 for n = 16 / 32 / 64 / 128 / 256 (seed sd ≤ 3.7, ≤ 0.9 from n = 64):
consistent with an n-uniform κ (the L = 16 row rises slowly) and 2–2.5× below the proved κ (26 / 20 at L = 64,
n = 32 / 128). It is
centred at the large-n `λ(c)`, not the exact mean; at the exact mean `v` is at most
`2(v_sampled + L (λ - λ(c))²/λ²)`. The bound beats `16(n - 1)` only once `log n > 8v`. A usable constant needs
strong convergence to the free multiplicative walk, which no result covers for ReLU factors.

*Stream ε > 0 (proof, 2026-10-29).* The radius chain makes the factors `Ψ_j = Ψ(r_j, ω_j)` dependent but
adapted. With `F_j = σ(ω_<j)`, `r_j` is `F_j`-measurable and `ω_j` is independent of `F_j`, so
`E[Ψ_j | F_j] = λ(r_j) I` (Schur) and `E[||Ψ_j - λ(r_j)I||² | F_j] <= sup_r E||Ψ(r) - λ(r)I||²`. The same paper's
Theorem 7.4 (adapted products) assumes almost-sure bounds; its proof needs only these conditional ones
(`docs/papers/products_random_matrices.md` 9b):
- `Z_j = λ(r_j) Z_(j-1) + (Ψ_j - λ(r_j)) Z_(j-1)`, whose second term has conditional mean 0 given `F_j`, so
  Proposition 4.3 (subquadratic averages, `E[Y|X] = 0`) applies;
- `E||(Ψ_j - λ(r_j)) Z_(j-1)||_p² <= E[E[||Ψ_j - λ(r_j)||² | F_j] ||Z_(j-1)||_p²]`.

Take `m_j = √μ̄ >= λ(r)` (start block `√μ_0`) and `σ_j² = sup_r E||Ψ(r) - λ(r)I||²/μ̄`. The second is item 3.7 at
step `γ'` with widened moments (`operator_variance`). Then `E||Ψ_(L<-0)||² <= e^((p-1)v) (n-1)^(2/p) μ_0 μ̄^(L-1)`,
with `v <= σ_0² + Lσ²`. This is bounded in L (`Lγ'^2 <= (1-η-c)^-2`) and uniformly in `n >= n_0(ε)`. So
`w = min(n-1, e^(2(2v log n)^(1/2)))` in `C_2` and, through `B_0` (`E||Ψ_(j<-0)|| <= (w μ_0 μ̄^(j-1))^(1/2)`), in
`C_1` and the budget: the stream ε > 0 theorem is width-uniform up to `n^{o(1)}` as well. It is just as useless
numerically: `v = 40 / 26 / 20` at L = 16 / 64 / 256 (n = 32; start block 2.5 / .40 / .08, the rest
`(L-1)σ²`), so `w = n - 1` for every width evaluated.

The naive coupling to the i.i.d. radius-1 chain `Ψ(1, ω_j)` (the stream ε = 0 block) costs `η√L`: `r_j` stays near
`1 - ε/(2m)` (merging only couples two ε > 0 chains), and the triangle inequality on the telescoped difference pays
`|r_j - 1| ||∂_r Ψ|| <= η D_j`, `D_j = O(c)` in L², per block. A martingale split of that difference may stay
uniform; not pursued. The adapted bound avoids the coupling.

Measured (`--suffixes`, shipped path, float64, exact `||T_{L<-0}||` and max over the L suffixes `||T_{L<-l}||`, not all
intervals; 6 seeds, n = 1024: 2 seeds, the third was OOM-killed; n = 1024 at L = 256 does not fit in memory). Endpoint
mean ± sd (ginibre null, same n, L, seeds):

| L \ n | 32 | 64 | 128 | 256 | 512 | 1024 |
|--:|--:|--:|--:|--:|--:|--:|
|64|2.94±.83 (2.41±.25)|3.29±.78 (2.67±.37)|2.87±.35 (3.06±.14)|2.96±.23 (2.98±.22)|3.14±.16 (3.05±.15)|2.98±.02 (3.03±.14)|
|256|3.19±.57 (2.41±.47)|2.55±.46 (2.55±.41)|2.71±.30 (2.73±.13)|2.70±.14 (2.90±.18)|2.92±.13 (2.89±.16)|n/a|

The max over suffixes exceeds the endpoint by a mean .27 / .11 at n = 32 (L = 64 / 256; worst seed .57 / .44) and by
≤ .03 at n ≥ 256 (worst seed ≤ .07). Regression on log2 n (all seeds), shipped endpoint per doubling of n (the null in
parentheses):

| fit | L = 64 | L = 256 |
|:--|--:|--:|
|n = 32–512|+.002 ± .060 (+.137 ± .030)|−.037 ± .053 (+.132 ± .038)|
|n ≥ 128|+.083 ± .057 (−.003 ± .038)|+.109 ± .059 (+.079 ± .046)|

The pooled fit is driven by the small-n excess (shipped above its null at n = 32–64 by 1–2.5 SE of the mean difference).
The null rises through n = 128 and is flat after. For n ≥ 128 a shipped slope up to about +.12 per doubling (about 20% over the
range) is not excluded; n = 1024 has 2 seeds, so its ±.02 is uninformative. The all-interval supremum at n = 256, L = 64
(`--init-only`, 3 seeds) is 3.06 ± .14 against ginibre 3.13 ± .07 (n = 512 all-interval not run: 20 min per seed at
n = 256 on 2 threads, ≈ 8× more at 512). The endpoint is therefore consistent with an n-uniform bound over n = 32–1024
(L = 64) and 32–512 (L = 256) but does not establish one.

### Trained weighted-insertion lemma (2026-10-25)

**Gauge.** `E_j = R_(j+1)^T A'_j R_j - A_j`, `R_j` the rotation of the plane of `(h_j, h'_j)` taking the initial to the
trained state; it leaves every product norm unchanged. The raw `A'_j - A_j` carries an `O(lambda)` per-block projection
mismatch that cancels only inside products.

**The premise `||E_j|| = O(lambda L^-1/2)` is false for the shipped ReLU block.** One unit flipping sign changes `D F_j`
by `+-b_i a_i^T` (operator norm about 1), so `||E_j||` is about `c` once any unit flips, at every `lambda`. At n = 64,
L = 64, two steps, three seeds, `lambda` = .005 / .05 / .5: flips per block .29 / 2.6 / 14.2 (proportional to
`n delta`, stream displacement RMS `delta` = .014 / .13 / .68); `max_j ||E_j|| sqrt L` = 2.8 / 3.6 / 4.8, mean
.41 / 1.59 / 2.63. `sum_j ||E_j||` grows like `L^0.4`: the coherent route fails at every `lambda`.

**Proof sketch (not a proof; its decoupling step (a) is refuted below for the suffix, cotangents and updates).** Split `E_j = C_j + c O_j + F_j + T_j`:
- `C_j`: `c Delta a`, `Delta W_b` and the no-flip part of `Delta W_a`; `O(lambda/L)` by Adam's entrywise step bound
  (Frobenius `<= n C_t lr`), so at most `K^2 sum ||C_j|| = O(t lambda)`.
- `c O_j`: terms linear in `W_b^j` at flip sets and inputs fixed by the rest (moved-input flips `sum_(i in S_j) +-b_i
  a_i^T`, `D(N o F)` at the moved input). They are odd in `W_b^j`, so centred up to (a): the rest depends on `W_b^j`.
  The sketch assumed that dependence is `O(c)`, costing `O(c^2 L) = O(1)`. For the init suffix and the earlier updates
  it is not (flip coupling, below: they fall more slowly than `O(c)`): ReLU patterns and Adam's sign-like step (shipped
  ε far below the gradient; at batch 1 the gradient is rank one, so whole rows flip) are Hölder-½ in their inputs. ReLU
  halves the exponent once more, so the suffix part of the sign average of `c O_j` is `O(c^(3/2))` per block and its
  triangle-inequality sum grows like `L^(1/4)`. It is odd in the downstream signs, so it may still cancel (fixed-n
  routes, below).
- `F_j`: flips selected by block `j`'s own update. Adam's first `W_a^j` step shifts pre-activation `i` by
  `-lr sign(b_i . u_j) ||h||_1 = O(c lambda)`, so `k = O(n c lambda)` units flip with `b_i` biased toward `u_j`; `b_i` and
  `a_i` are independent, so the selected mean `(n^-1/2 u_j/|u_j|)(O(eps n^-1/2) h_j/|h_j|)^T` is removed by the tangent
  projection. The fluctuation (`tau(F F^*) ~ c^3 lambda`) gives `O(L^-1/4 lambda^(1/2))` under (M2); units biased in
  both factors give `O(lambda)` in total. At fixed n, counting alone bounds `sum E||F_j||` by `O(n lambda)`.
- `T_j = P_(j+1)(R_(j+1)^T R_j - I)P_j (1 + O(c))`, `O(c lambda)` per block (`R_j = exp Omega_j`), so
  `K^2 sum ||T_j|| = O(L^1/2 lambda)` crudely. Summation by parts (`A_j = I + D_j`,
  `A_(>j) X A_(<j) - A_(>j+1) X A_(<j+1) = A_(>j+1)(D_(j+1) X - X D_j) A_(<j)`) telescopes every `Delta Omega_j` into two
  boundary terms of norm `O(lambda)` (Lean: `TensorEngine.StreamTransport.rotation_summation_by_parts`); the rest is the commutator `P_(j+2)[P_(j+1), Omega_(j+1)]P_j`, `O(c lambda)` and
  odd in `W_b^(j+1)`, `W_b^j` (the class of `c O_j`), plus the BCH remainder, `O(lambda^2)` in total. Its non-odd
  correction (`Omega_(j+1)`'s dependence on `W_b^j`) is `O(c^2 lambda)` per block only if the trained input's
  coupling is `O(c)`, which the flip coupling below does not settle: the same gap as (a).
- Width-first heuristic, if the centred parts were asymptotically free: `B_1 ~ K^2 t^(1/2)`,
  `t = c^2 sum_j tau(O_j O_j^*)`. For ReLU flips `tau(O_j O_j^*) ~ k_j/n ~ delta` (a flip's factor is
  `sqrt(n)/|F| = 1/RMS(F)`, 1.33–1.47: the mean recorded init branch RMS of `build_case`, n = 64, L = 16, 3 seeds),
  so `B_1 = O(lambda^(1/2))`, `B_r = O(lambda^(r/2))`; smooth activations give `O(lambda^r)`.

**Measured** (shipped α = ½ Adam path, float64, two steps, three seeds, three draws per seed for the random nulls;
`python -m experiments.normalized_stream_transport --insertion`). Step-2 `B_1` (max over intervals): trained mean ± sd
over seeds; nulls (they keep every `||E_j||`) mean ± sd over seeds and draws; `rotation` = `T_j` alone.

| n | lr | L | trained | sign | permuted | coherent | own | rotation (`sum ||T_j||`) | `sum ||E_j||` | `B_2` |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
|32|.005|16 / 64|.80±.16 / .62±.11|.76±.11 / .58±.11|.81±.19 / .59±.19|1.7 / 3.5|.18 / .15|.055 / .034 (.08 / .12)|1.4 / 2.4|.067 / .061|
|64|.005|16 / 64|.68±.10 / .55±.13|.71±.10 / .58±.15|.66±.08 / .57±.16|2.2 / 3.3|.18 / .08|.045 / .035 (.08 / .12)|1.9 / 3.3|.065 / .053|
|32|.05|16 / 64 / 256|2.35±1.26 / 1.51±.16 / 1.45±.45|2.09±.69 / 1.44±.25 / 1.42±.44|1.88 / 1.36 / 1.43|7.1 / 13.9 / 28.1|.68 / .41 / .26|.48 / .31 / .31 (.77 / 1.16 / 2.12)|6.3 / 10.9 / 19.6|.83 / .51 / .40|
|64|.05|16 / 64 / 256|1.70±.18 / 1.46±.42 / .88±.07|1.50±.13 / 1.27±.34 / .90±.09|1.52 / 1.34 / .82|6.5 / 12.8 / 20.5|.72 / .52 / .19|.40 / .33 / .24 (.78 / 1.17 / 1.92)|7.0 / 12.7 / 22.8|.61 / .43 / .23|
|32|.5|16 / 64 / 256|7.91±1.72 / 6.25±.43 / 6.46±1.61|4.58±1.30 / 3.24±.87 / 3.45±.55|6.66 / 5.37 / 5.83|12.6 / 18.9 / 57.6|2.7 / 1.4 / 1.4|1.78 / 1.29 / 1.43 (3.8 / 6.0 / 11.8)|12.0 / 20.3 / 40.3|10.0 / 8.3 / 9.0|
|64|.5|16 / 64 / 256|7.00±.87 / 6.75±2.77 / 4.77±.29|3.11±.24 / 2.93±.58 / 2.23±.24|6.16 / 5.70 / 4.40|8.8 / 21.0 / 34.3|2.4 / 1.4 / 1.0|1.49 / 1.33 / 1.11 (3.6 / 6.2 / 11.4)|11.5 / 21.0 / 39.2|9.3 / 8.4 / 5.5|
|128|.05|16 / 64 / 256|1.96±.02 / 1.02±.04 / 1.10±.15|1.72±.14 / .92±.09 / .96±.12|1.71 / .95 / 1.01|9.9 / 12.8 / 28.5|.88 / .34 / .23|.40 / .23 / .24 (.82 / 1.10 / 1.99)|7.8 / 13.5 / 25.8|.69 / .28 / .27|
|128|.5|16 / 64 / 256|7.65±.27 / 4.46±.26 / 5.41±.81|3.79±.37 / 2.25±.11 / 2.40±.23|6.50 / 4.10 / 4.92|11.8 / 16.8 / 42.4|2.2 / 1.1 / 1.1|1.50 / 1.07 / 1.13 (3.8 / 6.1 / 11.2)|11.9 / 20.6 / 39.3|10.4 / 5.2 / 6.7|

Permuted-null sd (lr ≥ .05, L = 16 / 64 / 256): n = 32 .61 / .23 / .42 (lr .05), 1.89 / .88 / 1.38 (lr .5);
n = 64 .10 / .38 / .06, .75 / 1.95 / .36; n = 128 .13 / .08 / .13, .27 / .27 / .54.
- `B_1` does not grow from L = 16 to 256 (n = 64, lr .05: slope −0.24; n = 128: −0.21 at lr .05, −0.13 at lr .5,
  not monotone: L = 64 → 256 rises by about one sd) while `sum ||E_j||` grows like `L^0.4` and the coherent control
  like `L^0.41`–`L^0.55`.
- At lr ≤ .05 trained exceeds the sign null in 10 of 13 cells, within 1.2 null sd except L = 16 at n = 64 (1.70 vs
  1.50 ± .13, 1.5 sd) and n = 128 (1.96 vs 1.72 ± .14, 1.7 sd): a small, consistent excess. It matches the permutation
  null. At lr .5 trained is about 2× the sign null and about the permuted null (a block-common component), not
  growing with `L`.
- Width (n = 32 → 64 → 128, L = 16 / 64 / 256): trained / sign is 1.12 / 1.05 / 1.02, 1.13 / 1.15 / .98,
  1.14 / 1.11 / 1.15 at lr .05 and 1.7 / 1.9 / 1.9, 2.3 / 2.3 / 2.1, 2.0 / 2.0 / 2.3 at lr .5; the block-common excess
  (trained − permuted, lr .5) is 1.3 / .9 / .6, .8 / 1.1 / .4, 1.2 / .4 / .5. Neither the ratio nor the excess moves
  with n beyond seed noise. That fits the width-first
  heuristic (`tau(O O^*) ~ delta` has no n factor at fixed `delta`), but n ≤ 256 shows no decay to confirm a limit.
- The rotation drift's `B_1` is lr-linear at small lr (.035 / .33 / 1.33 at n = 64, L = 64) and flat in `L`, while
  `sum ||T_j||` grows like `L^0.33`–`L^0.42` (L = 16 → 256), below the crude bound's `L^1/2`; the summation by parts
  predicts the flat `B_1`. The own part falls with `L`.
- At lr ≤ .05, `B_2 ≈ (0.10–0.30) B_1^2` (both max over intervals). `B_1`'s lr exponent at n = 64, L = 64 is .43
  (lr .005 → .05) and .66 (.05 → .5), against ½. At lr .5, `B_2 > B_1`, so `K + sum B_r` bounds nothing, although the
  products measured in the default `run_case` mode (table above) stay at 1.8–2.3.

**Flip coupling (measured 2026-10-28; `--flip-coupling [--control]`).** Two copies differ only by `W_b^j -> -W_b^j` at
`j = L/2` (an equally likely init), two Adam steps each at lr .05, seeds 0–2. Statistics: the init suffix change
`||R^T U^- R - U^+||_F / sqrt(n)`; the init cotangent ratio `RMS(R^T u^- - u^+)/RMS(u^+)` at block j's output (the cotangent through the suffix,
carried by the minimal rotation; at the input it would contain block j's own Jacobian, `O(c)` by construction); the ratio
`||ΔW^+ - ΔW^-||_F / ||ΔW^+||_F` of the earlier blocks' `W_a`, `W_b` updates (the step `a` is omitted); the ratio of
the trained input coupling `RMS(h'^+ - h'^-)` to the displacement `RMS(h'^+ - h)`. The control runs GELU for ReLU and
Adam with ε times 1e14 (at init ε is 110–370 times the mean and 7–16 times the largest gradient entry, so the step is
linear in the gradient to within 1/8): smooth, so without the Hölder-½ loss; it reads −½. Seed means at L = 16, 64,
256, 1024, then the log-slope from L = 64 to 1024 (L = 16 has c = ¼, outside the small-c regime): the difference of
the seed-mean logs over log 16, with SE from the two seed variances (three seeds each), and the shipped − control
difference in units of the combined SE:

| n | statistic | shipped | control | slope difference |
|--:|:--|:--|:--|--:|
| 32 | suffix change | .58, .46, .32, .15 (−.40 ± .03) | .52, .31, .18, .054 (−.63 ± .03) | 4.8 SE |
| 32 | cotangent ratio | .87, .50, .26, .16 (−.40 ± .03) | .76, .29, .17, .056 (−.60 ± .05) | 3.2 SE |
| 32 | update ratio | .92, .75, .46, .35 (−.27 ± .01) | .77, .37, .17, .087 (−.52 ± .07) | 3.6 SE |
| 32 | input ratio | .75, .52, .23, .15 (−.46 ± .03) | .71, .35, .16, .079 (−.52 ± .09) | 0.7 SE |
| 64 | suffix change | .54, .37, .22, .17 (−.28 ± .06) | .48, .23, .10, .053 (−.53 ± .05) | 3.3 SE |
| 64 | cotangent ratio | .65, .34, .24, .19 (−.21 ± .05) | .51, .22, .12, .055 (−.49 ± .04) | 4.6 SE |
| 64 | update ratio | .92, .62, .50, .40 (−.15 ± .04) | .63, .28, .18, .075 (−.47 ± .06) | 4.7 SE |
| 64 | input ratio | .74, .37, .31, .24 (−.13 ± .09) | .49, .26, .15, .070 (−.49 ± .07) | 3.1 SE |

The control reads −.47 to −.63: without the Hölder-½ loss the slope statistic reads about −½. The shipped suffix change,
cotangent and updates fall more slowly at both widths (L-slopes −.15 to −.40, 3.2–4.8 SE): (a) is refuted for them. The
trained input departs at n = 64 (3.1 SE) but not at n = 32 (0.7 SE): not refuted there.

**Fixed-n routes (2026-10-29; analysis, not a proof; `--second-order`, flip coupling's last two columns).**
- *Counting / Grönwall.* If `W_a^j` were independent of `(h_j, h'_j)`, Sheppard's formula would give
  `E|S_j| = n angle(h_j, h'_j)/π ≈ nδ/π` moved-input flips per block (δ the stream displacement RMS). Measured flips
  per block (they include `F_j`): seed means within 8% of nδ/π, within 3.5% from L = 1024 (n = 32 to L = 4096,
  n = 64 to L = 1024; lr .05 and .5; 3 seeds). They are Θ(nδ), not `O(ncλ)` (that is `F_j`). The data fit
  `||E_j|| ≈ c√k_j` (k_j flips): `sum_j ||E_j|| ≈ √(L k)` gives 165 and 49 against measured 144 (n = 32, lr .5,
  L = 4096) and 44.5 (n = 64, lr .05, L = 1024). So `sum ||E_j||` grows like √L (measured `∝ L^0.45`, n = 32, lr .05,
  L = 64 → 4096), and `K exp(K sum ||E_j||)` is never uniform in L at fixed λ. In the regime `nδ ≪ 1` (most blocks
  flip at most once) `sum ||E_j|| ≈ √L nδ/π`, so with δ = Θ(λ) (assumed; measured δ rises 5.7× for 10× lr) the bound
  holds only for `λ = O(n^-1 L^-1/2)`.
- *Second order over the block signs.* With `ξ_j` the sign of `W_b^j`, `X_j` the full-interval insertion terms and
  `Y_j = ξ_j X_j`: `E||sum X_j||_F^2 = sum_j E||X_j||_F^2 + sum_(j≠k) E[D_j D_k <Y_j, Y_k>]`, where `D_j` is the half
  difference in `ξ_j` (Walsh). The diagonal is `O(nδ)` (`||X_j||_F^2 ≈ c^2|S_j|` up to transport factors). A bound of
  the mixed terms through norms of sign derivatives needs `||D_k Y_j||`. A threshold membership changes on a window
  as wide as the input change η, so an η change moves about `nη/π` memberships. Even at the best case `η = O(cδ)`,
  `||D_k Y_j|| ≈ c^(1/2)||Y_j||` and the pair sum is `√L nδ`. Measured on the shipped path under one remote flip
  (the metric is `2 D_k`):
  - the earlier blocks' `||E^+ - E^-||_F/||E^+||_F` is .70 / .51 / .43 at n = 32 and .62 / .56 / .52 at n = 64
    (L = 64 / 256 / 1024, 3 seeds; L-slopes −.17 ± .07 and −.07 ± .08). That decays no faster than the `c^(1/2)` best
    case, so norm-based bounds grow at least like √L;
  - their flip-set change `|S^+ xor S^-|/|S^+|` is .19 / .27 at L = 1024 (n = 32 / 64), against an input coupling
    `RMS(h'^+ - h'^-)/δ` of .15 / .25, as the threshold window predicts;
  - the updates change by .35 / .40 and the cotangent by .16 / .19 (interpretation: Adam's sign, Hölder-½ in the
    cotangent, drives the insertion change).

  Heuristic: mixed derivatives of a threshold are as large as first ones (same window), so higher Walsh orders do not
  converge either. Matrix Efron–Stein needs `sum_j ||D_j Z||^2 = O(1)` with
  `D_j Z = Ē_j Y_j + sum_(k≠j) ξ_k D_j Y_k` (`Ē_j` the `ξ_j`-average), which fails by the same factor even under
  random signs. De la Peña–Montgomery-Smith decoupling covers U-statistics with kernels `h_jk(X_j, X_k)`, but
  `<X_j, X_k>` depends on every block's variables, not only on blocks j and k. So the norm-based second-order bounds
  (sign-derivative norms, matrix Efron–Stein, decoupling) do not close (a). Hypercontractivity / noise-sensitivity
  arguments and a direct second-moment computation are not ruled out; exchangeable pairs: below.
- *Measured cancellation.* The cross ratio `sum_(j≠k)<X_j, X_k>_F / sum_j ||X_j||_F^2` against independent block-sign
  nulls (20 draws per seed; null mean 0, per-seed null sd .06–.17 at n = 32, .03–.11 at n = 64). n = 32, step 2,
  mean ± sd over 3 seeds:

  | lr | L | `B_1` full | diagonal | cross ratio | `sum ||E_j||` | flips/block (nδ/π) |
  |--:|--:|--:|--:|--:|--:|--:|
  |.05|64|1.20±.27|5.7±2.2|−.01±.10|10.9|1.42 (1.32)|
  |.05|256|1.34±.44|6.8±3.3|.03±.11|19.6|1.28 (1.30)|
  |.05|1024|1.01±.22|3.4±1.5|.17±.12|36.3|1.18 (1.16)|
  |.05|4096|1.05±.17|3.9±1.5|.02±.03|69.5|1.15 (1.15)|
  |.5|64|5.37±.90|30.7±17.2|2.41±.51|20.3|6.95 (6.79)|
  |.5|256|6.08±1.56|42.2±16.1|1.83±.60|40.3|7.46 (7.13)|
  |.5|1024|4.60±1.52|21.5±9.4|2.34±1.15|74.5|6.82 (6.62)|
  |.5|4096|4.67±.64|24.3±9.3|2.26±.36|144.1|6.65 (6.44)|

  n = 64 (L = 64 / 256 / 1024, step 2): `B_1` full 1.39 / .82 / .93 (lr .05) and 6.51 / 4.44 / 4.56 (lr .5); cross
  ratio .08 / .04 / .04 (lr .05) and 2.39 / 2.20 / 2.48 (lr .5).

  At lr .05 the cross ratio is a small positive excess (3-seed means .02–.17 over both widths, per-seed z −1.2 to 4.1);
  at lr .5 it is 1.8–2.5 (interpretation: a block-common component). The trained supremum over all intervals
  (`run_case`, n = 32, L = 1024, 3 seeds) is 2.85 ± .53 at init, 2.76 ± .50 after two steps at lr .05 and 1.76 ± .08
  at lr .5 (L = 256: 3.47 / 3.55 / 2.37). None of the cross ratio, full-interval `B_1`, diagonal and trained supremum
  grows with L at fixed n (full interval to L = 4096, all intervals to L = 1024), while `sum ||E_j||` grows 6.4×
  (lr .05; 7.1× at lr .5): no counterexample.
- *Exchangeable pair (2026-10-29; coupling and identity proved; the bootstrap's hypothesis contradicted by
  measurement: `G_j` at j = L/2 falls like −.36 ± .04 against −.57 ± .07 with GELU, 6 seeds, 2.7 SE;
  `--rotation-coupling`).* Chosen over the other two routes: Bonami's inequality compares moments within one Walsh
  level and does not make the level-2 mass small, and after one step the signs of `ΔW` come from the whole backward
  pass, so a direct expansion of `E||sum X_j||^2` is the mixed sum itself. A pair turns it into first differences.
  - *Rotation coupling (proof).* For block j let `h^±` be `h_(j+1)` with `±W_b^j` and `R` the minimal rotation
    `h^+ → h^-` (never antipodal for c < ½). `T_j`: `W_b^j → -W_b^j`, and `W_a^m → W_a^m R^T`, `W_b^m → R W_b^m`
    (m > j), `W_out → W_out R^T`. `R` depends on `W_b^j` only through the pair `{h^+, h^-}` and becomes `R^T` after
    `T_j`, so `T_j` is an involution; given the earlier weights `R` is fixed and the later Gaussians are rotation
    invariant (steps are 1 at init), so `T_j` keeps the init law. A later block has
    `Φ(Rh; W_a R^T, R W_b) = R Φ(h; W_a, W_b)` (RMS norms are rotation invariant), so the loss is unchanged, the later
    init states, cotangents and tangent maps are exactly R-conjugated and no later ReLU pattern changes: the init
    couplings that refuted (M1) under a plain flip vanish, and at init only block j's map changes
    (`R^T A_j^- - A_j = O(c)`). Trained points are not equivariant: Adam's stream-coordinate operations (`sign(h)` in
    `ΔW_a`, `sign(q)` in `ΔW_b`, the step's coordinatewise gradient) do not commute with `R`, and block j's branch
    moves the earlier cotangents by O(c).
  - *Identity and bootstrap (proof).* With `X~_k = R^T (X_k ∘ T_j)` (pairings are frame invariant),
    `X~_j = -X_j + Δ_j`, `G_j = sum_(k≠j)(X~_k - X_k)` and `S = sum X_k`, `E<X_j, S> = E<X~_j, S~>` gives
    `E||S||^2 = sum_j E||X_j||^2 - ½ sum_j E<X_j, Δ_j + G_j> + ½ sum_j E<Δ_j, S~>`. With L² norms `x_j, d_j, g_j`,
    `m = ||S||`, `D = sum x_j^2`, c = L^-1/2 (so `c sum x_j <= c √(L D) = √D`): if `d_j <= β c x_j` and
    `g_j <= γ c (m + √D)`, Cauchy–Schwarz gives `m^2 <= (1 + β/2 + γ/2) D + ½(β + γ) √D m`, so `m <= C(β, γ) √D`
    uniformly in L (per interval alike, m the maximum over intervals).
  - *Measured* (shipped path, one Adam step, n = 32, j = L/2, 3 seeds; seed means at L = 64 / 256 / 1024 and the
    log-slope 64 → 1024 ± SE from the two endpoint seed variances, about 3 Welch dof). Over `||S||_F`: `G_j`, its
    algebraic part (the sub-interval insertion sums times `R^T A_j^- - A_j`; all of `G_j` if every other map and
    perturbation were conjugated) and the rest; `f = sum_(k≠j) |S_k^+ xor S_k^-| / sum_(k≠j) |S_k^+|`, the flip-set
    change over all blocks but j (the flip-coupling probe counts the earlier blocks only); the trained input change
    at block j over its displacement; the earlier blocks' update change.

    | Adam, activation | lr | `G_j` | algebraic | rest | `√f` | input | updates |
    |:--|--:|:--|:--|:--|:--|:--|:--|
    | shipped, ReLU | .05 | .65 / .32 / .24 (−.36 ± .04) | .27 / .14 / .055 (−.58 ± .08) | .60 / .29 / .23 (−.34 ± .06) | .58 / .32 / .25 | .29 / .13 / .062 (−.56 ± .07) | .58 / .38 / .26 (−.28 ± .05) |
    | shipped, ReLU | .5 | .43 / .29 / .15 (−.37 ± .05) | .27 / .15 / .055 (−.57 ± .06) | .33 / .24 / .15 (−.29 ± .06) | .50 / .34 / .24 | .30 / .13 / .064 (−.56 ± .07) | same |
    | linear, ReLU | .05 | .47 / .34 / .19 (−.33 ± .07) | .28 / .14 / .052 (−.60 ± .07) | .39 / .32 / .18 (−.29 ± .07) | .47 / .37 / .24 | .25 / .14 / .062 (−.51 ± .10) | .28 / .14 / .059 (−.56 ± .10) |
    | linear, GELU | .05 | .41 / .20 / .10 (−.51 ± .11) | .27 / .13 / .068 (−.50 ± .08) | .32 / .14 / .065 (−.57 ± .13) | — | .34 / .14 / .073 (−.55 ± .14) | .34 / .14 / .074 (−.55 ± .12) |

    "Linear": the flip-coupling control's linear-response Adam (`--linear-adam`; `--gelu` swaps the activation,
    `--control` does both). The first step's direction is free of lr, so the update change is the same at both lrs.
    With GELU, `f` counts sign changes of pre-activations, which are not thresholds there and do not enter `G_j`.
  - Isolation (6 seeds, L = 64 → 1024, slope of the rest; difference in Welch SE, 12–13 dof):

    | | ReLU | GELU | difference |
    |:--|--:|--:|--:|
    | shipped Adam | −.34 ± .04 | −.61 ± .07 | 3.2 SE |
    | linear Adam | −.29 ± .05 | −.61 ± .08 | 3.3 SE |

    Swapping Adam at a fixed activation changes nothing (ReLU −.34 / −.29, GELU −.61 / −.61), although the shipped
    sign step leaves the updates Hölder-½ (−.30 ± .04 with ReLU, −.29 ± .04 with GELU, against −.58 / −.57 with linear
    Adam): the root that binds comes from the ReLU flip sets. The algebraic part, the trained input change and `f`
    fall like c in all four (−.52 to −.59): the coupling makes the init-level and trained-input dependence Lipschitz
    (measured).
  - *Mechanism (heuristic).* An input change ι moves about nι/π memberships (Sheppard), so `f ∝ c`, and each changed
    flip is an O(c) rank-one term with its own sign, so `||G_j|| ≈ √f ||S|| ∝ c^(1/2)` and the bootstrap's
    `sum_j x_j g_j` grows like `L^(1/4)`. Measured: the rest is `≈ √f` at lr .05 (about .65 `√f` at lr .5, where the
    block-common component inflates `||S||`), but its slope −.34 ± .04 is about 2 SE steeper than −¼, so the
    asymptotic exponent is not pinned down. The oddness defect `d_j / x_j` (block j's own flip set, the same root)
    is too noisy at one block per seed to read (−.37 ± .30). A plain flip gives `G_j` 1.28 / 1.07 / .82 (−.16 ± .03).
  - So the pair does not close (a) through norms either. By the identity it reduces the open core to signed sums:
    `sum_j E<X_j, Δ_j + G_j>` and `sum_j E<Δ_j, S~>` of size `O(D + √D m)`, i.e. the flips changed by `T_j` correlate
    with `X_j` (and `S~`) only at `O(c x_j m)` per block: a correlation bound where Cauchy–Schwarz loses `L^(1/4)`.

**Status (2026-10-28).**
- *Exponents.* The α = ½ exponents enter through `|h'_m - h_m| <= K sum_l |own_l|` along the interpolation (Duhamel),
  with K free of depth at each width. A K growing subpolynomially in width changes no exponent, and the width exponent
  at fixed depth is a vector (Tensor Programs) statement needing no operator norm, so (M2)'s log-free, width-first form
  is not needed: `sqrt(log n)` (matrix Khintchine, matrix Freedman) or `exp(O(sqrt(log n)))` is enough.
- *What transport gives.* (b), the trained transport along the interpolation, gives the depth-uniform `O(λ)` upper bound
  on the response at Θ(1) λ. A Θ(1), linear response at Θ(1) λ needs a second-order bound (at lr .5, `B_2 > B_1` above)
  or the engine's non-cancellation assumptions: open. Init transport alone justifies only the λ → 0 slope at fixed L:
  Adam's direction is free of λ and later gradients converge as λ → 0 (ReLU gradients are continuous at a.s. every
  init), so the slope is `sum_l T_(m<-l+1)(θ_0) ∂Φ_l D`, but the `o(λ)` remainder need not be uniform in L.
- *Pre-normalisation RMS (lemma; a sufficient condition, not checked by the engine).* Assume a normalised branch
  (`rms(u) <= 1`), stream ε = 0 (`rms(h) = 1`), a step `a` starting at 1 without decay, and Adam with lr `λ c` on `a`
  (the shipped α = ½ arm). One Adam step moves a coordinate by at most `C_A(s) lr`,
  `C_A(s) = (1-β1)/(1-β1^s) ((1-β2^s)/(1-β2))^(1/2) Σ_(k<s) (β1/β2^(1/2))^k` (1, then 1.414 at β = (.9, .99); sum 2.414 at
  t = 2), so `max |s_i| <= c(1 + λ c Σ_(s<=t) C_A(s))` at every interpolation point, and
  `rms(y) >= (1 - max|s_i|) - max|s_i| >= 1/2` once `c(1 + λ c Σ C_A) <= 1/4`. It fails for L <= 16 or large λ, and for
  stream ε > 0 it needs the radius bound at trained points (not redone), so the clause stays in the assumption.
- *Branch RMS.* Its minimum over L blocks fails at fixed n (`n >~ log L`), but it enters each block's own change once,
  so the assumption now asks only for its block average.

**Open.** (b) at fixed n, uniformly in L: (M1) is refuted (flip coupling). Fixed-n counting, the norm-based second-order
bounds and the exchangeable-pair bootstrap all lose the threshold square root: the rotation coupling makes the
trained-input dependence Lipschitz (measured), but the moved-input flip sets change in proportion and each changed flip
is an O(c) rank-one term of its own sign, so their L² change is `c^(1/2)`, not c (heuristic; measured L^-0.34 at one
block, against L^-0.61 with GELU; fixed-n routes, above). What is needed is a signed bound (the pair form of the
cancellation of `E[D_j D_k <Y_j, Y_k>]`): the flips changed by `T_j` correlate with `X_j` only at `O(c x_j m)`.
Martingale inequalities (matrix Freedman; the noncommutative Burkholder inequalities of Pisier–Xu and Junge–Xu) need a
filtration, and the insertion series has none (each term depends on its prefix and its suffix). The product bound's
adapted version (`docs/papers/products_random_matrices.md`, Theorem 7.4) needs each factor measurable with respect to a
filtration in depth, but backprop makes every trained factor depend on the later blocks. A route without the sign
expansion is *robust transport*: bound the init weights' Jacobian products along every pseudo-orbit whose per-block
weights stay in Adam's step box (`|ΔW|_max <= C_t lr`). Adam always stays in that box, so this is a property of the init
alone. It meets the same moved-input flips, now placed adversarially, and is unproved. Also open: a proof for the
base-lr interval (measured below); n > 256. n ≤ 256 shows no trend in `B_1` at L ≤ 64: consistent with, not evidence
for, a width-first limit.

**n = 256** (step 2, `B_1` max over intervals, mean ± sd over 3 seeds; nulls over seeds and draws; L = 256 not run: about
4 h per seed from the L² interval cost, L = 16 took 1 min):

| lr | L | trained | sign | permuted | coherent | own | rotation | `sum ||E_j||` | `B_2` | flips/block |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
|.05|16|1.86±.37|1.69±.29|1.72±.26|9.4|.82|.39|8.9|.69±.15|13.1|
|.05|64|1.31±.18|1.18±.10|1.21±.14|17.4|.37|.32|14.9|.38±.07|10.6|
|.5|16|7.46±1.08|3.56±.66|6.09±.89|11.0|2.4|1.5|12.2|10.1±1.9|61.3|
|.5|64|6.18±1.16|2.68±.16|5.53±.93|18.1|1.3|1.2|21.1|8.2±2.5|55.6|

Trained / sign is 1.10 / 1.11 (lr .05) and 2.1 / 2.3 (lr .5), as at n = 32–128; `B_1` at lr .5, L = 16 is 7.9 / 7.0 / 7.7 / 7.5
for n = 32 / 64 / 128 / 256, flat. `sum ||E_j||` grows with n (lr .05, L = 16: 7.0 / 7.8 / 8.9 for
n = 64 / 128 / 256), `B_1` does not.

**Base-lr interval** (`--series --series-order 4`; n = 64, 5 seeds, steps 1-4 of the shipped Adam path, trained maxima over
intervals (step 3 omitted from the table, in between); cells are `B_2/B_1` (sd over seeds) `/ B_3/B_2 / B_4/B_3`; log grid .05-.5):

| step | L | .05 | .089 | .158 | .281 | .5 |
|--:|--:|:--|:--|:--|:--|:--|
|1|16|.23 (.04) / .17 / .11|.31 (.04) / .24 / .19|.43 (.05) / .32 / .26|.64 (.04) / .45 / .33|.99 (.08) / .67 / .49|
|1|64|.21 (.01) / .16 / .13|.29 (.02) / .22 / .19|.41 (.03) / .30 / .25|.60 (.07) / .45 / .35|.93 (.13) / .65 / .51|
|2|16|.33 (.04) / .25 / .20|.45 (.05) / .33 / .25|.69 (.04) / .47 / .35|.95 (.06) / .65 / .47|1.32 (.08) / .91 / .65|
|2|64|.30 (.02) / .22 / .20|.41 (.02) / .31 / .26|.61 (.08) / .45 / .37|.88 (.08) / .63 / .51|1.27 (.17) / .89 / .70|
|4|16|.48 (.05) / .35 / .26|.69 (.03) / .48 / .36|.95 (.07) / .65 / .47|1.25 (.08) / .88 / .64|1.64 (.10) / 1.14 / .82|
|4|64|.44 (.02) / .34 / .27|.63 (.07) / .47 / .37|.87 (.08) / .63 / .51|1.18 (.11) / .86 / .68|1.65 (.21) / 1.21 / .94|

- *Ratios fall with degree* (`B_2/B_1 > B_3/B_2 > B_4/B_3` in every one of the 40 (L, step, lr) seed-mean cells at n = 64, the ratio of consecutive ratios .67-.92), so `B_2/B_1` is the binding ratio; that they keep falling beyond r = 4 is not measured (r ≤ 4 only).
  At lr .5, step 4, L = 64, `B_1..B_4` = 9.3, 15.6, 19.1, 18.1: the sum is still growing at r = 4.
- *Range where `B_2/B_1` < 1* (log-log interpolation in lr; the second figure uses mean + 2 seed
  sd): L = 16 / 64, step 1: > .5 / > .5 (.42 / .41); step 2: .31 / .35 (.25 / .27); step 3: .23 / .26 (.18 / .18);
  step 4: .18 / .21 (.14 / .15). The limit falls like `t^-0.80` (L = 16) / `t^-0.74` (L = 64) from step 2 to 4 (`B_2/B_1` fits
  `lr^0.60 t^0.51`; steps 2-4 `t^0.48`), so a fixed lr leaves the range after finitely many steps (expected, as the Adam
  displacement grows like `lr t`; not tested beyond step 4). At lr ≤ .09 and four steps all measured ratios are ≤ .70 (L = 16: .69 ± .03).
- *Widths.* n = 128, L = 16 (3 seeds): ratios within about 1 sd of n = 64 (crossings .46 / .29 / .22 / .18 at steps 1-4); n = 128,
  L = 64 at lr .158 (3 seeds; other lrs not run, about 25 min per cell on the loaded box): .35 / .52 / .69 / .78 for
  steps 1-4, against .41 / .61 / .77 / .87 at n = 64, about one sd lower (L = 64, lr .158 only).
- *Null.* `B_2/B_1` at step 2, L = 16, n = 64 (3 seeds × 3 draws; trained / sign / permuted) is .36 ± .01 / .32 ± .04 /
  .34 ± .04 at lr .05, .70 / .49 / .61 at lr .158 and 1.34 / .68 / 1.10 at lr .5, so at lr .05 the ratio is the null's
  (set by the norms `||E_j||` alone) and above it the trained excess over the sign null (itself below 1 up to lr .5)
  is the block-common component of the lr .5 `B_1` table.
- *Truncated series against the product.* With `K` the initial and `P` the trained product norm (max over intervals,
  `run_case`'s statistic; `K` 2.6-4.5 over seeds), `P < K + B_1 <= K + sum_(r<=4) B_r` in every cell and seed (per-seed
  max of `P/(K + sum B_r)` .76 at lr .05, step 1, L = 64, of `P/(K + B_1)` .81), which proves nothing (the sum stops at
  r = 4) and is very loose where the ratios exceed 1 (lr .5, step 4, L = 64: `P` 1.65 against 65, as `P` falls with lr
  and steps while `B_r` grows), so it is not violated but uninformative there.
- *Status.* Inside the ranges above (n = 64-128, L = 16-64, steps ≤ 4, and lr below the crossings above) `B_2/B_1` < 1
  and the ratios fall through r = 4.

## The L^-1/2 score read at α = ½ is real (2026-10-25)

`deep_transformer(stream="normalized", branch_scale=L^-1/2)`, Adam: the derived gains (q init/lr 1, k L^-1/2) leave
`scores` at L^-1/2 and `probs` degenerate. That is one corner of a forced tradeoff, not a gauge artifact.

1. *Split gauge, product not* (proof; conformance `tests/test_half_depth_scores.py`). Scores see the gains only
   through g_q ⊙ g_k. By the Adam scaling identity (W = sV: lr × s, ε / s, weight decay / s, so lr·wd fixed),
   (g_q, g_k) → (c g_q, g_k / c) leaves training unchanged; the engine's L^-1/4 split transforms all four, and its
   logits after 3 steps (decay 0.1, d_model 16, L = 9) match the derived split to 1.8e-15 (unit
   gains: 0.51). The product sets the
   score scale, softmax is not scale-invariant. Without q/k norms the L^-1/2 lands on W_k.
2. *Input-independent bound* (proof). RMSNorm gives |q̂|, |k̂| ≤ √d_h, so |s| ≤ m d_h max_c |g_q,c g_k,c| for every
   input (m = d_h^-1/2, so m d_h = 4 here); Adam's bounded per-coordinate step gives max|g_q g_k| ≤ L^-1/2 (1 + C η₀ t)². So
   scores reach Θ(1) only after t ~ L^1/4 steps (derived, not measured), never in Θ(1) steps.
3. *Forced tradeoff, no dominance* (sketch). Engine rows, not independently derived: with the L blocks' own changes
   coherent, each block's own change pre-multiplier (`res_attn_norm`, before × L^-1/2) is ≤ L^-1/2; through the value
   path (no cancellation) and the softmax Jacobian (Θ(1) at a fixed key count, off its row-constant kernel) so are own
   Δprobs and own Δscores. Nondegenerate scores are then Θ(1) by init (q/k lazy); non-lazy scores are ≲ L^-1/2, so
   degenerate (by 2). Both corners linearise the learned change; derived learns the score map at its own scale, unit
   gains keep a Θ(1) random pattern that moves Θ(1) with the stream drift.
4. *Choice.* non_lazy fails for the branch interior at both corners (the checked witness), so enforcement falls back
   to the upstream-first order: W_q's lr first, then the gain product shrinks. A convention, not a derived priority;
   the witness is not the tradeoff of 3. `desiderata=("nondegenerate",)` alone attains the unit-gain corner since the term splits (findings
   2026-10-26).

Measured (`experiments/half_depth_scores.py`, float64, d_model 64, T 8, base lr 0.01, seeds 0-2, mean, seed sd ≤ 13%;
RMS over the mask's support; nulls average 8 draws per corner). L = 4/16/64/256:

| statistic | derived | unit gains |
|:--|:--|:--|
| RMS(probs − uniform), init / null softmax(cZ), c = score RMS or 1 | .080/.086, .040/.044, .021/.023, .011/.011 | .15/.16 at every L |
| own Δscores, 3 steps | .62, .31, .17, .081 | .68, .36, .20, .098 |
| own Δprobs, 3 steps (the null softmax(s₀ + cZ) − softmax(s₀), c = own Δscores, is 0.7-0.8× of it) | .13, .068, .037, .018 | .14, .082, .048, .024 |
| own Δprobs − J Δscores, relative | .30, .15, .076, .037 | .42, .21, .12, .061 |
| drift Δprobs (rerun at step-0 q/k params − init), 3 steps | .060, .030, .016, .0078 | .11, .11, .12, .12 |

Own change: the trained score path minus the same path rerun with step-0 parameters on the trained stream. Init
deviation is within ~15% of its null at both corners. Own Δscores and Δprobs halve per 4× depth at both corners and
their linearisation residual falls with them (still .30/.42 at L = 4): linear for L ≥ 64; the L^-1/2 reading rests
on halving over four depths, not a fit. The drift is what
separates the corners. At L = 256 the score RMS grows 1.49× in 3 steps while the gain product grows 1.06×: the growth
is q̂·k̂ alignment, inside item 2's bound (4 × .066 = .27, ~3× slack); this is not a tightness test.

## Attention blocks: transport measured (2026-10-29)

`experiments.normalized_stream_attention` runs the transport probe on `deep_transformer(stream="normalized",
branch_scale=L^-1/2)` through `GraphModel` / `EngineOptimizer`: Adam (betas .9/.99, base ε `validate.BASE_EPS`), all
parameters trained, cross-entropy on one sequence of T = 4 random tokens, float64, d_model 32 / 64 (heads grow,
head_dim 16, base d_model 32). The derivation must report exactly its expected issues: the softmax's L^-1/2 score read
in the derived corner (section "The L^-1/2 score read at α = ½ is real"), none in the unit corner.

Each residual (attention, then MLP) is one block: 2L blocks, each with init step c = factor × step parameter
= ½ L^-½, read from the model (constant over channels at init; the probe raises otherwise). The stream is (T, d)
normalised per token, a product of T spheres, so each block Jacobian (one batched JVP) is restricted by
`I - blockdiag_t(u_t u_tᵀ)`; the MLP probe's flattened `_tangent` would keep T − 1 radial directions.
`tests/test_normalized_stream_attention.py` checks the projection, the Jacobian against autograd, and `sup` on the
shipped L = 2 maps against brute-force SVD.

`sup` is the exact maximum over all intervals (Lanczos norm); `suffix max` = max_l ||T_(2L<-l)|| is a lower bound
(per run `sup` / `suffix max` <= 1.14 at lr .01, 1.28 at lr .1, 1.21 in the unit corner). Branch and
pre-normalisation RMS are minima over blocks and tokens. Nulls: the MLP probe's `null_maps` on R^(T(d-1)), blocks
((1-c+cξ)I + cG)/√(1-2c+2c²) in residual order, at each residual's init step (`ginibre`, c = ½ L^-½) or held at its
L = 4 value ¼ (`fixed_step`, the α = 0 positive control; the two coincide at L = 4). The null's c is a scalar where
the model's is a learned per-channel step, and it ignores token structure: a calibration scale, not a model of
attention. At L = 256 the nulls report suffix max.

Seeds 0–2, mean ± sd. Derived corner, base lr .01:

| n | L | sup init / step 1 / 2 | suffix max init / 2 | null ginibre | null fixed_step | min branch RMS attn / mlp (init) | min pre-norm RMS (init) |
|--:|--:|:--|:--|--:|--:|:--|--:|
|32|4|3.80 ± 0.64 / 2.91 ± 0.11 / 2.71 ± 0.20|3.73 ± 0.56 / 2.63 ± 0.14|2.42 ± 0.17|2.42 ± 0.17|0.39 ± 0.02 / 0.31 ± 0.03|0.72 ± 0.02|
|32|16|3.05 ± 0.42 / 2.84 ± 0.22 / 2.63 ± 0.19|3.05 ± 0.42 / 2.51 ± 0.11|2.38 ± 0.11|4.27 ± 0.44|0.41 ± 0.09 / 0.30 ± 0.02|0.83 ± 0.01|
|32|64|2.81 ± 0.27 / 2.54 ± 0.23 / 2.35 ± 0.24|2.74 ± 0.24 / 2.25 ± 0.21|2.33 ± 0.20|9.62 ± 4.27|0.42 ± 0.03 / 0.27 ± 0.01|0.91 ± 0.00|
|32|256|3.38 ± 0.56 / 2.97 ± 0.36 / 2.74 ± 0.34|3.18 ± 0.60 / 2.62 ± 0.39|2.28 ± 0.20|9.65 ± 5.51|0.31 ± 0.01 / 0.22 ± 0.02|0.95 ± 0.00|
|64|4|4.13 ± 0.37 / 3.46 ± 0.32 / 3.07 ± 0.47|4.03 ± 0.35 / 3.03 ± 0.45|2.43 ± 0.11|2.43 ± 0.11|0.49 ± 0.02 / 0.47 ± 0.03|0.71 ± 0.01|
|64|16|3.21 ± 0.53 / 2.85 ± 0.31 / 2.59 ± 0.27|3.18 ± 0.53 / 2.51 ± 0.40|2.28 ± 0.05|4.04 ± 0.26|0.45 ± 0.07 / 0.42 ± 0.07|0.84 ± 0.01|
|64|64|2.98 ± 0.15 / 2.80 ± 0.25 / 2.64 ± 0.25|2.95 ± 0.10 / 2.58 ± 0.29|2.22 ± 0.07|6.84 ± 1.25|0.45 ± 0.00 / 0.32 ± 0.08|0.92 ± 0.00|
|64|256|not run (O(L²) norms)|2.99 ± 0.28 / 2.54 ± 0.08|2.20 ± 0.02|15.77 ± 7.35|0.37 ± 0.02 / 0.30 ± 0.03|0.96 ± 0.00|

**Level.** The shipped init norms sit above the matched ginibre null. Suffix max / null at L = 16 / 64 / 256 is
1.29 / 1.18 / 1.39 for n = 32 and 1.40 / 1.33 / 1.36 for n = 64. After two steps it is 0.97–1.16. The excess does not
grow with L at n = 64. At n = 32 it is too noisy to tell. Compare the MLP probe at n = 32, which ran 29–40% above its
own null.

**Slopes.** Log-log slopes in L for L >= 16 (`--summarise <file> --min-depth 16`). The SEs treat every (L, seed) row
as independent.

| n | suffix max, init / step 1 / step 2 | null ginibre | null fixed_step |
|--:|:--|--:|--:|
|32|+.014 ± .043 / +.002 ± .034 / +.013 ± .035|−.014 ± .022|+.265 ± .115|
|64|−.020 ± .031 / −.001 ± .026 / +.008 ± .032|−.011 ± .007|+.472 ± .080|

`sup` has only L = 16 and 64 at n = 64 (and L = 256 only in a separate n = 32 run), so it gets no slope.

Detection floor: the shipped SEs are .026–.043, so "flat" here means |slope| ≲ .05–.09 at 2 SE. Smaller power laws
are not excluded. The positive control fires clearly at n = 64 (5.9 SE). At n = 32 it is weak: 2.3 SE, and flat from
L = 64 to 256 (suffix max 8.69 → 9.65, sd 3.4 / 5.5). So the n = 32 data cannot detect growth over 64 → 256 either way.

Two arms, each with 3 seeds (`sup` for L <= 64, suffix max at 256), step 1 / step 2:

| n | L | derived, base lr .1 | unit Q/K gains (`--corner unit`), lr .01: init / step 2 |
|--:|--:|:--|:--|
|32|4|1.51 ± 0.09 / 1.62 ± 0.40|4.41 ± 1.01 / 3.26 ± 0.93|
|32|16|1.58 ± 0.19 / 1.53 ± 0.25|3.09 ± 0.38 / 2.70 ± 0.05|
|32|64|1.49 ± 0.12 / 1.74 ± 0.12|2.78 ± 0.18 / 2.42 ± 0.18|
|32|256|1.56 ± 0.17 / 1.81 ± 0.92|3.24 ± 0.32 / 2.68 ± 0.25|
|64|4|1.56 ± 0.13 / 1.35 ± 0.02|4.10 ± 0.17 / 3.16 ± 0.58|
|64|16|1.49 ± 0.15 / 1.48 ± 0.14|3.24 ± 0.55 / 2.62 ± 0.31|
|64|64|1.56 ± 0.18 / 2.38 ± 1.14|2.93 ± 0.11 / 2.61 ± 0.24|
|64|256|1.45 ± 0.14 / 1.54 ± 0.20|2.95 ± 0.21 / 2.54 ± 0.02|

Their suffix-max slopes for L >= 16 lie in [−.025, +.064], with SE .029–.099. The large sd at n = 64, L = 64, lr .1,
step 2 is one seed rising to 3.69, above its init 3.14.

**Conclusion (observations, three seeds, T = 4, two steps).** With attention, the transport supremum shows no growth
in L from 16 to 256, within the floor above. This holds at both widths, in both Q/K corners, at init, and after one
and two steps at lr .01 and .1.
- It runs 1.2–1.4× above the matched ginibre null at init and roughly at it after training. That excess is not
  growing at n = 64.
- The fixed-step null grows (decisively at n = 64 only).
- As in the MLP case, training lowers the supremum.
- The minimum pre-normalisation RMS rises toward 1 (as 1 − O(c)).
- The minimum branch RMS at init has slope −.03 to −.12 in L at fixed n, and its level is higher at n = 64. This is
  the min-over-2L-blocks decline the MLP section proves for its per-block law, not calibrated here against an
  attention extreme-value null. Trained / init minimum branch RMS is >= .71 in every cell, with no depth trend.

Open:
- n = 32 rises from L = 64 to 256: `sup` 2.81 → 3.38, +1.6 pooled SE; suffix max +1.2 SE. With three depth points
  and a weak positive control there, the dip-then-rise is unresolved.
- Untested: T > 4; batches (block-diagonal over sequences, so a max over sequences); more than two steps.
- At the derived corner the scores are L^-1/2 and attention is near-uniform for large L, so there the score path
  barely enters the Jacobian. The unit corner, with Θ(1) attention patterns, gives the same picture.
