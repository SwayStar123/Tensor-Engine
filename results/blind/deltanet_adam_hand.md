# Blind hand prediction — gated delta rule, Adam, width

Written before running or consulting any engine derivation or case expectations. Checkout c75872cfbf3b8e52011a9d0abf264aab9b899aae. Case: the builder `tensor_engine.primitives.delta_rule.conformance_graph()` (also the topology of `tests.defn_corpus.delta_rule("channel", True, True)`). Architecture taken from the builder and forward op `tensor_engine/torch_ops.py:delta_rule`, not a softmax attention replacement. There is one scan and no residual stack or scalable depth L. All depth powers 0/not applicable; scan time is **not** L.

## Conventions and assumptions

- Entries are **signed powers**: p means multiply by (n/n₀)^p. Use coordinate RMS / typical size, not vector norm. d, dk, dv and merged hv grow in fixed ratios to n. Head count, dense input and class dimensions, nontrivial sequence length (at least two), batch and training horizon are fixed. Generic O(1) inputs, nondegenerate CE loss gradients, including downstream positions, no weight tying, no width-dependent loss scale, clipping, precision effects or special cancellations. No independence of shared projections across positions is needed.
- Euclidean, multiplier-free abc gauge: effective weight = n^0 times stored weight. Independent centered Gaussian draws across matrices and entries, independent of data. Norm gain initialized at one. RMSNorm on the hidden stream, L2 norms on each query and key (no gains); fixed tiny norm eps, nonvanishing RMS before normalization. The L2 divisor supplies a **nonparameter** n^(-1/2) factor, not a second weight multiplier. Gate and retention nonlinearities have order-one values and derivatives on the operating scale.
- CLT for independent centered sums at init, including different Q/K projections conditional on the stream, and the independent final matrix against values. LLN for correlated updates on a training example: the Adam direction retains order-one overlap in normalized units with the driving input, no cancellation across a fixed number of positions. Allow nonzero limiting overlaps of updated Q and K and of classifier rows and values. Assume generic transverse components survive norm Jacobians. Use typical delocalized coordinates with regular finite moments; for random hidden transposes assume no extra coherence beyond ordinary random-matrix gain (below I also bound the RMS). This is a maximal-feature / worst aligned *training* calculation, not a claim about every data distribution or fresh independent test input.
- Require stable features and bounded logits and scalar gate preactivations throughout, with largest stable initial scales compatible with maximal O(1) changes at each projection, including the scalar gates. Allow vanishing initial readout-like contractions; do not require a CLT-sized scalar logit to be Θ(1) at init if that would blow up after learning. No extra scale after the scan.
- Adam with fixed β₁,β₂, zero initial moments, bias correction, ε **outside** the square root. Require nonvanishing adaptive steps from the start; choose the largest ε power that keeps damping at most comparable to the RMS gradient on the first *and* generic later steps. Also report later-only matching separately. For nonzero optional WD use decoupled AdamW, θ ← (1−ηλ)θ − η m̂/(√v̂+ε), fixed per-step fractional shrinkage (small constant), not L2 inside Adam. Decay powers apply if enabled, even on gains. A zero base stays zero.

## Forward and maximal update

Write h = γ ⊙ RMSNorm(W_in x). For one head let q,k be L2-normalized W_q h,W_k h, v = W_v h, β = sigmoid(W_beta h), A = diag(bounded_decay(W_decay h)). Starting at zero, column-vector convention:

    P_t = A_t S_{t−1}
    S_t = (I − β_t k_t k_tᵀ) P_t + β_t k_t v_tᵀ
    o_t = S_tᵀ q_t ;    logits = W_out concat_heads(o_t).

Fixed fan-in gives W_in std 1. Hidden rows need √n σ ~ 1, hence σ ~ n^(-1/2) for Q,K,V,decay. q_i,k_i ~ n^(-1/2). Each column of S is a finite sum of unit-length writes times O(1) amplitudes transformed by contractions (0 < β < 1 and A bounded by one); its norm is O(1). Thus

    o_t = Σ_{s≤t} c_ts v_s,
    c_ts = β_s q_tᵀ [(I−β_t k_t k_tᵀ) A_t ... (I−β_{s+1} k_{s+1} k_{s+1}ᵀ) A_{s+1}] k_s .

At init the independent isotropic q gives c ~ n^(-1/2); the current write alone has this scale. The read is initially n^(-1/2) per coordinate, **not** a sum of independent memory entries across dv. With alignment, c and o coordinates can reach order one but not grow beyond. No growing memory factor. Erase uses k again, not a fresh independent draw.

At step one the adaptive direction is g/(|g|+ε). With matching or smaller ε this is order one, and contracting an updated row against n active driving coordinates gives Θ(nη), not Θ(√n η): for a single outer product with negligible ε it sums |h_j| times a row sign. Thus η ~ n^(-1) for Q,K,V,decay,β and the trained readout, η ~ 1 for W_in and coordinate gain. Normalizing Q,K removes the radial direction but leaves O(1) angular updates. Large raw increments beyond this would violate pre-norm stability. W_out's own first change on the *frozen initial* o is smaller (n^(-1/2)); scaling η up to fix that would overshoot once o is order one.

The two finite-output matrices W_beta and W_out are special. A row of size σ acting on initially independent features of size one gives √n σ, but those features are themselves trained from that row. The gradient back to h contains a multiple of W_betaᵀ, and that to v contains a multiple of W_outᵀ. A maximal Adam-driven change to those features can correlate with the row, giving **n σ** in the new gate preactivation or value projection. Thus σ ≤ 1/n and I take equality. In particular W_beta h starts at n^(-1/2), but sigmoid starts near 1/2 with nonzero derivative. A larger draw for β is not made safe just by bounding sigmoid: it risks divergent preactivation and eventual saturation. W_out v starts at n^(-1/2) and the logits at n^(-1) (two small overlaps). This construction permits both overlaps to grow together: e.g. for one current write the Q gradient points along projected k times the scalar value error, the K gradient conversely along projected q, and the V gradient along the error row times qᵀk. Their signed steps can create finite overlaps even from small random seeds. No claim that these signs are deterministic.

## Reverse pass and ε

Let r_t = W_outᵀ ∂loss/∂logits_t restricted to a head. Its entries are n^(-1) both initially and later. Then

    ∂loss/∂v_s = Σ_t c_ts r_t,
    ∂loss/∂c_ts = r_tᵀ v_s .

Initially these have sizes n^(-3/2) per value and n^(-1/2) per score, respectively; later n^(-1) and 1 under alignment. The finite CE error cannot add a width sum; at init take the independent leading error at zero logits. W_out gradients scale as o. A score derivative per **raw** Q or K coordinate is at most O(n^(-1)): one normalized vector entry and one inverse length (Jacobian (I−uuᵀ)/‖raw‖); the direct write attains it typically. Erase differentiates a rank-one projector, giving terms with the same bound. Differentiating one channel of A inserts two vector coordinates, again n^(-1), active on delayed writes. Differentiating β gives a whole overlap, n^(-1/2) initially (current write), order one later; erase terms are bounded and do not increase this. Consequently the gate logit gradient is n^(-1) initially and 1 later. These powers pass unchanged to the projection gradients by outer product with h.

Hidden transposes preserve the incoming coordinate scale: √n times n^(-1/2) for the initial random part, at most n times n^(-1) for learned increments. Equivalently their spectral norms stay O(1) over fixed steps (Frobenius bound on the increments); assume nondegenerate pullback on at least one path. The finite-head β transpose contributes n^(-2) initially and n^(-1) later. Hence h, γ and W_in gradients are n^(-3/2) initially and n^(-1) later; RMSNorm's derivative costs no power. The β init bound above is consequential: with std n^(-1/2) its initial contribution would already be n^(-3/2), comparable with the others and able to align the stream update with that row.

If g scales as n^p then m̂ scales as n^p, √v̂ as n^p for a homogeneous window. I use the initial p for ε: later larger gradients make it negligible, whereas using only the larger trained p can suppress the very step that creates the overlap. No single ε exponent maintains a fixed *ratio* in both phases. WD keeps ηλ constant, hence λ power = −LR power; this matches functional shrinkage on O(1) uses, not equality of per-entry decay and adaptive increments on a random hidden matrix.

## Prediction (before engine)

| group | init std | multiplier | LR | Adam ε (onset) | WD λ | later gradient / later-only ε |
|---|---:|---:|---:|---:|---:|---:|
| W_in | 0 | 0 | 0 | −3/2 | 0 | −1 |
| h (γ) | constant 1, scale 0, std zero | 0 | 0 | −3/2 | 0 | −1 |
| W_q | −1/2 | 0 | −1 | −3/2 | +1 | −1 |
| W_k | −1/2 | 0 | −1 | −3/2 | +1 | −1 |
| W_v | −1/2 | 0 | −1 | −3/2 | +1 | −1 |
| W_beta | −1 | 0 | −1 | −1 | +1 | 0 |
| W_decay | −1/2 | 0 | −1 | −3/2 | +1 | −1 |
| W_out | −1 | 0 | −1 | −1/2 | +1 | 0 |

## Local paper checks

Checked in `docs/papers/tp5.md` §§2–4 (TP5.tex:2357–63, 2380, 2441–59; Table 3, 427–458; 1124–1204): coordinate scaling, CLT vs aligned LLN, multiplier-free input/hidden/output **variances** and Adam LR, deterministic norm gain. TP5 assumes negligible ε (1255); not a source for the ε column. Checked `docs/papers/complete_d_p.md` [app:169,179,185] for matching ε to gradient scale, and `docs/papers/adamw_wd.md` [L:388–413, 868–877] for AdamW and the constant-timescale width prescription (a choice, not a universal optimality theorem). The scan algebra, gate bottleneck argument and two-phase ε choice above are my extrapolation, not attributed to those papers.
