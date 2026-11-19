# Referee: `sinkhorn-fable.txt` (mHC mixing-only gradients, ε-carried reads; gaps 7, 8)

Read-only on master 9ca8e43e5. No pytest, Lean, builds or derivations were run. The numerics are numpy complex-step
scripts in `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_sinkhorn/`
(`stack.py`, `single.py`, `slopes.py`). They were checked against finite differences to 5 digits.

## Stack used (not the answer's toy)

A V4.1-shaped model: an encoder of 2L sublayers, then `enc_collapse` → global KV, then a decoder of 2L sublayers that read
that KV, then `Collapse` → RMSNorm → head → cross-entropy.

The `HyperConnection` is the one in `experiments/models/deepseek.py:60-77`:
- `fn` uses the nn.Linear default init U(±1/√(nd)). α = 0.01 for all three gates, all biases 0.
- pre = σ + 1e-6, post = 2σ. Sinkhorn is `torch_ops.sinkhorn` with K = 20 and ε = 1e-6/L (the engine's ε·L fixed).
- The write multiplier is λ = 1/L (the engine's rule).

Bodies are SwiGLU MLPs; decoder bodies add a gated read of the KV. Sizes: n = 4, d = 32, 16 tokens, 3 seeds,
L = 2..32 blocks per stack (8..128 Sinkhorns). The init logit std is 0.0057, so σ₂(B)² ≈ 1.7e-5.

"Off" is a variant with bounded logits away from uniform: base_res = 2I + N(0, .5²), gate biases N(0, .5²).

## Re-derivations

| claim | verdict |
|---|---|
| Lemma 1, the four channels | **Correct.** Trivially exact. Numerical residual 1e-16 at K = 20, ε = 1e-3. |
| T2 at Z = 0: ℓ1 = 2(1−1/n)ε^K | **Correct.** 1.4851e-3, e-6, e-9, e-12 for K = 1..4. "Exactly ε" per iteration is really ε(1+O(nε)). |
| T3, row-sum channel, alive at ε = 0 | **Correct, and it is the switch.** Rate ρ^(K−1). At logit scale 0.0058 it is at the fp64 floor from K = 3 (true size ~1e-90 at K = 20). At scale 1 it is still 3e-8 at K = 20. No claim bounds it (no `SINKHORN_ROW_SENSITIVITY`). |
| ρ → σ₂(B∞)² | **Correct.** 2.63e-3 vs 2.63e-3; 0.109 vs 0.112. |
| Lemma 3, backward consensus | **Correct.** The step with unequal row sums holds because γ′ is centred (max ≥ 0 ≥ min). It is a genuine mirror of `HYPER_STREAM_DEVIATION` (`claims/streammix.py:304-331`). No such claim exists in the repo. |
| ε-carried copy gradient Σ_k u_k ε(s_k+ε)⁻² ∂s_k/∂Z | **Correct, exact.** It follows from c_k = s_k/(s_k+ε). The size law (constants a, b) is numerical only. |
| Attainment a.s. by analyticity | **Weak.** It proves nonvanishing at fixed size, not attainment of an exponent, which needs a uniform lower bound. V4.1's top-k routing makes the map only piecewise analytic. At K = 20 the value is ~ε·ρ¹⁹ ≈ 1e-96, below every executed precision (measured: the 1e-18 complex-step floor). |
| "The refusal is not forced" | **In principle yes, in practice moot at K = 20.** The factorisation is cancellation-free, but its value at V4.1's K is zero to any precision the executed model has. It matters only for small K, such as the K = 1 fixture. |

## Depth slopes on the V4.1 stack (log-log fit, L = 2..32 per stack)

Gradient of each sublayer's `hc.base_res` (Frobenius), `hc.alpha_res`, and the `hc.fn` slices:

| reading | init, K=20 | off, K=20 | off, K=1 | answer |
|---|---|---|---|---|
| base_res, bulk (enc / dec) | **−1.96 / −1.99** | −2.51 / −2.35 | **−0.97 / −0.99** | −2; −1 once T3 opens |
| base_res, last decoder block (before `Collapse`) | **−1.05** | −1.23 | −1.28 | −1 |
| base_res, last encoder block (before `enc_collapse`) | −1.78 | −1.93 | −0.91 | (not considered) |
| base_res, Σ over blocks (ℓ1: first-order loss change of a sign step) | **−0.97** | −0.95 | **+0.02** | −1 |
| alpha_res, bulk dec / Σ | −1.99 / −1.09 | −2.36 / −0.96 | −1.28 / −0.01 | same as base_res |
| fn pre / post / res slice, bulk | −2.1 / −1.0 / −1.9 | −2.2 / −0.9 / −2.4 | — / — / −1.0 | — |
| first block (exact copies) | 1e-18 floor | floor | 3e-10, ε-carried | ε·ρ^(K−1) |

How to read the table:
- The bulk L^-2, the decoder-boundary L^-1 and the L^-1 loss effect hold on the real definitions.
- At K = 1 the engine's exponents (bulk L^-1, summed L^0) come back exactly. This is direct evidence that T3 is what separates the two.
- In "off" the bulk is steeper than −2. With a smaller gap the boundary layer is longer than the middle window at L ≤ 32, so the run is pre-asymptotic.
- The answer misses one thing: V4.1's mid-stack `enc_collapse` is **not** an L^-1 boundary here (−1.78). Its cotangent comes from 2L λ-scaled decoder reads. Here they sum incoherently, so Γ ~ L^-1/2. Whether this block is a boundary depends on the coherence of the KV cotangent, which is not derived.
- Within one model at L = 32 the bulk gradient is ~75× below the last block (35× at L = 20).

## The Adam-ε claim (checked hardest)

**What ships.** The rule `Elementwise.eps(alpha + eps_gradient)` (`calculus.py:3199-3200`) gives
`ParamResult.eps_gradient`. That is the minimum over the readings list (`solve.py:3045-3063`) and, for fused
parameters, over row slices (`parts.py:151-154`, "smallest").

| parameter | gradient reading | Adam ε | effect |
|---|---|---|---|
| `hc.alpha_res`, `hc.base_res` (mixing-only, `upper_only`) | L^-1 | ∝ L^-1 (`findings_log` 2026-11-06: "Adam ε 1 → L^-1") | the bulk mixers are damped |
| `hc.fn` (not mixing-only: it also feeds the gates) | slices [L^-2 pre, L^-1 post, L^-1 res] | sized at the pre slice's L^-2 | the res slice is **not** damped; measured pre slice −2.1 |

The answer's "res slice of hc.fn" item is therefore not affected under Adam.

**Is the shipped rule wrong?** Not under the engine's own semantics, but wrong in practice:
- At fixed K the bulk gradient is max(c_b L^-2, C_r ρ^(K−1) L^-1). Its formal exponent is L^-1. The answer's own Theorem B says so, which contradicts its "ε must be L^-2".
- The crossover depth is L* ~ 1/(C_r ρ^(K−1)). That is ~1e85 at V4.1's init and ~1e7 even at logit scale 1. At every realistic depth the bulk is L^-2 (measured −1.96 / −1.99).
- So the shipped ε for `alpha_res` / `base_res` is too large for bulk blocks by a factor L/L0 relative to the tuning depth L0. V4.1 has 20 blocks per stack (40 layers; 43 with the three drafters, which get no backbone gradient). That gives ×20 from L0 = 1, ×5 from L0 = 4, and ×43/L0 at L = 43.
- It bites only if the tuned base ε0 is within that factor of the bulk gradient. The mHC paper uses ε = 1e-20 (`docs/papers/mhc.md:26`), so it is inert there. With ε ~ 1e-8, the init bulk gradients (~1e-10..1e-11 per matrix here) are ε-dominated at any depth.
- Effect on the loss: the boundary carries L^-1 either way, so shipping L^-1 changes the mixers' total effect by an O(1) factor, not its exponent.
- `EPS_DAMPED_ONSET` does not cover this.

**Correct report.** Bulk ε at max(L^-2, L^-1 − decay). This is already expressible through the existing
`Assumptions.sinkhorn_defect_decay` knob (`assumptions.py:1972-1979, 2036`):
- With a declared decay γ ≥ 1 along depth, the exponent is L^-2 formally.
- With the default (no decay), the rule should state that it is the fixed-K asymptote and that the bulk reads L^-2 below L*. A silent L^-1 is wrong.

## Fit with the machinery (item 4)

The proposed rules are general: per-primitive facts plus a general copy-flow extension, with no mHC case. Two pieces are
missing.

1. **Two-axis centring is not representable today.**
   - `OpSymmetry.centered` is one reading per copy-axis name (`copies.py:226-235`). Callers pass it through `solve.py:8011-8016`.
   - The mixing input's rows and cols are both linked to the one stream axis (`hyper_residual.py:109`), so "centred along sources", "centred along targets" and "both" cannot be told apart.
   - The fix needs a reading keyed by (input, dim position) or by axis set. That is general, and `mix.py:333`, `attend.py:114` and `contract.py:97` are bilinear readers too.
   - The pieces exist: `HyperResidual.copy_backward` already holds `c` (the centred output cotangent) and `dev` (`hyper_residual.py:290`). Today it hands the mixing `grad=g`, uncentred (`:295-296`), and that is the loose step. The doubly-centred term is `COEFFICIENT_GRADIENT(grad=c, mean=dev+common, noise=dev)`.
   - `Sinkhorn.copy_backward` (`sinkhorn.py:241-266`) becomes max(T4 full, T3 − decay, ε+T2 − decay, ε+T1 − 2·decay). T3 and T1 need new claims (row sensitivity is the real one; the mass term is numerical only).
2. **Boundary layer vs bulk.**
   - `ParamResult` holds one `grad`, one `grad_peak` and one `eps_gradient` (`solve.py:280-292`). Nothing gives a depth stack two readings.
   - The consumer side already fits: append a bulk reading to `eps_readings`' list (`solve.py:3049-3056`), and `mono_min` sizes ε at it while `grad` / `grad_peak` keep the boundary for the lr (`calculus.py:139-142`).
   - The producer is new: an interior-of-stack reading next to the block adjacent to a gated reader. The boundary must be derived from structure (a non-mixing, gate-varying reader of the stream), never from the name "collapse".
3. **`DEPTH_DELTA`** sums change × deviation coherently over depth (`hyper_residual.py:79`). That is why the engine predicts L^0 for a mixer step while the measured value is −0.93 and the summed ℓ1 here is −0.97. The deviation part should be unsummed, as in `DEVIATION_DELTA` (`:67`), and only the defect parts summed. This rests only on the proved `HYPER_STREAM_DEVIATION`.

## Verdicts

| claim | verdict |
|---|---|
| four-channel decomposition | correct, exact |
| backward-consensus contraction | correct, new, worth a claim |
| bulk L^-2 / boundary L^-1 | confirmed on V4.1 definitions. Add: the encoder boundary is weaker than L^-1 (−1.78 here) |
| loss effect Θ(L^-1) | confirmed (−0.97); the engine's L^0 is the `DEPTH_DELTA` sum |
| Adam ε → L^-2 | right in practice, wrong as stated. The formal fixed-K exponent is L^-1. Only `alpha_res` / `base_res` are affected; `hc.fn` is already at L^-2. The bulk is over-damped by L/L0 |
| ε-carried gradient formula | correct, exact; constants numerical |
| ρ → σ₂², ε at uniform logits | correct (ε to O(nε)) |
| attainment a.s. by analyticity | gap: nonvanishing ≠ exponent attainment; piecewise-analytic routing; vacuous at K = 20 |
| "refusal not forced" | true in principle; at K = 20 the honest reading is zero to executed precision |
| four-term `copy_backward`, `HYPER_COTANGENT_DEVIATION` | sound and general; needs a positional copy-axis reading and `SINKHORN_ROW_SENSITIVITY` |

## Build order

1. Unsum the deviation channel in `DEPTH_DELTA`'s mixing term. It uses only existing claims and fixes the visible L^0 vs −0.93 miss.
2. Add claims `SINKHORN_CHANNELS` (exact, Lean-easy) and `HYPER_COTANGENT_DEVIATION` (a copy of `HYPER_STREAM_DEVIATION`'s proof). Then add `SINKHORN_ROW_SENSITIVITY` (the ε = 0 row-sum rate ρ^(K−1); the hard one).
3. Add a position-keyed copy-axis reading in `copies.py`. Then the doubly-centred mixing reading in `HyperResidual.copy_backward` and the max-of-terms `Sinkhorn.copy_backward`.
4. Add interior / boundary readings for depth stacks: interior → `eps_readings`, boundary → `grad`. Only then does the `alpha_res` / `base_res` ε change, as max(L^-2, L^-1 − decay), with the fixed-K asymptote stated.
5. Gate it with a shipped-engine check: per-block mixer gradient against depth, bulk and last block separately, at K = 20 and K = 1. The K = 1 arm is the detector that must fire.
6. Last: the ε-carried copy law. It is only useful at small K.
