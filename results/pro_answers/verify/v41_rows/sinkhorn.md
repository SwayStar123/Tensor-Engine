# DeepSeek-V4.1: the Sinkhorn output's gradient along depth (`sinkhorn_2`, `sinkhorn_3`)

Worker `sinkhorn`, 2026-11-23, on `cl-diagnose-misses` 07f9387. Scripts, reduced rows and outputs:
`v41_rows/sinkhorn/` (run with `PYTHONPATH=<repo root>`; raw per-sublayer rows are not committed, `reduce.py` makes the
committed ones; `deep.txt` is `analyze.py` on `init.jsonl`'s seeds 0 to 11 joined with `deep.jsonl`). Everything is
measured on the shipped path: the CPU release model, the released rules, `validate._initialised` and
`validate._ModuleRecorder` as `module_conformance` uses them.

## Verdict

**No coefficient is wrong. The row is the checker's init-against-training comparison, resting on an engine reading
that is wrong at init and not flagged in the decoder.**

- The row is the gradient at the Sinkhorn's *output* B (the mixing), measured at init: G_jk = ⟨X_j, g_k⟩.
- **−1/2 is its true asymptotic exponent at init**, not a crossover: −0.500 ± 0.008 (`sinkhorn_2`) and −0.490 ± 0.008
  (`sinkhorn_3`) over 4 to 64 blocks, 48 seeds. Against the stream gradient of the same pass, which removes most
  seed noise: −0.504 ± 0.003 and −0.511 ± 0.004 over 2 to 64 blocks, −0.503 ± 0.008 and −0.500 ± 0.008 over 16 to 128.
- It is an exact identity, not a fit: G is constant over (j, k) and equals −(1/n) Σ ⟨w, g⟩ over this and the later
  sublayers' writes (to 1e-6 relative in float64). At init those terms are independent across blocks: a CLT sum of
  L terms of size L^-1.
- The engine's **training** reading (L^0) is supported: after 8 released Adam steps the row is near flat (−0.02 to
  −0.16 over 2 to 32 blocks) and the gate rejects −1/2.
- The engine's **init** reading (also L^0) is wrong by L^1/2. `claims.COEFFICIENT_GRADIENT` already says so in its
  `unattained` text ("measured absent, L^-1/2 below the exponent along depth ... not derived"), and
  `HyperResidual.unattained_inputs` marks the row an upper bound only where the stream *starts* as exact copies. That
  is the encoder. The decoder's stream starts at the encoder's output, so its two rows are gated two-sided.
- **All four Sinkhorns read the same.** The encoder's rows measure −0.41 and −0.39 on the check's window; they pass
  only as upper bounds.
- This is not mhc_eps W1/W2. Those concern the *logits'* gradient. The part measured here is the doubly-constant one
  that the Sinkhorn annihilates, so it reaches no parameter.

## 1. What the row is, and what the engine says

- **Measured** (`validate._module_measure`, validate.py:1354): `batch · T · rms(B.grad)` over every entry, position
  and block of the structural position, at init, before any step. Depths 2, 4, 8 (`STACK_RATIOS`, base depth 1),
  width 32, 4 experts, 8 × 64 tokens, 48 seeds. `tests/test_release_checks.py:60` leaves
  `gradient_scale` at `TRAINING`.
- **Names**: `sinkhorn`, `sinkhorn_1` are the encoder's attention and MoE sublayers; `sinkhorn_2`, `sinkhorn_3` the
  decoder's.
- **Engine** (`sinkhorn/engine_side.txt`): for all four, grad `1` (training) and `n^-1/2` (init), L^0 in both. The
  rule is `coefficient_gradient(STREAM, ONE_)` (hyper_residual.py:129): `COEFFICIENT_GRADIENT` with noise = the
  whole stream, read as independent of g.
- **Bounds**: `d.unattained_grads` holds `sinkhorn` and `sinkhorn_1` (`bounds._gradients` → upper), not `sinkhorn_2`
  or `sinkhorn_3`. hyper_residual.py:212-218 tests `copies.exact_axes(graph)[stream]`: `enc.stream` is `{0}`,
  `dec.stream` is empty.
- The write multiplier sits in the branch: its forward is L^-1 (measured −1.000 ± 0.002).

## 2. Derivation

One sublayer at one position: Y = MᵀX + w, w_k = c_k F. M, c and F read X only through RMS norms
(`HyperConnection.forward`, `Sublayer.forward`, the attention's key norms), so they are invariant to a rescaling of X
at that position. So are the final read (`Collapse` → norm → head) and the encoder's (`enc_collapse` → `enc_norm`).

1. **Euler.** Scaling X by c moves Y by (c − 1)·MᵀX and nothing else, so
   ⟨X, g_X⟩ = ⟨MᵀX, g_Y⟩ = ⟨M, G⟩_F = ⟨Y, g_Y⟩ − ⟨w, g_Y⟩.
2. **Telescoping.** Y is the next sublayer's X, and ⟨X, g_X⟩ = 0 at the last one's output. Hence
   ⟨M_i, G_i⟩ = −Σ_{i' ≥ i} ω_{i'}, with ω_i = ⟨w_i, g_{Y_i}⟩.
3. **Copies.** With X_j = m + δ_j and g_k = ḡ + γ_k, G_jk = ⟨m, ḡ⟩ + ⟨m, γ_k⟩ + ⟨δ_j, ḡ⟩ + ⟨δ_j, γ_k⟩. Under the
   released init the last three are below 1e-5 of G's mean square at every depth. With unit column sums,
   G_jk = a = −(1/n) Σ_{i' ≥ i} ω_{i'}.
4. **Init.** ω_i = Σ_k c_k ⟨F_i, g_k⟩, and F_i ends in a fresh mean-zero matrix, independent of g to leading order.
   So the ω are uncorrelated across sublayers, each ~ L^-1 · n^1/2 · |g|: a² ≈ (1/n²) Σ ω² ~ L · L^-2. The row is
   **L^-1/2 n^-1/2**. Its other parts fall faster (δ ~ L^-1, measured −0.99), so there is no floor.
5. **Training.** The writes align with −g, the ω share a sign and sum coherently: L · L^-1 = L^0. That is the
   engine's training reading.

Step 4's sum is the one the forward rule already takes (`HYPER_DEPTH_BOUND`: the writes orthogonal across blocks).

## 3. Sweeps

`sinkhorn/init.txt` (float32, 48 seeds, depths 2 to 64). Slope ± se by the check's own fit (`validate.fit`).

| window | `sinkhorn` | `sinkhorn_1` | `sinkhorn_2` | `sinkhorn_3` |
|---|---|---|---|---|
| 2, 4, 8 (the check) | −0.411 ± 0.022 | −0.393 ± 0.022 | **−0.453 ± 0.023** | **−0.426 ± 0.023** |
| 4, 8, 16 | −0.465 ± 0.019 | −0.458 ± 0.019 | −0.480 ± 0.020 | −0.465 ± 0.020 |
| 8, 16, 32 | −0.527 ± 0.023 | −0.523 ± 0.023 | −0.540 ± 0.023 | −0.532 ± 0.023 |
| 16, 32, 64 | −0.489 ± 0.022 | −0.488 ± 0.022 | −0.499 ± 0.022 | −0.495 ± 0.022 |
| 4 to 64 | −0.487 ± 0.008 | −0.483 ± 0.008 | −0.500 ± 0.008 | −0.490 ± 0.008 |
| 8 to 64 | −0.500 ± 0.012 | −0.497 ± 0.012 | −0.511 ± 0.011 | −0.504 ± 0.011 |

- The PR's rows (−0.45, −0.43, se 0.023) are reproduced exactly.
- The check's window is 2 se shallow of −1/2. The law below has the same slope there (−0.47, −0.46 per doubling
  against −0.46, −0.45 measured for `sinkhorn_2`): a finite-depth correction, gone from 4 blocks.
- **Against the null of the same pass** (G / g, g the stream gradient at the sublayer's output; engine 0):

| window | `sinkhorn` | `sinkhorn_1` | `sinkhorn_2` | `sinkhorn_3` |
|---|---|---|---|---|
| 2, 4, 8 | −0.333 ± 0.008 | −0.381 ± 0.008 | −0.494 ± 0.011 | −0.524 ± 0.011 |
| 16, 32, 64 | −0.484 ± 0.009 | −0.483 ± 0.009 | −0.516 ± 0.008 | −0.513 ± 0.008 |
| 2 to 64 | −0.420 ± 0.003 | −0.435 ± 0.003 | −0.504 ± 0.003 | −0.511 ± 0.004 |
| 32, 64, 128 (12 seeds) | −0.498 ± 0.018 | −0.498 ± 0.018 | −0.513 ± 0.014 | −0.511 ± 0.014 |
| 16 to 128 (12 seeds) | −0.485 ± 0.008 | −0.485 ± 0.008 | −0.503 ± 0.008 | −0.500 ± 0.008 |

- **128 blocks** (`sinkhorn/deep.txt`, seeds 0 to 11): the raw decoder rows are −0.442 ± 0.040 and −0.440 ± 0.040 on
  32-64-128, and −0.452 ± 0.016 and −0.448 ± 0.015 on 16 to 128, 3 se shallow. The stream gradient itself drifts by
  +0.05 ± 0.015 on those seeds and that range, so the paired rows above are the ones to read. The encoder's rows
  reach −1/2 later than the decoder's.
- The first run died at depth 64, seed 20 (memory); seeds 21 to 47 and depth 128 ran in later processes. Each
  (depth, seed) reseeds, so the rows are the same as one run's.

**The law, with no free constant.** "Law" is step 4 evaluated on the same pass: (1/n²) Σ_{i' ≥ i} ω², the later
writes read as independent.

| | L = 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| log(G / law), `sinkhorn_2` | −0.035 | −0.032 | −0.024 | −0.002 | −0.014 | −0.011 |
| log(G / law), `sinkhorn` | −0.110 | −0.073 | −0.042 | −0.017 | −0.022 | −0.015 |

(se 0.004 to 0.008.) Each term alone (`own_write`) falls like L^-1: −1.02 ± 0.05, −1.04 ± 0.05 per doubling at 8 to
32 blocks.

**Identities**, largest relative error over every sublayer, depth and seed: ⟨M, G⟩ against the writes 2e-5 in
float32 and 2e-14 in float64; the constant part against −(writes)/n 2e-5 and 1e-6 (the three other parts).

**After training** (`sinkhorn/train.txt`, 8 seeds, 8 steps of `EngineOptimizer` on the released rules, base lr 1e-3,
the same batch):

| window | `sinkhorn` | `sinkhorn_1` | `sinkhorn_2` | `sinkhorn_3` |
|---|---|---|---|---|
| 2, 4, 8 | +0.030 ± 0.068 | +0.062 ± 0.067 | −0.109 ± 0.059 | −0.059 ± 0.055 |
| 2 to 32 | −0.043 ± 0.012 | −0.022 ± 0.013 | −0.160 ± 0.016 | −0.125 ± 0.016 |

- The row is 2 to 5 times its init size and near flat. The gate passes 0 and rejects −1/2 on the full range.
- The mechanism is step 5's: the constant part's mean over positions is +0.6 to +0.9 of its RMS (0.00 at init), and
  log(G / law) grows with depth (`sinkhorn_2`: +0.13, +0.54, +1.05 at 2, 8, 32 blocks): the writes sum coherently.
- The decoder's −0.13 to −0.16 is not 0. Eight steps on one batch do not settle whether it closes.

## 4. Calibration

- **Null** (same passes, sizes and seeds, the same fit): the stream's gradient, the stream and the branch, whose
  exponents the engine has right.

| row | engine | 2, 4, 8 | 4 to 64 |
|---|---|---|---|
| grad of `hyper_residual_2` | 0 | +0.040 ± 0.018 | +0.006 ± 0.007 |
| grad of `hyper_residual_3` | 0 | +0.098 ± 0.018 | +0.014 ± 0.007 |
| forward `dec.stream` side | 0 | −0.064 ± 0.002 | −0.025 ± 0.001 |
| forward branch (decoder attention) | −1 | −1.007 ± 0.006 | −1.002 ± 0.002 |

- **Planted wrong predictions**, all rejected by the release gate (`SMALL_SIZES` plus the seed margin) on every
  window: the engine's 0 and −1 (one write, no sum over depth), each 20 to 60 se away. The gate cannot tell −0.45
  from −1/2 (its allowance is 0.25); the 4-to-64 fit does, at se 0.008.
- **The level** is the sharper detector: the law has no constant, and log(G / law) is −0.011 ± 0.007 at 64 blocks.
  Reading the writes as one coherent sum, or as the own write alone, misses by a factor that grows like L^1/2.

## 5. Coefficients

**None changes** (read off the engine's printed readings; no fixed engine was run). The measured part is constant
over (j, k). Exact row and column sums annihilate it (`Sinkhorn.copy_backward`); only the ε defect passes it, at
ε ∝ L^-1 times a rate that is zero to float precision at K = 20 (`mhc_eps.md`). The engine reads it only there
(`Sinkhorn._source_constant`, sinkhorn.py:254: the ε scale times G). The logits' centred term ⟨δ, g⟩ is L^-1 n^-1/2
at init as well, so lowering G's init reading to L^-1/2 leaves the logits' reading, and every ε sized on it, where
it is. `hc.alpha_res` and `hc.base_res` are already upper-only in encoder and decoder.

Separately, and already refereed as W2 (`sinkhorn.md`, `mhc_eps.md`): the logits' gradient itself. In float64
(`sinkhorn/float64.txt`, 8 seeds, depths 2 to 32) `hc.base_res` falls like −1.90 ± 0.04 (encoder attention),
−2.01 ± 0.07 (encoder MoE), −1.86 ± 0.03 (decoder attention) over 4 to 32 blocks, and −1.41 ± 0.10 in the decoder's
MoE, which holds the L^-1 block before `Collapse`. The engine reads L^-1 and marks it upper-only. If W2 is built, the
coefficients that move are the **Adam ε of `hc.alpha_res` and `hc.base_res`** in the four sublayers
(`{enc,dec}.0.{attn,moe}`), now `B^-1/2 L^-1 n^-1` and `B^-1/2 L^-1 n^-1/2`: towards L^-2 in the bulk. Init,
multiplier and lr do not move; `hc.fn.weight`'s ε is already L^-2. Nothing in this row adds to that case.

Side finding for the checker: in float32 the `hc.base_res` gradient sits on a depth-independent rounding floor of
about 1e-9 from 16 blocks (slope −0.03 to −0.20 at 16 to 64 against −1.9 in float64). At 2, 4, 8 it is within 5%.

## 6. What to change

1. **Engine, sound today** (hyper_residual.py:212-218). `unattained_inputs` should return the mixing wherever the
   claim's own `unattained` reason holds: the stream axis is a copy axis of the derivation (`copies.flows`, exact or
   deviating), not only where the stream start is exact. The derivation already carries `dec.stream` on that flow
   with deviation L^-1, as `enc.stream` (`sinkhorn/engine_side.txt`). The decoder's rows become upper bounds like the
   encoder's. No exponent or coefficient moves.
2. **Engine, the derivation** (replaces "Cauchy-Schwarz plus that measurement", claims/streammix.py:84-90).
   - A claim for steps 1 and 2: for a stream update whose every other read of the stream is scale-invariant
     (`onset.loss_scale_invariant`), ⟨M, ∂M⟩ = ⟨Y, ∂Y⟩ − ⟨w, ∂Y⟩. It is Euler's identity for a degree-0 map: Lean-easy.
   - The rule (hyper_residual.py:129): the mixing gradient is the max of its part along the stream's common
     direction and its centred parts. The common part takes for `noise` the later writes at init, the depth sum the
     forward rule already forms (`K + WRITE + BRANCH` under `SumGains(DEPTH, ...)`), not `STREAM`. Its `mean`
     (training) stays. The centred parts are `copy_backward`'s (hyper_residual.py:295-296). Where a read sees the
     stream's scale, or the stream is not on a copy flow, the rule is today's.
   - The init reading becomes L^-1/2 n^-1/2, two-sided, in encoder and decoder. General: it names no architecture.
3. **Checker.** Compare init-measured `grad` rows with the init reading (the diagnosis's item 3). With 2 the two rows
   pass there; with 1 alone they pass as bounds.
4. **Tests that detect it.**
   - `hyper_residual.conformance_graph` along depth at `gradient_scale="init"`: `("grad", "B")` two-sided at the
     derived −1/2. Today it is an upper bound there and measures the same (`sinkhorn/minimal.txt`, GraphModel path,
     16 seeds): −0.37 ± 0.06, −0.55 ± 0.06, −0.53 ± 0.07, −0.43 ± 0.07 on 2-4-8 to 16-32-64 blocks, with the
     stream's gradient at −0.02 to +0.02 against 0.
   - The detector that must fire: the same graph with one read of the stream that is not normalised. The identity's
     premise fails and the row must keep today's exponent.
   - The release check's four Sinkhorn rows at the init reading.

## Not shown

- Beyond 128 blocks (12 seeds there), and at any width but 32.
- The trained reading beyond 8 steps on one batch, at base lr 1e-3.
- Why float32 floors the logits' gradient near 1e-9 (not isolated).
- Step 4's independence is argued and measured (log(G / law) → 0), not proved: the cross terms are −0.11 at 2 blocks
  in the encoder.
- Fix 2 is not implemented or derived in the rule language; its training reading is the existing one, unchanged.
