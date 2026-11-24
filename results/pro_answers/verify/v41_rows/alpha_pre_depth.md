# V4.1 `enc.0.attn.hc.alpha_pre` along depth: a checker artefact (c), not a wrong exponent

Row: `('depth', 'param', 'enc.0.attn.hc.alpha_pre')`, init gradient reading, listed slope −1.05 se 0.109 (48 seeds,
depths 2, 4, 8) against the engine's −2.00. Reproduced exactly on the shipped path: −1.049 se 0.109 (`blocks.py`
records the same pass as `_module_measure`; seeds 0-2 at depth 2 equal `depth_rows.py`'s pickled param values to 9
digits).

**Verdict: (c).** Per block, every pre gate's gradient follows the engine's L^-2 (16→32: −1.93 to −2.12, each
bootstrap interval covers −2). The row reads −1.05 for two checker reasons:
1. **Estimator.** `validate.fit` averages per-seed log-slopes. Each seed's value is the mean square over L blocks of
   one Gaussian scalar per block, so it is χ²_k / k with k = L live blocks. E log of that is ψ(k/2) − ln(k/2), and it
   changes with L. At depths 2, 4, 8 that adds +0.4 to a scalar row's slope (+0.16 with all blocks live). More seeds
   do not shrink it.
2. **Pooled zero block.** Block 0 of the encoder's attn hyper-connection reads the embedding's exact copies, so its
   pre-gate gradient is zero up to a ~1e-4 rounding residue. The derivation already knows this: `onset.block_null`
   holds `enc.0.attn.hc.alpha_pre` and `.base_pre`, null at block 0 only (`data/null_blocks.txt`). Pooling it
   multiplies the mean square by (L−1)/L, which adds +0.20 over depths 2 to 8.

A small finite-depth approach also remains (per block −1.75 to −1.9 between depths 2 and 8). It falls inside the
allowance.

It is not (a), (b) or (d). The per-block law and the bulk's components (stream deviation, norm-input cotangent) each
land on the engine's L^-1. No L^-1 term shows: the slope steepens toward −2 with depth instead of flattening. The
attn and moe hyper-connections differ only in that zero block. mhc_eps W1 / W2 (the Sinkhorn ε channel; the
doubly-centred mixing reading) concern the res / mixing gradients, not the pre gate, so they are not the cause.

## 1. Derivation (per block, at init)

pre_h = σ(α m_h + b_h) + 1e-6, with m = fn_pre · rms_norm(vec X), u = Σ_h pre_h X_h, and the branch body(RMSNorm(u)).

| step | law | engine computation / assumption | measured (48 seeds) |
|---|---|---|---|
| ∂L/∂pre_h = ⟨X_h, g_u⟩. The RMSNorm is scale-invariant, so ⟨u, g_u⟩ = 0 and only the streams' deviation survives: ⟨dev_h, g_u⟩ | exact | `Mix.copy_backward` (`SCALE` invariance: the weights get only the centred part) | — |
| dev_h: B ≈ uniform at α = 0.01, base 0, so it wipes earlier deviations; each block's dev is fresh, the post-gate spread × one write | L^-1 (write: `wo_b` / `w_down` / `shared_down` init L^-1 n^-1/2) | `STREAM_CONSENSUS` (deviation within one block's write) | rms −0.91 / −0.95 (enc.attn, 2→4 / 4→8), moe −0.98 / −1.00 |
| g_u = J_bodyᵀ(Σ_k c_k G_k), through the L^-1 output weight | L^-1 | `hyper_residual` backward, `WEIGHTED_SUM_ORTHOGONAL` at init | −0.89 / −1.00 (enc.attn), −0.97 / −1.01 (moe) |
| ∂L/∂α = Σ_pos,h σ′ m_h ⟨dev_h, g_u⟩: a mean-zero scalar, close to Gaussian (kurtosis 3.5 to 4.1) | L^-2 | `COEFFICIENT_GRADIENT` (mean = dev + common, noise = dev) | see §2 |
| block 0 of `enc.*.attn`: dev ≡ 0 (embedding expand) | 0 (residue 1e-4 × bulk) | `onset.block_null`, `EXACT_CANCELLATION` | first / bulk 1.6e-4 … 1.3e-3 |
| block 0 of moe / dec, the last block of any stack | bulk (no boundary: g_u is shared by every stream, so a stream-cotangent boundary such as the res gate's last-decoder L^-1 does not reach the pre gate) | — | first / bulk and last / bulk 0.7 to 1.5 |

## 2. Per-block law (seed-mean RMS of blocks 1..L−1)

Data: `data/blocks_48.pkl` (48 seeds, depths 1 to 16) and `data/blocks_12_d32.pkl` (12 seeds, depth 32); `analyze.py`,
`law32.py`.

| sub-layer | field | 2→4 | 4→8 | 8→16 | 16→32 [boot 95%] |
|---|---|---|---|---|---|
| enc.attn | alpha_pre | −1.34 | −1.88 | −1.92 | −2.07 [−2.40, −1.82] |
| enc.attn | base_pre | −1.95 | −1.89 | −2.02 | −1.99 [−2.24, −1.80] |
| enc.attn | fn pre slice | −1.75 | −1.83 | −2.03 | −1.97 [−2.16, −1.80] |
| enc.moe | alpha_pre | −1.98 | −1.98 | −2.12 | −2.06 [−2.24, −1.89] |
| enc.moe | fn pre slice | −1.84 | −1.97 | −2.04 | −2.00 [−2.14, −1.87] |
| dec.attn | alpha_pre | −1.61 | −1.90 | −1.92 | −2.12 [−2.31, −1.93] |
| dec.attn | fn pre slice | −1.61 | −1.82 | −1.99 | −1.95 [−2.12, −1.80] |
| dec.moe | alpha_pre | −1.86 | −1.55 | −2.04 | −2.02 [−2.25, −1.82] |
| dec.moe | fn pre slice | −1.70 | −1.77 | −1.98 | −1.98 [−2.13, −1.84] |

## 3. The pooled row (48 seeds; gate: `SMALL_SIZES` 0.25 + t margin at 0.05/400)

| row, depths 2,4,8 | checker (`fit`, all blocks) | log seed-mean, all blocks | log seed-mean, null blocks out | planted L^(1/2) on that |
|---|---|---|---|---|
| enc.attn alpha_pre | **−1.05 se 0.109 FAIL** | −1.41 se 0.075 FAIL | −1.61 se 0.075 pass | −1.11 FAIL |
| enc.attn base_pre | −1.56 se 0.074 | −1.72 se 0.061 | −1.92 se 0.061 | −1.42 FAIL |
| enc.moe alpha_pre | −1.73 se 0.076 | −1.94 se 0.099 | −1.94 | −1.44 pass (power) |
| dec.attn alpha_pre | −1.58 se 0.082 | −1.76 se 0.083 | −1.76 | −1.26 FAIL |
| dec.moe alpha_pre | −1.62 se 0.086 | −1.79 se 0.076 | −1.79 | −1.29 FAIL |

Over 4, 8, 16, enc.attn alpha_pre reads −1.69 (checker) and −1.90 se 0.045 (corrected). All rows and depth sets are
in `data/analyze_*.txt`. The se of the log seed-mean is a paired jackknife over seeds.

## 4. Null and detector (`null.py`, 2000 replications, 48 seeds, depths 2, 4, 8; `data/null.txt`)

The law's own model: per block, an independent scalar at L^e, Gaussian or t10 (kurtosis 4, as measured).

| law | block 0 | checker mean [95%] | checker fails vs −2 | log seed-mean mean [95%] | fails vs −2 |
|---|---|---|---|---|---|
| −2 | zero | −1.40 [−1.63, −1.15] | 0.08 | −1.79 [−1.95, −1.63] | 0.000 |
| −2 | left out | −1.60 [−1.82, −1.35] | 0.001 | **−1.99 [−2.15, −1.82]** | **0.000** |
| −2 | all live | −1.84 [−1.97, −1.68] | 0.000 | −2.00 [−2.11, −1.88] | 0.000 |
| −1.8 (the finite-depth law), t10 | zero | **−1.16 [−1.39, −0.91]** (holds −1.05) | 0.78 | −1.59 | 0.04 |
| −1.5 | left out | −1.09 | 0.96 | −1.49 | 0.21 |
| −1 | left out | −0.60 | 1.00 | −0.99 [−1.14, −0.83] | **1.00** |

- The checker is not centred on its own law: a correct −2 reads −1.40, and −1.05 is what the measured −1.8 approach
  gives through it.
- The corrected statistic is centred on −2 and rejects an L^-1 law every time.
- A 0.5 offset on one scalar per block is under-powered at 48 seeds: 21% (simulated), and one row out of 12 on the
  real data, where the planted L^(1/2) did not fire. The power rule's `seeds_needed` reports that.

## 5. What the checker should do (by principle)

1. **`validate.fit`: fit the log of the seeds' mean value, with a paired jackknife se.** The current mean of per-seed
   logs carries the Jensen term ψ(k/2) − ln(k/2). The pooled statistic's effective dof k changes along the axis
   whenever the pooled count does (stacked scalars along depth), so that term turns into a slope. The 2026-11-04 switch
   was made for a paired se; the jackknife keeps the pairing. Its largest recorded gap, hyper_residual depth's
   `S_pre` (+0.15, findings_log 2026-11-05), is probably this artefact (not checked).
   - `seed_mean` already reports the seed-mean.
   - Tests:
     - a null test as `null.py`: the law's own Gaussian model through `fit` is centred within its se and passes the
       gate at its level;
     - the same test with a planted L^-1 law fails;
     - the release ratchet then drops this entry.
2. **`_module_measure`: pool a parameter's row only over the blocks the derivation leaves live.** Add
   `onset.null_blocks(graph, zero) -> {param: frozenset[block index]}`. It is `cancelled`'s per-block
   `invariant_params` over `_blocks`, with the last index standing for every later block (as in `null_blocks.py`).
   - In the param loop, skip `(torch param, block)` pairs in it. The block index comes from the traced stack prefix,
     as `_block_of`.
   - Grad rows of stacked tensors take the same filter.
   - Test: on V4.1, the skipped pairs are exactly `block_null`'s at block 0, and their measured value is ≤ 1e-3 of the
     bulk.

With both, the row reads −1.61 se 0.075 at depths 2, 4, 8 (pass) and −1.90 at 4, 8, 16. Nothing in the engine
changes, and the derivation's −2 stands. The other scalar hyper-connection rows listed as under-powered (`alpha_post`
−0.75 against −1, `base_post`, `collapse.*`) are probably the same mechanism: one scalar per block, checker bias
+0.16 to +0.4. Not measured here.

## 6. Open / approximate

- The finite-depth approach is measured, not derived. At depths 2 to 8 the per-block slope is −1.75 to −1.9, while
  dev and g_u each read about −0.9 at depths 2 and 4. With fix 1 alone, the row is still 0.39 off at depths 2, 4, 8:
  inside 0.25 + margin, but not by much.
- Depth 32 has 12 seeds only.
- The null treats blocks as independent. Measured blocks are roughly independent, which was not tested directly.
- Block 0's residue grows like L relative to the bulk (1.6e-4 at L = 2, 1.3e-3 at L = 32). It is negligible at any
  depth here.
- I did not prototype fixes 1 and 2 in the engine. They change every conformance fit, so the suite and the goldens'
  re-runs belong in the cloud.
