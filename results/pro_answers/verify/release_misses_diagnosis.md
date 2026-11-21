# Release misses diagnosis (PR #384, `cl-release-checks-v43` 22545845a)

Diagnosis lead, 2026-11-21. Scripts, raw rows and logs: `results/pro_answers/verify/release_misses/` (README there).
Theory: `verify/P300.md` and `P300-{astra,sol}.txt` on `pro-answers`. Nothing here is fitted: every prediction is the
P300 law evaluated on kernels read at init.

## End result

**No engine exponent is wrong.** The 78 Llama misses are one finite-width crossover the engine does not emit, plus one
checker artefact. But **the demo's width transfer is not supported as registered.** Under the checks' data law (uniform
ids, uniform random targets), at the demo's shape, every hidden matrix except `wo` sits far before the crossover at all
four widths. Its first step then falls like width^-1/2 under the engine's lr ∝ width^-1: at 2048 it delivers 0.36 to
0.43 of the proxy's change.

| # | miss | class | cause |
|---|---|---|---|
| 2 | hidden matrices' first step, −0.26 to −0.31 (−0.38 at 1024 tokens) | **(b)** crossover not emitted, resting on **(d)** | the sign step's coherent term meets its diagonal term at fan h = πP_eff/2 − 1. The engine reads `declared P_eff` = 1 position, so h ≈ 0.6. Measured P_eff is 13 to 125 at 128 tokens (h 20 to 195) |
| 1 | head `delta out.weight`, −0.35 / −0.45 / −0.43 | **(b)**, with a row-reading note | the row is the logits' change under every group's joint step, not the head's own. It is carried by the upstream matrices' not-yet-coherent steps, so it inherits #2. The head's own step follows the law (dense −0.157 measured, −0.156 predicted) |
| 3a | KDA `f_down` grad / param −0.5 vs 0, `f_up` param −1.5 vs −1 (9 rows) | **(c)** checker | measured at init, compared with the training-scale reading. The engine's own init reading gives −½, −½, −1½ |
| 3b | KDA gate change rows, −0.29 to −0.50 (14 rows) | **(b)** | `f_down`'s own step is #2's crossover (−0.28 alone). `f_up`'s own step and the upstream part fall like width^-1/2 at step 1, as the engine's isolated-step derivation already says |

## 1. The law, and the estimator

P300 (8): a sign step U = sign(G) on a matrix of fan-in n moves its in-batch output by

    A² = n ⟨s⟩ (1 + (2/π)(n − 1)/P_eff),    1/P_eff = ⟨z²/w⟩/⟨s⟩,    h = πP_eff/2 − 1.

With lr ∝ n^-1 the change is flat only for n ≫ h; below h it falls like n^-1/2.

- **P_eff per matrix** (`first_step.py`): from the layer's input Gram S and each output row's cotangents d_i,
  1/P_eff = mean_i d_iᵀS²d_i / (T⟨s⟩ d_iᵀS d_i). The sample Gram of n coordinates adds 1/n, removed in `law.inv_p`.
- **Prediction**: lr(n) · A(n) per unit base lr, no free constant. **Measured**: the same matrix stepped alone on the
  shipped path (`validate.measure_first_step`, `EngineOptimizer`, the released rules), as the PR's first-step check.
- **Null** (`null.py`, 8 seeds, at each token count): the law's own model through the same estimator.
  log(measured/law) is at most +0.012 below width 256 and +0.003 from there, sd ≤ 0.011.
- **The detector fires**: three wrong predictions fail the same statistic.
  - No 1/n correction: −0.01 to −0.22 at every width.
  - P_eff = T, ignoring token collisions: +0.03 to +0.58 at 128 and 1024 tokens. At 32 tokens collisions are rare
    and it is not separated (+0.01 to +0.06, sd to 0.04).
  - The engine's reading (coherent from the base): −0.18 to −1.13 at every width above the base.

## 2. Hidden matrices' first step: (b)

CPU release models (base width 32, vocab 256, sequence 16), widths 32 to 1024, 8 seeds to 512 and 3 at 1024.
"Normed input" is every matrix reading a norm's output (Q, K, V, `w1`, `w3`, the gates' projections).

| model, tokens | matrices | P_eff | h | slope 32–512: measured | law | slope 512–1024: measured | law |
|---|---|---|---|---|---|---|---|
| dense, 32 | 20 normed | 11–29 | 17–45 | −0.15 to −0.03 | −0.15 to −0.02 | −0.03 to +0.01 | −0.03 to +0.02 |
| dense, 128 | 20 normed | 41–93 | 63–145 | −0.29 to −0.20 | −0.28 to −0.19 | −0.09 to −0.05 | −0.09 to −0.04 |
| dense, 1024 | 20 normed | 198–340 | 311–533 | −0.41 to −0.34 | −0.40 to −0.34 | −0.25 to −0.15 | −0.25 to −0.15 |
| GDN, 128 | 29 normed | 84–113 | 131–177 | −0.30 to −0.25 | −0.29 to −0.25 | −0.12 to −0.08 | −0.12 to −0.08 |
| KDA, 128 | 29 normed | 79–113 | 124–177 | −0.30 to −0.25 | −0.29 to −0.25 | −0.11 to −0.01 | −0.11 to −0.01 |

- **Slopes**: |measured − law| ≤ 0.008 on the checks' window in all five runs (78 normed-input matrices, dense at
  three token counts), against the checks' −0.26 to −0.31. The 1024-token run gives −0.34 to −0.41, the lead's −0.38.
- **Levels**: log(measured/law) is within −0.05 to +0.06 for every such matrix, width and seed.
- **The crossover is passed**: the last doubling is flat at 32 tokens and −0.01 to −0.12 at 128.
- **Why dense listed 4 misses and the hybrids 23 and 25**: `SMALL_SIZES` is 0.25. Dense's slopes straddle it; the
  hybrids' P_eff is higher in the deeper blocks, so they fall past it. It is one effect.
- **Block 0's P_eff is the collision count** 1/(1/T + Σp²) = 85.3 at 128 tokens (measured 82 to 87).
- **Where the law is only approximate** (its Gaussian-coordinate premise; the slopes still track):
  - `w2` reads a SwiGLU product: levels −0.18 to −0.02, slope within 0.03.
  - `wo` reads the mixer's output: levels −0.11 to +0.17, slope within 0.03.
  - `f_up` (fan 8, input falling like n^-1/2): −0.52 to −0.54 measured, −0.51 to −0.53 law.

The lead's hypothesis is right in kind. The crossover sits at fan ≈ (π/2)·P_eff, not at fan ≈ tokens: P_eff is below
the token count through collisions and shared directions.

**The premise that fails (d)**: `declared P_eff` (`assumptions.declared_positions`) with the graph's `positions` = 1,
and `unit crossover constant`. Both are listed in the release derivations' `stated`. The exponent is right because
P_eff does not grow with width. The constant is wrong by one to two orders at the checks' sizes.

## 3. The head's conformance slope: (b)

- **The head's own step follows the law.** Alone, at 128 tokens: dense −0.157 against −0.156 (P_eff 28, h 44); GDN
  and KDA −0.266 against −0.262 (P_eff 80, h 122).
- **The row is not that step.** `delta out.weight` is the logits' change after every group steps. Per group (graph
  path, dense, `data/watch_dense_default.json`): each upstream matrix's contribution to the logits has slope −0.50 to
  −0.66 on 32–512, the head's own −0.15, and their joint change −0.48. Until an upstream step is coherent, the readout
  (init entries ∝ n^-1) reads it like a random vector.
- **It flattens with width.** Module path, as the check runs it, 3 seeds:

| model | 32–512 (the check) | upper window |
|---|---|---|
| dense | −0.357 ± 0.010 | −0.153 ± 0.004 (128–2048) |
| GDN | −0.498 ± 0.017 | −0.374 ± 0.008 (128–1024) |
| KDA | −0.453 ± 0.018 | −0.377 ± 0.006 (128–1024) |

  Graph path, dense, by doubling: −0.67, −0.46, −0.41, −0.34, −0.19 (128 tokens).
- **Not shown**: the hybrids' rows are still at −0.37 at width 1024 (width 2048 ran out of memory here). No closed
  prediction exists for this row: P300's observable is a layer's own action, and the logits' joint change also needs
  each layer's backward kernel. That is the theorem to ask for.
- Lr (1e-3 or 1e-6) and damping (1e-4 or 1e-12) do not move the row (−0.354 to −0.357).
- The module path keeps the model's own init constants; the graph path uses unit ones. The same row reads −0.36 and
  −0.48: the same exponents, different finite-width mixes.

## 4. The KDA decay gate

**Gradients: (c).** `module_conformance` defaults to `gradient_scale=TRAINING`, and the release derivation is a
training-scale one, but the rows are measured at init. `f_up` (fixed fan-in, init Θ(1)) sits downstream of `f_down`,
so `f_down`'s cotangent `f_upᵀ g` is a CLT sum at init and an LLN sum once `f_up` has trained. The engine has both
readings, and its ε already uses the init one (`eps_gradient` n^-1/2, n^-3/2).

| row | training reading | init reading | measured (PR) | re-run at `gradient_scale="init"` |
|---|---|---|---|---|
| grad `f_down` | 0 | −½ | −0.51 to −0.54 | −0.50 to −0.53 |
| param `f_down` | 0 | −½ | −0.52 to −0.54 | −0.51 to −0.54 |
| param `f_up` | −1 | −1½ | −1.52 to −1.55 | −1.51 to −1.56 |

All nine pass at the init reading (`init_scale.py`, `data/conformance_kda.txt`).

**Changes: (b).** The gate logit's change has three parts (graph path, `data/watch_kda_default.json`):
- `f_down`'s own step: −0.28 to −0.30. This is #2 (law −0.25 to −0.29, h 128 to 168).
- `f_up`'s own step: −0.52 to −0.56. Its input is `f_down`'s output, n^-1/2 at init.
- The upstream stream's change read through init `f_down`: −0.47 to −0.52 (the norm's and, in block 0, the
  embedding's; the embedding's part is too noisy to read in blocks 1 and 2).

Only the first reaches the engine's Θ(1), after the crossover. On the module path block 0's rows rise from
−0.26 … −0.35 (32–512) to −0.13 … −0.17 (128–1024). Blocks 1 and 2 rise only to about −0.33 and −0.44: there the n^-1/2
parts still lead at width 1024. Their crossover is not passed at CPU sizes.

## 5. The demo's sizes

The demo trains widths 256 to 2048 at 262,144 tokens per step, vocab 50304, and tunes the base lr once at 256.

The law at those widths, by P_eff (`law.secant`):

| P_eff | h | slope 256–2048 | first step at 2048 / proxy |
|---|---|---|---|
| 30 | 46 | −0.03 | 0.93 |
| 82 | 128 | −0.083 | 0.84 |
| 170.5 (P161's Llama probe) | 267 | −0.14 | 0.74 |
| 1,000 | 1,570 | −0.34 | 0.50 |
| 42,206 (uniform ids' collisions) | 66,295 | −0.49 | 0.36 |

- The demo's own drift tolerance is τ = 0.083 octaves per doubling (`plan.TAU`). **The first step stays within it only
  for P_eff ≤ 82.**
- **P_eff at the proxy's shape** (`release_shape.py`: dense, width 256, sequence 1024, vocab 50304, the model as
  constructed, uniform ids, random targets; 1, 2, 4 sequences):
  - Q, K, V and MLP matrices: 700–1,040, then 1,190–2,070, then 2,200–3,880. It grows with the sequences.
  - Head: 431, 747, 1,198.
  - `wo`: 11–16, 17–25, 32–48.
- 1/P_eff = a + b/B falls with the sequences B, so at the demo's 256 sequences P_eff is at least the 4-sequence
  value. The shared share a is not resolved from three sizes (the estimates scatter around 5·10⁻⁵).
- So under this law every hidden matrix but `wo` has h ≥ 3,400 at the demo's batch: all four widths are before the
  crossover, and the first step at 2048 is 0.36 to 0.43 of the proxy's.

**What this does and does not decide.**
- Decided: step 1 from init, under the law the checks and the engine's `uniform ids` premise use.
- Not decided: the trained regime, and real text. Real text collides more (Σp² is far above 1/50304) and its targets
  carry signal shared across tokens. Both lower P_eff. Adam's history raises it (P161: ×1.5 to ×2.5 over the first
  five steps for independent histories).
- The predictions register "none" for the Engine's width drift. That rests on P_eff = 1 and is not supported. If the
  step-1 reading carried through training, the Engine's optimum would rise by up to ½ octave per doubling, six times
  τ. Cross-architecture transfer at one width is not touched by a width crossover, but P_eff differs by layer and
  architecture (`wo` 11–48 against 700–3,900), so the constants are not shared either.

## 6. What must change before the demo runs

1. **Engine: emit the crossover** (P300 work item 3, `Transform.action_meeting`). Per sign read, h = πP_eff/2 − 1
   from the declared law, reported as a finite-law field. The derivation's change rows become `crossed` below h.
   - No exponent or coefficient moves.
   - P_eff must come from the declared token law and batch (collisions 1/(1/T + Σp²) at least, the shared share
     from `use_kernels`), not from `positions` = 1.
2. **Demo: register the consequence.** Either predict the Engine's drift from P_eff at the training shape and the
   real unigram law, or state that width transfer is undetermined below h. "None" cannot stand.
3. **Checker**:
   - Read init-measured `grad` and `param` rows at the init reading (`module_conformance(gradient_scale="init")`, or
     have `bounds` mark them). This closes KDA's 9 rows and 152 of V4.1's.
   - Compare change rows with the finite law (#1's `crossed`), not `SMALL_SIZES`. The flat 0.25 is why only 4 of
     dense's 28 hidden matrices were listed.
   - Name `delta out.weight` as the logits' joint change; it is not a check of the head's rule.
4. **Theory to ask for**: the logits' joint first-step change (the backward kernel's coherence). The head row and the
   gate's deeper blocks have no closed prediction until then.

## 7. DeepSeek-V4.1, noted, not diagnosed

**The 190 offsets** (`init_scale.py deepseek_v41`, `data/init_scale_v41.txt`), by the same reading as §4:

| rows | count | class |
|---|---|---|
| `grad` and `param` rows whose measured slope is the engine's init reading (within `SMALL_SIZES`) | 152 (119 + 33) | checker (c), as KDA's gate |
| `delta` rows, offset −½ (mHC and compressed-attention projections, their products, the head −0.41) | 35 | most likely §2 to §4's crossover and init-vanishing parts; not measured |
| not explained by the init reading: Sinkhorn gradients along depth (−0.45, −0.43 vs 0), `enc.0.attn.hc.alpha_pre` along depth (−1.05 vs −2) | 3 | open: the only candidates for a wrong exponent |

**The 83 undetermined first steps.** `slope_null.alone` freezes every other parameter with nothing grown, and a
zero-init bias frozen at zero then has neither a drawn nor a grown scale, so `Need(grown)` raises `MissingScale`. The
right behaviour is neither a refusal nor a default scale. A parameter frozen at exactly zero is a structural zero
(`provenance.zero_set`): its term is absent from every sum it enters, and the isolated step is evaluated without
it. A tensor that the stepped group reaches only through a product with that zero has an exactly zero change, and its
row is skipped as `_structural_zeros` skips one. The refusal should remain only where the frozen zero is read as a
divisor or a normaliser.

## Limits

- CPU sizes: widths to 1024 on the graph path (2048 exceeds 15 GB there), to 2048 on the module path for dense only.
- 3 seeds at width 1024 and on the 32- and 1024-token runs; 8 elsewhere.
- The demo-shape P_eff is the law evaluated on init kernels at 1 to 4 sequences. No step was executed at that shape,
  and the proxy's init is the constructed model's, not checked equal to the engine's rendering.
- Weight decay is untouched, as in the PR.
