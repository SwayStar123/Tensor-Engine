# `("depth", "param", "enc.0.attn.hc.alpha_pre")`: −1.05 against −2.00

**Verdict: checker artefact. The engine's L^-2 is the executed exponent; no coefficient of DeepSeek-V4.1 changes.**
Over depths 8–64 the same measurement reads −1.98 se 0.036 (the check's statistic) and −2.01 se 0.030 (ensemble).
The −1.05 at depths (2, 4, 8) is three offsets of the statistic, all of one sign:

| part | size per doubling at (2, 4, 8) | source |
|---|---|---|
| Jensen shift of the mean of per-seed log-slopes | +0.40 | one scalar per block: the seed value is χ² with 1, 3, 7 degrees of freedom |
| block 0 is an exact zero inside the block mean | +0.20 | ½ log₂[(7/8)/(1/2)] / 2; the engine derives it (`onset.block_null`) |
| finite-depth constant | +0.17 | L⁴·E g² is 4.6, 5.5, 7.3 ×10⁻⁹ at L = 2, 4, 8, then flat |

Sum −1.23; measured −1.15 se 0.089 at 96 seeds (−1.05 se 0.109 on the release check's seeds 0–47).

Scripts and rows: `alpha_pre/` (run with `PYTHONPATH=<repo>:.`), numbers in `alpha_pre/data/`.

## 1. What the row measures and what the engine says

- `validate._module_measure` (validate.py:1378–1385): at init, after the eval probe, the train-mode step-0 backward;
  per torch parameter `p.grad.pow(2).mean()`, **averaged over every block of the stack** under the engine name
  (`enc.{0..L-1}.attn.hc.alpha_pre` → `enc.0.attn.hc.alpha_pre`), one value per seed. It is not the first block's
  gradient: it is the encoder stack's.
- Depths 2, 4, 8 (`STACK_RATIOS`), width 32, 4 experts, 48 seeds. `fit` (validate.py:941): the mean over seeds of each
  seed's log-slope, halved (`_POWER`).
- `alpha_pre` is one scalar per sublayer, kept at the module's 0.01 (`init_law='const'`): `pre_j = σ(α m_j + b_j) + 1e-6`
  with `m = fn(rms_norm(vec X))[:4]`, `fn.weight` drawn at σ n^-1 (so m ~ n^-1/2), `b = base_pre = 0`. `pre` weights
  the read `h = Σ_j pre_j X_j`, which enters the sublayer's RMSNorm.
- Engine (`data/engine.txt`): grad L^-2 at the training reading, L^-2 n^-3/2 at init; the rule's eps
  B^-1/2 L^-2 n^-3/2, lr B^1/2 D^-1/2, init 1, multiplier 1, the same for the four hyper-connections.
  `onset.block_null` = {`enc.0.attn.hc.alpha_pre`, `enc.0.attn.hc.base_pre`}, and only these two state `exact
  cancellation`. Both readings are −2 along depth, so `init_scale.py` could not explain the row.

## 2. Derivation (init, executed network)

∂L/∂α = Σ_{pos, j} ⟨X_j, g_h⟩ σ′(z_j) m_j, with g_h the cotangent of h. h feeds only an RMSNorm, so ⟨g_h, h⟩ = 0, and
⟨X_j, g_h⟩ = ⟨dev_j, g_h⟩ with dev_j = X_j − h / Σ_j pre_j. `decomp.py` (float64, hooks on the shipped module) rebuilds
autograd's gradient from dev to 2·10⁻⁹ and reads |cos(g_h, h)| ≤ 6·10⁻¹⁶ in every sublayer.

- **Block 0 of enc.attn**: X_j is the expanded embedding, so dev_j = 0 exactly (measured 8·10⁻¹⁷ of h) and the
  gradient is zero: 10⁻¹⁸ against 10⁻⁵ live in float64, mean square 10⁻⁷ of a live block's in float32. mhc_eps.md's
  "⟨dev_j, g_h⟩ ~ L^-2" does not apply there; the engine already says so (`block_null`).
- **Every other sublayer**: B = sinkhorn(0.01 m) is uniform up to 0.01 n^-1/2, so each mixing returns the streams to
  their mean and dev is the previous sublayer's write alone, (C_j − C̄) F / L: one term, no sum over blocks, neither
  CLT nor coherent. dev ~ L^-1, g_h ~ L^-1 (a branch input's cotangent), the gate spread and m are depth-free.
  Measured slopes over 2–32 (last three depths): dev/h −0.97 (−0.99), g_h −0.95 (−1.01), spread 0.00, for enc.attn;
  the other three alike (`data/decomp.txt`). The per-block profile is flat (`data/init_profile.txt`).
- There is no L^-1 term: the only candidate, ⟨m̄, g_h⟩ on the streams' mean, is the radial part, exactly zero. So
  **L^-2 in every live block, no crossover between orders**; the scale α adds the factor m (n^-1/2) against
  `base_pre`, no depth factor.
- What bends the small depths is the constant: L⁴·E g² over live blocks is 4.62, 5.51, 7.35, 7.44, 6.91, 7.47 ×10⁻⁹ at
  L = 2 … 64. `decomp.txt` puts the drift in g_h (L·g_h rises to L ≈ 8), an O(1/L) correction I did not derive.

## 3. Sweeps (shipped path, `sweep.py` = the check's two passes; first 48 seeds reproduce all four listed rows to the digit)

Slope per doubling, `check` = `validate.fit`, `ens` = slope of log √(seed-mean), bootstrap se (`data/init_slopes.txt`):

| depths (seeds) | enc.attn check | enc.attn ens | ens, null block left out | enc.moe ens | dec.attn ens | dec.moe ens |
|---|---|---|---|---|---|---|
| 2, 4, 8 (96) | −1.15 ± 0.089 | −1.63 ± 0.091 | −1.83 ± 0.097 | −1.92 ± 0.056 | −1.79 ± 0.051 | −1.82 ± 0.047 |
| 4, 8, 16 (96) | −1.67 ± 0.045 | −1.81 ± 0.037 | −1.89 ± 0.038 | −2.02 ± 0.035 | −1.89 ± 0.038 | −1.87 ± 0.037 |
| 8, 16, 32 (48) | −1.94 ± 0.043 | −1.98 ± 0.044 | −2.02 ± 0.042 | −2.08 ± 0.040 | −1.98 ± 0.050 | −2.02 ± 0.046 |
| 16, 32, 64 (27) | −1.98 ± 0.040 | −2.00 ± 0.041 | −2.01 ± 0.043 | −1.95 ± 0.042 | −1.95 ± 0.045 | −1.97 ± 0.038 |
| 8 … 64 (27) | −1.98 ± 0.036 | −2.01 ± 0.030 | −2.04 ± 0.030 | −2.04 ± 0.024 | −1.95 ± 0.035 | −1.99 ± 0.034 |

- **Null (real)**: the three sibling gates have no null block. Their check slopes at (2, 4, 8), −1.72, −1.60, −1.67,
  sit above their ensemble slopes by 0.20, 0.19, 0.15: the Gaussian Jensen shift for 2, 4, 8 scalars is 0.16.
  enc.attn's gap is 0.48 ± ~0.1 (0.36 on seeds 0–47) against 0.40 for 1, 3, 7.
- **Null (synthetic, `null.py`, `data/null_synthetic.txt`)**: independent Gaussian scalars at an exact L^-2, 48
  seeds: the check reads −1.84 (sd 0.07) with block 0 live and **−1.39 (sd 0.12)** with it null at (2, 4, 8); −1.92
  at (8, 16, 32). The row's se 0.109 is that sd: the row is heavy-tailed (one χ²₁ per seed at L = 2), not just noisy.
- **Planted wrong exponents** (`gate.py`, the release gate at SMALL_SIZES, Bonferroni over 4000; `data/gate.txt`): at
  8 … 64 the engine's −2 passes and −1, −1.5, −2.5, −3 fail, as measured and with the null block left out. −1 is 33
  se from the ensemble slope. At (2, 4, 8) and 96 seeds −2 still fails as measured, and is underpowered (needs 243)
  with the null block left out.
- **Training reading** (`train.py`: the check's Adam groups continued, base lr 1e-3, same batch, 12 seeds to depth 16,
  6 at 32; `data/train.txt`): α moves 9% of 0.01 per step, 115% after 16, and the gradient grows 30-fold toward its
  training size. At step 16, L⁴·E g² over enc.attn's live blocks is 1.06, 0.75, 1.19 ×10⁻⁵ at L = 8, 16, 32, flat
  along the stack: L^-2, where an L^-1 order would give ×4 per doubling. The siblings alike (dec.attn 1.66, 1.69,
  1.69 ×10⁻⁶). Slopes: −1.93 ± 0.10 at (4, 8, 16), −1.66 ± 0.12 at (8, 16, 32) on 6 seeds (2.8 se, one of 24
  readings). Block 0 stays at 10⁻⁷ of a live block; its α moves 2% of a live one's (the residue, damped by eps).

## 4. What to change

Engine: nothing. `rules[*.hc.alpha_pre]` eps B^-1/2 L^-2 n^-3/2 matches depth −2.0 (above) and width −1.5 (the PR's
−1.51, −1.50, −1.50, −1.56). **No init, multiplier, lr, eps or weight-decay exponent was wrong.**

Checker (general, nothing keyed on names or on "first"):

1. **Block mean over the blocks the derivation reads live.** `onset.cancelled` (onset.py:390) already computes
   `invariant_params` per block of `_blocks` and unions them. Keep the per-block answer (as `invariant_layers`'
   `Ignored.layers`), and in `_module_measure` (validate.py:1385) and `measure` (validate.py:838) average a `param`
   row over the blocks not null. Today `_structural_zeros` skips only a row that is zero in every block, and the
   docstring (validate.py:1423) accepts the first block as "an O(1/L) share": at L = 2 that share is half.
   Moves this row by −0.20; also `enc.0.attn.hc.base_pre` (listed underpowered at −1.56).
2. **No Jensen shift where the averaged entry count changes along the axis.** A stack parameter's seed value averages
   entries × live blocks squares; along depth that count grows, and `fit`'s mean of logs shifts by the slope of
   ψ(k/2) − ln(k/2): 0.40, 0.16 for scalars here, 0.04 to 0.08 for the 4-entry biases. findings_log (2026-11-05, "Far seeds trimmed") already records `hyper_residual` depth `S_pre` at +0.15, 3.4 se. Either fit `param` rows on the log
   of the seed mean with a delete-one jackknife se (law-free), or keep `fit` and have the check subtract the shift
   from the derivation's entry and live-block counts under a stated Gaussian-gradient null.
3. The row then reads −1.83 ± 0.097 at (2, 4, 8) and −1.89 ± 0.038 at (4, 8, 16): inside SMALL_SIZES. At L = 2 one
   live scalar per seed leaves it underpowered at 48 seeds; a stack whose derivation has a null block needs its
   smallest depth above 2 to be powered.
4. `tests/known_misses.py:199`: move the row from `_V41_OFFSETS` to a checker cause until 1–2 land. Detector: a stack
   of scalar gates with a copy-null first block must pass at (2, 4, 8) and a planted L^-1 must fail.

## Not shown

- The O(1/L) drift of the constant is measured, not derived.
- Depth 64 is the largest executed (3.7 GB; 128 exceeds the 6 GB limit). Width 32, 4 experts, one batch only.
- Training scale: 16 Adam steps on one batch, 6 seeds at depth 32. That B stays contracting once `base_res` has trained
  for long (so dev stays the last write, L^-1) is the engine's reading; a B near a permutation would let dev sum over
  blocks. Not tested beyond step 16.
- The Gaussian law behind the 0.40 is checked only through the check-minus-ensemble gaps above.
- `base_pre` and the other gates' rows were measured (same picture: enc.attn `base_pre` ens −1.96 ± 0.027 at 8 … 64)
  but only `alpha_pre`'s rows are committed; `decomp.py`'s raw rows are not (its summary is).
