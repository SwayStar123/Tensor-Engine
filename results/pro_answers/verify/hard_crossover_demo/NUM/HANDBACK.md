NUM worker: numerical checks of P_eff and the first step under realistic token laws. Everything here is [numerical]: measured on init kernels and single first steps, never used as a theory input. Full report with all tables: <scratch>/work/NUM/REPORT.md. Aggregated rows (variant, law, B, kind, P_eff ± se, Gram-only ± se, h, secant, token stats): <scratch>/work/NUM/summary_rows.json. Per-matrix rows are in <scratch>/work/NUM/rows/.

## Reproduction (done before any change)
- `release_shape.py`, unchanged, on HEAD 3e44c25: identical row for row to the diagnosis' `release_shape_dense.json`.
  - QKV/w1/w3: 706–1036, 1190–2067, 2197–3875 at B = 1 / 2 / 4.
  - head: 431, 747, 1198.
  - wo: 11–16, 17–25, 32–48.
- `first_step.py` and `watch.py` no longer run on HEAD (`release_models.py` and `StepMeasure.changes` are gone). I ran them on the diagnosis' commit 22545845a, exported read-only with `git archive` into `NUM/repo43/`; no git state was touched.
  - Rows match `first_step_dense_T128.json` to 2.5e-12 and `watch_dense_default.json` exactly.
  - The full uniform rerun gives the diagnosis' §2: normed P_eff 41–93, slope 32–512 measured −0.285…−0.195 vs law −0.284…−0.192, largest gap 0.005.

## Deviations from the diagnosis' scripts
- **`peff.py` (part A):**
  - It reads all output rows. The diagnosis read a random 256 of them; that subset is kept as a column and agrees with the all-row mean.
  - The split-half estimator is computed exactly from XᵀX and XᵀD (`check_algebra`: equals the original to 1e-9).
  - The head and the loss are computed in 512-position chunks with the cotangent written out by hand. `check_chunked`: every cotangent equals autograd's to ≤ 6.4e-7 (fp32). This is what fits B = 16 in 3.2 GB.
  - Seeds: model seed s ∈ {0, 1, 2}, data seeded by (s, B, law). The diagnosis seeded with B.
  - Added readings: Gram-only (iid noise cotangents), the plug-in with `law.inv_p`'s correction, and head readings target-weighted, targeted-only, untargeted-only and ratio of sums.
- **Real text:** the other worker's token file appeared. I used windows of 1025 tokens at random offsets in the first 8.4M tokens (they may cross document boundaries).
- **`fs_zipf.py` / `watch_zipf.py` (parts B, C):** the diagnosis' readings unchanged. The data law enters by wrapping `validate.draw_inputs` / `draw_targets`: ids iid Zipf, target = ids[p+1]. An assert confirms both passes saw the same batch.
- **HiGHS:** 1.16.0 was installed (pyproject pins 1.15.1). Rules were unaffected; the reproductions are exact.

## A. P_eff at the proxy shape (dense, width 256, seq 1024, vocab 50304; 3 seeds; B = 1, 2, 4, 8, 16)

P_eff at B=1 → B=16, mean of 3 seeds. Secant = `law.secant(256, 2048)` at B=16.

| law | QKV | w1/w3 | w2 | wo | head (uniform rows) | secant, hidden |
|---|---|---|---|---|---|---|
| uniform / uniform | 890–953 → 9600–11800 | 1006–1019 → 10700–12200 | 958 → 7786 | 12.8 → 87 | 454 → 4941 | −0.47 to −0.48 |
| Zipf 1.0 ids, uniform targets | 58 → 48–51 | 108–110 → 104–106 | 88 → 83 | 5.7 → 7.0 | 25 → 27 | −0.05 to −0.10 |
| Zipf 1.0, next token | 39–41 → 27–31 | 75 → 38–39 | 55 → 26 | 2.7 → 2.6 | 22 → 24 | −0.03 to −0.04 |
| Zipf 1.2 ids, uniform targets | 14 → 13–14 | 26 → 28 | 19 → 20 | 2.7 → 2.8 | 7.5 → 8.9 | ≈ −0.02 |
| Zipf 1.2, next token | 10–11 → 8–9 | 14 → 10 | 10 → 7 | 1.5 → 1.5 | 8 → 8 | ≈ −0.01 |
| real ids, uniform targets | 89–90 → 97–102 | 127–129 → 155–156 | 119 → 144 | 7.5 → 15 | 44 → 52 | −0.09 to −0.13 |
| real ids, shuffled targets | 82 → 64–65 | 108–110 → 75–78 | 103 → 67 | 3.4 → 4.3 | 43 → 45 | −0.07 to −0.08 |
| **real text, true next token** | **58–60 → 53–57** | **78–80 → 60** | **69 → 50** | **3.6 → 4.2** | **35 → 43** | **−0.055 to −0.064** |

Seed standard errors are 1–15 %; they are in the report.

**1. Real text puts the demo widths past the crossover at step 1 from init.** At B=16, h = 78–94 for the hidden matrices. The secant 256→2048 is −0.055 to −0.064, inside τ = 0.083. Under uniform ids it is −0.47.

**2. B-dependence.**
- Uniform: 1/P_eff = a + b/B fits within 4 % (11 % for wo).
  - 1/b ≈ 920–1040 per sequence (head 467, wo 14).
  - a ≈ 2–7·10⁻⁵. Block-0 QKV a = 1.9 ± 0.8·10⁻⁵, consistent with 1/50304.
- Every non-uniform law: P_eff is flat, or falls with B when targets are next tokens. The fitted b is ≈ 0 or negative and the a + b/B form fails (residuals 5–17 %). The B = 16 value is the best large-B estimate I have.

**3. Gram-only count ≈ the batch's collision count P²/Σc².** It matches within about 10 %, and is 8–20 % above P²/Σc² for the Zipf laws. Examples:
- uniform: 1027 vs 1004;
- Zipf 1.0: 81–91 vs 73–82;
- Zipf 1.2: 21–22 vs 18–19;
- real: 94–127 vs 89–119.

Deeper layers' Gram-only counts equal block 0's.

**4. Cotangent sharing pulls P_eff below the collision count, mostly through the target unigram.** Real text, B=16:

| matrices | Gram-only | uniform targets | shuffled targets | true next token |
|---|---|---|---|---|
| w1/w3 | 137 | 155 | 76 | 60 |
| QKV | 127 | 97 | 64 | 53 |

- The target unigram costs about ×2; the input–target dependence a further ×1.2–1.3.
- Counterexample: with uniform targets P_eff can exceed the Gram count (155 > 137). The Gram count is not a lower bound.

**5. Head.** The law's uniform-row reading is 2–3.5× below the target-weighted one. Untargeted rows carry only softmax probabilities, a vector shared across positions.
- uniform, B=16: uniform-row 4941, target-weighted 9505, Gram-only 9554;
- real text, next token: 43 / 87 / 132.

**6. Hybrids** (B = 1, 2, 4 only):
- Real text, next token: P_eff 80–120, h 125–185, secant −0.08 to −0.11 (around τ).
- Uniform law: the hybrids' head P_eff is only 44–58 (Gram 600–1400), against dense's 454–1612.

**Estimator reliability.**
- Split-half vs the corrected plug-in: median ratio 1.00 everywhere. The range is 0.96–1.08, except:
  - uniform deeper QKV, 0.86–1.22: at P_eff ≈ 10⁴ the 1/n correction swamps 1/P_eff;
  - w2, up to 1.20: non-Gaussian SwiGLU inputs.
- At small P_eff (Zipf, wo) the two agree within 5 %.
- No zero-cotangent rows anywhere.
- The thin spots are three seeds with Zipf 1.0 (Σc² scatter, se 5–15 %) and real-text windows drawn only from the first 8.4M tokens.

## B. First step executed at CPU sizes (dense, 128 tokens, widths 32–512 × 8 seeds, 1024 × 3 seeds)

Zipf 1.0 over vocab 256 with next-token targets gives P_eff 16–35 (h 24–54); uniform gives 41–93.

| matrices | slope 32–128–512, measured | law | largest \|measured − law\| | 512–1024 gap | levels log(measured/law) |
|---|---|---|---|---|---|
| normed (20) | −0.180 … −0.090 | −0.180 … −0.088 | **0.010** (se ≤ 0.005) | 0.008 | −0.07 … +0.11 (uniform ±0.05) |
| head | −0.038 | −0.031 | 0.006 | 0.005 | — |
| wo | — | — | 0.029 | — | approximate only |
| w2 | — | — | 0.012 | 0.045 (se 0.09) | approximate only |

- Per-doubling gaps are ≤ 0.032, each within 1–1.5 paired se. Each width draws its own Zipf batch, so per-doubling slopes swing (−0.08 to +0.09), but the law swings with them.
- wo and w2 are only approximate, as in the diagnosis.
- **Verdict:** P300's law, with P_eff read from init kernels, still tracks within about 0.01 under Zipf ids with a shared target mean.

## C. Logits' change per group (Zipf 1.0, next token; widths 32 / 128 / 512; 4 seeds)

| group | slope, uniform | slope, Zipf |
|---|---|---|
| all groups jointly | −0.481 | −0.445 ± 0.024 |
| head's own step | −0.148 | −0.049 |
| each hidden matrix's contribution | −0.52 … −0.70 | −0.46 … −0.72 |

Upstream contributions still fall like n^-½ to n^-0.7, even though those matrices' own steps are past the crossover (P_eff 16–35). The logits' row is therefore not explained by the upstream layers' own crossover. This is a second data point for the open backward-kernel coherence theorem.

## Not run
- Hybrids at B = 8 and 16: exceed the 7 GB cap (killed at 7.0–8.3 GB).
- Hybrids under Zipf, real-shuffled and real-uniform laws: not run.
- Width 2048 in B: would exceed 7 GB (width 1024 peaked at 5.0 GB).
- Zipf 1.2 in B: not run.
- No extrapolation to B = 256, as instructed.
- Everything is at init (loss = ln V ± 0.03); nothing past step 1.