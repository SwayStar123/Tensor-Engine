# NUM: P_eff and the first step under realistic token laws (numerical checks only)

Worker NUM, 2026-11-23. Everything here is `[numerical]`: init kernels and single first steps, never an input to the
theory. Work dir: `<scratch>/work/NUM`.
torch 2.15.0+cpu, 2 threads, float64 readings.

## 0. Reproduction (before any change)

- `release_shape.py` unchanged on HEAD (`3e44c25`): `repro_release_shape.json` equals the diagnosis'
  `data/release_shape_dense.json` row for row. Per kind, B = 1 / 2 / 4 sequences: Q/K/V/w1/w3 706–1036 / 1190–2067 /
  2197–3875; w2 960–974 / 1761–1801 / 3175–3215; head 431 / 747 / 1198; wo 11–16 / 17–25 / 32–48. **Reproduced.**
- `first_step.py` (on the diagnosis' commit `22545845a`, exported read-only with `git archive` into `repo43/`; HEAD no
  longer has `release_models.py` nor `StepMeasure.changes`): seed 0, widths 32 and 128, 128 tokens: every row equal to
  `data/first_step_dense_T128.json` to 2.5e-12. The full uniform rerun (8 seeds, 32–512, + 3 seeds at 1024) gives the
  diagnosis' §2 row: normed P_eff 41–93, slopes 32–512 measured −0.285…−0.195 vs law −0.284…−0.192, max gap 0.005.
- `watch.py` on `22545845a`, uniform, seed 0, ratios 1/4/16: all 120 rows equal `data/watch_dense_default.json` (rel.
  diff 0.0).

## 1. Deviations from the diagnosis' scripts (all stated)

`peff.py` (A) extends `release_shape.py`:
1. **All output rows** are read (the diagnosis: a random 256-row subset; that only differs for w1/w3 (704 rows) and the
   head (50304)). The diagnosis' 256-row head reading is kept as a column (`inv_p_sub256`); it agrees with the all-row
   mean within seed noise.
2. Same split-half estimator, evaluated exactly from G = XᵀX and Z = XᵀD (`check_algebra.py`: identical to the
   diagnosis' formula to 1e-9 relative).
3. **Head and loss in 512-position chunks** (no T×V logits), cotangent g = (softmax − onehot)/T built by hand;
   `check_chunked.py`: every Linear's output cotangent equals autograd's full cross entropy to ≤ 6.4e-7 relative (fp32).
   This is what made B = 16 fit in 3.3 GB.
4. **Seeding**: model init seed = data seed index s ∈ {0,1,2}, data RNG `default_rng([s, B, law])`. The diagnosis seeded
   with `torch.manual_seed(B)`. Same model across laws and B for a given s.
5. Extra readings: Gram-only (512 iid Gaussian cotangent columns through the same estimator), plug-in with
   `law.inv_p`'s 1/n correction (estimator cross-check), head target-weighted / targeted-only / untargeted-only / ratio
   of sums.
6. Real text: `DATA/tokens_8M.npy` (first 2²³ tokens of the GPT-2-tokenised FineWeb-Edu stream, uint16, max id 50256;
   appeared during the run). Windows of 1025 at uniform random offsets (may cross document boundaries, EOT 50256 kept).

`fs_zipf.py` (B) is `first_step.py` with the readings unchanged; the law enters by wrapping `validate.draw_inputs` /
`validate.draw_targets` (the shipped path's only data hooks): ids iid Zipf(s) over the model's vocab, targets
= ids[p+1] with the last position a fresh Zipf draw (the brief's "next token of the same iid stream"). An assert checks
both passes (kernel read, `measure_first_step`) drew the identical batch. Uniform = unpatched (data=None).
Note: the batch differs between widths (RNG state after init depends on width), as in the diagnosis; under Zipf the
batch-to-batch spread of P_eff is large, so per-doubling slopes mix batch variance — the law is read on the same batch,
so |measured − law| is still a clean statistic.

`watch_zipf.py` (C) is `watch.py` unchanged under the same wrapper.

Machine: HiGHS 1.16.0 was installed (pyproject pins 1.15.1 for certificate pivots); rules were unaffected (exact
reproduction above).

## 2. A. P_eff at the proxy shape (dense, width 256, seq 1024, vocab 50304), 3 seeds, B = 1…16

P_eff of a kind = 1 / (mean over the kind's matrices of 1/P_eff), per seed; mean ± se over 3 seeds. "QKV b0" reads the
embedding (block 0's attention norm); "w1w3 b0" reads block 0's MLP norm. h = πP_eff/2 − 1; secant = `law.secant(256,
2048, 1/P_eff)` (lr ∝ n⁻¹). Full tables with token stats and head readings: Appendix (`tables_dense.md`).

### P_eff by law and B (dense)

| law | kind | B=1 | B=2 | B=4 | B=8 | B=16 | h @16 | secant @16 |
|---|---|---|---|---|---|---|---|---|
| uniform / uniform | QKV b0 | 953 ± 29 | 1851 ± 40 | 3732 ± 22 | 6535 ± 137 | 11827 ± 210 | 18576 | −0.478 |
| | QKV deeper | 890 ± 6 | 1730 ± 14 | 3180 ± 33 | 5891 ± 140 | 9607 ± 89 | 15089 | −0.473 |
| | w1w3 | 1006–1019 | 1956–1998 | 3651–3857 | 6514–7174 | 10734–12244 | ≥16859 | −0.476…−0.479 |
| | w2 | 958 ± 4 | 1815 ± 0.4 | 3195 ± 15 | 5284 ± 12 | 7786 ± 114 | 12229 | −0.468 |
| | wo | 12.8 ± 0.5 | 21.1 ± 1.6 | 37.4 ± 0.9 | 61.9 ± 0.2 | 87.3 ± 2.7 | 136 | −0.087 |
| | head | 454 ± 20 | 919 ± 135 | 1612 ± 20 | 3043 ± 258 | 4941 ± 50 | 7760 | −0.451 |
| Zipf 1.0 ids / uniform targets | QKV b0 | 57.9 ± 2.4 | 47.5 ± 2.5 | 55.7 ± 1.5 | 48.9 ± 1.8 | 48.0 ± 0.7 | 74 | −0.053 |
| | QKV deeper | 58.4 ± 3.4 | 49.1 ± 1.9 | 57.0 ± 5.7 | 53.4 ± 0.9 | 50.7 ± 0.8 | 79 | −0.055 |
| | w1w3 | 108–110 | 96 | 110–112 | 110 | 104–106 | 163–166 | −0.100 |
| | w2 | 88 ± 9 | 75 ± 1 | 88 ± 8 | 87 ± 3 | 83 ± 4 | 130 | −0.084 |
| | wo | 5.7 ± 0.2 | 6.3 ± 0.6 | 7.2 ± 0.8 | 7.3 ± 0.1 | 7.0 ± 0.5 | 10 | −0.008 |
| | head | 25.5 ± 2.0 | 21.2 ± 0.9 | 24.3 ± 3.1 | 24.4 ± 2.2 | 26.7 ± 1.0 | 41 | −0.031 |
| Zipf 1.0, next token | QKV b0 | 39.3 ± 4.4 | 35.7 ± 0.7 | 35.1 ± 2.5 | 31.1 ± 0.6 | 27.4 ± 0.6 | 42 | −0.032 |
| | QKV deeper | 41.3 ± 4.2 | 36.2 ± 2.0 | 38.8 ± 2.4 | 34.7 ± 2.3 | 31.1 ± 1.0 | 48 | −0.036 |
| | w1w3 | 75 ± 3 | 60 ± 7 | 57–59 | 46–48 | 38–39 | 59–61 | −0.044 |
| | w2 | 54.9 ± 2.1 | 41.7 ± 5.2 | 39.8 ± 5.2 | 31.4 ± 2.3 | 26.4 ± 0.6 | 41 | −0.031 |
| | wo | 2.7 ± 0.1 | 2.7 ± 0.2 | 2.9 ± 0.2 | 2.7 ± 0.1 | 2.6 ± 0.1 | 3 | −0.003 |
| | head | 22.3 ± 2.7 | 21.2 ± 0.9 | 23.5 ± 1.4 | 23.0 ± 1.7 | 23.8 ± 1.3 | 36 | −0.028 |
| Zipf 1.2 ids / uniform targets | QKV | 13.6–13.8 | 13.2–14.0 | 14.3–14.6 | 12.9–14.6 | 13.3–13.9 | 20 | −0.016 |
| | w1w3 / w2 | 25.5–25.7 / 18.8 | 26.8 / 19.4 | 28.0–28.2 / 21.2 | 28.0–28.6 / 20.3 | 28.0–28.1 / 20.3 | 43 / 31 | −0.032 / −0.024 |
| | wo / head | 2.65 / 7.5 | 2.59 / 7.5 | 2.92 / 7.9 | 2.78 / 8.1 | 2.76 / 8.9 | 3 / 13 | −0.003 / −0.010 |
| Zipf 1.2, next token | QKV | 10.1–11.4 | 9.1–10.2 | 9.1–10.2 | 8.4–9.1 | 8.2–9.0 | 12–13 | −0.010…−0.011 |
| | w1w3 / w2 | 14.4–14.5 / 10.1 | 11.4–11.6 / 7.9 | 11.2–11.4 / 8.0 | 10.0–10.1 / 7.1 | 9.7–9.9 / 7.1 | 14 / 10 | −0.012 / −0.008 |
| | wo / head | 1.54 / 7.8 | 1.54 / 7.5 | 1.54 / 7.9 | 1.49 / 7.6 | 1.49 / 7.9 | 1 / 11 | −0.001 / −0.009 |
| real ids / uniform targets | QKV b0 | 88.8 ± 6.4 | 88.1 ± 2.4 | 74.2 ± 3.9 | 87.6 ± 3.9 | 96.5 ± 8.5 | 151 | −0.094 |
| | QKV deeper | 89.6 ± 9.1 | 91.0 ± 4.7 | 81.4 ± 6.6 | 92.4 ± 1.7 | 101.8 ± 9.5 | 159 | −0.098 |
| | w1w3 | 127–129 | 133–134 | 138–140 | 147 | 155–156 | 243–245 | −0.133 |
| | w2 | 119 ± 5 | 121 ± 6 | 128 ± 4 | 132 ± 6 | 144 ± 11 | 225 | −0.127 |
| | wo | 7.5 ± 0.3 | 9.3 ± 1.1 | 9.5 ± 1.4 | 11.6 ± 1.5 | 15.3 ± 0.5 | 23 | −0.018 |
| | head | 43.8 ± 5.1 | 42.0 ± 5.9 | 41.8 ± 3.7 | 45.0 ± 2.1 | 51.7 ± 2.7 | 80 | −0.056 |
| real ids / targets shuffled | QKV b0 | 81.9 ± 11 | 70.5 ± 1.4 | 71.5 ± 3.5 | 66.5 ± 2.8 | 63.5 ± 4.2 | 99 | −0.067 |
| | QKV deeper | 81.5 ± 12 | 72.6 ± 2.3 | 72.0 ± 3.7 | 69.6 ± 4.3 | 65.4 ± 5.8 | 102 | −0.069 |
| | w1w3 | 108–110 | 106–111 | 95 | 90–92 | 75–78 | 118–121 | −0.077…−0.079 |
| | w2 | 103 ± 10 | 98 ± 6 | 83 ± 7 | 81 ± 1 | 67 ± 3 | 105 | −0.070 |
| | wo | 3.4 ± 0.4 | 4.0 ± 0.4 | 4.2 ± 0.3 | 4.1 ± 0.4 | 4.3 ± 0.4 | 6 | −0.005 |
| | head | 42.9 ± 7.4 | 40.2 ± 2.9 | 41.4 ± 3.2 | 43.4 ± 2.9 | 45.2 ± 4.5 | 70 | −0.050 |
| **real text, true next token** | QKV b0 | 58.3 ± 4.9 | 57.3 ± 3.3 | 53.6 ± 6.3 | 52.5 ± 5.6 | 53.1 ± 2.9 | 82 | −0.058 |
| | QKV deeper | 59.9 ± 7.1 | 59.9 ± 0.5 | 59.1 ± 7.3 | 55.3 ± 7.7 | 57.4 ± 2.3 | 89 | −0.062 |
| | w1w3 | 78–80 | 70–71 | 67–68 | 65–67 | 60 | 93–94 | −0.064 |
| | w2 | 68.8 ± 9.5 | 59.6 ± 4.8 | 56.2 ± 6.7 | 53.1 ± 1.4 | 50.0 ± 3.5 | 78 | −0.055 |
| | wo | 3.6 ± 0.4 | 4.2 ± 0.4 | 3.9 ± 0.6 | 4.1 ± 0.3 | 4.2 ± 0.5 | 6 | −0.005 |
| | head | 34.6 ± 3.9 | 36.9 ± 2.3 | 36.3 ± 3.6 | 37.0 ± 4.4 | 42.7 ± 2.9 | 66 | −0.048 |

(Ranges "a–b" = the two sub-kinds, block 0 and deeper, when they agree to within noise; per-sub-kind ± in the appendix.)

### What A shows `[numerical]`

1. **Under every non-uniform law P_eff stops growing with B.** Uniform: 1/P_eff = a + b/B fits to ≤ 4 % (≤ 11 % for wo)
   with b ≈ 1/1000 per sequence (1/b = 920–1040 for every kind but the head, 467, and wo, 14) and a ≈ 2–7·10⁻⁵ (QKV b0
   a = 1.9 ± 0.8 ·10⁻⁵, 1/a ≈ 51,000, consistent with the population collision Σp² = 1/50304 = 2.0·10⁻⁵ but only
   to ±40 %; deeper QKV / w2 /
   head a = 3.7 / 6.7 / 7.3 ·10⁻⁵). Zipf, real: the fitted b is ≈ 0 or **negative** (P_eff falls with B for next-token
   targets: Zipf 1.0 next QKV b0 39 → 27, w1w3 75 → 38, w2 55 → 26; real-next w1w3 79 → 60, w2 69 → 50; real-shuf w2
   103 → 67). The a + b/B form is the wrong form for these laws (fit residuals 5–17 %); the B → ∞ value is not 1/a of
   that fit. Use the B = 16 column as the best large-B estimate; it is at or above the B = 256 value for the laws whose
   P_eff falls with B (the brief asks for no extrapolation; this is a direction only).
2. **Gram-only count = collision count of the batch.** The Gram-only P for block-0 readers matches P²/Σc_v² of the
   batch's ids within ≈ 10 % (uniform B=1: 1027 vs 1004; B=16: 12546 vs 12326; Zipf 1.0: 81–91 vs 73–82; Zipf 1.2: 21–22 vs
   18–19; real: 94–127 vs 89–119), and the deeper layers' Gram-only counts equal block 0's (mixing does not decorrelate
   repeated tokens at init). The Gram-only count is ≈ 8–20 % above P²/Σc² for the Zipf laws (expectation of a ratio, not
   ratio of expectations; not modelled here).
3. **Cotangent sharing lowers P_eff below the collision count, and target structure is the larger part.** Real text,
   QKV b0 at B=16: Gram 127; uniform targets 97; shuffled targets (unigram kept, input–target dependence destroyed) 64;
   true next token 53. MLP (w1/w3) at B=16: 137 / 155 / 76 / 60. So: target unigram (a cotangent mean shared by all
   positions) costs ×2 on the MLP; the input–target dependence a further ×1.2–1.3. With uniform targets the MLP's P_eff
   is *above* its Gram-only count (155 vs 137; Zipf 1.0: 105 vs 85): anti-coherent cotangents are possible — the Gram
   count is not a lower bound.
4. **Real text at the proxy shape: P_eff 50–60 (QKV), 60 (w1/w3), 50 (w2), 4 (wo), 43 (head) at B=16.** h = 78–94 for
   the hidden matrices: **the demo widths 256–2048 are past the crossover** at step 1 from init, and the law's secant
   256→2048 is −0.055 … −0.064, inside τ = 0.083. Zipf 1.0 next-token (a cruder model of text) is lower still (27–39,
   secant −0.03 … −0.04); Zipf 1.2 is ≈ 7–10.
5. **wo**: 2.6–4.3 for every Zipf/real law (12.8–87 uniform). Its input is the attention output, near-identical across
   positions at init; P_eff ≈ 1.5 under Zipf 1.2. Its secant is ≈ 0 under every law.
6. **Head**: the uniform-row reading (the law's) is 2–3.5× below the target-weighted one, because untargeted rows' cotangent
   is softmax probability only (a positive, position-shared vector). Uniform: uniform-row 4941, target-weighted 9505,
   Gram 9554 at B=16. Real next: 43 / 87 / 132. Untargeted rows are 72 % (uniform, B=16) to 99 % (Zipf 1.2, B=1)
   of the 50304 rows, so the uniform-row mean is close to the untargeted-row value (uniform B=16: 4941 vs 4170;
   real-next B=16: 43 vs 40). Under next-token targets the targeted rows alone read 75–100 (Zipf 1.0, real), the
   target-weighted mean is pulled down by the most frequent targets (ratio of sums 23 / 44). The diagnosis' 256-row subset matches the all-row mean (e.g. uniform
   B=16 4889 ± 109 vs 4941 ± 50).

### Hybrids (GDN, KDA), B = 1, 2, 4 only (B = 8 and 16 exceed the 7 GB cap: killed at 7.0–8.3 GB)

| law | kind | GDN B=1 / 2 / 4 | KDA B=1 / 2 / 4 |
|---|---|---|---|
| uniform | QKV b0 (attention-free block 0: delta-rule q/k/v) | 1015 / 2032 / 3942 | 1017 / 2029 / 3814 |
| | QKV deeper | 491 / 636 / 807 | 437 / 586 / 747 |
| | w1w3 deeper | 710 / 1088 / 1528 | 668 / 1030 / 1367 |
| | wo | 17.7 / 19.0 / 21.0 | 12.5 / 13.9 / 15.3 |
| | head | 53 / 55 / 58 (Gram 670 / 1401) | 44 / 49 / 50 (Gram 608 / 1137) |
| | a_proj / f_down | 566 / 945 / 1337 | 573 / 796 / 1017 |
| | f_up (fan 8) | — | 179 / 187 / 211 |
| real next | QKV b0 / deeper | 89 / 93 / 91 ; 83 / 83 / 82 | 88 / 91 / 90 ; 83 / 84 / 81 |
| | w1w3 / w2 | 81–101 / 87–108 | 82–103 / 88–108 |
| | wo | 6.9 / 6.9 / 6.6 | 6.8 / 6.7 / 6.2 |
| | head | 30 / 32 / 31 | 29 / 31 / 30 |
| | gates (a/b/g_proj, f_down) | 94–119 | 82–113 |
| | f_up | — | 66 / 70 / 68 |

Hybrids under real text: P_eff 80–120, h 125–185, secant −0.08 … −0.11 (around τ). Note: the hybrids' **uniform-law head
P_eff is 44–58, not ~500–1600 as dense**, and nearly B-independent (its Gram count is 600–1400): the hybrid's final
hidden states carry a large shared cotangent direction at init. `f_up`'s secant column is not meaningful (fixed fan 8).
Full hybrid tables: `tables_hybrid.md`.

### Estimator reliability (flags)

- Split-half vs plug-in with `law.inv_p`'s 1/n correction (`estimator_check.out`): median ratio 1.00 for every law and
  kind; range 0.96–1.08 except uniform deeper QKV (0.86–1.22: at P_eff ≈ 10⁴ the 1/n = 1/256 correction is 40× larger
  than 1/P_eff and the plug-in is noise) and w2 (1.00–1.20: non-Gaussian SwiGLU coordinates, which the 1/n correction
  assumes). **At small P_eff (Zipf, wo) both agree to ≤ 5 %**; the 1/n correction is not the problem there, the
  correction is only fragile when P_eff ≫ n.
- Zero-cotangent rows: none in any run (`zero_rows` = 0 everywhere).
- Zipf rows: batch-to-batch scatter of Σc²/P² is large for s = 1.0 (one token holds p₁ = 0.088): seed se on P_eff is
  5–15 % at B ≤ 4. Three seeds are thin there; the B-trend claims above use B=1 vs 16 where they exceed 3 se.
- Real-text windows are drawn from the first 8.4 M tokens only (a few thousand documents); seed se 5–15 %.
- Everything is at init (loss 10.98–11.02 = ln 50304 ± 0.03). The real-text input–target effect at init enters only
  through bigram statistics read by a random head.

## 3. B. First step executed at CPU sizes under Zipf (dense, base width 32, vocab 256, seq 16, 128 tokens)

`fs_zipf.py`, widths 32–512 × 8 seeds, width 1024 × 3 seeds; `summary.py` (diagnosis' table) per law. Zipf 1.0 over 256
tokens: batch Σc²/P² = 0.051 (range 0.030–0.089), distinct ≈ 62 of 128; population 1/(1/128 + Σp²) = 19.4.

| law | class | P_eff | h | log(measured/law), all widths & seeds | slope 32–128–512: measured | law | max \|meas − law\| | slope 512–1024: measured | law | max \|gap\| |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform (rerun) | normed (20) | 41–93 | 63–145 | −0.042 … +0.054 | −0.285 … −0.195 | −0.284 … −0.192 | 0.005 | −0.086 … −0.045 | −0.085 … −0.043 | 0.004 |
| | wo (4) | 13–24 | 20–37 | −0.039 … +0.108 | −0.190 … −0.150 | −0.175 … −0.131 | 0.022 | −0.072 … +0.014 | −0.066 … +0.021 | 0.010 |
| | w2 (4) | 96–104 | 149–162 | −0.165 … −0.031 | −0.206 … −0.195 | −0.234 … −0.208 | 0.030 | −0.039 … −0.015 | −0.040 … −0.011 | 0.009 |
| | head | 28 | 44 | −0.019 … +0.036 | −0.157 | −0.156 | 0.001 | +0.030 | +0.024 | 0.006 |
| **Zipf 1.0, next token** | normed (20) | 16–35 | 24–54 | −0.067 … +0.108 | −0.180 … −0.090 | −0.180 … −0.088 | **0.010** (se ≤ 0.005) | −0.044 … +0.125 | −0.043 … +0.123 | 0.008 |
| | wo (4) | 8–12 | 11–18 | −0.082 … +0.137 | −0.137 … −0.052 | −0.123 … −0.027 | 0.029 | −0.022 … +0.051 | −0.026 … +0.063 | 0.013 |
| | w2 (4) | 26–40 | 39–63 | −0.308 … −0.074 | −0.149 … −0.114 | −0.153 … −0.102 | 0.012 | +0.026 … +0.093 | +0.051 … +0.138 | 0.045 (se 0.09) |
| | head | 10 | 15 | −0.027 … +0.064 | −0.038 | −0.031 | 0.006 | +0.065 | +0.059 | 0.005 |

Per doubling (Zipf, 8 seeds): normed max gap 0.032 / 0.024 / 0.017 / 0.012 on 32–64 / 64–128 / 128–256 / 256–512, each
within ~1–1.5 paired se (se up to 0.030 / 0.022 / 0.011 / 0.009). Measured and law slopes swing together (e.g. 128–256
−0.08 … +0.09) because each width draws its own Zipf batch.

**Verdict B `[numerical]`: the law with P_eff read from init kernels survives a Zipf id law with next-token targets
on the shipped path.** Slopes track within 0.010 on the diagnosis' window for the 20 normed-input matrices and within
0.008 on 512–1024; the head within 0.006. Levels widen from ±0.05 to −0.07 … +0.11 (normed). As in the diagnosis, wo
(gap ≤ 0.029) and w2 (levels to −0.31, slope gap ≤ 0.012 on the main window, 0.045 on 512–1024 with se 0.09) are only
approximate (non-Gaussian inputs). Under this law P_eff ≈ 16–35, so the crossover is reached by width ≈ 50 and the
slopes are −0.09 … −0.18 (uniform: −0.20 … −0.29).

## 4. C. Logits' change per group under Zipf (`watch_zipf.py`, `groups.py`; widths 32/128/512, 4 seeds, eps default)

Slope of each group's contribution to the logits' change, 32→512 (uniform = the diagnosis' `watch_dense_default.json`,
reproduced exactly for seed 0):

| group | uniform | Zipf 1.0 next |
|---|---|---|
| all groups jointly | −0.481 ± 0.013 | −0.445 ± 0.024 |
| head's own step (`out.weight`) | −0.148 ± 0.008 | −0.049 ± 0.036 |
| hidden matrices (28), range | −0.52 … −0.70 | −0.46 … −0.72 |
| norms' gains | −0.47 … −0.55 | −0.49 … −0.59 |
| embedding (`tok.weight`) | −0.501 ± 0.016 | −0.480 ± 0.020 |

Under Zipf the head's own step is near flat (P_eff 10, h 15), but **every upstream matrix's contribution to the logits
still falls like n^−½ … n^−0.7**, although their own steps now have P_eff 16–35 (past the crossover at these widths).
The joint logits' change moves only from −0.48 to −0.45. So the logits' row is not explained by the upstream layers' own
crossover: their own action is coherent here, and the readout still reads their change at ≈ n^−½. This is the backward-
kernel coherence the diagnosis flagged as the open theorem; this run is a second data point for it.
Per-group rows: `groups_zipf.out`, `groups_uniform.out`.

## 5. What did not run, and why

- Hybrids at B = 8, 16: exceed the 7 GB cap (killed at 7.0–8.3 GB). Hybrids ran only uniform and real-next.
- Dense B = 32+: not attempted (B = 16 peaks at 3.2 GB; 32 likely fits but was not asked for).
- Zipf runs for hybrids, real-shuf/unif for hybrids: not run (time; "if cheap").
- Width 2048 at CPU sizes (B): not run (1024 peaked at 5.0 GB; 2048 would exceed 7 GB on the graph path).
- Zipf 1.2 for part B, and real text in B: not run (the latter is excluded by the brief: no token remapping).
- No extrapolation to B = 256 (not my job). Under the non-uniform laws P_eff is flat or falling in B over 1–16.

## 6. Files

- Scripts: `peff.py`, `analyze_peff.py`, `make_tables.py`, `summary_json.py`, `estimator_check.py`, `check_chunked.py`,
  `check_algebra.py`, `fs_zipf.py`, `watch_zipf.py`, `guard.sh`, `run_*.sh`; diagnosis copies unchanged: `law.py`,
  `release_shape.py`, `first_step.py`, `summary.py`, `groups.py`, `watch.py`, `null.py`, ...
- Rows: `rows/dense_<law>.json` (per matrix, seed, B: inv_p, inv_p_gram, inv_p_plugin, head readings, token stats),
  `rows/hyb_{gdn,kda}_{uniform,real-next}.json`, `rows/fs_dense_T128_{zipf1.0-next,uniform}_all.json`,
  `rows/watch_dense_zipf1.0-next.json`; aggregated `summary_rows.json` (406 rows: variant, law, B, kind, P_eff ± se,
  Gram ± se, h, secant, token stats).
- Logs: `repro.out`, `run_*.out`, `analyze_synth.out`, `analyze_real.out`, `estimator_check.out`,
  `summary_fs_T128*.out`, `groups_*.out`, `check_*.out`.

## Appendix: full tables (dense) — token stats, P_eff ± se per kind, Gram-only, h, secant, head readings

#### dense, uniform (3 seeds)

| B | P | ids Σc²/P² (1/·) | ids Σc³/(PΣc²) | ids distinct | targets Σc²/P² (1/·) | targets distinct |
|---|---|---|---|---|---|---|
| 1 | 1024 | 9.96e-04 (1004) | 1.02e-03 | 1014 | 9.98e-04 (1002) | 1013 |
| 2 | 2048 | 5.07e-04 (1974) | 5.24e-04 | 2010 | 5.13e-04 (1950) | 1999 |
| 4 | 4096 | 2.64e-04 (3792) | 2.81e-04 | 3934 | 2.66e-04 (3760) | 3920 |
| 8 | 8192 | 1.42e-04 (7046) | 1.59e-04 | 7562 | 1.43e-04 (6993) | 7527 |
| 16 | 16384 | 8.11e-05 (12326) | 9.64e-05 | 13968 | 8.08e-05 (12384) | 13992 |

| kind | P_eff B=1 | P_eff B=2 | P_eff B=4 | P_eff B=8 | P_eff B=16 | Gram-only B=1 / 16 | h B=1 / 16 | secant B=1 / 16 |
|---|---|---|---|---|---|---|---|---|
| QKV b0 | 953 ± 29 | 1851 ± 40 | 3732 ± 22 | 6535 ± 1.4e+02 | 1.183e+04 ± 2.1e+02 | 1027 / 1.255e+04 | 1496 / 18576 | -0.331 / -0.478 |
| QKV deeper | 889.8 ± 5.5 | 1729 ± 14 | 3180 ± 33 | 5891 ± 1.4e+02 | 9606 ± 89 | 1010 / 1.081e+04 | 1397 / 15089 | -0.323 / -0.473 |
| w1w3 b0 | 1019 ± 8.6 | 1998 ± 11 | 3857 ± 36 | 7174 ± 64 | 1.224e+04 ± 1.9e+02 | 1012 / 1.266e+04 | 1599 / 19233 | -0.337 / -0.479 |
| w1w3 deeper | 1006 ± 9.6 | 1956 ± 5.1 | 3651 ± 13 | 6514 ± 45 | 1.073e+04 ± 1e+02 | 1004 / 1.093e+04 | 1579 / 16859 | -0.336 / -0.476 |
| w2 | 957.7 ± 3.7 | 1815 ± 0.39 | 3195 ± 15 | 5284 ± 12 | 7786 ± 1.1e+02 | 966 / 7840 | 1503 / 12229 | -0.331 / -0.468 |
| wo | 12.8 ± 0.54 | 21.14 ± 1.6 | 37.43 ± 0.93 | 61.91 ± 0.2 | 87.26 ± 2.7 | 13.99 / 93.73 | 19 / 136 | -0.015 / -0.087 |
| head | 454.3 ± 20 | 919.3 ± 1.3e+02 | 1612 ± 20 | 3043 ± 2.6e+02 | 4941 ± 50 | 986.4 / 9554 | 713 / 7760 | -0.248 / -0.451 |

Head readings (P_eff mean ± se): | B | uniform-row | target-weighted | targeted rows only | untargeted rows only | ratio of sums | Gram-only |
|---|---|---|---|---|---|---|
| 1 | 454.3 ± 20 | 984.6 ± 12 | 984.5 ± 11 | 449.4 ± 20 | 984.4 ± 12 | 986.4 ± 14 |
| 2 | 919.3 ± 1.3e+02 | 1893 ± 4.9 | 1894 ± 3.7 | 900.9 ± 1.3e+02 | 1893 ± 4.9 | 1910 ± 15 |
| 4 | 1612 ± 20 | 3504 ± 42 | 3505 ± 44 | 1541 ± 20 | 3502 ± 43 | 3539 ± 84 |
| 8 | 3043 ± 2.6e+02 | 6005 ± 27 | 6007 ± 29 | 2803 ± 2.6e+02 | 5998 ± 27 | 6124 ± 50 |
| 16 | 4941 ± 50 | 9505 ± 25 | 9500 ± 41 | 4170 ± 54 | 9488 ± 25 | 9554 ± 3.3e+02 |

#### dense, zipf1.0-unif (3 seeds)

| B | P | ids Σc²/P² (1/·) | ids Σc³/(PΣc²) | ids distinct | targets Σc²/P² (1/·) | targets distinct |
|---|---|---|---|---|---|---|
| 1 | 1024 | 1.21e-02 (82) | 5.30e-02 | 613 | 9.91e-04 (1009) | 1016 |
| 2 | 2048 | 1.40e-02 (72) | 6.38e-02 | 1071 | 5.06e-04 (1975) | 2010 |
| 4 | 4096 | 1.25e-02 (80) | 6.27e-02 | 1937 | 2.65e-04 (3776) | 3927 |
| 8 | 8192 | 1.28e-02 (78) | 6.38e-02 | 3367 | 1.42e-04 (7060) | 7572 |
| 16 | 16384 | 1.32e-02 (76) | 6.63e-02 | 5661 | 8.10e-05 (12349) | 13968 |

| kind | P_eff B=1 | P_eff B=2 | P_eff B=4 | P_eff B=8 | P_eff B=16 | Gram-only B=1 / 16 | h B=1 / 16 | secant B=1 / 16 |
|---|---|---|---|---|---|---|---|---|
| QKV b0 | 57.89 ± 2.4 | 47.46 ± 2.5 | 55.71 ± 1.5 | 48.93 ± 1.8 | 47.96 ± 0.7 | 90.27 / 83.98 | 90 / 74 | -0.062 / -0.053 |
| QKV deeper | 58.43 ± 3.4 | 49.1 ± 1.9 | 56.96 ± 5.7 | 53.42 ± 0.92 | 50.7 ± 0.79 | 90.06 / 84.41 | 91 / 79 | -0.063 / -0.055 |
| w1w3 b0 | 110 ± 6.6 | 95.8 ± 2.3 | 112.4 ± 6.5 | 110.4 ± 1.8 | 104.3 ± 2.4 | 90.58 / 83.92 | 172 / 163 | -0.104 / -0.100 |
| w1w3 deeper | 108.5 ± 7.4 | 95.61 ± 3 | 109.9 ± 9 | 110 ± 2.1 | 106.3 ± 5.4 | 90.26 / 85.14 | 169 / 166 | -0.103 / -0.101 |
| w2 | 87.95 ± 9 | 74.98 ± 1.3 | 87.58 ± 8.4 | 86.74 ± 2.6 | 83.38 ± 4.4 | 90.13 / 82.68 | 137 / 130 | -0.088 / -0.084 |
| wo | 5.745 ± 0.24 | 6.292 ± 0.58 | 7.223 ± 0.81 | 7.294 ± 0.1 | 6.995 ± 0.51 | 5.864 / 7.199 | 8 / 10 | -0.006 / -0.008 |
| head | 25.48 ± 2 | 21.16 ± 0.86 | 24.26 ± 3.1 | 24.38 ± 2.2 | 26.67 ± 1 | 91.95 / 86.32 | 39 / 41 | -0.030 / -0.031 |

Head readings (P_eff mean ± se): | B | uniform-row | target-weighted | targeted rows only | untargeted rows only | ratio of sums | Gram-only |
|---|---|---|---|---|---|---|
| 1 | 25.48 ± 2 | 84.27 ± 5.9 | 84.32 ± 6 | 25.12 ± 1.9 | 84.27 ± 5.9 | 91.95 ± 5.2 |
| 2 | 21.16 ± 0.86 | 72.09 ± 0.82 | 72.13 ± 0.95 | 20.55 ± 0.85 | 72.1 ± 0.84 | 77.22 ± 1.7 |
| 4 | 24.26 ± 3.1 | 81.99 ± 7.5 | 81.77 ± 7.5 | 22.9 ± 3 | 81.86 ± 7.4 | 88.5 ± 6.4 |
| 8 | 24.38 ± 2.2 | 78.93 ± 1.7 | 79.24 ± 1.4 | 21.73 ± 2.1 | 78.09 ± 1.9 | 85.46 ± 2.4 |
| 16 | 26.67 ± 1 | 76.7 ± 1.6 | 76.73 ± 1.8 | 21.34 ± 0.97 | 75.99 ± 1.4 | 86.32 ± 3.1 |

#### dense, zipf1.0-next (3 seeds)

| B | P | ids Σc²/P² (1/·) | ids Σc³/(PΣc²) | ids distinct | targets Σc²/P² (1/·) | targets distinct |
|---|---|---|---|---|---|---|
| 1 | 1024 | 1.38e-02 (73) | 6.44e-02 | 610 | 1.37e-02 (73) | 610 |
| 2 | 2048 | 1.37e-02 (73) | 6.43e-02 | 1076 | 1.37e-02 (73) | 1076 |
| 4 | 4096 | 1.21e-02 (82) | 6.09e-02 | 1963 | 1.21e-02 (82) | 1961 |
| 8 | 8192 | 1.26e-02 (80) | 6.28e-02 | 3362 | 1.26e-02 (79) | 3362 |
| 16 | 16384 | 1.29e-02 (78) | 6.43e-02 | 5741 | 1.29e-02 (78) | 5740 |

| kind | P_eff B=1 | P_eff B=2 | P_eff B=4 | P_eff B=8 | P_eff B=16 | Gram-only B=1 / 16 | h B=1 / 16 | secant B=1 / 16 |
|---|---|---|---|---|---|---|---|---|
| QKV b0 | 39.28 ± 4.4 | 35.74 ± 0.67 | 35.07 ± 2.5 | 31.12 ± 0.61 | 27.41 ± 0.64 | 81.36 / 87.35 | 61 / 42 | -0.044 / -0.032 |
| QKV deeper | 41.31 ± 4.2 | 36.22 ± 2 | 38.83 ± 2.4 | 34.66 ± 2.3 | 31.08 ± 0.99 | 81.64 / 86.31 | 64 / 48 | -0.046 / -0.036 |
| w1w3 b0 | 74.75 ± 2.7 | 60.34 ± 6.5 | 57.43 ± 7.2 | 46.2 ± 1.7 | 38.34 ± 1.3 | 79.9 / 85.52 | 116 / 59 | -0.077 / -0.043 |
| w1w3 deeper | 74.93 ± 2.8 | 60.23 ± 7.1 | 58.5 ± 6.8 | 47.56 ± 2.3 | 39.32 ± 1.7 | 81.13 / 86.46 | 117 / 61 | -0.077 / -0.044 |
| w2 | 54.85 ± 2.1 | 41.71 ± 5.2 | 39.77 ± 5.2 | 31.44 ± 2.3 | 26.44 ± 0.59 | 79.4 / 83.69 | 85 / 41 | -0.059 / -0.031 |
| wo | 2.745 ± 0.11 | 2.732 ± 0.23 | 2.902 ± 0.22 | 2.725 ± 0.13 | 2.604 ± 0.13 | 5.466 / 7.458 | 3 / 3 | -0.003 / -0.003 |
| head | 22.27 ± 2.7 | 21.2 ± 0.88 | 23.52 ± 1.4 | 23.03 ± 1.7 | 23.78 ± 1.3 | 80.88 / 84.13 | 34 / 36 | -0.026 / -0.028 |

Head readings (P_eff mean ± se): | B | uniform-row | target-weighted | targeted rows only | untargeted rows only | ratio of sums | Gram-only |
|---|---|---|---|---|---|---|
| 1 | 22.27 ± 2.7 | 55.46 ± 5.5 | 71.8 ± 6.1 | 22.09 ± 2.7 | 46.43 ± 5.1 | 80.88 ± 5 |
| 2 | 21.2 ± 0.88 | 48.24 ± 2 | 72.01 ± 4.1 | 20.88 ± 0.86 | 33.62 ± 3.1 | 79.9 ± 2.8 |
| 4 | 23.52 ± 1.4 | 50.01 ± 2.2 | 83.52 ± 4.2 | 22.85 ± 1.4 | 31.68 ± 2.5 | 91.3 ± 3.8 |
| 8 | 23.03 ± 1.7 | 43.9 ± 3.8 | 78.22 ± 0.53 | 21.93 ± 1.7 | 26.66 ± 4.2 | 88.39 ± 2.7 |
| 16 | 23.78 ± 1.3 | 39.91 ± 2 | 75.32 ± 0.75 | 21.86 ± 1.2 | 22.92 ± 1.5 | 84.13 ± 2.3 |

#### dense, zipf1.2-unif (3 seeds)

| B | P | ids Σc²/P² (1/·) | ids Σc³/(PΣc²) | ids distinct | targets Σc²/P² (1/·) | targets distinct |
|---|---|---|---|---|---|---|
| 1 | 1024 | 5.68e-02 (18) | 1.62e-01 | 347 | 9.99e-04 (1001) | 1012 |
| 2 | 2048 | 5.59e-02 (18) | 1.62e-01 | 596 | 5.07e-04 (1973) | 2010 |
| 4 | 4096 | 5.45e-02 (18) | 1.59e-01 | 1010 | 2.65e-04 (3778) | 3927 |
| 8 | 8192 | 5.57e-02 (18) | 1.63e-01 | 1706 | 1.43e-04 (7013) | 7542 |
| 16 | 16384 | 5.58e-02 (18) | 1.63e-01 | 2834 | 8.12e-05 (12315) | 13962 |

| kind | P_eff B=1 | P_eff B=2 | P_eff B=4 | P_eff B=8 | P_eff B=16 | Gram-only B=1 / 16 | h B=1 / 16 | secant B=1 / 16 |
|---|---|---|---|---|---|---|---|---|
| QKV b0 | 13.6 ± 0.89 | 13.17 ± 1.4 | 14.26 ± 0.8 | 12.85 ± 0.32 | 13.32 ± 0.47 | 21.23 / 21.12 | 20 / 20 | -0.016 / -0.016 |
| QKV deeper | 13.79 ± 0.46 | 13.97 ± 0.97 | 14.58 ± 0.67 | 14.55 ± 0.46 | 13.92 ± 0.19 | 21.05 / 21.32 | 21 / 21 | -0.016 / -0.016 |
| w1w3 b0 | 25.49 ± 0.89 | 26.77 ± 2 | 28.04 ± 0.97 | 28.56 ± 1.6 | 28.14 ± 1.1 | 20.94 / 21.87 | 39 / 43 | -0.030 / -0.032 |
| w1w3 deeper | 25.68 ± 0.69 | 26.73 ± 1.4 | 28.19 ± 0.46 | 28.01 ± 1.7 | 27.95 ± 0.64 | 20.72 / 21.56 | 39 / 43 | -0.030 / -0.032 |
| w2 | 18.81 ± 0.65 | 19.35 ± 1.3 | 21.21 ± 0.4 | 20.31 ± 1 | 20.25 ± 0.62 | 20.76 / 21.2 | 29 / 31 | -0.022 / -0.024 |
| wo | 2.651 ± 0.013 | 2.592 ± 0.055 | 2.915 ± 0.056 | 2.783 ± 0.18 | 2.758 ± 0.079 | 2.736 / 2.884 | 3 / 3 | -0.003 / -0.003 |
| head | 7.533 ± 0.46 | 7.489 ± 0.12 | 7.945 ± 0.3 | 8.091 ± 0.48 | 8.943 ± 0.36 | 20.48 / 21.38 | 11 / 13 | -0.009 / -0.010 |

Head readings (P_eff mean ± se): | B | uniform-row | target-weighted | targeted rows only | untargeted rows only | ratio of sums | Gram-only |
|---|---|---|---|---|---|---|
| 1 | 7.533 ± 0.46 | 17.76 ± 0.13 | 17.72 ± 0.13 | 7.446 ± 0.46 | 17.77 ± 0.13 | 20.48 ± 0.54 |
| 2 | 7.489 ± 0.12 | 17.9 ± 0.8 | 17.96 ± 0.82 | 7.312 ± 0.12 | 17.81 ± 0.77 | 21.3 ± 0.29 |
| 4 | 7.945 ± 0.3 | 18.51 ± 0.44 | 18.53 ± 0.42 | 7.58 ± 0.3 | 18.44 ± 0.45 | 21.53 ± 0.25 |
| 8 | 8.091 ± 0.48 | 18.07 ± 0.25 | 18.1 ± 0.23 | 7.375 ± 0.46 | 17.88 ± 0.26 | 20.62 ± 0.049 |
| 16 | 8.943 ± 0.36 | 18.13 ± 0.085 | 18.09 ± 0.13 | 7.494 ± 0.36 | 17.8 ± 0.027 | 21.38 ± 0.32 |

#### dense, zipf1.2-next (3 seeds)

| B | P | ids Σc²/P² (1/·) | ids Σc³/(PΣc²) | ids distinct | targets Σc²/P² (1/·) | targets distinct |
|---|---|---|---|---|---|---|
| 1 | 1024 | 5.34e-02 (19) | 1.53e-01 | 351 | 5.35e-02 (19) | 351 |
| 2 | 2048 | 5.54e-02 (18) | 1.58e-01 | 599 | 5.54e-02 (18) | 600 |
| 4 | 4096 | 5.26e-02 (19) | 1.53e-01 | 1036 | 5.27e-02 (19) | 1036 |
| 8 | 8192 | 5.54e-02 (18) | 1.60e-01 | 1716 | 5.55e-02 (18) | 1714 |
| 16 | 16384 | 5.45e-02 (18) | 1.59e-01 | 2823 | 5.45e-02 (18) | 2821 |

| kind | P_eff B=1 | P_eff B=2 | P_eff B=4 | P_eff B=8 | P_eff B=16 | Gram-only B=1 / 16 | h B=1 / 16 | secant B=1 / 16 |
|---|---|---|---|---|---|---|---|---|
| QKV b0 | 10.13 ± 0.62 | 9.052 ± 0.15 | 9.136 ± 0.14 | 8.377 ± 0.15 | 8.226 ± 0.23 | 22.43 / 21.77 | 15 / 12 | -0.012 / -0.010 |
| QKV deeper | 11.36 ± 0.45 | 10.15 ± 0.15 | 10.22 ± 0.41 | 9.095 ± 0.18 | 9.041 ± 0.28 | 22.16 / 21.62 | 17 / 13 | -0.013 / -0.011 |
| w1w3 b0 | 14.39 ± 1.2 | 11.57 ± 0.37 | 11.37 ± 0.16 | 10.08 ± 0.16 | 9.856 ± 0.13 | 22.23 / 21.7 | 22 / 14 | -0.017 / -0.012 |
| w1w3 deeper | 14.51 ± 1.2 | 11.4 ± 0.31 | 11.19 ± 0.25 | 9.959 ± 0.11 | 9.698 ± 0.14 | 21.99 / 21.68 | 22 / 14 | -0.017 / -0.011 |
| w2 | 10.14 ± 1 | 7.859 ± 0.27 | 8.005 ± 0.3 | 7.118 ± 0.061 | 7.062 ± 0.055 | 21.88 / 20.97 | 15 / 10 | -0.012 / -0.008 |
| wo | 1.544 ± 0.042 | 1.54 ± 0.064 | 1.539 ± 0.032 | 1.488 ± 0.021 | 1.493 ± 0.035 | 2.688 / 2.946 | 1 / 1 | -0.001 / -0.001 |
| head | 7.819 ± 0.13 | 7.452 ± 0.22 | 7.916 ± 0.61 | 7.63 ± 0.47 | 7.948 ± 0.48 | 21.6 / 22.15 | 11 / 11 | -0.009 / -0.009 |

Head readings (P_eff mean ± se): | B | uniform-row | target-weighted | targeted rows only | untargeted rows only | ratio of sums | Gram-only |
|---|---|---|---|---|---|---|
| 1 | 7.819 ± 0.13 | 10.94 ± 0.14 | 17.06 ± 1.1 | 7.79 ± 0.13 | 8.252 ± 0.13 | 21.6 ± 0.78 |
| 2 | 7.452 ± 0.22 | 9.65 ± 0.12 | 16.85 ± 0.83 | 7.403 ± 0.22 | 6.827 ± 0.19 | 20.77 ± 0.49 |
| 4 | 7.916 ± 0.61 | 9.769 ± 0.72 | 18.34 ± 0.59 | 7.823 ± 0.61 | 7.257 ± 0.61 | 22.1 ± 0.91 |
| 8 | 7.63 ± 0.47 | 8.851 ± 0.5 | 16.63 ± 0.45 | 7.488 ± 0.47 | 6.905 ± 0.47 | 21.1 ± 0.58 |
| 16 | 7.948 ± 0.48 | 8.721 ± 0.48 | 17.46 ± 0.54 | 7.7 ± 0.47 | 7.001 ± 0.35 | 22.15 ± 0.32 |

#### dense, real-unif (3 seeds)

| B | P | ids Σc²/P² (1/·) | ids Σc³/(PΣc²) | ids distinct | targets Σc²/P² (1/·) | targets distinct |
|---|---|---|---|---|---|---|
| 1 | 1024 | 9.41e-03 (106) | 2.85e-02 | 507 | 9.98e-04 (1002) | 1013 |
| 2 | 2048 | 8.94e-03 (112) | 2.94e-02 | 889 | 5.08e-04 (1969) | 2008 |
| 4 | 4096 | 8.73e-03 (115) | 3.18e-02 | 1542 | 2.63e-04 (3798) | 3938 |
| 8 | 8192 | 8.13e-03 (123) | 3.14e-02 | 2789 | 1.41e-04 (7073) | 7579 |
| 16 | 16384 | 7.96e-03 (126) | 3.14e-02 | 4592 | 8.11e-05 (12337) | 13955 |

| kind | P_eff B=1 | P_eff B=2 | P_eff B=4 | P_eff B=8 | P_eff B=16 | Gram-only B=1 / 16 | h B=1 / 16 | secant B=1 / 16 |
|---|---|---|---|---|---|---|---|---|
| QKV b0 | 88.83 ± 6.4 | 88.05 ± 2.4 | 74.21 ± 3.9 | 87.57 ± 3.9 | 96.54 ± 8.5 | 113.6 / 135.1 | 139 / 151 | -0.088 / -0.094 |
| QKV deeper | 89.61 ± 9.1 | 90.96 ± 4.7 | 81.39 ± 6.6 | 92.35 ± 1.7 | 101.8 ± 9.5 | 114.4 / 134.6 | 140 / 159 | -0.089 / -0.098 |
| w1w3 b0 | 129.3 ± 9.1 | 132.5 ± 5.7 | 137.7 ± 7.1 | 146.8 ± 2.7 | 155.2 ± 9.9 | 113.9 / 136.7 | 202 / 243 | -0.117 / -0.133 |
| w1w3 deeper | 126.5 ± 8.2 | 133.9 ± 5.9 | 140.3 ± 1.2 | 147.2 ± 2.2 | 156.4 ± 9.8 | 114.3 / 135.7 | 198 / 245 | -0.115 / -0.134 |
| w2 | 118.8 ± 5 | 120.7 ± 6.4 | 128.2 ± 4 | 131.9 ± 5.5 | 144.2 ± 11 | 120.6 / 145.5 | 186 / 225 | -0.110 / -0.127 |
| wo | 7.453 ± 0.34 | 9.3 ± 1.1 | 9.509 ± 1.4 | 11.59 ± 1.5 | 15.25 ± 0.52 | 7.777 / 15.18 | 11 / 23 | -0.009 / -0.018 |
| head | 43.8 ± 5.1 | 42.04 ± 5.9 | 41.75 ± 3.7 | 45 ± 2.1 | 51.72 ± 2.7 | 111.9 / 139 | 68 / 80 | -0.049 / -0.056 |

Head readings (P_eff mean ± se): | B | uniform-row | target-weighted | targeted rows only | untargeted rows only | ratio of sums | Gram-only |
|---|---|---|---|---|---|---|
| 1 | 43.8 ± 5.1 | 108.8 ± 8.8 | 108.8 ± 8.9 | 43.27 ± 5 | 108.8 ± 8.8 | 111.9 ± 9.9 |
| 2 | 42.04 ± 5.9 | 113.8 ± 9.1 | 113.7 ± 9.1 | 40.97 ± 5.7 | 113.5 ± 8.9 | 119.4 ± 8.4 |
| 4 | 41.75 ± 3.7 | 117.1 ± 1.6 | 117 ± 1.6 | 39.61 ± 3.6 | 116.9 ± 1.6 | 121.4 ± 2.4 |
| 8 | 45 ± 2.1 | 127.2 ± 2.6 | 127.3 ± 2.8 | 40.39 ± 2 | 126.7 ± 2.4 | 134.5 ± 3.5 |
| 16 | 51.72 ± 2.7 | 131 ± 10 | 131.1 ± 10 | 42.02 ± 2.2 | 130.1 ± 10 | 139 ± 12 |

#### dense, real-shuf (3 seeds)

| B | P | ids Σc²/P² (1/·) | ids Σc³/(PΣc²) | ids distinct | targets Σc²/P² (1/·) | targets distinct |
|---|---|---|---|---|---|---|
| 1 | 1024 | 9.53e-03 (105) | 2.46e-02 | 447 | 9.54e-03 (105) | 447 |
| 2 | 2048 | 8.97e-03 (112) | 3.02e-02 | 858 | 8.95e-03 (112) | 858 |
| 4 | 4096 | 8.78e-03 (114) | 3.11e-02 | 1576 | 8.78e-03 (114) | 1577 |
| 8 | 8192 | 7.94e-03 (126) | 2.94e-02 | 2699 | 7.93e-03 (126) | 2698 |
| 16 | 16384 | 8.01e-03 (125) | 3.11e-02 | 4775 | 8.01e-03 (125) | 4777 |

| kind | P_eff B=1 | P_eff B=2 | P_eff B=4 | P_eff B=8 | P_eff B=16 | Gram-only B=1 / 16 | h B=1 / 16 | secant B=1 / 16 |
|---|---|---|---|---|---|---|---|---|
| QKV b0 | 81.93 ± 11 | 70.46 ± 1.4 | 71.46 ± 3.5 | 66.5 ± 2.8 | 63.54 ± 4.2 | 111.1 / 133.2 | 128 / 99 | -0.083 / -0.067 |
| QKV deeper | 81.53 ± 12 | 72.55 ± 2.3 | 71.98 ± 3.7 | 69.57 ± 4.3 | 65.4 ± 5.8 | 111 / 133.8 | 127 / 102 | -0.082 / -0.069 |
| w1w3 b0 | 108.4 ± 11 | 106 ± 5.7 | 94.69 ± 8.7 | 90.35 ± 4.8 | 75.49 ± 5.8 | 110.4 / 134.2 | 169 / 118 | -0.103 / -0.077 |
| w1w3 deeper | 109.7 ± 9.3 | 111 ± 7.6 | 94.65 ± 9.3 | 92.26 ± 3.5 | 77.85 ± 4.5 | 111 / 134.6 | 171 / 121 | -0.104 / -0.079 |
| w2 | 103 ± 10 | 98.11 ± 6 | 82.52 ± 7 | 80.79 ± 1.1 | 67.18 ± 3.3 | 116.5 / 143.2 | 161 / 105 | -0.099 / -0.070 |
| wo | 3.411 ± 0.39 | 3.964 ± 0.35 | 4.165 ± 0.3 | 4.1 ± 0.39 | 4.262 ± 0.42 | 6.427 / 14.72 | 4 / 6 | -0.004 / -0.005 |
| head | 42.85 ± 7.4 | 40.2 ± 2.9 | 41.38 ± 3.2 | 43.35 ± 2.9 | 45.18 ± 4.5 | 111.1 / 135.5 | 66 / 70 | -0.048 / -0.050 |

Head readings (P_eff mean ± se): | B | uniform-row | target-weighted | targeted rows only | untargeted rows only | ratio of sums | Gram-only |
|---|---|---|---|---|---|---|
| 1 | 42.85 ± 7.4 | 92.11 ± 12 | 101.3 ± 10 | 42.63 ± 7.4 | 86.95 ± 11 | 111.1 ± 9.9 |
| 2 | 40.2 ± 2.9 | 91.37 ± 8 | 110.2 ± 4.4 | 39.76 ± 2.9 | 82.89 ± 9.7 | 118 ± 5.5 |
| 4 | 41.38 ± 3.2 | 86.56 ± 7.4 | 116 ± 8.6 | 40.54 ± 3.1 | 70.89 ± 7.3 | 122.5 ± 8.3 |
| 8 | 43.35 ± 2.9 | 84.62 ± 4.9 | 129 ± 3.8 | 41.78 ± 2.9 | 62.74 ± 5.5 | 135 ± 4 |
| 16 | 45.18 ± 4.5 | 81.67 ± 7.6 | 125.1 ± 2.8 | 42.36 ± 4.4 | 55.74 ± 8 | 135.5 ± 4.1 |

#### dense, real-next (3 seeds)

| B | P | ids Σc²/P² (1/·) | ids Σc³/(PΣc²) | ids distinct | targets Σc²/P² (1/·) | targets distinct |
|---|---|---|---|---|---|---|
| 1 | 1024 | 1.13e-02 (89) | 3.58e-02 | 502 | 1.13e-02 (89) | 502 |
| 2 | 2048 | 1.04e-02 (96) | 3.40e-02 | 814 | 1.04e-02 (96) | 814 |
| 4 | 4096 | 1.00e-02 (100) | 3.63e-02 | 1537 | 1.00e-02 (100) | 1537 |
| 8 | 8192 | 9.08e-03 (110) | 3.63e-02 | 2803 | 9.08e-03 (110) | 2803 |
| 16 | 16384 | 8.41e-03 (119) | 3.23e-02 | 4506 | 8.40e-03 (119) | 4507 |

| kind | P_eff B=1 | P_eff B=2 | P_eff B=4 | P_eff B=8 | P_eff B=16 | Gram-only B=1 / 16 | h B=1 / 16 | secant B=1 / 16 |
|---|---|---|---|---|---|---|---|---|
| QKV b0 | 58.26 ± 4.9 | 57.33 ± 3.3 | 53.57 ± 6.3 | 52.48 ± 5.6 | 53.09 ± 2.9 | 94.16 / 127.4 | 91 / 82 | -0.062 / -0.058 |
| QKV deeper | 59.87 ± 7.1 | 59.91 ± 0.5 | 59.11 ± 7.3 | 55.25 ± 7.7 | 57.4 ± 2.3 | 95.95 / 127.1 | 93 / 89 | -0.064 / -0.062 |
| w1w3 b0 | 78 ± 11 | 69.79 ± 6 | 66.62 ± 6.5 | 65.32 ± 5.5 | 60.31 ± 1.4 | 95.91 / 127.2 | 122 / 94 | -0.080 / -0.064 |
| w1w3 deeper | 80.13 ± 11 | 70.95 ± 6.7 | 67.71 ± 6.6 | 67.07 ± 3.7 | 60.06 ± 1.5 | 95.29 / 128 | 125 / 93 | -0.081 / -0.064 |
| w2 | 68.77 ± 9.5 | 59.58 ± 4.8 | 56.22 ± 6.7 | 53.13 ± 1.4 | 50.01 ± 3.5 | 98.82 / 135.2 | 107 / 78 | -0.072 / -0.055 |
| wo | 3.586 ± 0.41 | 4.157 ± 0.42 | 3.937 ± 0.63 | 4.115 ± 0.29 | 4.234 ± 0.52 | 6.848 / 13.3 | 5 / 6 | -0.004 / -0.005 |
| head | 34.59 ± 3.9 | 36.85 ± 2.3 | 36.28 ± 3.6 | 36.96 ± 4.4 | 42.69 ± 2.9 | 94.88 / 131.9 | 53 / 66 | -0.039 / -0.048 |

Head readings (P_eff mean ± se): | B | uniform-row | target-weighted | targeted rows only | untargeted rows only | ratio of sums | Gram-only |
|---|---|---|---|---|---|---|
| 1 | 34.59 ± 3.9 | 78.99 ± 7.2 | 81.26 ± 9.6 | 34.39 ± 3.9 | 63.4 ± 8.9 | 94.88 ± 6.9 |
| 2 | 36.85 ± 2.3 | 79.98 ± 0.66 | 81.52 ± 3.4 | 36.52 ± 2.3 | 51.19 ± 5.3 | 103.2 ± 3.1 |
| 4 | 36.28 ± 3.6 | 79.53 ± 7.6 | 85.67 ± 9 | 35.63 ± 3.5 | 51.06 ± 5.3 | 110 ± 8.9 |
| 8 | 36.96 ± 4.4 | 86.41 ± 7.9 | 94.74 ± 7.3 | 35.69 ± 4.3 | 47.87 ± 2.9 | 122.2 ± 12 |
| 16 | 42.69 ± 2.9 | 86.92 ± 2 | 100.5 ± 1.5 | 40.42 ± 2.9 | 43.6 ± 1.4 | 131.9 ± 3.6 |

## Appendix: hybrids


#### gdn, uniform (3 seeds)

| B | P | ids Σc²/P² (1/·) | ids Σc³/(PΣc²) | ids distinct | targets Σc²/P² (1/·) | targets distinct |
|---|---|---|---|---|---|---|
| 1 | 1024 | 9.96e-04 (1004) | 1.02e-03 | 1014 | 9.98e-04 (1002) | 1013 |
| 2 | 2048 | 5.07e-04 (1974) | 5.24e-04 | 2010 | 5.13e-04 (1950) | 1999 |
| 4 | 4096 | 2.64e-04 (3792) | 2.81e-04 | 3934 | 2.66e-04 (3760) | 3920 |

| kind | P_eff B=1 | P_eff B=2 | P_eff B=4 | Gram-only B=1 / 4 | h B=1 / 4 | secant B=1 / 4 |
|---|---|---|---|---|---|---|
| QKV b0 | 1015 ± 11 | 2032 ± 15 | 3942 ± 52 | 1027 / 3842 | 1593 / 6191 | -0.337 / -0.441 |
| QKV deeper | 490.6 ± 26 | 636.3 ± 51 | 806.7 ± 31 | 780.1 / 1838 | 770 / 1266 | -0.257 / -0.313 |
| w1w3 b0 | 899.2 ± 5.3 | 1635 ± 22 | 2756 ± 17 | 896.3 / 2712 | 1411 / 4327 | -0.325 / -0.421 |
| w1w3 deeper | 709.7 ± 15 | 1088 ± 28 | 1528 ± 48 | 709.1 / 1534 | 1114 / 2398 | -0.299 / -0.376 |
| w2 | 948.5 ± 2.2 | 1753 ± 9.8 | 3074 ± 8.8 | 950.4 / 3078 | 1489 / 4827 | -0.330 / -0.427 |
| wo | 17.67 ± 0.21 | 19.03 ± 1 | 21.02 ± 2 | 17.17 / 21.4 | 27 / 32 | -0.021 / -0.025 |
| head | 53.47 ± 3.8 | 54.75 ± 2.4 | 58.43 ± 3 | 670.2 / 1401 | 83 / 91 | -0.058 / -0.063 |
| a_proj | 566.2 ± 31 | 945.1 ± 1.5e+02 | 1337 ± 1.7e+02 | 884.2 / 2595 | 888 / 2099 | -0.273 / -0.364 |
| b_proj | 972.5 ± 37 | 1727 ± 1.1e+02 | 3074 ± 86 | 883.8 / 2558 | 1527 / 4828 | -0.333 / -0.427 |
| g_proj | 885.3 ± 4.9 | 1546 ± 16 | 2639 ± 54 | 882.1 / 2591 | 1390 / 4144 | -0.323 / -0.418 |

Head readings (P_eff mean ± se): | B | uniform-row | target-weighted | targeted rows only | untargeted rows only | ratio of sums | Gram-only |
|---|---|---|---|---|---|---|
| 1 | 53.47 ± 3.8 | 662 ± 23 | 663.6 ± 22 | 52.48 ± 3.8 | 658.4 ± 23 | 670.2 ± 19 |
| 2 | 54.75 ± 2.4 | 988 ± 35 | 997.1 ± 35 | 52.69 ± 2.3 | 973.1 ± 35 | 994.7 ± 22 |
| 4 | 58.43 ± 3 | 1358 ± 61 | 1386 ± 58 | 54.06 ± 2.8 | 1308 ± 62 | 1401 ± 50 |

#### gdn, real-next (3 seeds)

| B | P | ids Σc²/P² (1/·) | ids Σc³/(PΣc²) | ids distinct | targets Σc²/P² (1/·) | targets distinct |
|---|---|---|---|---|---|---|
| 1 | 1024 | 1.13e-02 (89) | 3.58e-02 | 502 | 1.13e-02 (89) | 502 |
| 2 | 2048 | 1.04e-02 (96) | 3.40e-02 | 814 | 1.04e-02 (96) | 814 |
| 4 | 4096 | 1.00e-02 (100) | 3.63e-02 | 1537 | 1.00e-02 (100) | 1537 |

| kind | P_eff B=1 | P_eff B=2 | P_eff B=4 | Gram-only B=1 / 4 | h B=1 / 4 | secant B=1 / 4 |
|---|---|---|---|---|---|---|
| QKV b0 | 89.21 ± 8.1 | 92.79 ± 4.1 | 90.83 ± 9 | 94.16 / 108.6 | 139 / 142 | -0.089 / -0.090 |
| QKV deeper | 83.34 ± 6 | 82.98 ± 2.8 | 82.43 ± 9 | 115.8 / 135.5 | 130 / 128 | -0.084 / -0.083 |
| w1w3 b0 | 92.53 ± 12 | 82.39 ± 7.7 | 80.94 ± 7.3 | 105.9 / 123.9 | 144 / 126 | -0.091 / -0.082 |
| w1w3 deeper | 101 ± 12 | 91.24 ± 7.9 | 88.48 ± 8.3 | 121.7 / 144 | 158 / 138 | -0.098 / -0.088 |
| w2 | 108.2 ± 17 | 92.39 ± 11 | 87 ± 7 | 158.4 / 197.3 | 169 / 136 | -0.103 / -0.087 |
| wo | 6.859 ± 0.26 | 6.862 ± 0.14 | 6.561 ± 0.29 | 12.81 / 16.36 | 10 / 9 | -0.008 / -0.007 |
| head | 29.61 ± 0.18 | 31.51 ± 2.3 | 31.31 ± 3.9 | 123.1 / 151.5 | 46 / 48 | -0.034 / -0.036 |
| a_proj | 106.7 ± 7.6 | 101.9 ± 18 | 93.61 ± 9.4 | 105.4 / 121.4 | 167 / 146 | -0.102 / -0.092 |
| b_proj | 99.39 ± 10 | 112.8 ± 6.6 | 118.6 ± 20 | 107.4 / 121.1 | 155 / 185 | -0.096 / -0.110 |
| g_proj | 98.46 ± 9 | 100.7 ± 3.5 | 101.2 ± 11 | 106.2 / 121.3 | 154 / 158 | -0.096 / -0.098 |

Head readings (P_eff mean ± se): | B | uniform-row | target-weighted | targeted rows only | untargeted rows only | ratio of sums | Gram-only |
|---|---|---|---|---|---|---|
| 1 | 29.61 ± 0.18 | 83.89 ± 4.9 | 103.5 ± 9.6 | 29.4 ± 0.19 | 67.41 ± 5.5 | 123.1 ± 8.6 |
| 2 | 31.51 ± 2.3 | 81.16 ± 5 | 107.2 ± 5.5 | 31.15 ± 2.2 | 56.96 ± 4.9 | 137.6 ± 4.8 |
| 4 | 31.31 ± 3.9 | 76.76 ± 8.2 | 114.7 ± 11 | 30.61 ± 3.8 | 51.44 ± 7.1 | 151.5 ± 12 |

#### kda, uniform (3 seeds)

| B | P | ids Σc²/P² (1/·) | ids Σc³/(PΣc²) | ids distinct | targets Σc²/P² (1/·) | targets distinct |
|---|---|---|---|---|---|---|
| 1 | 1024 | 9.96e-04 (1004) | 1.02e-03 | 1014 | 9.98e-04 (1002) | 1013 |
| 2 | 2048 | 5.07e-04 (1974) | 5.24e-04 | 2010 | 5.13e-04 (1950) | 1999 |
| 4 | 4096 | 2.64e-04 (3792) | 2.81e-04 | 3934 | 2.66e-04 (3760) | 3920 |

| kind | P_eff B=1 | P_eff B=2 | P_eff B=4 | Gram-only B=1 / 4 | h B=1 / 4 | secant B=1 / 4 |
|---|---|---|---|---|---|---|
| QKV b0 | 1017 ± 10 | 2029 ± 24 | 3814 ± 68 | 1027 / 3842 | 1596 / 5990 | -0.337 / -0.439 |
| QKV deeper | 436.9 ± 8.9 | 586.1 ± 16 | 747.2 ± 22 | 751.5 / 1734 | 685 / 1173 | -0.244 / -0.305 |
| w1w3 b0 | 900.5 ± 3.6 | 1603 ± 14 | 2631 ± 8.9 | 898.7 / 2590 | 1414 / 4132 | -0.325 / -0.418 |
| w1w3 deeper | 667.6 ± 12 | 1030 ± 37 | 1367 ± 37 | 668.4 / 1361 | 1048 / 2146 | -0.292 / -0.366 |
| w2 | 935.4 ± 2.2 | 1745 ± 6.3 | 3008 ± 15 | 938.3 / 3052 | 1468 / 4724 | -0.329 / -0.426 |
| wo | 12.45 ± 0.81 | 13.86 ± 0.53 | 15.29 ± 0.65 | 12.74 / 15.57 | 19 / 23 | -0.015 / -0.018 |
| head | 44.09 ± 1.8 | 48.61 ± 1.3 | 50.33 ± 1.4 | 607.6 / 1137 | 68 / 78 | -0.049 / -0.055 |
| b_proj | 946.3 ± 58 | 2015 ± 1.5e+02 | 3077 ± 1.5e+02 | 885.4 / 2511 | 1485 / 4833 | -0.330 / -0.427 |
| f_down | 572.8 ± 23 | 796.2 ± 11 | 1017 ± 1e+02 | 878.4 / 2536 | 899 / 1596 | -0.275 / -0.337 |
| f_up | 178.8 ± 7.9 | 187.2 ± 2 | 211.4 ± 8.3 | 203.7 / 241.6 | 280 / 331 | -0.147 / -0.164 |
| g_proj | 884.7 ± 12 | 1548 ± 21 | 2545 ± 12 | 888.8 / 2511 | 1389 / 3996 | -0.323 / -0.415 |

Head readings (P_eff mean ± se): | B | uniform-row | target-weighted | targeted rows only | untargeted rows only | ratio of sums | Gram-only |
|---|---|---|---|---|---|---|
| 1 | 44.09 ± 1.8 | 604.6 ± 17 | 605.8 ± 18 | 43.26 ± 1.8 | 600.3 ± 17 | 607.6 ± 19 |
| 2 | 48.61 ± 1.3 | 900.4 ± 28 | 910 ± 27 | 46.77 ± 1.2 | 884.5 ± 28 | 890 ± 24 |
| 4 | 50.33 ± 1.4 | 1176 ± 36 | 1203 ± 38 | 46.56 ± 1.3 | 1127 ± 36 | 1137 ± 66 |

#### kda, real-next (3 seeds)

| B | P | ids Σc²/P² (1/·) | ids Σc³/(PΣc²) | ids distinct | targets Σc²/P² (1/·) | targets distinct |
|---|---|---|---|---|---|---|
| 1 | 1024 | 1.13e-02 (89) | 3.58e-02 | 502 | 1.13e-02 (89) | 502 |
| 2 | 2048 | 1.04e-02 (96) | 3.40e-02 | 814 | 1.04e-02 (96) | 814 |
| 4 | 4096 | 1.00e-02 (100) | 3.63e-02 | 1537 | 1.00e-02 (100) | 1537 |

| kind | P_eff B=1 | P_eff B=2 | P_eff B=4 | Gram-only B=1 / 4 | h B=1 / 4 | secant B=1 / 4 |
|---|---|---|---|---|---|---|
| QKV b0 | 88.09 ± 7 | 90.61 ± 3 | 89.62 ± 11 | 94.16 / 108.6 | 137 / 140 | -0.088 / -0.089 |
| QKV deeper | 83.3 ± 8.3 | 83.56 ± 2.2 | 80.76 ± 8.1 | 116.8 / 135.2 | 130 / 126 | -0.084 / -0.082 |
| w1w3 b0 | 93.96 ± 10 | 84 ± 7 | 82.21 ± 8.2 | 106.7 / 123.5 | 147 / 128 | -0.092 / -0.083 |
| w1w3 deeper | 103.2 ± 11 | 91.53 ± 8.5 | 89.62 ± 8.1 | 123.6 / 143.8 | 161 / 140 | -0.099 / -0.089 |
| w2 | 108.1 ± 14 | 91.18 ± 11 | 87.82 ± 9.7 | 155.6 / 192.7 | 169 / 137 | -0.103 / -0.087 |
| wo | 6.782 ± 0.26 | 6.68 ± 0.36 | 6.241 ± 0.31 | 12.6 / 15.3 | 10 / 9 | -0.008 / -0.007 |
| head | 29.3 ± 2.7 | 30.97 ± 1.3 | 30.43 ± 3 | 126.5 / 146.4 | 45 / 47 | -0.034 / -0.035 |
| b_proj | 106.3 ± 10 | 113 ± 16 | 108 ± 8.9 | 106.1 / 120.4 | 166 / 169 | -0.101 / -0.103 |
| f_down | 81.67 ± 5.3 | 91.43 ± 1.6 | 91.93 ± 9.4 | 105.9 / 121.1 | 127 / 143 | -0.083 / -0.091 |
| f_up | 66.12 ± 2.6 | 69.78 ± 4.3 | 67.9 ± 4.7 | 76.48 / 82.75 | 103 / 106 | -0.069 / -0.071 |
| g_proj | 100.6 ± 9.4 | 103.3 ± 5.2 | 101.2 ± 12 | 106.5 / 121.2 | 157 / 158 | -0.097 / -0.098 |

Head readings (P_eff mean ± se): | B | uniform-row | target-weighted | targeted rows only | untargeted rows only | ratio of sums | Gram-only |
|---|---|---|---|---|---|---|
| 1 | 29.3 ± 2.7 | 85.62 ± 9.4 | 105.2 ± 12 | 29.09 ± 2.7 | 69.66 ± 10 | 126.5 ± 9.8 |
| 2 | 30.97 ± 1.3 | 78.31 ± 2 | 107.1 ± 4.5 | 30.61 ± 1.3 | 54.49 ± 2.7 | 140.5 ± 3.9 |
| 4 | 30.43 ± 3 | 75.3 ± 7.4 | 113.3 ± 10 | 29.75 ± 2.9 | 51.12 ± 5.7 | 146.4 ± 9.6 |
