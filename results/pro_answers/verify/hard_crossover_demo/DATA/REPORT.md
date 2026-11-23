# Real token law of the demo corpus (DATA worker)

All numbers: `stats.json` (full), `stats.out` (log), scripts `tok.py` (tokenise), `stats.py` (stats). SE = std over 8 blocks / sqrt(8)
(blocks = 8 contiguous token ranges for unigram sums; 8 groups of batches for batch statistics). Everything measured, nothing fitted.

## Files (dir <scratch>/work/DATA)
- `tokens.npy`: uint16, 134,218,753 tokens (2^27 + 1025), 268 MB. `tokens_8M.npy`: first 2^23 tokens.
- `unigram.npy`: float64 length 50304, p over all 134.2M tokens (EOT 50256 included, pad ids 50257..50303 = 0; 49,774 distinct tokens seen).
- `stats.json`, `stats.out`, `tok.py`, `stats.py`; `raw/` holds the downloaded parquet shard (2.1 GB, delete if space matters).

## Mimicry of the pipeline
Followed `experiments/release/preprocess.py` + `data.py`: HF `gpt2` tokenizer.json (same `tokenizers` encode path), EOS 50256 appended after every document,
documents concatenated in file order, crc32(id) mod 1000 in {0,1} dropped (train only). Windows: fixed 1025-token windows at stride 1024
(`Shards.window`), 131,073 complete windows; inputs = 1024 tokens, targets = shifted by one. Batches: B distinct windows. The pipeline's seeded
affine permutation was replaced by a numpy random permutation of window indices (both give distinct, effectively random windows; not the same permutation).
Differences: ONE parquet shard only (`sample/100BT/000_00000.parquet`, first ~130k train documents, mean length 1032 tokens incl. EOS; the stream is cut at 2^27+1025
tokens, last document truncated), not the whole 100BT sample. Shard-level drift exists (below), so the shard may differ from the full corpus at the percent level.

## 1. Unigram law (N = 134.2M)
| quantity | full sample | block mean | SE (8 blocks) |
|---|---|---|---|
| Σp² | 0.0077317 | 0.0077375 | 3.7e-5 |
| Σp³ | 2.3625e-4 | 2.3645e-4 | 2.7e-6 |
| Σp⁴ | 8.397e-6 | 8.409e-6 | 1.4e-7 |
| Σp^1.5 | 0.055984 | 0.056035 | 6.9e-5 |
| entropy (nats) | 7.6608 | 7.6523 | 0.0043 |

Log-log rank-frequency slope over ranks 10..10^4: -0.980 (description only).
Drift: Σp² is 0.007831 on the first half, 0.007643 on the second half (2.4% apart): the shard is not stationary at the 1-2% level.
Top 30 (id, string, p): 262 ' the' .04056; 11 ',' .04009; 13 '.' .03812; 286 ' of' .02524; 290 ' and' .02142; 198 '\n' .01955; 284 ' to' .01882;
257 ' a' .01425; 287 ' in' .01399; 12 '-' .01037; 318 ' is' .00911; 326 ' that' .00732; 329 ' for' .00628; 447 '�'(byte frag) .00529; 357 ' (' .00506;
389 ' are' .00480; 355 ' as' .00476; 351 ' with' .00470; 319 ' on' .00443; 307 ' be' .00408; 393 ' or' .00390; 416 ' by' .00383; 340 ' it' .00373;
25 ':' .00370; 383 ' The' .00365; 373 ' was' .00349; 422 ' from' .00341; 247 '�'(byte frag) .00331; 82 's' .00321; 423 ' have' .00281. EOT 50256: p = 9.69e-4.

## 2. In-batch collisions as the model sees them (c_v over P = B*1024 input positions)
Mean over n batches (n = 2048 for B <= 64, 512 for B = 256; disjoint random windows), (± SE over 8 groups). "mult" = multinomial prediction with the sample unigram.

| B | n | Σc²/P² | mult | Σc³/(PΣc²) | Σc³/P³ | distinct | mult distinct | singleton frac | mult singleton |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2048 | 0.011016 ± 1.4e-4 | 0.008701 | 0.03241 ± 4.7e-4 | 4.057e-4 ± 3.0e-5 | 468.8 ± 1.2 | 628.8 | 0.3245 ± 1.1e-3 | 0.5285 |
| 2 | 2048 | 0.009375 ± 3.3e-5 | 0.008216 | 0.03117 ± 1.3e-4 | 3.034e-4 ± 4.2e-6 | 857.7 ± 1.0 | 1133.6 | 0.2915 ± 5.6e-4 | 0.4641 |
| 4 | 2048 | 0.008571 ± 2.6e-5 | 0.007974 | 0.03078 ± 1.3e-4 | 2.677e-4 ± 2.3e-6 | 1540.2 ± 1.3 | 2004.5 | 0.2538 ± 3.2e-4 | 0.3935 |
| 16 | 2048 | 0.007935 ± 7.4e-6 | 0.007792 | 0.03055 ± 3.3e-5 | 2.431e-4 ± 4.7e-7 | 4558.1 ± 3.8 | 5714.6 | 0.1672 ± 2.0e-4 | 0.2447 |
| 64 | 2048 | 0.007782 ± 4.4e-6 | 0.007747 | 0.03055 ± 2.4e-5 | 2.379e-4 ± 3.1e-7 | 11547.7 ± 5.0 | 13836.9 | 0.08807 ± 5.0e-5 | 0.1200 |
| 256 | 512 | 0.007744 ± 4.5e-6 | 0.007736 | 0.03055 ± 2.3e-5 | 2.366e-4 ± 3.1e-7 | 23947.5 ± 8.1 | 27060.1 | 0.03326 ± 1.5e-5 | 0.04035 |

Within-window excess (B = 1): mean Σc² = 11551 ± 147 vs multinomial 1024 + 1024*1023*Σp² = 9124: ratio 1.266. Excess shrinks with B (burstiness is within-window;
across independent windows the collision rate tends to the multinomial value: 0.007744 vs 0.007736 at B = 256, +0.1%).
Note the burstiness is much stronger in distinct count / singleton fraction (fewer distinct tokens, fewer singletons than multinomial at every B, still 18% fewer singletons at B=256... 0.0333 vs 0.0404) than in Σc²/P².

Joint (same input AND same target) in-batch statistics:
| B | Σc_vy²/P² | Σc_vy³/(PΣc_vy²) |
|---|---|---|
| 1 | 0.0018447 ± 2.2e-5 | 0.004874 ± 9.6e-5 |
| 2 | 0.0010471 ± 3.5e-6 | 0.003806 ± 1.4e-5 |
| 4 | 6.518e-4 ± 1.9e-6 | 0.003664 ± 3.2e-5 |
| 16 | 3.538e-4 ± 9.5e-7 | 0.004560 ± 2.7e-5 |
| 64 | 2.789e-4 ± 2.8e-7 | 0.005378 ± 9.4e-6 |
| 256 | 2.602e-4 ± 3.2e-7 | 0.005670 ± 9.3e-6 |
(The B=256 value 2.60e-4 matches Σ_v p_v² Σ_y q² = 2.54e-4 plus the 1/P diagonal term 3.8e-6 within 1%; the in-batch collision rate of the pair (v,y) is dominated by the population value.)

## 3. Target law (all 134,218,752 consecutive (input, target) positions; V = 50304)
q(.|v) empirical next-token law; unbiased Σ_y q² = Σ_y c(c-1)/(c_v(c_v-1)) for c_v >= 2 (tokens with c_v < 2 dropped; their mass is <= 1.3e-5 at every size).
| sample | n | Σ_v p_v Σ_y q² (unbiased) | plug-in | Σ_v p_v² Σ_y q² (unbiased) | Σ_v p_v² | Σ_y p_y² |
|---|---|---|---|---|---|---|
| first quarter | 33.6M | 0.063713 | 0.065012 | 2.5008e-4 | 0.0078301 | 0.0078301 |
| first half | 67.1M | 0.063034 | 0.063691 | 2.5092e-4 | 0.0078308 | 0.0078308 |
| second half | 67.1M | 0.064127 | 0.064786 | 2.5925e-4 | 0.0076426 | 0.0076426 |
| full | 134.2M | 0.062966 | 0.063297 | 2.5398e-4 | 0.0077317 | 0.0077317 |

Finite-sample bias: unbiased value moves 0.06371 -> 0.06303 -> 0.06297 (quarter -> half -> full); plug-in 0.06501 -> 0.06369 -> 0.06330.
The two independent halves differ by 0.0011 (0.06303 vs 0.06413), which is sample (shard) variation, larger than the remaining estimator bias. The full-sample unbiased value 0.0630 is a stable estimate to ~ ±0.001.
Σ_v p_v Σ_y q² / Σ_y p_y² = 8.14.

Energy decomposition of d = u - onehot(y) (E|d|² = 1 - 1/V = 0.99998), fractions of E|d|²:
- common mean μ = u - p: E|μ|² = Σp² - 1/V = 0.0077116 (0.77%).
- token-conditional part E_v|μ_v - μ|² = Σ_v p_v Σ_y q² - Σp² = 0.055235 (5.52%).
- residual E|d - μ_v|² = 1 - Σ_v p_v Σ_y q² = 0.93705 (93.7%).
(identities exact for the empirical bigram table; unbiased Σq² used.)

Per-row head view at P = 262,144 (mean over 512 batches; rows = 50304 incl. 47 never-used pad rows; the table counts target counts c_y):
| bucket of c_y | rows (mean ± SE) | fraction of positions in such rows (± SE) |
|---|---|---|
| 0 | 26356.5 ± 8.2 | 0 |
| 1-9 | 20435.7 ± 8.8 | 0.2031 ± 1.0e-4 |
| 10-99 | 3294.2 ± 1.4 | 0.3048 ± 1.1e-4 |
| 100-999 | 195.4 ± 0.4 | 0.1851 ± 3.0e-4 |
| >= 1000 | 22.18 ± 0.05 | 0.3070 ± 2.0e-4 |
(rows with c_y = 0 include 47 pad rows: 26309 real unused rows.)

## 4. Position in window
EOT fraction at window positions 0..5: 9.3e-4, 7.8e-4, 7.0e-4, 9.5e-4, 9.5e-4, 1.09e-3 vs overall 9.69e-4 (131,073 windows, binomial SE ~ 8.6e-5): no position effect.
Windows start at arbitrary document offsets (fixed 1024 stride, documents mean 1032 tokens), so position 0 is not a document start. TV distance of the position-0 law to the unigram is 0.133, the same as for position 500 (0.132): pure sampling noise from 131k draws over 50k tokens.
Real document-start effect: tokens right after EOT have TV 0.936 from the unigram ('The' 9.2%, 'A' 3.3%, 'In' 2.4%, '|' 2.1%, 'This' 2.0%), but they are 1 position in 1032, negligible for batch sums.
130,048 documents in the sample.

## Surprises / caveats
- Σc²/P² at B = 256 equals the multinomial value (0.007744 vs 0.007736) although distinct/singleton counts differ by 12-18%: burstiness changes the low-count structure, not the collision sum at the demo batch. At B = 1 it is 1.27x multinomial.
- Σc³/(PΣc²) is flat (~0.0305) for B >= 4, near Σp³/Σp² = 0.0306.
- 93.7% of the head-gradient energy is residual (not predictable from the input token); the token-conditional share is 5.5%, the common-mean share 0.77%. Bigram estimates are noisy at the 0.001 level between halves.
- Single shard, non-stationary at the 1-2% level in Σp² (halves 0.00783 / 0.00764); results are for that shard, not the full 100BT.
- NEEDS.md from T1: `../T1/NEEDS.md` did not exist when checked (after step 3 and at the end); nothing extra computed.
