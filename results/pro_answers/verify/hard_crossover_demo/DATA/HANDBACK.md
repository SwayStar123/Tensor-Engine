DATA worker finished. All files are in <scratch>/work/DATA/. The full tables are in REPORT.md and stats.json there.

**Files**
- tokens.npy: uint16, 134,218,753 tokens (2^27+1025), 268 MB.
- tokens_8M.npy: first 2^23 tokens.
- unigram.npy: float64 length 50304, zero-padded. EOT 50256 is included (p = 9.69e-4); 49,774 distinct tokens seen.
- stats.json, stats.out, tok.py, stats.py, REPORT.md.
- raw/ holds the 2.1 GB parquet shard; delete it if space matters.

**How closely the pipeline was mimicked**
- I followed preprocess.py and data.py: GPT-2 tokenizer.json via `tokenizers`, EOS 50256 appended to every document, documents concatenated in file order, and crc32(id) mod 1000 in {0,1} dropped (train only).
- Windows are 1025-token windows at stride 1024, giving 131,073 windows. Batches are B distinct windows.
- I replaced the seeded affine permutation with a numpy random permutation of window indices, so the batches are not the pipeline's exact ones.
- Only one shard was used (sample/100BT/000_00000.parquet, about 130k train documents, mean 1032 tokens including EOS), cut at 2^27+1025 tokens. Σp² is 0.00783 on the first half and 0.00764 on the second, so the shard drifts by 1–2%.
- Standard errors are the standard deviation over 8 blocks divided by √8.

**1. Unigram law** (N = 134.2M; values ± SE, where SE is over the 8 token blocks)
- Σp² = 0.0077317 ± 3.7e-5.
- Σp³ = 2.3625e-4 ± 2.7e-6.
- Σp⁴ = 8.397e-6 ± 1.4e-7.
- Σp^1.5 = 0.055984 ± 6.9e-5.
- Entropy = 7.661 nats ± 0.004.
- Log-log rank-frequency slope over ranks 10–10⁴ is −0.980.
- The top-30 table with decoded strings is in REPORT.md. The top five are ' the' .0406, ',' .0401, '.' .0381, ' of' .0252, ' and' .0214.

**2. In-batch collisions** (n = 2048 batches for B ≤ 64, 512 for B = 256). "Mult" is the multinomial prediction using the sample unigram.

| B | Σc²/P² | mult | Σc³/(PΣc²) | Σc³/P³ | distinct | mult distinct | singleton frac | mult singleton |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.011016 ± 1.4e-4 | 0.008701 | 0.03241 ± 4.7e-4 | 4.06e-4 ± 3.0e-5 | 469 ± 1.2 | 629 | 0.3245 ± 1.1e-3 | 0.5285 |
| 2 | 0.009375 ± 3.3e-5 | 0.008216 | 0.03117 ± 1.3e-4 | 3.03e-4 ± 4.2e-6 | 858 ± 1.0 | 1134 | 0.2915 ± 5.6e-4 | 0.4641 |
| 4 | 0.008571 ± 2.6e-5 | 0.007974 | 0.03078 ± 1.3e-4 | 2.68e-4 ± 2.3e-6 | 1540 ± 1.3 | 2004 | 0.2538 ± 3.2e-4 | 0.3935 |
| 16 | 0.007935 ± 7.4e-6 | 0.007792 | 0.03055 ± 3.3e-5 | 2.43e-4 ± 4.7e-7 | 4558 ± 3.8 | 5715 | 0.1672 ± 2.0e-4 | 0.2447 |
| 64 | 0.007782 ± 4.4e-6 | 0.007747 | 0.03055 ± 2.4e-5 | 2.38e-4 ± 3.1e-7 | 11548 ± 5.0 | 13837 | 0.0881 ± 5e-5 | 0.1200 |
| 256 | 0.007744 ± 4.5e-6 | 0.007736 | 0.03055 ± 2.3e-5 | 2.37e-4 ± 3.1e-7 | 23947 ± 8.1 | 27060 | 0.0333 ± 1.5e-5 | 0.0404 |

- Within-window excess at B = 1: mean Σc² is 11551 ± 147 against 9124 for the multinomial, a ratio of 1.27.
- Joint (same input and same target) statistics, Σc_vy²/P² and Σc_vy³/(PΣc_vy²):
  - B = 1: 0.0018447 and 0.004874.
  - B = 4: 6.52e-4 and 0.003664.
  - B = 16: 3.54e-4 and 0.00456.
  - B = 64: 2.79e-4 and 0.005378.
  - B = 256: 2.602e-4 ± 3.2e-7 and 0.005670 ± 9.3e-6.

**3. Target law** (134.2M positions, unbiased Σ_y q² with tokens of c_v < 2 dropped; the dropped mass is ≤ 1.3e-5)

| sample | Σ_v p_v Σ_y q² (unbiased) | plug-in |
|---|---|---|
| quarter | 0.06371 | 0.06501 |
| first half | 0.06303 | 0.06369 |
| second half | 0.06413 | 0.06479 |
| full | 0.06297 | 0.06330 |

- Σ_v p_v² Σ_y q² = 2.540e-4 (full).
- Σ_v p_v² = Σ_y p_y² = 0.0077317.
- The unbiased value moves from 0.0630 (half) to 0.0630 (full), a change of about 1e-4. The two independent halves differ by 0.0011, which is shard variation, so treat the estimate as good to about ±0.001.
- Energy shares of E‖d‖² = 1 − 1/V:
  - Common mean: 0.77%.
  - Token-conditional: 5.52%.
  - Residual: 93.71%.
- Head rows at P = 262,144 (mean over 512 batches; the 47 padded rows are always empty):

| bucket of c_y | rows | fraction of positions |
|---|---|---|
| 0 | 26356.5 ± 8.2 | 0 |
| 1–9 | 20436 ± 8.8 | 0.2031 |
| 10–99 | 3294 ± 1.4 | 0.3048 |
| 100–999 | 195.4 ± 0.4 | 0.1851 |
| ≥ 1000 | 22.18 ± 0.05 | 0.3070 |

**4. Position in window**
- EOT fraction at window positions 0–5 is 7.0e-4 to 1.09e-3 against 9.69e-4 overall, so there is no position effect.
- Windows start at arbitrary offsets in documents, so position 0 is not a document start.
- The total-variation distance of the position-0 law to the unigram is 0.133, the same as at position 500 (0.132). That is sampling noise.
- Tokens right after EOT do differ from the unigram (total-variation distance 0.936; 'The' is 9.2%), but they are 1 position in 1032.

**Surprises**
- At B = 256, Σc²/P² equals the multinomial value (0.007744 against 0.007736), yet the distinct count is 12% below multinomial and the singleton fraction 18% below. Burstiness shows up in low-count structure, not in the collision sum at the demo batch.
- At B = 1, Σc²/P² is 1.27 times multinomial.
- At B = 256 the pair collision rate 2.60e-4 matches Σ_v p_v² Σ_y q² = 2.54e-4 plus the 1/P term (3.8e-6) to within 1%.
- Only 5.5% of the head-gradient energy is token-conditional; 93.7% is residual.

**Open and not done**
- T1's NEEDS.md did not exist when I checked at both points, so I computed nothing extra for it.
- The statistics come from a single shard, not the full 100BT sample.