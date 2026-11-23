All requested items (NEEDS 2, 3, 5, 6 and your a–d) are computed. Nothing was left uncomputed. The report is `REPORT2.md`; every number is also in `stats2.json`.

Directory: <scratch>/work/DATA
Files:
- Arrays: `beta.npy` (V, NaN for the 674 rows with N_u<2), `N_u.npy`, `head_A.npy` (3,V), `head_B.npy` (3,V). Rows k=1..3. B_k uses the unbiased c(c-1)/(N(N-1)) and drops rows with N_u<2.
- Scalars and report: `stats2.json`, `REPORT2.md`.
- Scripts and logs: `s2common.py`, `s2_{a,c,d,e}.py`, `s2_*.json`, `s2_*.out`.

Corpus conventions are as in REPORT.md (131,073 windows of 1025 tokens, n = 134,218,752 positions, p_u = N_u/n). Block SE ("se8") is the std over 8 window-blocks divided by √8.

**(a) b_k and centred b_k^c**

| quantity | full | se8 | first half / second half |
|---|---|---|---|
| b1 | 0.062966 | 1.6e-4 | 0.0638 / 0.0631 |
| b2 | 2.5398e-4 | 1.2e-6 | 2.554e-4 / 2.529e-4 |
| b3 | 7.1023e-6 | 4.0e-8 | 7.120e-6 / 7.091e-6 |
| b4 | 2.4295e-7 | 1.5e-9 | |
| b1c | 0.055231 | 1.4e-4 | |
| b2c | 2.4079e-4 | 1.0e-6 | |
| b3c | 6.8486e-6 | 3.7e-8 | |
| b4c | 2.3743e-7 | 1.4e-9 | |

- π_2 = 0.0077317, π_3 = 2.3625e-4, π_4 = 8.397e-6.
- b3/b2 = 0.02796 ± 5.3e-5 (halves 0.02788 / 0.02804).
- b3c/b2c = 0.02844 ± 4.9e-5.
- π3/π2 = 0.03056, so b3/b2 is 0.915 of π3/π2.
- b4/b3 = 0.03421; π4/π3 = 0.03554.
- b1 caveat: the "unbiased" estimator is biased upward by within-document pair clustering. b1 is 0.0649 on 1/8 blocks, 0.0638 on a half and 0.0630 on the full sample, so the block SE for b1 is a clustering/sparsity spread. b_k for k≥2 are stable.
- Centred cross term: p_y comes from the other half of the data, with halves taken as 64-window parity chunks. Σp² is the unbiased c(c-1)/(n(n-1)) = 0.0077317.
- b1c = 0.0552, consistent with the 5.52% token-conditional share in REPORT.md.

**NEEDS 6: target-weighted in-batch ratio** (A_1(y)-weighted mean of Σ_u c_u N_uy² / Σ_u N_uy² / P, with N_uy the full-corpus pair counts)

| B | batches | ratio with N² | ratio with N(N-1) |
|---|---|---|---|
| 1 | 64 | 0.01751 ± 3.0e-4 | 0.01758 ± 3.0e-4 |
| 4 | 64 | 0.01717 ± 1.2e-4 | 0.01724 ± 1.3e-4 |
| 256 | 32 | 0.017166 ± 3.2e-5 | 0.017231 ± 3.2e-5 |

- The population reading (c_u/P replaced by p_u) is 0.01712 (N²) and 0.01718 (N(N-1)).
- That is 2.2× the unweighted Σp² = 0.00773.

**(b) Two-token context β^(2)**

Contexts are (t_{i-1}, t_i) with target t_{i+1}; contexts with N<2 are dropped.

| subset | β^(2) = Σ p_ctx β_ctx | dropped mass | β^(2) / retained mass | bigram β on the same retained rows |
|---|---|---|---|---|
| 1/8 | 0.1256 | 0.120 | 0.1427 | 0.0542 |
| 1/4 | 0.1269 | 0.093 | 0.1399 | 0.0557 |
| half 1 / half 2 | 0.1271 / 0.1270 | 0.071 | 0.1368 / 0.1367 | 0.0569 / 0.0580 |
| full | 0.12696 | 0.0535 | 0.1341 | 0.0583 |

- The unnormalised value is stable at about 0.127, while the dropped mass shrinks from 12% to 5%.
- The normalised value drifts down with n (0.143 to 0.134). The truth is bracketed between 0.127 (dropped counts as 0) and 0.134 (dropped counts like retained).
- By context count N (full sample): N≥1000 holds 34% of mass with β^(2) = 0.092 against 0.055 for the bigram on the same rows; N 10–99 holds 22% with 0.163 against 0.066.
- So there is real signal beyond the bigram, even in the best-estimated contexts. I estimate it at about 0.069 on 0.947 retained mass. It is an upper bound, because it still contains the clustering bias above.
- Contexts use the continuous stream, so a context crossing a window start uses the previous window's last token. That affects 1/1024 of positions.

**(c) Replica check** (128 batch pairs of 256 windows, P = 262,144; first 32 pairs shown, all 128 in `stats2.json`)

I pooled ‖G‖² as the mean of the two batches' squared norms; ratio-of-means is also in the JSON.

| variant | ρ² (32 pairs) | ρ² (128 pairs) | χ (32 pairs) | 1/χ (32 pairs) | 1/χ (128 pairs) |
|---|---|---|---|---|---|
| raw | 40.90 ± 0.49 | 40.84 ± 0.24 | 0.02801 ± 8.6e-5 | 35.70 | 35.72 |
| centred | 39.12 ± 0.46 | 39.07 ± 0.23 | 0.02850 ± 8.2e-5 | 35.09 | 35.12 |

- The Frobenius ratio is dominated by heavy (u,y) pairs whose batch counts concentrate: ⟨G,G'⟩ is 17.5M of ‖G‖² = 17.9M, and P²Σp²Σq² = 1.7e7 agrees.
- It is therefore not the token-conditional share of cotangent energy, which is 5.5%.
- The centred G uses the corpus target unigram, which includes the batches themselves (about 0.2% overlap, negligible).

**(d) Prefix statistics** (inputs of each window; SE over 8 blocks)

| t | E Σf_t² (same window) | multinomial 1/t+(1-1/t)π₂ | cross-window Σ f_b f_b' |
|---|---|---|---|
| 1 | 1 | 1 | 0.00768 ± 9e-5 |
| 4 | 0.25326 ± 8e-5 | 0.25580 | 0.007714 |
| 16 | 0.07181 ± 8e-5 | 0.06975 | 0.007715 |
| 64 | 0.027375 ± 6e-5 | 0.023236 | 0.007728 |
| 256 | 0.015165 ± 6e-5 | 0.011608 | 0.007738 |
| 1024 | 0.010964 ± 6e-5 | 0.008701 | 0.007732 ± 3.7e-5 |

- Cross-window equals π_2 within SE at every t.
- Running-mean statistics (t, t' uniform in 1..1024):
  - E_t Σ f_t² = 0.017989 ± 6.1e-5.
  - Same window, t and t' independent: 0.012312 ± 6.2e-5; excluding t = t': 0.012306.
  - Different windows, independent t and t': 0.007734 ± 3.7e-5, which equals π_2.

**Caveats**
- Everything comes from the single FineWeb-Edu shard, which is non-stationary at the 1–2% level.
- Block SEs for b1 and β^(2) mix noise with the clustering/sparsity bias described above.
- The two-token numbers are the weakest.