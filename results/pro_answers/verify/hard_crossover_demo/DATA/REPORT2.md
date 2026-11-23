# DATA worker, round 2 (all numbers in stats2.json; scripts s2common.py, s2_a.py, s2_c.py, s2_d.py, s2_e.py, logs s2_*.out/json)
Same corpus and conventions as REPORT.md (131,073 windows of 1025, n = 134,218,752 positions, input t, target t+1, V = 50304). p_u = N_u/n.
Files: beta.npy (V, NaN where N_u<2: 674 rows), N_u.npy (V), head_A.npy (3,V) = A_k(y) k=1..3, head_B.npy (3,V) = B_k(y) k=1..3 (unbiased c(c-1)/(N(N-1)), rows N_u<2 dropped).
Checks: max|A_1 - cnt_y/n| = 2e-14; sum_y B_k = b_k exactly.
SE: "se8" = std over 8 contiguous window-blocks / sqrt(8), block beta from block tables, weights p_u from the full sample. Caveat: block values are biased UP by within-document
clustering (b_1: 0.0649 block mean, 0.0638/0.0631 halves, 0.0630 full; the unbiased estimator assumes iid pairs, same-document repeats inflate c(c-1)); so for b_1 the block SE is a sparsity/clustering spread, not pure noise. b_k, k>=2 are stable.
Centred: beta_u - 2 sum_y q(y|u) p_y + sum p_y^2; cross term from independent window-parity halves (64-window chunks), sum p_y^2 = sum c(c-1)/(n(n-1)) = 0.0077317.

## (a) b_k, centred b_k^c
| qty | full | block mean | se8 | first half | second half |
|---|---|---|---|---|---|
| b1 | 0.062966 | 0.06485 | 1.6e-4 | 0.06383 | 0.06308 |
| b2 | 2.5398e-4 | 2.5424e-4 | 1.2e-6 | 2.5541e-4 | 2.5286e-4 |
| b3 | 7.1023e-6 | 7.1073e-6 | 4.0e-8 | 7.1199e-6 | 7.0905e-6 |
| b4 | 2.4295e-7 | 2.4312e-7 | 1.5e-9 | 2.4298e-7 | 2.4312e-7 |
| b1c | 0.055231 | 0.05709 | 1.4e-4 | 0.05601 | 0.05543 |
| b2c | 2.4079e-4 | 2.4104e-4 | 1.0e-6 | 2.4139e-4 | 2.4049e-4 |
| b3c | 6.8486e-6 | 6.8539e-6 | 3.7e-8 | 6.8445e-6 | 6.8591e-6 |
| b4c | 2.3743e-7 | 2.3761e-7 | 1.4e-9 | 2.3679e-7 | 2.3829e-7 |
Dropped input mass (N_u<2): 1.1e-6 full, 2e-5 / 1e-5 halves, ~2.5e-4 blocks.
pi_k: pi_1 = 1, pi_2 = 0.0077317, pi_3 = 2.36248e-4, pi_4 = 8.3972e-6.
| ratio | full | block mean | se8 | halves |
|---|---|---|---|---|
| b3/b2 | 0.027963 | 0.027955 | 5.3e-5 | 0.027876 / 0.028042 |
| b3c/b2c | 0.028443 | 0.028434 | 4.9e-5 | 0.028355 / 0.028522 |
| b4/b3 | 0.034207 | 0.034207 | 4.0e-5 | 0.034127 / 0.034288 |
| pi3/pi2 | 0.030556 | | | |
| pi4/pi3 | 0.035544 | | | |
So b3/b2 is 0.915 pi3/pi2 (head-heavy tokens have slightly less peaked bigrams).

## Item 6 (target-weighted in-batch ratio, A_1(y)-weighted mean over rows y of sum_u c_u N_uy^2 / sum_u N_uy^2 / P; N_uy = full-corpus pair counts)
| B | n batches | ratio, N^2 weights | ratio, N(N-1) weights (rows renormalised) |
|---|---|---|---|
| 1 | 64 | 0.017511 +- 3.0e-4 | 0.017579 +- 3.0e-4 |
| 4 | 64 | 0.017174 +- 1.2e-4 | 0.017239 +- 1.3e-4 |
| 256 | 32 | 0.017166 +- 3.2e-5 | 0.017231 +- 3.2e-5 |
Population reading (c_u/P -> p_u): 0.017119 (N^2), 0.017185 (N(N-1)); dropped A_1 mass 1.2e-5. Compare sum_u p_u^2 = 0.00773 (unweighted): the target-weighted row reading is 2.2x larger.

## (b) two-token context beta^(2) (context (t_{i-1}, t_i), target t_{i+1}; contexts with N<2 dropped; stream positions, not window-cut)
| subset | positions | beta2 = sum_ctx p_ctx beta_ctx (unnormalised) | dropped ctx mass | beta2 / retained mass | bigram b1 on same positions | bigram beta on the same retained rows (weights p_ctx) |
|---|---|---|---|---|---|---|
| first 1/8 | 16.8M | 0.12559 | 0.1202 | 0.14274 | 0.06456 | 0.05419 |
| first 1/4 | 33.6M | 0.12691 | 0.0925 | 0.13985 | 0.06371 | 0.05566 |
| first 1/2 | 67.1M | 0.12709 | 0.0708 | 0.13678 | 0.06303 | 0.05685 |
| second 1/2 | 67.1M | 0.12699 | 0.0708 | 0.13666 | 0.06413 | 0.05800 |
| full | 134.2M | 0.12696 | 0.0535 | 0.13413 | 0.06297 | 0.05829 |
Unnormalised beta2 is stable (0.1256, 0.1269, 0.1271/0.1270, 0.1270) while dropped mass falls 12% to 5%; 5.2M of 12.4M distinct contexts retained. Stability caveat: the dropped mass is the part where beta2 is unknown;
renormalising by retained mass gives 0.134 and drifts down with n (0.143 -> 0.134), so the true value is bracketed by about 0.127 (dropped counted as 0) and 0.134 (dropped counted like retained); both include within-document clustering bias (upward, same effect as b1).
By context count N (full): mass / beta2 / bigram beta on same rows: N 2-3: 0.044 / 0.254 / 0.080; 4-9: 0.061 / 0.210 / 0.075; 10-99: 0.221 / 0.163 / 0.066; 100-999: 0.278 / 0.127 / 0.060; >=1000: 0.343 / 0.092 / 0.055.
Even the best-estimated contexts (N>=1000, 34% of mass) have beta2 = 0.092 vs 0.055 bigram, so the beyond-bigram signal is real and not only a sparsity artefact; at small N the estimator is a noisy selected sample.
Beyond-bigram target signal (beta2 - bigram beta on the same rows): ~0.069 of 0.947 retained mass, upper-bounded by clustering bias.

## (c) replica check, no model (128 batch pairs of 256 windows, P = 262,144, V = 50304; first 32 pairs shown, 128 beside)
G[u,y] = c_u/V - c_uy; <G_u,G'_u> = J_u - c_u c'_u/V, J_u = sum_y c_uy c'_uy. Centred: G~ = c_u p_y - c_uy (p = corpus target unigram, includes the batches: 0.2% overlap bias, negligible).
rho2 = <G,G'> / (mean(|G|^2,|G'|^2) - <G,G'>) per pair, then averaged; chi uses a third disjoint batch (c''_u/P weights); 1/chi reported as 1/mean(chi).
| variant | rho2 (32 pairs) | rho2 (128) | chi (32) | 1/chi (32) | 1/chi (128) | mean of 1/chi (128) |
|---|---|---|---|---|---|---|
| raw | 40.90 +- 0.49 | 40.84 +- 0.24 | 0.02801 +- 8.6e-5 | 35.70 | 35.72 | 35.73 |
| centred | 39.12 +- 0.46 | 39.07 +- 0.23 | 0.02850 +- 8.2e-5 | 35.09 | 35.12 | 35.13 |
Ratio-of-means rho2: raw 40.73 / 40.68, centred 38.96 / 38.92. Frobenius is dominated by the heavy (u,y) pairs whose batch counts concentrate (<G,G'> = 17.5M of ||G||^2 = 17.9M); the Frobenius "signal" is therefore not the in-distribution token-conditional share (5.5% of cotangent energy).
Check: sum_u p_u^2 sum_y q^2 P^2 = 1.7e7, matches.

## (d) prefix statistics, inputs of each window (131,073 windows). f_t = empirical law of tokens 0..t-1. Cross-window = exact mean over all window pairs; se8 over 8 blocks.
| t | E sum f_t^2 (same window) | se8 | multinomial 1/t+(1-1/t)pi2 | cross-window sum f_b f_b' | se8 |
|---|---|---|---|---|---|
| 1 | 1 | 0 | 1 | 0.007680 | 9.1e-5 |
| 4 | 0.25326 | 7.5e-5 | 0.25580 | 0.007714 | 5.2e-5 |
| 16 | 0.071810 | 8.4e-5 | 0.069748 | 0.007715 | 3.9e-5 |
| 64 | 0.027375 | 6.0e-5 | 0.023236 | 0.007728 | 3.9e-5 |
| 256 | 0.015165 | 6.2e-5 | 0.011608 | 0.007738 | 3.7e-5 |
| 1024 | 0.010964 | 6.2e-5 | 0.008701 | 0.007732 | 3.7e-5 |
(pi2 = 0.0077317.) Cross-window = pi2 within SE at every t.
Running-mean versions (t, t' uniform in 1..1024):
- E_t sum_v f_t(v)^2 = 0.017989 +- 6.1e-5
- same window, t,t' independent uniform (|f_bar|^2 with f_bar = mean_t f_t): 0.012312 +- 6.2e-5; excluding t = t': 0.012306 +- 6.2e-5
- different windows, t,t' independent: 0.007734 +- 3.7e-5 (= pi2)

## Not computed / caveats
- Everything from a single shard (see REPORT.md); non-stationary at 1-2%.
- (b) uses the stream (positions crossing a window start use the previous window's last token), not window-cut contexts; effect 1/1024 of positions.
- b_1 unbiased estimator is biased up by within-document pair clustering; visible as 0.0649 (1/8 blocks) -> 0.0630 (full) and unresolved: extrapolation to the full 100BT would be lower still.
- chi/rho2 use my pooling of ||G||^2 (mean of the two batches); ratio-of-means also given.
- tmp: nothing left besides the files listed.
