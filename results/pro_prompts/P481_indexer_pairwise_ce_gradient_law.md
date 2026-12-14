# The init gradient of a cross-entropy over masked keys with ReLU-mixture scores

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need, and say which results are exact and which
approximate (with the error bound).

## Setting

One sequence has T query positions t. Query t sees a set V_t of n_t keys (its visible-count profile; under causal or
block masks the sets are nested). The scores are

    I_ts = sum_{h=1..H} w_th R_ths,   R_ths = ReLU(<q_th, k_s> / sqrt(m)),   s in V_t,
    q_th = sqrt(m) A_h b_t / |A_h b_t|,   k_s = sqrt(m) K a_s / |K a_s|,   w_t = W x_t,

with A_1..A_H in R^{m x p}, K in R^{m x p'} i.i.d. Gaussian (their scale cancels), W in R^{H x d} i.i.d. N(0, sigma^2 / d)
and |x_t|^2 = d, so w_th ~ N(0, sigma^2). The weights A_h, K, W are drawn once and shared by every position and sequence.
The inputs b_t, a_s, x_t are given vectors with pairwise cosines rho_b(t, t'), rho_a(s, s'), rho_x(t, t'). Given the
inputs, the heads' queries, the keys and the head weights are mutually independent, and each q_th, k_s is uniform on the
sphere of radius sqrt(m). So one score u = <q, k> / sqrt(m) has density proportional to (1 - u^2 / m)^((m - 3) / 2) on
|u| <= sqrt(m): E u^2 = 1, and at m = 8, E ReLU(u) = 0.411573..., Var ReLU(u) = 0.330608... (not Gaussian). The row's
head weights w_t are shared by all of its keys, and its queries q_t. by all of its scores.

The loss per row (rows with n_t >= 1) is the cross-entropy of p_t = softmax over V_t of I_t. against a target y_t uniform
on V_t, independent of everything and across rows. Its cotangent is

    g_ts = p_ts - [s = y_t],   s in V_t   (0 off V_t; the engine applies the loss's row normalisation and seed itself).

Rows with n_t = 1 have g = 0.

## What the engine reads, and why it refuses here

For an ordinary cross-entropy (V classes, logits i.i.d. N(0, s^2) per class, a target uniform on the classes) the engine
reads per row: the cotangent's mean square per entry (E|p|^2 - 2/V + 1) / V, its energy E|p - onehot|^2 = E|p|^2 - 2/V + 1,
the target mean E[g | logits] = p - 1/V with energy E|p|^2 - 1/V, its slope E[diag p - p p^T] = (1 - E|p|^2) / (V - 1)
(I - 11^T / V), read through Stein's lemma as the regression of p - 1/V on the logits, the ceiling E|p - 1/V|^2 <= (1/4)
E|z_c|^2 (z_c the centred logits), the mean |g| per entry 2 (V - 1) / V^2, the entries' kurtosis (a two-point law at
uniform p), and the correlation of the softmax deviations between two uses whose logits have correlation r:
(e^(s^2 r) - 1) / (e^(s^2) - 1) (log-normal). It also reads the cotangent's covariance across the query axis (two rows,
one key) and across the key axis (one row, two keys), within a sequence and across two sequences.

Here each of these readings fails: V = n_t varies per row, the scores are not Gaussian, nor independent across keys (a
row shares w_t and q_t, a key column shares k_s across rows), and the logit scale is O(1): the within-row score variance
is about sum_h sigma^2 Var R = 0.22 at the sizes below.

## The sizes in use

H = 2 heads, m = 8, p = 32, p' = 16, d = 64, T = 64, two sequences per batch. sigma^2 = d std^2 with std the sample std of
a uniform(-1/sqrt(d), 1/sqrt(d)) draw of W, nominally sigma^2 = 1/3 (observed 0.28 to 0.35 across draws); give results for
sigma in [0.4, 0.8]. Two instances:

- encoder (block ratio 2): 32 keys (pooled entries), key i visible to query t iff floor(t / 2) > i, so
  n_t = floor(t / 2): 0, 0, 1, 1, ..., 31, 31;
- decoder (block ratio 1): 64 keys, key s visible to query t iff s < t, so n_t = t: 0, 1, ..., 63.

The input cosines between distinct positions are what the upstream network gives at init; take them exchangeable,
rho_a = rho_b = rho_x = rho within a sequence with rho in {0, 0.2}, and 0 across sequences, unless your rule needs more.

## Questions

1. One row, independent keys (rho_a = 0). Reduce E|p_t|^2 at n_t = n to an integral of bounded dimension uniform in n
   (for instance, 1/S^2 = int_0^inf lambda e^(-lambda S) d lambda turns the n-fold integral over i.i.d. keys given
   (w_t, q_t) into a Laplace transform raised to the power n - 1; given (w_t, q_t) the score law depends only on w_t and
   the Gram of q_t1..q_tH). Give from it the mean square per entry, the energy, the target-mean energy E|p|^2 - 1/n, the
   entries' kurtosis, and E|g_ts| (is it exactly 2 (n - 1) / n^2 for every score law?). State the large-n limit
   (n E|p|^2 tends to E_{w,q}[ E[e^(2Z) | w, q] / E[e^Z | w, q]^2 ], not the unconditional ratio) with its 1/n correction.
2. Correlated keys and queries (rho > 0). The exact effect on 1, or an expansion in rho with an explicit remainder.
3. Correlations. Within a row, sum_s g_ts = 0. Give E g_ts g_ts' (s != s'), E g_ts g_t's (t != t', one key in both V_t
   and V_t'), E g_ts g_t's' (both differ) and the same across two sequences (shared weights only), as functions of n_t,
   n_t' and the input cosines. Only the target mean p - 1/n can correlate two rows; say which of these vanish at rho = 0
   (two rows still share the keys k_s and the weights) and what replaces the log-normal correlation formula.
4. The target mean's coupling to the scores. Is E[diag p - p p^T] = (1 - E|p|^2) / (n - 1) (I - 11^T / n) exact here (by
   exchangeability alone)? Without Stein's lemma, give the regression of p_t - 1/n on the row-centred scores, its
   residual energy, and E|I_t - mean_s I_ts|^2 and its kurtosis (the ceiling's inputs).
5. The profile. For a visible-count profile (n_t), give the aggregate the engine reads, the mean square per visible
   entry sum_t E|g_t|^2 / sum_t n_t, and the per-row form, and whether rows with n_t <= 1 belong in the row count.
6. NUMERIC TARGET: at both instances above, sigma in {0.4, 1/sqrt(3), 0.8} and rho in {0, 0.2}: E|p_t|^2 for every n in
   [2, 63] and the aggregate of 5, certified to relative error 1e-3; the target-mean energy E|p|^2 - 1/n to relative 1e-2;
   each correlation of 3 to absolute 1e-3. If the target can't be met, say by how much and why.
7. General rule. State 1-5 for any H, m, any visible-count profile, any law of w_t (Gaussian with given covariance, or
   only given moments) and any nonnegative per-head score law R. Which functionals of the law enter exactly? If only
   moments of R are known, give an enclosure from its first k moments and the k needed for 6. (This is the rule the
   engine would ship; the indexer is one instance.)

## Falsification checks (for the referee)

Monte Carlo of the stated model in float64. Per draw: fresh A_h, K, W (W at std 1/sqrt(3 d), i.e. sigma^2 = 1/3, and at
sigma = 0.4, 0.8); inputs b_t, a_s, x_t built with exact Gram (Cholesky of the equicorrelated matrix with off-diagonal
rho, unit diagonal, times i.i.d. N(0, I) coordinates, then normalised); two sequences of T = 64 with independent inputs;
both mask instances; targets uniform on V_t. Use 2 x 10^5 draws at each of seeds 0, 1, 2 and report, per n, the sample
E|p|^2, E|g|^2 / n, E|p|^2 - 1/n and the correlations of 3 with their standard errors; a claimed value outside 4 standard
errors (pooled over the three seeds) refutes it. Also check the reduction of 1 by direct n-fold sampling at n = 2, 8, 63.
