# F200-V17 preregistration: attention with QK-norm (written before any run)

Master bbf02df. No engine, test or doc edits. Scripts: `fleet/V17/derive.py` (engine coefficients),
`fleet/V17/measure.py` (torch measurement, plain torch, exponents hand-set to the predictions below and compared
against the engine's printed rules), `fleet/V17/fit.py` (slopes, verdicts).

## Model
One pre-norm attention block: embed(vocab 64 -> n), RMSNorm, W_q / W_k / W_v (n -> H=2 heads x n/2), QK-norm
(RMSNorm over head_dim on q and k, per-coordinate gain shared across heads), score = s * sum_i qhat_i khat_i,
softmax, attend, W_o, residual, RMSNorm, unembed, cross-entropy on random tokens (B=16, T=16, one fixed batch).
Width axis n = d_model = 2 * head_dim in {64, 128, 256, 512, 1024}; seeds 0, 1, 2.
Parameterisation ("placement A"): gains init 1, score multiplier s = (n/2)^-1 (n^-1 in head_dim), hidden matrices
init std fan_in^-1/2, unembed zero-init is NOT used (std n^-1 instead, so step-one score gradients are nonzero).
Adam: lr n^0 for gains, n^-1 for matrices (embedding n^0), eps scaled as the gradient or set to 1e-30 (reported).
SGD run for the gain-lr claim only.

## Predictions and decision rules (slope = OLS of log2 quantity on log2 n over the 5 widths, mean over seeds)
P1 Score change is maximal at step 1 and step 100: RMS over (batch, head, query, key) of score(t) - score(0) has
   width slope in [-0.15, 0.15] for t = 1 and t = 100 (Adam, all parameters trained). Also reported with only the
   gain trained and only W_q / W_k trained.
P2 Free gain: total score scale n^-1. The engine's derived score scale x gain multiplier x gain init has width
   exponent -1 (engine read-out), and in measurement the init score RMS has slope -1/2 +- 0.15 (CLT) while the
   trained change has slope 0 (P1).
P3 Gain placement is a gauge. Three placements of the n^-1: (A) on the score multiplier, gains at 1; (B) on the q
   gain (init n^-1, Adam lr x n^-1, eps x n... i.e. abc-rescaled), k gain 1; (C) n^-1/2 on each gain (abc-rescaled).
   Verdict PASS if max over 100 steps of relative score-trajectory difference
   ||S_X(t) - S_A(t)|| / ||S_A(t) - S_A(0)|| < 1e-3 (float64) at every width and seed, for X in {B, C}.
P4 Gain gradient RMS at init (placement A) has slope -1 +- 0.15; hence Adam lr n^0 and SGD lr n^1: with those lrs
   the gain-only step-one score change has slope 0 +- 0.15 under each optimizer; with SGD lr n^0 the slope is -1.
P5 Engine comparison: `derive_for` + `parameterize` on `model_zoo.transformer(n_layers=1, qk_norm=True)` under ADAM
   and SGD. Report the q/k gain and W_q / W_k multiplier, init, lr (and eps) exponents; PASS if gain lr is n^0
   (Adam) / n^1 (SGD) up to the engine's stated gauge, and the W_q / W_k rules, plugged into the measurement
   (matrices-only run), give step-1 and step-100 score-change slope 0 +- 0.15. A mismatch is reported as found.
C  Control: khat replaced by a fresh independent unit-RMS Gaussian draw at every step and at evaluation (gain-only
   training, Adam). Predicted score-change slope -1/2 +- 0.15 at step 1 (shortfall n^-1/2 relative to P1).

Any slope outside its band is reported as a FAIL for that item, not re-run with other settings. Deviations from
this file are listed in the report.

## Amendment 1 (before any width sweep; only a width-64 smoke run of the script had been made)
- Data: vocab 4, B = 8, T = 8, no causal mask, instead of vocab 64, B = T = 16. Reason (theory, not a fit): with no
  positions a score depends only on its (query token, key token) pair, and Adam's sign step on a gain aligns with
  one pair's score only once head_dim >> the number of distinct pairs (4096 at vocab 64, 16 at vocab 4); at widths
  <= 1024 the vocab-64 run would read the unaligned n^-1/2 noise floor. The vocab-64 configuration is still run and
  reported as secondary (`orig_v64_*`), with predicted gain-only slope near -1/2 for this stated reason.
- Unembed init std n^-1/2 (logits Theta(1) at init) instead of n^-1: with n^-1 the score gradient at init is itself
  n^-1/2 and P4's raw gain gradient would read n^-3/2. P4 is judged on gain_grad and also reported relative to the
  score gradient (sum-normalised), whose slope should be 0.
- Base constants: Adam lr 3e-3 at n = 64, betas (0.9, 0.999), eps 1e-30 (abc-rescaled with the gain); SGD lr 1.0.
- Control read: the trained gains' score change s * sum_i (g_q g_k - init)_i qhat_i khat_i on a fresh khat draw.
