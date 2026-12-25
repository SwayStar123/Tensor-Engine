# F200-V34 preregistration (frozen before any executed measurement)

Constants: SOAP's step-one operator excess at a full-rank batch (findings: 1.05 / 1.30 / 2.05 at n = 128 / 512 / 2048,
settings not recorded in the repo) and AdaMuon's flat window (`SIGN_TERM_COUNT`: NS lifts the step flat only below an
undetermined width j*_K(k)). Predictions: `predict.py` -> `predictions.json` (committed with this file; theory only,
no executed optimizer).

## SOAP (engine `Rotated.execute`, step 1, betas (0.95, 0.95))
- Laws: **mp** = rank-4 signal (SNR 6,5,4,3 x noise edge/2) + iid noise at B = n (Marchenko-Pastur, square: quarter
  circle down to 0); **flat** control = U diag(linspace(1, 2)) V^T, Haar U, V. eps = rel x s_rms, rel in {1e-6, 1e-4,
  1e-2}; dtype float32 / float64; n in {128, 512, 2048}; 3 seeds. Measured: ||step||_op (flat reading: 1).
- P1 (spectrum alone): exact step one is U diag(s/(s+eps)) V^T for any spectrum, so a Marchenko-Pastur spectrum causes
  **no** excess: float64 cells op <= 1.01 for both laws.
- P2 (MP gaps x eigh roundoff): Adam's sign map fills Q_L^T G Q_R's off-diagonal where the first-order eigenvector
  error (eta = u s_max^2/sqrt(n) per Gram entry, over s_i^2 - s_j^2) exceeds eps; predicted op per cell in
  `predictions.json` (c = 1, not fitted). Pass: in every cell with predicted op > 1.05, |ln(meas/pred)| <= ln 1.5,
  and meas increasing in n where pred is; flat control's excess below mp's at matched (dtype, rel, n).
- Verdict: constant EXPLAINED iff P1 and P2 pass; MP-ONLY if float64 shows excess; otherwise NEGATIVE.

## AdaMuon (engine `ADAMUON` chain)
- Gradients: one rank-one use per step g_t = delta_t x_t^T (Gaussian); control: g_t Haar orthogonal (flat spectrum).
  Steps t = 2, 3, 5 (k = t lag terms, heavy-ball 0.95); n in {128, ..., 4096}; 3 seeds.
- Measured r = sigma_max sqrt(n) / ||.||_F (flat 1, rank one sqrt(n)) of (a) the NS stage `SignOrthogonal.execute`,
  (b) the full executed step.
- P3 (lag spectrum, equal-weight approximation 0.95^l ~ 1): Sign(M) = Funk-Hecke modes of sgn(z.w) on S^(k-1)
  (lambda_1 = Gamma(k/2)/(sqrt(pi)Gamma((k+1)/2))) + quarter-circle bulk; NS quintic map -> predicted r_NS per (k, n).
  Pass: |ln(meas/pred)| <= ln 1.25 per cell; flat window = n where r_NS < 1.6: predicted k = 2 crosses at
  ~2048 (1.61) and reaches 1.98 at 4096; k = 3, 5 and the control stay flat (<= 1.46) through 4096.
- P4: the full step's PostSecondMoment (beta None) is sgn(Q); prediction r_full = lambda_1(k) sqrt(n) (no flat
  window at all), control O(1) (2.0). Pass: |ln(meas/pred)| <= ln 1.5 per cell.
- Verdict per constant: EXPLAINED / NEGATIVE by these gates.
