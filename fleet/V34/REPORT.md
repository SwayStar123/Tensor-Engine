# F200-V34 | NEGATIVE | MP spectrum causes no SOAP excess (float32 roundoff does); AdaMuon's window is not given by the lag spectrum

Frozen: `PREREG.md`, `predict.py` -> `predictions.json` (commit before any measurement). Executed: `measure.py`
(engine `SOAP.transform.execute`, `ADAMUON.transform.execute`, `SignOrthogonal.filtered/orthogonalise`), 3 seeds;
gates: `compare.py` -> `compare.txt`. Settings of the original 1.05 / 1.30 / 2.05 run are not recorded in the repo.

## SOAP step-one ||step||_op (flat reading 1)
- P1 PASS: float64, both laws, every eps: op <= 1.000. A Marchenko-Pastur spectrum (signal + noise at B = n)
  produces no excess; exact step one is U diag(s/(s+eps)) V^T.
- P2 FAIL: float32 excess grows with n and falls with eps (mp, eps = 1e-4 s_rms: 1.47 / 3.50 / 8.35; 1e-2: 1.00 /
  1.13 / 1.51 at n = 128 / 512 / 2048), but the first-order eigh model under-predicts 2-5x at n >= 512, and the flat
  control also shows it (2.36 at 2048, 1e-4), so it is not MP-specific.
- Verdict: NEGATIVE for the MP hypothesis. Consistent with findings 2026-11-19 (eigh roundoff); its constant stays
  underived.

## AdaMuon (r = sigma_max sqrt(n)/||.||_F)
- NS stage: k = 3, 5 and the control within 25% (30/30); k = 2 FAIL (meas 1.70-3.30 vs pred 1.30-1.98).
- Full step: k = 2 is exactly lambda_1 sqrt(n) (6/6, sgn of the polar = Sign(M2)); k = 3, 5 FAIL: a flat window the
  prediction lacks: k = 3 2.1-2.3 up to n = 1024, then 3.0 / 4.7 at 2048 / 4096; k = 5 1.8-2.0 up to 1024, 2.6 at 4096.
  Control flat (1.4-1.6).
- Verdict: NEGATIVE: the equal-weight lag spectrum does not place the crossover (measured ~1-2K at k = 3, ~2-4K at k = 5).
