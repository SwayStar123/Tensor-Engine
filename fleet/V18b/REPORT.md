# F200-V18b report: NEGATIVE

On the trained model the rho_V formula fails on 24/24 snapshots: rho_V equals kappa_C, with no e_C / (e_C + e_F)
dilution. The I blocks of chi and the MLP sign share hold. G0 24/24, G1 24/24, G2 0/24, G3 18/24. Table:
`results.md`; every number: `measured.json`; Gram blocks: `raw/*.npz`.

**Caveat first:** the derivation text is not in the repo, so the terms are PREREG.md's operational readings (C = last-map
change on trained features, F = init last map on the own inner maps' feature change, n = 2L writes). A different
reading can be recomputed from `raw/`.

| term | prediction | measured (range over 24) |
|---|---|---|
| chi's I blocks | 0 | -0.006..+0.001 at L = 32; -0.049..+0.009 at L = 4 |
| rho_V | kappa_C e_C / (e_C + e_F): 0.10-0.37 | 0.19-0.52; rho_V - kappa_C = +0.01..+0.04 |
| MLP share (r = 4) | sign 0.560, linear 0.667 | 0.53-0.58; 0.40-0.43 once converged |
| attention share (r = 1) | sign 0.241, linear 0.333 | 0.13-0.29 |

- **rho_V (G2).** F is not incoherent: kappa_F is 0.10-0.25, about half of kappa_C, and F aligns with C (2<F, C> is
  21-29% of e_V; the off-diagonal FC block sits 46-50 null sd out at L = 32). The prediction is low by 0.09-0.18
  everywhere. Crediting F's measured coherent share to C (tried after the fact) is still low by 0.07-0.13.
- **rho_T (G1).** rho_T = kappa_C S_C + chi_FF + 2 chi_FC holds within the band, but the band is weak at L = 4: rho_T
  there is 0.05-0.07 and chi_I reaches -0.049 at lr 1e-3, T = 100 (I anti-aligned with other writes' learned part,
  3-5 null sd; 10-18 sd at L = 32, where it is under 0.006). The F1 law then over-reads rho_T (0.10 against 0.05-0.06).
  2 chi_FC is the largest chi block, about three times chi_FF.
- **Share (G3).** The MLP share matches the sign formula while the loss is still falling (18 snapshots) and rejects
  the linear one (off by 0.09-0.14). The 6 misses are lr 1e-3 at T = 100 (loss 0.03): 0.40-0.43. Attention passes
  alone in 22/24. Estimator controls: clean within 0.03 of 0, planted 0.80 / 0.50 exact to 0.01.
- **Z1 past init (not gated).** Z1 falls: at lr 1e-3 by 4-6x by T = 20 and 250-970x by T = 100; at lr 1e-4 by 1.2-1.3x
  and 2.3-3.2x. Retention e_V / (T^2 e_D(0)) is 0.26-0.34 at lr 1e-4, T = 20 for both depths (depth-free, as in V18),
  and the cosine of D(0) with V(T) is 0.57-0.67 there, 0.18-0.23 at lr 1e-3, T = 100.
- **Separation profile.** I is flat at 0. V and C cosines fall with separation (L = 32, lr 1e-3, T = 100: 0.50 at
  one layer, 0.27 at 31); F is flatter (0.22 to 0.15).

## Limits
- rho_T here is per write (n = 2L), so it is smaller than V18's per-layer values and not directly comparable.
- The share formulas are one-sample results (my check); the runs use 256 tokens per batch. Whether they should hold
  at this batch is not derived.
- One fixed batch per seed, base width, lrs untuned; lr 1e-3 at T = 100 has memorised the batch.
- The G1 band (0.05 absolute) was set before the per-write rho_T was known to be that small.

## Reproduce
`pip install -e '.[torch,dev]'`, `python tools/build_core.py` (elan, cmake, libgmp-dev, libuv1-dev), then
`python fleet/V18b/run.py measure` (4 min on 4 cores) and `python fleet/V18b/run.py report`.
