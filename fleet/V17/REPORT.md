F200-V17 | DONE | QK-norm attention: all five predictions and the redraw control land inside their preregistered bands; engine coefficients agree

# F200-V17 report: attention with QK-norm

Master bbf02df, verified core built (elan v4.34.1, `tools/build_core.py`). Preregistration: `PREREG.md` (with
Amendment 1, made before any width sweep). Widths 64-1024 (head_dim 32-512, H = 2), seeds 0-2, float64, 100 steps.
Slope = OLS of log2(seed mean) on log2 n; brackets give the per-seed slope range.

## Verdicts

| Item | Prediction | Measured | Verdict |
|---|---|---|---|
| P1 score change maximal, all params, Adam | slope 0 +- 0.15 at steps 1, 100 | -0.015, -0.029 | PASS |
| P1 W_q / W_k only | 0 | -0.014, +0.015 | PASS |
| P1 gains only | 0 | -0.135, -0.145 (flat from n = 128; n = 64 is high) | PASS, thin margin |
| P2 total score scale n^-1 | engine: factor `scores0` = n^-1, gain multiplier and init n^0; init score slope -1/2 | n^-1; -0.455 | PASS |
| P3 gain placement is a gauge | relative trajectory difference < 1e-3 over 100 steps | B (all on q gain): 0; C (split): 1.2e-13 | PASS |
| P4 gain gradient | slope -1 | -1.006 [-1.075, -0.947]; relative to score gradient -1.033 | PASS |
| P4 Adam gain lr n^0 | step-1 score change slope 0 | -0.135 | PASS, thin margin |
| P4 SGD gain lr n^1 | 0 | -0.118 [-0.206, -0.035] | PASS on the mean; one seed outside |
| P4 SGD gain lr n^0 | -1 | -1.118 | PASS, thin margin |
| P5 engine coefficients | gain lr n^0 (Adam), n^1 (SGD); W_q / W_k init n^-1/2, lr n^-1 (Adam) | exactly these (below) | PASS |
| C khat redrawn each step | slope -1/2 at step 1 | -0.505 (step 10: -0.496, step 100: -0.567) | PASS |

## Engine coefficients (`derive.py`, `model_zoo.transformer(n_layers=1, qk_norm=True)`)

- ADAM: `q_norm0`, `k_norm0` multiplier 1, init 1, lr n^0, eps n^-3/2; `W_q0`, `W_k0` init n^-1/2, lr n^-1,
  eps n^-3/2; score factor `scores0` = n^-1.
- SGD: gains lr n^1; `W_q0`, `W_k0` lr n^0.
- The gain's Adam eps n^-3/2 is the n^-1 chain factor times the engine's n^-1/2 score gradient under its own
  unembed init n^-1. The measurement used unembed init n^-1/2 (Amendment 1), where the score gradient is n^0
  (measured slope +0.016) and the gain gradient reads n^-1.

## Things to know

- Not within band on a non-preregistered read: SGD gain lr n^1 at step 100 has slope -0.169, and the SGD series is
  non-monotone in width (seed-to-seed spread dominates at 3 seeds).
- Secondary, original data shape (vocab 64, B = T = 16, 4096 distinct query-key token pairs): gains-only Adam
  score change has slope -0.48 at steps 1-100, the unaligned floor Amendment 1 predicted; all-params step 1 is
  -0.177 (outside +-0.15), step 100 is -0.033. So the gain's "maximal" step under Adam needs head_dim well above the
  number of distinct score constraints; at these widths with realistic data the gain's own contribution is in
  the n^-1/2 regime, the same size as the redraw control. The W_q / W_k path is not affected.
- Limits: the measurement is plain torch with hand-set exponents equal to the engine's printed rules, not the
  engine's `GraphModel` / `EngineOptimizer` path; the measured block has no MLP (the engine graph has one); unembed
  init differs from the engine's as stated; P3 is the abc rescaling (init x c, Adam lr x c, eps / c) and is exact by
  construction, the run confirms it to round-off.

## Slopes (`fit.py` output)

```
adam_all             init_score             slope -0.455  per-seed [-0.462, -0.443]  means 0.174 0.107 0.0825 0.0619 0.0474
adam_all             score_grad             slope +0.016  per-seed [-0.072, +0.084]  means 0.795 0.735 1.04 0.816 0.799
adam_all             gain_grad              slope -1.006  per-seed [-1.075, -0.947]  means 0.00213 0.000572 0.000715 0.000226 0.000104
adam_all             gain_grad/score_grad   slope -1.033  per-seed [-1.159, -0.875]  means 0.00277 0.000775 0.00067 0.000272 0.00013
adam_all             d1                     slope -0.015  per-seed [-0.024, -0.007]  means 0.0807 0.0699 0.078 0.0716 0.0756
adam_all             d10                    slope -0.085  per-seed [-0.108, -0.063]  means 0.396 0.33 0.375 0.355 0.284
adam_all             d100                   slope -0.029  per-seed [-0.054, -0.020]  means 0.884 0.825 0.889 0.839 0.793
adam_gain            init_score             slope -0.455  per-seed [-0.462, -0.443]  means 0.174 0.107 0.0825 0.0619 0.0474
adam_gain            score_grad             slope +0.016  per-seed [-0.072, +0.084]  means 0.795 0.735 1.04 0.816 0.799
adam_gain            gain_grad              slope -1.006  per-seed [-1.075, -0.947]  means 0.00213 0.000572 0.000715 0.000226 0.000104
adam_gain            gain_grad/score_grad   slope -1.033  per-seed [-1.159, -0.875]  means 0.00277 0.000775 0.00067 0.000272 0.00013
adam_gain            d1                     slope -0.135  per-seed [-0.188, -0.098]  means 0.00143 0.000995 0.00102 0.000947 0.000914
adam_gain            d10                    slope -0.134  per-seed [-0.189, -0.093]  means 0.0142 0.00994 0.0102 0.00948 0.00914
adam_gain            d100                   slope -0.145  per-seed [-0.204, -0.102]  means 0.146 0.106 0.108 0.0975 0.092
adam_qk              init_score             slope -0.455  per-seed [-0.462, -0.443]  means 0.174 0.107 0.0825 0.0619 0.0474
adam_qk              score_grad             slope +0.016  per-seed [-0.072, +0.084]  means 0.795 0.735 1.04 0.816 0.799
adam_qk              d1                     slope -0.014  per-seed [-0.022, -0.008]  means 0.0794 0.0691 0.0771 0.0707 0.0747
adam_qk              d10                    slope -0.007  per-seed [-0.039, +0.015]  means 0.509 0.511 0.531 0.492 0.506
adam_qk              d100                   slope +0.015  per-seed [-0.053, +0.095]  means 0.744 0.808 0.789 0.784 0.794
control_redraw       init_score             slope -0.500  per-seed [-0.508, -0.488]  means 0.182 0.118 0.0849 0.0624 0.0442
control_redraw       score_grad             slope +0.007  per-seed [-0.083, +0.066]  means 0.822 0.736 1.05 0.818 0.799
control_redraw       gain_grad              slope -0.950  per-seed [-0.995, -0.840]  means 0.00077 0.000396 0.000292 0.00012 5.2e-05
control_redraw       gain_grad/score_grad   slope -0.963  per-seed [-1.061, -0.894]  means 0.000967 0.000527 0.000279 0.000148 6.49e-05
control_redraw       d1                     slope -0.505  per-seed [-0.511, -0.498]  means 0.00108 0.000761 0.000513 0.00038 0.000267
control_redraw       d10                    slope -0.496  per-seed [-0.507, -0.480]  means 0.0041 0.00277 0.00212 0.00141 0.00103
control_redraw       d100                   slope -0.567  per-seed [-0.604, -0.547]  means 0.0132 0.00853 0.00583 0.00384 0.00277
gauge: max relative trajectory difference B=0.00e+00 C=1.17e-13
orig_v64_adam_all    init_score             slope -0.499  per-seed [-0.505, -0.494]  means 0.176 0.125 0.0875 0.0622 0.0443
orig_v64_adam_all    score_grad             slope -0.006  per-seed [-0.016, +0.006]  means 1.34 1.32 1.34 1.31 1.32
orig_v64_adam_all    gain_grad              slope -1.017  per-seed [-1.051, -0.963]  means 0.00054 0.000252 0.000139 6.11e-05 3.23e-05
orig_v64_adam_all    gain_grad/score_grad   slope -1.013  per-seed [-1.044, -0.947]  means 0.000404 0.000191 0.000104 4.66e-05 2.45e-05
orig_v64_adam_all    d1                     slope -0.177  per-seed [-0.183, -0.171]  means 0.0151 0.0112 0.00952 0.00902 0.00907
orig_v64_adam_all    d10                    slope -0.161  per-seed [-0.164, -0.156]  means 0.137 0.106 0.0902 0.0868 0.0865
orig_v64_adam_all    d100                   slope -0.033  per-seed [-0.041, -0.028]  means 0.499 0.493 0.489 0.473 0.455
orig_v64_adam_gain   init_score             slope -0.499  per-seed [-0.505, -0.494]  means 0.176 0.125 0.0875 0.0622 0.0443
orig_v64_adam_gain   score_grad             slope -0.006  per-seed [-0.016, +0.006]  means 1.34 1.32 1.34 1.31 1.32
orig_v64_adam_gain   gain_grad              slope -1.017  per-seed [-1.051, -0.963]  means 0.00054 0.000252 0.000139 6.11e-05 3.23e-05
orig_v64_adam_gain   gain_grad/score_grad   slope -1.013  per-seed [-1.044, -0.947]  means 0.000404 0.000191 0.000104 4.66e-05 2.45e-05
orig_v64_adam_gain   d1                     slope -0.480  per-seed [-0.488, -0.477]  means 0.00106 0.00076 0.000545 0.000387 0.000282
orig_v64_adam_gain   d10                    slope -0.480  per-seed [-0.486, -0.477]  means 0.0106 0.00757 0.00545 0.00387 0.00282
orig_v64_adam_gain   d100                   slope -0.482  per-seed [-0.490, -0.472]  means 0.11 0.0783 0.0558 0.0399 0.0291
sgd_gain_lr0         init_score             slope -0.455  per-seed [-0.462, -0.443]  means 0.174 0.107 0.0825 0.0619 0.0474
sgd_gain_lr0         score_grad             slope +0.016  per-seed [-0.072, +0.084]  means 0.795 0.735 1.04 0.816 0.799
sgd_gain_lr0         gain_grad              slope -1.006  per-seed [-1.075, -0.947]  means 0.00213 0.000572 0.000715 0.000226 0.000104
sgd_gain_lr0         gain_grad/score_grad   slope -1.033  per-seed [-1.159, -0.875]  means 0.00277 0.000775 0.00067 0.000272 0.00013
sgd_gain_lr0         d1                     slope -1.118  per-seed [-1.206, -1.035]  means 0.00131 0.000236 0.000338 9.66e-05 4.27e-05
sgd_gain_lr0         d10                    slope -1.121  per-seed [-1.214, -1.035]  means 0.0133 0.00236 0.00338 0.000965 0.000427
sgd_gain_lr0         d100                   slope -1.207  per-seed [-1.331, -1.121]  means 0.177 0.0239 0.0351 0.0096 0.00427
sgd_gain_lr1         init_score             slope -0.455  per-seed [-0.462, -0.443]  means 0.174 0.107 0.0825 0.0619 0.0474
sgd_gain_lr1         score_grad             slope +0.016  per-seed [-0.072, +0.084]  means 0.795 0.735 1.04 0.816 0.799
sgd_gain_lr1         gain_grad              slope -1.006  per-seed [-1.075, -0.947]  means 0.00213 0.000572 0.000715 0.000226 0.000104
sgd_gain_lr1         gain_grad/score_grad   slope -1.033  per-seed [-1.159, -0.875]  means 0.00277 0.000775 0.00067 0.000272 0.00013
sgd_gain_lr1         d1                     slope -0.118  per-seed [-0.206, -0.035]  means 0.00131 0.000473 0.00135 0.000772 0.000683
sgd_gain_lr1         d10                    slope -0.122  per-seed [-0.210, -0.038]  means 0.0133 0.00473 0.0136 0.00769 0.00682
sgd_gain_lr1         d100                   slope -0.169  per-seed [-0.249, -0.104]  means 0.177 0.0495 0.196 0.0882 0.0739
```

## Engine rules (`derive.py` output)

```
== ADAM
embed        mult=1 init=1 lr=1 eps=n^-1 status=Status.STEPPED
ln_attn0     mult=1 init=1 lr=1 eps=n^-1 status=Status.STEPPED
W_q0         mult=1 init=n^(-1/2) lr=n^-1 eps=n^(-3/2) status=Status.STEPPED
W_k0         mult=1 init=n^(-1/2) lr=n^-1 eps=n^(-3/2) status=Status.STEPPED
W_v0         mult=1 init=n^(-1/2) lr=n^-1 eps=n^-1 status=Status.STEPPED
q_norm0      mult=1 init=1 lr=1 eps=n^(-3/2) status=Status.STEPPED
k_norm0      mult=1 init=1 lr=1 eps=n^(-3/2) status=Status.STEPPED
W_o0         mult=1 init=n^(-1/2) lr=n^-1 eps=n^-1 status=Status.STEPPED
ln_mlp0      mult=1 init=1 lr=1 eps=n^-1 status=Status.STEPPED
W_up0        mult=1 init=n^(-1/2) lr=n^-1 eps=n^-1 status=Status.STEPPED
W_down0      mult=1 init=n^(-1/2) lr=n^-1 eps=n^-1 status=Status.STEPPED
ln_f         mult=1 init=1 lr=1 eps=n^-1 status=Status.STEPPED
unembed      mult=1 init=n^-1 lr=n^-1 eps=1 status=Status.STEPPED
== SGD
embed        mult=1 init=1 lr=n eps=None status=Status.STEPPED
ln_attn0     mult=1 init=1 lr=n eps=None status=Status.STEPPED
W_q0         mult=1 init=n^(-1/2) lr=1 eps=None status=Status.STEPPED
W_k0         mult=1 init=n^(-1/2) lr=1 eps=None status=Status.STEPPED
W_v0         mult=1 init=n^(-1/2) lr=1 eps=None status=Status.STEPPED
q_norm0      mult=1 init=1 lr=n eps=None status=Status.STEPPED
k_norm0      mult=1 init=1 lr=n eps=None status=Status.STEPPED
W_o0         mult=1 init=n^(-1/2) lr=1 eps=None status=Status.STEPPED
ln_mlp0      mult=1 init=1 lr=n eps=None status=Status.STEPPED
W_up0        mult=1 init=n^(-1/2) lr=1 eps=None status=Status.STEPPED
W_down0      mult=1 init=n^(-1/2) lr=1 eps=None status=Status.STEPPED
ln_f         mult=1 init=1 lr=n eps=None status=Status.STEPPED
unembed      mult=1 init=n^-1 lr=n^-1 eps=None status=Status.STEPPED
```
