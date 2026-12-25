# F200-V06 report: Adam junk / coherent energy after step one

Verdict: **synthetic arm CONFIRMED, MLP arm NOT MEASURED at the preregistered power** (post-hoc 4x replicas agree
with the law on the two seeds that clear the entry floor). Protocol and decision rule: `PREREG.md` (committed before
any measurement; amendment A1 committed before any gated measurement).

Statistic: `S/(2/pi)` with `S = q_T/q_1 * (1+beta1)/(1-beta1)`; the law says 1. Executed `torch.optim.Adam`,
T = 400, 3 seeds, R = 4096 replicas.

| arm | entries per seed | S/(2/pi) range over 4 beta1 x 3 seeds | rule | outcome |
|---|---|---|---|---|
| synthetic, rho in [0.02, 0.1] | 2000 | 0.997 - 1.036 | [0.95, 1.05] | confirmed |
| synthetic, rho in [2, 4] (control) | 2000 | 9.4 - 11.5 | outside [0.5, 2] | leaves the law |
| MLP B=32, rho <= 0.2 | 6, 42, 42 | 0.75 - 1.34 | [0.90, 1.10], floor 20 | not measured (seed 0 under the floor) |
| MLP B=512, rho >= 2 (control) | 136, 97, 89 | 9.5 - 21.8 | outside [0.5, 2] | leaves the law |

- beta1 = 0 control (isolates 2/pi): synthetic 1.001, 0.997, 1.036: passes.
- The momentum factor holds everywhere it was measured: within one seed the four beta1 values agree to a few percent
  in every arm, MLP included (e.g. MLP seed 1: 0.749, 0.770, 0.766, 0.786). The scatter is per seed, i.e. in `q_1`
  and the constant, not in `(1-beta1)/(1+beta1)`.
- MLP, the two seeds above the floor: 0.75-0.79 and 0.92-0.96 at R = 4096, outside the band on seed 1. Read as
  preregistered this is not a confirmation.

## Not gated (exploratory / post hoc)

- Post hoc, MLP B=32 with R = 16384 (same seeds and data): seed 1 0.96-0.99, seed 2 0.95-1.05 (inside the band);
  seed 0 (6 entries) 1.25-1.29. So the R = 4096 miss on seed 1 is consistent with estimator noise on ~40 weak
  entries; seed 0's six entries sit ~27% high at both R and are unexplained. No standard errors were computed.
- Original teacher-0.1 MLP arm (pre-amendment design): 6, 40, 41 entries, 0.77-1.49, same picture.
- MLP B=2 (non-Gaussian minibatch noise): 1.57-1.65, 1.12-1.25, 0.91-0.94 by seed: the constant is not 2/pi there
  on two of three seeds, as expected since 2/pi is the Gaussian sign constant; beta1 dependence still holds.
- Early steps: the finite-t form `(1+beta1^t)/(1-beta1^t)` is exceeded by ~27% at t = 2 and ~5% at t = 10 on the
  synthetic arm (v_hat averages only t squared gradients), so the law is a settled-step statement, not a step-two one.

## Deviations from PREREG.md

- Amendment A1 (teacher scale, signal-arm batch 512 with a shared gradient) as recorded there.
- A1's premise was wrong: teacher scale 0.01 did not raise the entry count (rho is set by the network's own output
  at init, not the teacher), so seed 0 stayed at 6 entries.
- The R = 16384 arm was added after seeing the R = 4096 MLP numbers; it is not gated.
- No band, threshold or entry set was changed.

## Reproduce

`python synthetic.py {noise|signal} SEED`, `python mlp.py {noise|signal|tiny_batch|noise_teacher0.1} SEED [REPLICAS]`
(each prints one JSON line; redirect to `out/<name>.json`), then `python aggregate.py`. Full tables:

## mlp_noise  entries per seed [6, 42, 42]
| beta1 | seed 0: S/(2/pi) at T=400 | seed 1: S/(2/pi) at T=400 | seed 2: S/(2/pi) at T=400 | t=2 (finite-t form) | t=10 (form) |
| 0.0 | 1.1700 | 0.7494 | 0.9205 | 1.209 0.912 1.072 (1.000) | 1.187 0.897 1.031 (1.000) |
| 0.5 | 1.3191 | 0.7704 | 0.9334 | 2.069 1.641 1.881 (1.667) | 1.247 0.857 0.978 (1.002) |
| 0.9 | 1.3389 | 0.7655 | 0.9552 | 11.950 9.718 10.966 (9.526) | 2.544 1.735 1.925 (2.071) |
| 0.95 | 1.3052 | 0.7864 | 0.9504 | 24.501 19.976 22.505 (19.513) | 4.870 3.349 3.697 (3.984) |
range [0.7494, 1.3389] -> NOT MEASURED (entry floor)

## mlp_noise_R16384  entries per seed [6, 42, 42]
| beta1 | seed 0: S/(2/pi) at T=400 | seed 1: S/(2/pi) at T=400 | seed 2: S/(2/pi) at T=400 | t=2 (finite-t form) | t=10 (form) |
| 0.0 | 1.2862 | 0.9943 | 1.0497 | 1.389 1.345 1.135 (1.000) | 1.303 0.935 0.912 (1.000) |
| 0.5 | 1.2511 | 0.9592 | 1.0215 | 2.317 2.178 1.948 (1.667) | 1.255 0.999 0.956 (1.002) |
| 0.9 | 1.2818 | 0.9821 | 0.9593 | 13.266 12.330 11.275 (9.526) | 2.603 2.120 2.015 (2.071) |
| 0.95 | 1.2933 | 0.9792 | 0.9452 | 27.178 25.235 23.124 (19.513) | 5.011 4.082 3.875 (3.984) |
range [0.9452, 1.2933] -> NOT MEASURED (entry floor)

## mlp_noise_teacher0.1  entries per seed [6, 40, 41]
| beta1 | seed 0: S/(2/pi) at T=400 | seed 1: S/(2/pi) at T=400 | seed 2: S/(2/pi) at T=400 | t=2 (finite-t form) | t=10 (form) |
| 0.0 | 1.4554 | 0.7724 | 0.8909 | 1.527 0.997 1.051 (1.000) | 1.319 0.802 1.002 (1.000) |
| 0.5 | 1.4914 | 0.8082 | 0.9008 | 2.413 1.763 1.833 (1.667) | 1.329 0.800 0.967 (1.002) |
| 0.9 | 1.3837 | 0.7983 | 0.9300 | 13.506 10.351 10.655 (9.526) | 2.677 1.735 1.896 (2.071) |
| 0.95 | 1.3488 | 0.8146 | 0.9270 | 27.610 21.259 21.858 (19.513) | 5.128 3.377 3.635 (3.984) |
range [0.7724, 1.4914] -> NOT MEASURED (entry floor)

## mlp_signal  entries per seed [136, 97, 89]
| beta1 | seed 0: S/(2/pi) at T=400 | seed 1: S/(2/pi) at T=400 | seed 2: S/(2/pi) at T=400 | t=2 (finite-t form) | t=10 (form) |
| 0.0 | 21.8177 | 15.0496 | 10.7379 | 11.935 8.440 6.140 (1.000) | 19.904 13.672 9.874 (1.000) |
| 0.5 | 21.6841 | 14.8728 | 10.6519 | 4.872 3.785 2.874 (1.667) | 15.818 10.835 7.836 (1.002) |
| 0.9 | 20.5919 | 14.0829 | 10.1341 | 7.433 7.347 6.285 (9.526) | 5.486 4.103 3.130 (2.071) |
| 0.95 | 19.1904 | 13.2046 | 9.4902 | 14.421 14.413 12.445 (19.513) | 5.381 4.435 3.513 (3.984) |
range [9.4902, 21.8177] -> control leaves the law

## mlp_tiny_batch  entries per seed [40, 96, 95]
| beta1 | seed 0: S/(2/pi) at T=400 | seed 1: S/(2/pi) at T=400 | seed 2: S/(2/pi) at T=400 | t=2 (finite-t form) | t=10 (form) |
| 0.0 | 1.5730 | 1.2476 | 0.9164 | 1.620 1.464 1.729 (1.000) | 1.651 1.123 0.950 (1.000) |
| 0.5 | 1.5949 | 1.1923 | 0.9441 | 2.586 2.344 2.523 (1.667) | 1.650 1.145 0.976 (1.002) |
| 0.9 | 1.6462 | 1.1350 | 0.9221 | 14.516 13.161 13.702 (9.526) | 3.285 2.383 2.061 (2.071) |
| 0.95 | 1.6442 | 1.1173 | 0.9114 | 29.683 26.914 27.936 (19.513) | 6.286 4.581 3.983 (3.984) |
range [0.9114, 1.6462] -> exploratory, not gated

## synthetic_noise  entries per seed [2000, 2000, 2000]
| beta1 | seed 0: S/(2/pi) at T=400 | seed 1: S/(2/pi) at T=400 | seed 2: S/(2/pi) at T=400 | t=2 (finite-t form) | t=10 (form) |
| 0.0 | 1.0011 | 0.9974 | 1.0359 | 1.276 1.269 1.301 (1.000) | 1.051 1.047 1.073 (1.000) |
| 0.5 | 1.0039 | 1.0034 | 1.0355 | 2.128 2.117 2.154 (1.667) | 1.052 1.060 1.082 (1.002) |
| 0.9 | 1.0072 | 1.0052 | 1.0325 | 12.169 12.108 12.282 (9.526) | 2.170 2.193 2.229 (2.071) |
| 0.95 | 1.0070 | 1.0050 | 1.0313 | 24.928 24.803 25.152 (19.513) | 4.175 4.217 4.286 (3.984) |
range [0.9974, 1.0359] -> law CONFIRMED

## synthetic_signal  entries per seed [2000, 2000, 2000]
| beta1 | seed 0: S/(2/pi) at T=400 | seed 1: S/(2/pi) at T=400 | seed 2: S/(2/pi) at T=400 | t=2 (finite-t form) | t=10 (form) |
| 0.0 | 11.1828 | 11.5186 | 10.6565 | 6.430 6.623 6.144 (1.000) | 10.292 10.604 9.821 (1.000) |
| 0.5 | 11.1102 | 11.4504 | 10.5829 | 3.057 3.133 2.942 (1.667) | 8.184 8.434 7.810 (1.002) |
| 0.9 | 10.5455 | 10.8616 | 10.0431 | 6.854 6.939 6.706 (9.526) | 3.353 3.438 3.218 (2.071) |
| 0.95 | 9.8538 | 10.1436 | 9.3835 | 13.572 13.729 13.295 (19.513) | 3.890 3.973 3.754 (3.984) |
range [9.3835, 11.5186] -> control leaves the law
