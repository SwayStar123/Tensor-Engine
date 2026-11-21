# Round 2 numerics: the non-converged loops (Q1) and the horizon tests (Q2)

Status of every statement here: **numerical**, on a reimplementation (round-1 `core.py`, unchanged), not the shipped path.
Files: `lib.py` (trainer on top of `core.py`), `q1.py` / `q1an.py` / `ftab.py` (loop map), `limscan.py` (T = 1 recursion),
`q2.py` / `q2an.py` (c = c0/L Gram split), `q3.py` / `q3an.py` (rho = 0 end, run-measurable bounds), `out/*.jsonl` (raw),
`F_TABLES.txt` (every F table, all rows; `q1.py` stages `small` (stopped after the first two B solves), `rest`, `big`, `bigB` (14 rows), `fin`), `TABLES2_FULL.md` (all Q2 Gram-split tables, incl. lag cosines), `limscan.out`.

## Conventions (exact)

Round-1 model and optimizer, unchanged: frozen embedding, `h_{l+1} = h_l + c W2 relu(W1 rmsnorm(h_l))`, `W1 ~ N(0, 2/n)`,
`W2 ~ N(0, 1/n)`, trainable readout `f = w.u/n` (lr 0.05), loss `0.5 mean (f-y)^2`, fresh batch per step, hidden per-entry
lr `eta/n`, `sign` or `adam` (.9, .999, eps 1e-12), d0 = 32. `lib.F` reproduces round-1 loop iterates to 4 digits
(0.0411 -> 0.0688, 0.0688 -> 0.0411, 0.0940 -> 0.0976, 0.0861 -> 0.0877, 0.0569 -> 0.0663).
- Loop map: `F(rho_in) = rho` measured after T steps at `c = [L (1 + (L-1) rho_in)]^-1/2` (c_hat = 1), eta depth-free.
  **Round 1 already used common random numbers**: the seed fixes init, batch sequence and probe for every iterate, so
  each loop iterates one deterministic function. "Different batches between iterations" is excluded as a cause.
- rho is reported on three inputs sets from the same run: round-1's held-out probe (P = 64), a second held-out probe
  (P = 512), and the last training batch (B = 128).
- Slope identity used below: with `M(c) = c^2 L J(c)`, fixed points solve `M(c) = c_hat^2`, and
  `F'(rho) = -1/2 dlnJ/dlnc`. So: unique fixed point for every c_hat iff M is strictly increasing iff `F' < 1`
  everywhere; plain iteration is locally stable iff `|dlnJ/dlnc| < 2`; a period-2 cycle needs `dlnJ/dlnc > 2` (J rising
  faster than c^2), multiple fixed points need `dlnJ/dlnc < -2` somewhere.
- Q2: n = 512, probe P = 64, 3 seeds (null: 8 seeds), mean ± sd over seeds. With 3 seeds the sd is itself uncertain by ~50%.
- Compute: two single-thread processes, about 65 minutes of wall time in total (budget 60). The VM restarted once mid-run;
  finished rows were kept, unfinished stages were relaunched (deterministic, so nothing is mixed).

# QUESTION 1: solver or dynamics?

## Verdicts

| Case (round 1) | What F looks like (same seed, CRN) | Verdict |
|---|---|---|
| A: T=5, eta=0.3, L=16, seed 2: cycle 0.041 <-> 0.069 | One crossing of the diagonal at 0.0530; around it F falls from 0.068 to 0.044 over rho_in 0.045..0.058 (mean slope -1.9, locally -2 to -3) | **Solver** (plain iteration on a unique root with F' < -1). The steep stretch is a real feature of this realisation's dynamics (below), not seen at n = 1024 (3 seeds) or 2048 (1 seed) |
| E: T=20, eta=0.3, L=32, seed 1: two converged starts 0.088 / 0.124 | On the P = 64 probe F hugs the diagonal over 0.09..0.125 and crosses it three times (0.099, 0.100, 0.124). On the P = 512 probe and on the train batch there is **one** crossing (0.112..0.116), at a jump of F of 0.017..0.03 within one 1e-3 grid step | **Measurement noise (P = 64) on top of a jump of F**; start 0 "converged" by tolerance while still creeping (increments 0.0016 with F' ~ 0.7-1). Not a bistability: one root at n = 1024 |
| B: T=5, eta=0.3, L=64, seed 1: 0.094 <-> 0.097 | One crossing on P = 64 (0.0934), F rough at the 3e-3..1e-2 scale near it (bisection residual 4e-4 at a 6e-5 bracket) | **Solver/tolerance on a rough F.** But at this (T, eta, L), n = 256, **3 of 5 seeds have three or more roots, on every probe** (seed 4: 0.034, 0.066, 0.079 with F' = +10, -7). At n = 1024: 0 of 2 seeds. **Finite-width, per-realisation multiplicity** |
| C: T=5, eta=0.3, L=256, seed 1 (both starts) | One root (0.055..0.063), F' about -0.3..-0.6 on a coarse grid; round-1 iterates contract with ratio -0.77 | **Tolerance artefact** (needs ~20 iterations, 10 allowed) |
| D: T=5, eta=1, L=256, seed 0 | One root (0.20), F' = -0.8..-1.0; round-1 iterates contract with ratio -0.72 | **Tolerance artefact / marginal contraction** |
| L=256 third case (T=5, eta=0.3, seed 1, other start) | same function as C | as C |

**Overall: no evidence for a bifurcation or bistability of the dynamics in the width-first limit.** All six failures and
the two-fixed-point seed are explained by (i) plain iteration with |F'| >= 0.7 or > 1 at a root, (ii) the round-1 tolerance,
(iii) P = 64 probe noise (|F_64 - F_512| has median 0.006, 95% 0.031, max 0.048 over the n = 256 grids: as large as the
0.036 gap in case E), and (iv) at n = 256, genuine extra roots of the per-realisation map in the L = 64 case.

What **is** a property of the dynamics, and stays at n = 1024: the per-realisation map is **non-monotone with narrow steep
features**, and its root depends on the batch sequence:
- Mechanism (all cases): at eta = 0.3 sign descent overshoots after about 3-5 steps: the batch loss goes up and the update
  reverses (cosine of consecutive sign steps goes from +0.4 to -0.5). The step at which this happens moves with c. F is
  steep exactly where that reversal lands on the last step T (column "cos(step T, step T-1)" crosses zero in the tables
  below). This is conjecture K3's cancellation (loss derivative changing sign), acting through the horizon.
- The root is not a property of (T, eta, L): same init (seed 2, case A), three batch sequences: roots 0.053, 0.012, 0.025.
  Across seeds at n = 1024: 0.028, 0.125, 0.038 (A); 0.021, 0.056 (B). Width does not average this out: at B = 128, T = 5
  the randomness is the batch sequence.
- The seed-averaged map is tamer: A n=256 (6 seeds) one root 0.055, max |slope| 1.1; A n=1024 (3 seeds) one root 0.056,
  max |slope| 0.46; E n=256 (5 seeds) one root 0.094, max |slope| 0.7; B n=1024 (2 seeds) one root 0.036. B n=256
  (5 seeds) still shows three roots (0.051, 0.070, 0.073), carried by seed 4's spike: not resolved with 5 seeds.

## (a, b) F tables for the failing cases

Roots = sign changes of F - rho_in on the grid; F' = finite difference across the bracketing step.

| case | n | seeds | grid step | seeds with >1 root or |F'| > 1 at a root (any probe) | max jump of F between grid neighbours, per seed (P = 512) |
|---|---|---|---|---|---|
| A (L=16, T=5) | 256 | 6 | 0.005 | 3 (seed 1: three roots on P=64 only; seed 2: F' = -3.3 on P=64, -0.3 on P=512; seed 3: F' = -1.0 on all) | 0.004, 0.006, 0.021, 0.029, 0.002, 0.021 |
| A | 1024 | 3 | 0.005 | 0 | 0.003, 0.007, 0.003 |
| A | 2048 | 1 | 0.010 | 0 (root 0.054, F' = +0.7) | 0.007 |
| B (L=64, T=5) | 256 | 5 | 0.008 | 3 (seeds 1, 3, 4; seeds 3, 4 on every probe) | 0.016, 0.037, 0.010, 0.057, 0.080 |
| B | 1024 | 2 | 0.008 | 0 | 0.009, 0.028 |
| E (L=32, T=20) | 256 | 5 | 0.010 | 1 (seed 1) | 0.005, 0.033, 0.004, 0.006, 0.019 |
| E | 1024 | 1 | 0.020 | 0 (root 0.089..0.098) | 0.024 (a jump of the same kind, now at rho_in 0.24..0.26, away from the diagonal) |

Reading: multiplicity and |F'| > 1 at the root were found only at n = 256 (7 of 16 seed-cases) and in none of the 7 seed-cases
at n >= 1024. Roughness falls by about 4x from n = 256 to 1024 in A; in B and E a jump of 0.02-0.03 survives at n = 1024.
**With 1-3 seeds at n >= 1024 this is a trend, not a proof.** Whether F is truly discontinuous at finite n or only very
steep (slope 10-20 at a 1e-3 step) is not decided; jumps of 0.004 remain at a 5e-4 step (A zoom).

**A: T=5, eta=0.3, L=16, seed 2, n=256 (round 1: cycle 0.041 <-> 0.069)**

| rho_in | F, P=64 probe | F, P=512 probe | F, last train batch | cos(step T, step T-1) | loss before last step |
|---|---|---|---|---|---|
| 0.0000 | 0.0105 | 0.0254 | 0.0259 | -0.51 | 0.44 |
| 0.0100 | 0.0186 | 0.0384 | 0.0377 | -0.39 | 0.38 |
| 0.0200 | 0.0499 | 0.0755 | 0.0712 | -0.17 | 0.24 |
| 0.0300 | 0.0604 | 0.0868 | 0.0818 | -0.09 | 0.21 |
| 0.0400 | 0.0687 | 0.0967 | 0.0914 | +0.02 | 0.19 |
| 0.0500 | 0.0649 | 0.0954 | 0.0910 | +0.12 | 0.19 |
| 0.0600 | 0.0458 | 0.0787 | 0.0800 | +0.25 | 0.19 |
| 0.0700 | 0.0419 | 0.0695 | 0.0770 | +0.30 | 0.19 |
| 0.0800 | 0.0531 | 0.0703 | 0.0833 | +0.32 | 0.19 |
| 0.0900 | 0.0552 | 0.0711 | 0.0847 | +0.33 | 0.20 |
| 0.1000 | 0.0592 | 0.0721 | 0.0868 | +0.34 | 0.20 |
| 0.1100 | 0.0577 | 0.0716 | 0.0860 | +0.35 | 0.21 |
| 0.1200 | 0.0571 | 0.0713 | 0.0856 | +0.36 | 0.21 |
| 0.1300 | 0.0554 | 0.0707 | 0.0846 | +0.37 | 0.22 |
| 0.1400 | 0.0535 | 0.0700 | 0.0835 | +0.38 | 0.22 |
| 0.1500 | 0.0543 | 0.0699 | 0.0837 | +0.38 | 0.23 |
| 0.1600 | 0.0523 | 0.0691 | 0.0824 | +0.39 | 0.23 |
| 0.1700 | 0.0511 | 0.0685 | 0.0815 | +0.40 | 0.23 |
| 0.1800 | 0.0504 | 0.0679 | 0.0809 | +0.40 | 0.24 |
| 0.1900 | 0.0498 | 0.0674 | 0.0804 | +0.41 | 0.24 |
| 0.2000 | 0.0484 | 0.0668 | 0.0794 | +0.42 | 0.24 |

**A zoom, same seed, step 5e-4 around the crossing (every 3rd row)**

| rho_in | F, P=64 probe | F, P=512 probe | F, last train batch | cos(step T, step T-1) | loss before last step |
|---|---|---|---|---|---|
| 0.0450 | 0.0681 | 0.0970 | 0.0919 | +0.06 | 0.19 |
| 0.0465 | 0.0676 | 0.0969 | 0.0918 | +0.07 | 0.19 |
| 0.0480 | 0.0668 | 0.0967 | 0.0919 | +0.10 | 0.19 |
| 0.0495 | 0.0649 | 0.0955 | 0.0911 | +0.12 | 0.18 |
| 0.0510 | 0.0643 | 0.0949 | 0.0907 | +0.12 | 0.19 |
| 0.0525 | 0.0576 | 0.0896 | 0.0869 | +0.18 | 0.18 |
| 0.0540 | 0.0504 | 0.0832 | 0.0827 | +0.22 | 0.18 |
| 0.0555 | 0.0473 | 0.0801 | 0.0808 | +0.24 | 0.18 |
| 0.0570 | 0.0503 | 0.0832 | 0.0827 | +0.22 | 0.18 |
| 0.0585 | 0.0444 | 0.0769 | 0.0789 | +0.25 | 0.18 |
| 0.0600 | 0.0458 | 0.0787 | 0.0800 | +0.25 | 0.19 |

**A: same seed label at n=1024 (a different realisation)**

| rho_in | F, P=64 probe | F, P=512 probe | F, last train batch | cos(step T, step T-1) | loss before last step |
|---|---|---|---|---|---|
| 0.0000 | 0.0393 | 0.0351 | 0.0439 | -0.60 | 0.34 |
| 0.0200 | 0.0355 | 0.0327 | 0.0422 | -0.56 | 0.35 |
| 0.0400 | 0.0382 | 0.0361 | 0.0466 | -0.50 | 0.34 |
| 0.0600 | 0.0464 | 0.0442 | 0.0561 | -0.41 | 0.31 |
| 0.0800 | 0.0577 | 0.0544 | 0.0680 | -0.31 | 0.28 |
| 0.1000 | 0.0694 | 0.0650 | 0.0799 | -0.20 | 0.26 |
| 0.1200 | 0.0782 | 0.0733 | 0.0891 | -0.10 | 0.24 |
| 0.1400 | 0.0832 | 0.0787 | 0.0955 | +0.01 | 0.23 |
| 0.1600 | 0.0833 | 0.0805 | 0.0980 | +0.10 | 0.23 |
| 0.1800 | 0.0796 | 0.0798 | 0.0979 | +0.19 | 0.24 |
| 0.2000 | 0.0740 | 0.0780 | 0.0962 | +0.26 | 0.24 |

**A: same seed label at n=2048**

| rho_in | F, P=64 probe | F, P=512 probe | F, last train batch | cos(step T, step T-1) | loss before last step |
|---|---|---|---|---|---|
| 0.0000 | 0.0340 | 0.0322 | 0.0412 | -0.57 | 0.42 |
| 0.0200 | 0.0366 | 0.0355 | 0.0453 | -0.52 | 0.39 |
| 0.0400 | 0.0451 | 0.0435 | 0.0549 | -0.44 | 0.35 |
| 0.0600 | 0.0585 | 0.0554 | 0.0687 | -0.33 | 0.30 |
| 0.0800 | 0.0720 | 0.0672 | 0.0821 | -0.22 | 0.26 |
| 0.1000 | 0.0837 | 0.0777 | 0.0937 | -0.12 | 0.24 |
| 0.1200 | 0.0911 | 0.0847 | 0.1016 | -0.01 | 0.22 |
| 0.1400 | 0.0930 | 0.0878 | 0.1054 | +0.09 | 0.22 |
| 0.1600 | 0.0896 | 0.0871 | 0.1055 | +0.18 | 0.22 |
| 0.1800 | 0.0830 | 0.0845 | 0.1033 | +0.26 | 0.23 |
| 0.2000 | 0.0760 | 0.0818 | 0.1005 | +0.32 | 0.23 |

**E: T=20, eta=0.3, L=32, seed 1, n=256 (round 1: two converged starts, 0.088 and 0.124)**

| rho_in | F, P=64 probe | F, P=512 probe | F, last train batch | cos(step T, step T-1) | loss before last step |
|---|---|---|---|---|---|
| 0.0000 | 0.0541 | 0.0605 | 0.0651 | -0.54 | 0.24 |
| 0.0200 | 0.0598 | 0.0661 | 0.0721 | -0.53 | 0.23 |
| 0.0400 | 0.0676 | 0.0756 | 0.0821 | -0.54 | 0.18 |
| 0.0600 | 0.0817 | 0.0906 | 0.0975 | -0.53 | 0.16 |
| 0.0800 | 0.0840 | 0.0906 | 0.0977 | -0.54 | 0.17 |
| 0.1000 | 0.0996 | 0.1068 | 0.1149 | -0.56 | 0.19 |
| 0.1200 | 0.1270 | 0.0985 | 0.1022 | -0.55 | 0.15 |
| 0.1400 | 0.1212 | 0.0957 | 0.0996 | -0.55 | 0.18 |
| 0.1600 | 0.1253 | 0.0993 | 0.1032 | -0.55 | 0.18 |
| 0.1800 | 0.1289 | 0.1018 | 0.1058 | -0.55 | 0.17 |
| 0.2000 | 0.1332 | 0.1050 | 0.1091 | -0.56 | 0.16 |
| 0.2200 | 0.1380 | 0.1088 | 0.1128 | -0.56 | 0.15 |
| 0.2400 | 0.1434 | 0.1131 | 0.1174 | -0.56 | 0.15 |
| 0.2600 | 0.1483 | 0.1171 | 0.1215 | -0.57 | 0.14 |
| 0.2800 | 0.1526 | 0.1206 | 0.1251 | -0.57 | 0.14 |
| 0.3000 | 0.1576 | 0.1249 | 0.1295 | -0.57 | 0.13 |

**E zoom, same seed, step 1e-3**

| rho_in | F, P=64 probe | F, P=512 probe | F, last train batch | cos(step T, step T-1) | loss before last step |
|---|---|---|---|---|---|
| 0.1080 | 0.1150 | 0.1277 | 0.1358 | -0.54 | 0.14 |
| 0.1090 | 0.1178 | 0.1308 | 0.1389 | -0.55 | 0.13 |
| 0.1100 | 0.1187 | 0.1315 | 0.1397 | -0.55 | 0.13 |
| 0.1110 | 0.1202 | 0.1328 | 0.1411 | -0.55 | 0.13 |
| 0.1120 | 0.1103 | 0.1189 | 0.1267 | -0.55 | 0.18 |
| 0.1130 | 0.1288 | 0.1023 | 0.1059 | -0.54 | 0.18 |
| 0.1140 | 0.1390 | 0.1095 | 0.1125 | -0.56 | 0.12 |
| 0.1150 | 0.1390 | 0.1091 | 0.1123 | -0.56 | 0.12 |
| 0.1160 | 0.1390 | 0.1091 | 0.1122 | -0.56 | 0.12 |

**E: seed 1 at n=1024**

| rho_in | F, P=64 probe | F, P=512 probe | F, last train batch | cos(step T, step T-1) | loss before last step |
|---|---|---|---|---|---|
| 0.0000 | 0.0641 | 0.0719 | 0.0788 | -0.53 | 0.29 |
| 0.0200 | 0.0650 | 0.0754 | 0.0832 | -0.50 | 0.19 |
| 0.0400 | 0.0803 | 0.0922 | 0.1005 | -0.50 | 0.14 |
| 0.0600 | 0.0885 | 0.1000 | 0.1087 | -0.50 | 0.13 |
| 0.0800 | 0.0889 | 0.0988 | 0.1078 | -0.51 | 0.13 |
| 0.1000 | 0.0896 | 0.0979 | 0.1071 | -0.51 | 0.14 |
| 0.1200 | 0.0961 | 0.1033 | 0.1127 | -0.52 | 0.16 |
| 0.1400 | 0.1050 | 0.1121 | 0.1221 | -0.52 | 0.16 |
| 0.1600 | 0.1113 | 0.1194 | 0.1300 | -0.51 | 0.16 |
| 0.1800 | 0.1135 | 0.1236 | 0.1344 | -0.51 | 0.14 |
| 0.2000 | 0.1220 | 0.1343 | 0.1454 | -0.50 | 0.12 |
| 0.2200 | 0.1370 | 0.1500 | 0.1612 | -0.50 | 0.11 |
| 0.2400 | 0.1450 | 0.1515 | 0.1624 | -0.50 | 0.15 |
| 0.2600 | 0.1689 | 0.1365 | 0.1404 | -0.55 | 0.11 |
| 0.2800 | 0.1726 | 0.1392 | 0.1428 | -0.55 | 0.10 |
| 0.3000 | 0.1737 | 0.1401 | 0.1437 | -0.55 | 0.10 |

**B: T=5, eta=0.3, L=64, seed 1, n=256 (round 1: 0.094 <-> 0.097)**

| rho_in | F, P=64 probe | F, P=512 probe | F, last train batch | cos(step T, step T-1) | loss before last step |
|---|---|---|---|---|---|
| 0.0000 | 0.0361 | 0.0311 | 0.0310 | -0.38 | 0.67 |
| 0.0160 | 0.0354 | 0.0294 | 0.0300 | -0.49 | 0.59 |
| 0.0320 | 0.0645 | 0.0502 | 0.0518 | -0.40 | 0.47 |
| 0.0480 | 0.1038 | 0.0837 | 0.0874 | -0.24 | 0.25 |
| 0.0640 | 0.1322 | 0.1091 | 0.1133 | -0.11 | 0.15 |
| 0.0800 | 0.1020 | 0.0832 | 0.0910 | +0.17 | 0.13 |
| 0.0960 | 0.0935 | 0.0929 | 0.1013 | +0.24 | 0.14 |
| 0.1120 | 0.1030 | 0.1110 | 0.1177 | +0.25 | 0.15 |
| 0.1280 | 0.1052 | 0.1133 | 0.1193 | +0.27 | 0.16 |
| 0.1440 | 0.1066 | 0.1152 | 0.1204 | +0.27 | 0.17 |
| 0.1600 | 0.1043 | 0.1119 | 0.1171 | +0.29 | 0.18 |
| 0.1760 | 0.1027 | 0.1099 | 0.1148 | +0.29 | 0.19 |
| 0.1920 | 0.1007 | 0.1073 | 0.1121 | +0.30 | 0.19 |

**B: seed 4, n=256, zoom step 1e-3 (every 2nd row): the sharpest feature found**

| rho_in | F, P=64 probe | F, P=512 probe | F, last train batch | cos(step T, step T-1) | loss before last step |
|---|---|---|---|---|---|
| 0.0600 | 0.0355 | 0.0347 | 0.0356 | -0.54 | 0.50 |
| 0.0620 | 0.0392 | 0.0381 | 0.0390 | -0.52 | 0.50 |
| 0.0640 | 0.0458 | 0.0443 | 0.0452 | -0.49 | 0.48 |
| 0.0660 | 0.0581 | 0.0558 | 0.0565 | -0.42 | 0.43 |
| 0.0680 | 0.0838 | 0.0801 | 0.0798 | -0.30 | 0.33 |
| 0.0700 | 0.1173 | 0.1127 | 0.1108 | -0.14 | 0.22 |
| 0.0720 | 0.1283 | 0.1239 | 0.1241 | +0.05 | 0.16 |
| 0.0740 | 0.1121 | 0.1177 | 0.1292 | -0.01 | 0.16 |
| 0.0760 | 0.0958 | 0.1001 | 0.1137 | -0.13 | 0.22 |
| 0.0780 | 0.0782 | 0.0809 | 0.0939 | -0.23 | 0.27 |
| 0.0800 | 0.0666 | 0.0679 | 0.0797 | -0.30 | 0.32 |
| 0.0820 | 0.0605 | 0.0612 | 0.0724 | -0.33 | 0.34 |
| 0.0840 | 0.0560 | 0.0563 | 0.0667 | -0.36 | 0.36 |

**B: seed 1 at n=1024**

| rho_in | F, P=64 probe | F, P=512 probe | F, last train batch | cos(step T, step T-1) | loss before last step |
|---|---|---|---|---|---|
| 0.0000 | 0.0529 | 0.0623 | 0.0678 | -0.11 | 0.16 |
| 0.0160 | 0.0793 | 0.0666 | 0.0697 | -0.56 | 0.24 |
| 0.0320 | 0.0520 | 0.0418 | 0.0444 | -0.57 | 0.43 |
| 0.0480 | 0.0516 | 0.0426 | 0.0451 | -0.55 | 0.45 |
| 0.0640 | 0.0618 | 0.0502 | 0.0536 | -0.49 | 0.39 |
| 0.0800 | 0.0749 | 0.0593 | 0.0638 | -0.41 | 0.31 |
| 0.0960 | 0.0862 | 0.0671 | 0.0725 | -0.35 | 0.25 |
| 0.1120 | 0.0961 | 0.0743 | 0.0803 | -0.28 | 0.21 |
| 0.1280 | 0.1038 | 0.0801 | 0.0865 | -0.22 | 0.19 |
| 0.1440 | 0.1120 | 0.0866 | 0.0932 | -0.15 | 0.17 |
| 0.1600 | 0.1181 | 0.0915 | 0.0981 | -0.08 | 0.16 |
| 0.1760 | 0.1230 | 0.0954 | 0.1021 | -0.01 | 0.16 |
| 0.1920 | 0.1264 | 0.0981 | 0.1049 | +0.05 | 0.15 |

**C: T=5, eta=0.3, L=256, seed 1, n=256 (round 1: slow oscillating convergence)**

| rho_in | F, P=64 probe | F, P=512 probe | F, last train batch | cos(step T, step T-1) | loss before last step |
|---|---|---|---|---|---|
| 0.0000 | 0.0939 | 0.0929 | 0.0932 | -0.23 | 0.86 |
| 0.0200 | 0.0549 | 0.0485 | 0.0518 | -0.52 | 0.27 |
| 0.0400 | 0.0697 | 0.0599 | 0.0629 | -0.51 | 0.20 |
| 0.0600 | 0.0640 | 0.0531 | 0.0573 | -0.53 | 0.23 |
| 0.0800 | 0.0521 | 0.0422 | 0.0464 | -0.49 | 0.29 |
| 0.1000 | 0.0551 | 0.0446 | 0.0487 | -0.47 | 0.31 |
| 0.1200 | 0.0730 | 0.0584 | 0.0637 | -0.38 | 0.27 |
| 0.1400 | 0.1017 | 0.0812 | 0.0879 | -0.23 | 0.20 |
| 0.1600 | 0.1253 | 0.1002 | 0.1065 | -0.06 | 0.17 |
| 0.1800 | 0.1294 | 0.1025 | 0.1087 | +0.13 | 0.16 |
| 0.2000 | 0.1147 | 0.0955 | 0.1043 | +0.30 | 0.17 |

**D: T=5, eta=1.0, L=256, seed 0, n=256 (round 1: slow oscillating convergence)**

| rho_in | F, P=64 probe | F, P=512 probe | F, last train batch | cos(step T, step T-1) | loss before last step |
|---|---|---|---|---|---|
| 0.0000 | 0.4664 | 0.4663 | 0.4681 | -0.23 | 0.52 |
| 0.0750 | 0.4524 | 0.4541 | 0.4722 | -0.09 | 0.20 |
| 0.1500 | 0.2451 | 0.2449 | 0.2496 | -0.35 | 0.53 |
| 0.2250 | 0.1793 | 0.1842 | 0.1747 | -0.37 | 0.45 |
| 0.3000 | 0.1948 | 0.2022 | 0.1864 | -0.39 | 0.38 |
| 0.3750 | 0.2237 | 0.2330 | 0.2134 | -0.40 | 0.34 |
| 0.4500 | 0.2533 | 0.2641 | 0.2417 | -0.43 | 0.31 |
| 0.5250 | 0.2859 | 0.2976 | 0.2732 | -0.45 | 0.29 |
| 0.6000 | 0.3141 | 0.3260 | 0.3006 | -0.46 | 0.27 |


## (c) Bisection and damped iteration (n = 256, real evaluations of F, P = 64 probe)

Bisection on F(rho) - rho over [0, 1], 14 halvings (bracket 6e-5); damped iteration rho <- (rho + F(rho))/2, 16 steps from 0.

| case | seed | bisection root | residual F - rho at the last midpoint | damped iteration, last values |
|---|---|---|---|---|
| A | 0 | 0.0317 | +1e-5 | 0.0317 (converged) |
| A | 1 | 0.0576 | +6e-5 | 0.0508, 0.0513, 0.0517 (still creeping: F' near 1 between its three P=64 roots) |
| A | 2 (failing) | 0.0530 | **+1.6e-3** | 0.0518, 0.0556, 0.0505 (still cycling: slope < -3 or a jump at the root) |
| A | 3 | 0.0653 | +6e-5 | 0.0652 (converged) |
| A | 4 | 0.0340 | -4e-5 | 0.0340 (converged) |
| E | 0 | 0.0817 | -8e-5 | 0.0812, 0.0814, 0.0815 |
| E | 1 (failing) | 0.1243 | -2.6e-4 | 0.0893, 0.0903, 0.0914 (creeping along the diagonal; bisection lands on the last of the three P=64 roots) |
| E | 2, 3, 4 | 0.0580, 0.1025, 0.0904 | <= 8e-5 | converged to the same values |
| B | 0 | 0.0393 | +7e-5 | 0.0393 (converged) |
| B | 1 (failing) | 0.0945 | +4.2e-4 | 0.0943, 0.0953, 0.0943, 0.0950 (2e-3 wobble) |

Bisection always returns a sign change; it returns **a** root, not a certificate of uniqueness (uniqueness is read from the
grids above). Where the residual does not go to zero (A seed 2, B seed 1, E seed 1) F is steeper than ~10 or jumps at the
root: a tolerance below ~2e-3 is not meaningful for a single realisation at n = 256. Bisection for B seeds 2-4 and for
C, D was cut.

## (d) Probe and batch size

- Probe: P = 64 against P = 512 against the last train batch changes the root by up to 0.03 and changes the **number** of
  roots (A seed 1: 3 -> 1; E seed 1: 3 -> 1; B seed 1: 1 -> 3). The large features (A seed 2's fall, B seed 4's spike,
  E's jump) are present on all three. Round 1's P = 64 in the loops was too small for a 1e-3 tolerance.
- B = 1024 instead of 128 (n = 256, same seeds, a different batch stream): A seed 2: one root 0.127..0.134, F' = -0.3..-0.7,
  max jump 0.017..0.022; E seed 1: one root 0.074..0.088, F' = +0.5. The steep feature does not disappear with B = 1024
  (one seed each), the cycle and the triple root do.

## (e) T = 1: the limit recursion has one fixed point

`limscan.py` scans `mlp.recursion` (B = 1, probe = train, frozen readout; not the convention of the runs above, so F
itself is not compared) over c in [1e-3, 1e2] (41 log-spaced points), (s1, s2) in {(sqrt2, 1), (1.2, 1.3)},
(e1, e2) in {(.05,.05), (.1,.1), (.3,.3), (.5,.7), (1,1), (3,3), (10,10), (3,.1), (.1,3), (0,1)}, L in {4, 16, 64}: 60 configurations.
- `dlnM/dlnc = 2 + dlnJ/dlnc` is positive everywhere: **minimum +1.59** (e = (10,10), L = 16); `dlnJ/dlnc` lies in
  [-0.41, +0.06]. So `c^2 J_L(c)` is strictly increasing on the whole grid: a unique law-E fixed point for every c_hat,
  and plain iteration contracts with |F'| <= 0.21.
- rho_1(c) itself is non-monotone at small lr (one or two turns for e <= 0.3), monotone decreasing for larger lr; this is
  harmless because J moves by far less than c^2.
- Not a proof: a grid, three depths, T = 1 only. Nothing here speaks for T >= 2, where the overshoot mechanism lives.

## What would change the Q1 verdict

- >= 10 seeds at n = 1024..4096 with the n = 256 grid step in which the fraction of seeds with several roots does **not**
  fall (now: 7/16 at n = 256, 0/7 at n >= 1024).
- A map averaged over batch sequences (fixed init, n >= 1024) with several roots, or with a slope beyond +-1 at its root.
- A deterministic T >= 2 width-limit map (fixed batches) with `dlnJ/dlnc` outside (-2, 2): no such computation exists yet.

# QUESTION 2 (refocused): the rho = 0 end at T > 1, and run-measurable premises

## Headline numbers

1. **rho = 0 end (c = L^-1/2, eta depth-free): the makeup grows with depth in every regime tried at eta >= 0.3** (8 base
   regimes and 5 adversarial ones, T = 2, 5, 20), and is depth-free at init (0.99-1.02). Slopes dln s/dln L over L = 8..64:
   0.12-0.24 at T = 2, 0.22-0.39 at T = 5, 0.17-0.64 at T = 20; stream norm^2 at L = 64 is 2.7x-54x the input's (2.0x at init).
   Random balanced labels grow **faster** (slope 0.64 ± 0.05, x40 at T = 20), not slower.
2. **The only regime without visible growth is a small relative step**: eta = 0.03 gives slope -0.02 ± 0.01 at T = 5 and
   +0.07 ± 0.02 at T = 20 (s = 0.96 -> 1.10 over L = 4..64). Growth is deferred beyond the depths run, not shown absent.
3. **Smallest pooled coherence at c = 1/L** (the regime that comes closest to breaking the premise): eta = 0.03, T = 5:
   rho = -0.0005 ± 0.0004 at L = 32, inside the null (random-sign null: -0.0001 ± 0.0008, 8 seeds); T = 20: 0.0029 ± 0.0010.
   It is small because the trained share f is small (0.001, 0.010), **not** because the trained parts decohere: their Gram
   ratio kappa stays 0.68. No regime in the class drove kappa below 0.28 (eta = 10, T = 20: 0.28 ± 0.21; Adam eta = 3,
   T = 20: 0.29 ± 0.09; c0 = 4, T = 20: 0.37 ± 0.04). Balanced random labels: kappa 0.64 ± 0.03, rho 0.046 ± 0.007 at T = 20.
4. **Net/gross travel does not predict coherence.** Sign at T = 20 has efficiency 0.20-0.23 with random labels or large lr,
   which is the random-walk value 20^-1/2 = 0.224, and the random-sign null has the same efficiency with kappa = 0.000;
   yet these runs have kappa 0.64-0.82 and J/L up to 0.45. The coherent part of a sign step is a vanishing fraction of its
   Frobenius norm. K3's efficiency floor is not the right premise.
5. **J_w with w = read gradient does not track J** (median J_w/J = 0.04 at L = 64, correlation of logs 0.37). With w = the
   direction of the trained stream displacement h_{L+1}(T) - h_{L+1}(0) it does (median 0.77 at L = 64, 0.88-1.00 at T = 20,
   correlation 0.88), but that bound is close to a restatement: J_moved ~ J - 1.
6. **Cross term**: at c = 1/L the init/trained cross term decays like 1/L relative to the trained term (-0.44 -> -0.08 at
   T = 2, -0.32 -> -0.04 at T = 5, L = 8 -> 64). At c = L^-1/2 with **depth-free** eta it also decays (to -0.01 ± 0.14,
   +0.05 ± 0.05). It stays (-0.88 ± 0.28, -0.26 ± 0.17) only at round 1's point c = eta = L^-1/2.

## (i) The rho = 0 end at finite T

makeup s = ||h_{L+1} - h_1|| / ||h_1|| on the probe. L* = depth where the seed-mean s is twice its L = 4 value at the same T
(log-log interpolation; "extrap" = from the last two depths, L = 128 was not run; unreliable when the L = 4 value is
already inflated, as for eta = 3).
#### Table 2.1: rho = 0 end: c = L^-1/2, eta = 0.3 depth-free, n = 512, 3 seeds (T = 0 row = init)

| run | T | makeup s at L=4 | 8 | 16 | 32 | 64 | dln s/dln L (L>=8) | ||h_L+1||^2/||h_1||^2 at L=4, 64 | L* (makeup x2 vs L=4) | loss(probe) L=4, 64 | eff at 64 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sign lin B=128 | 0 | 1.02 ± 0.02 | 1.01 ± 0.01 | 1.00 ± 0.01 | 0.99 ± 0.02 | 0.99 ± 0.01 | -0.01 ± 0.00 | 2.03 ± 0.04, 1.98 ± 0.02 | >64 (no growth at 32->64) | 0.42 ± 0.10, 0.42 ± 0.09 | - |
| sign lin B=128 | 2 | 1.00 ± 0.03 | 1.00 ± 0.01 | 1.03 ± 0.03 | 1.19 ± 0.11 | 1.57 ± 0.19 | 0.21 ± 0.06 | 1.97 ± 0.06, 3.42 ± 0.56 | >64 (extrap 115) | 0.33 ± 0.07, 0.38 ± 0.18 | - |
| sign lin B=128 | 5 | 1.08 ± 0.06 | 1.34 ± 0.17 | 1.33 ± 0.09 | 1.60 ± 0.20 | 2.34 ± 0.63 | 0.26 ± 0.07 | 2.07 ± 0.13, 6.82 ± 3.02 | 55 | 0.16 ± 0.06, 0.41 ± 0.10 | - |
| sign lin B=128 | 20 | 1.36 ± 0.12 | 1.36 ± 0.11 | 1.51 ± 0.27 | 1.80 ± 0.12 | 2.38 ± 0.40 | 0.27 ± 0.03 | 2.69 ± 0.32, 6.98 ± 1.99 | >64 (extrap 88) | 0.09 ± 0.03, 0.19 ± 0.03 | 0.20 ± 0.00 |
| sign lin B=1 | 2 | 1.02 ± 0.02 | 1.02 ± 0.01 | 1.05 ± 0.02 | 1.11 ± 0.04 | 1.31 ± 0.05 | 0.12 ± 0.01 | 2.05 ± 0.05, 2.74 ± 0.11 | >64 (extrap 408) | 0.41 ± 0.09, 0.40 ± 0.06 | - |
| sign lin B=1 | 5 | 1.08 ± 0.05 | 1.07 ± 0.00 | 1.18 ± 0.03 | 1.38 ± 0.01 | 1.89 ± 0.03 | 0.27 ± 0.01 | 2.17 ± 0.12, 4.61 ± 0.14 | >64 (extrap 86) | 0.43 ± 0.08, 0.48 ± 0.05 | - |
| sign lin B=1 | 20 | 1.32 ± 0.19 | 1.39 ± 0.16 | 1.72 ± 0.22 | 2.68 ± 0.17 | 4.10 ± 0.89 | 0.53 ± 0.14 | 2.75 ± 0.53, 18.39 ± 7.41 | 32 | 0.51 ± 0.12, 0.57 ± 0.23 | 0.21 ± 0.01 |
| sign he2 B=128 | 2 | 1.03 ± 0.02 | 1.04 ± 0.01 | 1.10 ± 0.05 | 1.24 ± 0.08 | 1.56 ± 0.04 | 0.19 ± 0.01 | 2.06 ± 0.04, 3.49 ± 0.11 | >64 (extrap 150) | 0.41 ± 0.16, 0.50 ± 0.15 | - |
| sign he2 B=128 | 5 | 1.05 ± 0.02 | 1.08 ± 0.03 | 1.23 ± 0.08 | 1.49 ± 0.05 | 2.15 ± 0.21 | 0.32 ± 0.06 | 2.10 ± 0.04, 5.83 ± 0.87 | 61 | 0.41 ± 0.15, 0.41 ± 0.18 | - |
| sign he2 B=128 | 20 | 1.12 ± 0.03 | 1.22 ± 0.09 | 1.42 ± 0.12 | 1.73 ± 0.09 | 2.96 ± 0.08 | 0.41 ± 0.03 | 2.12 ± 0.08, 10.06 ± 0.55 | 45 | 0.23 ± 0.09, 0.35 ± 0.08 | 0.21 ± 0.01 |
| sign he2 B=1 | 2 | 1.07 ± 0.03 | 1.10 ± 0.06 | 1.21 ± 0.10 | 1.35 ± 0.17 | 1.63 ± 0.24 | 0.18 ± 0.05 | 2.14 ± 0.05, 3.67 ± 0.73 | >64 (extrap 179) | 0.41 ± 0.19, 0.49 ± 0.16 | - |
| sign he2 B=1 | 5 | 1.14 ± 0.06 | 1.23 ± 0.12 | 1.34 ± 0.13 | 1.54 ± 0.30 | 1.98 ± 0.39 | 0.22 ± 0.12 | 2.29 ± 0.12, 4.98 ± 1.59 | >64 (extrap 96) | 0.42 ± 0.19, 0.50 ± 0.23 | - |
| sign he2 B=1 | 20 | 1.36 ± 0.29 | 1.54 ± 0.31 | 2.22 ± 0.30 | 3.23 ± 0.25 | 4.81 ± 0.91 | 0.55 ± 0.11 | 2.90 ± 0.81, 24.75 ± 8.21 | 23 | 0.43 ± 0.17, 0.43 ± 0.20 | 0.22 ± 0.01 |
| adam lin B=128 | 2 | 1.01 ± 0.03 | 1.03 ± 0.01 | 1.06 ± 0.04 | 1.12 ± 0.05 | 1.34 ± 0.07 | 0.12 ± 0.03 | 2.01 ± 0.07, 2.76 ± 0.18 | >64 (extrap 316) | 0.33 ± 0.08, 0.26 ± 0.07 | - |
| adam lin B=128 | 5 | 1.07 ± 0.06 | 1.26 ± 0.06 | 1.55 ± 0.10 | 1.87 ± 0.18 | 2.06 ± 0.34 | 0.24 ± 0.05 | 2.07 ± 0.12, 5.26 ± 1.50 | >64 (extrap 81) | 0.18 ± 0.05, 0.16 ± 0.01 | - |
| adam lin B=128 | 20 | 1.99 ± 0.09 | 2.15 ± 0.05 | 2.45 ± 0.14 | 2.79 ± 0.40 | 3.07 ± 0.51 | 0.17 ± 0.08 | 4.76 ± 0.34, 10.52 ± 3.26 | >64 (extrap 442) | 0.06 ± 0.02, 0.06 ± 0.03 | 0.69 ± 0.01 |
| adam lin B=1 | 2 | 1.05 ± 0.02 | 1.05 ± 0.02 | 1.09 ± 0.04 | 1.18 ± 0.05 | 1.37 ± 0.08 | 0.13 ± 0.02 | 2.09 ± 0.05, 2.89 ± 0.21 | >64 (extrap 454) | 0.44 ± 0.09, 0.43 ± 0.11 | - |
| adam lin B=1 | 5 | 1.08 ± 0.05 | 1.14 ± 0.06 | 1.32 ± 0.15 | 1.57 ± 0.23 | 2.26 ± 0.20 | 0.32 ± 0.02 | 2.16 ± 0.12, 6.14 ± 0.88 | 59 | 0.41 ± 0.07, 0.43 ± 0.08 | - |
| adam lin B=1 | 20 | 1.35 ± 0.25 | 1.55 ± 0.20 | 2.10 ± 0.22 | 3.23 ± 0.04 | 4.94 ± 0.85 | 0.56 ± 0.08 | 2.84 ± 0.71, 25.99 ± 7.97 | 24 | 0.38 ± 0.14, 0.47 ± 0.23 | 0.71 ± 0.06 |
| adam he2 B=128 | 2 | 1.04 ± 0.01 | 1.06 ± 0.03 | 1.11 ± 0.05 | 1.22 ± 0.09 | 1.46 ± 0.11 | 0.15 ± 0.03 | 2.09 ± 0.03, 3.17 ± 0.30 | >64 (extrap 260) | 0.41 ± 0.18, 0.42 ± 0.17 | - |
| adam he2 B=128 | 5 | 1.10 ± 0.03 | 1.17 ± 0.04 | 1.36 ± 0.07 | 1.71 ± 0.12 | 2.44 ± 0.22 | 0.35 ± 0.04 | 2.20 ± 0.08, 7.12 ± 1.06 | 52 | 0.41 ± 0.15, 0.42 ± 0.14 | - |
| adam he2 B=128 | 20 | 1.25 ± 0.12 | 1.49 ± 0.11 | 2.08 ± 0.08 | 2.72 ± 0.63 | 3.96 ± 1.05 | 0.45 ± 0.17 | 2.55 ± 0.29, 17.82 ± 8.65 | 26 | 0.27 ± 0.10, 0.27 ± 0.10 | 0.67 ± 0.03 |
| adam he2 B=1 | 2 | 1.08 ± 0.03 | 1.11 ± 0.06 | 1.23 ± 0.10 | 1.39 ± 0.19 | 1.69 ± 0.26 | 0.19 ± 0.06 | 2.16 ± 0.05, 3.89 ± 0.83 | >64 (extrap 154) | 0.42 ± 0.19, 0.50 ± 0.17 | - |
| adam he2 B=1 | 5 | 1.25 ± 0.12 | 1.41 ± 0.22 | 1.68 ± 0.23 | 1.87 ± 0.36 | 2.59 ± 0.06 | 0.28 ± 0.07 | 2.57 ± 0.27, 7.69 ± 0.27 | 60 | 0.45 ± 0.18, 0.47 ± 0.23 | - |
| adam he2 B=1 | 20 | 1.49 ± 0.03 | 1.98 ± 0.17 | 3.13 ± 0.36 | 4.62 ± 0.62 | 6.88 ± 0.33 | 0.59 ± 0.02 | 3.21 ± 0.09, 48.36 ± 4.59 | 15 | 0.43 ± 0.20, 0.41 ± 0.18 | 0.73 ± 0.01 |

#### Table 2.2: counterexample attempts at the rho = 0 end (sign unless stated, B = 128 unless stated)

| run | T | makeup s at L=4 | 8 | 16 | 32 | 64 | dln s/dln L (L>=8) | ||h_L+1||^2/||h_1||^2 at L=4, 64 | L* (makeup x2 vs L=4) | loss(probe) L=4, 64 | eff at 64 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rand | 0 | 1.02 ± 0.02 | 1.01 ± 0.01 | 1.00 ± 0.01 | 0.99 ± 0.02 | 0.99 ± 0.01 | -0.01 ± 0.00 | 2.03 ± 0.04, 1.98 ± 0.02 | >64 (no growth at 32->64) | 0.51 ± 0.01, 0.50 ± 0.01 | - |
| rand | 2 | 1.04 ± 0.03 | 1.05 ± 0.02 | 1.11 ± 0.04 | 1.23 ± 0.02 | 1.53 ± 0.10 | 0.18 ± 0.04 | 2.08 ± 0.06, 3.41 ± 0.35 | >64 (extrap 176) | 0.50 ± 0.01, 0.51 ± 0.02 | - |
| rand | 5 | 1.07 ± 0.02 | 1.13 ± 0.02 | 1.31 ± 0.06 | 1.69 ± 0.12 | 2.49 ± 0.11 | 0.38 ± 0.02 | 2.15 ± 0.05, 7.35 ± 0.55 | 49 | 0.50 ± 0.01, 0.52 ± 0.03 | - |
| rand | 20 | 1.29 ± 0.07 | 1.63 ± 0.13 | 2.66 ± 0.31 | 4.07 ± 0.74 | 6.20 ± 0.88 | 0.64 ± 0.05 | 2.72 ± 0.19, 40.09 ± 10.36 | 15 | 0.51 ± 0.02, 0.52 ± 0.02 | 0.23 ± 0.00 |
| rand B=1 | 2 | 1.07 ± 0.06 | 1.10 ± 0.06 | 1.20 ± 0.13 | 1.36 ± 0.25 | 1.62 ± 0.32 | 0.18 ± 0.08 | 2.14 ± 0.12, 3.69 ± 0.98 | >64 (extrap 190) | 0.55 ± 0.04, 0.71 ± 0.15 | - |
| rand B=1 | 5 | 1.15 ± 0.09 | 1.23 ± 0.13 | 1.45 ± 0.23 | 1.84 ± 0.44 | 2.41 ± 0.61 | 0.32 ± 0.09 | 2.32 ± 0.22, 7.02 ± 2.77 | 57 | 0.58 ± 0.05, 0.74 ± 0.14 | - |
| rand B=1 | 20 | 1.44 ± 0.13 | 1.79 ± 0.16 | 2.48 ± 0.42 | 3.20 ± 0.20 | 4.32 ± 0.42 | 0.42 ± 0.05 | 3.07 ± 0.38, 19.79 ± 3.58 | 24 | 0.63 ± 0.06, 0.82 ± 0.26 | 0.23 ± 0.01 |
| rand adam | 2 | 1.06 ± 0.01 | 1.08 ± 0.02 | 1.14 ± 0.03 | 1.29 ± 0.07 | 1.56 ± 0.28 | 0.17 ± 0.07 | 2.12 ± 0.03, 3.53 ± 0.93 | >64 (extrap 196) | 0.53 ± 0.03, 0.55 ± 0.05 | - |
| rand adam | 5 | 1.10 ± 0.03 | 1.21 ± 0.03 | 1.46 ± 0.01 | 1.96 ± 0.09 | 2.73 ± 0.38 | 0.39 ± 0.06 | 2.23 ± 0.06, 8.67 ± 2.17 | 41 | 0.51 ± 0.02, 0.50 ± 0.02 | - |
| rand adam | 20 | 1.45 ± 0.11 | 1.98 ± 0.18 | 3.07 ± 0.25 | 4.77 ± 0.22 | 7.20 ± 1.02 | 0.62 ± 0.11 | 3.17 ± 0.30, 53.73 ± 15.21 | 15 | 0.50 ± 0.01, 0.50 ± 0.00 | 0.80 ± 0.02 |
| eta=3 | 2 | 5.55 ± 0.11 | 10.19 ± 0.86 | 13.21 ± 2.19 | 18.87 ± 0.91 | 28.12 ± 0.92 | 0.49 ± 0.05 | 31.73 ± 1.18, 791.97 ± 51.71 | 10 | 0.59 ± 0.31, 0.82 ± 0.08 | - |
| eta=3 | 5 | 9.21 ± 1.89 | 18.99 ± 5.16 | 40.43 ± 5.76 | 60.65 ± 3.65 | 84.66 ± 14.18 | 0.71 ± 0.07 | 88.46 ± 36.31, 7300.91 ± 2288.79 | 8 | 0.52 ± 0.25, 0.41 ± 0.10 | - |
| eta=3 | 20 | 15.43 ± 2.93 | 33.48 ± 12.86 | 47.82 ± 23.43 | 49.60 ± 3.39 | 71.11 ± 31.94 | 0.33 ± 0.32 | 244.77 ± 93.73, 5738.00 ± 5069.73 | 7 | 0.21 ± 0.02, 0.21 ± 0.06 | 0.18 ± 0.01 |
| eta_out=1 | 2 | 0.98 ± 0.02 | 0.99 ± 0.01 | 1.08 ± 0.05 | 1.32 ± 0.13 | 1.63 ± 0.24 | 0.24 ± 0.06 | 1.94 ± 0.06, 3.66 ± 0.73 | >64 (extrap 116) | 0.19 ± 0.03, 0.97 ± 0.62 | - |
| eta_out=1 | 5 | 0.99 ± 0.02 | 1.07 ± 0.03 | 1.18 ± 0.12 | 1.32 ± 0.09 | 2.06 ± 0.58 | 0.29 ± 0.09 | 1.96 ± 0.04, 5.68 ± 2.56 | 60 | 0.18 ± 0.10, 0.54 ± 0.14 | - |
| eta_out=1 | 20 | 0.95 ± 0.06 | 1.02 ± 0.06 | 1.24 ± 0.13 | 1.73 ± 0.14 | 2.87 ± 0.42 | 0.50 ± 0.06 | 1.95 ± 0.13, 10.07 ± 2.35 | 36 | 0.16 ± 0.10, 0.32 ± 0.01 | 0.20 ± 0.00 |
| eta=0.03 | 2 | 1.01 ± 0.02 | 1.01 ± 0.01 | 1.00 ± 0.02 | 0.99 ± 0.02 | 0.99 ± 0.01 | -0.01 ± 0.00 | 2.02 ± 0.05, 1.97 ± 0.02 | >64 (no growth at 32->64) | 0.41 ± 0.09, 0.38 ± 0.08 | - |
| eta=0.03 | 5 | 1.01 ± 0.02 | 1.00 ± 0.01 | 0.99 ± 0.02 | 0.97 ± 0.02 | 0.96 ± 0.01 | -0.02 ± 0.01 | 2.01 ± 0.04, 1.89 ± 0.03 | >64 (no growth at 32->64) | 0.38 ± 0.09, 0.31 ± 0.08 | - |
| eta=0.03 | 20 | 0.96 ± 0.02 | 0.95 ± 0.02 | 0.98 ± 0.03 | 1.06 ± 0.06 | 1.10 ± 0.07 | 0.07 ± 0.02 | 1.88 ± 0.05, 2.07 ± 0.16 | >64 (extrap 3436507) | 0.23 ± 0.06, 0.07 ± 0.02 | 0.48 ± 0.01 |

Reading:
- Growth is not sqrt(L) yet at these depths for T <= 5 (J is 1-5): the slope rises with T and with L, as it must if
  s^2 ~ c0^2 d^2 (1 + (L-1) rho). The exponent 1/2 is approached only in the B = 1, T = 20 rows (0.53-0.59) and with random labels.
- L* as measured: 15-60 at T = 20 in 9 of 11 eta = 0.3 regimes; the two slow ones are B = 128 with the linear teacher
  (sign: extrap 88; Adam: extrap 442, slope 0.17 ± 0.08), where the task is nearly fitted (loss 0.06-0.19) and the
  step shrinks or reverses. This is the regime in which "is the growth ever absent" comes closest to yes at eta = 0.3.
- Attempts at a counterexample: random balanced labels (population gradient zero), B = 1, readout lr 1.0 (oscillation),
  eta = 3 (loss up in 6-9 of 20 steps): all grow, the last by x5700 in stream norm^2. Only eta = 0.03 does not, at L <= 64.
- No null was run at the rho = 0 end other than T = 0; the c = 1/L random-sign null (below) shows random steps of this
  size leave rho at its init value.

## (ii) Run-measurable premises for J = Theta(L) at c = c0/L

J_w = <w, h_{L+1} - h_1>^2 / (c^2 D) for a pooled-unit w is a lower bound on J with no hypothesis. Directions: `moved` =
h_{L+1}(T) - h_{L+1}(0) (needs the init weights), `read grad` = df/dh_{L+1} at time T, `loss grad` = (f - y) df/dh,
`y x read grad`, `embed e1` = x_1 E e_1. "blocks < 0": fraction of blocks whose own first-order loss change
<grad_l, dW_l> is negative, averaged over steps. "realised/first-order": actual change of the batch loss over the step
divided by the summed first-order prediction (all blocks + readout), summed over steps.
#### Table 2.3: c = 1/L, eta = 0.3, n = 512, 3 seeds: J and the lower bounds J_w = <w, h_L+1 - h_1>^2 / (c^2 D) (w pooled-unit)

| run | T | L | J | J/L | J_w/J: w=moved | read grad | loss grad | y x read grad | embed e1 | blocks with first-order loss change < 0 | realised/first-order | steps with loss up | eff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sign lin B=128 | 2 | 4 | 1.01 ± 0.01 | 0.251 ± 0.003 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.98 ± 0.00 | 0.0 ± 0.0/2 | - |
| sign lin B=128 | 2 | 64 | 1.44 ± 0.13 | 0.023 ± 0.002 | 0.33 ± 0.07 | 0.02 ± 0.02 | 0.19 ± 0.05 | 0.20 ± 0.05 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.98 ± 0.01 | 0.0 ± 0.0/2 | - |
| sign lin B=128 | 5 | 4 | 1.06 ± 0.03 | 0.266 ± 0.008 | 0.15 ± 0.03 | 0.01 ± 0.01 | 0.08 ± 0.01 | 0.09 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.01 | 0.0 ± 0.0/5 | - |
| sign lin B=128 | 5 | 64 | 5.07 ± 0.53 | 0.079 ± 0.008 | 0.83 ± 0.02 | 0.03 ± 0.06 | 0.44 ± 0.05 | 0.52 ± 0.03 | 0.02 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.01 | 0.0 ± 0.0/5 | - |
| sign lin B=128 | 20 | 4 | 1.69 ± 0.15 | 0.422 ± 0.038 | 0.71 ± 0.07 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.18 ± 0.02 | 0.01 ± 0.00 | 1.00 ± 0.00 | 0.33 ± 0.01 | 6.7 ± 0.6/20 | 0.35 ± 0.00 |
| sign lin B=128 | 20 | 64 | 18.33 ± 2.85 | 0.286 ± 0.045 | 0.97 ± 0.01 | 0.01 ± 0.02 | 0.02 ± 0.01 | 0.34 ± 0.05 | 0.01 ± 0.00 | 1.00 ± 0.00 | 0.24 ± 0.01 | 6.3 ± 0.6/20 | 0.32 ± 0.01 |
| sign lin B=1 | 2 | 4 | 1.05 ± 0.05 | 0.262 ± 0.012 | 0.04 ± 0.06 | 0.02 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.17 ± 0.96 | 0.7 ± 1.2/2 | - |
| sign lin B=1 | 2 | 64 | 1.11 ± 0.02 | 0.017 ± 0.000 | 0.13 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.49 ± 0.40 | 0.3 ± 0.6/2 | - |
| sign lin B=1 | 5 | 4 | 1.13 ± 0.08 | 0.282 ± 0.021 | 0.14 ± 0.09 | 0.06 ± 0.05 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.73 ± 0.10 | 1.0 ± 1.0/5 | - |
| sign lin B=1 | 5 | 64 | 1.74 ± 0.18 | 0.027 ± 0.003 | 0.45 ± 0.05 | 0.16 ± 0.03 | 0.01 ± 0.01 | 0.01 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.73 ± 0.09 | 0.7 ± 0.6/5 | - |
| sign lin B=1 | 20 | 4 | 1.42 ± 0.20 | 0.355 ± 0.049 | 0.41 ± 0.17 | 0.13 ± 0.07 | 0.03 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.77 ± 0.03 | 2.3 ± 1.5/20 | 0.23 ± 0.02 |
| sign lin B=1 | 20 | 64 | 9.65 ± 3.05 | 0.151 ± 0.048 | 0.91 ± 0.03 | 0.40 ± 0.05 | 0.07 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.76 ± 0.04 | 1.7 ± 1.2/20 | 0.23 ± 0.01 |
| sign he2 B=128 | 2 | 4 | 1.03 ± 0.01 | 0.257 ± 0.003 | 0.02 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.87 ± 0.05 | 0.0 ± 0.0/2 | - |
| sign he2 B=128 | 2 | 64 | 1.20 ± 0.05 | 0.019 ± 0.001 | 0.20 ± 0.03 | 0.02 ± 0.04 | 0.00 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.85 ± 0.06 | 0.0 ± 0.0/2 | - |
| sign he2 B=128 | 5 | 4 | 1.06 ± 0.03 | 0.266 ± 0.007 | 0.07 ± 0.03 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.88 ± 0.03 | 0.0 ± 0.0/5 | - |
| sign he2 B=128 | 5 | 64 | 1.98 ± 0.53 | 0.031 ± 0.008 | 0.50 ± 0.13 | 0.08 ± 0.07 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.87 ± 0.03 | 0.0 ± 0.0/5 | - |
| sign he2 B=128 | 20 | 4 | 1.13 ± 0.04 | 0.283 ± 0.009 | 0.30 ± 0.06 | 0.01 ± 0.02 | 0.02 ± 0.01 | 0.03 ± 0.02 | 0.02 ± 0.01 | 1.00 ± 0.00 | 0.87 ± 0.00 | 0.0 ± 0.0/20 | 0.30 ± 0.02 |
| sign he2 B=128 | 20 | 64 | 8.42 ± 2.75 | 0.132 ± 0.043 | 0.91 ± 0.03 | 0.03 ± 0.04 | 0.06 ± 0.04 | 0.10 ± 0.08 | 0.14 ± 0.09 | 1.00 ± 0.00 | 0.84 ± 0.02 | 0.0 ± 0.0/20 | 0.30 ± 0.02 |
| sign he2 B=1 | 2 | 4 | 1.09 ± 0.07 | 0.272 ± 0.016 | 0.09 ± 0.07 | 0.04 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | -0.47 ± 2.12 | 0.7 ± 1.2/2 | - |
| sign he2 B=1 | 2 | 64 | 2.23 ± 0.98 | 0.035 ± 0.015 | 0.48 ± 0.31 | 0.27 ± 0.23 | 0.01 ± 0.01 | 0.03 ± 0.05 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.45 ± 0.55 | 0.3 ± 0.6/2 | - |
| sign he2 B=1 | 5 | 4 | 1.17 ± 0.11 | 0.292 ± 0.028 | 0.18 ± 0.12 | 0.07 ± 0.05 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.56 ± 0.34 | 1.3 ± 2.3/5 | - |
| sign he2 B=1 | 5 | 64 | 4.77 ± 0.41 | 0.074 ± 0.006 | 0.81 ± 0.02 | 0.45 ± 0.02 | 0.01 ± 0.01 | 0.03 ± 0.05 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.50 ± 0.41 | 1.3 ± 1.5/5 | - |
| sign he2 B=1 | 20 | 4 | 1.32 ± 0.28 | 0.331 ± 0.071 | 0.31 ± 0.21 | 0.07 ± 0.09 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.71 ± 0.06 | 1.3 ± 2.3/20 | 0.21 ± 0.02 |
| sign he2 B=1 | 20 | 64 | 8.57 ± 4.54 | 0.134 ± 0.071 | 0.88 ± 0.08 | 0.24 ± 0.22 | 0.01 ± 0.01 | 0.02 ± 0.04 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.69 ± 0.07 | 2.3 ± 2.3/20 | 0.22 ± 0.01 |
| adam lin B=128 | 2 | 4 | 1.02 ± 0.01 | 0.255 ± 0.003 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.98 ± 0.01 | 0.0 ± 0.0/2 | - |
| adam lin B=128 | 2 | 64 | 1.48 ± 0.14 | 0.023 ± 0.002 | 0.35 ± 0.07 | 0.03 ± 0.04 | 0.18 ± 0.05 | 0.19 ± 0.05 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.97 ± 0.01 | 0.0 ± 0.0/2 | - |
| adam lin B=128 | 5 | 4 | 1.08 ± 0.04 | 0.269 ± 0.010 | 0.15 ± 0.05 | 0.01 ± 0.01 | 0.07 ± 0.01 | 0.07 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.0 ± 0.0/5 | - |
| adam lin B=128 | 5 | 64 | 4.32 ± 0.60 | 0.068 ± 0.009 | 0.79 ± 0.03 | 0.04 ± 0.05 | 0.44 ± 0.03 | 0.49 ± 0.01 | 0.01 ± 0.01 | 1.00 ± 0.00 | 0.99 ± 0.00 | 0.0 ± 0.0/5 | - |
| adam lin B=128 | 20 | 4 | 2.14 ± 0.11 | 0.536 ± 0.029 | 0.87 ± 0.03 | 0.00 ± 0.00 | 0.03 ± 0.01 | 0.10 ± 0.01 | 0.01 ± 0.00 | 0.91 ± 0.03 | 0.92 ± 0.01 | 1.7 ± 1.2/20 | 0.81 ± 0.00 |
| adam lin B=128 | 20 | 64 | 26.79 ± 4.00 | 0.419 ± 0.062 | 0.98 ± 0.01 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.19 ± 0.03 | 0.00 ± 0.00 | 0.93 ± 0.01 | 0.89 ± 0.01 | 1.0 ± 1.0/20 | 0.75 ± 0.01 |
| adam lin B=1 | 2 | 4 | 1.07 ± 0.04 | 0.268 ± 0.011 | 0.07 ± 0.05 | 0.03 ± 0.03 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.26 ± 0.86 | 0.7 ± 1.2/2 | - |
| adam lin B=1 | 2 | 64 | 1.47 ± 0.17 | 0.023 ± 0.003 | 0.34 ± 0.08 | 0.13 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.54 ± 0.40 | 0.3 ± 0.6/2 | - |
| adam lin B=1 | 5 | 4 | 1.11 ± 0.05 | 0.278 ± 0.013 | 0.13 ± 0.06 | 0.04 ± 0.04 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.80 ± 0.10 | 0.7 ± 1.2/5 | - |
| adam lin B=1 | 5 | 64 | 2.22 ± 0.61 | 0.035 ± 0.010 | 0.55 ± 0.15 | 0.10 ± 0.08 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.82 ± 0.08 | 0.3 ± 0.6/5 | - |
| adam lin B=1 | 20 | 4 | 1.42 ± 0.31 | 0.356 ± 0.077 | 0.40 ± 0.22 | 0.05 ± 0.06 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.96 ± 0.05 | 0.91 ± 0.01 | 1.7 ± 2.1/20 | 0.63 ± 0.06 |
| adam lin B=1 | 20 | 64 | 9.63 ± 6.88 | 0.150 ± 0.108 | 0.88 ± 0.08 | 0.12 ± 0.12 | 0.03 ± 0.02 | 0.03 ± 0.04 | 0.00 ± 0.00 | 0.96 ± 0.03 | 0.91 ± 0.02 | 1.0 ± 1.0/20 | 0.63 ± 0.06 |
| adam he2 B=128 | 2 | 4 | 1.06 ± 0.03 | 0.264 ± 0.009 | 0.05 ± 0.04 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.90 ± 0.05 | 0.0 ± 0.0/2 | - |
| adam he2 B=128 | 2 | 64 | 1.93 ± 0.70 | 0.030 ± 0.011 | 0.46 ± 0.20 | 0.21 ± 0.18 | 0.01 ± 0.01 | 0.03 ± 0.04 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.89 ± 0.06 | 0.0 ± 0.0/2 | - |
| adam he2 B=128 | 5 | 4 | 1.09 ± 0.02 | 0.272 ± 0.004 | 0.10 ± 0.03 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.91 ± 0.04 | 0.0 ± 0.0/5 | - |
| adam he2 B=128 | 5 | 64 | 2.37 ± 0.41 | 0.037 ± 0.006 | 0.59 ± 0.07 | 0.08 ± 0.07 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.90 ± 0.05 | 0.0 ± 0.0/5 | - |
| adam he2 B=128 | 20 | 4 | 1.23 ± 0.08 | 0.308 ± 0.019 | 0.32 ± 0.06 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.02 ± 0.01 | 0.02 ± 0.01 | 1.00 ± 0.00 | 0.96 ± 0.02 | 0.0 ± 0.0/20 | 0.66 ± 0.01 |
| adam he2 B=128 | 20 | 64 | 7.56 ± 3.02 | 0.118 ± 0.047 | 0.89 ± 0.04 | 0.01 ± 0.01 | 0.04 ± 0.03 | 0.06 ± 0.04 | 0.13 ± 0.07 | 1.00 ± 0.00 | 0.95 ± 0.03 | 0.0 ± 0.0/20 | 0.65 ± 0.01 |
| adam he2 B=1 | 2 | 4 | 1.10 ± 0.07 | 0.274 ± 0.017 | 0.10 ± 0.07 | 0.05 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 1.00 ± 0.00 | -0.49 ± 2.21 | 0.7 ± 1.2/2 | - |
| adam he2 B=1 | 2 | 64 | 2.48 ± 0.97 | 0.039 ± 0.015 | 0.56 ± 0.22 | 0.31 ± 0.17 | 0.01 ± 0.01 | 0.03 ± 0.05 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.46 ± 0.57 | 0.3 ± 0.6/2 | - |
| adam he2 B=1 | 5 | 4 | 1.30 ± 0.24 | 0.324 ± 0.060 | 0.28 ± 0.22 | 0.11 ± 0.10 | 0.00 ± 0.00 | 0.01 ± 0.02 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.65 ± 0.30 | 0.7 ± 1.2/5 | - |
| adam he2 B=1 | 5 | 64 | 7.40 ± 4.06 | 0.116 ± 0.063 | 0.85 ± 0.11 | 0.41 ± 0.08 | 0.01 ± 0.01 | 0.03 ± 0.05 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.67 ± 0.26 | 0.7 ± 1.2/5 | - |
| adam he2 B=1 | 20 | 4 | 1.50 ± 0.11 | 0.376 ± 0.027 | 0.45 ± 0.06 | 0.05 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.01 | 0.00 ± 0.00 | 0.98 ± 0.03 | 0.86 ± 0.06 | 1.3 ± 1.2/20 | 0.60 ± 0.06 |
| adam he2 B=1 | 20 | 64 | 13.82 ± 2.17 | 0.216 ± 0.034 | 0.94 ± 0.01 | 0.10 ± 0.08 | 0.01 ± 0.01 | 0.01 ± 0.02 | 0.00 ± 0.00 | 0.94 ± 0.05 | 0.86 ± 0.07 | 1.7 ± 0.6/20 | 0.63 ± 0.04 |
| rand | 2 | 4 | 1.05 ± 0.01 | 0.262 ± 0.003 | 0.04 ± 0.02 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.86 ± 0.06 | 0.0 ± 0.0/2 | - |
| rand | 2 | 64 | 1.52 ± 0.26 | 0.024 ± 0.004 | 0.36 ± 0.12 | 0.14 ± 0.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.86 ± 0.06 | 0.0 ± 0.0/2 | - |
| rand | 5 | 4 | 1.06 ± 0.00 | 0.265 ± 0.001 | 0.06 ± 0.01 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.86 ± 0.05 | 0.0 ± 0.0/5 | - |
| rand | 5 | 64 | 1.78 ± 0.21 | 0.028 ± 0.003 | 0.46 ± 0.07 | 0.09 ± 0.07 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.85 ± 0.05 | 0.0 ± 0.0/5 | - |
| rand | 20 | 4 | 1.19 ± 0.01 | 0.298 ± 0.003 | 0.22 ± 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.85 ± 0.01 | 0.0 ± 0.0/20 | 0.20 ± 0.00 |
| rand | 20 | 64 | 4.11 ± 0.22 | 0.064 ± 0.003 | 0.78 ± 0.02 | 0.05 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.85 ± 0.01 | 0.0 ± 0.0/20 | 0.20 ± 0.00 |
| eta=3 | 2 | 4 | 2.36 ± 0.13 | 0.591 ± 0.033 | 0.96 ± 0.01 | 0.01 ± 0.01 | 0.01 ± 0.00 | 0.01 ± 0.01 | 0.01 ± 0.01 | 1.00 ± 0.00 | 0.16 ± 0.30 | 0.3 ± 0.6/2 | - |
| eta=3 | 2 | 64 | 41.64 ± 1.25 | 0.651 ± 0.019 | 1.00 ± 0.00 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.02 | 1.00 ± 0.00 | 0.03 ± 0.28 | 0.7 ± 0.6/2 | - |
| eta=3 | 5 | 4 | 2.56 ± 0.14 | 0.639 ± 0.036 | 0.99 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 1.00 ± 0.00 | 0.02 ± 0.01 | 2.0 ± 0.0/5 | - |
| eta=3 | 5 | 64 | 36.65 ± 7.85 | 0.573 ± 0.123 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.02 | 1.00 ± 0.00 | 0.05 ± 0.02 | 1.7 ± 0.6/5 | - |
| eta=3 | 20 | 4 | 1.67 ± 0.18 | 0.417 ± 0.045 | 0.98 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.03 ± 0.01 | 9.3 ± 0.6/20 | 0.19 ± 0.00 |
| eta=3 | 20 | 64 | 28.62 ± 6.26 | 0.447 ± 0.098 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.01 | 1.00 ± 0.00 | 0.04 ± 0.03 | 6.0 ± 2.6/20 | 0.19 ± 0.00 |

#### Table 2.4: does J_moved track J across runs? (all c = 1/L runs, T >= 2): correlation of log J_w with log J, and range of J_w/J

- w = moved: corr(log J_w, log J) = 0.879; J_w/J quantiles 5/50/95% = 0.019 / 0.400 / 0.990; runs = 180
  at L = 64 only: quantiles 0.177 / 0.774 / 0.999; runs = 90
- w = read: corr(log J_w, log J) = 0.368; J_w/J quantiles 5/50/95% = 0.000 / 0.013 / 0.386; runs = 180
  at L = 64 only: quantiles 0.000 / 0.039 / 0.445; runs = 90
- w = lossgrad: corr(log J_w, log J) = 0.495; J_w/J quantiles 5/50/95% = 0.000 / 0.004 / 0.158; runs = 180
  at L = 64 only: quantiles 0.000 / 0.006 / 0.407; runs = 90
- w = target: corr(log J_w, log J) = 0.414; J_w/J quantiles 5/50/95% = 0.000 / 0.003 / 0.258; runs = 180
  at L = 64 only: quantiles 0.000 / 0.005 / 0.482; runs = 90

Reading:
- **Same sign per block: yes, trivially.** For sign descent every block's first-order loss change is -lr ||g_l||_1 < 0:
  100% in every sign run (513 run-horizon records). Adam (momentum): 91-100% as a mean, 77% in the worst run. This is N1(i), and it holds at finite n with no assumption.
- **It does not carry to the horizon.** The realised fraction is 0.85-1.00 while the loss falls monotonically, but
  0.24-0.33 for sign/lin/B=128 at T = 20 (loss up in 6-7 of 20 steps), 0.03-0.05 at eta = 3, and erratic at B = 1, T = 2
  (-0.5 ± 2). In those same runs J/L is 0.29, 0.45-0.65, and 0.02-0.04: coherence does not need the descent to succeed.
- **Read-gradient displacement is not the coherent direction.** J_read/J is 0.00-0.05 for B = 128 and 0.1-0.45 for B = 1
  (where the one training input sets the direction); loss-gradient and target-weighted variants reach 0.44-0.52 only at
  T = 5 with the linear teacher and collapse to 0.02 once the loss is fitted. A premise "the blocks move the output by
  Theta(1) along the read gradient" would give J >= 0.01-0.4 of the truth and nothing when the loss derivative vanishes.
- **`moved` tracks J** when J >> 1 (0.88-1.00 at L = 64, T = 20) and is weak when J ~ 1 (0.01-0.15 at L = 4, T <= 5),
  because J ~ 1 + J_moved: it measures the same thing as Q - D. It is run-measurable (one extra forward at the init weights)
  but it is a restatement of the conclusion, not an independent premise.
- J = Theta(L) itself, same runs as round 1's split (Table 2.5 below): the slope of rho in L is within two sd of zero in
  22 of 24 regimes and positive in the other two (+0.14 ± 0.03, +0.19 ± 0.08); Q - D grows with exponent 1.9-2.3
  (1.5 ± 0.5 and 2.8 ± 1.4 in the two B = 1, T = 2 rows, which are noise).

#### Table 2.5: c = 1/L, eta = 0.3, n = 512: rho by depth (selected rows; all 21 regimes and the split in TABLES2_FULL.md)

| opt | B | teacher | T | rho L=8 | L=16 | L=32 | L=64 | slope rho | J/L at 64 | (Q-D)/L^2 at 8, 64 | slope (Q-D) | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sign | 128 | lin | 2 | 0.0071 ± 0.0041 | 0.0074 ± 0.0009 | 0.0066 ± 0.0019 | 0.0070 ± 0.0021 | 0.01 ± 0.30 | 0.023 ± 0.002 | 0.006 ± 0.004, 0.007 ± 0.002 | 2.07 ± 0.30 | 3 |
| sign | 128 | lin | 5 | 0.0476 ± 0.0058 | 0.0557 ± 0.0079 | 0.0594 ± 0.0045 | 0.0645 ± 0.0084 | 0.14 ± 0.03 | 0.079 ± 0.008 | 0.047 ± 0.007, 0.071 ± 0.010 | 2.20 ± 0.03 | 3 |
| sign | 128 | lin | 20 | 0.2678 ± 0.0324 | 0.2694 ± 0.0452 | 0.2741 ± 0.0426 | 0.2751 ± 0.0453 | 0.01 ± 0.02 | 0.286 ± 0.045 | 0.477 ± 0.099, 0.513 ± 0.140 | 2.03 ± 0.03 | 3 |
| sign | 128 | he2 | 5 | 0.0157 ± 0.0130 | 0.0162 ± 0.0067 | 0.0134 ± 0.0075 | 0.0156 ± 0.0084 | 0.00 ± 0.15 | 0.031 ± 0.008 | 0.014 ± 0.012, 0.016 ± 0.009 | 2.06 ± 0.15 | 3 |
| sign | 128 | he2 | 20 | 0.0743 ± 0.0156 | 0.1044 ± 0.0316 | 0.1061 ± 0.0360 | 0.1178 ± 0.0436 | 0.19 ± 0.08 | 0.132 ± 0.043 | 0.084 ± 0.017, 0.159 ± 0.062 | 2.26 ± 0.09 | 3 |
| sign | 1 | lin | 20 | 0.1373 ± 0.0436 | 0.1354 ± 0.0431 | 0.1550 ± 0.0454 | 0.1373 ± 0.0484 | 0.02 ± 0.04 | 0.151 ± 0.048 | 0.148 ± 0.059, 0.165 ± 0.070 | 2.07 ± 0.04 | 3 |
| adam | 128 | lin | 2 | 0.0097 ± 0.0050 | 0.0095 ± 0.0008 | 0.0077 ± 0.0018 | 0.0076 ± 0.0022 | -0.12 ± 0.27 | 0.023 ± 0.002 | 0.009 ± 0.004, 0.008 ± 0.002 | 1.94 ± 0.27 | 3 |
| adam | 128 | lin | 5 | 0.0456 ± 0.0082 | 0.0499 ± 0.0099 | 0.0497 ± 0.0079 | 0.0527 ± 0.0095 | 0.06 ± 0.04 | 0.068 ± 0.009 | 0.044 ± 0.009, 0.057 ± 0.011 | 2.12 ± 0.04 | 3 |
| adam | 128 | lin | 20 | 0.4282 ± 0.0177 | 0.4198 ± 0.0439 | 0.4207 ± 0.0471 | 0.4094 ± 0.0635 | -0.02 ± 0.05 | 0.419 ± 0.062 | 1.211 ± 0.149, 1.024 ± 0.368 | 1.91 ± 0.11 | 3 |
| adam | 128 | he2 | 20 | 0.0786 ± 0.0137 | 0.0957 ± 0.0215 | 0.0896 ± 0.0306 | 0.1042 ± 0.0479 | 0.09 ± 0.18 | 0.118 ± 0.047 | 0.083 ± 0.016, 0.130 ± 0.067 | 2.15 ± 0.21 | 3 |
| adam | 1 | lin | 20 | 0.1386 ± 0.0994 | 0.1412 ± 0.0974 | 0.1401 ± 0.1030 | 0.1370 ± 0.1093 | -0.03 ± 0.05 | 0.150 ± 0.108 | 0.163 ± 0.144, 0.180 ± 0.171 | 2.02 ± 0.05 | 3 |
| null | 128 | lin | 2 | 0.0022 ± 0.0033 | 0.0010 ± 0.0019 | -0.0001 ± 0.0008 | -0.0003 ± 0.0005 | - | 0.015 ± 0.000 | 0.002 ± 0.003, -0.000 ± 0.000 | - | 8 |
| null | 128 | lin | 5 | 0.0022 ± 0.0032 | 0.0010 ± 0.0019 | -0.0001 ± 0.0008 | -0.0003 ± 0.0005 | - | 0.015 ± 0.000 | 0.002 ± 0.003, -0.000 ± 0.000 | - | 8 |
| null | 128 | lin | 20 | 0.0021 ± 0.0031 | 0.0011 ± 0.0019 | -0.0001 ± 0.0008 | -0.0003 ± 0.0005 | - | 0.015 ± 0.000 | 0.002 ± 0.003, -0.000 ± 0.000 | - | 8 |

Null: random-sign steps of the same size give |rho| <= 0.002 with sd 0.003 at L = 8 and 0.0005 at L = 64 (8 seeds).
**Noise:** the T = 2 values at L = 8 (0.004-0.007 ± 0.004) are within two null sd; at L = 64 the T = 2 values are 6-14 null sd.

## Depth-continuity and conjecture K2 (from the first brief)

Lag-cosine table in TABLES2_FULL.md (b). Trained part a_l = U_l/c minus the init map's image, as in round 1.
- Collapse in lag/L: yes, L = 16, 32, 64 agree to 0.02-0.05 at every c0 and T.
- As c0 -> 0 the profile becomes **flat** in lag (0.71 at every lag for T = 2, 0.79 for T = 5, 0.91-0.95 for T = 20, at
  c0 = 1/16), as K2 says (all blocks read the same stream). But the level is **not 1**: kappa -> 0.71, 0.79, 0.92.
- Why: the component W2_l(0) [relu(W1_l(T) u) - relu(W1_l(0) u)] ("local") is a fresh-Gaussian image through each block's
  own W2(0): pair coherence 0.23 at every c0, 23-32% of the trained energy at T <= 5. The two dW2 components reach
  0.88-0.90 and 0.96-0.98. So K2's ratio -> 1 holds for the part that is drift in the Tensor Programs sense, and the
  init-map split books a block-private noise term under "trained". The measured kappa is a lower bound on the drift ratio.
- Large c0 breaks continuity at T = 20: c0 = 4 gives kappa 0.37 ± 0.04 (sign), far-pair cosine -0.10.

#### Table 2.6: trained-part Gram ratio kappa and its components versus c0 (L = 64, lin, B = 128, eta = 0.3)

| opt | T | c0 | rho | kappa | coh own | coh local | coh second | share own | share local | f | r_xa/r_aa | makeup s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sign | 2 | 0.0625 | 0.0074 ± 0.0023 | 0.707 ± 0.045 | 0.880 ± 0.034 | 0.228 ± 0.014 | 0.809 ± 0.015 | 0.423 ± 0.078 | 0.315 ± 0.051 | 0.011 ± 0.003 | -0.01 ± 0.03 | 0.01 ± 0.00 |
| sign | 2 | 0.25 | 0.0073 ± 0.0023 | 0.702 ± 0.040 | 0.866 ± 0.031 | 0.228 ± 0.014 | 0.804 ± 0.016 | 0.428 ± 0.072 | 0.313 ± 0.047 | 0.011 ± 0.003 | -0.01 ± 0.05 | 0.04 ± 0.00 |
| sign | 2 | 1.0 | 0.0070 ± 0.0021 | 0.674 ± 0.023 | 0.793 ± 0.025 | 0.229 ± 0.013 | 0.779 ± 0.022 | 0.461 ± 0.050 | 0.295 ± 0.029 | 0.012 ± 0.002 | -0.08 ± 0.07 | 0.15 ± 0.01 |
| sign | 2 | 4.0 | 0.0086 ± 0.0023 | 0.618 ± 0.002 | 0.693 ± 0.009 | 0.225 ± 0.017 | 0.634 ± 0.033 | 0.513 ± 0.053 | 0.253 ± 0.029 | 0.020 ± 0.003 | -0.25 ± 0.08 | 0.63 ± 0.03 |
| sign | 5 | 0.0625 | 0.0551 ± 0.0119 | 0.789 ± 0.034 | 0.896 ± 0.032 | 0.237 ± 0.008 | 0.984 ± 0.000 | 0.345 ± 0.062 | 0.229 ± 0.037 | 0.071 ± 0.014 | -0.01 ± 0.01 | 0.02 ± 0.00 |
| sign | 5 | 0.25 | 0.0545 ± 0.0106 | 0.777 ± 0.032 | 0.878 ± 0.035 | 0.238 ± 0.008 | 0.977 ± 0.000 | 0.338 ± 0.048 | 0.235 ± 0.033 | 0.072 ± 0.013 | -0.02 ± 0.01 | 0.07 ± 0.01 |
| sign | 5 | 1.0 | 0.0645 ± 0.0084 | 0.717 ± 0.014 | 0.809 ± 0.026 | 0.238 ± 0.005 | 0.888 ± 0.013 | 0.298 ± 0.013 | 0.262 ± 0.015 | 0.095 ± 0.012 | -0.04 ± 0.01 | 0.30 ± 0.02 |
| sign | 5 | 4.0 | 0.0490 ± 0.0089 | 0.589 ± 0.017 | 0.704 ± 0.032 | 0.219 ± 0.009 | 0.701 ± 0.030 | 0.364 ± 0.059 | 0.322 ± 0.031 | 0.089 ± 0.015 | -0.05 ± 0.02 | 1.06 ± 0.09 |
| sign | 20 | 0.0625 | 0.7714 ± 0.0237 | 0.924 ± 0.002 | 0.851 ± 0.023 | 0.171 ± 0.003 | 0.969 ± 0.006 | 0.054 ± 0.011 | 0.054 ± 0.004 | 0.836 ± 0.024 | -0.00 ± 0.00 | 0.15 ± 0.02 |
| sign | 20 | 0.25 | 0.6791 ± 0.0219 | 0.783 ± 0.020 | 0.819 ± 0.015 | 0.157 ± 0.006 | 0.804 ± 0.026 | 0.044 ± 0.003 | 0.072 ± 0.003 | 0.868 ± 0.015 | -0.00 ± 0.00 | 0.65 ± 0.05 |
| sign | 20 | 1.0 | 0.2751 ± 0.0453 | 0.663 ± 0.013 | 0.734 ± 0.028 | 0.197 ± 0.006 | 0.775 ± 0.014 | 0.151 ± 0.003 | 0.232 ± 0.019 | 0.419 ± 0.062 | -0.01 ± 0.00 | 0.73 ± 0.10 |
| sign | 20 | 4.0 | 0.0722 ± 0.0272 | 0.368 ± 0.039 | 0.478 ± 0.109 | 0.154 ± 0.015 | 0.438 ± 0.126 | 0.224 ± 0.037 | 0.544 ± 0.060 | 0.205 ± 0.049 | -0.06 ± 0.02 | 1.28 ± 0.25 |
| adam | 2 | 0.0625 | 0.0077 ± 0.0025 | 0.705 ± 0.055 | 0.886 ± 0.035 | 0.223 ± 0.016 | 0.579 ± 0.056 | 0.437 ± 0.103 | 0.318 ± 0.067 | 0.012 ± 0.003 | -0.01 ± 0.03 | 0.01 ± 0.00 |
| adam | 2 | 0.25 | 0.0077 ± 0.0025 | 0.700 ± 0.052 | 0.872 ± 0.034 | 0.223 ± 0.016 | 0.578 ± 0.058 | 0.441 ± 0.100 | 0.315 ± 0.064 | 0.012 ± 0.003 | -0.01 ± 0.04 | 0.04 ± 0.00 |
| adam | 2 | 1.0 | 0.0076 ± 0.0022 | 0.672 ± 0.036 | 0.795 ± 0.034 | 0.223 ± 0.016 | 0.561 ± 0.059 | 0.478 ± 0.078 | 0.295 ± 0.048 | 0.012 ± 0.002 | -0.04 ± 0.07 | 0.15 ± 0.01 |
| adam | 2 | 4.0 | 0.0073 ± 0.0018 | 0.581 ± 0.012 | 0.634 ± 0.008 | 0.219 ± 0.016 | 0.498 ± 0.024 | 0.538 ± 0.033 | 0.255 ± 0.015 | 0.016 ± 0.002 | -0.17 ± 0.09 | 0.61 ± 0.03 |
| adam | 5 | 0.0625 | 0.0499 ± 0.0093 | 0.772 ± 0.003 | 0.902 ± 0.002 | 0.244 ± 0.011 | 0.959 ± 0.004 | 0.386 ± 0.030 | 0.250 ± 0.011 | 0.066 ± 0.012 | -0.01 ± 0.01 | 0.02 ± 0.00 |
| adam | 5 | 0.25 | 0.0492 ± 0.0092 | 0.763 ± 0.004 | 0.889 ± 0.006 | 0.244 ± 0.011 | 0.954 ± 0.004 | 0.380 ± 0.027 | 0.255 ± 0.010 | 0.066 ± 0.012 | -0.01 ± 0.02 | 0.07 ± 0.01 |
| adam | 5 | 1.0 | 0.0527 ± 0.0095 | 0.719 ± 0.013 | 0.819 ± 0.022 | 0.246 ± 0.009 | 0.895 ± 0.014 | 0.360 ± 0.025 | 0.270 ± 0.009 | 0.077 ± 0.012 | -0.04 ± 0.02 | 0.27 ± 0.02 |
| adam | 5 | 4.0 | 0.0815 ± 0.0115 | 0.573 ± 0.023 | 0.671 ± 0.019 | 0.223 ± 0.009 | 0.636 ± 0.029 | 0.300 ± 0.005 | 0.320 ± 0.005 | 0.148 ± 0.012 | -0.04 ± 0.02 | 1.37 ± 0.11 |
| adam | 20 | 0.0625 | 0.7328 ± 0.0276 | 0.928 ± 0.003 | 0.868 ± 0.022 | 0.193 ± 0.004 | 0.984 ± 0.004 | 0.070 ± 0.012 | 0.064 ± 0.005 | 0.790 ± 0.028 | -0.00 ± 0.00 | 0.13 ± 0.01 |
| adam | 20 | 0.25 | 0.7214 ± 0.0199 | 0.816 ± 0.014 | 0.849 ± 0.011 | 0.171 ± 0.003 | 0.845 ± 0.019 | 0.048 ± 0.002 | 0.071 ± 0.003 | 0.884 ± 0.011 | -0.00 ± 0.00 | 0.72 ± 0.07 |
| adam | 20 | 1.0 | 0.4094 ± 0.0635 | 0.734 ± 0.014 | 0.798 ± 0.015 | 0.232 ± 0.009 | 0.827 ± 0.036 | 0.175 ± 0.034 | 0.188 ± 0.014 | 0.564 ± 0.089 | -0.01 ± 0.01 | 1.02 ± 0.19 |
| adam | 20 | 4.0 | 0.1679 ± 0.0243 | 0.535 ± 0.013 | 0.718 ± 0.007 | 0.190 ± 0.008 | 0.084 ± 0.019 | 0.435 ± 0.013 | 0.326 ± 0.009 | 0.331 ± 0.036 | -0.05 ± 0.02 | 1.99 ± 0.19 |


## (d) Attempts to break the premise at c = 1/L

#### Table 2.7: attempts to break the premise: c = 1/L, L = 32, n = 512 (3 seeds); efficiency = ||W(T)-W(0)||_F / sum_t ||step_t||_F, block mean

| cfg | T | rho | kappa | f | r_xa | eff W1 | eff W2 | makeup s | loss(probe) | last agree |
|---|---|---|---|---|---|---|---|---|---|---|
| eta=1.0  | 5 | 0.4295 ± 0.0746 | 0.663 ± 0.041 | 0.658 ± 0.155 | -0.0019 ± 0.0024 | - | - | 1.36 ± 0.57 | 0.24 ± 0.08 | -0.39 ± 0.15 |
| eta=1.0  | 20 | 0.3984 ± 0.0184 | 0.511 ± 0.023 | 0.784 ± 0.032 | -0.0020 ± 0.0036 | 0.25 ± 0.02 | 0.15 ± 0.02 | 1.32 ± 0.20 | 0.14 ± 0.05 | -0.50 ± 0.02 |
| eta=3.0  | 5 | 0.6067 ± 0.0662 | 0.635 ± 0.058 | 0.953 ± 0.022 | 0.0008 ± 0.0022 | - | - | 4.44 ± 2.16 | 0.36 ± 0.20 | -0.30 ± 0.04 |
| eta=3.0  | 20 | 0.4863 ± 0.0524 | 0.491 ± 0.052 | 0.990 ± 0.002 | -0.0001 ± 0.0007 | 0.20 ± 0.00 | 0.17 ± 0.00 | 8.92 ± 1.79 | 0.21 ± 0.04 | -0.43 ± 0.14 |
| eta=10.0  | 5 | 0.7296 ± 0.0841 | 0.730 ± 0.084 | 0.999 ± 0.000 | 0.0000 ± 0.0002 | - | - | 91.94 ± 1.79 | 0.32 ± 0.13 | -0.31 ± 0.40 |
| eta=10.0  | 20 | 0.2841 ± 0.2123 | 0.284 ± 0.212 | 1.000 ± 0.000 | -0.0000 ± 0.0000 | 0.19 ± 0.01 | 0.19 ± 0.00 | 143.09 ± 55.21 | 0.23 ± 0.11 | -0.60 ± 0.04 |
| eta=0.03  | 5 | -0.0005 ± 0.0004 | 0.679 ± 0.037 | 0.001 ± 0.000 | -0.0002 ± 0.0001 | - | - | 0.18 ± 0.00 | 0.38 ± 0.09 | 0.43 ± 0.06 |
| eta=0.03  | 20 | 0.0029 ± 0.0010 | 0.685 ± 0.006 | 0.010 ± 0.002 | -0.0031 ± 0.0007 | 0.66 ± 0.00 | 0.65 ± 0.01 | 0.19 ± 0.00 | 0.25 ± 0.06 | 0.48 ± 0.07 |
| eta=0.3 eta_out=1.0 | 5 | 0.0374 ± 0.0126 | 0.763 ± 0.020 | 0.056 ± 0.015 | -0.0048 ± 0.0011 | - | - | 0.27 ± 0.03 | 0.11 ± 0.04 | -0.30 ± 0.06 |
| eta=0.3 eta_out=1.0 | 20 | 0.0494 ± 0.0008 | 0.452 ± 0.004 | 0.130 ± 0.003 | -0.0084 ± 0.0006 | 0.23 ± 0.00 | 0.15 ± 0.00 | 0.29 ± 0.00 | 0.08 ± 0.02 | -0.52 ± 0.02 |
| eta=0.3 kind=rand | 5 | 0.0126 ± 0.0026 | 0.660 ± 0.026 | 0.018 ± 0.002 | 0.0013 ± 0.0008 | - | - | 0.21 ± 0.01 | 0.43 ± 0.11 | -0.10 ± 0.13 |
| eta=0.3 kind=rand | 20 | 0.0456 ± 0.0071 | 0.642 ± 0.032 | 0.066 ± 0.009 | 0.0039 ± 0.0009 | 0.21 ± 0.00 | 0.18 ± 0.01 | 0.28 ± 0.01 | 0.44 ± 0.08 | -0.07 ± 0.09 |
| eta=0.3 B=1 kind=rand | 5 | 0.0458 ± 0.0293 | 0.844 ± 0.128 | 0.051 ± 0.027 | 0.0011 ± 0.0018 | - | - | 0.28 ± 0.06 | 0.44 ± 0.10 | -0.22 ± 0.08 |
| eta=0.3 B=1 kind=rand | 20 | 0.1389 ± 0.0157 | 0.824 ± 0.035 | 0.165 ± 0.014 | 0.0035 ± 0.0017 | 0.23 ± 0.01 | 0.23 ± 0.01 | 0.45 ± 0.01 | 0.45 ± 0.04 | 0.06 ± 0.22 |
| eta=0.3 kind=rand opt=adam | 5 | 0.0214 ± 0.0018 | 0.674 ± 0.018 | 0.031 ± 0.002 | 0.0011 ± 0.0000 | - | - | 0.23 ± 0.00 | 0.43 ± 0.12 | 0.85 ± 0.01 |
| eta=0.3 kind=rand opt=adam | 20 | 0.0747 ± 0.0230 | 0.648 ± 0.058 | 0.105 ± 0.022 | 0.0070 ± 0.0031 | 0.62 ± 0.01 | 0.53 ± 0.04 | 0.33 ± 0.04 | 0.43 ± 0.09 | 0.91 ± 0.02 |
| eta=0.3 B=1 kind=rand opt=adam | 5 | 0.1013 ± 0.0733 | 0.846 ± 0.158 | 0.109 ± 0.071 | 0.0026 ± 0.0023 | - | - | 0.37 ± 0.13 | 0.47 ± 0.12 | 0.82 ± 0.08 |
| eta=0.3 B=1 kind=rand opt=adam | 20 | 0.2168 ± 0.1389 | 0.798 ± 0.108 | 0.257 ± 0.129 | 0.0038 ± 0.0032 | 0.65 ± 0.01 | 0.64 ± 0.05 | 0.56 ± 0.20 | 0.48 ± 0.09 | 0.90 ± 0.01 |
| eta=3.0 kind=rand | 5 | 0.7302 ± 0.0326 | 0.792 ± 0.017 | 0.908 ± 0.029 | 0.0105 ± 0.0014 | - | - | 2.54 ± 0.14 | 0.44 ± 0.09 | -0.12 ± 0.04 |
| eta=3.0 kind=rand | 20 | 0.7744 ± 0.0716 | 0.779 ± 0.072 | 0.992 ± 0.002 | 0.0015 ± 0.0006 | 0.23 ± 0.01 | 0.24 ± 0.02 | 16.16 ± 9.64 | 0.44 ± 0.10 | 0.24 ± 0.27 |
| eta=3.0 opt=adam | 5 | 0.6924 ± 0.0442 | 0.719 ± 0.039 | 0.962 ± 0.013 | 0.0005 ± 0.0012 | - | - | 5.38 ± 2.01 | 0.24 ± 0.08 | 0.80 ± 0.20 |
| eta=3.0 opt=adam | 20 | 0.2885 ± 0.0906 | 0.290 ± 0.091 | 0.994 ± 0.002 | -0.0000 ± 0.0003 | 0.70 ± 0.00 | 0.68 ± 0.03 | 11.07 ± 2.69 | 0.15 ± 0.05 | 0.91 ± 0.10 |
| eta=3.0 B=1 kind=he2 | 5 | 0.6036 ± 0.1040 | 0.690 ± 0.082 | 0.863 ± 0.045 | 0.0063 ± 0.0069 | - | - | 1.80 ± 0.45 | 0.45 ± 0.19 | -0.17 ± 0.05 |
| eta=3.0 B=1 kind=he2 | 20 | 0.7529 ± 0.0678 | 0.759 ± 0.070 | 0.991 ± 0.003 | 0.0009 ± 0.0013 | 0.22 ± 0.01 | 0.24 ± 0.01 | 11.93 ± 1.32 | 0.44 ± 0.18 | -0.15 ± 0.61 |
| eta=0.3 B=1 kind=he2 opt=adam | 5 | 0.0998 ± 0.0687 | 0.875 ± 0.086 | 0.110 ± 0.070 | 0.0005 ± 0.0027 | - | - | 0.37 ± 0.12 | 0.42 ± 0.19 | 0.93 ± 0.03 |
| eta=0.3 B=1 kind=he2 opt=adam | 20 | 0.1883 ± 0.0315 | 0.819 ± 0.058 | 0.227 ± 0.026 | 0.0023 ± 0.0026 | 0.63 ± 0.04 | 0.61 ± 0.03 | 0.52 ± 0.05 | 0.43 ± 0.21 | 0.95 ± 0.07 |
| reference eta=0.3 | 5 | 0.0594 ± 0.0045 | 0.702 ± 0.005 | 0.093 ± 0.008 | -0.0051 ± 0.0018 | - | - | 0.32 ± 0.01 | 0.22 ± 0.06 | 0.45 ± 0.06 |
| null (random signs) eta=0.3 | 5 | -0.0001 ± 0.0008 | 0.000 ± 0.000 | 0.001 ± 0.000 | -0.0000 ± 0.0000 | - | - | 0.18 ± 0.00 | - | - |
| reference eta=0.3 | 20 | 0.2741 ± 0.0426 | 0.651 ± 0.018 | 0.428 ± 0.051 | -0.0045 ± 0.0030 | - | - | 0.75 ± 0.10 | 0.08 ± 0.02 | -0.56 ± 0.04 |
| null (random signs) eta=0.3 | 20 | -0.0001 ± 0.0008 | -0.000 ± 0.001 | 0.005 ± 0.000 | -0.0000 ± 0.0000 | - | - | 0.18 ± 0.00 | - | - |

"last agree" = cosine between the last two sign steps of two mid-stack matrices (negative = oscillation).

## (e) Init-map / trained cross term

#### Table 2.8: init/trained cross term relative to trained/trained, r_xa / r_aa (sign, lin, B = 128, n = 512, 3 seeds); [r_xa, r_aa at L = 64]

| law | T | L=8 | L=16 | L=32 | L=64 | r_xa at 64 | r_aa at 64 |
|---|---|---|---|---|---|---|---|
| c = 1/L, eta = 0.3 | 2 | -0.44 ± 0.05 | -0.21 ± 0.02 | -0.11 ± 0.06 | -0.08 ± 0.07 | -0.0006 ± 0.0004 | 0.0081 ± 0.0018 |
| c = 1/L, eta = 0.3 | 5 | -0.32 ± 0.07 | -0.16 ± 0.02 | -0.08 ± 0.02 | -0.04 ± 0.01 | -0.0030 ± 0.0008 | 0.0679 ± 0.0085 |
| c = L^-1/2, eta = 0.3 | 2 | -1.23 ± 0.30 | -0.68 ± 0.32 | -0.23 ± 0.26 | -0.01 ± 0.14 | 0.0004 ± 0.0027 | 0.0220 ± 0.0063 |
| c = L^-1/2, eta = 0.3 | 5 | -0.31 ± 0.14 | -0.20 ± 0.09 | -0.01 ± 0.01 | 0.05 ± 0.05 | 0.0040 ± 0.0050 | 0.0595 ± 0.0281 |
| c = eta = L^-1/2 (round 1) | 2 | -1.05 ± 0.26 | -0.95 ± 0.32 | -0.88 ± 0.22 | -0.88 ± 0.28 | -0.0019 ± 0.0005 | 0.0022 ± 0.0002 |
| c = eta = L^-1/2 (round 1) | 5 | -0.31 ± 0.13 | -0.30 ± 0.14 | -0.22 ± 0.15 | -0.26 ± 0.17 | -0.0026 ± 0.0008 | 0.0126 ± 0.0067 |

The c = L^-1/2, eta = 0.3 rows have sd as large as the mean at L >= 32: the sign there is not resolved, only the decay.

## What is noise, what was cut

- Q1: n >= 1024 has 3 seeds (A), 2 (B), 1 (E); n = 2048 one seed at L = 16; n = 4096 not run. C and D: one seed, coarse grid
  (11 and 9 points), n = 256 only, no bisection; their verdict rests mainly on round 1's own iterates. B = 1024 only for A and
  E, one seed. No like-for-like comparison of F with the T = 1 recursion (conventions differ); only the recursion's own map.
- Q2: 3 seeds, n = 512, L <= 64, eta = 0.3 as the single base lr; L = 128 not run, so 10 of 24 base L* values are
  extrapolations; no width scan in Q2; no null at the rho = 0 end beyond T = 0. The `rand` teacher draws labels independent
  of the input for both training and probe.
- Every r_xx, the rho values below 2e-3 at n = 512, and the sign of the cross term at c = L^-1/2 with depth-free eta are noise.
- The first-brief items (a)-(e) at c = c0/L were run before the refocus and are kept (Tables 2.5-2.8, TABLES2_FULL.md).
