# P77b referee scripts (never merged). Run: python referee/p77b/<script>.py (numpy, scipy).

Raw output, 2026-11-16:

```
## check_conditioner.py
(1)-(2) closed form vs exact vec conditioning, 200 cases incl. rank-deficient: max err 2.94e-13  [negative control: one-sided Y X^+ err 2.08]
(5)-(6) sequential == closed form after adaptive queries: max err 6.36e-13
(4) adaptive next query, standardised residual: mean -0.0074, var 0.9946, kurt 2.985 (N(0,1): 0, 1, 3; se var 0.0071)  [negative control without Pi_V^perp: var 0.3702]
inverse perturbation: max LHS/RHS over 20000 random cases 0.9995 (<= 1); G = I, G_n = I/2 attains both: 1.000, 1.000
CE constants, sup LHS/RHS found (must be <= 1): (7) ||r||/sqrt2 1.0000; (8) ||H||/(1/2) 1.0000; (9) Lip p/(1/2) 0.9584; (10) Lip H/(3/2) 0.1814 (so the sharp Lipschitz constant is about 0.272)
## check_hidden_sgd.py
finite laws, 40 random (S = N = 3, B = 2, exact enumeration). Ratios LHS/RHS (<= 1) and identity errors:
  r18 0.485, r19a 0.83, r19b 0.833, r20 0.128, r21 0.104, e22 6.11e-16, e23 1.11e-15
  adversarial (Nelder-Mead over the law, S = N = K = 2): r18 0.998, r20 0.922, r21 0.422
(26) tanh net K=3 m=6, R mean 0.0/m, eta 1.0m: |N_n| 0.0367 +- 0.0034 vs bound D_K M_T e_f2 8.93; (27) surrogate +0.00165 +- 0.0027; (28) e_f2^2 0.2698 vs K E Q / m 0.2717
(26) tanh net K=3 m=6, R mean 0.0/m, eta 3.0m: |N_n| 0.331 +- 0.024 vs bound D_K M_T e_f2 48.4; (27) surrogate -0.00528 +- 0.02; (28) e_f2^2 0.2831 vs K E Q / m 0.2844
(26) tanh net K=3 m=6, R mean 3.0/m, eta 1.0m: |N_n| 0.265 +- 0.005 vs bound D_K M_T e_f2 16.5; (27) surrogate -0.0193 +- 0.0018; (28) e_f2^2 2.2536 vs K E Q / m 0.2363
## check_relative.py
(44) sup |.|/(||G|| ||f||) 0.8041 <= sqrt2 = 1.4142;  (45) sup |.|/(||G||^2 ||f||) 0.3532 <= 3
(57) sup (tau-q1)/(3tau^2) 0.9995; (58) sup (3tau^2-q2)/(30tau^3) 0.9990; (60) sup |q2/(3 tau q1)-1|/(10 tau) 0.6993   (all <= 1; tau in [1e-4, 1/6])
(56) Q_D law, m=16 tau=0.312: KS p-value 0.183  [control with 5% scale error: p 1e-51]
--- attention: K=2 m=4 C_x=2.0 alpha=1.0 sigma_o=1.0
  (39) E r0'Gr0 0.4996+-0.0002 vs v_K 0.5000;  (40) E r0'GH0Gr0 0.37447+-0.00040 vs w_K(1+K/m) 0.37500  [control w_K(1+1/m) 0.31250, w_K 0.25000]
  (41) E tr G^2 3.4981 = M2 3.5000; E||G||^2 3.2208 <= M2;  (42) E||G||^4 23.493 <= M4 52.500
  (43) p=1: E Q^p||f||^2 1.75215+-0.00270 vs 1.75000
  (43) p=2: E Q^p||f||^2 3.00480+-0.00809 vs 3.00000
  (48) |A/(a^2 q1) - v_K| 0.1526 (se 0.00088) <= e_a 3.5  [ratio 0.044]
  (49) |B/(a^4 q2) - w_K(1+K/m)| 0.09063 (se 0.00075) <= e_b 30.74  [ratio 0.003]
  (50) |kappa/ref - 1| 0.1285 <= inf;  (51) |kappa/(ref(1+K/m)) - 1| 0.4190 <= inf
--- attention: K=5 m=8 C_x=1.0 alpha=1.0 sigma_o=1.0
  (39) E r0'Gr0 0.8002+-0.0003 vs v_K 0.8000;  (40) E r0'GH0Gr0 0.26013+-0.00017 vs w_K(1+K/m) 0.26000  [control w_K(1+1/m) 0.18000, w_K 0.16000]
  (41) E tr G^2 8.7481 = M2 8.7500; E||G||^2 5.8632 <= M2;  (42) E||G||^4 45.225 <= M4 830.156
  (43) p=1: E Q^p||f||^2 1.40590+-0.00133 vs 1.40625
  (43) p=2: E Q^p||f||^2 1.95244+-0.00291 vs 1.95312
  (48) |A/(a^2 q1) - v_K| 0.0667 (se 0.00053) <= e_a 4.961  [ratio 0.013]
  (49) |B/(a^4 q2) - w_K(1+K/m)| 0.006609 (se 0.00033) <= e_b 108  [ratio 0.000]
  (50) |kappa/ref - 1| 0.5381 <= inf;  (51) |kappa/(ref(1+K/m)) - 1| 0.0535 <= inf
--- attention: K=2 m=64 C_x=0.05 alpha=1.0 sigma_o=1.0
  (39) E r0'Gr0 0.5000+-0.0001 vs v_K 0.5000;  (40) E r0'GH0Gr0 0.25787+-0.00006 vs w_K(1+K/m) 0.25781  [control w_K(1+1/m) 0.25391, w_K 0.25000]
  (41) E tr G^2 2.0939 = M2 2.0938; E||G||^2 1.3640 <= M2;  (42) E||G||^4 2.017 <= M4 17.543
  (43) p=1: E Q^p||f||^2 0.03375+-0.00003 vs 0.03379
  (43) p=2: E Q^p||f||^2 0.03580+-0.00003 vs 0.03585
  (48) |A/(a^2 q1) - v_K| 0.004185 (se 0.00011) <= e_a 0.3762  [ratio 0.011]
  (49) |B/(a^4 q2) - w_K(1+K/m)| 0.0001366 (se 0.0001) <= e_b 2.343  [ratio 0.000]
  (50) |kappa/ref - 1| 0.0221 <= 41;  (51) |kappa/(ref(1+K/m)) - 1| 0.0088 <= 39.73
--- attention: K=2 m=128 C_x=0.0001 alpha=0.01 sigma_o=1.0
  (39) E r0'Gr0 0.4999+-0.0000 vs v_K 0.5000;  (40) E r0'GH0Gr0 0.25385+-0.00005 vs w_K(1+K/m) 0.25391  [control w_K(1+1/m) 0.25195, w_K 0.25000]
  (41) E tr G^2 2.0466 = M2 2.0469; E||G||^2 1.2461 <= M2;  (42) E||G||^4 1.619 <= M4 16.761
  (43) p=1: E Q^p||f||^2 0.00000+-0.00000 vs 0.00000
  (43) p=2: E Q^p||f||^2 0.00000+-0.00000 vs 0.00000
  (48) |A/(a^2 q1) - v_K| 1.383e-05 (se 6.3e-05) <= e_a 0.003591  [ratio 0.004]
  (49) |B/(a^4 q2) - w_K(1+K/m)| 1.319e-05 (se 6.5e-05) <= e_b 0.02188  [ratio 0.001]
  (50) |kappa/ref - 1| 0.0156 <= 0.1111;  (51) |kappa/(ref(1+K/m)) - 1| 0.0000 <= 0.09403
--- delta: K=2 m=128 C_x=0.0001 alpha=0.01 sigma_o=1.0
  (39) E r0'Gr0 0.4999+-0.0000 vs v_K 0.5000;  (40) E r0'GH0Gr0 0.25380+-0.00005 vs w_K(1+K/m) 0.25391  [control w_K(1+1/m) 0.25195, w_K 0.25000]
  (41) E tr G^2 2.0466 = M2 2.0469; E||G||^2 1.2461 <= M2;  (42) E||G||^4 1.619 <= M4 16.761
  (43) p=1: E Q^p||f||^2 0.00000+-0.00000 vs 0.00000
  (43) p=2: E Q^p||f||^2 0.00000+-0.00000 vs 0.00000
  (48) |A/(a^2 q1) - v_K| 0.000223 (se 0.0005) <= e_a 0.002536  [ratio 0.088]
  (49) |B/(a^4 q2) - w_K(1+K/m)| 0.000148 (se 0.0006) <= e_b 0.01543  [ratio 0.010]
  (50) |kappa/ref - 1| 0.0155 <= 0.08282;  (51) |kappa/(ref(1+K/m)) - 1| 0.0001 <= 0.06616
(61) |m A_D/(t0 v_K) - 1| 0.0062 <= 0.0109;  (62) |m^2 B_D/(3 t0^2 w_K) - 1| 0.0044 <= 0.0969
(64) |(kA/kD)/(eps m/(3 beta^2)) - 1| 0.0296 <= 0.2585 (Delta_A 0.111, Delta_D 0.083, tau 0.0020)
## check_rate.py
K=2 C_x=1.0 m=   8: m*dev_a +0.5148 (se 0.0019); m*dev_b -0.1496 (se 0.0021); sqrt(m)*dev_a +0.1820
K=2 C_x=1.0 m=  16: m*dev_a +0.5170 (se 0.0023); m*dev_b -0.0675 (se 0.0025); sqrt(m)*dev_a +0.1292
K=2 C_x=1.0 m=  32: m*dev_a +0.5088 (se 0.0031); m*dev_b -0.0335 (se 0.0032); sqrt(m)*dev_a +0.0899
K=2 C_x=1.0 m=  64: m*dev_a +0.5035 (se 0.0042); m*dev_b -0.0173 (se 0.0043); sqrt(m)*dev_a +0.0629
K=2 C_x=1.0 m= 128: m*dev_a +0.5155 (se 0.0058); m*dev_b +0.0052 (se 0.0059); sqrt(m)*dev_a +0.0456
K=4 C_x=1.0 m=   8: m*dev_a +0.5538 (se 0.0025); m*dev_b +0.0256 (se 0.0019); sqrt(m)*dev_a +0.1958
K=4 C_x=1.0 m=  16: m*dev_a +0.4730 (se 0.0032); m*dev_b +0.0243 (se 0.0021); sqrt(m)*dev_a +0.1183
K=4 C_x=1.0 m=  32: m*dev_a +0.4212 (se 0.0044); m*dev_b +0.0101 (se 0.0025); sqrt(m)*dev_a +0.0745
K=4 C_x=1.0 m=  64: m*dev_a +0.4042 (se 0.0061); m*dev_b +0.0084 (se 0.0033); sqrt(m)*dev_a +0.0505
K=4 C_x=1.0 m= 128: m*dev_a +0.3817 (se 0.0085); m*dev_b -0.0003 (se 0.0044); sqrt(m)*dev_a +0.0337
```
