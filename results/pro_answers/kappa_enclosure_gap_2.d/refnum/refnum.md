# refnum: reference numerics for gap 2 (pattern (15, 0), T = 64, D = 64, 4 heads)

All numbers NUMERICAL (floating point Monte Carlo, logs next to scripts in this directory). Run as
`python3 results/pro_answers/kappa_enclosure_gap_2.d/refnum/<script>.py ...` from the repo root; seeds fixed.
`ld.py` is a verbatim copy of `HARD_kappa_certificate.d/limit_direct/ld.py` (only a repo-root `sys.path` line added).

## 0. Findings first

1. **Bit-exact reproduction.** `ref_states.py <l> 400000 100 ld` reproduces every digit of `runs/p15q0c.log`
   (`ref_states_ld.log`): rho = 7.343e-4, 1.0996e-3, 1.6959e-3; |e|_F = 8.726e-3, 2.230e-2, 4.780e-2; theta = 0.4113,
   0.9373, 3.4283; lambda_min = 0.2793, 0.3560, 0.3820.
2. **The quoted e values mix two runs.** theta = 0.41, 0.94, 3.43 is the coverage run `p15q0c.log`; |e_C|_max = 7.3e-4,
   1.04e-3, 1.30e-3 and |e_C|_F = 8.7e-3, 2.0e-2, 3.2e-2 are from `p15q0.log` (no coverage, z = E Z + 3 se; there theta
   is only printed: 0.411, 0.791, 1.473). In the coverage run theta sqrt(E Z^2) is added to z, so it feeds e of the next
   layers: l2 rho 1.100e-3, |e|_F 2.230e-2; l3 1.696e-3, 4.780e-2. Layer 1 is identical in both (no z before it).
3. **RoPE bug in the reference (ld.heads).** The engine's `rotary` takes dim 1 as the sequence; `ld.heads` calls it on a
   (g, row, pos, h, c) tensor, so it rotates by the ROW index (S by 0, H by a constant angle that cancels in <q~, k~>):
   the reference kernel is **NoPE attention** (`referee/r1_rope_check.log`: A_ld equals NoPE weights to 5.0e-16 and differs from position-RoPE weights by 0.46; `validate_zsampler.log`: 0.52 against the position-RoPE sampler), while
   `ld.lipschitz_bound` rotates the D, g vectors back by position (inconsistent). The referee's `common.py`,
   `check_price.py`, kcalc and qcalc rotate by position (correct). `ld_rope.py` patches `ld.heads`; `ref_states.py ... rope`
   reruns the recursion with it. Effect (`rope_effect.log`): layer 0 unaffected (C^ = K_0 has zero within-row
   correlations, so rotations do not change the law); at layers 1-3 the SS kernel means differ by up to
   1.5e-3, 2.3e-3, 2.8e-3 (21, 43, 68 standard errors; > the kernel radius r_max = 9.5e-4 .. 6.9e-4); HS by <= 1.7e-4
   (<= 9 se). The derived quantities are almost unchanged (table 1). **I use the rope family for everything below**;
   the ld family exists only to reproduce the logged run.
4. **Z reading.** zsampler's Z is ld's reading of J (explicit, q and k-cross terms once, k-same term with its u<->v copy),
   which is the correct expansion of J (the referee's Price check). Gap 1's literal reading doubles the three u<->v
   symmetric terms: E Z_gap1 ~ 1.95 E Z (`zstats.log`). Gap 1's pathwise bounds stay valid for both; the numbers below
   use the ld reading.
5. **The true second-order remainder is a 1e-4 relative effect** (table 3): |Att(C^+Delta) - Att(C^) - J[Delta]| <=
   0.28 rho^2, i.e. <= 6e-4 of E Z1 entrywise, for every tested Delta in the box.

## 1. Reference states (task 1)

Files: `state_{ld,rope}_l{0..3}.pt` (keys: k, post_in, C (= C^), e (post radii with coverage), att_mean, att_var, r,
lam_min, rho, e_fro, alpha, theta, Z_mean, Z_var, Z2 (= E Z^2), Z_parts, z), `run_state_{ld,rope}.pt` (state after
MLP 3). N = 400000 kernel groups, N_J = 100 (as the reference). `state_summary_{ld,rope}.log`:

| layer | family | lambda_min(C^) | rho | \|e\|_F | SS+HH share of \|e\|_F^2 | alpha | theta | r max/mean | z max/mean |
|---|---|---|---|---|---|---|---|---|---|
| 1 | ld | 0.2793 | 7.3430e-4 | 8.7264e-3 | 0.853 | 0.0312 | 0.4113 | 9.48e-4/1.47e-4 | 7.77e-4/2.16e-4 |
| 2 | ld | 0.3560 | 1.0996e-3 | 2.2302e-2 | 0.944 | 0.0626 | 0.9373 | 7.84e-4/1.42e-4 | 1.82e-3/6.81e-4 |
| 3 | ld | 0.3820 | 1.6959e-3 | 4.7805e-2 | 0.978 | 0.1251 | 3.4283 | 6.88e-4/1.38e-4 | 6.69e-3/2.94e-3 |
| 1 | rope | 0.2793 | 7.3413e-4 | 8.7261e-3 | 0.853 | 0.0312 | 0.4113 | 9.51e-4/1.47e-4 | 7.69e-4/2.15e-4 |
| 2 | rope | 0.3561 | 1.1011e-3 | 2.2313e-2 | 0.944 | 0.0627 | 0.9375 | 7.88e-4/1.43e-4 | 1.82e-3/6.82e-4 |
| 3 | rope | 0.3823 | 1.6994e-3 | 4.7857e-2 | 0.978 | 0.1252 | 3.4315 | 6.93e-4/1.40e-4 | 6.72e-3/2.95e-3 |

theta ~ sqrt(160) alpha for small alpha (0.395, 0.793, 1.583 vs 0.411, 0.937, 3.43): the exp is already nonlinear at l3.

## 2. Z, Z1 at full size (task 2)

`zsampler.py` validated against `ld.lipschitz_bound` on identical samples (ld's eigen root and batch order, position
RoPE): max |Z_ld - Z_zs| = 2.2e-19, all three parts <= 5e-20, signed Price integrand 2.2e-19 (`validate_zsampler.log`).
Rope-state N_J = 100 means in `ref_states_rope.log` (2.763e-4, 2.758e-4, 2.494e-5 at l1 ...) agree with the 400-group
means below within their se. `zstats.py`, 400 groups per layer, 0.74 s/group (`zstats.log`); entrywise relative se of
E Z: max 1.1% (SS, HH), 2.5% (HS); mean 0.1-0.7%. Block mean / max over entries:

| l | block | E Z1 | E Z | sqrt(E Z^2) | E Z/e mean (e>0) | explicit T1 | law q (T2a+T2w) | law k (T3+T4, a+w) | widening share of E Z |
|---|---|---|---|---|---|---|---|---|---|
| 1 | SS | 2.756e-4 / 5.300e-4 | 2.763e-4 / 5.312e-4 | 2.767e-4 / 5.320e-4 | 1.71 | 2.564e-4 | 3.40e-6 | 1.64e-5 | 0.25% |
| 1 | HH | 2.758e-4 / 5.327e-4 | 2.765e-4 / 5.334e-4 | 2.769e-4 / 5.356e-4 | 1.71 | 2.566e-4 | 3.41e-6 | 1.65e-5 | 0.25% |
| 1 | HS | 2.442e-5 / 1.082e-4 | 2.498e-5 / 1.084e-4 | 2.539e-5 / 1.091e-4 | 0.48 | 2.338e-5 | 7.4e-8 | 1.53e-6 | 2.2% |
| 2 | SS | 6.582e-4 / 9.338e-4 | 6.607e-4 / 9.376e-4 | 6.611e-4 / 9.383e-4 | 1.45 | 6.127e-4 | 8.50e-6 | 3.95e-5 | 0.38% |
| 2 | HH | 6.570e-4 / 9.299e-4 | 6.595e-4 / 9.335e-4 | 6.599e-4 / 9.343e-4 | 1.44 | 6.120e-4 | 8.39e-6 | 3.91e-5 | 0.38% |
| 2 | HS | 3.718e-5 / 1.580e-4 | 3.911e-5 / 1.588e-4 | 3.967e-5 / 1.596e-4 | 3.15 | 3.505e-5 | 1.1e-7 | 3.95e-6 | 4.9% |
| 3 | SS | 1.264e-3 / 1.499e-3 | 1.272e-3 / 1.509e-3 | 1.272e-3 / 1.509e-3 | 1.24 | 1.177e-3 | 1.72e-5 | 7.79e-5 | 0.61% |
| 3 | HH | 1.266e-3 / 1.502e-3 | 1.274e-3 / 1.513e-3 | 1.275e-3 / 1.513e-3 | 1.24 | 1.178e-3 | 1.74e-5 | 7.86e-5 | 0.61% |
| 3 | HS | 4.892e-5 / 2.063e-4 | 5.460e-5 / 2.087e-4 | 5.525e-5 / 2.100e-4 | 2.04 | 4.519e-5 | 1.7e-7 | 9.18e-6 | 10.4% |

Law/explicit = 7.7-8.1% (SS, HH), 6.9-21% (HS). sqrt(E Z^2)/E Z = 1.0003-1.015: Z barely fluctuates. The k-same
term T4 dominates the law part (T4a = 1.35e-5 of 1.64e-5 at l1 SS). E Z/e > 1 within rows because Z_uv averages e over
the causal rectangle a <= u, b <= v and e is largest at early positions. In HS (mean 0.48 at l1; >1 at l2, l3 where the
HS e has zeros outside [15, 31] x [0, 31] that Z does not have) the widenings rho = max e are large relative to the
local e: 10% of E Z at l3.

## 3. True second-order remainder (task 3)

`remainder.py`, common random numbers X_s = chol(C_s) xi, J by forward-mode AD along s -> chol(C^ + s Delta) (checked
against per-sample central differences to 1.6e-12), 20000 groups per layer (`remainder.log`). Delta in {+e, -e, 4 random
symmetric sign patterns times e}; every C^ + Delta is a correlation matrix (diag 1 to 1e-12, lambda_min >= 0.2787).
R = Att(C^+Delta) - Att(C^) - J(C^)[Delta]; max over the six Delta and over entries of the block, se of R entries
<= 4.4e-9:

| l | rho^2 | SS max\|R\| (/rho^2) | HH max\|R\| (/rho^2) | HS max\|R\| (/rho^2) | max\|R\|/E Z1 entrywise SS / HS | mean\|R\|/mean E Z1 |
|---|---|---|---|---|---|---|
| 1 | 5.39e-7 | 8.80e-8 (0.163) | 5.78e-8 (0.107) | 2.65e-9 (0.005) | 1.7e-4 / 7.4e-5 | <= 3.5e-5 |
| 2 | 1.21e-6 | 2.94e-7 (0.243) | 2.45e-7 (0.202) | 7.9e-9 (0.007) | 3.5e-4 / 2.4e-4 | <= 5.4e-5 |
| 3 | 2.89e-6 | 7.97e-7 (0.276) | 7.89e-7 (0.273) | 2.16e-8 (0.007) | 5.9e-4 / 4.0e-4 | <= 7.8e-5 |

R(+e) = S2/2 to 3e-10 (S2 the CRN second difference), so R is the second-order term (Phi''(0)/2) itself. Random sign
patterns give 2-3x the +-e remainder. **Best possible second-order bound buys a 1e-4..6e-4 relative term**: any valid
(1/2) E Z2 must be >= these |R|; the kcalc + qcalc functionals are 3.4-130x above them (section 6).

## 4. Cost model (task 4)

`costmodel.py`: the radius recursion with centres, kernel variances and Z moments of a saved run held fixed;
r(N) = Maurer-Pontil with the saved V_N; E Z1(e) scaled blockwise by mean e / mean e_ref (exact if e keeps its shape in
a block, Z1 being linear in e); degree-2 parts scaled by s * rho/rho_ref. **Validation** (`costmodel_ld.log`): with the
ld states it reproduces the coverage run (|e|_F 8.726e-3, 2.230e-2, 4.780e-2, theta 0.411/0.937/3.428, a_out radius
1.108e-4 vs logged 1.107e-4) and predicts the independent no-coverage run p15q0.log (other seeds): |e|_F 8.726e-3,
1.959e-2, 3.217e-2 vs logged 8.727e-3, 1.959e-2, 3.232e-2; theta 0.411/0.791/1.462 vs 0.411/0.791/1.473; a_out radius
5.79e-5 vs 5.77e-5.

**Reconstructing "theta <= 0.1 needs ~4e7".** theta(alpha) <= 0.1 iff alpha <= alpha* = sqrt(ln 1.01/(160 + ln 1.01))
= 7.886e-3. |e|_F at layer 3 is 97.8% within-row (universal) blocks. In the no-coverage run alpha_3 = 3.232e-2/0.382 =
0.0846; assuming |e|_F ∝ N^-1/2 gives N = 4e5 (0.0846/7.886e-3)^2 = 4.6e7: that is the claim. It overestimates: r =
sqrt(2 V L/N) + 7 W L/(3(N-1)) with W = 1 on every within-row entry, and the 1/N range term is 41-43% of the SS
r at N = 4e5 (`r_split.log`), so e falls faster than N^-1/2. The model gives **theta <= 0.1 at every layer from
N = 1.96e7** (exact Z means; `costmodel_phase2.log`, `costmodel_ld.log`: theta_3 = 0.099 at 2e7).
Kernel cost 0.57-0.8 ms per group per layer (ref logs), so 2e7 groups = 3-4.5 h per layer single-threaded.

Scaling model (small alpha): |e|_F(N) ~ a N^-1/2 + b N^-1 (both from r, with the z + MLP feedback linear), theta ~
12.65 |e|_F/lambda_min ∝ N^-1/2, rho ∝ N^-1/2. For a rule z = E Z1 + (1/2)(c_a + theta c_b) rho^2 the second-order /
first-order ratio in block B is (c_a + theta c_b) rho / (2 kappa_B), kappa_B = mean_B E Z1 / rho (l3: 0.744 SS, 0.0288
HS; l1: 0.375 SS, 0.0333 HS). It is <= 0.1 when N >= N0 [(c_a + theta0 c_b) rho0 / (0.2 kappa_B)]^2 for the c_a part
(N ∝ c_a^2) and N ∝ c_b for the theta part (theta rho ∝ 1/N). Because a pathwise rho^2 is uniform over entries while
E Z1 is 25x smaller in HS, any rho-uniform second-order term is ~25^2 = 600x more expensive in HS than in SS.

### 4a. Parametric (c_a, c_b) table

`costmodel_rope.log` (rope states; z = E Z1 + (1/2)(c_a + theta c_b) rho^2 with pathwise V1 = c_a rho^2,
sqrt V2 = c_b rho^2; smallest N with second-order <= 10% of the block-mean U1 at every layer, and with the a_out
propagated radius <= 5%, 1% of the centre 2.25e-3; the search starts at 1e4, so 2.1e4 means "always"):

| c_a, c_b | 2nd <= 10% SS | 2nd <= 10% HS | a_out 5% | a_out 1% |
|---|---|---|---|---|
| 0, 0 | (always) | (always) | 1.79e5 | 1.22e6 |
| 1, 1 | 1.15e5 | 2.45e5 | 1.87e5 | 1.24e6 |
| 10, 0 | 2.2e4 | 2.53e6 | 1.95e5 | 1.27e6 |
| 0, 10 | 1.82e5 | 8.94e5 | 2.14e5 | 1.24e6 |
| 10, 10 | 1.92e5 | 4.39e6 | 2.26e5 | 1.30e6 |
| 100, 0 | 3.77e5 | 6.04e8 | 3.08e5 | 1.75e6 |
| 0, 100 | 5.00e5 | 8.39e6 | 3.38e5 | 1.41e6 |
| 100, 100 | 9.69e5 | 6.21e8 | 4.26e5 | 1.90e6 |
| 1e3, 1e3 | 7.99e7 | never (< 1e10) | 1.78e6 | 6.76e6 |
| 1e4, 1e4 | 8.28e9 | never | 1.67e7 | 5.62e7 |

Old rule on the rope states (exact means): theta <= 0.1 at every layer from N = 1.96e7; a_out 5% at 3.98e5, 1% at
1.51e6. With c_a = c_b <= 100 the a_out targets cost at most 1.6x the first-order-only N; c >= 1e3 is worse than the
old rule. HS is the binding block for every c_a > 0 (pathwise rho^2 is not entry-adapted).

### 4b. What dominates once theta is harmless

With the first-order-only rule (c = 0): a_out radius 8.6% at N = 1e5, 2.5% at 4e5, 1.2% at 1e6, 0.42% at 4e6
(`costmodel_ld.log`), i.e. 5% at N ~ 1.8e5 and 1% at N ~ 1.2e6 (rope, section 6). The kernel at 1.2e6 costs
~15 min per layer. The **N_J >= 21240 groups of gap 1(e)** (range term 7 B L/(3(N_J - 1)) <= 0.05 rho with the
entry-independent B = 26 rho + 56 rho^2) cost 21240 x 0.74 s = 4.4 h per layer: once theta is harmless, the sampled
first-order functional's a-priori range term, not the kernel and not theta, dominates. It also is loose where it matters:
0.05 rho is 13% of mean E Z1 in SS (kappa = 0.375 at l1) but 150% in HS (kappa = 0.033). An entry-adapted range
(B_uv from e near (u, v)) would remove both.

## 5. API (task 5)

`zsampler.py`: `sample_X(C, n, gen, root=None, batch=None) -> q (n,4,64,64), k (n,64,64)`; `weights(q, k)` (A, q~, k~,
norms); `F(q, k, M)`; `Z_parts(q, k, C, e, rho=None, signed=False)` -> per-sample (n,64,64) parts T1, T2a, T2w, T3a, T3w,
T4a, T4w; `Z1`, `Z`, `Z_gap1`. kcalc/qcalc take q[i] (4,64,64), k[i] (64,64), row length r = 32; their A agrees with
zsampler's to 6e-16. Harness for any `Z2(q, k, C, e, r[, uv, w])`: `z2_harness.py <module> <state> <n> [u,v ...]`
(self-test `z2_harness_selftest.log`). Affordable: ~10 min per layer per run, so 1 s/sample buys 600 samples (rel se
~0.5% for these low-variance functionals), 10 s/sample 60 samples (rel se 2-4% on entries; enough for point estimates,
not for certified bounds, see 6c).

## 6. Phase 2: kcalc + qcalc second-order functionals at the rope states

`phase2.py`, 50 groups per layer (11.7 s/group: Z2_K rho 5.6 s, Z2_K entry 4.8 s, Z2_Q 0.6 s, Z 0.7 s;
`phase2_run.log`, `phase2.log`). E Z1, E Z from the 400-group zmoments (the 50-group values agree). Z2_rho = Z2_K(widen
rho) + Z2_Q, Z2_entry = Z2_K(widen entry) + Z2_Q. Relative se of E Z2 entries: <= 3.4% (rho), <= 10% (entry); Z2_Q alone
has entries with a single nonzero sample (rel se 1.0) but is <= 15% of Z2. sqrt(E Z2^2)/E Z2 = 1.00-1.02.
V1* = 300.9-301.6 rho^2. **Point estimates, not certified bounds.** Block mean/max:

| l | block | E Z2_K rho | E Z2_K entry | E Z2_Q | E Z2_rho (/rho^2 mean/max) | E Z2_entry (/rho^2) | V1* |
|---|---|---|---|---|---|---|---|
| 1 | SS | 1.31e-6 / 5.13e-6 | 4.43e-7 / 2.47e-6 | 9.9e-8 / 5.4e-7 | 1.41e-6 / 5.13e-6 (2.6/9.5) | 5.42e-7 / 2.47e-6 (1.0/4.6) | 1.62e-4 |
| 1 | HH | 1.32e-6 / 5.27e-6 | 4.48e-7 / 2.51e-6 | 1.0e-7 / 5.6e-7 | 1.42e-6 / 5.27e-6 (2.6/9.8) | 5.48e-7 / 2.51e-6 (1.0/4.7) | 1.62e-4 |
| 1 | HS | 1.06e-6 / 1.89e-6 | 2.85e-8 / 1.26e-7 | 6.9e-9 / 2.1e-8 | 1.07e-6 / 1.89e-6 (2.0/3.5) | 3.54e-8 / 1.44e-7 (0.07/0.27) | 1.62e-4 |
| 2 | SS | 4.93e-6 / 1.45e-5 | 2.50e-6 / 8.35e-6 | 6.4e-7 / 1.9e-6 | 5.57e-6 / 1.45e-5 (4.6/12.0) | 3.13e-6 / 8.35e-6 (2.6/6.9) | 3.65e-4 |
| 2 | HH | 4.90e-6 / 1.46e-5 | 2.48e-6 / 8.32e-6 | 6.3e-7 / 2.0e-6 | 5.54e-6 / 1.46e-5 (4.6/12.0) | 3.11e-6 / 8.32e-6 (2.6/6.9) | 3.65e-4 |
| 2 | HS | 3.79e-6 / 5.37e-6 | 1.10e-7 / 4.05e-7 | 1.7e-8 / 5.0e-8 | 3.81e-6 / 5.37e-6 (3.1/4.4) | 1.27e-7 / 4.54e-7 (0.10/0.37) | 3.65e-4 |
| 3 | SS | 1.51e-5 / 3.66e-5 | 9.33e-6 / 2.31e-5 | 2.7e-6 / 5.5e-6 | 1.78e-5 / 3.66e-5 (6.2/12.7) | 1.20e-5 / 2.31e-5 (4.2/8.0) | 8.71e-4 |
| 3 | HH | 1.50e-5 / 3.54e-5 | 9.30e-6 / 2.24e-5 | 2.7e-6 / 5.5e-6 | 1.77e-5 / 3.54e-5 (6.1/12.2) | 1.20e-5 / 2.24e-5 (4.2/7.8) | 8.71e-4 |
| 3 | HS | 1.12e-5 / 1.38e-5 | 3.07e-7 / 1.04e-6 | 3.0e-8 / 9.5e-8 | 1.13e-5 / 1.38e-5 (3.9/4.8) | 3.38e-7 / 1.13e-6 (0.12/0.39) | 8.71e-4 |

Sanity (not a proof): min over entries of (1/2) E Z2 / max|R| (6 tested Delta, section 3) = 6.1-15 (rho widening, SS/HH),
86-132 (HS); 3.4-8.6 (entry widening). No tested Delta violates the bound.

### 6a. Tube increments (point estimates; mean / max over the block)

z_old = E Z + theta sqrt(E Z^2); z_sampled = E Z1 + (1/2)(E Z2 + theta sqrt(E Z2^2)); z_analytic = E Z1 + V1*/2.
Excess = (block mean of z - block mean of E Z1) / block mean of E Z1.

| l | block | E Z1 | z_old (excess) | z_sampled rho (excess) | z_sampled entry (excess) | z_analytic (excess) |
|---|---|---|---|---|---|---|
| 1 | SS | 2.756e-4 / 5.300e-4 | 3.90e-4 / 7.50e-4 (0.415) | 2.77e-4 / 5.32e-4 (0.0036) | 2.76e-4 / 5.31e-4 (0.0014) | 3.57e-4 / 6.11e-4 (0.294) |
| 1 | HS | 2.442e-5 / 1.082e-4 | 3.54e-5 / 1.53e-4 (0.450) | 2.52e-5 / 1.09e-4 (0.031) | 2.45e-5 / 1.08e-4 (0.0010) | 1.06e-4 / 1.89e-4 (3.32) |
| 2 | SS | 6.582e-4 / 9.338e-4 | 1.28e-3 / 1.82e-3 (0.946) | 6.64e-4 / 9.44e-4 (0.0082) | 6.61e-4 / 9.40e-4 (0.0046) | 8.41e-4 / 1.12e-3 (0.277) |
| 2 | HS | 3.718e-5 / 1.580e-4 | 7.63e-5 / 3.08e-4 (1.052) | 4.09e-5 / 1.60e-4 (0.099) | 3.73e-5 / 1.58e-4 (0.0033) | 2.20e-4 / 3.41e-4 (4.91) |
| 3 | SS | 1.264e-3 / 1.499e-3 | 5.64e-3 / 6.69e-3 (3.460) | 1.30e-3 / 1.56e-3 (0.031) | 1.29e-3 / 1.54e-3 (0.021) | 1.70e-3 / 1.93e-3 (0.345) |
| 3 | HS | 4.892e-5 / 2.063e-4 | 2.44e-4 / 9.29e-4 (3.992) | 7.39e-5 / 2.18e-4 (0.511) | 4.97e-5 / 2.08e-4 (0.016) | 4.84e-4 / 6.42e-4 (8.90) |

(HH equals SS to the digits shown up to +-0.3%; `phase2.log`.)

**Where the analytic rule is worse than the old one: the HS block at every layer** (excess 3.3, 4.9, 8.9 against 0.45,
1.05, 3.99), and also its block max at l1-l2. Cause: V1* is uniform, ∝ rho^2 with rho = max e taken from the within-row
blocks, while HS has E Z1 ~ 0.03 rho. In SS/HH the analytic rule beats the old one from layer 2 on (0.28 vs 0.95) and is
close at layer 1 (0.29 vs 0.42). The sampled rule with entry widening is uniformly best (excess <= 2.1%).

### 6b. Cost model with these constants (`costmodel_phase2.log`, rope states)

Smallest N (kernel groups per layer) for excess <= 10% at every layer, per block, and for a_out radius <= 5%, 1%:

| rule | SS | HH | HS | a_out 5% | a_out 1% | a_out radius at N = 4e5 |
|---|---|---|---|---|---|---|
| old (exact means; theta <= 0.1 needs 1.96e7) | 1.99e7 | 1.99e7 | 2.40e7 | 3.98e5 | 1.51e6 | 4.80% |
| sampled, rho widening | 1.63e5 | 1.63e5 | 7.81e5 | 2.05e5 | 1.24e6 | 2.57% |
| sampled, entry widening | 1.47e5 | 1.47e5 | 1.39e5 | 1.82e5 | 1.22e6 | 2.48% |
| analytic V1* | 5.75e6 | 5.75e6 | 5.83e9 | 5.35e5 | 2.78e6 | 6.85% |

So "theta <= 0.1 needs about 4e7" becomes (i) 2.0e7 for the same old rule once the 1/N range term is modelled
(the 4e7 is a pure N^-1/2 extrapolation), (ii) irrelevant for the sampled Taylor rule: theta multiplies E Z2 ~ 1e-2
E Z1, so the coverage term is below 10% already at N ~ 1.5e5 (entry widening; 7.8e5 for HS with rho widening), 100x
fewer groups. The a_out targets are then set by first order alone (5%: ~1.8e5, 1%: ~1.2e6). The analytic rule needs no
sampling of Z2 but its HS term never becomes small at affordable N (5.8e9); it still reaches a_out 1% at 2.8e6 because
a_out is driven mainly by the within-row blocks.

### 6c. Cost of a certified bound for E Z2 (8 s per sample)

Model: Maurer-Pontil with range B2 = b rho^2 (b = a proved pathwise bound of Z2 on G; b is not given to me, I use
b = 300, the size of V1*/rho^2, as an ASSUMPTION), L = ln(2/delta) = 17.5 (gap 1's delta). The range term in z is
(1/2) 7 b rho^2 L/(3 N2); it is <= 10% of U1 = kappa_B rho when N2 >= 11.67 b rho L/kappa_B.
- SS/HH, l3 (rho = 1.70e-3, kappa = 0.744): N2 >= 140, i.e. 19 min per layer at 8 s/sample.
- HS, l3 (kappa = 0.0288): N2 >= 3600, i.e. 8 h per layer (or an entry-adapted range).
- theta sqrt(E Z2^2) needs the same for E Z2^2 (range b^2 rho^4): same order.
A relative 10% CI on E Z2 itself (not needed) would cost N2 ~ 7 b L/(0.3 E Z2/rho^2) = 2.0e4 samples at E Z2/rho^2 = 6 (l3 SS), 45 h.
Compared with gap 1's N_J = 21240 groups for Z (4.4 h per layer), the certified sampled second order is cheap in
SS/HH and comparable in HS.

## 7. Did not reproduce / caveats

- Nothing in the logs failed to reproduce (bit-exact, section 0.1). The problem statement's e values belong to the
  no-coverage run (0.2). The reference run computes NoPE attention (0.3).
- The cost model is a model (fixed centres and V_N, blockwise linear scaling of Z1); validated against the
  independent no-coverage run to 0.5% in |e|_F and a_out radius.
- `price_check.py` (Price integrand of zsampler/ld vs pathwise AD derivative at full size, position RoPE, l1 state,
  200 groups, same samples): delta = +e: rms z 1.10, max |z| 3.62 over 1598 entries; random signs: rms 0.997, max 3.35
  (`price_check.log`). Consistent with zero difference: J's Price form holds at T = 64.
- Section 6 numbers are point estimates from 50 samples; the analytic V1* constants are the orchestrator's.
