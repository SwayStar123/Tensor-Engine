# H1_a: when do a group's updates add coherently over the decay memory?

Read: `decay_reading.py`, `step_correlation.py`, claim `weight_decay_equilibrium` (d), `DECAY_EQUILIBRIUM`,
`DECAY_STEP_STATIONARITY`, `audit.md`, `docs/papers/mccandlish.md` (l.22: "the simplified scale is
B_simple = tr(Sigma)/|G|^2 [tex:185-194]", under H ~ I). Nothing run. Paper rules are not restated from memory.
Labels: PROVED (derivation given), DERIVED-UA (under a named approximation), CONJECTURE.

## 0. Setup and notation

Coupled decay `W_{t+1} = a W_t - eta u_t`, `a = 1 - c`, `c = eta wd = lr wd`, `N = 1/c`. Updates `u_t = m_t + e_t`,
`m_t = E u_t` (mean over minibatch noise, an unconditional expectation), `e_t` the fluctuation.
`V_t = E|e_t|^2`, `U^2 = |m|^2 + V`. Mean share `s = |m|^2 / U^2`; `r_u = |m|^2/V = s/(1-s)`.
Per-step gradient SNR `r_step = B |P mu|^2 / tr(P Sigma P) = B / B_simple^P`, where `g = mu + xi`,
`Cov xi = Sigma/B`, `P` the (frozen) preconditioner; `P = I` gives McCandlish's `B_simple = tr Sigma / |G|^2`.
Momentum filter taps `h_k` on `g`: `H = sum h_k`, `h2 = sum h_k^2`, `rho_d = sum_k h_k h_{k+d} / h2` (the engine's
`Filter.autocorrelation`). Fluctuation coherence factor
`K_fl(a) = 1 + 2 sum_{d>=1} a^d c_fl(d)` (`c_fl` the fluctuation autocorrelation); `K_fl(1) = H^2/h2` for a linear filter.
Mean-correlation factor `K_lam(a) = 1 + 2 sum_{d>=1} a^d lam(d)`, `lam(d) = <m_t, m_{t+d}> / |m|^2` (`lam == 1`
for a constant mean: `K_lam = (1+a)/(1-a) = 2N - 1`).
Hypotheses used below (named where they enter):
H1 stationarity: `m`, `V`, `Cov` Toeplitz at lags (claim (d)'s Toeplitz hypothesis, `DECAY_STEP_STATIONARITY`).
H2 `E<W_0, u_j> = 0` and `t >> N` (init remnant gone). H3 `0 < c < 1`, `c -> 0` along the scaling family.
H4 linear update given a frozen preconditioner (SGD, heavy ball, EMA, Adam with settled `v`).
H5 gradient noise Gaussian per coordinate (minibatch CLT) for the sign family.

## 1. Definitions

**Exact split (PROVED, any non-stationary u, H2 only).** `W_t - a^t W_0 = -eta sum_p a^{t-1-p} u_p`, so
`E|W_t - a^t W_0|^2 = |M_t|^2 + Var_t` with `M_t = -eta sum_p a^{t-1-p} m_p` (the *learned mean*) and
`Var_t = eta^2 sum_{p,q} a^{2t-2-p-q} E<e_p, e_q>` (the *learned spread*). Mean/variance is exact: `E|X|^2 = |EX|^2 + Var X`.

**Stationary identity (PROVED, needs only E W stationary).** `E W_{t+1} = a E W_t - eta m` gives
`m = -wd * E W` (the "mean step balances decay"). Hence `s = (wd |E W| / U)^2`: the mean share is the squared ratio of
the weights' mean to the box `eta U / c = U / wd`. Coherence is a statement about `|E W|` vs the box, not about u alone.

**Definition (regimes).** Let `Q := |M|^2 / Var` (mean-to-spread ratio of the learned part) and `s` as above, along a
family X (`c = c(X) -> 0`). Three nested conditions:
- *Diffusive*: `Q = O(1)` is not met from above, i.e. `Q -> 0` or `Theta(1)` crossover with `K_a = Theta(1)`;
  precisely `s K_lam(a) = O(1)` (equivalently `s = O(c)` for `lam == 1`). Learned part `~ eta U sqrt(K_fl/(2c))`.
- *Mean-dominated (the "intermediate" and coherent regimes)*: `Q -> infinity`. Learned part `~ eta |m| / c = box sqrt(s)`.
  `K_a ~ s K_lam(a)`, between `Theta(1)` and `Theta(1/c)`.
- *Coherent step*: mean-dominated and `s = Theta(1)`; then `K_a (1-a) = Theta(1)` and the box `eta U/c` is attained
  within a constant. The *intermediate* regime is `Q -> infinity`, `s -> 0`: `K_a (1-a) -> 0` yet `K_a -> infinity`.

**Consistency with the engine texts (DERIVED).** `DECAY_EQUILIBRIUM` (K_a = Theta(1)) is exactly the diffusive side:
by Theorem 1 below `K_a = Theta(1)` iff `s K_lam = O(1)`, i.e. the mean contributes `O(1)` to the radius's `1/(1-a^2)`.
`DECAY_FIXED_POINT` says "a coherent mean step of size U", K_a = (1+a)/(1-a). That is the `s = 1` case. What the fixed-point
reading actually needs is weaker: (A) `Q -> infinity` and (B) `s` X-invariant, because the learned part is `box * sqrt(s)`
and the reading holds `box` fixed. The general mean-dominated K_a is `2s/c` (not `2/c`). I recommend the premise be restated
as (A)+(B) (Section 6). Also `DECAY_EQUILIBRIUM` is not a statement about u at a lag: with a mean the "O(sqrt(1-a))
c_eff" criterion is the same inequality as `s = O(c)`.

## 2. Stationary theorem (SGD, momentum, Adam with frozen P)

**Theorem 1 (PROVED, H1-H3).** For u with mean m and fluctuation correlations,
`K_a = s K_lam(a) + (1-s) K_fl(a)`; for `lam == 1` this is `s (1+a)/(1-a) + (1-s) K_fl(a)`.
Proof. `C(d) = E<u_t,u_{t+d}>/U^2 = (|m|^2 lam(d) + V c_fl(d))/U^2` for `d >= 1`. Insert into `K_a = 1 + 2 sum a^d C(d)`
and use `1 = s + (1-s)`: `K_a = s(1 + 2 sum a^d lam(d)) + (1-s)(1 + 2 sum a^d c_fl(d))`. QED.
Checks: constant step `s = 1`: `(1+a)/(1-a)`. i.i.d. zero-mean `s = 0`, `K_fl = 1`: 1. Claim (d)'s example, i.i.d. uniform on
`{0,2}` under SGD: `s = 1/2`, `K_fl = 1`, `K_a = (1+a)/(2(1-a)) + 1/2 = 1/(1-a)`. Agrees with the claim text. The engine's
docstring "a mean adds a lag-independent rho_d" is the same fact (`rho = mu^2/E g^2 = s`).

**Theorem 2 (PROVED; H4).** Linear step `u_t = P sum_k h_k g_{t-k}`, `g = mu + xi`, `xi` i.i.d. `Cov = Sigma/B`. Then
`m = H P mu`, `V = h2 tr(P Sigma P)/B`, `c_fl(d) = rho_d`, so
- `r_u = r_step K_fl(1)`, `K_fl(1) = H^2/h2` (momentum multiplies the SNR);
- `K_fl(a) = sum_{d in Z} a^{|d|} rho_d`; EMA `h_k = (1-beta) beta^k`: `K_fl(a) = (1+a beta)/(1-a beta)`, `K_fl(1) = (1+beta)/(1-beta)`;
  heavy ball `h_k = beta^k` has the same `rho_d`;
- `K_a = s(1+a)/(1-a) + (1-s) K_fl(a)`, `s = r_u/(1+r_u)`;
- radius: `R^2 = eta^2 U^2 K_a/(1-a^2)`, learned mean `|M| = eta |m| / c`.
Proof: `E u = H P mu`; `Cov(u_t,u_{t+d}) = (sum_k h_k h_{k+d}) P Sigma P / B`, trace gives `V rho_d`. Invariance under positive
rescaling of u (lr multipliers, Adam's overall scale) is why only `r_u` and `rho_d` enter.

**Theorem 3 (phase boundary, PROVED, H4, stationary mean).**
`Q = |M|^2/Var = r_u (1+a) / ((1-a) K_fl(a)) = r_step * K_fl(1)(1+a) / ((1-a) K_fl(a))`.
So `Q >= 1` iff `r_step >= r* := (1-a) K_fl(a) / ((1+a) K_fl(1))`. Exact constants:
- SGD (`h = delta_0`, `K_fl == 1`): `r* = (1-a)/(1+a) = c/(2-c)`.
- EMA/heavy ball, `b = 1-beta`: `r* = (1-a)(1-beta)(1+a beta) / ((1+a)(1+beta)(1-a beta))`. For `c, b << 1`:
  `r* = c b / (2 (c + b - c b)) = 1 / (2 (N + N_beta - 1))`, `N_beta = 1/(1-beta)`.
- Regimes by `Q`: diffusive `Q << 1`, mean-dominated `Q >> 1`, in terms of the engine's `K_a`: diffusive iff
  `s K_lam = O(1)`. Coherent *step* (`s = Theta(1)`) iff `r_u = Theta(1)` iff `B/B_simple^P = Theta(1/K_fl(1)) = Theta(1-beta)`.

**Corollary (B_simple form; corrects the proposed statement).** `Q >= 1` iff `2 B (N + N_beta - 1) >= B_simple^P`:
*the samples in the decay memory plus the momentum memory, times 2, must exceed the simple noise scale.* The proposed
"coherent iff B/(lr wd) exceeds B_simple" is right up to (i) the factor 2 (= `(1+a)/(1-a) = 2N - 1`), (ii) momentum memory
adds to `N` (when `1-beta >> c` it is negligible, when `1-beta << c` it dominates: the longer memory sets the averaging).
It characterises mean-*dominated* radius (A), not a coherent *step*, which needs the much stronger `B >~ B_simple (1-beta)/2`
(momentum memory alone). Between the two thresholds the regime is the intermediate one.

**Adam, settled v (H4 + frozen v; DERIVED-UA).** `u = (filter g)/sqrt(v)`, `v_i = mu_i^2 + Sigma_ii/B`. Let `p_i = mu_i^2/v_i
= B/(B + B_i)`, `B_i = Sigma_ii/mu_i^2` (per-coordinate simple noise scale). Then
`r_step^P = sum_i p_i / sum_i (1 - p_i)`, `B_simple^P = tr(P Sigma P)/|P mu|^2`. Per-coordinate `Q_i` as in Theorem 3.
Eps: `P_i = 1/(sqrt(v_i) + eps)` reweights coordinates only. The correction from `v` responding to the current gradient is
relative `O(sqrt(1-beta2))` (kurtosis-of-v argument; not proved). The group's `R^2 = sum_i R_i^2` is dominated by its most
coherent coordinates: a fraction `q` of coordinates with `s_i = Theta(1)` gives `K_a >= q (1+a)/(1-a)`, so the group's
`K_a = Theta(1)` fails already for `q >~ c`. K_a is the wrong object for a group with heterogeneous SNR; the engine's
group-level flag silently averages over this (counterexample list).

## 3. Sign family (sign descent, Lion, Adam with beta2 -> 0)

Per coordinate; `c_t = sum_k h_k g_{t-k}` (sign descent `h = delta_0`; Lion: `h_0 = 1-beta1`,
`h_k = beta1 (1-beta2) beta2^{k-1}`, `H = 1`), `u = sign(c_t)`. Under H5 `c_t ~ N(mu, S^2)`, `S = sigma h2^{1/2}/sqrt(B)`,
standardised `kappa = mu/S`, successive `c` jointly Gaussian with correlation `rho_d`.

**Theorem 4 (PROVED given H5, stationary i.i.d. gradients).** With `Phi` the normal cdf:
- `m = erf(kappa/sqrt 2) = 2 Phi(kappa) - 1`, `U^2 = 1`, `s = m^2`, `V = 1 - m^2`.
- Fluctuation covariance at lag d: `F(rho) = 4 phi(kappa)^2 sum_{k>=1} rho^k He_{k-1}(kappa)^2 / k!`, evaluated at `rho_d`.
  Proof: `f(x) = sign(kappa + x)`. Stein's identity gives `E f He_k = E f^{(k)} = 2 He_{k-1}(-kappa) phi(kappa)`. Mehler:
  `E[f(X) f(Y)] = sum_k rho^k (E f He_k)^2 / k!`, whose `k = 0` term is `m^2`. QED.
  At `kappa = 0`: `(2/pi) arcsin rho` (series check against `(2j-1)!!^2/(2j+1)!`), the engine's zero-mean map.
- `K_a = 1 + 2 s a/(1-a) + 2 sum_{d>=1} a^d F(rho_d)`. With `beta1 = 0` (sign descent) `rho_d = 0` for `d >= 1`, so
  `K_a = 1 + 2 s a/(1-a)`, exact.
- Boundary: `Q = s(1+a) / ((1-a)(1-s) K_fl^sign)`, `K_fl^sign = 1 + 2 sum a^d F(rho_d)/(1-s)`. Small `kappa`: `m^2 ~ 2 kappa^2/pi`
  so `s ~ (2/pi) r_u`: sign descent's threshold is `r_step >= (pi/4) c` against Adam-frozen's `r_step >= c/2`, a factor `pi/2`
  more demanding (a sign step keeps only `2/pi` of the mean's energy). Large `kappa`: `s -> 1` like `1 - O(e^{-kappa^2/2}/kappa)`,
  so saturation is abrupt: a sign family flips from diffusive to constant steps over `kappa ~ 1`.
- Lion's `K_fl^sign` slope: `dF/drho |_0 = 4 phi(kappa)^2` against the stationary variance `1 - m^2`, giving
  `phi^2/(Phi(1-Phi))` which is `2/pi` at `kappa = 0` and falls to 0 as `kappa` grows (inverse Mills ratio). A mean
  therefore *reduces* the temporal correlation of the sign steps' fluctuation (saturation) while adding a flat `m^2`.

**Where the engine's zero-mean formula fails (DERIVED).** `decay_correlation_factor` computes `1 + 2 sum a^d f(rho_d)` with
`f = (2/pi) arcsin` and unit variance. With a mean: (i) it omits `2 s a/(1-a)`: error of order `s/c`, unbounded as `c -> 0`
unless `s = O(c)`; (ii) its fluctuation map has the wrong slope and variance (`F/(1-s) != f`); (iii) non-Gaussian
per-sample noise at small `B` changes `m` (odd moments); (iv) sign-update coherence across heterogeneous coordinates is
averaged inside one `K_a` (see the `q` argument above). The formula is correct exactly when `kappa_i = O(sqrt c)` for all
coordinates carrying the group's norm.

## 4. Non-stationary drift

**(a) General K_a (PROVED, H2).** `R_t^2 = a^{2t}|W_0|^2 + eta^2 sum_{p,q<t} a^{2t-2-p-q} C(p,q)`,
`C(p,q) = E<u_p,u_q> = <m_p,m_q> + Gamma(p,q)`, non-Toeplitz. With `U_t^2` the `a`-weighted mean of `E|u_p|^2` over the last
`N` steps, `K(t) := (1-a^2) Phi_t[C]/U_t^2`, `Phi_t[C] = sum_{p,q<t} a^{2t-2-p-q} C(p,q)` (so `R_t^2 - a^{2t}|W_0|^2 = eta^2 U_t^2 K(t)/(1-a^2)`). It is quadratic in the weights `w_p = a^{t-1-p}`: a form in the PSD matrix `C(p,q)`.
Claim (d) is the Toeplitz special case. `K(t) <= (1+a)/(1-a)`-ish for any `C` with `|C| <= U^2` (Cauchy-Schwarz on the
weights, `sum w_p^2 = 1/(1-a^2)`, `(sum w_p)^2 = 1/(1-a)^2`): the constant step is the maximum.
Separate the mean part `|sum w_p m_p|^2` and spread part `sum w_p w_q Gamma(p,q)`: Theorem 1 with `lam(p,q)`.

**(b) Coherent part capped by the drift's correlation time (PROVED for the bound).** Let `|m_p| = |m|` and
`lam(p,q) = <m_p,m_q>/|m|^2` be a function of `|p-q|` with `|lam| <= 1`. Then the mean-part contribution to `K_a` is
`s K_lam(a)` with `K_lam <= (1+a)/(1-a)` always and, if `lam >= 0`, `K_lam <= tau_mu := 1 + 2 sum_{d>=1} lam(d)`
(because `a^d <= 1`). So `K_lam <= min(2N-1, tau_mu)`, and
`Q <= r_u min(2N-1, tau_mu)/K_fl(a)`: the coherent sum is `<= min(N, tau_mu)` up to a factor 2. Sharp case
`lam(d) = vartheta^d`: `K_lam = (1+a vartheta)/(1-a vartheta) = 2 N tau/(N + tau)(1+o(1))`, `tau = -1/ln vartheta`,
i.e. within a factor 2 of `min(N, tau_mu)`, so the cap is attained.
**Consequence (asymmetry; PROVED).** The upper bound `Q <= r_u (2N-1)/K_fl(a)` needs *no* drift assumption: `r_step`
alone *certifies diffusive*. Lower bounds on `Q` need a persistence lower bound `tau_mu >= N`, which no gradient-level
datum supplies. Replace `N` by `tau_eff = min(N, tau_mu)` in the B_simple corollary: coherent iff `2 B tau_eff >~ B_simple`.

**(c) Quadratic / OU model (PROVED to leading order in `eta h`; H: `L = (1/2)(W-W*)^T H (W-W*)`, noise `Cov = Sigma/B`
constant, linear step with frozen P absorbed: replace `h` by eigenvalues of `P H` and `Sigma` by `P Sigma P`).**
Mode i with curvature `h`, noise variance `s_n^2 = sigma^2/B` per step. `W_{t+1} = a W_t - eta (h(W_t - W*) + xi_t)`.
1. Mean: `c Wbar = -eta h (Wbar - W*)`, so `Wbar = h W*/(h + wd)`; `m = h(Wbar - W*) = -wd Wbar` (the identity of Section 1).
2. Spread: `x = W - Wbar` obeys `x_{t+1} = (1 - eta(h + wd)) x_t - eta xi_t`; `Var x = eta^2 s_n^2/(1 - (1-eta(h+wd))^2)
   = eta s_n^2/(2(h+wd))` to leading order. Relaxation time `tau_i = 1/(eta (h + wd))`.
3. `U^2 = wd^2 Wbar^2 + s_n^2 + O(eta h s_n^2)` (cross term `E x_t xi_t = 0`: x_t depends on the past).
4. `K_a`: mean part `2 c Wbar^2/(eta^2 U^2) = 2 s/c` (matches Theorem 1); spread part `(1-s) wd/(h + wd)`.
   So `K_fl,eff = wd/(h+wd) <= 1`: restoring forces anti-correlate steps, which *lowers* K below the i.i.d. value 1.
5. **Criterion.** Mode coherent (`Q >= 1`) iff `Wbar^2 >= eta s_n^2/(2(h+wd))`, i.e.
   `2 B h^2 W*^2 >= eta sigma^2 (h + wd)`, equivalently `2 r_0 tau_i >= 1` with `r_0 = B h^2 W*^2/sigma^2`
   (the SNR of the gradient at W = 0) and `tau_i` the drift correlation time: the Section 4(b) rule with
   `tau_mu = 1/(eta(h+wd)) <= N`. Modes with `h >= wd` are drift-limited (`tau_i = 1/(eta h) < N`); `h << wd` are
   decay-limited. So **the equilibrium learned part is "thermal vs solution": `|W*| h/(h+wd)` against `sqrt(eta sigma^2/(2B(h+wd)))`.**
6. Remark: for `h >> wd`, `Wbar ~ W*` (task-set size, independent of lr and wd); the learned part is *not* `eta |m|/c ~ box`
   unless `|W*| ~ box = U/wd`; with Adam `U = Theta(1)` and `m = wd Wbar`, `s = (wd Wbar/U)^2`. In typical settings
   (`wd Wbar << U`) `s << 1`, `2s/c = 2 wd Wbar^2/(eta U^2)`: e.g. entry scale `Wbar ~ 0.02`, `wd = 0.1`, `eta = 10^-3`: 
   `K_mean = 0.08 << 1`, diffusive. Coherence needs `|Wbar| >~ sqrt(eta U^2/(2 wd))` per entry.
Adam linearised: same with `h -> lambda_i(P H)`, `P = v^-1/2` itself depending on `Wbar` (self-consistent, DERIVED-UA).

**(d) The infinite-width limit (DERIVED-UA / CONJECTURE).** In the Bordelon-Pehlevan DMFT (`docs/papers/dmft.md`, order
parameters `Phi(t,s)`, `G(t,s)`, `A(t,s)`, `B(t,s)` [D:332]) the weight update's two-time correlation is a product of
order parameters: for gradient flow `delta W_ij(t) ~ g_i(t) phi_j(t)` so `E<u_t, u_s> ~ G(t,s) Phi(t,s)`. Hence
(1) the mean correlation `lam(p,q)` and `tau_mu` are *outputs of the self-consistent saddle point*, not of the graph's
exponent algebra: the engine can scale them (they are Theta(1) functions in DMFT time) but not compute the function.
(2) DMFT time `T = lr * steps` is width-invariant under the engine's rules (by construction of the parameterization:
function-space dynamics fixed), so `tau_mu` in steps scales like `1/lr_eff` (CONJECTURE for non-width axes; PROVED only
as the statement "equal function-space dynamics => equal `tau_mu` in `T`" if the rule set preserves the limit). The
decay window in `T` is `1/wd`; so `N/tau_mu = tau^DMFT/wd`-like: drift-limited versus decay-limited is decided by
`wd` in function-space units. (3) The limit is gradient-flow on a distribution/finite dataset: minibatch noise vanishes
as `eta`-corrections, so the diffusive part is invisible in the DMFT limit and enters only through `Sigma/B`: `r_step`
is the SNR of the DMFT-deterministic mean against a fluctuation the limit does not carry; it is a base datum.
So computability: mean coherence is an order-parameter-level quantity (no closed form), the noise side is `B_simple`.

## 5. Scaling along the engine's axes

**Width (DERIVED-UA).** *Hidden matrix, SGD.* The per-sample gradient `delta_b x_b^T`. `|E delta x^T|_F^2 = E_{b,b'} [<delta_b,delta_b'><x_b,x_b'>]`
and `E|delta x^T|_F^2 = E_b[|delta_b|^2 |x_b|^2]`. With kernels `G(b,b') = <delta_b,delta_b'>/n`, `Phi(b,b') = <x_b,x_b'>/n`
(Tensor Programs: deterministic limits) both are `n^2 times` an n-free kernel average, so
`B_simple = (E_b K_bb - E_{bb'} K_{bb'}) / E_{bb'} K_{bb'}`, `K = G o Phi`, n-free. Hypothesis (non-degeneracy): `E_{bb'}K_{bb'} = Theta(1)`.
*Adam / per-entry normalisation.* Entry `(i,j)` of `delta x^T` is a Theta(1) random variable across `b` (TP: entries are iid draws
of the limiting process), so `p_ij = B/(B + B_ij)` is Theta(1) with an n-free distribution. Input weights (fixed raw input), readout
(`x_j * chi`) have the same structure. So `r_step = Theta(1)` in n for SGD and Adam, hidden and input/output.
Under the engine's width rule `lr wd ~ n^0` (horizon reading, `ISO`/`DecayRun`): `r_step / (lr wd)` is n-invariant, and so is
`K_fl(a)` (momentum constants fixed). **So the regime is width-invariant: coherence at the base persists to every width,
conditional on non-degeneracy.** (Contrast `B_simple^{P}` for Adam: `P` depends on entries, its distribution is n-free.)

**Batch and duration, iso-horizon family (PROVED from `TrainingScale`/`ISO_HORIZON`).** Engine inputs: per-step noise
`sigma B^{-1/2}`, mean `A = theta sigma D^{-1/2}` (`noise_dominated`: `mean_gradient = D^-1/2`, `token_noise = 1`,
`theta = mean_noise_ratio`), `c_tot := lr wd * (D/B) = DecayRun.horizon`, held fixed. Then
`r_step = A^2 B/sigma^2 = theta^2 B/D = theta^2 / steps`, `lr wd = c_tot / steps`, so
`r_step / (lr wd) = theta^2 / c_tot`: **invariant along the family**, and `Q = 2 theta^2 K_fl(1)/(c_tot K_fl(a))`, which for SGD
reads `Q = 2 theta^2 / c_tot` and for `1-beta >> c`, `K_fl(a) -> K_fl(1)`: the same. Preconditioning by a uniform scalar leaves
`r_step` unchanged; Adam's `P_i = (mu^2 + Sigma_ii/B)^{-1/2}` changes `p_i = B/(B + B_i)`. With per-coordinate `A_i = theta_i sigma_i D^{-1/2}`: `p_i = r_i/(1+r_i)`,
`r_i = theta_i^2 B/D`, again a function of `B/D` only. When `r_i << 1` (weak force) `p_i ~ r_i`,
`s ~ r_step`, as for SGD, so the regime is the same invariant `theta^2/c_tot`.
Reading of the numbers: `theta^2 = (A sqrt D / sigma)^2` is the *run's* squared SNR: total mean displacement vs total noise
displacement with decay off. **Mean-dominated iff `c_tot << 2 theta^2`.** The fixed-point reading lives past the horizon
reading's edge (`edge > 0`, roughly `c_tot >~ ln(1 + wd)`) where `c_tot` is not small: coherence there needs
`theta^2 >~ c_tot/2`. The shipped `noise_dominated` fixes `theta = 0.5` *in absolute units `B = D = 1`*, not at the real
`(B_0, D_0)`; it cannot decide coherence quantitatively. (A mean that persists to the end of the run is assumed: `tau_mu >= steps`.)
Caveat: this invariance is a statement about the weak-force *family*; it does not say the base is coherent.

**Depth (residual-block weights at multiplier `L^{-alpha}`, step share `X^{-rho}`, DERIVED-UA).**
`r_step` is invariant under any positive rescaling of the gradient (multiplier, lr), so it depends on the *shape* of the block's
per-sample gradient only: the kernel formula `B_simple = (E K_bb - E K_bb')/E K_bb'` with the block's own kernel `K^l = G^l o Phi^l`
(all blocks share the residual stream's backward signal), which in the `alpha = 1` ODE limit converges to a block-wise
density, so `r_step = Theta(1)` in L (hypothesis; not derived; at `alpha < 1` the blocks' features are not
a limit in the same sense, plausible still Theta(1) since gradient shape is set by the stream's function-space kernels).
Two readings, `lr ~ X^{-rho}` (step share) in both:
- *Horizon* (`lr wd ~ X^0`): `N` fixed, `r_step` fixed, `K_fl` fixed => `Q` invariant: regime persists. In DMFT time the
  drift correlation time (steps) `~ 1/lr ~ X^{rho}`, so `tau_mu/N ~ X^{rho}`: decay-limited, `tau_eff = N`.
- *Fixed point* (`lr wd ~ X^{-rho}`, i.e. `wd ~ X^0`): `N ~ X^{rho}`, `tau_mu ~ X^{rho}` (conjecture above), `r_step = Theta(1)`:
  `Q ~ r_u tau_eff ~ X^{rho}` grows. **Coherence at the base persists to larger X; diffusive at the base becomes
  mean-dominated at some `X* > X_0`** (Q crosses 1), so the fixed-point reading is self-consistent *upward* (and `s`,
  hence `box sqrt(s)`, stays X-invariant since `r_u` does) but fails *downward* (`X < X_0` can lose coherence) and the
  box held is `box sqrt(s)`, requiring (B). The decay-limited alternative at the base (`tau_mu < N`) shrinks the gain by
  `tau_mu/N` instead. The self-consistency of `K_a = (1+a)/(1-a)` itself (the box sqrt(s) = box only at `s = 1`) needs `r_u >> 1`, which may be false: if
  `r_u = Theta(1)` then the reading's learned part is `box sqrt(s)` with `s < 1`: a constant factor, not an exponent: harmless for
  exponents. **Exponent-level conclusion: the fixed-point reading's lr/wd exponents are right iff (A)+(B); the O(1) is `sqrt(s)`.**
- `alpha = 1`: share 1, no ambiguity. At `alpha < 1`: both readings exist; the horizon reading is self-consistent in
  every case (Q invariant); the fixed point only upward.

**MoE experts, exposure `a = k/N` (DERIVED-UA).** Expert tokens per step `B a`, total `D a` (`Exposure`). Per-expert
gradient `(1/B) sum_b 1[b -> e] X_b`: mean `a mu_e`, variance `a E X^2/B - a^2 mu_e^2/B`; for `a << 1`
`r_step ~ a B mu_e^2/E X^2 = (B a)/B_e` with `B_e = E X^2/mu_e^2` (routing adds a Bernoulli noise term). On the iso-horizon family `r_step = theta_e^2 B/D`,
`c_tot` fixed: same invariance as dense (exposure cancels in `Ba / Da`). Caveats: (i) the decay acts on every step, also
steps with no routed tokens; as long as `B a >> 1` the per-step arrival is Gaussian, as above; (ii) Adam's `v` for experts
with `B a` of order 1 is not settled (`beta2` window vs arrival rate): `u` per arrival can be `1/sqrt(1-beta2)`-sized,
the "frozen P" hypothesis H4 fails and `K_a` is a spike-train formula, not Theorem 2.

## 6. Decidability and the premise

What the engine can certify from graph + optimizer descriptor + `TrainingScale`:
1. *Diffusive*, one-sided (PROVED, Section 4(b)): `Q <= r_u (2N-1)/K_fl(a)`, no persistence assumption. It needs the
   preconditioned per-step SNR `r_step` at the base (a number: `B/B_simple^P`) and the optimizer's `K_fl`
   (`step_correlation.rho_d` already). It does **not** need `tau_mu`. The *exponent* of `r_step/(lr wd)` along each axis is
   derivable: batch/duration (Section 5, from `ISO_HORIZON` plus the `noise_dominated` family), width (given the
   TP non-degeneracy premise), depth (given shape-invariance of `r_step`), experts (exposure cancels).
2. *Transport of the regime* along each axis for both readings (Section 5): the horizon reading always preserves `Q`;
   the fixed point reading preserves it upward.
3. The K_a *value* in a regime: `K_a = s K_lam + (1-s) K_fl` (Theorem 1) with `K_fl` from the engine (`rho_d`, `f` or the sign `F`).
What cannot be certified (stays Stated): the base `r_step` (data and model constant; the engine's `mean_noise_ratio` is an
unscaled convention); coherence (a lower bound on `tau_mu`, an order-parameter-level persistence, Section 4(d)).

Draft premise (replaces `DecayRun.coherent: bool`, engine style):

> **decay coherence.** The learned part of a group over the decay memory `N = 1/(lr wd)` is mean-dominated: with
> `u_t = m + e_t`, `m = E u_t`, the mean's persistence over the window is at least `N` (a drift correlation time
> `tau_mu >= N`, `lam(d) ~ 1` for `d <= N`), and the group's preconditioned per-step gradient SNR
> `r = B |P mu|^2 / tr(P Sigma P)` satisfies `Q = r K_fl(1)(1+a)/((1-a) K_fl(a)) >> 1`, with `r / (lr wd)` and the mean share `s = r K_fl(1)/(1 + r K_fl(1))`
> X-invariant along every axis the reading is applied to. The engine derives the invariance of `r / (lr wd)` along batch and
> duration on the iso-horizon family and its transport along width, depth and experts from the stated width/depth
> non-degeneracy of the gradient SNR; it neither derives `r` at the base nor the persistence `tau_mu >= N`, which it
> takes from the user (as a measured base datum `step_snr` and a persistence declaration). Where `r K_fl(1)(1+a)/((1-a)K_fl(a)) <= 1`
> is declared the group is certified diffusive and `decay equilibrium` (K_a = Theta(1)) is kept; the learned part is then `eta U sqrt(K_fl/(2c))`.
> The fixed-point reading holds `box sqrt(s)`, which equals the box only for `s = 1`.

(Cleaner API: replace the bool by the number `r` (per group, per optimizer) plus the one-bit persistence; the engine returns `Q` at the base and at
every transferred size, certified diffusive / mean-dominated / undetermined (persistence not declared).)

## 7. Counterexamples

*`coherent=True` wrong at the base or at a transferred size:*
1. **Label noise / loss floor.** At a floor the mean gradient `-> 0` while `Sigma` stays: `m = -wd Wbar`, `s = (wd Wbar/U)^2`
   tiny, `Q` falls with the loss (finding 2026-11-24: label-noise optimum "not depth-free"; the learned-teacher run's
   radius anomaly was the coherent mean, the label-noise run's exponent -0.40 not -1/2). Long training at fixed `wd` pushes
   `c_tot` up and `A` down: `Q = 2 theta^2/c_tot` falls below 1.
2. **Small batch / high lr.** `r_step = B/B_simple^P` small: diffusive. Large batch flips it: `coherent` is a property of
   `(B, N, beta)`, not of the group. A base declared at a large batch, transferred down in B at fixed `c` (iso-horizon
   shrinks `r_step` and `lr wd` together: `Q` invariant), is fine only along the family; off the family (fixed `wd`) wrong.
3. **Pre-norm gains vs block matrices.** One bool for all affected groups. Gains see `B T` token contributions per
   entry (high `r_step` plausible), matrices few per entry: coherence differs by group within one model.
4. **Rarely-seen embedding rows and MoE experts at `B a ~ 1`.** `r_step ~ (Ba)/B_e` small, Adam's `v` unsettled, spike
   trains: Theorem 2's hypothesis H4 fails; `coherent=True` wrong at small exposure even if true for a frequent token.
5. **Heterogeneous SNR inside a group.** A fraction `q >~ c` of coherent entries makes `K_a` huge (Section 2) while the
   median entry is diffusive: both `True` and `False` are wrong for the group; the radius is dominated by the tail.
6. **Shrinking mean gradient** (`tau_mu < N`): `K_lam <= tau_mu`, the fixed-point box overestimates by `sqrt(N/tau_mu)`.
7. **Down-transfer under the fixed point:** `Q ~ X^{rho}` grows with X, so a base at `X_0` coherent only barely loses
   coherence at `X < X_0`.

*`coherent=False` wrong:*
1. Large-batch Lion / sign descent: `s -> 1` abruptly (`m = erf(kappa/sqrt 2)`), constant-sign steps, radius `~ box`; a diffusive
   assumption underestimates the weight scale by up to `1/sqrt(c)`.
2. Low-dimensional parameters with high SNR (scalars, biases, gains at large batch, tied gates): `r_step >> c`.
3. `eps >> sqrt(v)` (SGD-like Adam, small `v`): Theorem 2 with `P = 1/eps`, `r_step` unchanged, coherent once `B > B_simple/(2N)`.
4. Equilibrium with `h >> wd` and `|W*|` above the thermal scale: `Q = 2B h^2 W*^2/(eta sigma^2 (h+wd)) >> 1`:
   the learned part is `W*`, not diffusive (Section 4(c)), though it is *not* the box either.
5. Early training (`t << N`): `a^t W_0` remnant plus a coherent growth `eta m t`; the stationary theory does not apply.

## 8. Gaps (candid)

- `r_step` width/depth invariance rests on TP non-degeneracy (`E_{bb'} K_bb' = Theta(1)`) and, for depth, shape-invariance;
  it is not derived from graph rules, so it should be a Stated premise, not "derived".
- Adam with `v` responding to the current gradient (H4) is not exact: nonlinear correction `O(sqrt(1-beta2))`, unproved.
- `tau_mu ~ 1/lr` along non-width axes is a conjecture on the rule set preserving function-space dynamics.
- The identity `m = -wd EW` and Theorem 3 assume stationarity of the mean; `H2` (`E<W_0,u> = 0`) fails in training (u depends on W):
  the cross term is a further correction to `K_a`, absorbed in claim (d)'s hypothesis.
- Constants for the OU model are leading order in `eta h`. Sign formulas assume Gaussian `c_t`.
- I did not run anything; no numeric check of Theorems 3-4 beyond the analytic limits stated.
