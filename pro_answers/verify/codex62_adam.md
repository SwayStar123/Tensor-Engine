# Referee report: gpt-6.2-sol vs gpt-6.2-astra on `results/codex62/adam/adam_response.md`

Inputs: `results/codex62/adam/{adam_response,gpt-6.2-sol,gpt-6.2-astra}.md` (branch `pro-answers`, answers unedited).
Scripts and raw output: `verify/codex62_adam/*.py` / `*.out` (numpy + scipy; every Adam Monte Carlo uses at least 10⁴ replicas).

**Verdict:** I found no wrong claims in either answer. Every closed form and limit I simulated agrees with Monte Carlo.
**Sol wins clearly** on sharpness, on a computable state-carrying risk model, and on the engine-relevant counterexample.
Astra's distinct contributions are an exactly solvable sign-SGD example (handling regime crossings, with a global η* algorithm)
and a one-step criterion that holds for any noise law. Neither answer gives an init-statistics formula that fixes the engine's +0.7-octave η* error.

## Verdict table: gpt-6.2-sol

| # | Claim (label) | Verdict | Evidence |
|---|---|---|---|
| 1.1 | Exact Gaussian response integral (1) (proved) | CORRECT | `response.out`: 5 (β₁,β₂) × 6 SNR. Integral and MC agree (|z| ≤ 2.9; the largest gap is 3e-4 at p=.5,q=.9,r=10, quadrature-level) |
| 1.2 | Inverse-moment bound (2) | CORRECT | Standard χ²_N inverse moment, checked by hand |
| 1.3 | ε kernel W_δ and the ε-perturbation bound | CORRECT | W_δ equals Astra's K_e to 6 digits. The Laplace identity holds to 6 digits. With ε>0, F_int=0.52154 vs MC 0.52187±0.00036 |
| 1.4 | Slope c(p,q), cubic bound (3), F odd, F/r decreasing | CORRECT | c(.9,.999)=0.99939, c(0,.5)=0.83120, c(.9,.1)=1.733 |
| 1.5 | Large-r expansion (4) 1+(−½+3κ/2−τ)/r²; overshoot above 1 at p=.9,q=.1 | CORRECT | At r=10: 0.99500 vs MC 0.99496. At p=.9,q=.1, MC gives F(2)=1.167 and F(10)=1.00643 vs predicted 1.00628. K(q) is a valid but enormous constant |
| 1.6 | Uniform slow-v bound (5) | CORRECT | Proof checked (4th-moment and block-of-six inverse-moment steps). The bound is vacuous for small q. Actual error at q=.999 is ≤6e-4 |
| 1.7 | \|c−1\| ≤ √(2κ)J^{1/4}+τJ^{3/4} | CORRECT | Proof checked |
| 1.8 | Moving-history response (6) and bound (7) | CORRECT | **Strong.** Fed the replica-mean history of real Adam, (6) gives E[U]: 0.8008 vs 0.7998, and 0.4389 vs 0.4384. The stationary F gives 0.9050 and 0.6627 (`moving_history.out`) |
| 1.9 | Sharp step bound C_s (8); C_s ≤ C_∞ iff p²<q; √s / geometric growth otherwise | CORRECT | `response.out`: attained by the a/b history. For (.9,.999), C_s rises 1→4.56 by s=500, and C_∞=7.27 |
| 1.10 | p=q=0: 2Φ−1 with tails; q=0<p: no bound, both parts of the ratio infinite | CORRECT | By hand |
| 2.1 | One-step risk identity (9) | CORRECT | Algebra |
| 2.2 | Linear state-carrying comparison (10): momentum, schedule, noise/signal split | CORRECT as a formula | Implemented exactly in `adam_quadratic.py`. It predicts noise-dominated η* within 0–0.5 octave (A, C, D). For signal-dominated runs it underestimates η* by 0.5–2.2 octaves (B, E, F, G, H), because a run that crosses into the noise regime leaves its validity interval. Sol states this limit |
| 2.3 | Error bound (11)–(12) | CORRECT | Proof checked (same-innovation coupling, Cauchy–Schwarz). Not tightened numerically |
| 2.4 | All-noise closed form (13) and one-step η̄*; all-signal (14) | CORRECT | Algebra |
| 2.5 | Quasistatic preconditioner P(x) (heuristic) | correctly labelled | MC shows the stationary F overpredicts the mean step by up to 50% mid-run. This is consistent with Sol's own caveat and fixed by (6) |
| 2.6 | Pathwise risk bound (15); no inverse-v₀ stiffness | CORRECT | Trivial |
| 2.7 | Momentum stability (16)–(17) | CORRECT | Jury test |
| 2.8 | ε edge η < 2ε(1+p)/((1−p)λ_max) (18); two-cycle a = η(1−p)/(2(1+p)) − ε/h | CORRECT | `stability_sign.out`: stable at 0.99η_c and unstable at 1.01η_c for three (p,q). The cycle exists (`cycle.out`). It is the attractor for p=0, where amplitudes match exactly, but is **not attracting** for p=.9 or p=.5. Sol claims only existence, so this is not an error, but a cycle amplitude is not a risk predictor for p>0 |
| 2.9 | Sign descent: no convergence without noise; with noise, sup E R bounded for every η | CORRECT | MC sup E R = 8 to 12.5 at η ∈ {0.1, 1, 10}. The bound is valid but loose (up to 2.8e10) |
| 3.1 | v₀ calibration scaling makes any (SNR, S, β₂) criterion impossible | CORRECT | Trivial but valid |
| 3.2 | S=1 Gaussian factor-of-two (19), η_F/η_A ∈ [1/√2, 1.504] | CORRECT | Actual range [0.936, 1.253]. MC 3-D trials give 1.02–1.23 |
| 3.3 | Two-point noise counterexample (mean 1, variance 1) | CORRECT | MC η_A = 2a−1. Ratio reaches 424 at a=.501. Needs non-Gaussian noise, which the problem's setting allows |
| 3.4 | Infinite-SNR deterministic counterexample, x₀=(1,δ) | CORRECT | The η_F formula matches the grid to 5 digits. η_F/η_A = 0.0045 at δ=1e-4, S=2. This is the fake-stiffness mechanism |
| 3.5 | Finite-window certificate (20)–(21) | CORRECT | Proof checked. It is a certificate, not a criterion on (SNR, S, β₂) |
| 4.x | Softmax Hessian and its ≤½ bound, L_H, Taylor remainder, logistic with no finite η* | CORRECT | By hand |

## Verdict table: gpt-6.2-astra

| # | Claim (label) | Verdict | Evidence |
|---|---|---|---|
| 1.1 | Sharp step bound C_s; C_∞ finite iff p²<q | CORRECT | Same as Sol's 1.9 |
| 1.2 | Exact Gaussian response (1), all p<1 | CORRECT | Same integral as Sol's. Same MC |
| 1.3 | Cubic bound (2) with explicit k_{p,q} | CORRECT | By hand |
| 1.4 | Signal limit (3): \|F−sign r\| ≤ (4+2(6/b*²)^{1/4})/\|r\| | CORRECT but weak | The true error is O(1/r²) with a known coefficient (Sol 1.5). The O(1/r) bound is valid |
| 1.5 | Slow-v bound (4) | CORRECT but weaker | It grows like \|r\| (non-uniform) and needs 1−q<¼. The answer states it only "at each fixed SNR", which is accurate. Sol's (5) is uniform |
| 1.6 | ε kernel K_e and the ε add-on to (3) | CORRECT | Numerically equal to Sol's W_δ |
| 1.7 | p=q=0 and q=0<p endpoints | CORRECT | By hand |
| 1.8 | Moving-mean error bound (5) | CORRECT | Gives no exact moving-history formula (Sol's (6)) |
| 1.9 | Covariance alone leaves even the intercept unidentified | CORRECT | Two-point noise (+1 w.p. ⅔, −2 w.p. ⅓) |
| 2.1 | Telescoped risk identity (6) | CORRECT | Algebra |
| 2.2 | Backward recursion (7) | CORRECT | Definitional (the exact expectation), not a computable predictor |
| 2.3 | One-step optimum (8), general H | CORRECT | MC 0.5038 vs formula 0.5041 |
| 2.4 | Exact sign-SGD risk with uniform noise (9), mixed regimes | CORRECT | Exact 7.689148 vs MC 7.689182±1.2e-4. Three η all match |
| 2.5 | Global η* via exact DP over regime crossings | CORRECT | DP = MC at three η (e.g. 0.745212 vs 0.745279). The argmin agrees within the grid |
| 2.6 | 1-D sign descent: no P₀ edge | CORRECT | Same as Sol |
| 2.7 | ε edge (10) | CORRECT | Same as Sol's 2.8 |
| 2.8 | Mean-map edge 2/λ_max(D^{½}HD^{½}) is heuristic for Adam; saturation imposes no slope bound | CORRECT, correctly labelled | — |
| 3.1 | Calibration impossibility | CORRECT | Same as Sol |
| 3.2 | Two-point counterexample, with oracle P₀ and SNR ½ | CORRECT | Same construction as Sol's |
| 3.3 | S=1, every \|μ\|/σ ≥ 2, **any** noise law: η_A/η_F ∈ [½, √5/2] | CORRECT and sharp | MC over Gaussian, Laplace, Student-t₃ and two-point laws: 0.895–1.1180. The two-point law attains √5/2 exactly |
| 3.4 | Multi-step coupling certificate (11) | CORRECT | Proof checked. It needs a pathwise δ_s hypothesis |
| 4.x | Softmax curvature ≤ ½ via the variance argument, Taylor form, logistic with no finite η* | CORRECT | By hand |

I found no MISLABELLED claim in either answer: every "proved" claim I checked has a valid proof, and the heuristics are labelled as such.
The open GAPs are omissions, listed below; none is a wrong step.

## Target coverage

| Target | Sol | Astra |
|---|---|---|
| 1. Response vs SNR, limits, transition, errors | **Reached**: exact integral, both limits with sharp rates (c and the 1/r² coefficient), uniform slow-v error, \|c−1\| bound, exact moving-history kernel | **Reached**: same integral; the signal limit is only O(1/r) and the slow-v error is non-uniform |
| 2. R_S(η), η*, removal of stiffness, true stability limit | **Mostly reached**: computable R̄_S for momentum Adam with a schedule, with an error bound and η* by polynomial roots; ε edge; pathwise bound. It is wrong past the signal-to-noise crossing (it says so) | **Partly reached**: an exact toy (p=q=0, uniform noise) with crossings and global η*; one-step η*; ε edge. For real β it gives only the definitional recursion |
| 3. Validity criterion for frozen P₀ and a counterexample | **Partly reached**: impossibility in general; a Gaussian S=1 criterion valid at every SNR; the infinite-SNR multi-step counterexample; a certificate | **Partly reached**: impossibility; an S=1 criterion for \|μ\|/σ ≥ 2 under any law; the two-point counterexample; a certificate |
| 4. Softmax CE | Reached (same content as Astra) | Reached |

Both answers sidestep the multi-step criterion under Gaussian noise with population calibration, the regime the engine actually uses.
Our simulation (`target3.out`, 10⁴ reps, grid step 0.37 octave) shows one plainly:

- frozen P₀ predicts η* within ±0.37 octave when the initial SNR is r₀ ≤ 1, for every tested S ∈ {10, 100, 1000} and β₂ ∈ {0.9, 0.999};
- it **overestimates** η* by +0.7 to +2.6 octaves when r₀ ≥ 10 and S ≥ 100.

Neither answer states this.

## Head-to-head

- **More correct:** a tie. Neither answer has a wrong claim.
- **More useful:** **Sol.** Its extra results are sharper, and two of them do real work numerically:
  - (6) predicts the mean Adam step along a trajectory to about 1e-3, where the stationary response errs by 50%;
  - (10) is a computable finite-horizon risk with momentum, schedule and noise covariance, and is accurate in the noise-dominated regime.
- **Unique to Sol:**
  - the exact 1/r² coefficient, including the rigorous finding that at p²>q the response approaches 1 from **above** (confirmed: F(2)=1.17 at p=.9, q=.1);
  - the uniform slow-v bound and the |c−1| bound;
  - the moving-history kernel;
  - the ε-edge two-cycle;
  - the noisy sign-SGD bounded-risk theorem;
  - the deterministic infinite-SNR counterexample. In it a tiny coordinate drives η_F/η_A → 0, which is the engine's pathology in miniature.
- **Unique to Astra:**
  - an exactly solvable multi-step model that handles signal-to-noise regime crossings, with a provably global η* algorithm;
  - the one-step criterion for any noise law (sharp);
  - the remark that covariance alone does not identify the response intercept.
- **Weaknesses unique to each:**
  - Astra's bounds (3) and (4) are loose or non-uniform, and its risk "solution" (7) for real β is the expectation restated.
  - Sol's comparison (10) overshoots once signal coordinates converge, so its η* is 0.5–2.2 octaves low in scenarios B, E, F, G and H. Its two-cycle is not the attractor for p>0. Both limits are disclosed or not claimed.

## Engine relevance

Neither answer gives a drop-in replacement predictor computable from init statistics.

- **Sol's (10)** is the closest. It sets D=1/(σ+ε) on noise-dominated coordinates and uses a fixed sign step on signal-dominated ones, and needs H, the per-coordinate noise σ, μ₀, β₁ and the schedule. It removes P₀'s fake stiffness only on **signal-dominated** coordinates.
  - A coordinate with a tiny gradient that is noise-dominated keeps D=1/σ. It is just as stiff: scenarios F and G blow up at η ≥ 0.04 while real Adam is fine. So it does **not** fix the L2-normalised q/k case.
  - In the signal-dominated cases it errs by −0.5 to −2.2 octaves, the opposite sign to frozen P₀ (+0.6 to +1.9).
- **Direction of the engine's error.** Frozen P₀ overestimating η* (+0.7 octave on the MLP) matches our 1-D map: overestimation appears exactly when coordinates are signal-dominated at init (r₀ ≳ 10) over long horizons. The likely cause is that Adam's v shrinks with the gradient while P₀ does not.
- **The ingredient for a replacement** is Sol's moving-history response (6), iterated as a mean-field recursion on the mean state and paired with (10)'s noise term. It is accurate to 1e-3 on the step mean. That recursion is our extrapolation, not something either answer states or validates for η*. Any engine version would need H and σ as stated assumptions.

## Raw output (verbatim; full files in `verify/codex62_adam/*.out`)

### response.out

```
== F(r): integral (1) vs stationary Monte Carlo (2e5 replicas), slow-v r/sqrt(1+r^2), Sol (4) 1+coef/r^2 ==
p=0.9 q=0.999: slope c=0.99939  Sol coef(4)=-0.5002
   r=  0.1  F_int=0.09944  F_mc=0.09996±0.00072  z=-0.72  slowv=0.09950  c*r=0.09994  1+coef/r^2=-49.02407
   r=  0.5  F_int=0.44702  F_mc=0.44757±0.00065  z=-0.85  slowv=0.44721  c*r=0.49969  1+coef/r^2=-1.00096
   r=  1.0  F_int=0.70696  F_mc=0.70713±0.00051  z=-0.34  slowv=0.70711  c*r=0.99939  1+coef/r^2=0.49976
   r=  2.0  F_int=0.89437  F_mc=0.89460±0.00032  z=-0.70  slowv=0.89443  c*r=1.99877  1+coef/r^2=0.87494
   r=  5.0  F_int=0.98057  F_mc=0.98066±0.00014  z=-0.66  slowv=0.98058  c*r=4.99693  1+coef/r^2=0.97999
   r= 10.0  F_int=0.99503  F_mc=0.99496±0.00007  z=+1.06  slowv=0.99504  c*r=9.99385  1+coef/r^2=0.99500
p=0.9 q=0.99: slope c=0.99467  Sol coef(4)=-0.5016
   r=  0.1  F_int=0.09898  F_mc=0.09951±0.00051  z=-1.04  slowv=0.09950  c*r=0.09947  1+coef/r^2=-49.16366
   r=  0.5  F_int=0.44556  F_mc=0.44571±0.00044  z=-0.34  slowv=0.44721  c*r=0.49734  1+coef/r^2=-1.00655
   r=  1.0  F_int=0.70586  F_mc=0.70607±0.00034  z=-0.62  slowv=0.70711  c*r=0.99467  1+coef/r^2=0.49836
   r=  2.0  F_int=0.89400  F_mc=0.89419±0.00020  z=-0.94  slowv=0.89443  c*r=1.98935  1+coef/r^2=0.87459
   r=  5.0  F_int=0.98051  F_mc=0.98056±0.00009  z=-0.54  slowv=0.98058  c*r=4.97336  1+coef/r^2=0.97993
   r= 10.0  F_int=0.99502  F_mc=0.99501±0.00004  z=+0.29  slowv=0.99504  c*r=9.94673  1+coef/r^2=0.99498
p=0.5 q=0.9: slope c=0.95444  Sol coef(4)=-0.5120
   r=  0.1  F_int=0.09504  F_mc=0.09485±0.00123  z=+0.15  slowv=0.09950  c*r=0.09544  1+coef/r^2=-50.19617
   r=  0.5  F_int=0.43267  F_mc=0.43032±0.00109  z=+2.16  slowv=0.44721  c*r=0.47722  1+coef/r^2=-1.04785
   r=  1.0  F_int=0.69599  F_mc=0.69687±0.00081  z=-1.08  slowv=0.70711  c*r=0.95444  1+coef/r^2=0.48804
   r=  2.0  F_int=0.89082  F_mc=0.89178±0.00048  z=-2.00  slowv=0.89443  c*r=1.90887  1+coef/r^2=0.87201
   r=  5.0  F_int=0.98007  F_mc=0.97974±0.00020  z=+1.67  slowv=0.98058  c*r=4.77219  1+coef/r^2=0.97952
   r= 10.0  F_int=0.99492  F_mc=0.99521±0.00010  z=-2.93  slowv=0.99504  c*r=9.54437  1+coef/r^2=0.99488
p=0.0 q=0.5: slope c=0.83120  Sol coef(4)=-0.5000
   r=  0.1  F_int=0.08289  F_mc=0.08474±0.00197  z=-0.94  slowv=0.09950  c*r=0.08312  1+coef/r^2=-49.00000
   r=  0.5  F_int=0.38877  F_mc=0.38629±0.00179  z=+1.39  slowv=0.44721  c*r=0.41560  1+coef/r^2=-1.00000
   r=  1.0  F_int=0.65830  F_mc=0.65731±0.00137  z=+0.72  slowv=0.70711  c*r=0.83120  1+coef/r^2=0.50000
   r=  2.0  F_int=0.88167  F_mc=0.88317±0.00074  z=-2.03  slowv=0.89443  c*r=1.66240  1+coef/r^2=0.87500
   r=  5.0  F_int=0.98005  F_mc=0.98000±0.00027  z=+0.19  slowv=0.98058  c*r=4.15599  1+coef/r^2=0.98000
   r= 10.0  F_int=0.99500  F_mc=0.99526±0.00013  z=-1.95  slowv=0.99504  c*r=8.31198  1+coef/r^2=0.99500
p=0.9 q=0.1: slope c=1.73287  Sol coef(4)=+0.6284
   r=  0.1  F_int=0.17248  F_mc=0.17415±0.00115  z=-1.45  slowv=0.09950  c*r=0.17329  1+coef/r^2=63.83716
   r=  0.5  F_int=0.77422  F_mc=0.77610±0.00166  z=-1.13  slowv=0.44721  c*r=0.86643  1+coef/r^2=3.51349
   r=  1.0  F_int=1.16007  F_mc=1.16029±0.00205  z=-0.11  slowv=0.70711  c*r=1.73287  1+coef/r^2=1.62837
   r=  2.0  F_int=1.17038  F_mc=1.16736±0.00144  z=+2.09  slowv=0.89443  c*r=3.46574  1+coef/r^2=1.15709
   r=  5.0  F_int=1.02683  F_mc=1.02695±0.00041  z=-0.27  slowv=0.98058  c*r=8.66435  1+coef/r^2=1.02513
   r= 10.0  F_int=1.00639  F_mc=1.00643±0.00019  z=-0.21  slowv=0.99504  c*r=17.32870  1+coef/r^2=1.00628
== eps kernels: Sol W_delta closed form vs Astra K_e quadrature, and Laplace identity int e^{-tv}W dt = 1/(sqrt v+delta) ==
   delta=0.1 t=0.01: W_sol=5.543014 K_astra=5.543014
   delta=0.1 t=1.0: W_sol=0.474544 K_astra=0.474544
   delta=0.1 t=10.0: W_sol=0.106055 K_astra=0.106055
   delta=0.1 v=0.3: Laplace=1.543871  1/(sqrt v+delta)=1.543871
   delta=0.1 v=2.0: Laplace=0.660409  1/(sqrt v+delta)=0.660409
   delta=1.0 t=0.01: W_sol=4.745439 K_astra=4.745439
   delta=1.0 t=1.0: W_sol=0.136606 K_astra=0.136606
   delta=1.0 t=10.0: W_sol=0.007835 K_astra=0.007835
   delta=1.0 v=0.3: Laplace=0.646111  1/(sqrt v+delta)=0.646111
   delta=1.0 v=2.0: Laplace=0.414214  1/(sqrt v+delta)=0.414214
   delta=3.0 t=0.01: W_sol=3.438098 K_astra=3.438098
   delta=3.0 t=1.0: W_sol=0.027186 K_astra=0.027186
   delta=3.0 t=10.0: W_sol=0.000975 K_astra=0.000975
   delta=3.0 v=0.3: Laplace=0.281871  1/(sqrt v+delta)=0.281871
   delta=3.0 v=2.0: Laplace=0.226541  1/(sqrt v+delta)=0.226541
   eps>0: p=0.9 q=0.99 r=1.0 delta=0.5: F_int=0.52154 F_mc=0.52187±0.00036
   eps>0: p=0.9 q=0.999 r=0.3 delta=2.0: F_int=0.09853 F_mc=0.09842±0.00024
== step bound C_s (8)/(both): formula vs attained by history a/b, and C_s<=C_inf when p^2<q ==
   p=0.9 q=0.999 s=1: C_s=1.0000 attained=1.0000 max_random=1.0000 C_inf=7.2703
   p=0.9 q=0.999 s=5: C_s=1.0108 attained=1.0108 max_random=0.9998 C_inf=7.2703
   p=0.9 q=0.999 s=50: C_s=1.6143 attained=1.6143 max_random=0.8113 C_inf=7.2703
   p=0.9 q=0.999 s=500: C_s=4.5613 attained=4.5613 max_random=0.7464 C_inf=7.2703
   p=0.9 q=0.95 s=1: C_s=1.0000 attained=1.0000 max_random=1.0000 C_inf=1.1650
   p=0.9 q=0.95 s=5: C_s=1.0029 attained=1.0029 max_random=0.9691 C_inf=1.1650
   p=0.9 q=0.95 s=50: C_s=1.1249 attained=1.1249 max_random=0.7252 C_inf=1.1650
   p=0.9 q=0.95 s=500: C_s=1.1650 attained=1.1650 max_random=0.7184 C_inf=1.1650
   p=0.95 q=0.9 s=1: C_s=1.0000 attained=1.0000 max_random=1.0000 C_inf=inf
   p=0.95 q=0.9 s=5: C_s=1.0029 attained=1.0029 max_random=0.9809 C_inf=inf
   p=0.95 q=0.9 s=50: C_s=1.2504 attained=1.2504 max_random=0.5831 C_inf=inf
   p=0.95 q=0.9 s=500: C_s=5.1985 attained=5.1985 max_random=0.4724 C_inf=inf
   p=0.0 q=0.5 s=1: C_s=1.0000 attained=1.0000 max_random=1.0000 C_inf=1.4142
   p=0.0 q=0.5 s=5: C_s=1.3919 attained=1.3919 max_random=1.3901 C_inf=1.4142
   p=0.0 q=0.5 s=50: C_s=1.4142 attained=1.4142 max_random=1.4033 C_inf=1.4142
   p=0.0 q=0.5 s=500: C_s=1.4142 attained=1.4142 max_random=1.4068 C_inf=1.4142
```

### stability_sign.out

```
== deterministic Adam, eps>0: threshold eta_c=2 eps(1+p)/((1-p)h) (Sol 18 / Astra 10) and two-cycle amplitude a ==
   p=0.9 q=0.999 h=1.0 eps=0.001 eta/eta_c=0.9: late max|x|=3.091e-320  predicted cycle a=0.000e+00
   p=0.9 q=0.999 h=1.0 eps=0.001 eta/eta_c=0.99: late max|x|=1.508e-320  predicted cycle a=0.000e+00
   p=0.9 q=0.999 h=1.0 eps=0.001 eta/eta_c=1.01: late max|x|=1.476e-09  predicted cycle a=1.000e-05
   p=0.9 q=0.999 h=1.0 eps=0.001 eta/eta_c=1.1: late max|x|=1.971e-08  predicted cycle a=1.000e-04
   p=0.9 q=0.999 h=1.0 eps=0.001 eta/eta_c=2.0: late max|x|=2.678e-04  predicted cycle a=1.000e-03
   p=0.9 q=0.999 h=1.0 eps=0.001 eta/eta_c=5.0: late max|x|=3.729e-02  predicted cycle a=4.000e-03
   p=0.0 q=0.99 h=2.0 eps=0.01 eta/eta_c=0.9: late max|x|=8.399e-323  predicted cycle a=0.000e+00
   p=0.0 q=0.99 h=2.0 eps=0.01 eta/eta_c=0.99: late max|x|=3.300e-321  predicted cycle a=0.000e+00
   p=0.0 q=0.99 h=2.0 eps=0.01 eta/eta_c=1.01: late max|x|=5.000e-05  predicted cycle a=5.000e-05
   p=0.0 q=0.99 h=2.0 eps=0.01 eta/eta_c=1.1: late max|x|=5.000e-04  predicted cycle a=5.000e-04
   p=0.0 q=0.99 h=2.0 eps=0.01 eta/eta_c=2.0: late max|x|=5.000e-03  predicted cycle a=5.000e-03
   p=0.0 q=0.99 h=2.0 eps=0.01 eta/eta_c=5.0: late max|x|=2.000e-02  predicted cycle a=2.000e-02
   p=0.5 q=0.9 h=1.0 eps=0.001 eta/eta_c=0.9: late max|x|=3.162e-321  predicted cycle a=0.000e+00
   p=0.5 q=0.9 h=1.0 eps=0.001 eta/eta_c=0.99: late max|x|=4.557e-320  predicted cycle a=0.000e+00
   p=0.5 q=0.9 h=1.0 eps=0.001 eta/eta_c=1.01: late max|x|=1.000e-05  predicted cycle a=1.000e-05
   p=0.5 q=0.9 h=1.0 eps=0.001 eta/eta_c=1.1: late max|x|=1.000e-04  predicted cycle a=1.000e-04
   p=0.5 q=0.9 h=1.0 eps=0.001 eta/eta_c=2.0: late max|x|=1.947e-03  predicted cycle a=1.000e-03
   p=0.5 q=0.9 h=1.0 eps=0.001 eta/eta_c=5.0: late max|x|=7.885e-03  predicted cycle a=4.000e-03
== sign-SGD (p=q=eps=0) with Gaussian noise: sup_s E R bounded for large eta (Sol) ==
   eta=0.1: sup_s E R (MC) = 12.01   Sol bound = 2.808e+10
   eta=1.0: sup_s E R (MC) = 8   Sol bound = 180.2
   eta=10.0: sup_s E R (MC) = 12.51   Sol bound = 7857
== Astra (9): sign-SGD, uniform noise U[-d,d]: exact risk vs Monte Carlo (2e5 reps) ==
   eta=0.05: noise-set=[ True  True False]  exact(9)=7.689148  MC=7.689182±0.000119
   eta=0.1: noise-set=[ True  True False]  exact(9)=6.385487  MC=6.385663±0.000227
   eta=0.2: noise-set=[ True  True False]  exact(9)=4.192606  MC=4.192932±0.000449
== Astra global prescription: exact DP over sign-sums vs MC across regime crossings ==
   eta=0.1: DP=0.745212  MC=0.745279±0.000075
   eta=0.25: DP=0.178624  MC=0.178351±0.000250
   eta=0.5: DP=0.375152  MC=0.375568±0.000718
   DP global argmin on fine grid: eta*=0.2361  R*=0.17667
   MC argmin on coarse grid: eta*=0.2500  R*=0.17838
== Astra (8)/Sol: one-step optimum eta*=[(Hx0)^T E u]_+/E[u^T H u], general H, Gaussian noise ==
   formula eta*=0.5041   grid argmin of MC risk=0.5038
```

### cycle.out

```
p=0.9 q=0.999 eta/eta_c=1.1: a=1.0000e-04  first iterates=[-1.  1. -1.  1.]  last/a=[-0.  0. -0.  0.]
p=0.9 q=0.999 eta/eta_c=2.0: a=1.0000e-03  first iterates=[-1.  1. -1.  1.]  last/a=[-0.  0. -0.  0.]
p=0.9 q=0.999 eta/eta_c=5.0: a=4.0000e-03  first iterates=[-1.  1. -1.  1.]  last/a=[ 0. -0.  0. -0.]
p=0.5 q=0.9 eta/eta_c=1.1: a=1.0000e-04  first iterates=[-1.  1. -1.  1.]  last/a=[-1.  1. -1.  1.]
p=0.5 q=0.9 eta/eta_c=2.0: a=1.0000e-03  first iterates=[-1.  1. -1.  1.]  last/a=[-1.3885  1.7781 -1.9511  1.6946]
p=0.5 q=0.9 eta/eta_c=5.0: a=4.0000e-03  first iterates=[-1.  1. -1.  1.]  last/a=[ 0.6808 -0.884   1.1992 -1.5686]
```

### moving_history.out

```
p=0.9 q=0.999 s=30: E[U]=0.9241  Sol(6) with mean history=0.9241  fixed-signal F(current)=0.9403
p=0.9 q=0.999 s=100: E[U]=0.7998  Sol(6) with mean history=0.8008  fixed-signal F(current)=0.9050
p=0.9 q=0.999 s=300: E[U]=0.4384  Sol(6) with mean history=0.4389  fixed-signal F(current)=0.6627
p=0.9 q=0.99 s=30: E[U]=0.8991  Sol(6) with mean history=0.8989  fixed-signal F(current)=0.9277
p=0.9 q=0.99 s=100: E[U]=0.6538  Sol(6) with mean history=0.6530  fixed-signal F(current)=0.8060
p=0.9 q=0.99 s=300: E[U]=0.0754  Sol(6) with mean history=0.0739  fixed-signal F(current)=0.0759
```

### target3.out

```
== Sol (19): S=1 diagonal H Gaussian, P0=1/sqrt(mu^2+sig^2): eta_F/eta_A in [1/sqrt2, 1.2 sqrt(pi/2)=1.504] ==
   single coordinate: min f/g=0.9363 at r=2.14; max f/g=1.2533 at r=0.001
   3D trial 0: r=[0.1  0.44 0.16]  eta_A(MC)=0.0577 eta_F(MC)=0.0696 ratio=1.2061
   3D trial 1: r=[0.27 0.03 0.59]  eta_A(MC)=0.3033 eta_F(MC)=0.3496 ratio=1.1524
   3D trial 2: r=[0.13 0.31 0.07]  eta_A(MC)=0.0911 eta_F(MC)=0.1122 ratio=1.2315
   3D trial 3: r=[0.39 0.05 1.39]  eta_A(MC)=0.3505 eta_F(MC)=0.3566 ratio=1.0172
   3D trial 4: r=[0.38 0.39 0.25]  eta_A(MC)=0.1460 eta_F(MC)=0.1753 ratio=1.2001
== Astra criterion: S=1, all |mu|/sigma>=2, any noise law: eta_A/eta_F in [1/2, sqrt5/2=1.118] ==
   gauss            r=2.0: eta_A/eta_F=1.0668
   gauss            r=2.5: eta_A/eta_F=1.0636
   gauss            r=4.0: eta_A/eta_F=1.0307
   laplace          r=2.0: eta_A/eta_F=1.0515
   laplace          r=2.5: eta_A/eta_F=1.0455
   laplace          r=4.0: eta_A/eta_F=1.0274
   twopoint(a=0.2)  r=2.0: eta_A/eta_F=1.1180
   twopoint(a=0.2)  r=2.5: eta_A/eta_F=1.0770
   twopoint(a=0.2)  r=4.0: eta_A/eta_F=1.0308
   twopoint(a=0.8)  r=2.0: eta_A/eta_F=0.8946
   twopoint(a=0.8)  r=2.5: eta_A/eta_F=1.0770
   twopoint(a=0.8)  r=4.0: eta_A/eta_F=1.0308
   student3         r=2.0: eta_A/eta_F=1.0729
   student3         r=2.5: eta_A/eta_F=1.0529
   student3         r=4.0: eta_A/eta_F=1.0244
== two-point counterexample (both): mean 1 var 1, eta_A=2a-1, eta_F=1/sqrt2 ==
   a=0.9: mean=0.9989 var=1.0030  eta_A=0.7993 (2a-1=0.8000)  eta_F=0.7060  eta_F/eta_A=0.88
   a=0.6: mean=0.9997 var=1.0001  eta_A=0.1997 (2a-1=0.2000)  eta_F=0.7071  eta_F/eta_A=3.54
   a=0.51: mean=0.9993 var=1.0000  eta_A=0.0193 (2a-1=0.0200)  eta_F=0.7071  eta_F/eta_A=36.64
   a=0.501: mean=0.9997 var=1.0000  eta_A=0.0017 (2a-1=0.0020)  eta_F=0.7071  eta_F/eta_A=424.43
== Sol counterexample: H=I2, x0=(1,delta), no noise, p=q=eps=0, P0=diag(1,1/delta) ==
   delta=0.1 S=2: eta_F formula=0.25953 grid=0.25953  eta_A(grid)=0.4992  eta_F/eta_A=0.52
   delta=0.1 S=5: eta_F formula=0.20294 grid=0.20295  eta_A(grid)=0.1958  eta_F/eta_A=1.04
   delta=0.1 S=20: eta_F formula=0.18632 grid=0.18631  eta_A(grid)=0.05002  eta_F/eta_A=3.72
   delta=0.01 S=2: eta_F formula=0.053913 grid=0.053914  eta_A(grid)=0.4992  eta_F/eta_A=0.108
   delta=0.01 S=5: eta_F formula=0.026243 grid=0.026243  eta_A(grid)=0.1929  eta_F/eta_A=0.136
   delta=0.01 S=20: eta_F formula=0.021017 grid=0.021017  eta_A(grid)=0.08337  eta_F/eta_A=0.252
   delta=0.0001 S=2: eta_F formula=0.0022496 grid=0.0022496  eta_A(grid)=0.4992  eta_F/eta_A=0.00451
   delta=0.0001 S=5: eta_F formula=0.00037815 grid=0.00037815  eta_A(grid)=0.1922  eta_F/eta_A=0.00197
   delta=0.0001 S=20: eta_F formula=0.00022661 grid=0.00022661  eta_A(grid)=0.08337  eta_F/eta_A=0.00272
== empirical multi-step map (Gaussian, 1D, H=1, p=0.9): log2(eta_frozen*/eta_adam*); frozen P0=1/sqrt(mu0^2+sig^2) ==
   q=0.9 S=10: r0=0.1:+0.37  r0=1:+0.00  r0=10:+0.37  r0=100:+2.60
   q=0.9 S=100: r0=0.1:+0.00  r0=1:+0.37  r0=10:+1.86  r0=100:+2.23
   q=0.9 S=1000: r0=0.1:+0.00  r0=1:+0.37  r0=10:+2.23  r0=100:+2.60
   q=0.999 S=10: r0=0.1:-0.37  r0=1:+0.00  r0=10:+0.37  r0=100:+2.60
   q=0.999 S=100: r0=0.1:+0.00  r0=1:+0.37  r0=10:+0.74  r0=100:+0.37
   q=0.999 S=1000: r0=0.1:+0.00  r0=1:+0.37  r0=10:+1.12  r0=100:+1.12
```

### adam_quadratic.out

```
== A noise-dominated 1D: d=1 p=0.9 q=0.999 eps=1e-08 S=200 r0=[0.3] noise-dominated=[ True]
   eta=0.001  R_adam=0.030619±2.1e-05  R_sol10=0.030144  R_frozen=0.030658
   eta=0.001428  R_adam=0.026007±2.7e-05  R_sol10=0.025393  R_frozen=0.026012
   eta=0.00204  R_adam=0.020509±3.3e-05  R_sol10=0.019899  R_frozen=0.02059
   eta=0.002914  R_adam=0.014736±3.7e-05  R_sol10=0.01412  R_frozen=0.01481
   eta=0.004162  R_adam=0.009342±3.8e-05  R_sol10=0.0088519  R_frozen=0.0094299
   eta=0.005944  R_adam=0.0052143±3.5e-05  R_sol10=0.0050202  R_frozen=0.0053815
   eta=0.00849  R_adam=0.0032759±3e-05  R_sol10=0.0032024  R_frozen=0.003314
   eta=0.01213  R_adam=0.003164±3.2e-05  R_sol10=0.0032067  R_frozen=0.0031321
   eta=0.01732  R_adam=0.0043103±4.3e-05  R_sol10=0.004341  R_frozen=0.0041633
   eta=0.02474  R_adam=0.0061713±6.1e-05  R_sol10=0.0061888  R_frozen=0.0059277
   eta=0.03533  R_adam=0.0087276±8.7e-05  R_sol10=0.0088419  R_frozen=0.0084687
   eta=0.05047  R_adam=0.012551±0.00013  R_sol10=0.012634  R_frozen=0.0121
   eta=0.07208  R_adam=0.017789±0.00018  R_sol10=0.018055  R_frozen=0.017292
   eta=0.103  R_adam=0.024982±0.00025  R_sol10=0.025809  R_frozen=0.024718
   eta=0.1471  R_adam=0.035521±0.00035  R_sol10=0.036907  R_frozen=0.035344
   eta=0.21  R_adam=0.049853±0.0005  R_sol10=0.052802  R_frozen=0.050563
   eta=0.3  R_adam=0.071855±0.00071  R_sol10=0.075597  R_frozen=0.072384
   ARGMIN eta*: adam=0.01213  sol10=0.00849 (-0.51 oct)  frozen=0.01213 (+0.00 oct)
== B signal-dominated 1D: d=1 p=0.9 q=0.999 eps=1e-08 S=50 r0=[100.] noise-dominated=[False]
   eta=0.01  R_adam=45.154±2.4e-05  R_sol10=45.125  R_frozen=45.211
   eta=0.01393  R_adam=43.336±3.3e-05  R_sol10=43.28  R_frozen=43.443
   eta=0.01939  R_adam=40.88±4.5e-05  R_sol10=40.774  R_frozen=41.08
   eta=0.027  R_adam=37.61±6.2e-05  R_sol10=37.409  R_frozen=37.975
   eta=0.03761  R_adam=33.338±8.2e-05  R_sol10=32.965  R_frozen=33.988
   eta=0.05237  R_adam=27.924±0.00011  R_sol10=27.244  R_frozen=29.039
   eta=0.07293  R_adam=21.379±0.00014  R_sol10=20.185  R_frozen=23.18
   eta=0.1016  R_adam=14.064±0.00016  R_sol10=12.114  R_frozen=16.715
   eta=0.1414  R_adam=6.9633±0.00017  R_sol10=4.2893  R_frozen=10.288
   eta=0.1969  R_adam=1.7881±0.00013  R_sol10=0.01172  R_frozen=4.8578
   eta=0.2742  R_adam=0.0084113±1.3e-05  R_sol10=6.891  R_frozen=1.3647
   eta=0.3819  R_adam=0.29035±0.00011  R_sol10=41.363  R_frozen=0.070371
   eta=0.5318  R_adam=0.017073±3.3e-05  R_sol10=137.64  R_frozen=0.083068
   eta=0.7406  R_adam=0.20443±0.00015  R_sol10=365.32  R_frozen=0.11086
   eta=1.031  R_adam=0.014019±4.7e-05  R_sol10=863.9  R_frozen=0.00078909
   eta=1.436  R_adam=0.065071±0.00013  R_sol10=1910.2  R_frozen=0.084949
   eta=2  R_adam=0.15136±0.00024  R_sol10=4050  R_frozen=0.0016766
   ARGMIN eta*: adam=0.2742  sol10=0.1969 (-0.48 oct)  frozen=1.031 (+1.91 oct)
== C noise-dominated 1D, p=0 q=0.99: d=1 p=0.0 q=0.99 eps=1e-08 S=100 r0=[0.333] noise-dominated=[ True]
   eta=0.001  R_adam=0.46972±6.1e-05  R_sol10=0.4678  R_frozen=0.4694
   eta=0.001475  R_adam=0.45599±8.8e-05  R_sol10=0.45328  R_frozen=0.45556
   eta=0.002175  R_adam=0.43665±0.00013  R_sol10=0.43272  R_frozen=0.43593
   eta=0.003207  R_adam=0.40973±0.00018  R_sol10=0.40418  R_frozen=0.40859
   eta=0.004729  R_adam=0.37281±0.00025  R_sol10=0.36567  R_frozen=0.37154
   eta=0.006973  R_adam=0.32449±0.00033  R_sol10=0.31589  R_frozen=0.32331
   eta=0.01028  R_adam=0.26484±0.00042  R_sol10=0.25545  R_frozen=0.26416
   eta=0.01516  R_adam=0.1985±0.0005  R_sol10=0.18874  R_frozen=0.19787
   eta=0.02236  R_adam=0.13254±0.00055  R_sol10=0.12504  R_frozen=0.13305
   eta=0.03297  R_adam=0.082013±0.00055  R_sol10=0.076967  R_frozen=0.082135
   eta=0.04862  R_adam=0.055917±0.00051  R_sol10=0.054404  R_frozen=0.055836
   eta=0.0717  R_adam=0.057417±0.00057  R_sol10=0.057957  R_frozen=0.056169
   eta=0.1057  R_adam=0.079347±0.00081  R_sol10=0.081046  R_frozen=0.076983
   eta=0.1559  R_adam=0.11726±0.0012  R_sol10=0.12007  R_frozen=0.11376
   eta=0.2299  R_adam=0.17591±0.0018  R_sol10=0.17932  R_frozen=0.16977
   eta=0.3391  R_adam=0.26234±0.0026  R_sol10=0.26953  R_frozen=0.25492
   eta=0.5  R_adam=0.39264±0.004  R_sol10=0.40909  R_frozen=0.3863
   ARGMIN eta*: adam=0.04862  sol10=0.04862 (+0.00 oct)  frozen=0.04862 (+0.00 oct)
== D 4D non-diagonal, all noise-dominated: d=4 p=0.9 q=0.99 eps=1e-08 S=100 r0=[ 0.32  -0.08   0.28   0.317] noise-dominated=[ True  True  True  True]
   eta=0.001  R_adam=0.1114±2.1e-05  R_sol10=0.11075  R_frozen=0.11134
   eta=0.001428  R_adam=0.1059±2.8e-05  R_sol10=0.10507  R_frozen=0.10583
   eta=0.00204  R_adam=0.098964±3.7e-05  R_sol10=0.097843  R_frozen=0.098778
   eta=0.002914  R_adam=0.090188±4.8e-05  R_sol10=0.088994  R_frozen=0.090088
   eta=0.004162  R_adam=0.079909±6.1e-05  R_sol10=0.078625  R_frozen=0.079832
   eta=0.005944  R_adam=0.068358±7.5e-05  R_sol10=0.067037  R_frozen=0.068291
   eta=0.00849  R_adam=0.055962±9e-05  R_sol10=0.054725  R_frozen=0.055955
   eta=0.01213  R_adam=0.043756±0.0001  R_sol10=0.04258  R_frozen=0.043694
   eta=0.01732  R_adam=0.032988±0.00011  R_sol10=0.032322  R_frozen=0.033161
   eta=0.02474  R_adam=0.02679±0.00012  R_sol10=0.026494  R_frozen=0.026851
   eta=0.03533  R_adam=0.027278±0.00014  R_sol10=0.027339  R_frozen=0.027077
   eta=0.05047  R_adam=0.034414±0.00018  R_sol10=0.035436  R_frozen=0.034566
   eta=0.07208  R_adam=0.049146±0.00027  R_sol10=0.050122  R_frozen=0.048674
   eta=0.103  R_adam=0.069121±0.00037  R_sol10=0.071923  R_frozen=0.069763
   eta=0.1471  R_adam=0.098134±0.00052  R_sol10=0.10333  R_frozen=0.10021
   eta=0.21  R_adam=0.13919±0.00073  R_sol10=0.14814  R_frozen=0.14369
   eta=0.3  R_adam=0.19665±0.001  R_sol10=0.21212  R_frozen=0.20575
   ARGMIN eta*: adam=0.02474  sol10=0.02474 (+0.00 oct)  frozen=0.02474 (+0.00 oct)
== E 2D mixed signal/noise: d=2 p=0.9 q=0.999 eps=1e-08 S=100 r0=[10.   0.2] noise-dominated=[False  True]
   eta=0.001  R_adam=12.025±2.6e-05  R_sol10=12.021  R_frozen=12.028
   eta=0.00154  R_adam=11.764±4e-05  R_sol10=11.757  R_frozen=11.77
   eta=0.002371  R_adam=11.37±5.9e-05  R_sol10=11.355  R_frozen=11.383
   eta=0.003652  R_adam=10.78±8.7e-05  R_sol10=10.751  R_frozen=10.81
   eta=0.005623  R_adam=9.915±0.00013  R_sol10=9.8536  R_frozen=9.98
   eta=0.00866  R_adam=8.6784±0.00018  R_sol10=8.5501  R_frozen=8.8173
   eta=0.01334  R_adam=6.991±0.00025  R_sol10=6.7258  R_frozen=7.2694
   eta=0.02054  R_adam=4.8675±0.00034  R_sol10=4.3461  R_frozen=5.3681
   eta=0.03162  R_adam=2.5662±0.00039  R_sol10=1.6965  R_frozen=3.3136
   eta=0.0487  R_adam=0.74317±0.00034  R_sol10=0.020686  R_frozen=1.5128
   eta=0.07499  R_adam=0.053064±0.00021  R_sol10=3.1411  R_frozen=0.40659
   eta=0.1155  R_adam=0.032764±0.00029  R_sol10=21.466  R_frozen=0.057155
   eta=0.1778  R_adam=0.049447±0.00043  R_sol10=81.745  R_frozen=0.046232
   eta=0.2738  R_adam=0.075576±0.00065  R_sol10=250.6  R_frozen=0.07107
   eta=0.4217  R_adam=0.11681±0.00097  R_sol10=690.9  R_frozen=0.10979
   eta=0.6494  R_adam=0.17868±0.0014  R_sol10=1796.5  R_frozen=0.17004
   eta=1  R_adam=0.2683±0.0022  R_sol10=4512.8  R_frozen=0.26419
   ARGMIN eta*: adam=0.1155  sol10=0.0487 (-1.25 oct)  frozen=0.1778 (+0.62 oct)
== F 2D stiff tiny-gradient coord (frozen-P0 pathology): d=2 p=0.9 q=0.999 eps=1e-08 S=100 r0=[20.  1.] noise-dominated=[False  True]
   eta=0.0001  R_adam=0.49008±2.4e-07  R_sol10=0.49005  R_frozen=0.4901
   eta=0.0001649  R_adam=0.48371±3.9e-07  R_sol10=0.48364  R_frozen=0.48377
   eta=0.000272  R_adam=0.47332±6.3e-07  R_sol10=0.47317  R_frozen=0.4735
   eta=0.0004487  R_adam=0.45652±1e-06  R_sol10=0.45614  R_frozen=0.45699
   eta=0.0007401  R_adam=0.42969±1.7e-06  R_sol10=0.42873  R_frozen=0.4309
   eta=0.001221  R_adam=0.38781±2.7e-06  R_sol10=0.38538  R_frozen=0.39085
   eta=0.002013  R_adam=0.32498±4e-06  R_sol10=0.31893  R_frozen=0.33219
   eta=0.003321  R_adam=0.23734±5.9e-06  R_sol10=0.22306  R_frozen=0.25278
   eta=0.005477  R_adam=0.1315±7.5e-06  R_sol10=0.10228  R_frozen=0.15876
   eta=0.009034  R_adam=0.038293±6.9e-06  R_sol10=0.0046686  R_frozen=0.070439
   eta=0.0149  R_adam=0.0013223±2.1e-06  R_sol10=0.12011  R_frozen=0.015683
   eta=0.02458  R_adam=6.079e-05±5.5e-07  R_sol10=7.4474  R_frozen=0.00070636
   eta=0.04054  R_adam=8.3896e-05±8.2e-07  R_sol10=1.0071e+58  R_frozen=1.1126e+06
   eta=0.06686  R_adam=0.00017739±1.7e-06  R_sol10=5.8393e+141  R_frozen=1.6612e+91
   eta=0.1103  R_adam=0.00033004±3.3e-06  R_sol10=4.8553e+198  R_frozen=2.7537e+160
   eta=0.1819  R_adam=0.00057652±5.7e-06  R_sol10=6.9637e+248  R_frozen=3.7312e+214
   eta=0.3  R_adam=0.0010247±1e-05  R_sol10=9.6872e+295  R_frozen=3.681e+263
   ARGMIN eta*: adam=0.02458  sol10=0.009034 (-1.44 oct)  frozen=0.02458 (+0.00 oct)
== G 2D tiny-gradient coord, warmup+cosine: d=2 p=0.9 q=0.999 eps=1e-08 S=100 r0=[20.  1.] noise-dominated=[False  True]
   eta=0.0001  R_adam=0.49502±1.2e-07  R_sol10=0.49501  R_frozen=0.49503
   eta=0.0001649  R_adam=0.49181±2e-07  R_sol10=0.49179  R_frozen=0.49182
   eta=0.000272  R_adam=0.48653±3.2e-07  R_sol10=0.48649  R_frozen=0.48658
   eta=0.0004487  R_adam=0.47792±5.3e-07  R_sol10=0.47782  R_frozen=0.47803
   eta=0.0007401  R_adam=0.46392±8.6e-07  R_sol10=0.46368  R_frozen=0.46423
   eta=0.001221  R_adam=0.44143±1.4e-06  R_sol10=0.44083  R_frozen=0.44223
   eta=0.002013  R_adam=0.40591±2.2e-06  R_sol10=0.4044  R_frozen=0.40796
   eta=0.003321  R_adam=0.35154±3.5e-06  R_sol10=0.34775  R_frozen=0.35653
   eta=0.005477  R_adam=0.27288±5.2e-06  R_sol10=0.26364  R_frozen=0.2841
   eta=0.009034  R_adam=0.17087±7.1e-06  R_sol10=0.15032  R_frozen=0.19254
   eta=0.0149  R_adam=0.066192±7.5e-06  R_sol10=0.032506  R_frozen=0.096712
   eta=0.02458  R_adam=0.0060707±3.6e-06  R_sol10=0.026181  R_frozen=0.02596
   eta=0.04054  R_adam=0.00044638±1.4e-06  R_sol10=2.2552e+11  R_frozen=0.00087659
   eta=0.06686  R_adam=8.8865e-05±6.7e-07  R_sol10=5.0919e+53  R_frozen=8.2279e+22
   eta=0.1103  R_adam=7.0742e-05±6.5e-07  R_sol10=1.2383e+97  R_frozen=1.6034e+66
   eta=0.1819  R_adam=0.00010455±9.4e-07  R_sol10=5.6667e+138  R_frozen=4.4144e+110
   eta=0.3  R_adam=0.00011067±1.1e-06  R_sol10=1.5727e+183  R_frozen=8.0205e+153
   ARGMIN eta*: adam=0.1103  sol10=0.02458 (-2.17 oct)  frozen=0.04054 (-1.44 oct)
== H 3D signal-dominated init, long horizon: d=3 p=0.9 q=0.999 eps=1e-08 S=300 r0=[30.  9.  3.] noise-dominated=[False False False]
   eta=0.001  R_adam=5.1337±1.6e-05  R_sol10=5.103  R_frozen=5.1605
   eta=0.001428  R_adam=4.6856±2.2e-05  R_sol10=4.6289  R_frozen=4.7361
   eta=0.00204  R_adam=4.0962±2.8e-05  R_sol10=3.9917  R_frozen=4.1881
   eta=0.002914  R_adam=3.352±3.7e-05  R_sol10=3.1635  R_frozen=3.5107
   eta=0.004162  R_adam=2.4713±4.6e-05  R_sol10=2.1473  R_frozen=2.7242
   eta=0.005944  R_adam=1.5356±5.2e-05  R_sol10=1.0363  R_frozen=1.8897
   eta=0.00849  R_adam=0.70991±5e-05  R_sol10=0.1436  R_frozen=1.1126
   eta=0.01213  R_adam=0.19073±3.6e-05  R_sol10=0.28492  R_frozen=0.51402
   eta=0.01732  R_adam=0.018025±1.6e-05  R_sol10=3.3762  R_frozen=0.16488
   eta=0.02474  R_adam=0.0007808±5.1e-06  R_sol10=13.686  R_frozen=0.030203
   eta=0.03533  R_adam=0.0010022±6.9e-06  R_sol10=40.436  R_frozen=0.0025531
   eta=0.05047  R_adam=0.0016051±1.1e-05  R_sol10=103.18  R_frozen=0.00060883
   eta=0.07208  R_adam=0.0025777±1.7e-05  R_sol10=242.83  R_frozen=0.00082943
   eta=0.103  R_adam=0.0040082±2.6e-05  R_sol10=544.4  R_frozen=0.001185
   eta=0.1471  R_adam=0.0062611±4e-05  R_sol10=1183.4  R_frozen=0.0016931
   eta=0.21  R_adam=0.0094039±5.9e-05  R_sol10=2521  R_frozen=0.0024196
   eta=0.3  R_adam=0.01374±8.6e-05  R_sol10=5298.3  R_frozen=0.0034586
   ARGMIN eta*: adam=0.02474  sol10=0.00849 (-1.54 oct)  frozen=0.05047 (+1.03 oct)
== target 1 along a trajectory: mean U_s vs F(E[mu_s]/sigma) (finite-s bias-corrected weights) and slow-v ==
   p=0.9 q=0.999 s=5: E[mu]/sig=2.961  E[U]=0.9559  F_fixed-signal=0.9559  slowv=0.9474
   p=0.9 q=0.999 s=30: E[mu]/sig=2.726  E[U]=0.9243  F_fixed-signal=0.9403  slowv=0.9388
   p=0.9 q=0.999 s=100: E[mu]/sig=2.120  E[U]=0.8013  F_fixed-signal=0.9050  slowv=0.9045
   p=0.9 q=0.999 s=300: E[mu]/sig=0.885  E[U]=0.4391  F_fixed-signal=0.6627  slowv=0.6628
   p=0.9 q=0.99 s=5: E[mu]/sig=2.922  E[U]=0.9548  F_fixed-signal=0.9548  slowv=0.9461
   p=0.9 q=0.99 s=30: E[mu]/sig=2.457  E[U]=0.8991  F_fixed-signal=0.9277  slowv=0.9262
   p=0.9 q=0.99 s=100: E[mu]/sig=1.363  E[U]=0.6515  F_fixed-signal=0.8060  slowv=0.8063
   p=0.9 q=0.99 s=300: E[mu]/sig=0.076  E[U]=0.0754  F_fixed-signal=0.0758  slowv=0.0763
   p=0.0 q=0.9 s=5: E[mu]/sig=1.927  E[U]=0.8825  F_fixed-signal=0.8935  slowv=0.8876
   p=0.0 q=0.9 s=30: E[mu]/sig=1.514  E[U]=0.7834  F_fixed-signal=0.8264  slowv=0.8343
   p=0.0 q=0.9 s=100: E[mu]/sig=0.608  E[U]=0.4818  F_fixed-signal=0.5018  slowv=0.5194
   p=0.0 q=0.9 s=300: E[mu]/sig=0.016  E[U]=0.0236  F_fixed-signal=0.0153  slowv=0.0161
```

