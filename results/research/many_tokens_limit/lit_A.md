# lit_A: proportional / high-dimensional literature for the Q >> n question (worker LA)

Provenance and caveats.
- No source here is in `docs/papers/` (only `dmft.md` = Bordelon-Pehlevan 2205.09653, fixed P, N -> inf; LB's area).
  All entries were read through arXiv abs / ar5iv pages via a summarising fetch tool that returns quotes <= ~125 chars.
  "QUOTED" strings are the tool's returned fragments (not independently re-read in TeX): re-check wording against TeX
  before pasting into RESULT.md. Anything not quoted is my ASSESSMENT or the tool's paraphrase (marked "paraphrase").
- Only the first ~100k chars of each ar5iv page were read; theorem numbers come from that portion.
- Wrong guesses in the brief: 2208.07094 is NOT Paquette (it is a fair-division paper). The Paquette homogenization
  paper is 2205.07069 (verified). 2106.00651 (a guess of mine for Li-Sompolinsky) is a different paper
  (Zavatone-Veth et al.); Li-Sompolinsky NOT FETCHED, nothing attributed.
- Notation: n samples, d input dim, N or p width, n_b batch, T steps, Q = batch x seq tokens per step (engine).

## Master table (what grows, how)

| # | Paper (arXiv) | samples vs width | steps / batch | model, trained layers | param / optimizer |
|---|---|---|---|---|---|
| 1 | Mei-Montanari 1908.05355 | n/d, N/d -> const | none (ridge solution) | 2-layer RF, layer 2 only | fixed random layer 1 |
| 2 | Ba et al. 2205.01445 | n/d, N/d -> const | 1 full-batch step on layer 1, then ridge | 2-layer, layer 1 then 2 | eta=Theta(1) or Theta(sqrt N) ("muP" per paper) |
| 3 | Dandi et al. 2305.18270 | n = Theta(d^l), N=p fixed-ish | 1 step n=O(d^l); multi-step n=Theta(d) | 2-layer, layer 1, a frozen | eta = p d^((l-1)/2) (1 step) |
| 4 | Moniri et al. 2310.07891 | n, d, N proportional | 1 step, eta ~ n^alpha | 2-layer, layer 1 then 2 | eta growing with n |
| 5 | Cui et al. 2402.04980 | n0, n1, d, p, eta all ~ d | 1 large-batch step | 2-layer -> spiked RF | eta = Theta(d) (their scaling) |
| 6 | Ben Arous-Gheissari-Jagannath 2206.04030 | one fresh sample/step, d -> inf | T ~ 1/delta steps, delta = c/d critical | GMM / XOR 2-layer, finite K | SGD, constant delta |
| 7a | Paquette^4 2205.07069 | d^alpha <= n <= d^(1/alpha) | multi-pass, batch 1, T ~ n | least squares / quadratic | SGD, gamma(k/n) |
| 7b | Paquette^2-Xiao-Pennington 2405.15074 | v >= C d; steps arbitrary | one-pass SGD, B=1 | power-law RF, linear head | SGD constant gamma |
| 8 | Celentano-Cheng-Montanari 2112.07572 | n/d -> delta | gradient flow, bounded T | GLM, shallow net k = O(1) | flows |
| 9 | Gerbelot et al. 2210.06591 | n/d = alpha | SGD, batch = finite fraction of n | Gaussian data ERM, width q fixed | constant lr |
| 10 | Koltchinskii-Lounici 1405.2468 | Q samples, effective rank r(Sigma) | none | covariance estimation | n/a |
| 11a | Dandi et al. 2402.03220 | n = alpha d | T = 2 steps, same batch reused | 2-layer, layer 1, a frozen | DMFT (rigorous) |
| 11b | Arnaboldi et al. 2406.02157 | n_b <= d^(l/2) | one-pass, fresh batch/step | 2-layer p = k = 1 | gamma = gamma0 d^-delta |
| 12 | Cui-Krzakala-Zdeborova 2302.00375 | n, d, k proportional | none (Bayes / RF / ridge) | deep random target, extensive width | n/a |
| 13 | Fan-Wang 2601.21093 | n_b = n^alpha, alpha in [0,1) | multi-pass | multi-index | "critical" lr |

## Entries

### 1. Mei-Montanari, "The generalization error of random features regression: Precise asymptotics and double descent curve", 1908.05355
- Grows: d, N (features), n (samples) with N/d = psi1, n/d = psi2 fixed. Model: 2-layer RF, only layer 2 trained (ridge).
- QUOTED (Sec. 1): "N,n,d lie in a proportional asymptotics regime."
- QUOTED (Sec. 5, Assumption 2): "Defining psi_{1,d}=N/d and psi_{2,d}=n/d, we assume that the following limits exist in (0,inf)".
- Theorem 2 (Sec. 5.1; paraphrase): test error converges to a closed form F1^2 B + (tau^2+F*^2) V + F*^2. Remark 5 (paraphrase):
  the nonlinear part of the target acts as extra noise, RF "only estimates the linear component".
- ASSESSMENT (i): no exponent statement; at N ~ d ~ n the effect of the sample count is a constant ratio psi2 entering B, V.
  (ii) No feature learning, no Adam, one layer: irrelevant to mu-P dynamics except as the "frozen features, n >> N" endpoint
  (psi2 -> inf gives the population kernel limit). (iii) The Gram matrix of features is a proportional-regime object; spectral
  quantities (inverses) change at constant order when n/N is O(1), averaged ones do not.

### 2. Ba, Erdogdu, Suzuki, Wang, Wu, Yang, "High-dimensional asymptotics of feature learning: how one gradient step improves the representation", 2205.01445 (NeurIPS 2022)
- Grows: n, d, N jointly (n/d -> psi1, N/d -> psi2). One full-batch step (1/n over all n points) on layer 1, then ridge on layer 2
  (tool reading: the paper does not specify a minibatch).
- QUOTED (Sec. 1): number of data n, input dim d, features N "jointly tend to infinity".
- QUOTED (Sec. 4.3): "Now we take one gradient step with large learning rate." Sec. 1.1 / 3.1 (paraphrase): eta = Theta(sqrt N) "coincides with
  the maximal update parameterization" (Yang-Hu).
- Proposition 2, Sec. 3.1 (paraphrase): first-step gradient "can be approximated in operator norm by a rank-1 matrix". Theorem 3, Sec. 3.2
  (eta = Theta(1)): BBP-type transition, spike iff theta_1 > psi2^(1/4).
- ASSESSMENT (i): YES, informative for the engine: with n ~ N ~ d the batch gradient (full rank <= min(n,N)) is rank one + bulk in OPERATOR
  norm; the bulk has entries of the size of the init-noise-free CLT part but is not negligible in Frobenius norm. So "rank of the update" is
  NOT the useful class: effective rank O(1) at maximal lr. This is the "signal in a spike, noise in a bulk" decomposition whose spike gets the
  LLN (correlated) scaling and whose bulk gets CLT scaling, at proportional n/N. The mu-P lr eta = Theta(sqrt N) is exactly where the spike matters.
  (ii) One step, SGD (no Adam), 2 layers, Gaussian data. Adam would sign-ify the bulk: not covered. (iii) alignment class: spike vs bulk split
  is the same LLN/CLT split the engine already uses; n/d only changes constants (BBP threshold), not which class. Caveat: the sample size
  appears at constant ratio, so exponents are in a regime n ~ N, not n >> N.

### 3. Dandi, Krzakala, Loureiro, Pesce, Stephan, "How two-layer neural networks learn, one (giant) step at a time", 2305.18270
- Grows: batch n vs d: n = Theta(d^l) for l-th Hermite direction; p (width) large but fixed power of d is not scaled; one step, lr eta = p d^((l-1)/2).
- QUOTED (Sec. 2.1): "However, feature learning remains limited in this regime since we prove only a single direction can be learned." (n = O(d)).
- QUOTED (Sec. 2.1): "Surpassing the single direction approximation with a single step requires a larger batch size with at least" n = O(d^2).
- Theorem 5 (Sec. 3.3, eq. 16; paraphrase): n = Omega(d^l) and nonzero l-th Hermite coefficient => alignment with learned subspace, eta = p d^((l-1)/2).
  Theorem 7 (Sec. 3.4): n = Theta(d), several steps learn a staircase.
- ASSESSMENT (i): the strongest direct evidence that the BATCH SIZE changes WHAT is learned in one step, in powers of d: more samples per step reveal
  higher-order (smaller-signal) components of the gradient, and the matching lr exponent changes with l. So the effective lr exponent is
  data-dependent through batch size: a genuine exponent change, not a constant, but in the regime where the data/teacher has structure of order l.
  (ii) Mean-field-like with a frozen at init; SGD; no Adam, depth 2. (iii) For the engine: when n_b >> d^l the gradient's higher-order signal
  exceeds sampling noise: signal-to-noise per entry rises with n_b, so a SNR-class assumption (signal vs noise in the batch gradient) is NOT
  invariant in n_b. The engine's LLN-vs-CLT statement is about alignment at fixed Q; here Q (per-step n) decides which part of the signal is detectable.

### 4. Moniri, Lee, Hassani, Dobriban, "A theory of non-linear feature learning with one gradient step in two-layer neural networks", 2310.07891 (ICML 2024)
- Grows: n, d, N proportional; 2n samples (n for the step, n for ridge); eta ~ n^alpha, alpha in (0, 1/2).
- QUOTED (Cond. 2.1): "We assume that the sample size n, dimension d, and width of hidden layer N all tend to infinity with" d/n -> phi, d/N -> psi.
- Theorem 3.1 (paraphrase): for alpha in ((l-1)/(2l), l/(2l+2)) the feature matrix gains l separated spikes. Section 1 / Cor. 4.4: "after one gradient step
  with sufficiently large step size, the model can fit nonlinear components".
- ASSESSMENT (i): lr exponent chosen per target degree: number of spikes (rank of the learned part) is a function of the lr exponent, independent of n/d.
  Exponent-of-lr vs sample-size: the lr is tied to n (eta ~ n^alpha), so "update size" exponents depend on n; a mu-P-type rule would fix eta in N, not n.
  (ii) One step, SGD, 2 layers. (iii) The rank of the effective update is set by lr, not by min(Q, n): relevant to the engine's rank counting.

### 5. Cui, Pesce, Dandi, Krzakala, Lu, Zdeborova, Loureiro, "Asymptotics of feature learning in two-layer networks after one gradient-step", 2402.04980 (ICML 2024)
- QUOTED (Sec. 2): "n0, n1, d, p, eta -> inf at fixed ratios alpha0 = n0/d, alpha = n1/d, beta = p/d, eta~ = eta/d."
- Sec. 2 (paraphrase): single step of large-batch GD on n0 samples; eta = Theta(d) "is sufficient to go beyond a linear approximation of f*".
- Result 3.1 / 3.2 / 3.3 (paraphrase): trained first layer = bulk W + rank-one spike r u v^T / sqrt d ("spiked random features"); conditional Gaussian
  equivalence; replica (NON-rigorous) test error; "a rigorous proof as future work".
- ASSESSMENT (i): confirms 2 and 4: after maximal-lr step, the update = spike + bulk; effects of n are in constants (alpha0 in c, r, gamma).
  (ii) Same limits: one step, 2 layers, SGD. (iii) Width p = beta d scales WITH d, so the p/n_samples ratio is O(1), the exact regime Q ~ n;
  the result says the learned structure is low-rank while the bulk behaves as an RF: consistent with the engine's CLT classification for the bulk. Not rigorous.

### 6. Ben Arous, Gheissari, Jagannath, "High-dimensional limit theorems for SGD: effective dynamics and critical scaling", 2206.04030
- Grows: d (data dim) -> inf; ONE fresh sample per step; step delta = c/d is critical; time t <-> t/delta steps; finite-dim summary statistics.
- QUOTED (Abstract): "a new correction term appears which changes the phase diagram" (tool-returned fragment); Thm 2.3 (paraphrase): scaling
  limit as ODE/SDE for summary statistics; sub-critical lr: classical population gradient flow; critical lr: corrector + diffusion terms.
- ASSESSMENT (i): HIGHLY relevant for batch-size exponents, but in the other direction: the sample count per step is 1 while the lr is the critical
  parameter; changing n_b rescales the diffusion term by 1/n_b and thus moves the critical lr: delta* ~ n_b/d (consistent with 11b's lr exponent
  delta* = l/2 - mu, ASSESSMENT). So lr(Q) scaling is determined by the SDE structure (the engine's sde.py axis), and the width does not enter at all
  (K finite). (ii) SGD only, small K; no mu-P. (iii) Gradient SNR per step is Theta(1) in the diffusion sense: signal vs noise (drift vs volatility) changes
  class at the critical scale, i.e. the "noise term" appears at delta ~ 1/d; for Q fresh tokens per step the same happens at lr ~ Q/d-ish.

### 7a. C. Paquette, E. Paquette, Adlam, Pennington, "Homogenization of SGD in high-dimensions: exact dynamics and generalization properties", 2205.07069
- Grows: n, d polynomially related: QUOTED (Sec. 1.1, Assumption 1): "There is an alpha in (0,1) so that d^alpha <= n <= d^(1/alpha)."
  QUOTED (Sec. 1.1): "but we do not require that they are proportional." Batch: QUOTED (Sec. 1.2): "the batch size is one." Multi-pass.
- Sec. 1.3 (eq. 5; paraphrase): HSGD dX = -gamma grad f dt + gamma sqrt((2/n) L grad^2 L) dB; time unit = n SGD steps. Thm 1.1, 1.3, 1.4: concentration
  of risk around a Volterra equation, SGD ~ HSGD for n >= d^eps.
- ASSESSMENT (i): the SGD noise term is (2/n) L Hess: noise amplitude relative to drift is 1/n per unit time, i.e. at batch 1 the noise/drift ratio
  per EPOCH is controlled by n/d. Polynomial (not just proportional) n vs d is allowed: the Volterra kernel is deterministic in the whole polynomial
  range (strongest "n >> d" statement in this table; but quadratic loss, linear model). (ii) Linear regression only; SGD. (iii) For the engine's
  "SDE factors on top" (sde.py), HSGD is the exact high-dim form of the batch-size/learning-rate rule for a linear model; it shows no new
  exponent for n >> d besides the 1/n noise factor.

### 7b. E. Paquette, C. Paquette, Xiao, Pennington, "4+3 phases of compute-optimal neural scaling laws", 2405.15074
- Grows: v >= C d (QUOTED Def. 1.1, as returned: "v >= C d with C > 1"), one-pass SGD, B = 1 (footnote 7), steps r arbitrary; compute = (iterations x batch) x
  parameters (eq. 2).
- Thm 2.1 (paraphrase): two-sided bound P(r) between F(r)+(K*F)(r) and F(r)+C (K*F)(r), eq. (13), for gamma B r > M; Remark 2.1: for 2 alpha < 1, kernel norm
  grows with v, so gamma ~ v^(2 alpha - 1) must shrink (tool paraphrase).
- ASSESSMENT (i): learning-rate exponent in the model width changes across phases (alpha < 1/2) depending on data covariance spectrum, i.e. exponents CAN
  switch class with data power-law at fixed other axes. (ii) Linear head, SGD, no depth. (iii) Same takeaway as 7a: the SGD-noise kernel K and the
  signal F decouple; B enters only through gamma B.

### 8. Celentano, Cheng, Montanari, "The high-dimensional asymptotics of first order methods with random data", 2112.07572
- QUOTED (Intro): n/d -> delta in (0, inf) ("under a proportional asymptotics, namely"); "This characterization holds over time horizons of order one."
- Thm 1, 2 (Sec. 3.2; paraphrase): DMFT system well posed; empirical distribution of the flow's trajectories converges to its law. Universality in sub-Gaussian entries. Number of columns k fixed.
- ASSESSMENT (i): exact (n,d)-joint theory for FULL-BATCH gradient flow with random design: all constants depend on delta = n/d, no exponent
  changes inside the theory. Time O(1) only (no long horizon). (ii) GLMs, shallow nets with k = O(1) hidden units: not width-scaled feature learning.
  Full batch only. (iii) Response/correlation functions: the effective dynamic has memory (Onsager) terms from the sample-sample correlation:
  these are the proportional-regime analog of "backward products W0^T g" — a non-negligible correction at n/d = O(1), which vanishes as n/d -> 0
  (or d/n -> 0 gives the population limit). Closest rigorous template for a joint (n, d) theory.

### 9. Gerbelot, Troiani, Mignacco, Krzakala, Zdeborova, "Rigorous dynamical mean field theory for stochastic gradient descent methods", 2210.06591
- QUOTED (Sec. 3.2, A1): "the dimensions of the problem n,d go to infinity with finite ratio n/d".
- QUOTED (Sec. 3.1): "Notice that our characterization requires that the size of the training mini-batch be a finite fraction of the full dataset."
  Constant step gamma.
- Thm 2 (Sec. 3.2; paraphrase): "Our main result": SGD with extensive batch, Gaussian data, converges to a DMFT process; Cor. 3 low-dim limit; Thm 4 sample splitting.
- ASSESSMENT (i): the first rigorous SGD result with batch ∝ n; batch size (as a fraction) enters as a constant. (ii) Gaussian data, ERM, shallow
  nets of fixed width; SGD, no Adam. NOT the n_b << n / online regime. (iii) shows the whole mini-batch/sample-split structure is O(1) constants
  in the proportional regime; no exponent statement.

### 10. Koltchinskii, Lounici, "Concentration inequalities and moment bounds for sample covariance operators", 1405.2468 (Bernoulli 2017)
- QUOTED (Def. 1, as returned): "r(Sigma) := (E||X||)^2 / ||Sigma||", with r~(Sigma) = E||X||^2/||Sigma||, r <= r~ <~ r.
- QUOTED (eq. 1.3, Thm 4): "E||Sigma^ - Sigma|| ≍ ||Sigma|| (sqrt(r(Sigma)/n) v r(Sigma)/n)" (Gaussian).
- Cor. 2, eq. (2.8) (tool-returned): for t >= 1, with probability >= 1 - e^-t, ||Sigma^ - Sigma|| <= C ||Sigma|| (sqrt(r/n) v r/n v sqrt(t/n) v t/n). Eq. (2.9): L^p moments same order.
- ASSESSMENT (i): n (here Q = tokens) enters ONLY through r(Sigma)/n: the empirical token covariance (feature Gram) concentrates in operator norm
  iff Q >> r(Sigma) (effective rank, not ambient n), which can be << n for power-law spectra. For width n with r ~ n (isotropic features) the threshold
  is Q ~ n; for r ~ n^theta, Q >> n^theta. (ii) Pure covariance estimation; applies to the engine only through a statement "mean-reduced
  over Q tokens, per-step second-moment matrices of layer inputs are within ||Sigma|| sqrt(r/Q) of population". (iii) Directly answers
  "does the batch Gram's behavior change at Q ~ n": operator-norm averaged-Gram reads are population-like iff r(Sigma)/Q -> 0; spectral
  reads (inverse/rank) at Q ~ r(Sigma) are not. Note the bound is for Gaussian / sub-Gaussian data, not heavy-tailed LM tokens.

### 11a. Dandi, Troiani, Arnaboldi, Pesce, Zdeborova, Krzakala, "The benefits of reusing batches for gradient descent in two-layer networks: breaking the curse of information and leap exponents", 2402.03220 (ICML 2024)
- QUOTED (Sec. 1): results are for "extensive batches of size O(d)"; QUOTED (Thm 3.2): "Suppose that n/d = alpha > 0."; directions learned "in T=2 gradient steps"
  (Thm 3.2); Sec. 3.1: "even by re-using batches of size O(d) in a finite number of gradient steps."
- Param (Sec. 2): student sum_j a_j sigma(<w_j,z>/sqrt d), a frozen, a_i ~ (1/p) N(0,1), W trained, explicit regularization lambda; DMFT rigorous via Celentano 2021 and
  Gerbelot 2023 (Sec. 4.2); batch-size-1 case "remains out of the reach of the present technique" (Sec. 4.2).
- ASSESSMENT (i): the same batch reused (non-fresh) breaks the single-pass information-exponent limits: with a fixed finite token set revisited, correlations
  between successive updates are NOT those of fresh i.i.d. batches. Relevant to a "fixed token set" program: after one step, the weights depend on the
  batch, so in-batch alignment differs from fresh-input alignment (engine's in-batch vs fresh). (ii) 2 layers, GD, p finite; no Adam, no mu-P.
  (iii) Reuse only changes constants (alpha) of the dynamics at n ~ d, but changes what is reachable (exponent of d needed), not width exponents.

### 11b. Arnaboldi, Dandi, Krzakala, Loureiro, Pesce, Stephan, "Online learning and information exponents: on the importance of batch size, and time/complexity tradeoffs", 2406.02157 (ICML 2024)
- Setting (Sec. 2): one-pass SGD, fresh batch of size n_b per step, 2-layer student with p hidden units but theory for p = k = 1 (Sec. 3); gamma = gamma0 d^-delta, n_b = n0 d^mu.
- QUOTED (Abstract; tool-returned fragments): "performing gradient updates with large batches" ... "minimizes the training time without changing the total sample complexity"
  (for n_b <~ d^(l/2)).
- Thm 1 (paraphrase): lr condition gamma <= c min(1, n_b d^(-(l/2 v 1)) log^-C d); weak recovery time t <= C gamma^-1 d^((l/2-1) v 0) log d. Eq. 15 (paraphrase):
  optimal exponent delta* = l/2 - mu for mu < l/2, else delta* = 0. Table 1: n_b = d^(l/2): gamma = O(n_b d^(-l/2)).
- ASSESSMENT (i): clearest STATEMENT that the best lr EXPONENT depends on the batch exponent mu and saturates at mu = l/2: beyond it, no further gain in
  time (noise from the "auto-correlation" terms of the loss dominates). This is a Q-dependent regime change at the level of exponents, for width p = 1.
  (ii) Online SGD, p = k = 1, so width-exponents are not tested; no Adam. (iii) Gradient signal-to-noise: the per-step noise is dominated by the
  autocorrelation (self-interaction) term once n_b >~ d^(l/2); a sign/normalised optimizer (Adam) would see a different SNR class. The engine's Adam rule is untested here.

### 12. Cui, Krzakala, Zdeborova, "Bayes-optimal learning of deep random networks of extensive-width", 2302.00375 (ICML 2023)
- QUOTED (tool): "the number of samples, the input dimension and the network width are proportionally large" (Abstract/intro); target is a deep random network; no feature-learning dynamics.
- ASSESSMENT: (i) none for exponents; test error exact at proportional scaling. (ii) Bayes-optimal/ridge estimators, not SGD dynamics. (iii) The
  "when samples outnumber input dimension neural networks reach near-zero error while ridge/kernel remain suboptimal" is a paraphrase of the tool: a sign that
  n/d > 1 changes the learning class (feature learning beyond kernels) but only for the estimator class, not for the engine.

### 13. Fan, Wang, "High-dimensional learning dynamics of multi-pass SGD in multi-index models", 2601.21093 (v1 Jan 2026; fetched page lists v4 Dec 2026)
- Paraphrase only (abstract): batch size kappa ~ n^alpha, alpha in [0,1), a critical lr scaling, DMFT with a Poisson jump process for the sampling noise; the limit
  "differs from both diffusion approximations and gradient flow" outside special cases. Not read beyond the abstract.
- ASSESSMENT: relevant to the middle regime 1 << batch << n of the engine (batch fraction vanishing), where Gerbelot's extensive-batch theory does not apply; no width scaling; verify before use.

## Searched but not fetched (no attribution): Li-Sompolinsky proportional-limit deep networks; Nishiyama-Imaizumi (2602.06320, found only in a search snippet);
Lok-Sonthalia-Rebrova 2406.03696 (search snippet); "High dimensional theory of two-phase optimizers" 2603.26954 (search snippet).

## Cross-cutting ASSESSMENT

A. Scalings that appear: width N, samples n, and dimension d are tied at ratios (1,2,5,9,12), or n is a power of d (3,4,7a,11b,13). None of the entries takes
   (Q, n) -> inf for a MULTI-layer network with all layers trained at mu-P scaling and Adam. 2-layer + frozen second layer is the common case.
B. Where exponents change with batch/sample size, it is for the LEARNING RATE and for WHAT IS LEARNED (3, 4, 6, 11b): the lr exponent that learns an
   l-th order component is eta ~ n^((l-1)/2l-ish) / p d^((l-1)/2) and batch-size-saturating. These are properties of the TARGET's higher-order structure
   (Hermite/information exponent), not of the arch's first-order alignment classes. For a first-order (linear) component, 2 shows eta = Theta(sqrt N) works at n ~ N.
C. The spike + bulk decomposition (2, 4, 5) is the dominant structural fact: at n ~ N ~ d, the batch update has O(1) effective rank (spike) plus a
   bulk of operator norm O(1/sqrt) smaller. Its relevance: LLN/CLT = spike/bulk, alignment class survives; only the numerical constants (BBP threshold psi^(1/4)) depend on n/N.
D. Effective rank r(Sigma) (10) is the right replacement for n in "is Q >> n": Q >> r(Sigma). For LMs with decaying spectra r << n.

## Synthesis (15 lines)
1. Bearing on "exponents survive at Q >> n": 2, 4, 5 (spike + bulk at n ~ N: the same LLN/CLT split), 6 + 7a + 11b (lr/noise factors from the SDE; Q enters via n_b).
2. Only constants: 1, 8, 9, 12 (all effects are functions of fixed ratios n/d, N/d, batch fraction); 7a/7b (n >> d only through the 1/n noise).
3. Exponent changes with Q (batch): lr exponent (11b: delta* = l/2 - mu, saturating at mu = l/2; 3: eta = p d^((l-1)/2) and which Hermite order is seen). These belong to
   target-structure (higher-order) signal, not to alignment classes of first-order mu-P updates.
4. Rank: no result shows rank min(Q, n) matters; 2 shows operator-norm rank 1 + bulk at proportional n ~ N. The engine's batch-gradient-rank claim has no literature counterpart.
5. Concentration: 10 gives the exact bound E||Sigma^ - Sigma|| ≍ ||Sigma|| (sqrt(r/Q) v r/Q): the threshold for population reads is Q >> r(Sigma), not Q >> n.
6. Adam: nothing. All results are SGD/GD (exception: none). Sign/normalised updates change the SNR class (bulk gets amplified): UNCOVERED.
7. Multi-layer mu-P: nothing. 2-layer with one trained layer is the max; 12 is deep but Bayes-only; the TP side (mean-field, fixed Q) is LB's.
8. Fresh vs reused tokens: 11a shows reuse changes reachable structure; in-batch vs fresh alignment is not covered by single-pass theory.
9. Rigor: 2, 3, 4, 7a, 8, 9, 11a rigorous (as stated by the papers); 5 uses replica (non-rigorous); 6 rigorous but finite-dimensional statistics only.
10. Gap A: a joint (n, Q) limit for deep mu-P networks with all layers trained (the engine's setting) does not appear in this set.
11. Gap B: Adam/eps at proportional or larger Q: none.
12. Gap C: heavy-tailed / non-Gaussian token distributions: 10's bound is Gaussian/subgaussian; TP universality for LM data is not addressed.
13. Gap D: long-horizon (T -> inf) joint limits; 8 is bounded time; 7a/7b are the only long-horizon results, linear models.
14. Recommended use: cite 2/10 for the spike+bulk and the effective-rank threshold; treat 3/11b as showing Q-dependent lr exponents arise only via higher-order target structure.
15. Caveat: quotes were returned by a summarising fetcher; re-verify against TeX before any quote goes into RESULT.md.
