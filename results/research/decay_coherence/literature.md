# Literature: is the AdamW weight-decay window coherent or diffusive?

Question: W_{t+1} = (1 - lr wd) W_t - lr u_t. Over its memory 1/(lr wd), do updates add coherently
(W ~ lr E[u]/(lr wd) = E[u]/wd) or diffusively (W_learned ~ lr U / sqrt(2 lr wd))?

Source conventions. Papers 1-6, 9 are read from `docs/papers/*.md` at origin/master (source-anchored transcriptions; anchors
are the TeX lines they give) and, for paper 1 and 6 quotes marked "TeX", from the local `references/papers/` TeX. Papers 7, 8,
10, 11 were fetched from arxiv.org/html through the WebFetch tool, which returns a model-written digest: those quotes are
as returned, section numbers as returned, and each is marked "unverified verbatim" (check against the arXiv source before
citing in docs/papers). Nothing below is from memory.

Own observation (not from any paper, derived here; flagged "OBS"): with lr*wd fixed (tau fixed), the coherent law
W ~ E[u]/wd and the diffusive law W ~ lr U/sqrt(2 lr wd) = U sqrt(lr/(2 wd)) both scale as 1/wd when lr = 1/(tau wd).
So Wang & Aitchison's W ~ 1/lambda check (their app:weight_norm, lr0 = 1e-5/lambda) does not discriminate the regimes.

## 1. Wang & Aitchison, arXiv 2405.13698 (`docs/papers/adamw_wd.md`)

(a) Scope: AdamW as an EMA of updates with timescale tau_iter = 1/(eta lambda); tau_epoch constant across N and width; width rule lambda ~ s.

(b) Quotes.
- "the EMA averages over roughly the last $\tauiter$ minibatch updates" [TeX neurips_2024.tex:429]; tau_iter = 1/(eta lambda), eq:ema_quantities [L:407-413].
- Caveat: "Standard EMA typically assumes the updates $q_t$'s are independent, while the $q_t$'s ... in AdamW's EMA view are correlated since later updates depend on the weight $\ema_t$ ... However, we can still use EMA as an approximation" [L:431].
- Weight size: "in AdamW the magnitude of the learned parameters, $W_{ij}$ scales with $1/\lambda$" [L:955-956]; "the learned weights, $W_{ij}$ are a sum of many updates, $\Delta W_{ij}$. Thus ... $y_i \sim W_{ij} \times \fanin$" [L:963-964] (i.e. the width argument treats the accumulated weight as an aligned sum of updates, as for the first update [L:350-366]).
- Appendix weight_norm: "if we assume $\tfrac{\mh_t}{\sqrt{\vh_t} + \epsilon}$ is of scale $\mathcal{O}(1)$, the weights acquired from AdamW should be of magnitude $\mathcal{O}(\frac{1}{\lambda})$" [L:1612]; this is the coherent reading (|q| = O(1/lambda) summed as a mean). Verified only at fixed tau_iter = 1e5, ResNet/CIFAR-10, E|W| = c/lambda [fig weight_norm_viz]. See OBS above: not discriminating.
- Relative update size, i.i.d. zero-mean inputs: "Assume that the $b_t$s are independently random and identically distributed over time with mean zero" and r = sqrt(E[(a_{t+1}-a_t)^2]/E[a_t^2]) = sqrt(2 gamma) [L:1544-1608]. This is the diffusive (zero-mean) regime, used to link tau to Kosson's relative update [L:1005].
- Batch size: no experiment, B fixed [L:983]; mentions eta ~ B (McCandlish) or "lambda ~ B" (Power Lines).

(c) Theorem (scale-invariant nets, trajectory depends only on tau_iter and eta0/sigma) is proved; EMA view is an approximation (independence); tau_epoch constancy and W ~ 1/lambda are empirical (images 3 seeds, LLM 1 seed).

(d) Implication: the width argument uses a coherent, O(1)-per-coordinate sum (W ~ 1/lambda), while the relative-update computation uses zero-mean i.i.d. (diffusive); the paper uses both and never decides which holds for a given parameter or B.

## 2. Kosson, Messmer, Jaggi, arXiv 2305.17212 (`docs/papers/rotational_equilibrium.md`)

(a) Scope: steady-state norm and angular update of scale-invariant weights under SGDM, AdamW, Adam+L2, Lion; heuristic, no width/depth/batch rules.

(b) Quotes (all from the note's transcription of main.tex).
- Setting: noise dominates, "$\bm g_\mathbb B=\bm g_\mathbb X+\bm g_N\approx\bm g_N$", a random walk; "this is not meant to be a formal theoretical analysis that fully captures all the intricacies of neural network optimization" [main:195-203, 196].
- AdamW assumptions: "By symmetry each coordinate of $\bm u$ has a zero-mean distribution in the random walk; $\bm u$ independent of $\bm\omega$, so orthogonal in expectation, $\mathbb E[\langle\bm u,\bm\omega\rangle]=0$" (note's paraphrase of) [main:284-293]; constant E||g/sqrt(v)||^2 = C; successive gradients orthogonal in expectation, E<g_j,g_k> = 0 for j != k.
- Recurrence and equilibrium (Eq adamw_norm_convergence, main:295-305): E[w_{i+1}^2] = E[w_i^2](1 - 2 eta lambda + eta^2 lambda^2) + eta^2 C; equilibrium norm sqrt(eta C/(2 lambda - eta lambda^2)) ~ sqrt(eta C/(2 lambda)) [main:310-312]; rotation sqrt(2 eta lambda (1-b1)/(1+b1)) (Table 1); diffusion-rate sqrt(2 eta lambda) (Table 2) [main:1677-1698].
- Validity: "It may be a good approximation if $\|\bm\omega\|$ changes slowly compared to how fast $\bm u$ is applied and $\bm v$ is updated, i.e. when $\beta_1,\beta_2$ are low compared to $a$" [main:308] (note 9a: a ~ 0.999 in their own runs, beta2 = 0.999, so the stated condition is not met there).
- Failure: radial gradient component with E[u_par] != 0 "acts as additional weight decay", lambda_e = lambda + lambda_u, lambda_u = -E[u_par]/(eta ||w||) [main:341]; weight norm then divided by sqrt(lambda_err) [main:1143-1158]. VGG-13: "lambda_u grows late in training" [main:1236-1264]; final FC of ResNet-50 (not scale-invariant) deviates [main:448-457].
- Without WD, GPT eventually diverges (bf16) [main:466]; in IWSLT "the baseline weight decay is too low to reach equilibrium" [main:470-473].
- Weight norm independent of gradient scale for AdamW and Lion; SGDM and Adam+L2 equilibria depend on gradient scale (Table 1).

(c) Derived under stated heuristic approximations (random walk, eps/bias correction ignored, independence), validated by random-walk simulation and on ResNet-20/50, DeiT, GPT2-124M; "predictions ... match after the transient" [main:1121-1190]. Batch sizes 128/2048 (ResNet-20), up to 480x1024 tokens (GPT2) appear only as experimental settings; no theory in B.

(d) Implication: Kosson's equilibrium IS the diffusive regime (norm ~ sqrt(eta/lambda), rotation sqrt(2 eta lambda)); it assumes, rather than tests, that the signal component of u averages to zero over 1/(eta lambda) steps; the only handle on the signal is the radial term lambda_u, which is a loss-gradient-along-w effect for scale-sensitive weights, not the general mean-drift of u.

## 3. McCandlish et al., arXiv 1812.06162 (`docs/papers/mccandlish.md`)

(a) Scope: per-step signal vs noise of SGD; B_noise and B_simple.

(b) Quotes.
- "estimated gradient has mean $G$ and covariance $\Sigma/B$" [tex:128-138]; E[L(theta - eps G_est)] = L - eps |G|^2 + (eps^2/2)(G^T H G + tr(H Sigma)/B) [tex:141-152].
- B_noise = tr(H Sigma)/(G^T H G); "$\mathcal B_{\rm simple}=\operatorname{tr}(\Sigma)/|G|^2$" under H ~ I [tex:185-194]. Progress ~ linear in B for B << B_noise, saturates for B >> B_noise [tex:179-183].
- "the noise scale varies substantially during training" [tex:209, 246].

(c) Local second-order Taylor approximation; empirical across tasks; SGD-like derivation only ("does not derive the engine's optimizer-specific SDE rules").

(d) Implication: per-step the signal-to-noise ratio of one update is B/B_simple (|G|^2 vs tr(Sigma)/B), so the coherent drift is |G|^2 per step against noise variance tr(Sigma)/B; the window 1/(eta lambda) accumulates signal ~ N_w |G| and noise ~ sqrt(N_w) sqrt(tr Sigma/B), ratio sqrt(N_w B/B_simple), N_w = 1/(eta lambda). The paper itself says nothing about weight decay or the window (this ratio is OBS, from its moments).

## 4. Zhang et al., arXiv 2410.21676 (`docs/papers/critical_batch.md`)

(a) Scope: CBS scaling with N and D; weight decay disabled.

(b) Quotes.
- "Optimizer: Adam ...; weight decay disabled" [appendix:120-122]. EWA of iterates, xi_{t+1} = tau xi_t + (1-tau) theta_t, used only for evaluation [scheduler:8]; "The EWA decay rate of 0.99995 is only used for long 1.2B runs" [sweep_setting caption].
- CBS "more strongly attributed to extended data size or training durations rather than the increase of model size" [3-methods:58]; B* = 22.91 D^0.47 [appendix:183]; 302M-1.2B at fixed D: B* = 621.341 N^0.087 [3-methods:44-46].
- "for large batch sizes (>1024), a smaller beta_2 and larger tau tend to be more effective, while the opposite holds true for smaller batch sizes" [appendix:156].
- Theory (least squares, proved): "for fixed $D$ the excess risk depends on $B,\gamma$ only through $\gamma/B$; large $\gamma/B$ decreases bias, increases variance" [5-theory:54].

(c) Empirical fits (CBS laws); one proved statement for linear regression with iterate averaging (no weight decay).

(d) Implication: EWA over iterates is the same operation as the wd-window average, and the best averaging length grows with B (larger tau at B > 1024): suggests larger batches shift toward signal (less need to average noise), i.e. the noise/coherence balance moves with B; the paper does not interpret it that way or involve wd.

## 5. Malladi et al., arXiv 2205.10287 (`docs/papers/adaptive_sde.md`)

(a) Scope: SDE for RMSprop/Adam; square-root rule in batch size.

(b) Quotes.
- Rule (def:adam_scaling, sqrt_scaling:8-10): batch kappa B: eta sqrt(kappa), 1-beta_i -> kappa(1-beta_i), eps/sqrt(kappa), steps /kappa.
- "Noise dominates gradient (sigma >> ||gbar||) is needed for any SDE approximation to exist" [sde:67-80, theoretical_prelims:29-57] (note's wording); "for small batches, the noise in the gradient dominates the signal in the gradient ... For larger batches, the hypothesis seems to hold true towards the end of training" [appendix_experiments:8, 46, 74].
- Weight decay: "Weight decay is not part of the SDEs or scaling rules; it is $10^{-4}$ held fixed" [appendix_exp_configurations:77] (note); the paper has no wd rule.
- Note 5 of the repo's comparison: "The paper supplies no SDE approximation in the signal-dominated regime".

(c) Theorems (weak approximation, many-step theorem, Thm thm:app_many_step) under Lipschitz/moment assumptions; checked empirically on CIFAR-10, ImageNet, RoBERTa, GPT.

(d) Implication: the batch rule is exactly the noise-dominated (diffusive) regime; a wd rule built on it (Complete(d)P) inherits that regime, and the paper's own check says it fails at larger B in early training.

## 6. Bergsma et al. "Power Lines", arXiv 2505.13738 (`docs/papers/power_lines.md`)

(a) Scope: fitted laws for optimal AdamW timescale tau = B/(eta lambda D) vs tokens-per-parameter, and for B_opt, B_crit.

(b) Quotes.
- EMA caveat [lim:5-12] (TeX): "it fails to account for $x_t$ actually depending on earlier values of $y_t$ ... we nevertheless find it a useful conceptual model of training, as it predicts behavior that is supported by experiments."
- Finding 1 [lam:168]: "The optimal $\tau$ remains stable as $B$ scales; $\lambda_{\text{opt}}$ scales linearly with $B$." tau_opt "roughly constant in $B$ but only up to a certain point, after which $\tau_{\text{opt}}$ begins to drift. The drift point corresponds to the critical batch size" [lam:171-177].
- tau_opt = 1.084 TPP^-0.527, R^2 = 0.975 [lam:129-132, 256-262] (i.e. ~ (D/N)^-0.5 [lam:312]); lambda_opt = B/(eta D tau_opt).
- Footnote [lam:178-189]: B > B_crit behaves like less data, lowering effective TPP, raising tau_opt.
- Finding 2 [lam:212]: "With AdamW, we should adjust $\lambda$, not $\eta$, as $B$ changes." "if eta is tuned instead, eta_opt fails to scale with B up to B_crit" [lam:191-196].
- Finding 6 [cbs:300]: "the fundamental scaling variable is the AdamW timescale tau = B/(eta lambda D)" [cbs:310-315].
- Models 111M-3.3B, widths 768/2048, 10-64 layers (tab:model_info), mu-P, beta2 = 0.95, one epoch, B in 63-8064 sequences.

(c) Entirely empirical (fits with bootstrap intervals); no theorem; derivations are algebra on fitted forms.

(d) Implication: constant tau_opt in epochs (steps/S) as B varies means lambda*lr*D/B fixed, i.e. window = fixed fraction of the run's STEPS, independent of the signal/noise split; tau_opt falling like TPP^-0.5 (window a shrinking fraction of training at high TPP) is the empirical signature that at long horizons the optimum prefers a shorter window; no coherent/diffusive diagnosis is made.

## 7. Bergsma et al. "Straight to Zero", arXiv 2502.15938 (fetched; unverified verbatim)

(a) Scope: linear decay-to-zero LR beats other schedules; explained with the AdamW EMA of updates.

(b) Quotes (WebFetch digest).
- Sec 2.3: "the _weights_ generated by AdamW can also be understood as an EMA" (Wang and Aitchison); tau "provides a rough _timescale_ over which updates are averaged"; "Weight decay can therefore be used to control the effective window over which updates are combined."
- Sec 3.2 (variance reduction): "The more variance at step t, the more updates that should be combined in order to reduce it."; "Here variance is reduced by combining updates _across_ steps, rather than increasing batch size at a _specific_ step."
- Sec 3.2: "the primary beneficial mechanism of LR decay in LLM training is to reduce gradient noise."; "The larger the dataset, the longer the proportion of training bottlenecked by gradient noise."
- Sec 3.2 (bias): early-weight influence c_{t,1} ~ (1 - alpha_bar)^{t-1} (Eq 6); "At higher TPP, bias reduction becomes relatively less important than variance reduction."
- Sec 3.3 (Hyp 4): "both LR and WD should equally affect variance reduction"; Sec 4.2: "LR decay is primarily beneficial as a noise-reduction mechanism"; D2Z optima shift only at small B (B = 63 vs 126 for 10x decay), consistent with Hyp 1 (larger B, less variance, smaller D2Z benefit).

(c) Empirical (LLM sweeps at several TPP, B); the variance/bias hypotheses are hypotheses tested by experiment, not proofs.

(d) Implication: this is the most explicit statement that the averaged updates are a signal plus a noise term whose variance is reduced by averaging many updates (so over the window the noise part is averaged out, i.e. the weight tracks a drift plus a reduced-noise term); it treats the signal as coherent and the noise as shrunk by the window, and ties its relevance to B (smaller B, more noise).

## 8. Andriushchenko, D'Angelo, Varre, Flammarion, arXiv 2310.04415 (fetched; unverified verbatim)

(a) Scope: why weight decay helps; ELR = eta/||w|| for scale-invariant nets; ResNets (noise, loss stabilisation) and LLMs (AdamW, bf16).

(b) Quotes (WebFetch digest).
- Sec 3: hypothesises "the use of WD for LLM training results in an increased effective LR"; derives ELR = eta_t/||w_t||_2 for sign SGD as Adam surrogate; "the convergence becomes primarily bottlenecked by the high variance term" early with large ELR.
- Sec 2.2: "weight decay, in combination with large-LR induces a label noise-like behavior via loss stabilization" (ResNets only, not extended to LLMs).
- Sec 2.1: parameter norm "rapidly decreases to stabilize within a small, approximately constant interval" (over-training); LLMs: only an inverse norm/gradient-norm relation, "not a formal equilibrium".
- LLM experiments fix B = 256; no batch-size study. Sec 1.1: Hoffmann et al. saw WD help Adam LLM training "but only after" about 80% of iterations, which they do not explain.

(c) Empirical, with classical SGD bias-variance heuristics; the sign-SGD ELR is an analogy to scale invariance (which "do not strictly apply to transformers").

(d) Implication: attributes WD's effect to the effective step size (a norm-controlled lr), not to a window-averaged signal; says nothing on whether the window sum is coherent.

## 9. Depth/width/horizon papers in docs/papers (wd and timescale content only)

- CompleteP (`completep.md`): tau_EMA = (eta_base lambda_base n_steps)^-1 [app:329]; "heuristic SignGD-with-decay; result eta = eta_base L^(alpha-1)/N and lambda = Theta_{N,L}(N)"; "The contribution of this section is to show no additional depth correction to the weight decay parameter lambda is required" [app:141-184, 184]. Optimal tau_EMA stable across eta_base, lambda_base (Fig wd-lr-grid); tau_EMA = 0.1407 "close to optimal for all parameterizations" (caption: "seems slightly off" for muP and alpha = 1; aspect ratio affects the optimum) [app:329-353]. Heuristic (no theorem); the derivation assumes Delta phi(h) well behaved [app:160, 169]. Implication: depth-independent lambda keeps lr*lambda*n_steps ~ L^(alpha-1) N^-1 * N = L^(alpha-1): window length in steps changes with L unless alpha = 1; no coherent/diffusive analysis.
- Complete(d)P (`complete_d_p.md`): SDE batch rule, "should verify $m_km_\eta^2=1$, $m_\eta m_\sigma=1$, and $m_\lambda=m_\eta$"; batch x kappa: eta' = sqrt(kappa) eta, lambda' = sqrt(kappa) lambda [cdp:99-104]. AdamLH ("lambda on theta, not scaled by eta"): "the same as for AdamW, except that $m_\lambda=m_\eta^2$" [cdp:109]. Regime: "small-step (noise-dominated) limit $\sigma\gg\|\boldsymbol g\|$ as batch shrinks" [cdp:90]; "Expected to break at large batch where the discretisation is too coarse" [cdp:173]. Empirical: "the effective weight decay transfers when rescaling all hyperparameters following our AdamW SDE scaling rule" (effective lambda/sqrt(kappa)) [cdp:127-133]. Note 8 of the repo's audit: wd rule m_N for hidden/unembedding is inherited from CompleteP without re-derivation. Implication: the wd batch rule is the diffusive-regime (SDE) rule by construction; it is an asymptotic noise-dominated statement.
- Depth-mu-P / Bordelon (`depthwise.md`): wd, momentum, warm-up "transfer" empirically (Fig weight-decay) [L:543, 928-934], no wd scaling rule.
- Scaling exponents (`scaling_exponents.md`): wd 1e-4 only a cross-check; no rule.
- Token horizons (`token_horizons.md`), shallow horizons, super consistency: no wd-timescale analysis (token_horizons limitation: "weight decay ... not studied" [discussion:7]).
- SCG-batch (`scg_batch.md`): "a Frank-Wolfe stepsize of this form is used in practice when employing decoupled weight decay" [main:353]; the paper "never writes lr or weight decay as functions of $(\beta,\eta)$"; note 9: "The square root holds for $\lambda$ alone."
- HyperP (`hyperp.md`): Frobenius-sphere update makes weight decay "a first-order no-op" (Cor cor:wd_noop, proved at first order) [tex:242]; "eliminates the weight decay entirely".

## 10. Li, Lyu, Arora, arXiv 2010.02916 (fetched; unverified verbatim)

(a) Scope: SGD + weight decay + normalisation; intrinsic learning rate lambda_e = eta lambda; equilibrium and mixing time.

(b) Quotes (WebFetch digest).
- Sec 5: "we define $\lambda_e:=\eta\lambda$ to be the effective weight decay", later "the intrinsic learning rate" because "it controls trajectory in a manner similar to learning rate."
- Sec 5.1 (after Lemma 5.2): "after O(1/lambda_e) time, the effective LR always converges to the stationary value."; Obs 1.1: "This equilibrium only depends on the product $\bar\eta_i \lambda$."
- Conjecture 5.3: "modern neural nets converge to the equilibrium distribution in O(1/lambda_e) time", contrasted with the exponential-in-1/eta Langevin mixing bound.
- Sec 4: "assumptions about the noise in the gradient being a fixed Gaussian turn out to be unrealistic"; Sec 5.1: "the trace of noise is approximately constant ... the assumption of the next lemma (much weaker than assumption of fixed gaussian noise in past works)"; also "the gradient noise Sigma_W is inherently anisotropic and position-dependent".
- Sec 5.3: under linear scaling for group/layer norm "lambda_e/B alone determines the equilibrium of SDE"; "the equivalence between batch size B and intrinsic LR lambda_e, only holds in the regime where lambda_e and B are small."

(c) Theory (lemma, SDE) under a constant-noise-trace assumption plus an unproved conjecture on mixing time; empirical on CIFAR/ImageNet.

(d) Implication: equilibrium and 1/(eta lambda) mixing time are established in the noise-driven SDE picture; its own caveat is that the picture holds only for small lambda_e and B.

## 11. Defazio, arXiv 2506.02285 (fetched; unverified verbatim)

(a) Scope: steady-state gradient/weight norm ratio under wd with normalisation layers; end-of-training gradient growth.

(b) Quotes (WebFetch digest).
- Sec 3: "Their gradients are orthogonal to their weights, i.e. <g_t, x_t> = 0."; "This argument by Van Laarhoven relies on the assumption of an existence of a steady-state."
- Eq 2: ||g_t||/||x_t|| = sqrt(2 lambda/gamma_t) (SGD, normalised layers); "the steady-state becomes a moving target, depending on the current learning rate"; "Near the end, both the steady-state prediction and the actual ratios increase rapidly."
- Sec 4.1-4.2: for AdamW "the steady-state dynamics for different layers will no longer converge to the same uniform ratio"; "AdamW can be interpreted as balancing the layer-wise infinity norms of the weights"; assumes "A_t ~ A_{t+1} at the steady state". No explicit AdamW timescale (digest).
- Sec 2: "the magnitude of ||g_t|| is dominated by noise and the overall scaling factor of normalization layers".

(c) Derived (steady-state balance, orthogonality) plus experiments; no timescale/mixing analysis.

(d) Implication: same random-walk-in-equilibrium balance as Kosson (norm set by noise against decay), with the explicit warning that when lr varies the equilibrium lags (relaxation time 1/(lr wd) is the lag), i.e. only matters if updates are noise-dominated.

## Disagreements and gaps

1. Opposite regimes in one family. Wang & Aitchison's width argument takes the learned weight as a sum of updates of O(1/lambda) (coherent mean, "W_ij ~ 1/lambda" with m/sqrt(v) = O(1)), while their appendix computes relative update size sqrt(2 gamma) for zero-mean i.i.d. inputs (diffusive). Kosson's equilibrium norm sqrt(eta C/(2 lambda)) (diffusive) and W&A's 1/lambda (coherent) are different laws in lambda at fixed eta; they coincide only along fixed tau (OBS), and W&A's weight-norm figure holds tau fixed, so it cannot choose between them. W&A cite Kosson as agreeing ("this also arises in kosson2023rotational" [L:957]) without noting the sqrt(eta/lambda) form.
2. Kosson assumes E<u, w> = 0 and zero-mean u by symmetry; this is an assumption of noise domination, with only the radial lambda_u correction as a stated failure. Nothing in 1-11 states when the loss-gradient mean (signal) component of u exceeds the noise over 1/(lr wd) steps, though McCandlish's B_simple gives the per-step ratio (OBS in section 3).
3. Batch size: Malladi, Complete(d)P and Li-Lyu-Arora all derive in the noise-dominated SDE regime and state it fails at large B (Complete(d)P [cdp:173]; Malladi "for larger batches ... towards the end of training"; Li et al. "only holds in the regime where lambda_e and B are small"). Power Lines is empirical and finds tau_opt constant in B only below B_crit, drifting above [lam:171-177], which is consistent with a regime change at B ~ B_crit but is not shown to be one. Zhang et al. report larger EWA tau tends to be better at B > 1024 (no wd).
4. Bergsma (Straight-to-Zero) treats averaging as variance reduction of a bias+noise decomposition (coherent signal plus averaged noise); Kosson treats the weight as pure random walk balanced by decay; Andriushchenko treats wd as raising an effective lr. No paper tests the three against each other.
5. Time-varying lr: Defazio and Straight-to-Zero show the equilibrium lags the lr schedule; Kosson's and W&A's constant-lr formulas do not cover the decay phase where it matters most.
6. tau_epoch constancy: W&A hypothesis (multi-epoch images) vs Power Lines fit tau_opt ~ TPP^-0.527 (one-epoch LLM), which W&A cite as not constant [L:984]; the engine (per the note) holds tau constant under all B, D.
7. Width/depth: only W&A (lambda ~ s), CompleteP (no depth correction, heuristic SignGD) and Complete(d)P (inherited) give rules; none analyses coherence in width or depth. CompleteP's own caption admits tau_EMA = 0.1407 is "slightly off" for muP and alpha = 1.
8. Gaps: no paper in the set derives the weight's learned part (mean drift vs random walk) as a function of (B, lr, beta1, beta2, wd, noise scale B_simple, width, depth); no paper gives the beta1/beta2 role in the window beyond Kosson's (1-b1)/(1+b1) factor (noise-dominated); no paper tests the coherent vs diffusive law directly at varying B with fixed tau.
