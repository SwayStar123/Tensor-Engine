# lit_B: mean-field / DMFT / muP with data and batch (worker LB)

Conventions. QUOTED = exact text with anchor. `docs/papers` anchors are the notes' (they cite the arXiv TeX); I re-read
the TeX under `references/papers/` for the lines marked [tex]. Web-fetched papers: the fetch tool returns at most
125-character fragments, so those quotes are short fragments ("FRAG") from arxiv.org/html or ar5iv; theorem statements
are paraphrased and labelled ASSESSMENT/PARAPHRASE. ASSESSMENT = mine. Nothing here was run.
Notation: n = width, Q = tokens per step (batch x seq), P = sample count (full-batch / offline), T or t = steps.
Question tags: (a) is the fixed-Q TP limit the right limit at Q >> n; (b) does the optimal-LR width exponent at fixed
large Q differ from muP; (c) do (n first) and (data first) commute with uniform bounds.

## 1. Tensor Programs (Yang et al.): what is held fixed

| Paper (id) | Fixed as n -> inf | Model / optimizer |
|---|---|---|
| TP2 2006.14548 | depth, T (seq), B (batch), d | NTK at init; no training theorem |
| TP3 (docs/papers/tp3.md) | k fixed in Nonlin; program fixed | Master Theorem NETSOR-T; init only |
| TP4 (docs/papers/tp4.md) | L, t, batch size, d | MLP, SGD batch size 1 |
| TP4b (docs/papers/tp4b.md) | L, t, batch size | entrywise optimizers incl. Adam |
| TP5 (docs/papers/tp5.md) | theory: width only | muTransfer; empirical on Transformers |

- TP2, `docs/papers/tp2.md` item 8 (cites [E:81, M:470]) -- QUOTED: "**Fixed quantities:** depth, sequence length $T$,
  batch size $B$, input dimension $d$ are fixed as $n\to\infty$". Same file line 13: "Scaling axis: width only ... Depth,
  sequence length, batch size are fixed."
- TP4, `docs/papers/tp4.md` lines 14-19 and A10 (TP4:436-440). TeX [tex TP4.tex, "Training Time" paragraph],
  QUOTED: "In this paper, our results only concern training time independent of width, since our primary objective is to
  investigate the limit itself and its feature learning capabilities." and "Nevertheless, it is possible to prove a
  quantitative version of the Tensor Programs Master Theorem, by which one can straightforwardly allow training time to
  increase with width." (Not done there.) Batch: TP4:717 footnote, note says "it's straightforward to generalize to larger
  batch sizes" (note's quote; I did not re-read the TeX line). Training is minibatched SGD "mean-field limit" with
  each step's data xi_t given; no population or infinite-data statement anywhere in tp4.md / tp4b.md / tp5.md (grep for
  "population", "online", "infinite data" returned nothing relevant).
- TP4b `docs/papers/tp4b.md` line 26: "Axes. Width n only. Depth L, training time t, and batch size are fixed constants;
  batch/minibatch enters only through the error signals eps_t. [tex: TP4b.tex:200, 661]". Adam is covered ONLY as an
  entrywise update at fixed t, fixed batch.
- TP5 `docs/papers/tp5.md` line 62, TeX [tex TP5.tex:626] QUOTED: "HPs generally transfer across scale dimensions if some
  minimum width (e.g. 256), depth (e.g. 4), batch size (e.g. 32), sequence length (e.g. 128), and training steps (e.g.
  5000) are met". tp5.md line 16: depth, batch, seq, time are "empirically validated only on Transformers". Batch
  transfer fixes the number of STEPS, not epochs (TP5.tex:1411-1413 per note). So the largest empirical Q in TP5 is
  tiny relative to n at the upper end (32 x 128 = 4096 tokens vs n up to thousands).
- ASSESSMENT: every TP theorem is a statement at Q = Theta(1) (and T = Theta(1)); the Master Theorem is a statement about a
  fixed finite program. A growing Q is a growing number of vectors in the program; nothing in TP4/TP4b bounds the
  error uniformly in Q. TP4's own remark (quantitative Master Theorem) concerns T, not Q, and is unproved there.

## 2. DMFT (Bordelon-Pehlevan 2022), arXiv 2205.09653

- `docs/papers/dmft.md` line 10; TeX [tex neurips_2022.tex:284] QUOTED: "we derive our self-consistent DMFT in a limit where
  $t, P = \mathcal{O}_N(1)$." [tex :495] QUOTED: "Our theory holds in the $T,P = \mathcal{O}_N(1)$ and may break down
  otherwise; other asymptotic regimes (such as $P/N, T/\log(N)=\mathcal{O}_N(1)$, etc) may exhibit phenomena relevant to
  deep learning practice". Also: "the technique is not entirely rigorous and relies on heuristic physics techniques."
- Model: L-hidden-layer MLP, gradient flow (momentum, discrete time, weight decay as extensions), full batch on P points; no Adam.
- ASSESSMENT: (i) explicit statement by the authors that P/N = O(1) is a different regime. Nothing about exponents vs
  constants. (ii) heuristic physics level; no multi-layer Adam. (iii a) the fixed-P limit is not claimed right for P ~ n.

## 3. Bordelon-Pehlevan 2023, arXiv 2304.03408 (title verified at arxiv.org/abs/2304.03408)

- Fetched html: FRAG (Intro) "obey a well-defined power series in inverse width even in rich training regimes".
  FRAG (Sec 6.2): "the training error $\sum_\mu\langle\Delta_\mu^2\rangle$ has an additional variance on the order of
  $O(P/N)$"; FRAG (Sec 6.2): "the leading order approximation breaks down as higher order terms become relevant".
  FRAG (Sec 10): "especially as the sample size becomes comparable to the width"; "only derived at the level of rigor of
  physics". The two-layer linear whitened-data expansion (Sec 6.2) has a term ((P-1)/N) Sigma_perp(t,t) next to the O(1/N)
  bias term (fetch tool's transcription of the formula).
- What grows: N -> inf with P fixed gives corrections O(1/N), but the variance of the train-error sum picks up P/N, so
  the expansion parameter is effectively P/N, not 1/N. Online learning experiments vary D/N (input dimension over width,
  Fig 4e-f per the fetch summary, not re-checked).
- ASSESSMENT: (i) the first finite-width correction has P-dependent COEFFICIENTS (P/N), i.e. a sum over P orthogonal
  directions each carrying an O(1/N) fluctuation. This is the mean-field-side analogue of "the number of samples
  competes with n". It concerns loss variance across initializations, not exponents of lr. (ii) full-batch GD, depth <= few, no
  Adam, perturbative. (iii a) at P ~ N the perturbation theory fails, so the TP/DMFT limit is not shown valid there.
  (iii c) it is evidence that the limits do NOT commute uniformly for the quantities studied: error at (N, P) is
  O(1/N)(1 + P) not uniform in P.

## 4. Atanasov-Bordelon-Sainathan-Pehlevan 2022, arXiv 2212.12147

- Fetched: title "The Onset of Variance-Limited Behavior for Networks in the Lazy and Rich Regimes". PARAPHRASE of
  abstract (tool refuses >125 chars): beyond a critical sample size P*, finite-width networks generalize worse than
  infinite-width; for polynomial regression with ReLU networks P* ~ sqrt(N) (the tool printed "P* ~ sqrt N"); attributed to variance
  of the final NTK; feature learning or ensembling delays it. FRAG (Fig 4 caption): "More feature learning (small
  alpha) delays the transition to the variance limited regime." FRAG (Sec 2): "trained with full-batch gradient descent on a
  mean squared error loss" (CIFAR appendix uses batch 256 Adam).
- Mechanism (fetch tool, toy model): infinite-width error ~ P^-2 against finite-width variance ~ N^-1, equal at
  P ~ sqrt(N). The exponent depends on the task/spectrum.
- ASSESSMENT: (i) a data-vs-width threshold P*(N) exists: for P >> P* the finite-width (init-variance) term dominates the
  TEST error. It is a statement about generalisation error, in the lazy (fixed-feature) end and rich networks; it does not give
  lr exponents. (ii) shallow, MSE, full batch; feature learning only delays. (iii) a: beyond P* the n -> inf deterministic limit
  predicts a loss that the finite model misses by a variance term that no longer vanishes relative to the signal, but at
  constant relative width-scaling the LIMIT is still the mean of the finite ensembles. (c) iterated limits: for fixed N,
  P -> inf gives a width-N plateau (variance-limited), so "P -> inf first" is a different object than "N -> inf first"
  only in the loss VALUE, with scale given by the init variance 1/N which still vanishes as N -> inf.

## 5. Vyas et al. 2023, arXiv 2305.18411 ("Feature-Learning Networks Are Consistent Across Widths At Realistic Scales")

- Verified id/title at arxiv.org/abs/2305.18411. Fetched html FRAGs: (Abstract) "Early in training, wide neural networks
  trained on online data have not only identical loss curves"; "For simple tasks such as CIFAR-5m this holds throughout
  training for networks of realistic widths."; (Sec 2) "widths as narrow as 128 are essentially consistent with
  infinite width-behavior"; (Sec 3) "The consistency observed in Section 2 may break later during training in either
  the online or offline settings."; (Sec 3.2) "Single network performance on the training set does not converge with
  width, even at high widths"; (Sec 6) "our study only exhibits the consistency of the infinite-width limit with the
  training time held fixed". Explanation: (Abstract) "the network output has an initialization-dependent variance scaling
  inversely with width"; "We call this the bias of narrower width."; (Sec 5) "with narrow-width eNTK's putting more of the
  task into smaller eigenmodes that take longer to be learned".
- Setup (Appendix, fetch): muP; CIFAR-5m SGD lr .05 cosine 20000 steps batch 250; Wikitext-103 Adam lr 1e-4 batch 32.
  Dataset is huge (online, one pass): data >> width and the effective P is the number of samples seen.
- ASSESSMENT: (i) the strongest empirical support that the DATA-RICH regime is consistent across width under muP:
  online (infinite data) networks match the width -> inf loss early on. Consistency fails for hard tasks / late times via a
  width-dependent BIAS and an O(1/n) output variance, not via an lr-exponent change (lr is the muP-prescribed one).
  (ii) yes: muP, feature learning, multi-layer, SGD and Adam, transformers on text. (iii a) supports that the infinite-width
  limit with online data is the right reference; (b) says nothing about optimal lr; (c) "online data first" is the setting used,
  and consistency holds with convergence in n at fixed time but they state it only for fixed training time.

## 6. Bordelon-Atanasov-Pehlevan 2024, arXiv 2402.01092 ("A Dynamical Model of Neural Scaling Laws")

- Verified id/title. Model (fetch, Sec 2): random feature model, f = (1/sqrt N) w . A psi(x), A random N x M, gradient flow
  with P samples, time t; DMFT solution (Sec 3). Power-law spectrum lambda_k ~ k^-b, task (w*_k)^2 lambda_k ~ k^-a.
- Result (fetch, Sec 4, paraphrased): with m = min{a-1, 2b}: time bottleneck L ~ t^{-(a-1)/b}; data bottleneck L ~ P^{-m};
  model bottleneck L ~ N^{-m}; compute-optimal (C = N t) t ~ C^{bm/(a-1+bm)}, N ~ C^{(a-1)/(a-1+bm)}.
  FRAG (Sec 1): "At early time, each of these corrections has a universal scaling"; finite-width corrections ~ 1/N, finite-data
  gap ~ 1/P early (Apps D, E). FRAG (Sec 4, "Connection to Online Learning with SGD"): "there is no longer a data bottleneck
  regime"; "The finite batch B introduces SGD noise which introduces an additional variance component to the test loss."
  FRAG (Fig 3 caption): batch size "impacts the loss through additional variance in the dynamics".
- ASSESSMENT: (i) the joint (N, P, t) structure is explicit: three additive bottlenecks and an exact crossover; batch size
  enters only through SGD-noise variance (a coefficient, with no plateau). They treat limit orderings by min over bottlenecks, so
  infinite-N and infinite-P limits are both "dimension-free" objects. (ii) linear readout of random features: one trainable
  layer, so no feature-learning multi-layer Adam. (iii a) for P (or fresh data) >> N the loss is bounded by the
  model bottleneck N^-m while early-time dynamics coincide with the infinite-width ones ("networks converge to their
  infinite-width dynamics"), i.e. the n -> inf limit remains the correct early-time reference at Q large. (b) nothing on lr.
  (c) in this solvable model the limits commute in the sense of an additive bottleneck decomposition at leading order.

## 7. Bordelon-Atanasov-Pehlevan 2024, arXiv 2409.17858 ("How Feature Learning Can Improve Neural Scaling Laws")

- Verified id/title. FRAG (Abstract): "For hard tasks, defined as those outside the RKHS of the initial NTK";
  FRAG (Sec 4): "The mean field theory accurately captures the finite NN effects in both the easy and hard task regimes."
  FRAG (Sec 5.1): "dimensionless (width-independent) feature learning parameter"; FRAG (Sec 3): "This dimension-free theory is
  especially appropriate for realistic trace class kernels". FRAG (App D): "Our theory can also handle the case where
  samples are reused in a finite dataset". PARAPHRASE: for hard tasks feature learning nearly doubles the time/compute exponent.
- ASSESSMENT: (i) the finite-N effects are captured as model-bottleneck terms in a mean-field theory with a width-independent
  feature-learning strength gamma0, i.e. muP is the scaling in which this parameter is held fixed. (ii) shallow two-layer;
  gradient flow; no Adam. (iii a) supports "feature-learning strength is width-independent" at any (P, t); (b) none; (c) the
  limit is stated as "infinite N and P" together with power-law kernels; only trace-class (decaying spectrum) kernels, which
  is the infinite-effective-dimension regime where n and the token-kernel rank interact.

## 8. Mei-Misiakiewicz-Montanari 2019, arXiv 1902.06015

- Verified title. ar5iv: Theorem 1(A) (Sec 3.1, Eq. 9): the gap between the population risk of SGD and of the PDE solution
  is bounded uniformly over steps k <= T/eps (probability >= 1 - e^{-z^2}) by a constant K e^{KT} times
  (1/sqrt N-type term, with sqrt(log N), plus a sqrt(eps)-type term with sqrt(D + log N)) -- PARAPHRASE of the fetch
  tool's reading of Eq. 9. FRAG (Sec 3.1): data "i.i.d. draws", "each data point is visited once" (one-pass online SGD).
  FRAG (Remark 3.1): minimum number of neurons "is independent of the dimension"; accuracy needs "eps << 1/D".
- Model: two-layer, mean-field (1/N) scaling, SGD one-pass; risk = POPULATION risk, bound uniform in D (dimension) but the
  step size must be small in D, and e^{KT} dependence in horizon.
- ASSESSMENT: (i) the nearest rigorous statement for "n and data jointly": error bound has NO dependence on a sample size
  (data is infinite and fresh) and no dependence on D in the N-term. Exponent vs constant: rates N^{-1/2}, with constants
  exponential in T. (ii) two layers, SGD (noiseless variant) only, no Adam, no depth. (iii c) supports "data first" for
  mean-field two-layer SGD: population dynamics is the limit uniformly in data dimension. Step 'GD -> SGD' (Appendix B.5)
  contributes sqrt(T eps) with batch 1; large-batch SGD (Q -> inf) tends to the GD-on-population dynamics, which is the
  object they compare to.

## 9. Nguyen-Pham 2020, arXiv 2001.11443

- Verified title. ar5iv: FRAG (Sec 2.1) "we draw independently a data sample" z(k) ~ P at each step; MF ODEs use "the expectation
  with respect to the data" (Sec 2.2): population / online training. FRAG (Sec 1.2): "dimension-free quantitative bounds".
  Theorem 15 (Sec 4.2), as read by the fetch tool: for n_min >= n*, eps in (0, eps*), with probability >= 1 - 2 delta - K L
  n_max exp(-K n_min^{c2}), the distance D_T <= K (n_min^{-c1} + eps^{c1}) sqrt(log(delta^{-1} n_max^2 + e)), with c1 in
  (0, 1/2), c2 in (0, 1/52); constants depend on T and L. The bound has no sample-count variable.
- ASSESSMENT: (i) rates are polynomial with tiny exponents (c1 <= 1/2) and T-dependent constants. (ii) multilayer, but SGD
  with a unit neuronal embedding, a specific (mean-field, correlated) init; no Adam. (iii) a: training is on the POPULATION,
  so this IS the infinite-data limit, with bounds independent of any dataset size. c: this gives n -> inf uniformly for
  data distribution fixed; large-Q SGD is closer to their population dynamics, not farther.

## 10. muP at large batch / long training

- Lingle 2024, arXiv 2404.05728 (`docs/papers/mup_lr_empirical.md`; TeX [tex neurips_2024.tex:176-183]) QUOTED: "we use
  $2^{18}$ tokens per batch ... AdamW ... Models train for 125K steps"; widths M in {128, 512, 2048}, context 256 [tex:171].
  [tex:193] QUOTED: "the learning rates transfer reliably across model sizes via $\mu$P. ... the smallest model's optimal
  base learning rate $\alpha$ directly predicts the optimum in the sweeps for the larger model sizes." Large batch [tex:282]
  QUOTED: "the $4\times$ larger batch size admits transfer of the learning rate via $\mu$P" with each LR "scaled by $2\times$"
  (batch 2^20 tokens). [tex:274] QUOTED: "further research on the permissible batch sizes for $\mu$-Transfer seems advisable."
  Large run [tex:336-340]: 2^21 tokens/batch, widths 128..8192, transfer "from a model 4000x smaller" at coarse granularity;
  QUOTED: "when increasing the granularity of the LR sweep to $2\times$, there is a slight drift in the optimum $\alpha$ as a function
  of model width."
  ASSESSMENT: (i) empirical: AdamW muP LR transfers at Q = 2^18 (and 2^20, 2^21) with n = 128..2048 (..8192), i.e. Q/n from 128
  to 16384, so Q >> n, with no change of the width exponent at 4x granularity. The slight drift at finer grid is attributed
  (by the paper) to weight decay form, not to Q. Single seed, one data order. (b) supports "same width exponent at
  large Q" empirically, to within a factor-2 resolution. This is the single most relevant data point, and it is the same regime as our release.
- Super consistency (Noci et al. 2402.17457, `docs/papers/super_consistency.md` line 123 [S:1346-1395]): batches 128/256/512
  "do not significantly affect width-independence of the sharpness; good LR transfer at all; optimal LR increases with batch
  size by roughly a factor of 2" (lr 0.32, 0.88, 2.45). CIFAR-10 convnets, SGD. Small Q relative to n.
- Everett et al. 2407.05872 (`docs/papers/scaling_exponents.md` line 10): theory "batch size one ... O(1) training steps T"; only
  width; empirically batch 256 on C4; no batch rule. Not evidence about Q >> n.
- Hayou 2511.01734 (`docs/papers/mup_lr_proof.md`): LR transfer proof for linear net, FULL-batch GD on a FIXED finite dataset
  (m = 1000 points, d = 100), width n -> inf; "No rule for epsilon, weight decay, batch size, depth, duration." Here the dataset is
  fixed while n grows, so P < n eventually; transfer is proved in the n -> inf at fixed P.
- Sakai-Imaizumi (`docs/papers/shallow_horizons.md`, arXiv 2609.35029 as listed in the note; not re-fetched) TeX [tex main.tex:48]
  QUOTED: "We prove fast learning-rate transfer as $n,T\to\infty$ whenever $T=o(\sqrt{n})$." Shallow linear net, full-batch GD,
  m and d fixed; finite-width perturbation scale n^{-1/2} multiplied by T-dependent sensitivities. ASSESSMENT: the one rigorous
  joint (n, T) LR-transfer result; the coupling T = o(sqrt n) is sufficient, not shown necessary, and it uses a fixed sample
  size m. It is a template: a second parameter growing with n gives a coupling condition, and the LIMIT LR is that of the
  growing-T infinite-width objective, which changes with T ("the limiting objective itself changes as $T$ grows" [tex:60]).
- Complete(d)P 2512.22382 (`docs/papers/complete_d_p.md`; TeX completedp.tex:173) QUOTED: "We expect this transfer to break at
  larger batch-sizes, where the discretisation will be too coarse for AdamW to approximate the underlying SDE". Table: LR factor
  sqrt(m_B/m_D), epsilon sqrt(m_D/m_B) (note's table); "the batch rule is a heuristic SDE argument"; width and batch/duration are
  composed multiplicatively (the paper's equation `log zeta = type + depth + SDE(T,B) + CP(N,L)`). ASSESSMENT: separability of
  the width and (B, T) factors is assumed, not derived; it is fine at small batch; the SDE is a small-step approximation that the
  authors say breaks at large batch.

## 11. Batch / duration and width

- McCandlish et al. 1812.06162 (`docs/papers/mccandlish.md`): B_crit = E_min / S_min, noise scale from G, H, Sigma (note lines 13, 28).
  No width. Task-dependent; grows during training.
- Zhang et al. 2410.21676 (`docs/papers/critical_batch.md`; TeX [tex sections/5-theory.tex] checked) QUOTED: "Thus, for fixed
  training tokens, we would expect that the critical batch size won't scale with model width beyond a point." Their Theorem 2
  (width limit): "For SGD with a given batch size $B$ (or for gradient descent, i.e., $B \rightarrow \infty$), training
  iterations $t$ ... there exists a width $w$ such that for any two networks $M_1, M_2$ having widths $w_1, w_2 > w$,
  $|\mathcal{R}(M_1, t) - \mathcal{R}(M_2, t)| \leq \epsilon$". Proof: "by definition of limits". Empirical: CBS grows with D,
  "remains (nearly) invariant when scaling up the model size". ASSESSMENT: Theorem 2 is for each FIXED B (and for B -> inf, GD),
  so w depends on B and t; the claim "there exists a finite width w ... for all batch sizes B" is an expectation (QUOTED "we
  expect"), not proved. It is a statement about the loss, not about the optimal LR. Lean support for uniformity in B: none.
- Bergsma et al. 2505.13738 (`docs/papers/power_lines.md`): B_opt ~ D^0.38 (fit), B_crit ~ D^0.5, fitted "in D (not N, C or
  loss)"; LR is the muP-adjusted per-width value, only lambda and B are tuned; timescale tau = B/(eta lambda D); optima hold
  for B below B_crit. Width dependence only through muP.
- Malladi et al. 2205.10287 (`docs/papers/adaptive_sde.md`): batch only; Adam: eta x sqrt(kappa), epsilon / sqrt(kappa) (SDE),
  proofs for small step eta; "No width, depth, or weight-decay rule." ASSESSMENT: noise-dominated rule; Q >> n pushes toward the deterministic (small-noise)
  end where the SDE rule saturates (square-root rule is for noise-dominated runs; the paper's rule has no information when
  the noise vanishes).
- Bjorck et al. 2409.19913 (`docs/papers/token_horizons.md`): optimal LR falls with D (beta = 0.32) and rises with batch (two-point,
  "roughly parallel"); fixed batch 0.5M tokens; model-size dependence only "preliminary".
- Islamov et al. 2603.21191 (`docs/papers/scg_batch.md`): batch critical size ~ T^{2/3}; model size enters only via measured
  constants L, mu, rho; flat-regime picture (batch-independent error in the middle regime) at fixed T.
- ASSESSMENT for 11: nobody has a joint (n, B) theory. Empirics: CBS ~ D^a with no strong n-dependence (Zhang, Bergsma); LR rules
  across batch use sqrt (Adam) or linear (SGD) rules with weak evidence of width interaction (Lingle).

## 12. Further mean-field results (search; ids verified by fetch where marked)

- Sirignano-Spiliopoulos 1903.04440 "Mean Field Analysis of Deep Neural Networks" (verified by search results, not fetched in full):
  search-result summary: "fixed number of layers as the number of hidden units grows", the hidden units and number of SGD steps grow together
  ("law of large numbers ... when both the network size and the number of stochastic gradient descent steps grow to infinity" was
  the search tool's paraphrase). ASSESSMENT: here the SGD step count grows with n, with one sample per step (online), i.e. a joint (n, steps)
  limit, uniform in the data (population), for a fixed number of layers. No batch variable.
- Chizat-Bach 1805.09545 (verified): "many-particle limit", gradient flow converges to global minimizers under correct init;
  the abstract does not state whether the objective is population (I could not confirm). Two-layer, convex-in-measure.
- Rotskoff-Vanden-Eijnden 1805.00915 (verified): SGD as an interacting particle system; error "universally scales as O(n^-1)"
  (abstract FRAG via the fetch tool), LLN and CLT. ASSESSMENT: the O(1/n) is the width fluctuation scale; the CLT shows the Gaussian
  fluctuation exists for fixed time; time-uniformity absent (constants grow).
- Glasgow-Wu-Bruna 2504.13110 (verified title) "Propagation of Chaos in One-hidden-layer Neural Networks beyond Logarithmic Time":
  polynomially many neurons suffice throughout training (abstract); constants of classical propagation-of-chaos bounds grow
  exponentially in t (search summary). Single-index model; no sample-count dependence stated.
- Hajjar-Chizat-Giraud 2110.15596 (JMLR 25, 2024): "integrable parameterizations"; i.i.d. zero-mean init with > 4 layers is stationary
  in the limit (search summary; not fetched in full). No data variable.
- Chizat et al. 2509.10167 / 2603.18168 (search): joint infinite depth-width-embedding limits; not read.
- Bordelon et al. 2405.15712 (`docs/papers/multihead_limits.md`; TeX [tex neurips_2024.tex:256]) QUOTED: "Our analysis assumes that at each
  step $t$ of SGD or Adam a mini-batch $\mB_t$ of size $\Theta(1)$ is used to estimate the loss gradient. We assume that the
  minibatches are fixed. Further, the number of total training steps is assumed to not be scaled jointly with the model size.
  Therefore the analysis provided here can cover both online SGD for a fixed number of steps or full batch GD (repeating data)
  with a $\Theta(1)$ sized dataset." ASSESSMENT: the clearest explicit statement of the fixed-Q, fixed-T, fixed-P assumption for a
  transformer (heads, Adam covered). Sample size and sequence length also fixed (note line 43).
- Yao-Wu-Gao 2512.21075 (`docs/papers/infinite_depth_dynamics.md`): online (stream) SGD one sample per step, K fixed, sequential limits
  n -> inf then L -> inf; mini-batches and Adam "not covered".
- Searches "infinite-width infinite-data" / "joint width and data to infinity": no paper found that proves a feature-learning
  limit with Q or P growing with n together with an Adam-type optimizer. The closest are Sirignano-Spiliopoulos (steps grow, online,
  fixed depth), Mei / Nguyen-Pham (population, one-pass), and the high-dimensional proportional literature (lit_A's scope).

## Summary table (entry -> what it settles)

| Entry | Grows jointly | Fixed | Optimizer | (a) | (b) | (c) |
|---|---|---|---|---|---|---|
| TP2-4b, TP5 | n | Q, T, P, depth | SGD/Adam entrywise | assumed | silent | no uniform bound |
| DMFT 2205.09653 | N | P, t | GD | states may break at P/N=O(1) | silent | no |
| 2304.03408 | N | P (coefficient P/N) | GD | breaks at P ~ N (perturbative) | silent | no: error ~ (1+P)/N |
| 2212.12147 | N, P | full batch | GD | P* ~ sqrt N onset | silent | variance floor 1/N |
| 2305.18411 | n | online data, time fixed | SGD/Adam muP | online limit consistent early | silent | not uniform in time |
| 2402.01092 / 2409.17858 | N, P, t | gamma0 (muP) | GF / SGD | early-time limit kept | silent | bottleneck decomposition |
| Mei 1902.06015 | N | none (population) | SGD 2-layer | population limit | silent | uniform in data, exp(T) |
| Nguyen-Pham 2001.11443 | n | none (population) | SGD multilayer | population limit | silent | uniform in data, n^-c1 |
| Lingle 2404.05728 | n | Q = 2^18-2^21 | AdamW | empirical yes | same exponent at 4x grid | empirical |
| Zhang 2410.21676 | n | B, t per statement | any | trivial limit; "we expect" | silent | not proved uniform in B |
| Sakai-Imaizumi | n, T | m, d | GD linear | not applicable | LR transfers if T = o(sqrt n) | coupling needed |

## Synthesis (15 lines)

1. Every muP/TP/DMFT theorem fixes Q, T, P (stated explicitly in TP2, TP4, TP4b, DMFT sec. 5 and the multi-head paper line [tex:256]); none proves uniformity in Q.
2. The authors of DMFT say P/N = O(1) is a different regime that "may break down"; Bordelon-Pehlevan 2023 shows the leading finite-width variance of the train error carries a P/N coefficient and the expansion fails at P ~ N.
3. Atanasov et al. find a data-vs-width onset P* ~ sqrt N for the TEST error from final-kernel variance (lazy and rich, full batch, MSE); this is a variance-floor effect, not a change of lr exponent.
4. Population / online mean-field theorems (Mei et al., Nguyen-Pham, Sirignano-Spiliopoulos) have bounds with NO sample-count dependence: with fresh data the infinite-data limit exists and the n -> inf error is O(n^-c) with T-exponential constants, so "data first" is a legitimate object for two-layer / fixed-depth SGD.
5. Hence for (a): the fixed-Q TP limit is the right EARLY-TIME limit at Q >> n if one reads Q -> inf as the population-gradient dynamics, but no theorem covers feature-learning multi-layer Adam with Q and n growing together. State as an unproved premise.
6. Empirically (Vyas, Lingle): online-data muP networks are consistent across width, and AdamW muP LR transfers at 2^18-2^21 tokens per step with n from 128 to 8192, same exponent to the resolution (a factor of 2 in lr) of the sweeps; the slight drift at 2x granularity is attributed to weight decay, not batch.
7. For (b): no paper shows or predicts a width exponent for the optimal lr at fixed large batch that differs from muP; the evidence is empirical (Lingle) and coarse. The SDE rules (Malladi, Complete(d)P) are noise-dominated and are themselves expected to fail at large batch.
8. For (c): commutation with uniform bounds is proved only for two-layer mean-field SGD (Mei) and multilayer unit-embedding SGD (Nguyen-Pham), with exp(T) constants and polynomial rates, and not for Adam; Zhang et al.'s uniformity in B is stated as an expectation, and their Theorem 2 only gives a width depending on (B, t).
9. The only rigorous growing-horizon width result (Sakai-Imaizumi, linear, full-batch GD) needs a coupling T = o(sqrt n) with the limit objective changing in T: a template for what a Q coupling would look like (an explicit crossover in Q/n or Q/n^alpha), not a proof.
10. Mean-field models with explicit joint scaling (2402.01092, 2409.17858) give additive bottlenecks in (N, P, t) with a width-independent feature-learning strength; online SGD removes the data bottleneck, batch size adds a variance coefficient only.
11. Loss-level and lr-level statements must be kept apart: finite-width corrections that grow with P/N (variance of init) change the achieved loss and its dispersion; whether they shift the lr optimum is a separate calculation that none of these papers performs.
12. Exponents vs constants: where P enters, it enters as a coefficient (P/N) or via a crossover scale (P ~ sqrt N, P ~ N, T ~ sqrt n); in no source does it change the exponent of a width law in the muP regime.
13. The risk to the release demo is therefore (i) a coefficient (finite-size) effect growing as Q/n that biases the n = 256 optimum relative to n = 2048, to be seen as a drift in Lingle-type sweeps; (ii) not an exponent change.
14. What is missing in the literature: a uniform-in-Q quantitative Master Theorem for the Adam-type program (TP4's own remark); a statement of (n, Q) -> inf for feature learning with a lr exponent; a rank-aware treatment of the token Gram min(Q, n).
15. Suggested premise wording for the engine: "TP width rules hold at Q = Theta(1); at Q >> n they are assumed (empirically supported by Lingle 2404.05728 and Vyas 2305.18411, not proved) to hold with the same exponents, with finite-size corrections of relative size controlled by Q/n or sqrt-type crossovers that the engine does not compute."
