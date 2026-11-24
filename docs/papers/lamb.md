# Large Batch Optimization for Deep Learning: Training BERT in 76 minutes (LAMB)
arXiv 1904.00962v5 · Yang You, Jing Li, Sashank Reddi, Jonathan Hseu, Sanjiv Kumar, Srinadh Bhojanapalli, Xiaodan Song, James Demmel, Kurt Keutzer, Cho-Jui Hsieh · source: `references/papers/lamb/iclr2020_conference.tex` (main; `\input`s the files below; `conclusion.tex` is empty, `acknowledgement.tex` has no content)

Anchor convention (relative to `references/papers/lamb/`): `[main:N]` = `iclr2020_conference.tex:N`; `[intro:N]` `[pre:N]` `[alg:N]` `[exp:N]` `[app:N]` = `introduction.tex`, `prelims.tex`, `algorithms.tex`, `experiments.tex`, `appendix.tex`. Lines starting with `%` and `\iffalse ... \fi` blocks are not transcribed.

## 1. Scope and setting

- Optimizer paper: a layerwise-adaptive large-batch method. "Inspired by LARS" a general strategy (layerwise unit-$\ell_2$ update normalisation, step scaled by $\phi(\|x\|)$) [alg:5-12]; instantiated with momentum SGD as LARS (Algorithm `alg:lars`) and with Adam as LAMB (Algorithm `alg:lamb`) [alg:23-26, alg:81]. LARS is cited from `you2017scaling` [alg:26]; this paper analyses it.
- Tasks: BERT-Large pre-training (Wikipedia + BooksCorpus, SQuAD-v1 F1 as metric, batch 512 to 32K and a 64K/32K mixed-batch scheme) and ImageNet/ResNet-50 (batch 512 to 32K) [exp:36, exp:146]; small-batch checks on CIFAR-10 (DavidNet) and MNIST (LeNet) [app:226-230].
- Scaling axes: batch size (BERT: 512 to 64K) at fixed number of epochs. No width, depth or parameterization theory.
- Proved vs empirical: two convergence theorems (LARS, LAMB) for $\beta_1=0,\lambda=0$, large batch $b=T$ [alg:67, alg:83]; the rest is empirical.

## 2. Notation and definitions

- $x\in\mathbb R^d$, $x_{t,j}$ or $[x_t]_j$ coordinate $j$; $\mathbb I=[\mathbb I_1,\dots,\mathbb I_h]$ column-submatrix decomposition, $\mathbb I_i$ is $d\times d_h$; $x^{(i)}=\mathbb I_i^\top x\in\mathbb R^{d_i}$ the block ("layer") $i\in\{1,\dots,h\}$; $\nabla_if$ gradient w.r.t. $x^{(i)}$; $u^2$, $u/v$ elementwise; $\|\cdot\|$ $\ell_2$, $\|\cdot\|_1$ $\ell_1$ [pre:4-6].
- Problem: $\min_x f(x):=\mathbb E_{s\sim\mathbb P}[\ell(x,s)]+\frac\lambda2\|x\|^2$ [pre:11]; $x$ model parameters, $\ell$ loss [pre:14]. $S_t$ is $b$ samples, $g_t$ their mean gradient [alg:38, alg:54].
- $L=(L_1,\dots,L_h)^\top$ per-block smoothness constants; $L_\infty=\max_iL_i$, $L_{avg}=\sum_iL_i/h$ [pre:21-22]. $\sigma=(\sigma_1,\dots,\sigma_h)^\top$ per-layer and $\tilde\sigma=(\tilde\sigma_1,\dots,\tilde\sigma_d)^\top$ per-coordinate gradient-noise standard deviations [pre:24]. $G$ gradient bound [pre:25]. $x_a$ an iterate drawn uniformly from $\{x_1,\dots,x_T\}$ [alg:75].
- $\phi:\mathbb R^+\to\mathbb R^+$ scaling function [alg:12]; $\alpha_l\le\phi(v)\le\alpha_u$ its bounds in the theorems [alg:71]; $\gamma_l,\gamma_u$ the clip bounds in $\phi(z)=\min\{\max\{z,\gamma_l\},\gamma_u\}$ [alg:20].
- Trust ratio: the paper never uses the name in the algorithm; the layerwise factor is $\phi(\|x_t^{(i)}\|)/\|r_t^{(i)}+\lambda x_t^{(i)}\|$ [alg:60]; Appendix calls the quantity plotted "the LAMB trust ratio" [app:400-402, app:447].

## 3. Assumptions

- $\ell$ is $L_i$-smooth in each block: $\|\nabla_i\ell(x,s)-\nabla_i\ell(y,s)\|\le L_i\|x^{(i)}-y^{(i)}\|$ for all $x,y,s$ [pre:16-21].
- Variance: $\mathbb E\|\nabla_i\ell(x,s)-\nabla_if(x)\|^2\le\sigma_i^2$ per block [pre:22], and $\mathbb E\|[\nabla\ell(x,s)]_i-[\nabla f(x)]_i\|^2\le\tilde\sigma_i^2$ per coordinate [pre:23].
- Bounded gradients: "$[\nabla l(x,s)]_j\le G$ for all $i\in[d]$, $x$, $s$" [pre:25]. "Such assumptions are typical" [pre:26].
- Theorems: $\beta_1=0$ and $\lambda=0$ ("our analysis should extend to the general case" for LARS; "the calculations become messy" for LAMB) [alg:67, alg:83]; $\eta_t=\eta$ constant; $b=T$; $\alpha_l\le\phi\le\alpha_u$; for LAMB also $d_i=d/h$ [alg:71, alg:87].
- Large-batch regime for the strategy: "in large-batch settings, it can be shown that this bias is small" (the layerwise normalisation gives a biased gradient); "the direction of the gradient is largely preserved" [alg:18].

## 4. Rules / parameterization

### 4.1 General strategy [alg:5-20]
Base algorithm $\mathcal A$ with layerwise update $x_{t+1}=x_t+\eta_tu_t$ [alg:7]. Two changes: (1) $u_t\to u_t/\|u_t\|$, "done layerwise i.e., the update for each layer is ensured to be unit $\ell_2$-norm" [alg:11]; (2) learning rate scaled by $\phi(\|x_t\|)$, also layerwise [alg:12]. For SGD: $x^{(i)}_{t+1}=x^{(i)}_t-\eta_t\frac{\phi(\|x_t^{(i)}\|)}{\|g_t^{(i)}\|}g_t^{(i)}$ for all layers $i\in[h]$ [alg:16, alg:18]. "The scaling term involving $\phi$ ensures that the norm of the update is of the same order as that of the parameter." "$\phi(z)=\min\{\max\{z,\gamma_l\},\gamma_u\}$ works well." For $\phi(z)=z$ the layer's rate change is $\|x_t^{(i)}\|/\|g_t^{(i)}\|$, "an estimate on the inverse of Lipschitz constant of the gradient" [alg:20]. The values of $\gamma_l,\gamma_u$ are not given anywhere in the TeX (grep of all files), nor is the $\phi$ used in the experiments.

### 4.2 LARS, Algorithm `alg:lars` [alg:34-40]
Input $x_1$, $\{\eta_t\}$, $0<\beta_1<1$, $\phi$, $\epsilon>0$ (not used in the steps). $m_0=0$. Per step: $g_t$ minibatch mean gradient; $m_t=\beta_1m_{t-1}+(1-\beta_1)(g_t+\lambda x_t)$ [alg:39]; $x^{(i)}_{t+1}=x^{(i)}_t-\eta_t\frac{\phi(\|x_t^{(i)}\|)}{\|m_t^{(i)}\|}m_t^{(i)}$ for all $i\in[h]$ [alg:40]. Weight decay $\lambda x_t$ enters before the momentum average; trust ratio uses the momentum norm. "using (heavy-ball) momentum, one can reduce the variance in the stochastic gradients at the cost of little bias" [alg:26].

### 4.3 LAMB, Algorithm `alg:lamb` [alg:50-60]
Input $x_1$, $\{\eta_t\}$, $0<\beta_1,\beta_2<1$, $\phi$, $\epsilon>0$. $m_0=v_0=0$.
1. $g_t=\frac1{|S_t|}\sum\nabla\ell(x_t,s_t)$ [alg:54].
2. $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$; $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$ [alg:55-56].
3. Bias correction $m_t\leftarrow m_t/(1-\beta_1^t)$, $v_t\leftarrow v_t/(1-\beta_2^t)$ [alg:57-58].
4. Ratio $r_t=\frac{m_t}{\sqrt{v_t}+\epsilon}$ [alg:59] ($\epsilon$ added after the square root, elementwise).
5. $x^{(i)}_{t+1}=x^{(i)}_t-\eta_t\frac{\phi(\|x_t^{(i)}\|)}{\|r_t^{(i)}+\lambda x_t^{(i)}\|}(r_t^{(i)}+\lambda x_t^{(i)})$ [alg:60].

Weight decay $\lambda$ is added to the Adam ratio (decoupled from the moments) and inside the normalised direction, so the trust-ratio denominator is the norm of $r+\lambda x$ [alg:60]. Per-layer scalar $\phi(\|x\|)/\|r+\lambda x\|$ with $\ell_2$ norms ("We use L2 norm as the default"; other norms changed validation accuracy by less than 0.1 percent) [app:214-215]. Adaptivity "two-fold: (i) per dimension normalization with respect to the square root of the second moment used in Adam and (ii) layerwise normalization" [alg:81]. "When $\beta_1=0$ and $\beta_2=0$, the algorithm reduces to be Sign SGD where the learning rate is scaled by square root of the layer dimension" [alg:81]. What a "layer" $x^{(i)}$ is (whole tensors, weights vs biases, embeddings, norm gains, output head) is not stated; "Training an $h$-layer neural network" [alg:3]. No parameter is exempted from the trust ratio or weight decay in the TeX (grep "bias|embed|exclude|norm" finds nothing relevant).

### 4.4 Hyperparameters and defaults
| Quantity | Value | Anchor |
|---|---|---|
| $\beta_1,\beta_2$ | 0.9, 0.999 "in all our experiments; we only tune the learning rate" | [exp:6] |
| Defaults ("for other parameters") | weight decay $\lambda=0.01$, $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-6}$; $\beta_1,\beta_2$ not tuned | [app:283-289] |
| LR schedule | polynomial decay $\eta_t=\eta_0\times(1-t/T)$, "same as in BERT baseline", all applications | [exp:6] |
| Warmup | linear-epoch warmup (see 4.5); mixed batch: re-warm-up from zero at the start of stage 2, then decay | [exp:7, exp:109-111] |
| $\epsilon$ for Nadam-style variants | N-LAMB / NN-LAMB use $\beta_1=0.975$, $\beta_2=0.999$, $\epsilon=10^{-8}$ (Dozat's Nadam values) | [app:185] |
| Bias correction | in Algorithm `alg:lamb`; Appendix says it can be removed ("we removed adam-correction from the LAMB optimizer"), because it "essentially has the same effect as learning rate warmup" | [alg:57-58, app:198-202, app:208] |
| Norm | $\ell_2$ | [app:215] |
| $\phi$, $\gamma_l$, $\gamma_u$ | not stated for experiments | [alg:20] |
| BERT schedule | seq length 128 for the first 9/10 of epochs, 512 for the last 1/10; 15625 iterations at batch 32768 (14063 + 1562) | [exp:38, exp:88] |

### 4.5 Batch-size scaling rules
- LAMB experiments: "we did not tune the hyperparameters of LAMB while increasing the batch size. We use the square root of LR scaling rule to automatically adjust learning rate and linear-epoch warmup scheduling" [exp:7, exp:195].
- Table `table:hyper_parameters` (BERT, fixed epochs) [exp:204-209]: batch 512, 1K, 2K, 4K, 8K, 16K, 32K; LR $\frac5{2^{k}\times10^3}$ with $k=3.0,2.5,2.0,1.5,1.0,0.5,0.0$ (each doubling of batch multiplies LR by $\sqrt2$) [exp:207]; warmup ratio $\frac1{320},\frac1{160},\frac1{80},\frac1{40},\frac1{20},\frac1{10},\frac15$ [exp:209]; "batch size 32K needs to finish 15625 iterations. It uses $0.2\times15625=3125$ iterations for learning rate warmup" [exp:199].
- Table `table:resnet_hyper_parameters` (ResNet-50, 90 epochs) [exp:225-230]: LR $\frac4{2^{k}\times100}$ with the same $k$ [exp:228]; warmup epochs $0.3125,0.625,1.25,2.5,5,10,20$ [exp:230].
- Mixed batch (BERT): stage 1 (seq 128) batch 65536, stage 2 (seq 512) batch 32768; "we did not observe any speedup by increasing the batch size from 65536 to 131072 for the first stage"; the LR value used for 64K is not tabulated [exp:99-112].
- Claims about plain SGD (cited, not the paper's rules): large minibatch reduces variance, "much larger learning rates ... typically of the order square root of the minibatch size"; "up to certain minibatch sizes, linear scaling of the learning rate with minibatch size can be used"; "(i) linear scaling of learning rate is harmful during the initial phase; thus, a hand-tuned warmup ... (ii) linear scaling of learning rate can be detrimental beyond a certain batch size" [intro:7]; "Earlier works on large batch optimization ... mostly focused on convex models, benefiting by a factor of square root of batch size using appropriately large learning rate" [intro:22]; Krizhevsky: linear scaling "works better up to certain batch sizes"; Goyal et al.: warm-up then regular LR policy; Shallue et al.: "learning rate scaling heuristics with the batch size do not hold across all problems or across all batch sizes" [intro:24].
- Baselines: AdamW tuned by grid search with weight decay also tuned [exp:12-14]; AdamW with default L2 ("default (0.01)") and with it disabled; weight decay values $10^{-5},10^{-4},10^{-3},10^{-2}$ in ImageNet tables [app:733, app:787, app:840, app:893]; CIFAR AdamW weight decay $\{10^{-4},10^{-3},10^{-2},10^{-1},1.0\}$ [app:237].

## 5. Theorems, lemmas, propositions

All statements as given (the $O(\cdot)$ hides $\alpha_l,\alpha_u$). $\Delta:=f(x_1)-f(x^*)$.

- **Theorem `thm:sgd-conv`** (cited from `ghadimi2013stochastic`) [pre:34-40]: with $b=T$ and appropriate LR, $\mathbb E[\|\nabla f(x_a)\|^2]\le O\big(\frac{\Delta L_\infty}T+\frac{\|\sigma\|^2}T\big)$.
- **Theorem `thm:lars-conv`** [alg:69-76]: $\eta_t=\eta=\sqrt{\frac{2\Delta}{\alpha_u^2\|L\|_1T}}$ for all $t$, $b=T$, $\alpha_l\le\phi(v)\le\alpha_u$ for all $v>0$ ($\alpha_l,\alpha_u>0$). For LARS (Algorithm `alg:lars`, $\beta_1=0,\lambda=0$): $\Big(\mathbb E\big[\frac1{\sqrt h}\sum_{i=1}^h\|\nabla_if(x_a)\|\big]\Big)^2\le O\Big(\frac{\Delta L_{avg}}T+\frac{\|\sigma\|_1^2}{Th}\Big)$ [alg:71, alg:73].
- **Theorem `thm:lamb-conv`** [alg:85-100]: same $\eta$, $b=T$, $d_i=d/h$, $\alpha_l\le\phi\le\alpha_u$ [alg:87]; for LAMB ($\beta_1=0,\lambda=0$):
  1. $\beta_2=0$: $\Big(\mathbb E\big[\frac1{\sqrt d}\|\nabla f(x_a)\|_1\big]\Big)^2\le O\Big(\frac{\Delta L_{avg}}T+\frac{\|\tilde\sigma\|_1^2}{Th}\Big)$ [alg:91].
  2. $\beta_2>0$: $\mathbb E[\|\nabla f(x_a)\|^2]\le O\Big(\sqrt{\frac{G^2d}{h(1-\beta_2)}}\times\Big[\sqrt{\frac{2\Delta\|L\|_1}T}+\frac{\|\tilde\sigma\|_1}{\sqrt T}\Big]\Big)$ [alg:96].
- **Discussion of the rates** [alg:103]: convergence criterion is $(\mathbb E[\sum_i\|\nabla_if\|])^2$ versus $\mathbb E[\|\nabla f\|^2]$ for SGD, and dependence on $L,\sigma$ differs; "the convergence rate of LARS is better than SGD when the gradient is denser than curvature and stochasticity"; for dense gradients LARS and LAMB "depend on $L_{avg}$ instead of $L_\infty$"; "We obtain slightly worse rates for the case where $\beta_2>0$; although, we believe that its behavior should be better than the case $\beta_2=0$".
- **Proof of LARS theorem** [app:3-54]: smoothness descent inequality [app:14]; with $\Delta_t^{(i)}=g_t^{(i)}-\nabla_if(x_t)$ it reaches $f(x_{t+1})\le f(x_t)-\eta_t\sum_i\phi\|\nabla_if\|+2\eta_t\sum_i\phi\|\Delta_t^{(i)}\|+\frac{\eta_t^2\alpha_u^2}2\|L\|_1$ [app:36]; then $\mathbb E[f(x_{t+1})]\le f(x_t)-\eta_t\alpha_l\sum_i\|\nabla_if\|+2\eta_t\alpha_u\frac{\|\sigma\|_1}{\sqrt b}+\frac{\eta_t^2\alpha_u^2}2\|L\|_1$ [app:42]; final bound for $\frac1T\sum_t\sum_i\mathbb E\|\nabla_if(x_t)\|$ [app:50-51].
- **Proof of LAMB theorem** [app:56-111]: update recalled as $x^{(i)}_{t+1}=x^{(i)}_t-\eta_t\phi(\|x_t^{(i)}\|)\frac{r_t^{(i)}}{\|r_t^{(i)}\|}$ [app:61]; uses "$\|r_t^{(i)}\|\le\sqrt{\frac{d_i}{1-\beta_2}}$ and $\sqrt{v_t}\le G$" [app:78]; for $\beta_2=0$ the bound on $T_1$ with $\sqrt{1/d_i}$ replaces $\sqrt{(1-\beta_2)/(G^2d_i)}$ and "the rest of the proof for $\beta_2=0$ is similar" [app:80-83]; sign-disagreement probability bound used without statement [app:92]; $\mathbb E[T_1]\le-\eta_t\alpha_l\sqrt{\frac{h(1-\beta_2)}{G^2d}}\|\nabla f(x_t)\|^2+\eta_t\alpha_u\sum_{i,j}\frac{\sigma_{i,j}}{\sqrt b}$ [app:94]; final [app:108-109].
- **Rate comparison** (Appendix `sec:conv-compare`) [app:114-127]: $\big(\sum_i\|\nabla_if(x_t)\|\big)^2=\frac{\psi(\nabla f(x_t))d\|\nabla f(x_t)\|^2}h\ge\frac{\psi_gd\|\nabla f\|^2}h$, $\|L\|_1^2\le\frac{\psi_Ld^2\|L\|_\infty^2}{h^2}$, $\|\sigma\|_1^2=\frac{\psi_\sigma d\|\sigma\|^2}h$ [app:119-121]; then $(\mathbb E\|\nabla f(x_a)\|)^2\le O\big(\frac{\Delta L_\infty}T\frac{\psi_L}{\psi_g^2}+\frac{\|\sigma\|^2}T\frac{\psi_\sigma^2}{\psi_g^2}\big)$ [app:125]; "If $\psi_L\ll\psi_g^2$ and $\psi_\sigma\ll\psi_g^2$ then LARS ... we gain over SGD" [app:127].

## 6. Derivation logic / heuristics

- Motivation: SGD's rate depends on $L_\infty$, "the maximum of smoothness across dimension", which "can lead to significantly slow convergence"; tuning $\eta_t$ in large batch is difficult [pre:42]. Layerwise normalisation "provides robustness to exploding gradients ... and plateaus"; it "essentially ignores the size of the gradient and is particularly useful in large batch settings where the direction of the gradient is largely preserved" [alg:18].
- $\phi$ keeps the update norm of the same order as the parameter norm; with $\phi(z)=z$ the ratio is an inverse-Lipschitz estimate [alg:20].
- Trust-ratio observation: "these ratios are very different from each other for different layers. LAMB uses the trust ratio to help the slow learners to train faster" [app:400-402].
- Bias correction as warmup: with Adam correction the effective LR is $\eta_t:=\eta_t*\sqrt{(1-\beta_2^t)/(1-\beta_1^t)}$ [app:201].
- Mixed-batch: switching to a new optimization problem needs a re-warm-up; "Increasing the batch size is able to warm-up and stabilize the optimization process, but decreasing the batch size brings chaos ... and can cause divergence" [exp:107-110].
- Validation loss is "not reliable for large-batch training": accuracy / F1 used instead [app:297-298].

## 7. Empirical claims

- BERT-Large (F1 on SQuAD-v1 dev, baseline 90.395 at batch 512, 1000k steps, 16 TPUv3, 81.4h) [exp:38, exp:50]. Table [exp:47-67]: LAMB 512 / 1000k / 91.752; 1k / 500k / 91.761; 2k / 250k / 91.946; 4k / 125k / 91.137; 8k / 62500 / 91.263; 16k / 31250 / 91.345; 32k / 15625 / 91.475 (101.2m on 1024 TPUs); 64k/32k mixed / 8599 steps / 90.584 / 76.19m. Text: "49.1 times speedup by 64 times computational resources (76.7% efficiency)" [exp:90]; mixed batch "8599 iterations and finish BERT training in 76 minutes (100.2% efficiency)" [exp:112]; Appendix: 76.8% and 101.8% [app:383, app:389].
- LAMB vs LARS on BERT [exp:138-140]: LARS 90.717, 90.369, 90.748, 90.537, 90.548, 89.589, diverge (512 ... 32K); LAMB 91.752 ... 91.475; "LARS stops scaling at the batch size of 16K" [exp:130].
- AdamW on BERT: three tuning strategies; "stops scaling at the batch size of 16K because it is not able to achieve the target F1 score (88.1 vs 90.4)"; fails for 64K/32K [exp:119-124]; tuning table at 16K [app:333-349].
- ImageNet/ResNet-50 (90 epochs, 16K): Adagrad/Adam/AdamW 55.38%/66.04%/67.27% top-1; with Goyal et al.'s warmup + step decay 72.0%/73.48%/73.07% [exp:152-155]; table: momentum 0.7520, LAMB 0.7666 [exp:186]; LAMB at 32K 76.4% vs LARS 76.3%; at 2K 77.11% vs 76.6% [exp:161-162]; per-batch LAMB top-1 0.7696, 0.7706, 0.7711, 0.7692, 0.7689, 0.7666, 0.7642 for 512 to 32K [exp:234]. Baseline 76.3% in 90 epochs [exp:149].
- N-LAMB / NN-LAMB (Nesterov first / both moments) reach accuracy "comparable" to LAMB at 32K on ResNet-50 [app:183-185].
- Normalisation norm and bias correction ablations: no significant difference (<0.1 percent) [app:215]; no drop without Adam correction [app:202].
- Small tasks: CIFAR-10/DavidNet, 24 epochs, batch 512: Adagrad 0.9074, Adam 0.9225, AdamW 0.9271, momentum 0.9372, LAMB 0.9408 [app:249-252]; MNIST/LeNet, batch 1024, 30 epochs, mean of 5 runs: momentum 0.9933, Adagrad 0.9928, Adam 0.9936, AdamW 0.9941, LAMB 0.9945 [app:270-273].
- Loss curves for different batch sizes "almost identical" [app:357-358].

## 8. Reference code pointers

- LAMB implementation: `https://github.com/tensorflow/addons/blob/master/tensorflow_addons/optimizers/lamb.py` [main:132].
- BERT baseline: `https://github.com/google-research/bert` [exp:38]. No code in the TeX directory.

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. **VERIFIED typo [main:132 vs exp:88].** The abstract says "very large batch sizes of 32868"; the experiments use 32768 (32K, 15625 iterations) [exp:88].
2. **VERIFIED inconsistency [exp:88 vs exp:64].** Text: "F1 score of 91.460 in 15625 iterations for a batch size of 32768"; the table row for 32k/15625 gives 91.475 [exp:64].
3. **VERIFIED inconsistency [exp:112 vs app:383, app:389].** Mixed-batch efficiency is "100.2%" in the main text but "101.8%" in the Appendix (65.2x speedup on 64x resources); the 49.1x case is 76.7% [exp:90] vs 76.8% [app:383].
4. **VERIFIED inconsistency [exp:119 vs app:341].** Text: best AdamW at 16K reaches "88.1" F1; the Appendix table's best row is 88.540 (warmup 0.10, LR 0.0002) and 88.110 is the 0.20-warmup row [app:341, app:347]. Target F1 is "90.4" [exp:119] vs "90.5" [app:322]; baseline "90.395" [exp:38] vs "90.390" [exp:130].
5. **VERIFIED sign inconsistency [pre:31 vs pre:11].** The objective has $+\frac\lambda2\|x\|^2$ [pre:11], whose gradient adds $+\lambda x$ to the loss gradient, but the SGD update is written $x_{t+1}=x_t-\eta_t\bar g+\lambda x_t$ [pre:31] (decay with the wrong sign and without $\eta_t$). Algorithms `alg:lars`, `alg:lamb` use $g+\lambda x$ inside a minus step [alg:39, alg:60].
6. **VERIFIED sign typo in the LAMB proof [app:88 vs app:90].** The term from the sign-mismatch indicator enters with $+\eta_t\sum\mathbb E[\alpha_u|\nabla_j|\mathbb 1(\cdot)]$ [app:88] and the next line writes it as $-\eta_t\sum\alpha_u|\nabla_j|\mathbb P(\cdot)$ [app:90]; the next bound [app:94] again has $+$.
7. **VERIFIED error in the correction factor [app:201].** With $\hat m=m/(1-\beta_1^t)$, $\hat v=v/(1-\beta_2^t)$ $\hat m/\sqrt{\hat v}=\frac{m}{\sqrt v}\cdot\frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t}$ ($1-\beta_1^t$ is not under the square root), so the stated $\sqrt{(1-\beta_2^t)/(1-\beta_1^t)}$ is wrong (audit lamb-9a-7, arXiv 1904.00962v5).
8. **VERIFIED inconsistency [alg:57-58 vs app:202, app:208].** The Appendix says adam-correction was removed from LAMB; Algorithm `alg:lamb` keeps it and the main text does not say which version the experiments use.
9. **VERIFIED [app:201-202].** Since LAMB normalises $r+\lambda x$ by its norm [alg:60], any overall rescaling of $r$ (such as Adam's correction factor) cancels exactly at $\lambda=0$, $\epsilon=0$ (the setting of both theorems [alg:67, alg:83]), and otherwise acts only through its weight relative to $\lambda x$; "same effect as learning rate warmup" is then only through the $\lambda x$ share (audit lamb-9a-9, arXiv 1904.00962v5).
10. **SUSPECTED imprecision [alg:81].** For $\beta_1=\beta_2=0$ (and $\epsilon\to0$, $\lambda=0$) $r_t=\mathrm{sign}(g_t)$, $\|r^{(i)}\|=\sqrt{d_i}$, so the update is $\eta\phi(\|x\|)\mathrm{sign}(g)/\sqrt{d_i}$: the rate is divided, not multiplied, by $\sqrt{d_i}$ ("scaled by" is ambiguous).
11. **SUSPECTED typo [pre:25].** Gradient bound "$[\nabla l(x,s)]_j\le G$ for all $i\in[d]$": index $i$ vs $j$, no absolute value, $l$ vs $\ell$. The proof uses $\sqrt{v_t}\le G$ [app:78], i.e. a bound on $|g_j|$.
12. **SUSPECTED gap [app:78, alg:96].** The proof uses $\|r_t^{(i)}\|\le\sqrt{d_i/(1-\beta_2)}$ and $\sqrt{v_t}\le G$ ignoring $\epsilon$, though Algorithm `alg:lamb` has it (bias correction keeps both bounds; $\epsilon$ turns $G$ into $G+\epsilon$ in the lower bound); also $\sigma_{i,j}$ [app:94] is not defined ($\tilde\sigma$ is [pre:23]). The $\beta_2=0$ case "is similar" is not written out [app:83], and the sign-disagreement probability bound [app:92] is not stated. Checked: constants in the final bounds of both theorems follow from [app:51, app:109] with the stated $\eta$.
13. **SUSPECTED inconsistency [app:119-125].** Substituting the paper's three definitions [app:119-121] into the LARS bound [alg:73] gives $\frac{\sqrt{\psi_L}}{\psi_g}$ for the curvature term and $\frac{\psi_\sigma}{\psi_g}$ for the noise term (with $L_{avg}=\|L\|_1/h$), not $\frac{\psi_L}{\psi_g^2}$ and $\frac{\psi_\sigma^2}{\psi_g^2}$ [app:125]; the curvature condition $\psi_L\ll\psi_g^2$ is equivalent, the noise condition [app:127] is not. Possibly a different $\psi$ convention (the paper cites `signsgd`) (audit lamb-9a-13, arXiv 1904.00962v5).
14. **SUSPECTED omission [alg:20, exp:6-7].** $\phi$ and its clip bounds, the parameters exempt from weight decay or the trust ratio, and the LR for the 64K stage are not stated, though "very little hyperparameter tuning" is claimed.
15. **Observation [alg:26 vs the LARS paper].** Algorithm `alg:lars` here (EMA momentum on $g+\lambda x$, trust ratio $\phi/\|m\|$) differs from the original LARS (section 4.2 of `docs/papers/lars.md`: local LR $\|w\|/(\|g\|+\beta\|w\|)$ times global LR inside a non-EMA momentum buffer, trust coefficient $\eta$).
16. **Observation [exp:199, exp:207-209].** "Linear-epoch warmup" equals constant warmup steps across batch sizes: $1000\mathrm{k}/320=500\mathrm{k}/160=\dots=15625/5=3125$ iterations [exp:50-64, exp:209]; the LR is $\propto\sqrt B$ (BERT $6.25\times10^{-4}$ at 512 to $5\times10^{-3}$ at 32K, ResNet $5\times10^{-3}$ to $4\times10^{-2}$; ratio $8=\sqrt{64}$) [exp:207, exp:228]. Neither rule is derived.

### 9b. Discrepancies with our files

- `docs/research/scion_lmo.md:62` ("LARS: uSCG with norm $\max_l\|W_l\|_F$") and `:182` ("LARS/LAMB: layerwise Frobenius"), `:21` ("LARS/LAMB-style layer normalization"), against `:15` ("its length is fixed at gamma*rho"). In the LAMB paper the update's $\ell_2$ length is $\eta_t\phi(\|x^{(i)}\|)$ [alg:16, alg:60], proportional to the layer's weight norm when $\phi$ is the identity and constant only outside the clip range $[\gamma_l,\gamma_u]$ [alg:20]; a fixed-radius LMO step matches only the clipped regime.
- `docs/papers/tp5.md:132` records LARS/Lamb as $g\leftarrow\frac{\|w\|_F}{\|g\|_F}g$. In LAMB the normalised vector is the Adam ratio plus decay, $r+\lambda x$, not $g$ [alg:60], and $\phi$ may clip [alg:20]; the update length is $\eta\phi(\|x\|)$ either way, which is the quantity TP5's argument uses.
- Our optimizer brief calls LAMB/LARS "scale-invariant per tensor". In the paper: the $r$ part is invariant to the gradient scale (up to $\epsilon$ [alg:59]); with $\lambda>0$ the normalised vector $r+\lambda x$ is not [alg:60]; $\epsilon$ sits inside $r$, before the layer normalisation, so its role is relative to $\sqrt{v_t}$ only.
- `docs/papers/power_lines.md:125` (LAMB 65536 to 131072 sequences gives no speedup, 16.8M tokens) agrees with [exp:103-104] (seq 128 in stage 1 [exp:100]).
- Engine: `relative.LAMB`, `relative.LARS` (every layer, as [alg:60] for each $i$; `relative.started_matrices` runs the inner step on vectors and zero-initialised matrices, a choice the TeX does not make: with $\phi$ the identity a zero $x^{(i)}$ never moves [alg:60]); `tests/references.py` `LAMB_BATCH` records the fixed betas [exp:6].
- Batch lr: the paper scales LAMB's lr untuned by the "square root of LR scaling rule" at fixed epochs [exp:7, exp:195, exp:199], i.e. $\eta\propto\sqrt B$ as the BERT table's values show ($5/(2^{3.0}\times10^3)$ at 512 to $5/(2^{0.0}\times10^3)$ at 32K [exp:207]); it names the rule in prose and states no exponent, so it is not a `PAPER_CLAIM_RECORDS` field. The engine reports no batch rule (`Undetermined`: LAMB normalises after its fixed-beta filter, whose stationary response is underived), which `tests/test_optimizer_references.py::test_lamb_and_lars_batch_rules` asserts; Adam's $B^{1/2}$ at fixed $D$ is this rule, but the engine does not borrow it.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and comment lines omitted); `% [prefix:N]` is the source line number, not TeX. `tests/references.py` points every sourced value here.

`lamb/iclr2020_conference.tex`:

```tex
Training large deep neural networks on massive datasets is computationally very challenging. There has been recent surge in interest in using \emph{large batch} stochastic optimization methods to tackle this issue. The most prominent algorithm in this line of research is $\lars$, which by employing \emph{layerwise adaptive} learning rates trains $\resnet$ on ImageNet in a few minutes. However, $\lars$ performs poorly for attention models like $\bert$, indicating that its performance gains are \emph{not} consistent across tasks. In this paper, we first study a principled layerwise adaptation strategy to accelerate training of deep neural networks using large mini-batches. Using this strategy, we develop a new layerwise adaptive large batch optimization technique called $\lamb$; we then provide convergence analysis of $\lamb$ as well as $\lars$, showing convergence to a stationary point in general nonconvex settings. Our empirical results demonstrate the superior performance of $\lamb$ across various tasks such as $\bert$ and $\resnet$-50 training with very little hyperparameter tuning. In particular, for $\bert$ training, our optimizer enables use of very large batch sizes of 32868 without any degradation of performance. By increasing the batch size to the memory limit of a TPUv3 Pod, $\bert$ training time can be reduced from 3 days to just 76 minutes (Table \ref{table:results}). The $\lamb$ implementation is available online\footnote{\url{https://github.com/tensorflow/addons/blob/master/tensorflow_addons/optimizers/lamb.py}}. % [main:132]
```

`lamb/introduction.tex`:

```tex
Synchronous $\sgd$ on large minibatches benefits from reduced variance of the stochastic gradients used in $\sgd$. This allows one to use much larger learning rates in $\sgd$, typically of the order square root of the minibatch size. Surprisingly, recent works have demonstrated that up to certain minibatch sizes, linear scaling of the learning rate with minibatch size can be used to further speed up the training \cite{goyal2017accurate}. These works also elucidate two interesting aspects to enable the use of linear scaling in large batch synchronous $\sgd$: (i) linear scaling of learning rate is harmful during the initial phase; thus, a hand-tuned warmup strategy of slowly increasing the learning rate needs to be used initially, and (ii) linear scaling of learning rate can be detrimental beyond a certain batch size. Using these tricks, \cite{goyal2017accurate} was able to drastically reduce the training time of ResNet-50 model from 29 hours to 1 hour using a batch size of 8192. While these works demonstrate the feasibility of this strategy for reducing the wall time for training large deep neural networks, they also highlight the need for an adaptive learning rate mechanism for large batch learning. % [intro:7]
The literature on optimization for machine learning is vast and hence, we restrict our attention to the most relevant works here. Earlier works on large batch optimization for machine learning mostly focused on convex models, benefiting by a factor of square root of batch size using appropriately large learning rate. Similar results can be shown for nonconvex settings wherein using larger minibatches improves the convergence to stationary points; albeit at the cost of extra computation. However, several important concerns were raised with respect to generalization and computational performance in large batch nonconvex settings. It was observed that training with extremely large batch was difficult~\citep{keskar2016large, hoffer2017train}. Thus, several prior works carefully hand-tune training hyper-parameters, like learning rate and momentum, to avoid degradation of generalization performance \citep{goyal2017accurate, li2017scaling, you2018imagenet, shallue2018measuring}. % [intro:22]
\citep{krizhevsky2014one} empirically found that simply scaling the learning rate linearly with respect to batch size works better up to certain batch sizes. To avoid optimization instability due to linear scaling of learning rate, \citet{goyal2017accurate} proposed a highly hand-tuned learning rate which involves a warm-up strategy that gradually increases the LR to a larger value and then switching to the regular LR policy (e.g. exponential or polynomial decay). Using LR warm-up and linear scaling, \citet{goyal2017accurate} managed to train $\resnet$-50 with batch size 8192 without loss in generalization performance. However, empirical study \citep{shallue2018measuring} shows that learning rate scaling heuristics with the batch size do not hold across all problems or across all batch sizes. % [intro:24]
```

`lamb/prelims.tex`:

```tex
\min_{x \in \mathbb{R}^d} f(x) := \mathbb{E}_{s \sim \mathbb{P}}[\ell(x, s)] + \frac{\lambda}{2} \|x\|^2, % [pre:11]
We assume function $\ell(x)$ is $L_i$-\emph{smooth} with respect to $x^{(i)}$, i.e., there exists a constant $L_i$ such that % [pre:16]
\|\nabla_i \ell(x, s)-\nabla_i \ell(y, s)\| \le L_i\|x^{(i)}-y^{(i)}\|,\quad\forall\ x, y \in \reals^d, \text{ and } s \in \mathcal{S}, % [pre:19]
for all $i \in [h]$. We use $L = (L_1, \cdots, L_h)^\top$ to denote the $h$-dimensional vector of Lipschitz constants. % [pre:21]
We use $L_\infty$ and $L_{avg}$ to denote $\max_i L_i$ and $\sum_i \tfrac{L_i}{h}$ respectively. We assume the following bound on the variance in stochastic gradients: $\mathbb{E}\|\nabla_i \ell(x, s) - \nabla_i f(x)\|^2 \leq \sigma_i^2$ for all $x \in \mathbb{R}^d$ and $i \in [h]$. % [pre:22]
Furthermore, we also assume $\mathbb{E}\|[\nabla \ell(x, s)]_i - [\nabla f(x)]_i\|^2 \leq \tilde{\sigma}_i^2$ for all $x \in \mathbb{R}^d$ and $i \in [d]$. % [pre:23]
Finally, we assume that the gradients are bounded i.e., $[\nabla l(x,s)]_j \leq G$ for all $i \in [d]$, $x \in \mathbb{R}^d$ and $s \in \mathcal{S}$. % [pre:25]
x_{t+1} = x_{t} - \eta_t \frac{1}{|\mathcal{S}_t|} \sum_{s_t \in \mathcal{S}_t} \nabla \ell(x_t, s_t) + \lambda x_t, % [pre:31]
```

`lamb/algorithms.tex`:

```tex
x_{t+1} = x_t + \eta_t u_t, % [alg:7]
\item The update is normalized to unit $l_2$-norm. This is ensured by modifying the update to the form $u_t/\|u_t\|$. Throughout this paper, such a normalization is done layerwise i.e., the update for each layer is ensured to be unit $l_2$-norm. % [alg:11]
\item The learning rate is scaled by $\phi(\|x_t\|)$ for some function $\phi:\mathbb{R}^{+} \rightarrow \mathbb{R}^+$. Similar to the normalization, such a scaling is done layerwise. % [alg:12]
x_{t+1}^{(i)} = x_t^{(i)} - \eta_t \frac{\phi(\|x_t^{(i)}\|)}{\|g_t^{(i)}\|} g_t^{(i)} , % [alg:16]
The scaling term involving $\phi$ ensures that the norm of the update is of the same order as that of the parameter. We found that this typically ensures faster convergence in deep neural networks. In practice, we observed that a simple function of $\phi(z) = \min\{\max\{z, \gamma_l\}, \gamma_u\}$ works well. It is instructive to consider the case where $\phi(z) = z$. In this scenario, the overall change in the learning rate is $\tfrac{\|x_t^{(i)}\|}{\|g_t^{(i)}\|}$ , which can also be interpreted as an estimate on the inverse of Lipschitz constant of the gradient (see~\eqref{eq:l-const}). We now discuss different instantiations of the strategy discussed above. % [alg:20]
\STATE {\bfseries Input:} $x_1 \in \mathbb{R}^d$, learning rate $\{\eta_t\}_{t=1}^T$, parameter $0 < \beta_{1} < 1$, scaling function $\phi$, $\epsilon > 0$ % [alg:34]
\STATE Set $m_{0} = 0$ % [alg:35]
\STATE Compute $g_t = \frac{1}{|\mathcal{S}_t|} \sum_{s_t \in \mathcal{S}_t}\nabla \ell(x_t, s_t)$ % [alg:38]
\STATE $m_{t} = \beta_{1} m_{t-1} + (1 - \beta_{1}) (g_{t} + \lambda x_t)$ % [alg:39]
\STATE $x_{t+1}^{(i)} = x_{t}^{(i)} - \eta_t \frac{\phi(\|x_t^{(i)}\|)}{\|m_t^{(i)}\|} m_t^{(i)}$ for all $i \in [h]$ % [alg:40]
\STATE {\bf Input:} $x_1 \in \mathbb{R}^d$, learning rate $\{\eta_t\}_{t=1}^T$, parameters $0 < \beta_{1}, \beta_2 < 1$, scaling function $\phi$, $\epsilon > 0$ % [alg:50]
\STATE Set $m_{0} = 0$, $v_{0} = 0$ % [alg:51]
\STATE Compute $g_t = \frac{1}{|\mathcal{S}_t|} \sum_{s_t \in \mathcal{S}_t}\nabla \ell(x_t, s_t)$. % [alg:54]
\STATE $m_{t} = \beta_{1} m_{t-1} + (1 - \beta_{1}) g_{t}$ % [alg:55]
\STATE $v_{t} = \beta_{2} v_{t-1} + (1 - \beta_{2}) g_{t}^2$ % [alg:56]
\STATE $m_t = m_t/(1 - {\beta}_1^t)$ % [alg:57]
\STATE $v_t = v_t/(1 - {\beta}_2^t)$ % [alg:58]
\STATE Compute ratio $r_t = \frac{m_t}{\sqrt{v_t} + \epsilon}$ % [alg:59]
\STATE $x_{t+1}^{(i)} = x_{t}^{(i)} - \eta_t \frac{\phi(\|x_t^{(i)}\|)}{\|r_t^{(i)} + \lambda x_t^{(i)}\|} (r_t^{(i)} + \lambda x_t^{(i)})$ % [alg:60]
We now provide convergence analysis for $\lars$ in general nonconvex setting stated in this paper. For the sake of simplicity, we analyze the case where $\beta_1 = 0$ and $\lambda = 0$ in Algorithm~\ref{alg:lars}. However, our analysis should extend to the general case as well. We will defer all discussions about the convergence rate to the end of the section. % [alg:67]
Let $\eta_t = \eta = \sqrt{\tfrac{2(f(x_1) - f(x^*))}{\alpha_u^2 \|L\|_1 T}}$ \ for all $t \in [T]$, $b=T$, $\alpha_l \leq \phi(v) \leq \alpha_u$ for all $v > 0$ where $\alpha_l, \alpha_u > 0$. Then for $x_t$ generated using $\lars$ (Algorithm~\ref{alg:lars}), we have the following bound % [alg:71]
\left(\mathbb{E}\left[\frac{1}{\sqrt{h}}\sum_{i=1}^h \|\nabla_i f(x_a)\|\right]\right)^2 \leq O\left(\frac{(f(x_1) - f(x^*))L_{avg}}{T} + \frac{\|\sigma \|^2_1}{Th}\right), % [alg:73]
The second instantiation of the general strategy is obtained by using $\adam$ as the base algorithm $\mathcal{A}$. $\adam$ optimizer is popular in deep learning community and has shown to have good performance for training state-of-the-art language models like $\bert$. Unlike $\lars$, the adaptivity of $\lamb$ is two-fold: (i) per dimension normalization with respect to the square root of the second moment used in $\adam$ and (ii) layerwise normalization obtained due to layerwise adaptivity. The pseudocode for $\lamb$ is provided in Algorithm~\ref{alg:lamb}. When $\beta_1 = 0$ and $\beta_2 = 0$, the algorithm reduces to be Sign \sgd where the learning rate is scaled by square root of the layer dimension \citep{signsgd}. % [alg:81]
The following result provides convergence rate for $\lamb$ in general nonconvex settings. Similar to the previous case, we focus on the setting where $\beta_1 = 0$ and $\lambda = 0$. As before, our analysis extends to the general case; however, the calculations become messy. % [alg:83]
Let $\eta_t = \eta = \sqrt{\tfrac{2(f(x_1) - f(x^*))}{\alpha_u^2 \|L\|_1 T}}$ \ for all $t \in [T]$, $b = T$, $d_i = d/h$ for all $i \in [h]$, and $\alpha_l \leq \phi(v) \leq \alpha_u$ for all $v > 0$ where $\alpha_l, \alpha_u > 0$. Then for $x_t$ generated using $\lamb$ (Algorithm~\ref{alg:lamb}), we have the following bounds: % [alg:87]
\left(\mathbb{E}\left[\frac{1}{\sqrt{d}}\|\nabla f(x_a)\|_1\right]\right)^2 &\leq O\left(\frac{(f(x_1) - f(x^*))L_{avg}}{T} + \frac{\|\tilde{\sigma}\|^2_1}{Th}\right), % [alg:91]
\mathbb{E}[\|\nabla f(x_a)\|^2] &\leq O\left(\sqrt{\frac{G^2 d}{h(1 - \beta_2)}} \times \left[\sqrt{\frac{2(f(x_1) - f(x^*))\|L\|_1}{T}} + \frac{\|\tilde{\sigma}\|_1}{\sqrt{T}} \right]\right), % [alg:96]
{\bf Discussion on convergence rates.} We first start our discussion with the comparison of convergence rate of $\lars$ with that of $\sgd$ (Theorem~\ref{thm:sgd-conv}). The convergence rates of $\lars$ and $\sgd$ differ in two ways: (1) the convergence criterion is $(\mathbb{E}[\sum_{i=1}^h \|\nabla_i f\|])^2$ as opposed to $\mathbb{E}[\|\nabla f\|^2]$ in $\sgd$ and (2) the dependence on $L$ and $\sigma$ in the convergence rate. Briefly, the convergence rate of $\lars$ is better than $\sgd$ when the gradient is denser than curvature and stochasticity. This convergence rate comparison is similar in spirit to the one obtained in \citep{signsgd}. Assuming that the convergence criterion in Theorem~\ref{thm:sgd-conv} and Theorem~\ref{thm:lars-conv} is of similar order (which happens when gradients are fairly dense), convergence rate of $\lars$ and $\lamb$ depend on $L_{avg}$ instead of $L_\infty$ and are thus, significantly better than that of $\sgd$. A more quantitative comparison is provided in Section~\ref{sec:conv-compare} of the Appendix. The comparison of $\lamb$ (with $\beta_2$ = 0) with $\sgd$ is along similar lines. We obtain slightly worse rates for the case where $\beta_2 > 0$; although, we believe that its behavior should be better than the case $\beta_2 = 0$. We leave this investigation to future work. % [alg:103]
```

`lamb/experiments.tex`:

```tex
{\bf Experimental Setup. } To demonstrate its robustness, we use very minimal hyperparameter tuning for the $\lamb$ optimizer. Thus, it is possible to achieve better results by further tuning the hyperparameters. The parameters $\beta_1 $ and $\beta_2$ in Algorithm~\ref{alg:lamb} are set to $0.9$ and $0.999$ respectively in all our experiments; we only tune the learning rate. We use a polynomially decaying learning rate of $\eta_t = \eta_0 \times (1 - t/T)$ in Algorithm~\ref{alg:lamb}), which is the same as in $\bert$ baseline. This setting also works for all other applications in this paper. % [exp:6]
Furthermore, for $\bert$ and $\resnet$-50 training, we did not tune the hyperparameters of $\lamb$ while increasing the batch size. We use the square root of LR scaling rule to automatically adjust learning rate and linear-epoch warmup scheduling. %\textcolor{red}{Yang: explain what square root LR scaling is and linear epoch warmup is. Please provide details and connect them to the parameters of Algorithm~\ref{alg:lamb}} %\textcolor{red}{Yang: describe the whole experimental setup here e.g. TPU etc}. % [exp:7]
For the first choice, we maintain the same training procedure as the baseline except for changing the training optimizer to $\lamb$. We run with the same number of epochs as the baseline but with batch size scaled from 512 to 32K. The choice of 32K batch size (with sequence length 512) is mainly due to memory limits of TPU Pod. Our results are shown in Table \ref{table:results}. By using the $\lamb$ optimizer, we are able to achieve a F1 score of 91.460 in 15625 iterations for a batch size of 32768 (14063 iterations for sequence length 128 and 1562 iterations for sequence length 512). % [exp:88]
We achieved 49.1 times speedup by 64 times computational resources (76.7\% efficiency). % [exp:90]
To obtain further improvements, we use the {\bf Mixed-Batch Training} procedure with $\lamb$. % [exp:99]
In particular, the batch size can be increased to 131072 for the first stage. % [exp:103]
However, we did not observe any speedup by increasing the batch size from 65536 to 131072 for the first stage, thus, we restrict the batch size to 65536 for this stage. % [exp:104]
Because we switched to a different optimization problem, it is necessary to re-warm-up the optimization. % [exp:109]
Instead of decaying the learning rate at the second stage, we ramp up the learning rate from zero again in the second stage (re-warm-up). % [exp:110]
As with the first stage, we decay the learning rate after the re-warm-up phase. % [exp:111]
With this method, we only need 8599 iterations and finish $\bert$ training in 76 minutes (100.2\% efficiency). % [exp:112]
For $\bert$ and ImageNet training, we did not tune the hyperparameters of $\lamb$ optimizer when increasing the batch size. We use the square root LR scaling rule and linear-epoch warmup scheduling to automatically adjust learning rate. The details can be found in Tables \ref{table:hyper_parameters} and \ref{table:resnet_hyper_parameters} % [exp:195]
\caption{Untuned $\lamb$ for $\bert$ training across different batch sizes (fixed \#epochs). We use square root LR scaling and linear-epoch warmup. For example, batch size 32K needs to finish 15625 iterations. It uses 0.2$\times$15625 = 3125 iterations for learning rate warmup. $\bert$'s baseline achieved a F1 score of 90.395. We can achieve an even higher F1 score if we manually tune the hyperparameters.} % [exp:199]
Learning Rate & $\frac{5}{2^{3.0}\times10^{3}}$ & $\frac{5}{2^{2.5}\times10^{3}}$ & $\frac{5}{2^{2.0}\times10^{3}}$ & $\frac{5}{2^{1.5}\times10^{3}}$ & $\frac{5}{2^{1.0}\times10^{3}}$ & $\frac{5}{2^{0.5}\times10^{3}}$ & $\frac{5}{2^{0.0}\times10^{3}}$\\ % [exp:207]
Warmup Ratio & $\frac{1}{320}$ & $\frac{1}{160}$ & $\frac{1}{80}$ & $\frac{1}{40}$ & $\frac{1}{20}$ & $\frac{1}{10}$ & $\frac{1}{5}$\\ % [exp:209]
Learning Rate & $\frac{4}{2^{3.0}\times100}$ & $\frac{4}{2^{2.5}\times100}$ & $\frac{4}{2^{2.0}\times100}$ & $\frac{4}{2^{1.5}\times100}$ & $\frac{4}{2^{1.0}\times100}$ & $\frac{4}{2^{0.5}\times100}$ & $\frac{4}{2^{0.0}\times100}$\\ % [exp:228]
Warmup Epochs & 0.3125 & 0.625 & 1.25 & 2.5 & 5 & 10 & 20\\ % [exp:230]
```

`lamb/appendix.tex`:

```tex
x_{t+1}^{(i)} = x_{t}^{(i)} - \eta_t \phi(\|x_t^{(i)}\|) \frac{r_{t}^{(i)}}{\|r_t^{(i)}\|}, % [app:61]
This follows from the fact that $\|r_{t}^{(i)}\| \leq \sqrt{\frac{d_i}{1 - \beta_2}}$ and $\sqrt{v_t} \leq G$. If $\beta_2 = 0$, then $T_1$ can be bounded as follows: % [app:78]
\cite{dozat2016incorporating} suggested the best performance of Nadam was achieved by $\beta_1$ = 0.975, $\beta_2$ = 0.999, and $\epsilon$ = 1e-8. We used the same settings for N-LAMB and NN-LAMB. We scaled the batch size to 32K for ImageNet training with ResNet-50. Our experimental results show that N-LAMB and NN-LAMB can achieve a comparable accuracy compared to LAMB optimizer. Their performances are much better than momentum solver (Figure \ref{fig:n_lamb}). % [app:185]
There are two operations at each iteration in original Adam optimizer (let us call it adam-correction): % [app:198]
$$m_t = m_t/(1 - {\beta}_1^t)$$ % [app:199]
$$v_t = v_t/(1 - {\beta}_2^t)$$ % [app:200]
It has an impact on the learning rate by ${\eta}_t := {\eta}_t * \sqrt{(1 - {\beta}_2^t) / (1 - {\beta}_1^t)}$. % [app:201]
According to our experimental results, adam-correction essentially has the same effect as learning rate warmup (see Figure \ref{fig:adam_correct}). The warmup function often was implemented in the modern deep learning system. Thus, we can remove adam-correction from the LAMB optimizer. We did not observe any drop in the test or validation accuracy for BERT and ImageNet training. % [app:202]
We need to compute the matrix/tensor norm for each layer when we do the parameter updating in the LAMB optimizer. % [app:214]
We tried different norms in LAMB optimizer. However, we did not observe a significant difference in the validation accuracy of ImageNet training with ResNet-50. In our experiments, the difference in validation accuracy is less than 0.1 percent (Figure \ref{fig:lamb_norm}). We use L2 norm as the default. % [app:215]
There are several hyper-parameters in $\lamb$ optimizer. % [app:283]
${\beta}_1$ is used for decaying the running average of the gradient. % [app:285]
${\beta}_2$ is used for decaying the running average of the square of gradient. % [app:286]
The default setting for other parameters: weight decay rate $\lambda$=0.01, ${\beta}_1$=0.9, ${\beta}_2$=0.999, $\epsilon$=1e-6. % [app:287]
We did not tune ${\beta}_1$ and ${\beta}_2$. % [app:288]
However, our experiments show that tuning them may get a higher accuracy. % [app:289]
```

