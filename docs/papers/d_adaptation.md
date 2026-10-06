# Learning-Rate-Free Learning by D-Adaptation
arXiv 2301.07733v5 · Aaron Defazio, Konstantin Mishchenko · source: references/papers/d_adaptation/opt2022.tex (the only `.tex`; `\documentclass{opt2022}`, the OPT 2022 workshop class, so this is the workshop-format text of the arXiv paper; `opt2022.bbl`, `opt2022.brf`, `jmlr*.{cls,sty}` are style/bibliography files)

Anchor convention: `[N]` = `[tex: opt2022.tex:N]`, the line where the item starts. Labels are given as `label`. Lines starting with `%` are not part of the paper.

## 1. Scope and setting

- Problem: unconstrained convex minimization $\min_{x\in\mathbb R^p}f(x)$ with $f$ $G$-Lipschitz and a nonempty set of minimizers [53-58]. The unknown $D=\|x_0-x_\star\|$ and $G$ set the optimal step; the method maintains a lower bound $d_k\le D$ [82-84].
- Algorithms: dual averaging with D-Adaptation (Algorithm 1 [91-122], the one analysed); gradient descent with D-Adaptation (Algorithm 2 [204-231]); D-Adapted AdaGrad (coordinate-wise, $\ell_\infty$ distance, Algorithm 3 [249-271]); practical SGD (with momentum by primal averaging) and Adam versions for machine learning (Algorithms 4, 5 [374-435]), whose theory "no longer directly supports" the stochastic case [366].
- Scaling axes: none (no width, depth, batch or duration scaling). A learning-rate schedule $\gamma_k$ (base value 1) is an input to the practical variants [451].
- Proved (all deterministic convex Lipschitz): asymptotic $O(DG/\sqrt{n+1})$ rate without log factors (Theorem 1), non-asymptotic bound with an extra $\log_{2+}(D/d_0)$ (Theorem 2), GD variant with $\log(n+2)$ (Theorem 3), coordinate-wise AdaGrad version (Theorem 4), and $\lim d_n\ge D/(1+\sqrt3)$ under convergence of the iterates (Theorem `thm:dasym`). Not proved: the stochastic, SGD and Adam variants. The paper notes the extension to the stochastic setting "may also be applicable" [294-295].
- Empirical: 12 LIBSVM logistic regressions and 10 deep-learning problems (CIFAR10/100, ImageNet, IWSLT14, RoBERTa and GPT on BookWiki, COCO, ViT, fastMRI, DLRM), against hand-tuned baselines and COCOB [454-578].

## 2. Notation and definitions

- $x_\star$ any minimizer, $f_\star=f(x_\star)$, $D=\|x_0-x_\star\|$ [64]; $D_\infty=\|x_0-x_\star\|_\infty$ [242]; $g_k\in\partial f(x_k)$; $d_0>0$ initial lower bound on $D$; $d_k$ the running bound, $\hat d_k$ the candidate; $s_k$ weighted gradient sum; $\gamma_k$ AdaGrad-norm step scale; $\lambda_k$ general weights (Algorithms and appendix; $\lambda_k=d_k$ in the main algorithm [608-612]).
- $\log_{2+}(x):=\max(1,\log_2x)$ [175]. (Prodigy defines $\log_{2+}(a)=1+\log_2a$, a different function.)
- **Algorithm 1: Dual Averaging with D-Adaptation** (`alg:mainalg`) [91-122]. Input $x_0$, $d_0>0$. $s_0=0$, $g_0\in\partial f(x_0)$, $\gamma_0=1/\|g_0\|$. If $g_0=0$, exit with $\hat x_n=x_0$. For $k=0,\dots,n$:
  - $g_k\in\partial f(x_k)$;
  - $s_{k+1}=s_k+d_kg_k$;
  - $\gamma_{k+1}=\dfrac1{\sqrt{\sum_{i=0}^k\|g_i\|^2}}$;
  - Option I: $\hat d_{k+1}=\dfrac{\gamma_{k+1}\|s_{k+1}\|^2-\sum_{i=0}^k\gamma_id_i^2\|g_i\|^2}{2\|s_{k+1}\|}$;
  - Option II: $\hat d_{k+1}=\dfrac{\sum_{i=0}^kd_i\gamma_i\langle g_i,s_i\rangle}{\|s_{k+1}\|}$;
  - $d_{k+1}=\max(d_k,\hat d_{k+1})$;
  - $x_{k+1}=x_0-\gamma_{k+1}s_{k+1}$.
  - Return $\hat x_n=\dfrac{1}{\sum_{k=0}^nd_k}\sum_{k=0}^nd_kx_k$.
  - "There are two options to estimate $\hat d_k$, but since they have exactly the same theoretical properties, we only discuss the first" [127].
- **Algorithm 2: Gradient Descent with D-Adaptation** (`alg:gdalg`) [204-231]. Input $x_0$, $d_0>0$; $s_0=0$; if $g_0=0$ exit. For $k=0,\dots,n$: $g_k\in\partial f(x_k)$; $\lambda_k=\dfrac{d_k}{\sqrt{G^2+\sum_{i=0}^k\|g_i\|^2}}$; $s_{k+1}=s_k+\lambda_kg_k$; $\hat d_{k+1}=\dfrac{\|s_{k+1}\|^2-\sum_{i=0}^k\lambda_i^2\|g_i\|^2}{2\|s_{k+1}\|}$; $d_{k+1}=\max(d_k,\hat d_{k+1})$; $x_{k+1}=x_k-\lambda_kg_k$. Return $\hat x_n=\frac1{\sum_{k=0}^n\lambda_k}\sum_{k=0}^n\lambda_kx_k$.
- **Algorithm 3: D-Adapted AdaGrad** (`alg:dadapt-adagrad`) [249-271]. Input $x_0$, $d_0$ (default $10^{-6}$), $G_\infty$. $s_0=0$, $a_0=[G_\infty,\dots,G_\infty]$. For $k=0,\dots,n$: $g_k\in\partial f(x_k,\xi_k)$; $s_{k+1}=s_k+d_kg_k$; $a^2_{k+1}=a_k^2+g_k^2$ (coordinate-wise); $A_{k+1}=\mathrm{diag}(a_{k+1})$; $\hat d_{k+1}=\dfrac{\|s_{k+1}\|^2_{A_{k+1}^{-1}}-\sum_{i=0}^kd_i^2\|g_i\|^2_{A_i^{-1}}}{2\|s_{k+1}\|_1}$; $d_{k+1}=\max(d_k,\hat d_{k+1})$; $x_{k+1}=x_0-A_{k+1}^{-1}s_{k+1}$. Return $\hat x_n=\frac1{\sum_kd_k}\sum_kd_kx_k$. Appendix: $a_{(n+1)i}=\sqrt{G_\infty^2+\sum_{k=0}^ng_{ki}^2}$ [1103].
- **Algorithm 4: SGD with D-Adaptation** (`alg:dlb-sgd`) [374-402]. Input $x_0$; $d_0$ (default $10^{-6}$); $\gamma_k$ (default 1); $\beta=0.9$; $G$ (default $\|g_0\|$). $s_0=0$, $z_0=x_0$. For $k=0,\dots,n$: $g_k\in\partial f(x_k,\xi_k)$; $\lambda_k=\dfrac{d_k\gamma_k}G$; $s_{k+1}=s_k+\lambda_kg_k$; $z_{k+1}=z_k-\lambda_kg_k$; $x_{k+1}=\beta x_k+(1-\beta)z_{k+1}$; $\hat d_{k+1}=\dfrac{2\sum_{i=0}^k\lambda_i\langle g_i,s_i\rangle}{\|s_{k+1}\|}$; $d_{k+1}=\max(d_k,\hat d_{k+1})$.
- **Algorithm 5: Adam with D-Adaptation** (`alg:dlb-adam`) [406-435]. Input $x_0$; $d_0$ (default $10^{-6}$); $\gamma_k$ (default 1); $\beta_1,\beta_2,\epsilon$ (default 0.9, 0.999, $10^{-8}$). $s_0=0$, $m_0=0$, $v_0=0$, $r_0=0$. For $k=0,\dots,n$:
  - $g_k\in\partial f(x_k,\xi_k)$;
  - $m_{k+1}=\beta_1m_k+(1-\beta_1)d_k\gamma_kg_k$;
  - $v_{k+1}=\beta_2v_k+(1-\beta_2)g_k^2$;
  - $A_{k+1}=\mathrm{diag}(\sqrt{v_{k+1}}+\epsilon)$;
  - $x_{k+1}=x_k-A_{k+1}^{-1}m_{k+1}$;
  - learning-rate update: $s_{k+1}=\sqrt{\beta_2}\,s_k+(1-\sqrt{\beta_2})d_k\gamma_kg_k$; $r_{k+1}=\sqrt{\beta_2}\,r_k+(1-\sqrt{\beta_2})d_k\gamma_k\langle g_k,s_k\rangle_{A_{k+1}^{-1}}$;
  - $\hat d_{k+1}=\dfrac{r_{k+1}}{(1-\sqrt{\beta_2})\|s_{k+1}\|_1}$;
  - $d_{k+1}=\max(d_k,\hat d_{k+1})$.
- **Modified step for the non-asymptotic theorem** (eq `eq:g-lr`) [167-169]: $\gamma_{k+1}=\dfrac1{\sqrt{G^2+\sum_{i=0}^k\|g_i\|^2}}$.
- Hyper-gradient connection [286-289]: $\langle g_k,s_k\rangle$ "is a quantity known as the (negative) hyper-gradient"; here it supplies an estimate of the magnitude of the optimal learning rate rather than only a direction.
- General-weight form used in the appendix [608-611]: $s_{n+1}=s_n+\lambda_ng_n$, $\hat d_{n+1}=\dfrac{\gamma_{n+1}\|s_{n+1}\|^2-\sum_{k=0}^n\gamma_k\lambda_k^2\|g_k\|^2}{2\|s_{n+1}\|}$.
- Tighter bound $\tilde d_{n+1}$ [1750-1753]: $\tilde d_{n+1}=\dfrac{\sum_{k=0}^n\lambda_k\gamma_k\langle g_k,s_k\rangle}{\|s_{n+1}\|}\le D$, with $\tilde d_n\ge\hat d_n$.

## 3. Assumptions

- $f$ convex, $G$-Lipschitz (bounded subgradients $\|g_k\|\le G$, used in the proofs [789]); nonempty minimizer set [57-58]; $d_0\le D$ [162, 243].
- Coordinate version: $G_\infty=\max_x\|\nabla f(x)\|_\infty$ [237]; $d_0\le D_\infty$ [243]; $\|g\|_\infty\le G_\infty$ (Prop `prop:gradient-bound-coord`: "as long as $G\ge g_{ij}$" [1147]).
- Theorem `thm:dasym`: iterates converge, $\|x_n-x_\star\|\to0$, with step (eq `eq:g-lr`) [1688].
- Non-asymptotic Theorem 2 uses step (eq `eq:g-lr`) with $G$ and $n\ge2\log_2(D/d_0)$ [166-169].
- Limitations stated [292-297]: convex Lipschitz only; an initial lower bound $d_0$ is required; $d_0$ does not appear in the asymptotic rate; very small values work in practice ($10^{-16}$ tested [297, 515]); with float16 underflow may occur, so "we recommend using values in the range from $10^{-8}$ to $10^{-6}$ in practice" [297].

## 4. Rules / parameterization tables

No tables of rules. Defaults (practical algorithms): $d_0=10^{-6}$, $\gamma_k=1$ (schedule base value), SGD momentum $\beta=0.9$ by primal averaging, $G=\|g_0\|$, Adam $(\beta_1,\beta_2,\epsilon)=(0.9,0.999,10^{-8})$ [379-385, 411-415]. Schedule convention [451]: $\gamma_k$ "should consider 1.0 as the base value, increase towards 1.0 during warm-up, and decrease from 1 during learning rate annealing"; typically the same schedule as without D-Adaptation. SGD variant [439]: Algorithm 4's $\hat d$ carries a factor 2 relative to Algorithm 1 ("improves the practical performance"; "our theoretical rate is still valid up to constant factors"); denominator $G=\|g_0\|$ "a crude approximation to the true $G$ but appears to work very well in practice"; momentum via primal averaging [441]. Adam modifications [443-448]: weighted norms; correction factor $1-\sqrt{\beta_2}$ in $\hat d$ because $s_k$ is an EMA; "no constant multiplier was needed for $\hat d$". Option II is used for both practical methods [449]; "for the SGD case it is exactly equivalent to Option I" (the paper). Weight decay in the experiments is decoupled for D-Adaptation in the FairSeq tasks and ViT [1447, 1524, 1569, 1646].

Hyper-parameter tables of the experiments [1286-1683] (all rows):

| Table | Problem | Settings |
|---|---|---|
| `tab:logistic` [1292-1316] | Logistic regression (LIBSVM; training accuracy curves only) | 100 epochs; 1x V100; batch size 16; LR schedule 60,80,95 tenthing; seeds 10; decay 0.0; momentum 0.0; baseline LR by grid search |
| CIFAR10 [1320-1345] | Wide ResNet 16-8 | 300 epochs; 1x V100; batch 128 per GPU; LR schedule 150-225 tenthing; seeds 10; decay 0.0001; momentum 0.9; SGD LR 0.1; augmentation: random horizontal flip, random crop 32x32 (padding 4), normalization centered at (0.5,0.5,0.5) |
| CIFAR100 [1353-1376] | DenseNet [6,12,24,16], growth rate 12 | 300 epochs; 1x V100; batch 64 per GPU; 150-225 tenthing; seeds 10; decay 0.0002; momentum 0.9; SGD LR 0.05; normalization mean (0.5074,0.4867,0.4411), std (0.2011,0.1987,0.2025); random flip, random crop (32, padding 4, reflect) |
| ImageNet [1380-1403] | ResNet50 | 100 epochs; 8x V100; batch 32 per GPU; 30-60-90 tenthing; seeds 5; decay 0.0001; momentum 0.9; SGD LR 0.1; mean (0.485,0.456,0.406), std (0.229,0.224,0.225); RandomResizedCrop 224, flip; test resize 256, center crop 224 |
| fastMRI [1413-1442] | 12-layer VarNet 2.0 | 50 epochs; 8x V100; batch 1 per GPU; acceleration 4; low-frequency lines 16; mask Offset-1; flat schedule; seeds 5; decay 0.0; Adam LR 0.0003; $\beta_1,\beta_2$ = 0.9, 0.999 |
| IWSLT14 [1446-1483] | `lstm_wiseman_iwslt_de_en` (FairSeq defaults except listed) | max epoch 55; 1x V100; max tokens 4096; warmup 4000; dropout 0.3; label smoothing 0.1; shared decoder/input/output embedding True; float16 True; update frequency 1; inverse square-root schedule; seeds 10; decay 0.05 (decoupled); Adam LR 0.01; $\beta_1,\beta_2$ = 0.9, 0.98 |
| Criteo Kaggle (DLRM) [1491-1513] | own implementation based on facebookresearch/dlrm | iterations 300 000; batch 128; flat; embedding dimension 16; seeds 5; decay 0.0; Adam LR 0.0001; $\beta_1,\beta_2$ = 0.9, 0.999 |
| RoBERTa BookWiki [1522-1564] | `roberta_base`, task `masked_lm` (FairSeq defaults except listed) | max updates 23,000; 8x V100; max tokens/sample 512; dropout 0.1; attention dropout 0.1; max sentences 16; warmup 10,000; sample break mode complete; float16 True; update frequency 16; polynomial decay; seeds 5; decay 0.0; Adam LR 0.001; $\beta_1,\beta_2$ = 0.9, 0.98 |
| GPT BookWiki [1568-1610] | `transformer_lm_gpt`, task `language_modeling` | max updates 65,000; 8x V100; max tokens/sample 512; dropout 0.1; attention dropout 0.1; max sentences 1; warmup 10,000; sample break mode complete; shared embeddings True; float16 True; update frequency 16; polynomial decay; seeds 5; decay 0.005 (decoupled); Adam LR 0.001; $\beta_1,\beta_2$ = 0.9, 0.98 |
| COCO [1619-1640] | Detectron2 `faster_rcnn_X_101_32x8d_FPN_3x`, X-101-32x8d | solver steps (schedule) 210000, 250000; max iter 270000; images per batch 16; momentum 0.9; decay 0.0001 (raised to 0.00015 in the comparison [489]); SGD LR 0.02 |
| ViT [1644-1679] | `vit_tiny_patch16_224` (timm), decoupled weight decay | 300 epochs; batch size 512; cosine; warmup epochs 5; hflip 0.5; aa rand-m6-mstd0.5; mixup 0.1; cutmix 1.0; crop pct 0.9; BCE loss True; seeds 5; decay 0.1; Adam LR 0.001; $\beta_1,\beta_2$ = 0.9, 0.999 |

Observed learning rates, `table:lrs` [518-538] ("learning rates obtained by D-Adaptation for each of our deep learning experiments"; mean and standard deviation over seeds):

| Problem | Baseline LR | D-Adapted LR | Std. Dev. |
|---|---|---|---|
| CIFAR10 | 1.0 | 2.085 | 0.078 |
| CIFAR100 | 0.5 | 0.4544 | 0.029 |
| ImageNet | 1.0 | 0.9227 | 0.084 |
| IWSLT | 0.01 | 0.003945 | 0.000086 |
| GPT | 0.001 | 0.0009218 | 0.000014 |
| RoBERTa | 0.001 | 0.0009331 | 0.000011 |
| COCO | 0.2 | 0.2004 | 0.0026 |
| ViT | 0.001 | 0.0073 | 0.00085 |
| fastMRI | 0.0003 | 0.0007596 | 0.00022 |
| DLRM | 0.0001 | 0.0001282 | 0.000056 |

Note [539]: for SGD experiments PyTorch's dampening was used "for implementation consistency with Adam", requiring the learning rate to be multiplied by $1/(1-\beta_1)$ compared to undampened values, "reflected in the baseline learning rates in this table".

## 5. Theorems, lemmas, propositions, corollaries

**Lemma `lem:ip-expansion`** [613-628]. With $\gamma_k$ and weights $\lambda_k$,
$$-\sum_{k=0}^n\gamma_k\lambda_k\langle g_k,s_k\rangle=-\frac{\gamma_{n+1}}2\|s_{n+1}\|^2+\sum_{k=0}^n\frac{\gamma_k}2\lambda_k^2\|g_k\|^2+\frac12\sum_{k=0}^n(\gamma_{k+1}-\gamma_k)\|s_{k+1}\|^2.$$
Flat case ($\gamma_k=\gamma_{n+1}$, $\lambda_k=1$): $-\gamma_{n+1}\sum\langle g_k,s_k\rangle=-\frac{\gamma_{n+1}}2\|s_{n+1}\|^2+\frac{\gamma_{n+1}}2\sum\|g_k\|^2$; with weights $-\gamma_{n+1}\sum\lambda_k\langle g_k,s_k\rangle=-\frac{\gamma_{n+1}}2\|s_{n+1}\|^2+\frac{\gamma_{n+1}}2\sum\lambda_k^2\|g_k\|^2$ [620-627]. Proof [629-645]: expand $\frac{\gamma_{n+1}}2\|s_{n+1}\|^2$ using $s_{n+1}=s_n+\lambda_ng_n$ and telescope.

**Lemma `lem:key`** [647-652]. Iterates of Algorithm 1 satisfy
$$\sum_{k=0}^n\lambda_k(f(x_k)-f_\star)\le\|x_0-x_\star\|\|s_{n+1}\|+\sum_{k=0}^n\frac{\gamma_k}2\lambda_k^2\|g_k\|^2-\frac{\gamma_{n+1}}2\|s_{n+1}\|^2.$$
Proof [653-671]: convexity, $\langle s_{n+1},x_0-x_\star\rangle+\sum\lambda_k\langle g_k,x_k-x_0\rangle$ with $x_k-x_0=-\gamma_ks_k$, then Lemma `lem:ip-expansion` and $\gamma_{k+1}-\gamma_k\le0$. Main-text form [131]: $\sum_{k=0}^nd_k(f(x_k)-f_\star)\le D\|s_{n+1}\|+\sum_{k=0}^n\frac{\gamma_k}2d_k^2\|g_k\|^2-\frac{\gamma_{n+1}}2\|s_{n+1}\|^2$, versus the classical bound $\le\frac12\gamma_{n+1}^{-1}D^2+\sum_k\frac{\gamma_k}2d_k^2\|g_k\|^2$ [135]; the new bound is tighter and equivalent when $D=\|x_0-x_{n+1}\|$ since $D\|s_{n+1}\|-\frac12\gamma_{n+1}\|s_{n+1}\|^2=\frac12\gamma_{n+1}^{-1}(D^2-(D-\|x_0-x_{n+1}\|)^2)$ [138-141].

**Theorem `thm:D-lower-bound`** (distance lower bound) [673-679]. For Algorithm 1, $D\ge\hat d_{n+1}=\dfrac{\gamma_{n+1}\|s_{n+1}\|^2-\sum_{k=0}^n\gamma_k\lambda_k^2\|g_k\|^2}{2\|s_{n+1}\|}$. Proof [680-700]: Lemma `lem:key` with $\sum\lambda_k(f(x_k)-f_\star)\ge0$ and rearrangement. Remark [152-153]: the bound is "potentially vacuous if $\|s_{n+1}\|^2$ is small in comparison to $\sum\gamma_kd_k^2\|g_k\|^2$"; "the maximum over seen bounds can not be negative since our algorithm begins with a user-specified positive lower bound $d_0$".

**Lemma `lem:snp1-bound`** [701-706]. For Algorithm 1: $\|s_{n+1}\|\le\frac{2d_{n+1}}{\gamma_{n+1}}+\frac{\sum_{k=0}^n\gamma_k\lambda_k^2\|g_k\|^2}{2d_{n+1}}$. Proof idea [707-727]: $\frac{\gamma_{n+1}}2\|s_{n+1}\|^2-\sum\frac{\gamma_k}2\lambda_k^2\|g_k\|^2=\hat d_{n+1}\|s_{n+1}\|\le d_{n+1}\|s_{n+1}\|$ and $2\alpha\beta\le\alpha^2+\beta^2$ with $\alpha^2=\frac{2d_{n+1}^2}{\gamma_{n+1}}$, $\beta^2=\frac{\gamma_{n+1}}2\|s_{n+1}\|^2$. Remark [1754-1760]: the same holds with $\hat d$ replaced by $\tilde d$.

**Proposition `prop:gradient-bound`** (from Streeter-McMahan) [729-739]. $\sum_{k=0}^n\frac{\|g_k\|^2}{\sqrt{G^2+\sum_{i=0}^{k-1}\|g_i\|^2}}\le2\sqrt{\sum_{k=0}^n\|g_k\|^2}$ (eq `eq:streeter_mchmahan1`); if $\gamma_k=\frac1{\sqrt{G^2+\sum_{i=0}^{k-1}\|g_i\|^2}}$ then $\sum_{k=0}^n\frac{\gamma_k}2\|g_k\|^2\le\gamma_{n+1}\big(G^2+\sum_{k=0}^n\|g_k\|^2\big)$ (eq `eq:adagrad_bound`).

**Lemma `lem:putting-together`** [741-746]. With $\lambda_k=d_k$ for Algorithm 1: $\sum_{k=0}^nd_k(f(x_k)-f_\star)\le2Dd_{n+1}\sqrt{\sum_{k=0}^n\|g_k\|^2}+Dd_{n+1}\sum_{k=0}^n\gamma_k\|g_k\|^2$. Proof [747-770]: Lemma `lem:key`, Lemma `lem:snp1-bound`, $d_k\le d_{n+1}\le D$.

**Theorem 1** (asymptotic rate, `thm:firstthm`) [155-163]. For convex $G$-Lipschitz $f$, Algorithm 1 returns $\hat x_n$ with $f(\hat x_n)-f_\star=\mathcal O\big(\frac{DG}{\sqrt{n+1}}\big)$ as $n\to\infty$, as long as $d_0\le D$. Proof [772-836], with bounds along the way: Criterion 1 [784-787] ($d_k\ge\frac12d_{n+1}$ for $k,n\ge\hat n$, take $n\ge2\hat n$); Criterion 2 [789-797] ($r$ with $\|g_n\|^2\le\sum_{k<n}\|g_k\|^2$ for $n\ge r$; $\sum_{k=0}^n\gamma_k\|g_k\|^2\le2\sqrt{\sum_{k\le n}\|g_k\|^2}+\frac{2G^2}{\|g_0\|}$); $\sum_{k\le n}d_k\ge\frac14(n+1)d_{n+1}$ [805]; so $\frac1{\sum d_k}\sum_kd_k(f(x_k)-f_\star)\le\frac{16DG}{\sqrt{n+1}}+\frac{8DG^2}{(n+1)\|g_0\|}$ [821]; Jensen on the weighted average [823-829] ("$f(\hat x_n)-f_\star\le\frac{12DG}{\sqrt{n+1}}+\frac{8DG^2}{(n+1)\|g_0\|}$" as printed, see 9a-1). Remark [164]: for any fixed $n$ a function can be constructed with dependence on $d_0$.

**Lemma `lem:mindk`** [839-846]. For $d_0\le\dots\le d_{N+1}$ (nondecreasing) with $N+1\ge2\log_2(d_{N+1}/d_0)$:
$$\min_{n\le N}\frac{d_{n+1}}{\sum_{k=0}^nd_k}\le4\frac{\log_{2+}(d_{N+1}/d_0)}{N+1}.$$
Proof idea [848-919]: induction on $r=\lceil\log_{2+}(d_{N+1}/d_0)\rceil$; base case $r\le2$; $n'=\lceil N+1-\frac{N+1}{\log_{2+}(d_{N+1}/d_0)}\rceil$; if $d_{n'}\ge\frac12d_{N+1}$ then $\sum_{k\le N}d_k\ge\frac{(N+1)d_{N+1}}{4\log_{2+}(\cdot)}$, else the induction hypothesis applies to $d_0,\dots,d_{n'}$ (checked $n'\ge2\log_2(d_{n'}/d_0)$).

**Theorem 2** (non-asymptotic, `thm:main_nonasymp`) [165-180], restated [922-934]. Algorithm 1 run for $n\ge2\log_2(D/d_0)$ iterations with the step (eq `eq:g-lr`); return $\hat x_t=\frac1{\sum_{k=0}^td_k}\sum_{k=0}^td_kx_k$ with $t=\arg\min_{k\le n}\frac{d_{k+1}}{\sum_{i=0}^kd_i}$. Then
$$f(\hat x_t)-f_\star\le16\frac{\log_{2+}(d_{n+1}/d_0)}{n+1}D\sqrt{\sum_{k=0}^t\|g_k\|^2}\le16\frac{DG\log_{2+}(D/d_0)}{\sqrt{n+1}}.$$
Proof [935-953]: Lemma `lem:putting-together` and (eq `eq:streeter_mchmahan1`) give $\frac1{\sum d_k}\sum d_k(f(x_k)-f_\star)\le\frac{4Dd_{n+1}}{\sum_{k\le n}d_k}\sqrt{\sum_{k\le n}\|g_k\|^2}$; Lemma `lem:mindk` bounds $\frac{d_{t+1}}{\sum_{k\le t}d_k}\le4\frac{\log_{2+}}{n+1}$. Remarks [181-185, 954-964]: the worst case is when $d_k$ grows exponentially but slowly, reaching $D$ at the last step (so the construction needs to know the stopping time $n$); without the $G$ in the step, for the same $\hat x_t$: $f(\hat x_t)-f_\star\le\frac{16DG\log_{2+}(D/d_0)}{\sqrt{n+1}}+\frac{8DG^2\log_{2+}(D/d_0)}{(n+1)\|g_0\|}$ [183, 962]; this "also depends on the initial gradient norm $\|g_0\|$". Comment [164]: "worse only by a factor of $\log_2(1+D/d_0)$".

**Theorem 3** (GD variant asymptotic, `thm:gd-asym`) [195-201, 1033-1061]. Algorithm 2, under the assumptions of Theorem 1: $f(\hat x_n)-f=\mathcal O\big(\frac{DG}{\sqrt{n+2}}\log(n+2)\big)$. Proof: $f(\hat x_n)-f\le\frac{4d_{n+1}D\log(n+2)}{\sum_k\lambda_k}$ and $\sum_k\lambda_k\ge\frac{\sqrt{n+2}}{4G}d_{n+1}$, giving $\le\frac{16DG}{\sqrt{n+2}}\log(n+2)$ [1059]. "This log factor arises whenever any-time step sizes are used on top of gradient descent when applied to unbounded domains" (Beck) [202].
Supporting results (appendix `Gradient Descent Variant` [968-1094]): `thm:gd-main-thm` [972]: $\sum_{k\le n}\lambda_k[f(x_k)-f_\star]\le\|s_{n+1}\|\|x_0-x_\star\|-\sum_k\lambda_k\langle g_k,s_k\rangle$; `lem:ip-decomp-gd` [976]: $-\sum_k\lambda_k\langle g_k,s_k\rangle=\frac12\sum_k\lambda_k^2\|g_k\|^2-\frac12\|s_{n+1}\|^2$; `lem:simp-s-bound-gd` [982]: $\|s_{n+1}\|\le2d_{n+1}+\frac{\sum_k\lambda_k^2\|g_k\|^2}{2d_{n+1}}$; `lem:integral` [987] (Lemma 4.13 of Orabona): $\sum_{k=1}^na_k\phi(\sum_{i\le k}a_i)\le\int_{a_0}^{\sum_{k\le n}a_k}\phi$ for $\phi$ nonincreasing, $a_0\ge0$; `cor:err-corr` [993]: $\sum_{k\le n}\frac{\|g_k\|^2}{G^2+\sum_{i\le k}\|g_i\|^2}\le\log(n+2)$; `lem:gd-key` [1008]: $\sum_k\lambda_k[f(x_k)-f_\star]\le4d_{n+1}D\log(n+2)$.
**GD non-asymptotic theorem** (unlabeled) [1065-1094]. Algorithm 2 run for $n\ge2\log_2(D/d_0)$ iterations with $t=\arg\min_{k\le n}\frac{d_{k+1}}{\sum_{i\le k}d_i}$: $f(\hat x_t)-f\le\frac{12DG}{\sqrt{n+1}}\log(n+2)\log_{2+}(d_{n+1}/d_0)$ (see 9a-3).

**Theorem 4** (D-Adapted AdaGrad, `thm:thm-adagrad`) [236-244], restated [1235-1243]. For a convex $p$-dimensional function with $G_\infty=\max_x\|\nabla f(x)\|_\infty$, Algorithm 3 returns $\hat x_n$ with
$$f(\hat x_n)-f_\star=\mathcal O\Big(\frac{\|a_{n+1}\|_1D_\infty}{n+1}\Big)=\mathcal O\Big(\frac{pG_\infty D_\infty}{\sqrt{n+1}}\Big)$$
as $n\to\infty$, for $d_0\le D_\infty$. Explicit constant in the proof [1273-1281]: $f(\hat x_n)-f_\star\le\frac{16}{n+1}\|a_{n+1}\|_1D_\infty\le\frac{16pG_\infty D_\infty}{\sqrt{n+1}}$ (using $\|a_{n+1}\|_1\le p\sqrt{n+1}G_\infty$ [1279]). Remark [245]: the same result up to higher-order terms without $G_\infty$ in the initialization of $a_0$. Supporting results: `lem:ip-expansion-mat` [1115-1121] ($A_{n+1}\succeq A_n$ for all $n$ gives $-\sum_k\lambda_k\langle g_k,A_k^{-1}s_k\rangle\le-\frac12\|s_{n+1}\|^2_{A_{n+1}^{-1}}+\frac12\sum_k\lambda_k^2\|g_k\|^2_{A_k^{-1}}$); `prop:gradient-bound-coord` (from Duchi et al.) [1141-1148]; `lem:key-coord` [1150-1155]: $\sum_k\lambda_k(f(x_k)-f_\star)\le\|s_{n+1}\|_1D_\infty-\frac12\|s_{n+1}\|^2_{A_{n+1}^{-1}}+\frac12\sum_k\lambda_k^2\|g_k\|^2_{A_k^{-1}}$; `thm:d-bound-coord` [1172-1177]: $D_\infty\ge\hat d_{n+1}=\frac{\|s_{n+1}\|^2_{A_{n+1}^{-1}}-\sum_k\lambda_k^2\|g_k\|^2_{A_k^{-1}}}{2\|s_{n+1}\|_1}$; `lem:s_bound_coord` [1193-1198]: $\|s_{n+1}\|_1\le3d_{n+1}\|a_{n+1}\|_1$ (proof [1200-1233]: AM-GM per coordinate with $\alpha^2=2d_{n+1}^2a_{(n+1)i}$, $\beta^2=\frac{s_{(n+1)i}^2}{2a_{(n+1)i}}$).

**Theorem `thm:dasym`** (asymptotic value of $d_n$) [1687-1692]. If $\|x_n-x_\star\|\to0$ and step (eq `eq:g-lr`) is used, $\lim_{n\to\infty}d_n\ge\frac{D}{1+\sqrt3}$. Proof [1693-1738]: $D\le\|x_n-x_\star\|+\gamma_n\|s_n\|$; $2\alpha\beta\le\alpha^2+\beta^2$ with $\alpha^2=\theta\frac{d_{n+1}^2}{\gamma_{n+1}}$, $\beta^2=\frac{\gamma_{n+1}}\theta\|s_{n+1}\|^2$ gives $2(1-\frac1\theta)d_{n+1}\|s_{n+1}\|\le(\theta+\frac2\theta)\frac{d_{n+1}^2}{\gamma_{n+1}}$; minimizing $\frac{\theta^2+2}{2(\theta-1)}$ gives $\theta_\star=1+\sqrt3$ and $\gamma_{n+1}\|s_{n+1}\|\le(1+\sqrt3)d_{n+1}$ [1727]. Discussion [278]: "The value of $d_k$ typically doesn't asymptotically approach $D$, as this is not guaranteed nor required by our theory"; $\hat d_k$ "will often start to decrease, and even go negative, once $d_k$ is large enough. Negative values of $\hat d_k$ were seen in most of the experiments".

**Option II is larger** [281-285]: $\sum_{k=0}^n\gamma_kd_k\langle g_k,s_k\rangle\ge\frac{\gamma_{n+1}}2\|s_{n+1}\|^2-\sum_{k=0}^n\frac{\gamma_k}2d_k^2\|g_k\|^2$, i.e. the numerator of Option II is $\ge$ that of Option I. "We found the two options worked equally well in practice" [286]. Appendix `A tighter lower bound on D` [1740-1760].

**Lemma `lem:ema-1`** (Adam derivation) [1764-1778]. For $c>0$, $u_{k+1}=u_k+c^{-k}g_k$ and $\hat u_{k+1}=c\hat u_k+(1-c)g_k$: $\hat u_{k+1}=c^k(1-c)u_{k+1}$ (assuming $\hat u_0=(1-c)u_0$).

**Adam derivation** (appendix `sec:adam-derivation`) [1762-1853]. Goal: derive the EMA updates of Algorithm 5 from the weighted updates $\lambda_k=\sqrt{\beta_2^{-k}}$, $s_{k+1}=s_k+\lambda_kg_k$, $v_{k+1}=v_k+\lambda_k^2g_k^2$, $\gamma_{k+1}=\frac1{\sqrt{(1-\beta_2)v_{k+1}}}$, $r_{k+1}=r_k+\gamma_{k+1}\lambda_k\langle g_k,s_k\rangle$, $\hat d_{n+1}=\frac{\sum_k\gamma_k\lambda_k\langle g_k,s_k\rangle}{\|s_{n+1}\|_1}=\frac{r_{k+1}}{\|s_{n+1}\|_1}$ [1782-1800] (with the "non-DA step" $x_{k+1}=x_k-\lambda_kg_k$ [1804]). Steps: $\hat v_{k+1}=\beta_2^k(1-\beta_2)v_{k+1}$ [1809]; $\gamma_{k+1}=\sqrt{\beta_2^k}/\sqrt{\hat v_{k+1}}$ [1813]; $x_{k+1}=x_k-\frac1{\sqrt{\hat v_{k+1}}}g_k$ [1817]; $\hat s_{k+1}=\beta_2^{k/2}(1-\sqrt{\beta_2})s_{k+1}$ with $\hat s_{k+1}=\sqrt{\beta_2}\hat s_k+(1-\sqrt{\beta_2})g_k$ [1821-1825]; $r'_{k+1}=(1-\sqrt{\beta_2})r_{k+1}$ [1838]; $\hat r_{k+1}=\sqrt{\beta_2}\hat r_k+(1-\sqrt{\beta_2})\frac1{\sqrt{\hat v_{k+1}}}\langle g_k,\hat s_k\rangle$ [1841]; result $\hat d_{n+1}=\dfrac{\hat r_{k+1}}{(1-\sqrt{\beta_2})\|\hat s_{n+1}\|_1}$ [1852]. "We introduce the Adam denominator through gamma, in the style of DA method, rather than the step size as implemented in Algorithm 5. This is the only way currently supported by our theory" [1802]; momentum is not considered ($\beta_1=0$ "is enough") [1780].

## 6. Derivation logic / heuristics

1. [62-73] Optimal fixed step $\gamma_k=\frac D{G\sqrt n}$ gives $O(DG/\sqrt n)$; $G$-adaptivity via AdaGrad-norm $\gamma_k=\frac D{\sqrt{\sum_{i\le k}\|g_i\|^2}}$ with projection to the $D$-ball; $D$ unknown $\Rightarrow$ grid search with loose $d_0,d_{\max}$.
2. [82-87] Instead maintain and update a lower bound on $D$; using it is "provably sufficient to achieve the optimal rate of convergence asymptotically".
3. [125-153] Construct the lower bound from a weighted sum of function values: two changes to the classical bound: an extra negative term $-\frac12\gamma_{n+1}\|s_{n+1}\|^2$ and replacing $D^2$ by $D\|s_{n+1}\|$ ("following the idea of Carmon & Hinder"). Positivity of $\sum d_k(f(x_k)-f_\star)$ yields $D\ge\hat d_{n+1}$; take the running max $d_{k+1}=\max(d_k,\hat d_{k+1})$.
4. [190-194] The same bound applies to GD and DA; DA is used for the main algorithm because the GD version has an extra log factor in the asymptotic rate.
5. [287-289] The hyper-gradient interpretation: classical hyper-gradient methods increase or decrease the learning rate with a hyper-learning rate; here the hyper-gradient quantity supplies a magnitude estimate, which is "important... when a learning rate schedule is being used, as we can anneal the learning rate down over time, without the hyper-gradient responding by pushing the learning rate back up", and useful during warmup.
6. [448-449, 1780-1802] Adam: derive exponential weights $\lambda_k=\beta_2^{-k/2}$ from the EMA form of the Adam denominator; the step uses Adam's denominator as the AdaGrad matrix.
7. Comparison with related work [300-364]: Polyak step [303-310] (trades $D$ for $f_\star$; optimal rate; unstable with estimates; restarting scheme within a log factor); exact line search [312-324] (gives optimal rate; relaxing to approximate search is nontrivial); bisection [326-336] ($\log\log(d_{\max}/d_0)$, replaceable by $D$); DoG [338-343] (estimates $D$ by $\bar r_k=\max_{i\le k}\|x_i-x_0\|$; "not necessarily bounded", a convex counter-example with $\bar r_k\to\infty$; dampened step gives stochastic guarantees with extra log factors; "concurrent... appearing on arXiv approximately 2 months after the workshop presentation"); coin betting [345-360] ($\mathrm{Regret}_n=\mathcal O(DG\sqrt{(n+1)\log(1+D)})$, rate $\mathcal O\big(\frac{DG\sqrt{\log(1+D)}}{\sqrt{n+1}}\big)$; a dependence $\sqrt{\log(1+D/d_0)}$ "better by a sqrt-factor than our non-asymptotic result"; asymptotic rates "not currently known"); reward doubling [362-363].

## 7. Empirical claims

Setup [454]: D-Adapted Adam and SGD vs hand-tuned baselines on the standard learning-rate schedule with the base learning rate set by D-Adaptation; mean of several seeds, error bars 2 standard errors; hyper-parameters in section 4 above.

- **Convex** [456-462, Fig. `fig:logistic-regression` [460]]: 12 LIBSVM logistic regressions, 100 epochs, stage-wise schedule with tenfold decreases at 60, 80, 95, no weight decay, batch size 16; Adam LR chosen by grid search for the highest final accuracy. "D-Adaptation matches or exceeds the performance of the grid-search based learning rate on all 12 problems, to within 0.5% accuracy."
- **Image classification** [464-471, Fig. `fig:image-classification` [470]]: CIFAR10 (Wide ResNet), CIFAR100 (DenseNet), ImageNet (ResNet); "D-Adaptation matches or exceeds the baseline learning rates on each problem".
- **IWSLT14 LSTM** [480]: inverse-square-root schedule for baseline and D-Adaptation; "comparable performance without any need to tune the learning rate".
- **RoBERTa** (110M, BookWiki) [483]: "matches the baseline in test-set perplexity". **GPT** [486]: "comparable to the baseline with only a negligible perplexity difference".
- **COCO** (Faster-RCNN, pretrained ResNeXt-101-32x8d backbone) [489]: initial D-Adaptation overfit; weight decay raised from 0.0001 to 0.00015 improved baseline 42.67 to 42.99 and D-adapted 41.92 to 43.07, matching the published 43.
- **ViT** (`vit_tiny_patch16_224`) [500-502]: "an example of a situation where D-Adaptation under-performs the baseline learning rate"; the problem "appears to be highly sensitive to the initial learning rate".
- **fastMRI** [505]: "We again match the highly tuned baseline learning rate with D-Adaptation". **DLRM** [512]: "closely matches the performance of the tuned baseline learning rate".
- **Sensitivity to $d_0$** [514-515, Fig. `fig:d0` [595]]: 12 convex problems with $d_0$ from $10^{-16}$ to $10^{-2}$; "no dependence on the initial value of $d_0$"; "we do not consider $d_0$ a hyper-parameter" (10 seeds, 2 standard errors).
- **Observed learning rates** [518-541] (table in section 4): "The adapted values show remarkable similarity to the hand-tuned values"; hand-tuned values are from the paper or public code, "unclear to what granularity they were tuned"; D-Adaptation "has a tendency to choose values at the higher end of the range" where many learning rates give equal final test results (CIFAR10: LR 2.0 gives equal accuracy to the baseline 1.0).
- **COCOB comparison** [543-578], Table `table:cocob` [550-578] (test metric, mean ± standard error):

| Problem | Baseline test metric | COCOB test metric |
|---|---|---|
| CIFAR-10 | **95.59** ± 0.03 | 89.13 ± 0.16 |
| CIFAR-100 | **76.41** ± 0.14 | 63.84 ± 0.26 |
| ImageNet RN50 | **76.09** ± 0.06 | 61.58 ± 0.52 |
| DLRM | **0.7906** + 0.00007 | OOM |
| IWSLT14 | **4.31** ± 0.003 | 4.66 ± 0.067 |
| RoBERTA | **3.97** ± 0.01 | Diverged |
| GPT | **19.49** ± 0.012 | 25.57 ± 0.269 |
| ViT | **74.24** ± 0.11 | Diverged |
| MRI | **0.9103** ± 0.00032 | 0.9098 ± 0.00064 |

  Text: COCOB "is not able to match the baseline performance on any of our test problems"; D-Adaptation performs comparably or better than the baseline "on every problem except the ViT task" [544]; COCOB does not allow explicit schedules (warmup in baselines) [547].
- Abstract claim [45]: "automatically matches hand-tuned learning rates across more than a dozen diverse machine learning problems, including large-scale vision and language problems".

## 8. Reference code pointers

- Official implementation: https://github.com/facebookresearch/dadaptation [47 footnote]. Not in `references/papers/`; implementation options are not in the paper.
- Experiment codebases named: FairSeq (IWSLT14, RoBERTa, GPT), Detectron2 (COCO), pytorch-image-models (ViT), fastMRI (facebookresearch/fastMRI), DLRM (facebookresearch/dlrm) [1413-1646].
- Pseudocode: Algorithms 1-5 (section 2).

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. VERIFIED (arithmetic inconsistency). The proof of Theorem 1 arrives at $\frac1{\sum d_k}\sum d_k(f(x_k)-f_\star)\le\frac{16DG}{\sqrt{n+1}}+\frac{8DG^2}{(n+1)\|g_0\|}$ [821] ($8+2\cdot4=16$ from [817]), then states after Jensen "$f(\hat x_n)-f_\star\le\frac{12DG}{\sqrt{n+1}}+\cdots$" [829]. Jensen does not reduce the constant; the correct constant is 16 (the printed 12 is a smaller, unproved constant).
2. VERIFIED (wrong cross-reference). "For the SGD variant (Algorithm `alg:mainalg`)" [439]: `alg:mainalg` is the dual-averaging Algorithm 1; the SGD variant is `alg:dlb-sgd` (Algorithm 4), which carries the factor 2. Similarly "Algorithm `alg:dadapt-adagrad` is presented with two options for estimating $\hat d_k$" [281]: the two options are in Algorithm 1 (`alg:mainalg`); Algorithm 3 has a single $\hat d$.
3. SUSPECTED (constant in the GD non-asymptotic theorem). The proof [1085-1087] uses $\sum_{k\le t}d_k\ge\frac{(n+1)d_{n+1}}{2\log_{2+}(d_{n+1}/d_0)}$; Lemma `lem:mindk` as stated [843] gives $\frac{d_{t+1}}{\sum_{k\le t}d_k}\le4\frac{\log_{2+}(d_{n+1}/d_0)}{n+1}$ (factor 4, and $d_{t+1}$ rather than $d_{n+1}$; the "2" appears only in the intermediate case $d_{n'}\ge\frac12d_{N+1}$ [875]). With the lemma's constant the same chain gives $\frac{16DG}{n+1}\sqrt{t+2}\log(n+2)\log_{2+}(\cdot)$ (my computation), so the printed 8 and the final 12 [1091-1092] are not supported ($8\sqrt{n+2}/(n+1)\le12/\sqrt{n+1}$ is fine; $16\sqrt{n+2}/(n+1)$ is not).
4. VERIFIED (index error in the coordinate lemma). Proof of Lemma `lem:key-coord`: the display sums $\sum_{k=1}^n$ [1160-1164] while the left side is $\sum_{k=0}^n\lambda_k(f(x_k)-f_\star)$ and the lemma [1153] is for $k=0..n$; the first inequality as printed has $\sum_{k=0}^n\lambda_k(f(x_k)-f_\star)\le\sum_{k=1}^n\lambda_k\langle g_k,x_k-x_\star\rangle$, which omits the $k=0$ term $\lambda_0\langle g_0,x_0-x_\star\rangle\ge\lambda_0(f(x_0)-f_\star)\ge0$ from the right side; it should be $\sum_{k=0}^n$ as in the main proof [656].
5. VERIFIED (Adam derivation uses a different step than it states). The derivation says "we will still use the non-DA step $x_{k+1}=x_k-\lambda_kg_k$" [1804] but then writes $x_{k+1}=x_k-\frac{\sqrt{\beta_2^k}}{\sqrt{\hat v_{k+1}}}\frac1{\sqrt{\beta_2^k}}g_k$ [1817], i.e. $x_{k+1}=x_k-\gamma_{k+1}\lambda_kg_k$ (the Adam step) rather than $x_k-\lambda_kg_k$.
6. SUSPECTED (index slip, constant factor) in the Adam derivation [1830]: from $\hat s_{k+1}=\beta_2^{k/2}(1-\sqrt{\beta_2})s_{k+1}$ [1821], $s_k=\hat s_k/\big(\beta_2^{(k-1)/2}(1-\sqrt{\beta_2})\big)$, but [1830] uses $\frac1{\sqrt{\beta_2^k}(1-\sqrt{\beta_2})}$; an extra factor $\sqrt{\beta_2}$ (a constant, $\approx1.0005$ for $\beta_2=0.999$). The final form [1852] is self-consistent with the printed intermediate steps.
7. SUSPECTED (proposition applied outside its stated form). Prop `prop:gradient-bound` [729-739] has $G^2$ in the denominator, but at [794-795] it is applied to $\sum_{k\ge r}\gamma_k\|g_k\|^2$ with Algorithm 1's $\gamma_k=1/\sqrt{\sum_{i<k}\|g_i\|^2}$ (no $G^2$), and the sum is restricted to $k\ge r$ in the right-hand side ($2\sqrt{\sum_{k=r}^n\|g_k\|^2}$). Only constants are affected: for $k\ge r$, $\|g_k\|^2\le\sum_{i<k}\|g_i\|^2$ gives $\sum_{i<k}\ge\frac12\sum_{i\le k}$, costing at most a factor $\sqrt2$ (my computation).
8. VERIFIED (typo/notation). Theorem 4's restatement says "$D=\|x_0-x_\star\|_\infty$" [1242] (it is $D_\infty$); Lemma `lem:key-coord`/Prop `prop:gradient-bound-coord` use $G$ for $G_\infty$ [1145]; Algorithm 3 writes a stochastic subgradient $\partial f(x_k,\xi_k)$ [256] although the theory is deterministic; Theorem `thm:gd-asym` writes "$f(\hat x_n)-f$" without the subscript $\star$ [198].
9. SUSPECTED (loose statement). "We prove a non-asymptotic bound that is worse only by a factor of $\log_2(1+D/d_0)$" [164] while the theorem's factor is $\log_{2+}(d_{n+1}/d_0)=\max(1,\log_2(d_{n+1}/d_0))$ [175-178]. Not a contradiction: for $D\ge d_0$, $\log_2(1+D/d_0)\ge\log_{2+}(D/d_0)$, so [164] is looser but consistent.

### 9b. Discrepancies between this paper and our files

Compared: `docs/research/prodigy.md` (names D-Adaptation), `docs/research/param_free_reliability.md`, `docs/research/scion_lmo.md`, `docs/research/schedule_free.md`, `CLAUDE.md`. `tests/references.py` has no D-Adaptation rules (grep).

1. `docs/research/prodigy.md:7`: cites D-Adaptation as ICML 2023; the TeX here is the OPT 2022 workshop-format text (arXiv v5).
2. `docs/research/prodigy.md:11-17, 171`: "D-Adaptation keeps a provable running lower bound $d_k\le D$", "pays a factor ... $\log(D/d_0)$" (the "$D^2/d_0^2$" factor at `prodigy.md:13` is Prodigy's description, [Prodigy 97], not in this TeX), "bounding $d_{t+1}/\sqrt{\sum d_k^2}$ instead of $d_{t+1}/\sum d_k$": match [82-84, 177, 843].
3. `docs/research/prodigy.md:181-182` ("D-Adaptation ... exponentially bounded (d_{n+1} <= Σ d_k ⇒ doubling)"): this paper does not prove it; it is Prodigy's Theorem 3/9 [Prodigy 978-1036], which uses the identity $d_{n+1}\le\frac1G\|\sum d_kg_k\|$ and the unproved "Recall that" step (see `docs/papers/prodigy.md` 9a-8).
4. `docs/research/prodigy.md:253` (ViT: "D-Adapt 72.35%") and `:250-252` baselines: the baseline numbers 4.31, 3.97, 19.49, 0.7906, 0.9103 are in `table:cocob` [557-573]; D-Adapted results are not given numerically in this TeX (figures only) except learning rates (`table:lrs`) and the ViT remark [502]. The 72.35% is not in this paper's TeX.
5. `docs/research/scion_lmo.md:212`: "Prodigy/D-adaptation estimate distance-to-solution in the layer's own norm". In this paper $D$ is a single global scalar for the whole parameter vector, in $\ell_2$ (Algorithms 1-2) or $\ell_\infty$ (Algorithm 3, the Adam variant uses $\|s\|_1$ over all parameters) [64, 242, 428]; no per-layer norm.
6. `CLAUDE.md:25`: hypothesis that Prodigy/D-Adaptation "fail on deep nets because they estimate one global scale". This paper reports D-Adaptation matching or exceeding the tuned baselines on every deep-learning problem except ViT [462-505, 544] and gives no analysis of per-tensor scale; the failure evidence (ViT from scratch, LoRA) in our notes is from a third paper (`param_free_reliability.md`). Also this paper does not claim a width/depth behavior of $d_k$.
7. `docs/research/param_free_reliability.md:126, 132-147`: D-Adapt Adam reliability/failure numbers are from Pang et al., not this paper; for comparison, this paper's observed D-Adapted LRs relative to the baseline are 7.3x for ViT [531], 2.5x for fastMRI [532], 2.1x for CIFAR10 [524], 0.39x for IWSLT [527] and within 1.3x on the other six problems; the paper says D-Adaptation "has a tendency to choose values at the higher end of the range" when many learning rates work equally well [541].
8. `docs/research/schedule_free.md:98-100` ("Proof reuses D-Adaptation identities: $\sum\gamma\langle g_t,z_t-z_1\rangle=\frac12\sum\gamma^2\|g_t\|^2-\frac12\|s_{T+1}\|^2$"): the corresponding identity here is `lem:ip-expansion` [620-627]: $-\gamma\sum\langle g_k,s_k\rangle=-\frac\gamma2\|s_{n+1}\|^2+\frac\gamma2\sum\|g_k\|^2$ with $x_k-x_0=-\gamma s_k$; the two have the same form; whether they agree exactly depends on how the Schedule-Free note scales $s$, which cannot be checked from this paper.
