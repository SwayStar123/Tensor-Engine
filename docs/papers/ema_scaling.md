# How to Scale Your EMA
arXiv 2307.13813v3 · Dan Busbridge, Jason Ramapuram, Pierre Ablin, Tatiana Likhomanenko, Eeshan Gunesh Dhekane, Xavier Suau, Russ Webb (Apple; NeurIPS 2023 style, `main.tex:9`) · source: references/papers/ema_scaling/main.tex, which `\include`s `body.tex` and `body/05_appendix.tex` (the TeX files under `body/`)

Anchor convention: `[x:N]` = line N of the file x stands for: `intro` `body/03_01_introduction.tex`, `rule` `body/03_02_a_momentum_scaling_rule.tex`, `exp` `body/03_03_experiments.tex`, `toy`/`sup`/`semi`/`ssl` `body/03_03_experiments/{01_toy,03_supervised_polyakking,04_semi_supervised,05_self_supervised}.tex`, `concl` `body/03_10_conclusion.tex`, `lim` `body/05_001_limitations.tex`, `tool` `body/05_00_toolbox.tex`, `tab`/`prog` `body/05_00_toolbox_{hparam_table,progressive_scaling}.tex`, `sde` `body/05_01_ema_approximation_theorem.tex`, `mat` `body/05_02_matrix_calculations.tex`, `asym` `body/05_03_asymptotic.tex`, `polyak` `body/05_04_polyak_appendix.tex`, `speech` `body/05_05_speech_appendix.tex`, `sslapp`/`byol`/`dino` `body/05_06_ssl_{appendix,byol_additional,dino}.tex`, `num` `body/05_07_numerics.tex`.

Fitted vs derived, at a glance:

| item | status |
|---|---|
| EMA rule $\hat\rho=\rho^\kappa$ | heuristic (constant gradient), then SDE limit: proof for SGD + EMA (hypotheses too weak, 9a.1) |
| SGD $\hat\eta=\kappa\eta$; Adam/RMSProp $\sqrt\kappa$, $1-\hat\beta=\kappa(1-\beta)$, $\hat\epsilon=\epsilon/\sqrt\kappa$ | cited (Goyal et al.; Malladi et al.), not proved here |
| Adaptive-optimizer + EMA SDEs | informal (high-noise approximation), no closeness proof [sde:112, sde:146] |
| weight-decay rule | derived from decay-only iteration; the boxed definition contradicts it (9a.2) |
| progressive scaling; postponed pseudo-labelling | empirical heuristics |

## 1. Scope and setting

- A **model EMA** $\zeta$ follows a target model $\theta$; it may enter the loss (pseudo-labelling, BYOL, DINO) or only inference (Polyak-Ruppert) [intro:41-46, rule:140-141].
- Axis: batch size, $\hat B=\kappa B$, at fixed data (steps $N/\kappa$, epochs fixed) [tool:18, tool:33-34]. No width, depth or data-budget rule.
- Sequence data: batch means total sequence length [tab:15].

## 2. Notation and definitions

- **EMA update** (`def:emaUpdateDefinition`) [intro:20-28]: $\zeta_{t+1}=\rho\,\zeta_t+(1-\rho)\,\theta_t\equiv(1-\beta_\rho)\zeta_t+\beta_\rho\theta_t$; $\rho$ is the momentum, close to one [rule:58].
- **SGD** (`def:sgd`) [rule:11-21]: $\theta_{t+1}=\theta_t-\eta\,\frac1B\sum_{x\in\mathbb B}\nabla\mathcal L(x;\theta_t)$ (batch **mean**).
- **RMSProp with EMA** [sde:86-91]: $v_{k+1}=\gamma v_k+(1-\gamma)g_k^2$, $\theta_{k+1}=\theta_k-\eta(\sqrt{v_k}+\varepsilon)^{-1}g_k$ ($\varepsilon$ outside the root).
- **Adam with EMA** [sde:122-131]: $m,v$ EMAs with $\beta_1,\beta_2$, bias-corrected; $\theta_{k+1}=\theta_k-\eta(\sqrt{\tilde v_k}+\varepsilon)^{-1}\tilde m_{k+1}$ ($\tilde v_k$, not $\tilde v_{k+1}$, as in Malladi et al.).
- **BYOL / DINO** update the teacher from $\theta_{t+1}$, not $\theta_t$; the difference is $\mathcal O(\eta\beta_\rho)$ [sslapp:63-64, dino:21-23].
- Weight decay is written as $\theta\leftarrow\theta-\eta\lambda\theta$ (lr-multiplied) [tool:86-90]; the form $\theta\leftarrow(1-\lambda)\theta$ is treated separately [tool:118-119].
- NGOS: $g=\nabla_\theta f(\theta,\zeta)+\sigma\epsilon$, $\epsilon$ zero-mean with covariance $\Sigma(\theta,\zeta)$ independent of $\sigma$ [sde:16-21].

## 3. Assumptions

- **Heuristic:** gradients constant over $\kappa$ consecutive steps, $\nabla\mathcal L(x;\theta_{t+j},\zeta_{t+j})\approx g$ [rule:34-35, rule:60], the assumption of Goyal et al. [rule:48-51].
- **SDE theorem:** $f$ continuously differentiable, $f\in G^3$, $\Sigma^{1/2}\in G^2$ ($G^\alpha$: derivatives up to order $\alpha$ of at most polynomial growth) [sde:6-11, sde:36]; $\beta_0=(1-\rho)/\eta$ and $\sigma_0=\sigma\sqrt\eta$ held fixed as $\eta\to0$ [sde:29].
- **Scaling premise:** batch $\times\kappa$ gives $\hat\sigma=\sigma/\sqrt\kappa$ [sde:114, sde:146].
- **Optimizer rule holds:** the EMA rule presumes the optimizer's own rule preserves the trajectory; SDE validity of SGD breaks at large $\kappa$, and Adam's SDE needs large noise [lim:8-13].

## 4. Rules (axis: batch $\kappa=\hat B/B$, data and continuous time fixed)

| quantity | rule | anchor | source |
|---|---|---|---|
| model-EMA momentum | $\hat\rho=\rho^\kappa$ (linear form $1-\hat\rho=\kappa(1-\rho)$ agrees to first order) | `def:ema-sr` [intro:54-59], [rule:149-150], [sde:118] | derived here |
| SGD lr | $\hat\eta=\kappa\eta$ | [rule:40-44] | cited |
| RMSProp | $\hat\eta=\sqrt\kappa\eta$, $\hat\beta=1-\kappa(1-\beta)$, $\hat\epsilon=\epsilon/\sqrt\kappa$ | [tool:50-57] | cited (Malladi) |
| Adam (also used for AdamW) | $\hat\eta=\sqrt\kappa\eta$, $\hat\beta_{1,2}=1-\kappa(1-\beta_{1,2})$, $\hat\epsilon=\epsilon/\sqrt\kappa$ | [tool:59-68], [sslapp:134-137] | cited (Malladi; derived at zero weight decay) |
| weight decay, lr-multiplied | matching $1-\hat\eta\hat\lambda=(1-\eta\lambda)^\kappa$ gives $\hat\lambda\approx(\eta/\hat\eta)\,\kappa\lambda$ [tool:93-104]; boxed as $\hat\lambda=(\kappa\hat\eta/\eta)\lambda$ [tool:109] (9a.2); prose: unchanged under linear lr, $\sqrt\kappa$ under square-root lr [tool:115-116] | [tool:83-116] | derived heuristically |
| weight decay $\theta\leftarrow(1-\lambda)\theta$ | $\hat\lambda=1-(1-\lambda)^\kappa\approx\kappa\lambda$ | [tool:118-119] | derived |
| steps, warm-up, step-counted conditions | $\hat N=N/\kappa$ | [tool:33-34], [speech:100] | convention |
| SDE time per step | SGD $T=\hat\eta\hat N$; RMSProp, Adam $T=\hat\eta^2\hat N$ | [tool:18] | cited |

- Tables of $\hat\eta$ and $\hat\rho$ over $\hat B=32\ldots65536$: [tab:14-69].
- **Progressive scaling** (`def:progressive-scaling`): raise $B$ during training, all hyperparameters following their rules at the current $\kappa$ [ssl:62-67, prog:7-28].
- Composite statement: apply the EMA rule in addition to optimizer rules [concl:9-13]; batch-norm running statistics are momenta too, the effect is small and $\rho_{\rm BN}$ is kept fixed [polyak:250-251].

## 5. Theorems

- **Iterations of SGD + EMA** (`thm:app:sgd-ema-iterations`, proof [mat:51-145]; assumes constant $g$): $\theta_{t+\kappa}=\theta_t-\eta\kappa g$, $\zeta_{t+\kappa}=\rho^\kappa\zeta_t+(1-\rho^\kappa)\theta_t+\delta g$ with $\delta=-\eta\big(\kappa-\frac{1-\rho^\kappa}{1-\rho}\big)=\mathcal O(\eta\beta_\rho)$ at fixed $\kappa$ [mat:8-48, mat:136-145].
- **SDE for SGD + EMA** (`thm:app:sde`; upper bound, weak order 1, in expectation): $d\Theta=-\nabla f(\Theta,Z)dt+\sigma_0\Sigma^{1/2}dW$, $dZ=\beta_0(\Theta-Z)dt$; $\max_{k\le\lfloor T/\eta\rfloor}|\mathbb Eg(X_{\eta k})-\mathbb Eg(x_k)|\le c\eta$ for $g\in G^2$ [sde:22-40]. Proof: one-step moments match, then Li et al. [sde:41-56].
- **Validity of the EMA rule** (`cor:validity-scaling-rule`): with the SGD and EMA rules, the $\kappa B$ run at index $\lfloor k/\kappa\rfloor$ and the $B$ run at $k$ satisfy the same bound $d\eta$ (triangle inequality through the common SDE) [rule:183-192, sde:59-78].
- **Adaptive methods** (informal): in the high-noise regime ($g^2\approx\sigma^2\mathrm{diag}\Sigma$) with $\gamma_0=(1-\gamma)/\eta^2$, $c_i=(1-\beta_i)/\eta^2$, $\beta_0=(1-\rho)/\eta^2$, $\sigma_0=\sigma\eta$, $\varepsilon_0=\varepsilon\eta$ held fixed, the iterations discretise an SDE with $dZ=\beta_0(\Theta-Z)dt$; hence $\hat\eta=\sqrt\kappa\eta$ and $1-\hat\rho=\kappa(1-\rho)$, "the exact same" momentum rule as SGD [sde:93-119, sde:133-151].

## 6. Derivation logic

1. $\kappa$ SGD steps at constant $g$ equal one step with $\kappa\eta$; the EMA recursion composed $\kappa$ times has weight $\rho^\kappa$, plus an $\mathcal O(\eta\beta_\rho)$ drift term [rule:62-99].
2. For other optimizers: the $\eta\beta_\rho$ zeroth order is optimizer-independent once the optimizer rule identifies $\theta$ [rule:103-108].
3. Linearising $\hat\rho=\rho^\kappa$ gives $1-\rho\propto\eta$, which makes $\beta_0$ the SDE's constant [rule:144-151].

**Polyak-Ruppert stationary sketch** (not used by the rule): for stationary iid $\theta$, $\mathbb E\zeta^*=\mathbb E\theta^*$ and $\mathrm{Var}\,\zeta^*=\frac{1-\rho}{1+\rho}\mathrm{Var}\,\theta^*$ in the limit [asym:126-210] (the finite-time formula is wrong, 9a.6).

## 7. Empirical claims (all measured; $\rho_B$ and base lrs found by tuning)

- **Noisy parabola** $\mathcal L=\frac a2\theta^2$, $a=1$, $b=0.5$, $c=0$, $\eta_B=\beta_B=10^{-4}$, $10^4$ steps [toy:13-27]: the rule tracks the empirically optimal $\rho^*$ up to $\kappa=256$, where the target model's own error rises (SGD rule breaking); $D=100$ shows the same [toy:78-87].
- **ResNetv2-50, ImageNet, Polyak**, SGD (momentum 0.9 unscaled), lr 0.4 at $B=1024$, linear rule, $\rho_B=0.9999$, weight decay $10^{-4}$ unscaled [polyak:187-208]: the rule recovers the baseline EMA accuracy; an EMA gap opens from $\kappa=4$, where non-EMA accuracy also stops matching (attributed to batch norm) [sup:9-29, polyak:224-225]. 3 runs.
- **ASR transformer, LibriSpeech**, Adam rule, $B=8\times290$s, $\beta=(0.995,0.999)$, $\eta=10^{-4}$, teacher $\rho_B=0.9999$ (PL) / $0.99995$ (sup) [speech:40-57]: Polyak trajectories match with the rule [sup:39-42], with a gap growing with $\kappa$ attributed to the Adam rule [sup:43-45]; pseudo-labelling needs the rule [semi:15-23]; PL matched to $\kappa=8$, to $\kappa=16$ with progressive scaling [speech:233-236, speech:250-259].
- **BYOL ResNet-18, CIFAR10**, SGD, $B=1024$, $\rho_B=0.992$: matches to batch 4096; gap at 8192, removed by progressive scaling after warm-up [ssl:57-70]; robust for $\rho_B$ down to $\approx0.946$ and over $\eta_B$, poor at $\eta_B=0.5$, $\kappa=4$ [byol:13-15, byol:70-71].
- **BYOL ViT-B/16, ImageNet**, AdamW (Adam rule, $\lambda=0.3$ unscaled), $\rho_B=0.99$, $B=4096$ [sslapp:149-169]: baseline loss tracked to 24576 only with rule + progressive scaling; fails at 32768 (1.6% drop with the rule vs 44.56% without) [ssl:75-80].
- **DINO ViT-B/16, CIFAR10**: rule + smooth progressive scaling match at 2048; gap at 4096 about 3× smaller than without the rule; a sharp transition collapses either way [dino:87-89, dino:133-134].
- **ResNet-50 BYOL with LARS** (no SDE theory): training trajectories differ, final probe matched at 32768 [byol:151-154].
- LAMB's square-root law "has been observed", not derived; LARS has no known law [lim:15-17].

## 8. Reference code pointers

None in the TeX.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, `thm:app:sde` is false under its hypotheses.** Take $f(\theta)=\theta^4/4$ ($f\in G^3$), $\Sigma=1$, $g(\theta)=\theta^2$, all allowed [sde:36]. The iteration is $\theta_{k+1}=\theta_k-\eta\theta_k^3+\sigma\eta\,\xi_k$ with $\sigma=\sigma_0/\sqrt\eta$. A single Gaussian draw puts $|\theta_1|\ge3/\sqrt\eta$ with probability $\ge e^{-C/\eta^2}$; later draws of the outward sign (probability $1/2$ each) then give $|\theta_{k+1}|\ge\eta|\theta_k|^3-|\theta_k|$, i.e. doubly exponential growth over the $T/\eta$ remaining steps. So $\mathbb E\theta_k^2\to\infty$ as $\eta\to0$ while the SDE's moments stay bounded. The claim is uniform in $\eta$ ("$c>0$ independent of $\eta$" [rule:175]). The hypotheses [sde:36] allow superlinear drift: no Lipschitz or linear-growth condition on $\nabla f$ is assumed; `cor:validity-scaling-rule` has the same hypotheses [rule:184]. The assumed smoothness is only [rule:168]; the missing premise is Lipschitz drift and diffusion, as in Li et al. (`docs/papers/adaptive_sde.md:108`).
2. **VERIFIED, weight-decay rule box.** [tool:99-103] derive $\hat\lambda\approx(\eta/\hat\eta)\kappa\lambda$; `def:wd-sr` states $(\kappa\hat\eta/\eta)\lambda$ [tool:109]. With $\hat\eta=\kappa\eta$ the box gives $\kappa^2\lambda$ against $\lambda$; with $\sqrt\kappa\eta$, $\kappa^{3/2}\lambda$ against $\sqrt\kappa\lambda$. The prose after it [tool:115-116] agrees with the derivation, not the box.
3. **VERIFIED, experiments vs "all known rules".** The baseline "applies all known relevant scaling rules except" the EMA rule [exp:9]. For AdamW ($\sqrt\kappa$ lr) the toolbox requires $\lambda\propto\sqrt\kappa$ [tool:115-116], i.e. $\eta\lambda\propto\kappa$ [tool:93-95]. ViT BYOL leaves $\lambda$ unscaled [sslapp:168] ($\eta\lambda\propto\sqrt\kappa$); ViT's unscaled $\lambda$ also misses the $(1-\lambda)$ form's $\kappa\lambda$. DINO scales $\lambda$ linearly [dino:73]: inconsistent only if the decay is lr-multiplied ($\eta\lambda\propto\kappa^{3/2}$). (SGD runs with "None" are consistent: linear lr already carries it.)
4. **VERIFIED, wrong limit** [sde:152]: "equivalent to $\hat\rho=\rho^\kappa$ in the limit $\rho\to0$" must be $\rho\to1$ (at $\rho=0$, $\kappa>1$: linear $1-\kappa<0$, exponential $0$).
5. **VERIFIED, RMSProp rewrite drops $\sigma_0$** [sde:101]: from $\sqrt{v}=\sigma\sqrt{u}=\sigma_0\sqrt u/\eta$, the update is $-(\sigma_0\sqrt{u}+\varepsilon_0)^{-1}(\eta^2\nabla f+\eta\sigma_0\epsilon)$, not $-(\sqrt u+\varepsilon_0)^{-1}(\eta^2\nabla f+\eta\epsilon)$; the SDE below [sde:107] has $\sigma_0$.
6. **VERIFIED, finite-time EMA variance** [asym:139-191]. It writes $\mathrm{Var}[\zeta_{t+1}-\rho^n\zeta_k]=(1+\rho^{2n})\mathrm{Var}\zeta^*$, assuming independence, but $\zeta_{t+1}$ contains $\rho^n\zeta_k$; with the covariance it is $(1-\rho^{2n})\mathrm{Var}\zeta^*$, giving $\mathrm{Var}\zeta^*=\frac{1-\rho}{1+\rho}\mathrm{Var}\theta^*$ exactly, not the extra factor $\frac{1-\rho^{2n}}{1+\rho^{2n}}$ (which vanishes at $n=0$). The limit is right. Independence of the $\theta_t$ is also an unstated premise.
7. **VERIFIED, FP32 formulas inverted** [num:9-13]. $\rho=1-\varepsilon$ corresponds to $\kappa=\log(1-\varepsilon)/\log\rho_B$ and $\rho=\varepsilon$ to $\log\varepsilon/\log\rho_B$; the printed ratios are different (the first is $\approx 1/4000$, not $1/32$K). The values $1/32$K and $4$K fit the correct ratios at $\rho_B=0.996$, but $4096\times4\text{K}\approx16$M, not 8M.
8. **VERIFIED, momentum-ablation list**: caption $\{0.9,0.95,0.97,0.9867,0.994\}$ [sslapp:242] vs text with $0.8$ and $0.999$ added [sslapp:249]. Also "480 instead of 300 epochs" [sslapp:228] against a recipe table that already says 480 [sslapp:160].
9. **SUSPECTED, toy noise is self-referential** [toy:19-20]: $g_k=a\theta_k+\epsilon_k$ with $\mathrm{Var}\,\epsilon_k=(b\,g_k^2+c)/\kappa$, where $g_k$ contains $\epsilon_k$; presumably $(a\theta_k)^2$.
10. NITs: the main corollary takes $\hat\rho=\rho^\kappa$ [rule:186] but the appendix proves it for the linear version [sde:62] (the $\beta_0$ gap is $\mathcal O(\eta)$, not argued); $\rho_{\rm BN}=0.9$ [polyak:246] becomes $\rho_{\rm BN}=0.1$ [polyak:251] (meaning $\beta$); the appendix's rescaled sets omit $\hat\epsilon$ [sde:116, sde:150] although fixed $\varepsilon_0$ needs it; [prog:19] loops `floor`$(E/\hat B)$ minibatches with $E$ the number of epochs (meant dataset size). [mat:139-143] the $\mathcal O(\eta\beta_\rho)$ error is $\approx-\eta\beta_\rho\kappa(\kappa-1)/2$ (ours), so its $\kappa$-dependence is hidden.

Checked and correct: the matrix products and induction for $\mathbf A^\kappa$ with $\delta$ [mat:65-135]; invariance of $(\sigma_0,\beta_0)$ under $\hat\eta=\kappa\eta$, $\hat\sigma=\sigma/\sqrt\kappa$, $1-\hat\rho=\kappa(1-\rho)$ (SGD) and of $(c_i,\gamma_0,\beta_0,\sigma_0,\varepsilon_0)$ under the Adam set [sde:96, sde:136]; the Adam SDE's $\sqrt{\gamma_2}/\gamma_1$ factors [sde:142]; the lr table and momentum table (recomputed; last-digit rounding errors in $0.999^{64}$, $0.999^{256}$, $0.99^{256}$) [tab:22-66]; $0.841^4\approx0.5$ [byol:15].

### 9b. Discrepancies between this paper and our files

**Agreements (checked)**

1. **Batch slice of the optimizer betas.** Adam's $\hat\eta=\sqrt\kappa\eta$, $1-\hat\beta=\kappa(1-\beta)$, $\hat\epsilon=\epsilon/\sqrt\kappa$, $\hat N=N/\kappa$ [tool:59-68] are the batch exponents of `COMPLETE_D_P_SCHEDULE` (`tests/references.py:312-319`), which `tests/test_batch_duration.py:352-361` asserts the engine reproduces (at the matched horizon, noise-dominated family; eps only along $D$ differs). See also `docs/papers/adaptive_sde.md:159-163`.
2. **Weight decay, derived form.** $\hat\lambda\approx(\eta/\hat\eta)\kappa\lambda$ [tool:99-103] gives $\sqrt\kappa$ for Adam, matching `weight_decay` batch $1/2$ (`tests/references.py:314`) and `CLAUDE.md:26` (decay keeps the size of the update). The boxed rule [tool:109] does not (9a.2); do not record it.
3. **SGD linear rule** $\hat\eta=\kappa\eta$ [rule:40-44] holds at a fixed momentum, the engine's fixed memory class; its default slow SGD memory gives lr $\propto B^2D^{-3/2}$, a differing assumption (`tests/references.py:305-308`, `docs/findings.md:120`).
4. **LAMB** "square-root law observed, not derived" [lim:15] is consistent with `docs/papers/lamb.md:135` (the rule named in prose; the engine reports `Undetermined`).

**Mismatches / gaps**

5. **No model EMA in the engine.** `grep -rniE "polyak|model[- ]ema|teacher" tensor_engine/` finds only the detached-branch docstring (`tensor_engine/primitives/stop_gradient.py:6-7`): no primitive, clock or coefficient for $\zeta$, so the engine emits nothing for a teacher momentum. The rule is outside its coefficients.
6. **Mapping onto beta clocks (our reading, not a derivation).** $\rho$ is a first-moment-style filter on the parameters whose memory is fixed in samples: $1-\rho\approx\kappa(1-\rho_B)\propto B$. That is the batch exponent of a slow clock, $1-\beta\propto B/D$, at fixed $D$ (`tensor_engine/calculus.py:411-426`, `MemoryClocks.default`), while a fixed-memory clock ($O(1)$) is the paper's "without rule" baseline. The paper has no $D$ axis: it does not say whether $1-\rho$ should scale as $B/D$ (memory a fixed fraction of the run, the slow class) or $B$ (fixed number of samples). To be decided by derivation, not from this paper. The engine's memory class is declared per optimizer state (`CLAUDE.md:27`), none exists for an averaged model, and `MemoryClocks` excludes a batch-only clock (`tensor_engine/calculus.py:414`). Extrapolating with $\beta_0$ fixed (ours) gives the slow class for Adam and $BD^{-1/2}$ for fixed-memory SGD. Engine run (compiled core), Adam slow schedule: lr $B^{1/2}D^{-1/2}$, $\epsilon$ $B^{-1/2}$, wd $B^{1/2}D^{-1/2}$, decoupled wd $BD^{-1}$, $1-\beta$ $BD^{-1}$.
7. **Linear vs exponential rendering.** The engine renders $1-\beta'=f(1-\beta)$ and refuses a result outside $[0,1)$ (`tensor_engine/torch_bridge.py:142-149`; `tensor_engine/assumptions.py:3201-3208`, "beta clock kept": $\beta^{f}$ not verified). The paper uses $\rho^\kappa$ for the model EMA [intro:57] but linear complements for $\beta_1,\beta_2$ [tool:63-64], so no conflict for optimizer betas. The engine's reason for the linear form (heavy ball's gain $1/(1-\beta)$ absorbed by lr) has no counterpart for a model EMA, which has no gain.
8. **Noise regime.** The adaptive derivation assumes high gradient noise [sde:93], the engine's noise-dominated family; the paper gives no rule outside it [lim:12] (cf. `docs/papers/adaptive_sde.md`, mismatch 5).

Resolution (independent derivation, 2026-12-24): Adam batch rules agree with slow-class Adam (lr $B^{1/2}$, $1-\beta$ $B$, $\epsilon$ $B^{-1/2}$, wd $B^{1/2}$, decoupled wd $B$); the boxed rule [tool:109] is a paper error (9a.2); SGD lr $\kappa$ agrees under the fixed class; the model EMA is out of scope (open if a teacher EMA is ever claimed); the SDE theorem is false as stated (9a.1), with no engine impact.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and comment lines omitted); `% [prefix:N]` is the source line number, not TeX.

`body/03_01_introduction.tex`:

```tex
\rho \,\rvzeta_t + (1-\rho)\,\rvtheta_t % [intro:25]
When computing the \gls{ema} update (\Cref{def:ema}) of a model undergoing stochastic optimization with batch size $\hat B=\kappa B$, % [intro:56]
use a momentum $\hat\rho=\rho^\kappa$ and scale other optimizers according to their own scaling rules. % [intro:57]
```

`body/03_02_a_momentum_scaling_rule.tex`:

```tex
When running \gls{sgd} (\Cref{def:sgd}) with batch size $\hat B=\kappa B$, % [rule:41]
use a learning rate $\hat\eta=\kappa\eta$ \citep{DBLP:journals/corr/Krizhevsky14,DBLP:journals/corr/GoyalDGNWKTJH17}. % [rule:42]
gives % [rule:149]
$\hat{\rho} = 1 - \kappa\times(1 - \rho)$, which is a linear relationship between $1 -\rho$ and $\eta$. % [rule:150]
\begin{corollary}[Validity of the EMA Scaling Rule] % [rule:183]
\max_{k=0,\,\dots\,,\, \lfloor T /\eta \rfloor} |\mathbb{E}[g(\rvtheta_{\lfloor k / \kappa \rfloor}^{(\kappa B)}, \rvzeta_{\lfloor k / \kappa \rfloor}^{(\kappa B)})] - \mathbb{E}[g(\rvtheta_k^{(B)}, \rvzeta_k^{(B)})]| \leq c\times \eta . % [rule:189]
```

`body/05_00_toolbox.tex`:

```tex
In this case, these quantities should be scaled to achieve the desired condition in the same amount of time, i.e. as above $\widehat {N}_{\text{iter}}={N}_{\text{iter}}/\kappa$, where ${N}_{\text{iter}}$ is the number of iterations specified at the base batch size $B$. % [tool:33]
Concretely, if training is specified in a number of steps, then doubling the batch size implies you should train for half the number of steps. % [tool:34]
When running RMSProp \citep{rmsprop} with batch size $\hat B=\kappa B$, % [tool:51]
use a learning rate $\hat\eta=\sqrt\kappa\eta$, % [tool:52]
beta coefficient $\hat\beta=1-\kappa\times(1-\beta)$, and adaptivity parameter % [tool:53]
$\hat\epsilon=\frac\epsilon{\sqrt\kappa}$ % [tool:54]
When running Adam \citep{DBLP:journals/corr/KingmaB14} with batch size $\hat B=\kappa B$, % [tool:60]
use a learning rate $\hat\eta=\sqrt\kappa\eta$, % [tool:61]
beta coefficients % [tool:62]
$\hat\beta_1=1-\kappa\times(1-\beta_1)$, % [tool:63]
$\hat\beta_2=1-\kappa\times(1-\beta_2)$, and adaptivity parameter % [tool:64]
$\hat\epsilon=\frac\epsilon{\sqrt\kappa}$ % [tool:65]
1-\hat\eta \,\hat \lambda = (1 - \eta\,\lambda)^\kappa. % [tool:94]
\frac{\eta}{\hat \eta}\times % [tool:101]
\kappa \,\lambda % [tool:102]
use a penalty term $\hat\lambda=(\kappa \hat\eta / \eta)\,\lambda$, % [tool:109]
and when using \emph{square-root} scaling for the learning rate $\eta$ (e.g. in the case of the Adam Scaling Rule (\Cref{def:adam-sr})) then the weight decay penalty should also be scaled with a \emph{square-root} as is proposed in \citet{DBLP:conf/iclr/LoshchilovH19}. % [tool:116]
Finally, we see that if the implementation of weight decay does not have an update scaled by the learning rate, i.e. the update is $\rvtheta_{t+1}=(1-\lambda)\,\rvtheta_t$, then the scaling rule is optimizer-independent, and becomes linear for small weight decay, i.e. $\hat\lambda=\kappa\lambda$, % [tool:118]
and for arbitrary $\lambda$ takes the form $\hat\lambda=1-(1-\lambda)^\kappa$. % [tool:119]
```

`body/05_01_ema_approximation_theorem.tex`:

```tex
Define $\beta_0 = (1-\rho) / \eta$, $\sigma_0 = \sigma\sqrt{\eta}$, and define the SDE for $X_t = (\Theta_t, Z_t)$, starting from $X_0 = \vx_0$, by % [sde:29]
Assume that $f$ is continuously differentiable, with $f\in G^3$ and $\mSigma^{\frac12}\in G^2$ (\Cref{def:polynomial-growth}). Then, for any time horizon $T >0$ and test function $g\in G^2$ , there exists a constant $c>0$ such that % [sde:36]
\max_{k=0,\dots, \lfloor T /\eta \rfloor} |\mathbb{E}[g(X_{\eta k})] - \mathbb{E}[g(\rvx_k)]| \leq c\times \eta \enspace. % [sde:38]
\gamma_0 = (1 - \gamma) / \eta^2,\enspace \sigma_0 = \sigma\eta, \enspace \varepsilon_0 = \varepsilon \eta, \text{ and } \beta_0 = (1-\rho) / \eta^2, % [sde:96]
\hat{\gamma} = 1 - (1-\gamma) \times \kappa,\enspace \hat{\eta} = \eta \times \sqrt{\kappa}, \text{ and } \hat{\rho} = 1 - (1 - \rho)\times \kappa\enspace. % [sde:116]
\hat{\beta}_1 = 1 - (1 - \beta_1)\times \kappa,\enspace % [sde:148]
\hat{\beta}_2 = 1 - (1 - \beta_2)\times \kappa,\enspace % [sde:149]
\hat{\eta} = \eta \times \sqrt{\kappa},\text{ and } \hat{\rho} = 1 - (1-\rho)\times \kappa. % [sde:150]
```

