# Robust Layerwise Scaling Rules by Proper Weight Decay Tuning
arXiv 2510.15262v1 · Zhiyuan Fan, Yifeng Liu, Qingyue Zhao, Angela Yuan, Quanquan Gu (no venue stated) · source: references/papers/proper_wd/main.tex (the only `\documentclass` file; no `\input`ed TeX besides the style packages)

Anchor convention: `[main:N]` = `main.tex:N`, relative to `references/papers/proper_wd/`.

Fitted vs derived, at a glance:

| item | status |
|---|---|
| $\eta_1=\Theta(1)$, $\eta_2=\Theta(d^{-1})$, $\sigma_1^2,\sigma_2^2$ | cited μP [main:146-159] |
| $\lVert W\rVert_{\rm rms}=\Theta(\sqrt{\eta/\lambda})$ | cited rotational equilibrium, not derived here [main:180-184] |
| $\sqrt{\eta/\lambda}$ sets the spectrum's magnitude at fixed $d$ | observed [main:216-224] |
| $\rho(d)\propto d^{0.75}$, i.e. $\sqrt{\eta/\lambda}\propto d^{-0.75}$ | **read off spectrum plots** (empirical) [main:250, 253-258] |
| $\lambda_2\propto\sqrt d$ | algebra from the fitted $d^{-0.75}$ and $\eta_2\propto d^{-1}$ [main:76] |
| $\lambda_1=0$ | convention ("common practice") [main:261] |

## 1. Scope and setting

- AdamW on LLaMA-style Transformers and a synthetic two-layer FFN; axis: width $d$ only, depth, head count and FFN ratio fixed [main:131, 364]. Depth, batch size, tokens, MoE and other optimizers are left open [main:364, 367].
- Goal: keep each sublayer's gain width-invariant in the optimizer's steady state, giving zero-shot transfer of base lr and weight decay [main:56, 70].

## 2. Notation and definitions

- $\lVert v\rVert_{\rm rms}=\lVert v\rVert_2/\sqrt d$; a matrix's RMS norm is that of its vectorization; $\lVert W\rVert_{\rm op}=\sup\lVert Wx\rVert_{\rm rms}/\lVert x\rVert_{\rm rms}$; $\propto$ means $\Theta$ [main:108].
- **AdamW, decoupled, decay multiplied by lr** [main:119-123]: $W\leftarrow W-\eta(\hat G+\lambda W)$, $\hat G=M\oslash(\sqrt V+\epsilon)$, $M,V$ bias-corrected EMAs with $\beta_1,\beta_2$. So the per-step shrink is $\eta\lambda$. $\epsilon$ is neglected [main:127]; the analysis is at a fixed time [main:117].
- **Vector-like**: entry count linear in $d$ (embedding $E\times d$, RMSNorm gains, one-dimensional parameters) [main:133]. **Matrix-like**: entry count quadratic in $d$ (attention and FFN projections); a $\kappa d\times d$ matrix counts as $\kappa$ square blocks [main:135].
- Sublayer gain $\lVert y\rVert_{\rm rms}/\lVert x\rVert_{\rm rms}=\lVert W\rVert_{\rm rms}\,\rho(d)$, $\rho$ the alignment factor (spectrum shape and its alignment with $x$) [main:188-192].

## 3. Assumptions

- μP desideratum: gain $\lVert y\rVert/\lVert x\rVert$ and per-step change $\lVert\Delta y\rVert/\lVert x\rVert$ both $\Theta_d(1)$ [main:143-149].
- Steady state (rotational equilibrium) under AdamW with $\lambda>0$, "in a homogeneous sublayer": $\lVert W\rVert_{\rm rms}=\Theta_d(\sqrt{\eta/\lambda})$, independent of initialization [main:180-186] (see 9a.2).
- Experiments reach it without lr annealing, with a short warm-up [main:212].

## 4. Rules

μP table `tab:mup-scaling` [main:152-164] and proposed table `tab:new-scaling` [main:262-274]. Cells: init **variance**, lr, AdamW $\lambda$ (convention of §2); axis: width.

| Class | Initial variance | Learning rate | Weight decay | anchor |
|---|---|---|---|---|
| Vector-like | $\sigma_1^2=\Theta_d(1)$ | $\eta_1=\Theta_d(1)$ | $\lambda_1=0$ | [main:268] |
| Matrix-like | $\sigma_2^2=\Theta(d^{-1})$ | $\eta_2=\Theta(d^{-1})$ | $\lambda_2=\Theta(\sqrt d)$ | [main:269] |

Experimental instance (`tab:exp-setup2`, $m_d=d/256$): init **std** $\sigma_{\rm base}$, $\sigma_{\rm base}m_d^{-1/2}$; lr $\eta_{\rm base}$, $\eta_{\rm base}m_d^{-1}$; decay $0$, $\lambda_{\rm base}m_d^{1/2}$ [main:436-447]; attention scaling $d_{\rm base}^{-1/2}m_d^{-1}$ [main:415].

## 5. Facts (the paper's empirical statements; no theorems)

- **Fact 1** (fixed $d$, steady state): $\sigma_i(W)\propto\sqrt{\eta/\lambda}$, so scaling $\eta$ and $\lambda$ proportionally preserves the gain [main:218-224].
- **Fact 2** (matrix-like linear sublayer, other hyperparameters fixed): scaling $d$ with $\sqrt{\eta/\lambda}\propto d^{-0.75}$ aligns the top singular values and keeps the gain approximately invariant [main:253-259].

## 6. Derivation logic

1. Norms settle at $\sqrt{\eta/\lambda}$ (cited), so $\lambda$, not the init, controls the steady-state gain [main:180-186].
2. $\rho(d)$ "cannot be directly determined beforehand"; spectrum shape is observed stable, so matching spectra matches gains [main:210].
3. Sweeping decay scalings, spectra align when $\sqrt{\eta_2/\lambda_2}\propto d^{-0.75}$, read as $\rho(d)\propto d^{0.75}$ [main:250]; with $\eta_2\propto d^{-1}$ this is $\lambda_2\propto\sqrt d$ [main:76, 355-356]. No scalar fit: "direct visualization of the spectrum remains the most reliable diagnostic" [main:228].
4. The intro motivates the width dependence by normalizers' backward scale sensitivity [main:68].

## 7. Empirical claims

- Setup [main:405-447]: LLaMA, FineWeb, depth 8, 16 heads, FFN ratio 8/3, context 1024, batch 480, 20,000 steps, BF16, $(\beta_1,\beta_2)=(0.9,0.95)$, $\epsilon=10^{-8}$, grad clip 1.0, 1000-step warmup, cosine to $0.01\times$ peak "if annealed"; defaults $\sigma_{\rm base}=0.02$, $\eta_{\rm base}=10^{-3}$, $\lambda_{\rm base}=0.1$. No seeds or error bars are stated.
- Fixed $d=512$: proportional $(\eta,\lambda)$ scaling leaves gains and spectra nearly invariant; doubling $\lambda$ scales both down by about $\sqrt2$ [main:212-216].
- Transfer: $d=256$ (about 19M) to $2048$ (about 500M); minima in $\eta_{\rm base}$ and $\lambda_{\rm base}$ align under the table (curves shifted vertically) [main:282, 286-288].
- 2-D search: best $(\eta_{\rm base},\lambda_{\rm base})=(0.02,0.075)$; optimal lr falls as $\lambda$ rises along a ridge of near-equal final loss; 5B tokens, 500 warm-up steps [main:308-315].
- Synthetic: $y=W_{\rm out}\,\mathrm{ReLU}(W_{\rm in}x)$, $x$ and $\nabla_y\mathcal L$ independent $\mathcal N(0,I_d)$, $d=256$-$2048$, $\eta\propto1/d$, $\lambda\propto\sqrt d$, 20,000 steps without annealing: top singular values align [main:339-349].

## 8. Reference code pointers

- None in the TeX.

## 9. Notes (ours, not the paper's)

### 9a. Errors and inconsistencies in the paper

1. **VERIFIED, baseline lr.** The fixed-width sweep calls $\eta_{\rm base}=5.0\times10^{-3}$ "a smaller baseline learning rate" [main:212]; the table it cites has default $1.0\times10^{-3}$ [main:441], which is smaller.
2. **VERIFIED, homogeneity does not give $\sqrt{\eta/\lambda}$** [main:182-186]. Homogeneous sublayer $y=Wx$, loss linear in $y$ (constant gradient $g$): Adam's step tends to $\eta\,\mathrm{sign}\,g$, so $W\to-\mathrm{sign}(g)/\lambda$ and the RMS is $1/\lambda$, independent of $\eta$. The $\sqrt{\eta/\lambda}$ law needs steps roughly orthogonal to $W$ and uncorrelated (scale-invariant weight, noise-dominated gradient), as in the cited analysis (`rotational_equilibrium.md` §1, §3); no TeX line states that for the LLaMA matrices.
3. **SUSPECTED, gain versus loss.** Fact 1 preserves gain along $\eta\propto\lambda$ [main:223]; the near-optimal ridge has $\eta$ falling as $\lambda$ rises [main:313-315], with near-equal losses while $\eta/\lambda$ (hence gain) changes.
4. **SUSPECTED, steady state at large width.** With orthogonal updates the squared-norm recursion relaxes as $(1-\eta\lambda)^{2t}$. At the table's default base values and $d=2048$ ($m_d=8$), $\eta\lambda=10^{-4}/\sqrt8$, an e-folding of about 14,000 of the 20,000 steps (before warm-up and annealing). The transfer sweep's base values vary, so this need not apply to its optima.
5. **SUSPECTED, homogeneity scope.** RMS $\sim\sqrt{\eta/\lambda}$ is attributed to homogeneous sublayers [main:182] but the resulting rule is applied to every matrix-like weight [main:268-269].
6. **SUSPECTED, asymptote.** $d^{0.75}$ is read off spectrum plots over $d=256$-$2048$ (a factor 8, no fit) and may be a crossover, not an asymptote (the top singular value's width slope depends on $T/d$).
7. NITs: "Propoer" [main:176]; a repeated clause [main:85]; the conclusion's second sentence is garbled [main:353].

Checked and correct: $\sqrt{\eta_2/\lambda_2}\propto d^{-0.75}$ with $\eta_2\propto d^{-1}$ gives $\lambda_2\propto d^{1/2}$; `tab:exp-setup2`'s $m_d$ exponents match `tab:new-scaling`.

### 9b. Discrepancies with our files

**Agreements (checked).**
- Convention: the engine's `weight_decay` is also multiplied by lr (`tensor_engine/calculus.py:309`; "coupled" there is $W\leftarrow(1-\eta\lambda)W-\eta u$, `tensor_engine/claims/schedules.py:391-392`, not gradient L2), so exponents compare directly: paper $\eta\lambda\propto d^{-1/2}$ on matrices [main:121, 269].
- lr and init: matrix lr $d^{-1}$, init std $d^{-1/2}$, vector lr $1$ [main:268-269] are the μP values (`tests/test_weight_decay.py:167` reads the hidden matrix at $\sigma=n^{-1/2}$, step $n^{-1}$).
- Radius: $\sqrt{\eta/\lambda}$ per entry [main:184] is $\sqrt{\eta C/(2\lambda)}/\sqrt C$ (`docs/papers/rotational_equilibrium.md:69`). The engine's claim `weight_decay_equilibrium` ($\mathrm{wd}=2\,\mathrm{ratio}-\mathrm{lr}$, ratio = step/radius; `tensor_engine/claims/schedules.py:380`, `calculus.py:309-327`) at step $d^{-1}$, radius $d^{-3/4}$ returns $\lambda\propto d^{1/2}$: the algebra agrees, the radius differs.

**Mismatches.**
1. **Matrix decay exponent.** Engine default ("update" radius, ratio 1) gives $\eta\lambda=\Theta(1)$, $\lambda\propto d$ (`calculus.py:316-317`; `CLAUDE.md:26`); its "init" reading gives, under Adam, $\lambda\propto d^0$ (`tests/test_weight_decay.py:166-173`). Paper: $d^{1/2}$ [main:269], neither. Ours: with $\rho(d)=d^{\kappa}$, constant gain, $\eta\propto1/d$ and radius $\sqrt{\eta/\lambda}$, $\lambda\propto d^{2\kappa-1}$; $\kappa=\tfrac12$ (random direction) is the init reading, $\kappa=1$ (aligned) the update reading, and the paper's fitted $\kappa=0.75$ lies between. A differing alignment assumption (theirs measured); neither side derives $\kappa$.
2. **Decay horizon.** The paper's $1/(\eta\lambda)$ grows as $\sqrt d$ steps; the engine's default holds one horizon for every width (`calculus.py:316-317`; its "init" reading grows as $d$ under Adam), as does Wang & Aitchison's $\lambda\propto$ width (`docs/papers/adamw_wd.md:52`, cited at [main:95]).
3. **Other references.** `tests/references.py:70` (CompleteP, `docs/papers/completep.md:68`) and Complete(d)P (`docs/papers/complete_d_p.md:189`) record hidden $\lambda\propto n$; `docs/papers/tp5.md:137` says decay scales independently of width. The paper contradicts both.
4. **Vector decay.** $\lambda_1=0$ [main:268] is a base-constant choice; the engine assigns vectors an exponent from the same equilibrium rule and leaves base constants to tuning. Not an exponent conflict.

Resolution (independent derivation, 2026-12-24): differing assumption (the radius held at steady state: the "update" reading gives $\lambda\propto d$, the engine default; "init" gives $d^0$; the paper's fitted $\rho\sim d^{0.75}$ gives $\sqrt d$). The paper's RMS $\sim\sqrt{\eta/\lambda}$ is right for Adam with $K_a=\Theta(1)$ (`DECAY_EQUILIBRIUM`, `tensor_engine/assumptions.py:1699-1715`). No rule change; the engine treats the reading as a choice (`tensor_engine/calculus.py:315-319, 333-335`).

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and comment lines omitted); `% [prefix:N]` is the source line number, not TeX. `tests/references.py` points every sourced value here.

`main.tex`:

```tex
\item When scaling up the model width $d$, we observe that the top singular value magnitude approximately scales with $\sqrt{\eta/\lambda} \cdot d^{0.75}$. Together with the learning rate scaling $\eta_2 \propto d^{-1}$ for matrix-like parameters, maintaining sublayer gain invariance requires scaling the weight decay of matrix-like parameters as $\lambda_2 \propto \sqrt{d}$. Combined with fixing the vector-like sublayers (i.e., embedding layers and RMSNorm blocks) to a learning rate of $\eta_1 = \Theta_d(1)$ and weight decay $\lambda_1 = 0$, we show that the new hyperparameter scheme achieves both optimal learning rate and optimal weight decay transfer at the same time. % [main:76]
\mW \leftarrow \mW - \eta \big( \hat \mG + \lambda \mW \big), % [main:121]
Vector-like & $\sigma_1^2 = \Theta_d(1)$ & $\eta_1 = \Theta_d(1)$ \\ % [main:158]
Matrix-like & $\sigma_2^2 = \Theta(d^{-1})$ & $\eta_2 = \Theta(d^{-1})$ \\ % [main:159]
\|\mW\|_{\rms} = \Theta_d \bigg( \sqrt{\frac{\eta}{\lambda}} \bigg), % [main:184]
\frac{\|\vy\|_{\rms}}{\|\vx\|_{\rms}} = \|\mW\|_{\rms} \cdot \rho(d), % [main:190]
\sigma_i(\mW) \propto \sqrt{\frac{\eta}{\lambda}}, % [main:221]
\sqrt{\frac{\eta}{\lambda}} \propto d^{-0.75} % [main:256]
Vector-like & $\sigma_1^2 = \Theta_d(1)$ & $\eta_1 = \Theta_d(1)$ & $\lambda_1 = 0$ \\ % [main:268]
Matrix-like & $\sigma_2^2 = \Theta(d^{-1})$ & $\eta_2 = \Theta(d^{-1})$ & $\lambda_2 = \Theta(\sqrt{d})$ \\ % [main:269]
& Default $\eta_{\mathrm{base}} = 1.0 \times 10^{-3}$ % [main:441]
& $\eta_2=\eta_{\mathrm{base}}\cdot m_d^{-1}$ \\ % [main:443]
& Default $\lambda_{\mathrm{base}} = 1.0 \times 10^{-1}$ % [main:445]
& $\lambda_2=\lambda_{\mathrm{base}}\cdot m_d^{1/2}$ \\ % [main:447]
```
