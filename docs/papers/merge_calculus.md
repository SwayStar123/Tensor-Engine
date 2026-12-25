# A Unified Merge Calculus for Learning-Rate Scaling on Neural Computation Graphs
arXiv 2612.11518v1 · Haosong Zhang, Shenxi Wu, Zhiyuan Che, Xi Chen, Wei Lin, Yichi Zhang [main:99-123] · source: references/papers/merge_calculus/neurips_2026.tex (`checklist.tex` not transcribed)

Anchor convention: `[main:N]` = `neurips_2026.tex:N`, relative to `references/papers/merge_calculus/`.

## 1. Scope and setting

- Feedforward DAG $G=(V,E)$; nodes are computational blocks or boundaries, $V_{\mathrm{tr}}$ the nodes whose parameters the optimizer updates; input $0$ and output are nontrainable [main:191-196].
- One SGD step from initialization, one learning rate $\eta$, minibatch $B$ [main:215-216]. Momentum, Adam/AdamW, warmup and schedules are not covered [main:881-883, main:2098-2099].
- Target: $\eta^\star$ with $\bar S(\eta^\star)=\Theta(1)$, $\bar S$ the node-average of the mean squared one-step change of one representation coordinate [main:216-234].
- Only rule: $\eta^\star$ against the graph coefficient $\mathcal C(G)$. No rule for init (beyond the closures' assumed variances), $\epsilon$, weight decay, betas, batch size, duration or width.
- Width: cited as $\mu$P's axis [main:134, main:142]; the families are assumed to have "width-stable initialization" [main:296] and limits may involve a "width/depth regime" [main:1028]. $\mathcal C$ contains no width (concat uses width shares only [main:463]); no width lr rule.
- Held fixed: block convention [main:297], trainable-node set and parameterization matching the optimizer [main:1030-1031]; constants uniform over the family, source and path [main:1029-1030].
- Experiments take $\eta^\star$ as the training-loss optimum of short searches [main:581-582].
- No loss or readout normalization is fixed; verifying the reduction needs it [main:1405-1406].

## 2. Notation and definitions

- $\mathrm{Pa}(v)$ parents; $L_p=|p\cap V_{\mathrm{tr}}|$ trainable nodes on path $p$ from source $\ell$ to out, including $\ell$ [main:199-202].
- Merge weights $\lambda_{u|v}\ge0$, $\sum_u\lambda_{u|v}=1$: relative second-moment contribution of parent $u$ [main:205-209]. Gain $\gamma_v\ge0$: total propagation gain [main:266-269].
- $\Delta^Bz^{(v)}_{i_v}(x;\eta)$ change of coordinate $i_v$ of node $v$ after the step; $S_v(\eta)=\mathbb E[(\Delta^Bz_{i_v}^{(v)})^2]$, $\bar S=|V_{\mathrm{tr}}|^{-1}\sum_vS_v$ [main:217-222].
- Overlap $\mathcal J_v(\mu_1,\mu_2)=M_v^{-1}\mathbb E\langle\partial_{\mu_1}z^{(v)},\partial_{\mu_2}z^{(v)}\rangle$, $M_v$ feature dimension [main:1050-1052].
- Path weight $\omega(p)=\prod_{(u,v)\in p}\lambda_{u|v}\prod_{v\in p^+}\gamma_v$, $p^+$ the receiving nodes [main:273-280]; **graph coefficient** $\mathcal C(G)=|V_{\mathrm{tr}}|^{-1}\sum_{\ell\in V_{\mathrm{tr}}}\sum_{p:\ell\rightsquigarrow\mathrm{out}}\omega(p)L_p^3$ [main:283-288].
- Kernel $k_{u,v}=\gamma_v\lambda_{u|v}$, $T(a,b)=\sum_{p:a\rightsquigarrow b}\prod k_{u,v}$ [main:1228-1231].
- Residual gain $\beta_v=M_v^{-1}\mathbb E_{x,\xi}\|J_v^\top\xi\|^2$, $J_v$ the Jacobian of the whole transformed branch including branch or depth scaling, $\xi\sim\mathcal N(0,I)$ [main:380-390].
- Fusion: $\rho_{u,v}=M_u^{-1}\mathrm{tr}(A_{u,v}^\top A_{u,v})$, $\Gamma_v=\sum_ua_{u,v}^2\rho_{u,v}>0$ [main:507-509].

## 3. Assumptions

- **Scalar overlap closure** $\mathcal J_v=\gamma_v\sum_u\lambda_{u|v}\mathcal J_u+\varepsilon_v$ [main:260-264]; $\varepsilon_v$ collects closure errors including cross-branch terms [main:269-270].
- **Cubic update-budget reduction** (assumed, independent of the closure) [main:298-303, main:1361-1374]: $\bar S=|V_{\mathrm{tr}}|^{-1}\sum_\ell\sum_p\omega(p)q_{\ell,p}(\eta)+r_s$, $c_-\eta^2L_p^3\le q_{\ell,p}\le c_+\eta^2L_p^3$, $r_s=o(\eta^2\mathcal C)$. It is "not a definition of that budget or a consequence of" the path expansion, and $q_{\ell,p}$ need not equal $S_\ell$ [main:1401-1404].
- A1 uniform-sum activation-tangent closure $n^{-1}\mathbb E\langle D_ug^a,D_ug^b\rangle=q\mathcal J_u^{ab}+r$, $|r|\le q\delta_s\sqrt{\mathcal J_u^{aa}\mathcal J_u^{bb}}$ [main:1154-1166]; tangents independent of the fresh incoming matrices, so loss-dependent update directions are not covered [main:1149-1152].
- A2 residual closure: scalar branch closure, mixed terms and errors $\le\varepsilon_s\sqrt{\cdot}$, $\beta_v$ uniformly bounded, $L(s)\varepsilon_s\to0$ [main:1489-1512].
- A3 concat closure: alignment preserves the normalized overlap, diagonal term $w_{u,v}\tilde{\mathcal J}$, cross-parent sum small, plus a propagated relative-error condition [main:1645-1678].
- A4 weighted-fusion closure: diagonal coefficient $a^2\rho$, negligible cross terms, propagated-error condition [main:1830-1855].
- Amplitudes and alignments are fixed; trainable ones need their own update terms [main:1826-1828].

## 4. Rules / parameterization tables

All rules: derived conditionally on Section 3; SGD; $\eta$ is one rate for all trainable parameters.

| Quantity | Rule | Status | Anchor |
|---|---|---|---|
| lr, any graph | $\eta^\star=\Theta(\mathcal C(G)^{-1/2})$, $\bar S=\Theta(\eta^2\mathcal C)$ | derived from the assumed cubic reduction | [main:305-307] |
| transfer predictor | $\hat\eta=\eta_0(\mathcal C(G)/\mathcal C(G_0))^{-1/2}$, same family and protocol | calibrated, accuracy empirical | [main:1425-1436] |
| uniform sum | $\gamma_v=1$, $\lambda_{u|v}=1/d_{\mathrm{in}}(v)$ | derived (A1) | [main:336-339] |
| uniform sum init | $W^{(u,v)}_{ij}\sim\mathcal N(0,1/(q\,d_{\mathrm{in}}(v)n))$ (variance), $q=\mathbb E\sigma'^2$, $1/2$ for ReLU | chosen | [main:1137-1142] |
| plain chain of $L$ blocks | $\mathcal C=L^{-1}\sum_{j=1}^Lj^3=\Theta(L^3)$, $\eta^\star=\Theta(L^{-3/2})$ | derived | [main:366-367] |
| residual chain | $\lambda_{v-1|v}=1$, $\gamma_v=1+\beta_v$ | derived (A2) | [main:396-397] |
| residual coefficient | $\mathcal C_{\mathrm{res}}=L^{-1}\sum_{\ell=1}^L\prod_{j=\ell+1}^L(1+\beta_j)\,(L-\ell+1)^3$ | derived; $\beta_j$ measured | [main:402-405] |
| concat | $\gamma_v=1$, $\lambda_{u|v}=c_{u\to v}/\sum_rc_{r\to v}$ (post-alignment channels) | derived (A3) | [main:461-463] |
| concat mixing init | $\Phi_v=W_v\sigma(\tilde z)$, entry variance $1/(q\tilde M_v)$ | illustrative case | [main:1722-1724] |
| weighted fusion | $\gamma_v=\Gamma_v$, $\lambda_{u|v}=a_{u,v}^2\rho_{u,v}/\Gamma_v$; path gain product over $p^\circ$ (trainable nodes after the source) | derived (A4) | [main:518-520, main:524] |
| rectangular alignment, fan-in projection | coefficient is $a^2(M_u/\tilde M_{u,v})\rho$; correct $\Gamma_v$ before use | derived | [main:1874-1880] |
| normalization on a branch | $\lambda^{\mathrm{norm}}=\lambda\nu/\bar\nu_v$, $\gamma^{\mathrm{norm}}=\gamma_v\bar\nu_v$, $\bar\nu_v=\sum_r\lambda_{r|v}\nu_{r,v}$ | conditional | [main:2024-2030] |
| Pre-LN residual | $\gamma_v=1+\beta_v^{\mathrm{LN}}$ from the Jacobian of $F_v\circ N_v$ | conditional | [main:2050-2053] |
| BatchNorm residual | $\beta_v$ replaced by the full-minibatch gain | conditional | [main:2085-2092] |

- Post-merge LayerNorm may need matrix-valued cross-branch overlaps [main:2055-2066].
- The coefficient is not invariant to regrouping blocks: trainable set, path lengths and gains must use one resolution [main:427-430].
- A hybrid macro-block may be resolved into residual subblocks [main:427-428].

## 5. Theorems, lemmas, propositions, corollaries

No theorems or corollaries; one definition (concat node: parents aligned to $c_{u\to v}\times n_v$, concatenated on channels, then a trainable mixing layer) [main:439-452].

| Statement | Hypotheses → conclusion | Anchor |
|---|---|---|
| Prop. master graph law | width-stable init, fixed block convention, $0<\mathcal C<\infty$, closure, cubic reduction with uniform constants, $r_s=o(\eta^2\mathcal C)$ → $\bar S=\Theta(\eta^2\mathcal C)$, $\eta^\star=\Theta(\mathcal C^{-1/2})$ (sandwich $\bar S-r_s$ by $c_\pm\eta^2\mathcal C$) | [main:294-311, main:1386-1398] |
| Prop. uniform sum | master, uniform-sum init and A1, same closure or identity at output → $\mathcal C_{\mathrm{sum}}$ law | [main:329-358] |
| Prop. residual chain | master, A2, one trainable node per block, unit terminal → $\mathcal C_{\mathrm{res}}$ law | [main:399-418] |
| Prop. concat | master, A3, single-parent identity terminal → $\mathcal C_{\mathrm{concat}}$ law | [main:454-479] |
| Prop. weighted fusion | master, A4, reduced graph, unit terminal → $\mathcal C_{\mathrm{wf}}$ law | [main:528-546] |
| Lemmas: overlap recursions | sum: $\mathcal J_v=d_{\mathrm{in}}^{-1}\sum_u\mathcal J_u+e_v$; residual: $(1+\beta_v)\mathcal J_{v-1}+e_v$, $\lvert e_v\rvert\le2\varepsilon_s\sqrt\cdot$; concat: width shares, $\lvert e_v\rvert\le3\varepsilon_s\Xi_v$; fusion: gain $\Gamma_v$, $\lvert e_v\rvert\le2\varepsilon_s\Xi_v$ ($\Xi_v$ = max parent scale) | [main:1175-1196, main:1520-1529, main:1688-1706, main:1890-1905] |
| Lemmas: path expansions | $\mathcal J_t=T(\ell,t)Q+\sum_wT(w,t)e_w$; with weighted local errors and $H_s$ the max path edges, $\lvert R\rvert\le\delta_sH_s(1+\delta_s)^{H_s}T\sqrt{Q^{11}Q^{22}}$ | [main:1240-1299, main:1541-1564] |
| Lemma conditional path budget | cubic reduction → master conclusion | [main:1355-1399] |

## 6. Derivation logic / heuristics

1. The second moment of a tangent propagates through each merge by $\gamma_v\lambda_{u|v}$; unrolling gives the path products [main:1233-1248].
2. The $L_p^3$ factor is not derived: it is "motivated" by the sequential ReLU results of Jelassi et al. and Wu et al. and then assumed [main:1343-1353].
3. A linearized step has $\bar S_{\mathrm{lin}}=\eta^2\mathcal U(G)$ exactly, $\mathcal U$ the averaged squared directional derivative along the minibatch gradient; overlaps alone do not determine $\mathcal U$ [main:1069-1094]. So (our reading) $-1/2$ comes from a budget quadratic in $\eta$.
4. A finite step needs a remainder bound $\bar R_2=o(\eta^2\mathcal U)$, which fan-in init does not give [main:1109-1112].

## 7. Empirical claims

All SGD; vision variants without normalization [main:794]. Slope $b$ of $\log\eta^\star$ on $\log\mathcal C$ (theory $-1/2$).

| Family | Sweep | $b$, $R^2$ | Anchor |
|---|---|---|---|
| concat, CIFAR-10 | $L\in\{12,16,19,21,24,28,32\}$, window $W\in\{4,8\}$ | $-0.452$, 0.878 | [main:636-640] |
| concat, $W=4$, CIFAR-10/100, CINIC-10 | depth only | $-0.549/-0.543/-0.590$; against $L$: $-1.365/-1.366/-1.481$, $R^2$ 0.962/0.911/0.857 vs 0.966/0.912/0.868 | [main:2136-2138] |
| concat, 2/3/4 epochs | $W=4$, $L\in\{12,16,20,24\}$ | $-0.584/-0.545/-0.577$ | [main:729-731] |
| residual, CIFAR-10, width 128, $B$ branches of width $128/B$, factor $B^{-1/2}$ | $L\in\{8..12\}$, $B\in\{1..16\}$, batch 128 | $-0.447$, 0.930; 2 epochs $-0.495$, 0.933 | [main:670-685, main:733] |
| weighted fusion, amplitudes $\sqrt\alpha,\sqrt{1-\alpha}$, orthogonal alignment, only projections trained | $T\in\{2..8\}$, $\alpha\in\{.1,.25,.75\}$ | $-0.504$, 0.617 (OLS) | [main:760-778] |
| Image Conformer, Conformer-Lite, CoAtNet-style, AG News concat LM | $L\in\{4..12\}$; LM $L\in\{8..20\}$, $W\in\{2,4,8\}$ | $-0.486, -0.497, -0.508, -0.517$; $R^2$ 0.996, 0.915, 0.990, 0.792 | [main:796-833] |

- Single-anchor transfer at $L=16$, RMSE in $\log_{10}\eta^\star$ (constant / $L^{-3/2}$ / $\mathcal C^{-1/2}$): CIFAR-10 .274/.076/.092; CIFAR-100 .209/.088/.073; CINIC-10 .380/.153/.172 [main:2238-2240].
- Against an adapted path statistic $\sum_p\ell_p^3$ of Chen et al.: $R^2$ 0.855 vs $-1.906$ [main:743-751].
- "Depth alone is generally insufficient once merge semantics vary across architecture families" [main:134]; no theorem states it; at fixed $W$ both predictors fit alike [main:2152-2156].
- Image Conformer and CoAtNet-style use the measured gain of the complete residual map, "rather than replacing this gain by $1+\beta_v$" [main:2362-2367].

## 8. Reference code pointers

- None in the TeX.

## 9. Notes (ours, not the paper's)

Closed forms (ours unless anchored). Plain chain: $\mathcal C=L(L+1)^2/4$ [main:366-367]. Residual chain, constant $\beta=b>0$: $\mathcal C=\Theta((1+b)^LL^2)$, $\eta^\star=\Theta((1+b)^{-L/2}L^{-1})$. Branch multiplier $L^{-\alpha}$, $\beta=c/L^{2\alpha}$, $\alpha\ge1/2$: bounded gain product, $\mathcal C=\Theta(L^3)$, $\eta^\star\propto L^{-3/2}$. Concat at fixed $W$ (input state concatenated while within the window, identity output): local exponent of $\mathcal C$ in $L$ is 2.99 ($W=4$), 2.97 ($W=8$) at $L$ 1000→2000, so asymptotically $L^3$, but 2.32 and 1.61 at $L$ 10→28 (2.11 and 1.36 without the input state). The paper's two fits imply about $L^{2.5}$ at $W=4$ [main:2136-2138].

### 9a. Errors/typos/inconsistencies in the paper

1. VERIFIED (the assumed cubic reduction is false on a depth-scaled residual chain; the proposition itself is not contradicted). Network: $x_l=x_{l-1}+L^{-1/2}W_lx_{l-1}$, iid $W_{ij}$ of variance $1/n$, one SGD step, output gradient $u/n$ (our loss normalization), same input before and after.
   - Inside the hypotheses: one trainable node per block, $\beta=1/L$ including the depth scaling [main:380], $\prod(1+\beta)\le e$; A2 holds with $\varepsilon_s=0$ for tangents independent of the fresh $W_v$ (mixed terms vanish in expectation) [main:1489-1512]. So $\mathcal C_{\mathrm{res}}=\Theta(L^3)$.
   - By hand: $\Delta W_l=-\eta L^{-1/2}g_lx_{l-1}^\top$, so $\Delta x_v\approx-\eta L^{-1}\sum_{l\le v}M_lM_l^\top(ng_v)\,\|x_{l-1}\|^2/n$ ($M_l$ the Jacobian $x_l\to x_v$, $g_v=\partial\mathcal L/\partial x_v$), $v$ bounded terms aligned with $g_v$: $S_v=\Theta(\eta^2(v/L)^2)$, $\bar S=\Theta(\eta^2)$, $\eta^\star=\Theta(1)$, not $\Theta(L^{-3/2})$.
   - Numerically (numpy, real step, $\eta=10^{-4}$): $\bar S/\eta^2$ = 3.3, 3.2, 3.0, 3.5 at $L$ = 64, 128, 256, 512 ($n=256$, 12 seeds) and 2.3, 3.0, 3.0, 3.0 ($n=512$, 4 seeds), while $\mathcal C_{\mathrm{res}}$ grows as $L^3$. Multiplier $L^{-1}$: $\bar S/\eta^2\propto L^{-2}$ ($\eta^\star\propto L$). Control, $x_l=W_lx_{l-1}$: $S_L/\eta^2$ roughly tracks $L(L+1)(2L+1)/6$ (cubic) up to $L=32$.
   - Hence outside them only through the cubic reduction, which forces $\bar S\ge c\,\eta^2\mathcal C$ [main:298-303, main:1369-1374]. The paper assumes it and verifies it for no family [main:1404-1406].
   - The one experiment with an $L^{-1/2}$ residual scale (Conformer-Lite, nonlinear, 8 minibatches per rate [main:2314]) reports $b=-0.497$.
2. SUSPECTED: $\mathcal C$ weights source $\ell$ by downstream length and gains ($L-\ell+1$, $P_{\ell,L}$), while node $\ell$'s update comes from upstream parameters (plain linear chain above: $S_v\propto v^3$, the same average only by reindexing). The paper concedes $q_{\ell,p}$ is not $S_\ell$ [main:1347-1349, main:1404].
3. VERIFIED (claim stronger than evidence): "graph-aware complexity provides a more informative predictor" [main:164], but at fixed window the fits tie [main:2152-2156], $L^{-3/2}$ transfers better on two of three datasets [main:2238-2240], and the joint $(L,W)$ sweep reports no depth-only fit [main:636-642].
4. VERIFIED (experiments depart from the proposition): Image Conformer and CoAtNet-style use the measured gain of $I+J$ with mixed terms [main:2364-2367], not $1+\beta_v$, which assumes them negligible [main:392-397].
5. Typos: $S_v$ names both the transformed branch [main:374] and the update budget [main:220]; $B$ is both minibatch [main:216] and branch count [main:672].

### 9b. Discrepancies between this paper and our files

- Nothing else in `docs/`, `tests/` or `tensor_engine/` cites arXiv 2612.11518. `docs/papers/tp6.md:84` (Depth-$\mu$P, SGD lr $\eta$ constant in depth at branch multiplier $1/\sqrt{\mathrm{depth}}$) agrees with the direct computation in 9a.1, not with this paper's $L^{-3/2}$; `docs/papers/tp6.md:59` records the Jelassi $\mathrm{depth}^{-3/2}$ no-skip claim, matching the plain chain here.
- Engine comparison (`MERGE_CALCULUS`): the plain-chain law $L^{-3/2}$ has no engine coefficient (no depth axis without a residual stream; `NOT_ENGINE_COEFFICIENTS`). On a pre-norm residual stack with branch multiplier $L^{-1/2}$ (9a's counterexample is the linear chain without normalisation) the engine's hidden SGD lr is $L^0$ (`SPECTRAL_WD_DEPTH_MUP` sgd lr), the value of 9a's direct recomputation, where the cubic reduction gives $L^{-3/2}$.

## Literal TeX excerpts

Verbatim TeX lines (runs of spaces collapsed, filler lines omitted); `% [prefix:N]` is the source line number, not TeX. `tests/references.py` points every sourced value here.

`merge_calculus/neurips_2026.tex`:

```tex
Training modern deep networks is increasingly expensive, so reliable hyperparameter transfer is preferable to repeated tuning from scratch. This is especially true for learning rate selection, which often dominates the cost of scaling a model to a new width, depth, or architecture. Recent theory has therefore focused on identifying structural quantities that predict stable update scales, so that a learning rate chosen on a smaller or simpler model can be transferred to a larger one. On the width axis, the central recent development is Maximal Update Parametrization ($\mu$P), which explains why many hyperparameters, especially the learning rate, can transfer predictably across width once update magnitudes are aligned \citep{yang2021tensor}. % [main:142]
\item We provide cross-family evidence that depth alone is insufficient once merge semantics vary across architectures, and that graph-aware complexity provides a more informative predictor of optimal learning rates. % [main:164]
whose edges encode forward dependencies. Let $V_{\mathrm{tr}}\subseteq V$ % [main:193]
be the set of nodes whose block parameters are included in the optimizer % [main:194]
step. The input $0$ and output $\mathrm{out}$ are nontrainable boundaries. % [main:195]
Its length $L_p:=|p\cap V_{\mathrm{tr}}|$ counts the trainable nodes on $p$, % [main:201]
including $\ell$. For each $v$ with a nonempty parent set, we associate % [main:202]
\lambda_{u\mid v}\geq 0,\qquad % [main:205]
\sum_{u\in\mathrm{Pa}(v)}\lambda_{u\mid v}=1. % [main:206]
we consider one SGD step from initialization with learning rate $\eta$ % [main:215]
and minibatch $B$. For each $v\in V_{\mathrm{tr}}$, fix a coordinate $i_v$ % [main:216]
and let $\Delta^B z_{i_v}^{(v)}(x;\eta)$ be its change at the same input % [main:217]
S_v(\eta):=\mathbb{E}\!\left[\bigl(\Delta^B z_{i_v}^{(v)}(x;\eta)\bigr)^2\right], % [main:220]
\bar S(\eta):=\frac{1}{|V_{\mathrm{tr}}|}\sum_{v\in V_{\mathrm{tr}}} S_v(\eta). % [main:222]
\bar S(\eta^\star)=\Theta(1). % [main:233]
\mathcal J_v(\mu_1,\mu_2) % [main:260]
=\gamma_v\sum_{u\in\mathrm{Pa}(v)} % [main:261]
\lambda_{u\mid v}\mathcal J_u(\mu_1,\mu_2) % [main:262]
+\varepsilon_v(\mu_1,\mu_2), % [main:263]
where $\gamma_v\geq0$, $\lambda_{u\mid v}\geq0$, and % [main:266]
$\sum_u\lambda_{u\mid v}=1$. % [main:267]
retains the total propagation gain; $\varepsilon_v$ collects closure % [main:269]
errors, including cross-branch terms. % [main:270]
$p^+=\{v_1,\ldots,v_k\}$ be the set of receiving nodes along $p$. % [main:274]
\left(\prod_{(u,v)\in p}\lambda_{u\mid v}\right) % [main:278]
\left(\prod_{v\in p^+}\gamma_v\right), % [main:279]
:=\frac{1}{|V_{\mathrm{tr}}|} % [main:284]
\sum_{\ell\in V_{\mathrm{tr}}} % [main:285]
\sum_{p:\ell\rightsquigarrow\mathrm{out}} % [main:286]
\omega(p)L_p^3. % [main:287]
Consider a graph family $\{G_s\}_{s\geq1}$ with width-stable % [main:296]
initialization, a fixed block convention, and $0<\mathcal C(G_s)<\infty$. % [main:297]
Assume \eqref{eq:master-overlap-recursion} and, independently, the % [main:298]
cubic first-step update-budget reduction of % [main:299]
Appendix~\ref{app:conditional-cubic-reduction}, with constants uniform % [main:300]
over $s$, sources, and paths, and accumulated remainder % [main:301]
$r_s(\eta)=o(\eta^2\mathcal C(G_s))$ uniformly in the target % [main:302]
learning-rate regime. Then % [main:303]
\bar S(\eta;G_s)=\Theta\!\left(\eta^2\mathcal C(G_s)\right), % [main:305]
\eta^\star(G_s)=\Theta\!\left(\mathcal C(G_s)^{-1/2}\right), % [main:307]
\gamma_v=1, % [main:336]
\lambda_{u\mid v}=\frac{1}{d_{\mathrm{in}}(v)}, % [main:338]
$\mathcal C_{\mathrm{sum}}=L^{-1}\sum_{j=1}^L j^3=\Theta(L^3)$, % [main:366]
so $\eta^\star=\Theta(L^{-3/2})$ under the same assumptions. % [main:367]
Its complete Jacobian, including any explicit branch or depth scaling, % [main:380]
\beta_v % [main:387]
:=\frac{1}{M_v}\mathbb E_{x,\xi} % [main:388]
\left\|J_v\!\bigl(z^{(v-1)}(x)\bigr)^\top\xi\right\|_2^2, % [main:389]
lower order. Thus the local factors are % [main:394]
\lambda_{v-1\mid v}=1, % [main:396]
\qquad \gamma_v=1+\beta_v. % [main:397]
:=\frac{1}{L}\sum_{\ell=1}^{L} % [main:403]
\left(\prod_{j=\ell+1}^{L}(1+\beta_j)\right) % [main:404]
(L-\ell+1)^3. % [main:405]
A hybrid macro-block may instead be resolved into residual subblocks, % [main:427]
but its trainable-node set, path lengths, and gains must then all use % [main:428]
that same resolution. The coefficient is not asserted to be invariant % [main:429]
=\frac{c_{u\to v}}{\sum_{r\in\mathrm{Pa}(v)}c_{r\to v}}, % [main:463]
\rho_{u,v}:=\frac{1}{M_u}\operatorname{tr}(A_{u,v}^{\top}A_{u,v}), % [main:507]
\Gamma_v:=\sum_{u\in\mathrm{Pa}(v)}a_{u,v}^2\rho_{u,v}>0. % [main:509]
\gamma_v=\Gamma_v, % [main:518]
\lambda_{u\mid v}=\frac{a_{u,v}^2\rho_{u,v}}{\Gamma_v}. % [main:520]
$p^\circ:=\{v_t\in V_{\mathrm{tr}}:1\leq t\leq k-1\}$ % [main:524]
Here $\eta^\star$ denotes the empirical learning rate selected by % [main:581]
training loss under the stated search procedure and training budget. % [main:582]
the WLS slope is $-0.452$ with $R_{\mathrm w}^2=0.878$. % [main:640]
$B^{-1/2}$. The coefficient $\mathcal C_{\mathrm{res}}$ uses the % [main:673]
$\log_{10}\mathcal C_{\mathrm{res}}$ as the abscissa gives slope % [main:684]
$-0.447$ and $R_{\mathrm w}^2=0.930$, accounting for much of the % [main:685]
coefficient to the configuration mean log learning rates. % [main:777]
The OLS fit gives a slope of $-0.504$ and $R^2=0.617$. % [main:778]
These controlled vision variants omit normalization layers. % [main:794]
$(b,R_{\mathrm w}^2)$ values are $(-0.486,0.996)$, % [main:832]
$(-0.497,0.915)$, $(-0.508,0.990)$, and $(-0.517,0.792)$. % [main:833]
remains an open direction. Likewise, incorporating momentum, Adam or AdamW, % [main:881]
warmup, and learning-rate schedules requires understanding % [main:882]
optimizer-dependent update geometry beyond the current first-step framework. % [main:883]
Constants in uniform estimates do not depend on the scaling variable, % [main:1029]
source node, or path. The trainable-node set and the parameterization % [main:1030]
must match the optimizer. An updated readout is represented as a % [main:1031]
W^{(u,v)}_{ij}\sim % [main:1138]
\mathcal N\!\left(0,\frac{1}{q\,d_{\mathrm{in}}(v)n}\right). % [main:1139]
Here incoming matrices are independent and centered, and $q>0$ is the % [main:1141]
activation-gating normalization ($q=1/2$ for ReLU). For upstream tangents % [main:1142]
argument does not apply directly to loss-dependent update directions % [main:1151]
that already depend on those same matrices. % [main:1152]
$k_{u,v}:=\gamma_v\lambda_{u\mid v}$, define the propagation kernel % [main:1228]
T(a,b):=\sum_{p:a\rightsquigarrow b}\prod_{(u,v)\in p}k_{u,v}, % [main:1230]
initialization conventions must be retained when applying them. % [main:1346]
In particular, a sequential result for the update at layer $\ell$ % [main:1347]
does not identify that update with a cubic function of the % [main:1348]
\omega(p)q_{\ell,p}(\eta)+r_s(\eta), % [main:1363]
c_-\eta^2L_p^3\leq q_{\ell,p}(\eta)\leq c_+\eta^2L_p^3, % [main:1369]
$r_s=o(\eta^2\mathcal C(G_s))$ uniformly in the target learning-rate % [main:1373]
Equation~\eqref{eq:ad-cubic-reduction} is an assumption about the actual % [main:1401]
update budget, not a definition of that budget or a consequence of % [main:1402]
Lemma~\ref{lem:dag-path-expansion}. In particular, $q_{\ell,p}$ need % [main:1403]
not equal a nodewise update $S_\ell$. Verifying the reduction for a % [main:1404]
specific architecture requires control of the source terms, joint % [main:1405]
moments, loss/readout normalization, and all accumulated remainders. % [main:1406]
\eta_0 % [main:1427]
\frac{\mathcal C(G)}{\mathcal C(G_0)} % [main:1429]
\right)^{-1/2}, % [main:1430]
where $\eta_0$ is calibrated on a reference graph $G_0$ within the % [main:1433]
$\Phi_v(\tilde z)=W_v\sigma(\tilde z)$ with independent centered entries % [main:1723]
of variance $1/(q\widetilde M_v)$, condition on the aligned parent % [main:1724]
It has the proposed coefficient $a_{u,v}^2\rho_{u,v}$ when % [main:1874]
$q\sigma_{P,u,v}^2=1/M_u$. With standard fan-in variance % [main:1875]
$\sigma_{P,u,v}^2=1/(q\widetilde M_{u,v})$, the coefficient instead is % [main:1876]
$a_{u,v}^2(M_u/\widetilde M_{u,v})\rho_{u,v}$. % [main:1877]
:=\frac{\lambda_{u\mid v}\nu_{u,v}}{\bar\nu_v}, % [main:2027]
\gamma^{\mathrm{norm}}_v:=\gamma_v\bar\nu_v. % [main:2029]
$\gamma_v^{\mathrm{LN}}=1+\beta_v^{\mathrm{LN}}$. % [main:2053]
Replacing $\beta_v$ by this gain is justified only when the full % [main:2090]
minibatch Jacobian satisfies the corresponding residual scalar % [main:2091]
later-time validity, full-training optimality, or an unchanged scaling % [main:2098]
law for adaptive optimizers and learning-rate schedules. % [main:2099]
CIFAR-10 & $-0.549$ & $0.966$ & $-1.365$ & $0.962$ \\ % [main:2136]
CIFAR-100 & $-0.543$ & $0.912$ & $-1.366$ & $0.911$ \\ % [main:2137]
CINIC-10 & $-0.590$ & $0.868$ & $-1.481$ & $0.857$ \\ % [main:2138]
At fixed window, the two predictors yield similar fit quality % [main:2152]
CIFAR-10 & $0.274$ & $\mathbf{0.076}$ & $0.092$ \\ % [main:2238]
CIFAR-100 & $0.209$ & $0.088$ & $\mathbf{0.073}$ \\ % [main:2239]
CINIC-10 & $0.380$ & $\mathbf{0.153}$ & $0.172$ \\ % [main:2240]
Conformer-Lite & $5/15$ & 25 log-spaced rates in $[10^{-5},0.1]$ & Eight minibatches \\ % [main:2314]
Rademacher probes per internal residual subblock. Their coefficients % [main:2364]
use the measured gain of the complete residual map, including the % [main:2365]
identity shortcut and its mixed contribution with the transformed % [main:2366]
branch, rather than replacing this gain by $1+\beta_v$. % [main:2367]
```
