# Adafactor: Adaptive Learning Rates with Sublinear Memory Cost
arXiv 1804.04235v1 · Noam Shazeer, Mitchell Stern (Google Brain; UC Berkeley) · source: references/papers/adafactor/main.tex (the only content file; `main.bbl` is the bibliography, `icml2018.sty`/`.bst` are the template). TeX after `\end{document}` [main:574] is not part of the rendered paper; see 9a.

Anchor convention: `[main:N]` = `[tex: main.tex:N]`, relative to `references/papers/adafactor/`. Lines starting with `%` are comments and are not transcribed.

## 1. Scope and setting

- Memory-efficient adaptive optimizer: Adam's per-parameter second moment is replaced, for matrices, by moving averages of row and column sums of the squared gradient [main:107, main:192-210]; plus three further proposals: no momentum [main:221-223], update clipping [main:291-298], an increasing decay-rate schedule [main:318-390], and relative step sizes [main:443-445]. The combination is "the Adafactor algorithm" [main:445].
- Setting: Transformer machine translation (WMT 2014 En-De), 100,000 steps, about 4,096 input plus 4,096 target tokens per batch, one TPU v2 [main:542-545]. No width, depth, batch-size or duration scaling is studied or claimed.
- Proved vs empirical: one lemma (the rank-1 I-divergence minimiser [main:169-187]) and one induction (unbiasedness of the decay schedule [main:375-390]); everything else is empirical.

## 2. Notation and definitions

- $x_t$ / $X_t\in\mathbb R^{n\times m}$ parameters; $g_t$ / $G_t=\nabla f_t(X_{t-1})$ stochastic gradient; $\alpha_t$ step size; $\rho_t$ relative step size; $\beta_1,\beta_2$ decay rates; $\hat\beta_{2,t}$ time-varying second-moment decay; $\epsilon$ (Adam), $\epsilon_1,\epsilon_2$ (Adafactor) regularisation constants; $d$ clipping threshold; $1_\ell=(1,\dots,1)\in\mathbb R^\ell$ column vector of ones [main:122, main:170, main:449].
- $R_t\in\mathbb R^n$, $C_t\in\mathbb R^m$ running row sums / column sums of $G_t^2$; $\hat V_t=R_tC_t/1_n^\top R_t$ the factored second-moment estimate; the normaliser $1_n^\top R_t$ "could equivalently be expressed as $C_t1_m$" [main:210].
- $\mathrm{RMS}(U_t)=\mathrm{RMS}_{x\in X}(u_{xt})=\sqrt{\mathrm{Mean}_{x\in X}(g_{xt}^2/\hat v_{xt})}$ over a weight matrix or vector $X$, with unscaled update $u_{xt}=-g_{xt}/\sqrt{\hat v_{xt}}$ [main:243-247]. A value far from 1 "is a sign that the second-moment estimator is not doing its job well" [main:251].
- Clipped unscaled update $\hat U_t=U_t/\max(1,\mathrm{RMS}(U_t)/d)$ [main:294-296].
- Scale of a parameter vector or matrix: its root-mean-square, "lower-bounded by a small constant $\epsilon_2$"; the bound lets "zero-initialized parameters escape 0" [main:445]. Absolute step $\alpha_t=\max(\epsilon_2,\mathrm{RMS}(X_{t-1}))\rho_t$ [main:452].
- Bias-corrected decay $\hat\beta_{2,t}=\beta_2(1-\beta_2^{t-1})/(1-\beta_2^t)$, starting at 0 at $t=1$ and tending to $\beta_2$ [main:324, main:359]; proposed family $\hat\beta_{2,t}=1-1/t^c$, $c>0$ [main:363].

## 3. Assumptions

- The unbiasedness check of the decay schedule assumes, "as in Kingma and Ba", that the gradient distribution is stationary or that $\mathbb E[g_i^2]-\mathbb E[g_t^2]$ are small [main:375].
- The schedule must satisfy $\hat\beta_{2,1}=0$ (the proof "goes through for any schedule" with this property) [main:383]; the algorithm boxes require it [main:449, main:468]. Past gradients must vanish in weight, which holds iff $c\le1$ [main:375, main:385-390].
- Parameters partitioned into matrices are treated independently, "vectors and scalars as special cases", steps run "in parallel for each matrix individually" [main:208]. Nothing on tensors of order above 2.
- The factored estimate is exact when $V$ is rank 1 [main:189]; otherwise it is the I-divergence-optimal rank-1 nonnegative approximation (Lemma, 5.), validated only empirically [main:217-219].

## 4. Rules / parameterization tables

### 4.1 Adam reference, Algorithm `alg:adam` [main:120-135]
Inputs $x_0$, $\{\alpha_t\}$, $\beta_1,\beta_2,\epsilon$; $m_0=v_0=0$; $g_t=\nabla f_t(x_{t-1})$; $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ [main:126]; $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$ [main:127]; $\hat m_t=m_t/(1-\beta_1^t)$, $\hat v_t=v_t/(1-\beta_2^t)$ [main:128-129]; $x_t=x_{t-1}-\alpha_t\hat m_t/(\sqrt{\hat v_t}+\epsilon)$ [main:130]. Step size schedule used for Adam: linear warmup then inverse-square-root decay [main:139].

### 4.2 Adam with factored second moments, Algorithm `alg:adam-factored-matrix` [main:192-206]
$\beta_1=0$ fixed ("First moments can be included as in Adam without modification" [main:208]). $R_0=C_0=0$ [main:195]; $R_t=\beta_2R_{t-1}+(1-\beta_2)G_t^21_m$ [main:198]; $C_t=\beta_2C_{t-1}+(1-\beta_2)1_n^\top G_t^2$ [main:199]; $\hat V_t=(R_tC_t/1_n^\top R_t)/(1-\beta_2^t)$ [main:200]; $X_t=X_{t-1}-\alpha_tG_t/(\sqrt{\hat V_t}+\epsilon)$ [main:201]. Here $\epsilon$ is added outside the square root.

### 4.3 Decay-rate reformulation [main:324-352]
Adam's bias correction rewritten as $\hat v_t=\hat\beta_{2,t}\hat v_{t-1}+(1-\hat\beta_{2,t})g_t^2$, with $\hat\beta_{2,t}=\beta_2(1-\beta_2^{t-1})/(1-\beta_2^t)$ [main:324, main:330-333], and likewise $\hat\beta_{1,t}$ [main:341-348]. The proposed schedule $1-1/t^c$ "eliminates the need for bias correction" [main:367]; for $c=1$, $v_t=\sum_{i\le t}g_i^2/t$, "a simple arithmetic moving average" [main:390].

### 4.4 Adafactor, Algorithms `alg:adafactor-matrix` [main:449-459] and `alg:adafactor-vector` [main:468-475]
Inputs: $X_0$, $\{\rho_t\}$, $\{\hat\beta_{2,t}\}$ with $\hat\beta_{2,1}=0$, $\epsilon_1,\epsilon_2$, $d$ [main:449, main:468]. Per step:

| Step | Matrix $X\in\mathbb R^{n\times m}$ | Vector $X\in\mathbb R^n$ |
|---|---|---|
| step size | $\alpha_t=\max(\epsilon_2,\mathrm{RMS}(X_{t-1}))\rho_t$ [main:452] | same [main:470] |
| second moment | $R_t=\hat\beta_{2,t}R_{t-1}+(1-\hat\beta_{2,t})(G_t^2+\epsilon_11_n1_m^\top)1_m$ [main:454]; $C_t=\hat\beta_{2,t}C_{t-1}+(1-\hat\beta_{2,t})1_n^\top(G_t^2+\epsilon_11_n1_m^\top)$ [main:455]; $\hat V_t=R_tC_t/1_n^\top R_t$ [main:456] | $\hat V_t=\hat\beta_{2,t}\hat V_{t-1}+(1-\hat\beta_{2,t})(G_t^2+\epsilon_11_n)$ [main:472] (unfactored) |
| unscaled update | $U_t=G_t/\sqrt{\hat V_t}$ [main:457] | same [main:473] |
| clipping | $\hat U_t=U_t/\max(1,\mathrm{RMS}(U_t)/d)$ [main:458] | same [main:474] |
| parameter update | $X_t=X_{t-1}-\alpha_t\hat U_t$ [main:459] | same [main:475] |

No first moment appears in either box and no bias correction (it is absorbed in $\hat\beta_{2,t}$). $\epsilon_1$ is added to $G_t^2$ inside the (sum, EMA, square root) pipeline, not to $\sqrt{\hat V_t}$. Weight decay is not part of the algorithm.

### 4.5 Proposed hyperparameters, `alg:adafactor-hp` [main:483-489]
| Quantity | Value | Anchor |
|---|---|---|
| $\epsilon_1$ | $10^{-30}$ (trailing TeX comment on the line: "exists just to prevent division by zero") | [main:484] |
| $\epsilon_2$ | $10^{-3}$ | [main:485] |
| $d$ | 1 | [main:486] |
| $\rho_t$ | $\min(10^{-2},1/\sqrt t)$ | [main:487] |
| $\hat\beta_{2,t}$ | $1-t^{-0.8}$ | [main:488] |
| $\beta_1$ | no entry; momentum is off ($\beta_1=0$) [main:223]; a $\hat\beta_{1,t}=0.9$ variant is row (P) [main:425] | |

Experiment schedules: Adam runs $\alpha_t=0.1\cdot\min(10^{-6}t,1/\sqrt t)$ (warmup) or $0.1\cdot\min(10^{-2},1/\sqrt t)$ (no warmup); relative-step runs $\rho_t=\min(10^{-6}t,1/\sqrt t)$ or $\min(10^{-2},1/\sqrt t)$; SGD uses the same schemes times a constant [main:547-549]. Table caption: $s_t=\min(10^{-6}t,1/\sqrt t)$ with warmup, $\min(10^{-2},1/\sqrt t)$ without [main:394].

### 4.6 How vectors, embeddings and the head are treated
- Vectors and scalars are "special cases" of the matrix partition [main:208]; the vector algorithm is the unfactored one [main:468-475]. The paper states no per-role rule (embedding, head, norm gains) for Adafactor.
- Row-mean and column-mean replacements for the factored estimate were tried: row-mean "similar to baseline", column-mean "much worse", attributed ("We suspect") to a shared embedding/softmax matrix whose rows (tokens) have very different gradient magnitudes [main:219].
- Relative step size and embedding scaling: with an unscaled embedding the "clever" scheme (init std $1/\sqrt{d_\mathrm{model}}$, multiplier $\sqrt{d_\mathrm{model}}$) "allows the same absolute step size to work for both the embedding parameters and the other weight matrices"; Adafactor is "more resilient" to the naive schemes [main:508].

### 4.7 Stated scaling claims
None with width, depth, batch size or duration. The step is defined relative to the parameter scale "since relative change in the parameters is more relevant" [main:113]; the acknowledgements cite Hinton that training works well "if the magnitudes of parameter updates are about $10^{-2}$ to $10^{-3}$ times the magnitude of the parameters" [main:569].

## 5. Theorems, lemmas, propositions, corollaries

**Problem** [main:160-166]: minimise $\sum_{i,j}d(V_{ij},[RS]_{ij})$ over $R\in\mathbb R^{n\times k}_{\ge0}$, $S\in\mathbb R^{k\times m}_{\ge0}$, with the I-divergence $d(p,q)=p\log\frac pq-p+q$ [main:159].

**Lemma** [main:169-171]: for $k=1$ the solution set consists of all feasible $(R,S)$ with $RS=V1_m1_n^\top V/1_n^\top V1_m$. Proof [main:173-187]: stationarity gives $R_i=\sum_jV_{ij}/\sum_jS_j$ and $S_j=\sum_iV_{ij}/\sum_iR_i$ [main:183-184]; fixing the scale symmetry $(\alpha R,S/\alpha)$ with $\sum_iR_i=\sum_{ij}V_{ij}$ gives the canonical minimiser $R=V1_m$, $S=1_n^\top V/(1_n^\top V1_m)$ [main:186].

**Properties noted** [main:189]: $V$ rank 1 is recovered exactly; the projection depends only on row and column sums, which are linear in $V$, so compatible with exponential smoothing (row sums of the average equal the average of row sums); memory $n+m$ instead of $nm$.

**Unbiasedness of the schedule** (unnumbered) [main:367-390]: with $v_t=\sum_i(1-\hat\beta_{2,i})\prod_{j>i}\hat\beta_{2,j}g_i^2$, $\sum_{i\le t}(1-\hat\beta_{2,i})\prod_{j=i+1}^t\hat\beta_{2,j}=1$ by induction whenever $\hat\beta_{2,1}=0$ [main:375-383]; the weight of any fixed past gradient tends to 0 iff $\sum_j j^{-c}$ diverges, "only true for $c\le1$" [main:390].

## 6. Derivation logic / heuristics

1. Memory: Adam keeps two extra values per parameter ("tripling the memory") [main:105]; keep only row and column accumulators [main:107].
2. Factorisation target: nonnegative low-rank under I-divergence, because truncated SVD does not decompose over sums and entries may go negative [main:157-159]; rank 1 has the closed form of the Lemma.
3. No momentum removes the first-moment accumulator [main:223]; without momentum and without warmup the model becomes unstable [main:229].
4. Instability explanation: a slow second-moment decay leaves $\hat v$ out of date, giving larger- or smaller-than-desired updates, visible as $\mathrm{RMS}(U_t)$ far from 1 [main:243-251, main:273]. The authors say this "supports" but "does not prove" that large updates cause the instability [main:275].
5. Two remedies: update clipping [main:292-298], whose difference from gradient clipping is that it caps the norm of "the actual update rather than just the gradient" [main:301]; and an increasing $\hat\beta_{2,t}$ schedule [main:320, main:361-390].
6. Relative step size makes the step scale with the parameter scale, floor $\epsilon_2$ [main:445].

## 7. Empirical claims

Transformer, WMT'14 En-De, BLEU on newstest2013 (beam 4, length penalty 0.6), 100,000 steps [main:545, main:553]. Table `tab:results` (BLEU with warmup / without warmup) [main:405-432]; rows (A)-(N): $\alpha_t=0.1s_t$, (O)-(P): $\rho_t=s_t$:

| Row | Factored | $\hat\beta_1$ | $\hat\beta_2$ | $d$ | warmup / none | Anchor |
|---|---|---|---|---|---|---|
| A | no | 0 | 0.999 | | 25.6 / 0.1 | [main:405] |
| B | no | 0.9 | 0.999 | | 25.4 / 23.1 | [main:406] |
| C | yes | 0 | 0.999 | | 25.4 / 0.2 | [main:408] |
| D, E | row-mean, col-mean | 0 | 0.999 | | 25.2 / 0.3; 0.3 / 0.5 | [main:409-410] |
| F, G | no | 0 | 0.99; 0.9 | | 25.0 / 0.4; 18.4 / 15.6 | [main:412-413] |
| H | no | 0 | 0.999 | 1.0 | 25.4 / 21.5 | [main:415] |
| I | no | 0 | 0.999 | 2.0 | 25.7 / 0.2 | [main:416] |
| J | yes | 0 | 0.999 | 1.0 | 25.6 / 22.4 | [main:417] |
| K, L, M | no | 0 | $1-t^{-0.5}$; $1-t^{-0.8}$; $1-t^{-1.0}$ | | 25.6 / 21.1; 25.6 / 0.1; 25.4 / 0.1 | [main:419-421] |
| N | no | 0 | $1-t^{-0.8}$ | 1.0 | 25.9 / 22.4 | [main:422] |
| O | yes | 0 | $1-t^{-0.8}$ | 1.0 | 25.0 / 25.5 | [main:424] |
| P | yes | 0.9 | $1-t^{-0.8}$ | 1.0 | 24.9 / 25.3 | [main:425] |
| Q (SGD) | | | | | lr $1,10,100,150,200,300\cdot s_t$: 0.6, 8.2, 22.9, 24.0, 24.3, diverged (warmup); 0.8, 9.1, diverged, diverged, diverged, diverged (none) | [main:427-432] |

- Factored vs unfactored: "Results were similar in all tested cases", (A) vs (C), (H) vs (J) [main:217].
- No momentum: similar with warmup, much worse without ((A) vs (B)) [main:227-229].
- Slow decay $\beta_2=0.999$ stable only with warmup; fast decay $0.9$ has convergence problems [main:241, main:254-264].
- Update clipping $d=1$ "significantly ameliorated" the no-warmup instability; $d=2$ did not [main:304]. Clipping did not significantly affect warmup runs [main:304].
- Schedule $1-t^{-0.5}$ maintained both stability and convergence; with clipping similar to constant high $\beta_2$ with clipping, (H) vs (N) [main:441].
- Relative step size, embedding scales (Adam / Adafactor BLEU): [main:522-524]: ($1/\sqrt{d_\mathrm{model}}$, $\times\sqrt{d_\mathrm{model}}$) 26.4 / 26.6; (1, 1) 25.8 / 26.4; ($1/\sqrt{d_\mathrm{model}}$, 1) 24.2 / 25.4; 50,000 steps, batch 16,384 tokens, Adam with Vaswani et al.'s hyperparameters, Adafactor with the box 4.5 [main:508].
- Authors' summary: rows (J) and (N) "attain comparable convergence and stability results to Adam with momentum" [main:558]; SGD "poorer and less stable ... highly dependent on choice of learning rate" [main:560].
- Seeds: not stated in the TeX. "It is not clear whether relative step size has an effect on stability, since the step sizes used in the experiments are not directly comparable" [main:556].

## 8. Reference code pointers

"Code for running Adafactor is available in the open-source Tensor2Tensor library" [main:566]. A preliminary version of the factored method is in Appendix D of Shazeer et al. (2017) [main:214]. Pseudocode in the paper: Algorithms `alg:adam`, `alg:adam-factored-matrix`, `alg:adam_equivalent`, `alg:adafactor-matrix`, `alg:adafactor-vector`, `alg:adafactor-hp` (4.1-4.5, exact).

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

- VERIFIED (text vs table): the No Momentum paragraph reports "BLEU = 23.6 vs. 23.4" for (A) vs (B), second-to-last column [main:227]; Table `tab:results` gives 25.6 and 25.4 for those cells [main:405-406].
- VERIFIED (text vs table): "Rows (J) and (N) demonstrate algorithms with sub-linear additional memory requirements" [main:558]; the Factored column of row (N) is empty (row (J) says "yes") [main:422, main:417], so (N) is Adam-style unfactored, not sublinear.
- VERIFIED (terminology): the results paragraph credits "gradient clipping (H)" [main:556]; row (H) is update clipping $d=1$ [main:415] and Section 7 distinguishes update clipping from gradient clipping [main:301].
- VERIFIED (dead code): TeX after `\end{document}` [main:574] holds two further algorithm boxes (horizon exponent $c$, "ClipNorm") that are not rendered: the vector box [main:578-588] and the matrix box [main:593-603] both apply ClipNorm to $x_{t-1}/\sqrt{v_t}$ (the parameter, not the gradient) [main:584, main:599], and their labels duplicate the live ones [main:479, main:205]. Not part of the paper; do not cite.
- SUSPECTED: the matrix box [main:449-459] gives no initial $R_0,C_0$ and the vector box no $\hat V_0$; both rely on $\hat\beta_{2,1}=0$ [main:449, main:468] to make them irrelevant. Consistent, but stated only in the inputs line.
- Observation (no paper claim contradicted; audit adafactor-9a-6): $\epsilon_1$ enters the factored sums [main:454-455], so the factored $\hat V_t$ is not "$\hat V_t$ of the unfactored recursion plus $\epsilon_1$" for non-rank-1 $G_t^2$; the paper does not discuss this (it only calls $\epsilon_1$ a division-by-zero guard in a TeX comment, [main:484]). Example computed by us: $G^2=[[1,4],[9,2]]$, $\epsilon_1=0.5$: $\hat V(G^2+\epsilon_1)-\hat V(G^2)$ has entries 0.54 and 0.46, not 0.5. At $G=0$ it is exact: $R_i=m\epsilon_1$, $C_j=n\epsilon_1$, $\hat V=\epsilon_1$.
- SUSPECTED (proof gap, not a wrong result): the Lemma's proof only sets derivatives to zero [main:181-186]; that the stationary point is a global minimum (the objective is convex in $(\log R,\log S)$) is not said.
- SUSPECTED: the unbiasedness argument needs $\mathbb E[g_i^2]-\mathbb E[g_t^2]$ "sufficiently small" with no quantitative bound [main:375], while the paper's motivation (out-of-date second moments, [main:243]) is the non-stationary regime.

### 9b. Discrepancies with our files

- Engine: `update_norms.ADAFACTOR` is `Clipped(Elementwise(power=2, moment="factored"), 1.0)`: the factored $R_tC_t/1^\top R_t$ [main:454-456] with clipping $d=1$ [main:458], executed; the relative step [main:452] is `relative.Relative(ADAFACTOR.transform, normalised=False)`, its $\epsilon_2$ floor in units of the initial RMS. `tests/test_calculus.py` `TABLE["adafactor"]` encodes the width exponents with $\epsilon_1$ on $g^2$.
- $\epsilon_1$ placement agrees: `claims/calculus.py` `moment_estimator_damping` puts it on $G_t^2$ before the statistics [main:454-455, main:472] and says the factored estimator is not $\hat V_t+\epsilon_1$ (for vectors the two coincide, the EMA weights summing to 1 [main:375-383]; for matrices see 9a). Its meaning differs: the paper's $10^{-30}$ is a division-by-zero guard [main:484], the engine scales $\epsilon_1$ as $g^2$ (`tests/references.py` `ADAFACTOR_HP`).
- O(1) entries of the factored step are a stated heuristic (`calculus.FACTORED_SECOND_MOMENT`), exact for a rank-one gradient ($\hat V=V$ [main:189]); `claims/calculus.py` `adam_step_bound` does not cover the factored estimator. Check (ours, numpy, $n=64$): $G=I_n$ gives $U_{ii}=\sqrt n=8$ with $\mathrm{RMS}(U)=1$, so clipping does not catch large entries.
- Relative step: with CLT initialisation $\mathrm{RMS}(X)=\Theta(\mathrm{fan\_in}^{-1/2})$, so a hidden matrix needs $\rho_t\propto\mathrm{fan\_in}^{-1/2}$ for an aligned entry update $\Theta(1/\mathrm{fan\_in})$; the box's one $\rho_t$ for every parameter [main:487] is a choice at one width (`ADAFACTOR_HP` relative_step). Below $\mathrm{RMS}=\epsilon_2=10^{-3}$ the paper's floor makes the step absolute [main:445, main:485]; the engine's relative floor does not.
- The box against the shipped one (`ADAFACTOR_BOX`): no momentum [main:223], where the engine runs the group's $\beta_1$ momentum before the normalisation (so it clips $\hat m/\sqrt V$, not the unfiltered $U_t$ [main:457]); $\hat\beta_{2,t}=1-t^{-0.8}$ [main:488], where the engine holds $\beta_2$ fixed per run with Adam's bias correction (`calculus.Elementwise.memory_class`). Neither duration rule is derived in the paper.
- No weight decay in the paper; the Lion paper's Adafactor baselines add it (`lion.md` [L:1015-1017, L:1566-1569]). `docs/papers/scaling_exponents.md:143` records the Optax Adafactor defaults of another paper (beta2 0.8, eps 1e-30, update clipping 1.0, parameter scaling on), not this paper's box 4.5.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted, trailing TeX comments dropped); `% [prefix:N]` is the source line number, not TeX.

`adafactor/main.tex`:

```tex
\STATE \textbf{Inputs:} initial point $x_0$, step sizes $\{\alpha_t\}_{t=1}^T$, first moment decay $\beta_1$, second moment decay $\beta_2$, regularization constant $\epsilon$ % [main:122]
\STATE $g_t = \nabla f_t(x_{t-1})$ % [main:125]
\STATE $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$ % [main:126]
\STATE $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$ % [main:127]
\STATE $\hat{m}_t = m_t / (1 - \beta_1^t)$ % [main:128]
\STATE $\hat{v}_t = v_t / (1 - \beta_2^t)$ % [main:129]
\STATE $x_t = x_{t-1} - \alpha_t \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)$ % [main:130]
\STATE \textbf{Inputs:} initial point $X_0 \in \mathbb{R}^{n \times m}$, step sizes $\{\alpha_t\}_{t=1}^T$, second moment decay $\beta_2$, regularization constant $\epsilon$ % [main:194]
\STATE Initialize $R_0 = 0$ and $C_0 = 0$ % [main:195]
\FOR{$t = 1$ \TO $T$} % [main:196]
\STATE $G_t = \nabla f_t(X_{t-1})$ % [main:197]
\STATE $R_t = \beta_2 R_{t-1} + (1 - \beta_2) (G_t^2) 1_m$ % [main:198]
\STATE $C_t = \beta_2 C_{t-1} + (1 - \beta_2) 1_n^\top (G_t^2)$ % [main:199]
\STATE $\hat{V}_t = (R_t C_t / 1_n^\top R_t) / (1 - \beta_2^t)$ % [main:200]
\STATE $X_t = X_{t-1} - \alpha_t G_t / (\sqrt{\hat{V}_t} + \epsilon)$ % [main:201]
Adam requires two persistent accumulators per parameter for the first and second moments of the gradients. In Section~\ref{sec:fsme}, we reduced the memory requirements of the second-moment accumulator. To remove the need for a first-moment accumulator, we simply turn momentum off by setting $\beta_1=0$. % [main:223]
For a step size schedule similar to the one used in \citet{Vaswani17Attention}, which includes a warmup period, model quality is similar without and with momentum (BLEU = 23.6 vs.\ 23.4) -- see Table~\ref{tab:results} (A) vs.\ (B), second to last column. % [main:227]
We explain the instability as follows: A slow decay rate means that our second-moment estimator is based on gradients farther in the past. If the model is evolving rapidly, this could cause the estimates to have high error, leading to smaller-than-desired or (worse) larger-than-desired updates. To check whether this is happening, we observe the root-mean-square over all parameters $x$ in a weight matrix or vector $X$ for a given timestep $t$ of the unscaled parameter update $u_{xt} = -g_{xt} / \sqrt{\hat{v}_{xt}}$. For brevity, we refer to this quantity as $\mathrm{RMS}(U_t)$: % [main:243]
\begin{equation*} % [main:245]
\begin{split} % [main:246]
\mathrm{RMS}(U_t) = \mathrm{RMS}_{x \in X}(u_{xt}) = \sqrt{\mathrm{Mean}_{x \in X}\left(\frac{(g_{xt})^2}{\hat{v}_{xt}}\right)} . % [main:247]
To remove the larger-than-desired updates described in Section \ref{sec:msupu}, we propose scaling down the updates on a weight vector or matrix $X$ whenever $\mathrm{RMS}(U_t)$ exceeds a threshold value $d$. We define the clipped unscaled update $\hat{U}_t$ as: % [main:292]
\begin{equation*} \label{eq:clip} % [main:294]
\hat{U}_t = \frac{U_t}{\max\left(1, \mathrm{RMS}(U_t)/d\right)} % [main:295]
\end{equation*} % [main:296]
We point out here that Adam already uses an increasing decay parameter if we rewrite the bias correction as a correction to $\beta_2$. To do this, we define $\hat{\beta_2}_t = \beta_2 \frac{1 - \beta_2^{t-1}}{1 - \beta_2^t}$, and we compute $\hat{v}_t$ directly in terms of $\hat{v}_{t-1}$ as follows: % [main:324]
& = \frac{\beta_2(1 - \beta_2^{t-1})}{1 - \beta_2^t}\hat{v}_{t-1} + \frac{1 - \beta_2}{1 - \beta_2^t} g_t^2 \\ % [main:330]
& = \hat{\beta_2}_t\hat{v}_{t-1} + \frac{(1 - \beta_2^t) - (\beta_2 - \beta_2^t)}{1 - \beta_2^t} g_t^2 \\ % [main:331]
& = \hat{\beta_2}_t\hat{v}_{t-1} + \left(1 - \frac{\beta_2(1 - \beta_2^{t-1})}{1 - \beta_2^t}\right) g_t^2 \\ % [main:332]
& = \hat{\beta_2}_t \hat{v}_{t-1} + (1 - \hat{\beta_2}_t) g_t^2 . % [main:333]
\STATE \textbf{Inputs:} initial point $x_0$, step sizes $\{\alpha_t\}_{t=1}^T$, first moment decay $\beta_1$, second moment decay $\beta_2$, regularization constant $\epsilon$ % [main:341]
\FOR{$t = 1$ \TO $T$} % [main:342]
\STATE $g_t = \nabla f_t(x_{t-1})$ % [main:343]
\STATE $\hat{\beta_1}_t = \beta_1 \frac{1 - \beta_1^{t-1}}{1 - \beta_1^t}$ % [main:344]
\STATE $\hat{\beta_2}_t = \beta_2 \frac{1 - \beta_2^{t-1}}{1 - \beta_2^t}$ % [main:345]
\STATE $\hat{m}_t = \hat{\beta_1}_t \hat{m}_{t-1} + (1 - \hat{\beta_1}_t) g_t$ % [main:346]
\STATE $\hat{v}_t = \hat{\beta_2}_t \hat{v}_{t-1} + (1 - \hat{\beta_2}_t) g_t^2$ % [main:347]
\STATE $x_t = x_{t-1} - \alpha_t \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)$ % [main:348]
Alternatively, we propose the family of schedules $$\hat{\beta_2}_t = 1 - \frac{1}{t^c}, \quad t \ge 1$$ parameterized by a scalar $c > 0$ controlling the rate of increase. % [main:363]
which completes the argument. We remark that this proof in fact goes through for any schedule for which $\hat{\beta_2}_1 = 0$. % [main:383]
for all $i \ge 1$. Using the standard result that for a sequence $0 \le a_n < 1$, the infinite product $\prod_n (1 - a_n)$ converges to a nonzero value iff the series $\sum_n a_n$ converges, we see that the limit above will be 0 iff the series $\sum_{j=2}^\infty 1/j^c$ diverges, which is only true for $c \le 1$. Hence the decay parameter must not increase too fast, as otherwise past gradients will maintain a weight bounded away from 0 for the full duration of training. In the special case where $c=1$, we note that $v_t = \sum_{i=1}^t g_i^2 / t$ reduces to a simple arithmetic moving average of the history of squared gradients. % [main:390]
\caption{BLEU scores for Transformer on WMT '14 En $\rightarrow$ De translation task (higher is better). Each optimization scheme was tested with and without a warmup period. For the tests with warmup, $s_t = \min(10^{-6}\cdot t, \frac{1}{\sqrt{t}})$. For the tests without warmup, $s_t = \min(10^{-2}, \frac{1}{\sqrt{t}})$.} % [main:394]
(A)& & 0 & $\beta_2=0.999$ & & \multirow{2}{*}{$\alpha_t=0.1 \cdot s_t$} & 25.6& 0.1 \\ % [main:405]
(B)& & $0.9$ & $\beta_2=0.999$ & & & 25.4 & 23.1 \\ % [main:406]
(C)& yes & 0 & $\beta_2=0.999$ & & \multirow{3}{*}{$\alpha_t=0.1 \cdot s_t$} & 25.4 & 0.2 \\ % [main:408]
(D)& use row-mean & 0 & $\beta_2=0.999$ & & & 25.2 & 0.3 \\ % [main:409]
(E)& use col-mean & 0 & $\beta_2=0.999$ & & & 0.3 & 0.5 \\ % [main:410]
(F) & & 0 & $\beta_2=0.99$ & & \multirow{2}{*}{$\alpha_t=0.1 \cdot s_t$} & 25.0 & 0.4 \\ % [main:412]
(G)& & 0 & $\beta_2=0.9$ & & & 18.4 & 15.6 \\ % [main:413]
(H)& & 0 & $\beta_2=0.999$ & $1.0$ & & 25.4 & 21.5 \\ % [main:415]
(I)& & 0 & $\beta_2=0.999$ & $2.0$ & & 25.7 & 0.2 \\ % [main:416]
(J)& yes & 0 & $\beta_2=0.999$ & $1.0$ & & 25.6 & 22.4 \\ % [main:417]
(K)& & 0 & $1-t^{-0.5}$ & &\multirow{4}{*}{$\alpha_t=0.1 \cdot s_t$} & 25.6 & 21.1 \\ % [main:419]
(L)& & 0 & $1-t^{-0.8}$ & & & 25.6 & 0.1 \\ % [main:420]
(M)& & 0 & $1-t^{-1.0}$ & & & 25.4 & 0.1 \\ % [main:421]
(N)& & 0 & $1-t^{-0.8}$ & $1.0$ & & \textbf{25.9} & 22.4 \\ % [main:422]
(O)&yes & 0 & $1-t^{-0.8}$ & $1.0$ & \multirow{2}{*}{$\rho_t=s_t$} & 25.0 & 25.5 \\ % [main:424]
(P)&yes & 0.9 & $1-t^{-0.8}$ & $1.0$ & & 24.9 & 25.3 \\ % [main:425]
\multirow{6}{*}{(Q)} & \multicolumn{4}{c}{SGD} & $lr=1 \cdot s_t$ & 0.6 & 0.8\\ % [main:427]
& \multicolumn{4}{c}{SGD} &$lr=10 \cdot s_t$ & 8.2 & 9.1\\ % [main:428]
& \multicolumn{4}{c}{SGD} &$lr=100 \cdot s_t$ & 22.9 & diverged \\ % [main:429]
& \multicolumn{4}{c}{SGD} &$lr=150 \cdot s_t$ & 24.0 & diverged \\ % [main:430]
& \multicolumn{4}{c}{SGD} &$lr=200 \cdot s_t$ & 24.3 & diverged \\ % [main:431]
& \multicolumn{4}{c}{SGD} &$lr=300 \cdot s_t$ & diverged & diverged\\ % [main:432]
Instead of defining the optimization algorithm in terms of absolute step sizes $\{\alpha_t\}_{t=1}^T$, we propose defining the optimization algorithm in terms of relative step sizes $\{\rho_t\}_{t=1}^T$, which get multiplied by the scale of the parameters. We define the scale of a parameter vector or matrix as the root-mean-square of its components, lower-bounded by a small constant $\epsilon_2$. The reason for this lower bound is to allow zero-initialized parameters to escape 0. Combining this with the other proposals in this paper gives the Adafactor algorithm defined in Algorithms \ref{alg:adafactor-matrix} and \ref{alg:adafactor-vector}. Proposed hyperparameters for Adafactor are listed in Algorithm \ref{alg:adafactor-hp}. % [main:445]
\STATE \textbf{Inputs:} initial point $X_0 \in \mathbb{R}^{n \times m}$, relative step sizes $\{\rho_t\}_{t=1}^T$, second moment decay $\{\hat{\beta_2}_t\}_{t=1}^T$ such that $\hat{\beta_2}_1=0$, regularization constants $\epsilon_1$ and $\epsilon_2$, clipping threshold $d$ % [main:449]
\FOR{$t = 1$ \TO $T$} % [main:451]
\STATE $\alpha_t = \max\left(\epsilon_2, \mathrm{RMS}(X_{t-1})\right) \rho_t$ % [main:452]
\STATE $G_t = \nabla f_t(X_{t-1})$ % [main:453]
\STATE $R_t = \hat{\beta_2}_t R_{t-1} + (1 - \hat{\beta_2}_t) (G_t^2 + \epsilon_1 1_n 1_m^\top) 1_m$ % [main:454]
\STATE $C_t = \hat{\beta_2}_t C_{t-1} + (1 - \hat{\beta_2}_t) 1_n^\top (G_t^2 + \epsilon_1 1_n 1_m^\top)$ % [main:455]
\STATE $\hat{V}_t = R_t C_t / 1_n^\top R_t$ % [main:456]
\STATE $U_t = G_t / \sqrt{\hat{V}_t}$ % [main:457]
\STATE $\hat{U}_t = U_t / \max\left(1, \mathrm{RMS}(U_t)/d\right)$ % [main:458]
\STATE $X_t = X_{t-1} - \alpha_t \hat{U}_t$ % [main:459]
\STATE \textbf{Inputs:} initial point $X_0 \in \mathbb{R}^{n}$, relative step sizes $\{\rho_t\}_{t=1}^T$, second moment decay $\{\hat{\beta_2}_t\}_{t=1}^T$ such that $\hat{\beta_2}_1=0$, regularization constants $\epsilon_1$ and $\epsilon_2$, clipping threshold $d$ % [main:468]
\FOR{$t = 1$ \TO $T$} % [main:469]
\STATE $\alpha_t = \max\left(\epsilon_2, \mathrm{RMS}(X_{t-1})\right) \rho_t$ % [main:470]
\STATE $G_t = \nabla f_t(X_{t-1})$ % [main:471]
\STATE $\hat{V}_t = \hat{\beta_2}_t \hat{V}_{t-1} + (1 - \hat{\beta_2}_t) (G_t^2 + \epsilon_11_{n})$ % [main:472]
\STATE $U_t = G_t / \sqrt{\hat{V}_t}$ % [main:473]
\STATE $\hat{U}_t = U_t / \max\left(1, \mathrm{RMS}(U_t)/d\right)$ % [main:474]
\STATE $X_t = X_{t-1} - \alpha_t \hat{U}_t$ % [main:475]
\STATE $\epsilon_1 = 10^{-30}$ \\ % [main:484]
\STATE $\epsilon_2 = 10^{-3}$ \\ % [main:485]
\STATE $d = 1$ \\ % [main:486]
\STATE $\rho_t = \min\left(10^{-2}, \frac{1}{\sqrt{t}}\right)$ \\ % [main:487]
\STATE $\hat{\beta_2}_t = 1-t^{-0.8}$ \\ % [main:488]
$\frac{1}{\sqrt{d_\mathrm{model}}}$ & $\sqrt{d_{model}}$ & 26.4 & \textbf{26.6} \\ % [main:522]
$1$ & $1$ & 25.8 & 26.4 \\ % [main:523]
$\frac{1}{\sqrt{d_\mathrm{model}}}$ & $1$ & 24.2 & 25.4 \\ % [main:524]
Models were trained for 100,000 steps. Each training batch contained sentence pairs containing approximately 4,096 tokens in the input and 4,096 tokens in the target sentences. These batches are about 8 times smaller than the ones used by \citet{Vaswani17Attention}. This causes our results to be slightly worse, but significantly speeds up training times (less than two hours each on one Google TPU v2). % [main:545]
In one set of experiments, we followed a similar step size schedule as \citet{Vaswani17Attention} consisting of a linear warmup followed by inverse-square root decay, given by $\alpha_t=0.1\cdot \min(10^{-6}\cdot t, \frac{1}{\sqrt{t}})$. In order to test training stability, we ran a second set of experiments where the initial warmup was replaced by a flat learning rate: $\alpha_t=0.1\cdot \min(10^{-2}, \frac{1}{\sqrt{t}})$. For the experiments with relative step sizes, we used schedules $\rho_t=\min(10^{-6}\cdot t, \frac{1}{\sqrt{t}})$ and $\rho_t=\min(10^{-2}, \frac{1}{\sqrt{t}})$. % [main:547]
Without warmup, the baseline (A) becomes unstable. The instability is relieved by any of momentum (B), fast decay (G), variable decay (K), and gradient clipping (H). It is not clear whether relative step size has an affect on stability, since the step sizes used in the experiments are not directly comparable. % [main:556]
Rows (J) and (N) demonstrate algorithms with sub-linear additional memory requirements which attain comparable convergence and stability results to Adam with momentum. % [main:558]
\section*{Acknowledgements} Thanks to \L{}ukasz Kaiser, the Tensor2Tensor team and~the open-source community for helping test and debug Adafactor. Also thanks to Geoffrey Hinton, who asserted that training works well if the magnitudes of parameter updates are about $10^{-2}$ to $10^{-3}$ times the magnitude of the parameters. % [main:569]
```
