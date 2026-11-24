# MARS: Unleashing the Power of Variance Reduction for Training Large Models
arXiv 2411.10438v4 · Huizhuo Yuan, Yifeng Liu, Shuang Wu, Xun Zhou, Quanquan Gu · source: references/papers/mars/main.tex (the only content file; `\method` = MARS, `\methodap` = MARS-approx [L:32])

Anchor convention: `[L:N]` = `[tex: main.tex:N]`, relative to `references/papers/mars/`. Paper labels are given as `label`. Lines starting with `%` are commented out and not transcribed.

## 1. Scope and setting

- Optimizer paper: a framework that combines a preconditioned update with a scaled STORM variance-reduced momentum, with three instances MARS-AdamW, MARS-Lion, MARS-Shampoo [L:97, L:117-119, L:372].
- Experiments: GPT-2 small / medium / large (125M / 355M / 770M) on OpenWebText (nanoGPT, no biases, GeLU, dropout 0) [L:680-683]; GPT-2 small and XL (1.5B) on FineWeb-Edu 100B [L:1888]; ResNet-18 on CIFAR-10 / -100 [L:1950]. Main results use MARS-approx [L:677 footnote].
- Scaling axes studied: model size, one batch-size sweep (240 / 480 / 960), learning-rate schedule (cosine, constant, WSD) [L:2069, L:2087, L:2105]. No parameterization or width / depth / duration transfer rule.
- Proved vs empirical: Theorems `thm:no-weight-decay` and `thm:weight-decay` (time-varying $\beta_{1,t},\beta_{2,t}$, not the constants used in practice [L:808]); everything else is empirical.

## 2. Notation and definitions

- $F(x)=\mathbb E_\xi[f(x,\xi)]$; unbiased gradient oracle $\mathbb E[\nabla f(x,\xi)]=\nabla F(x)$ [L:132-137]. $x_t$ parameters, $\xi_t$ independent data; $\xi_t$ and $\xi_{t-1}$ give different gradients "for the same parameter $x_t$" [L:125].
- STORM [L:164-172]: $m_t=\beta_1m_{t-1}+(1-\beta_1)\nabla f(x_t,\xi_t)+\beta_1(\nabla f(x_t,\xi_t)-\nabla f(x_{t-1},\xi_t))$; EMA form with "gradient correction" $\frac{\beta_1}{1-\beta_1}(\nabla f(x_t,\xi_t)-\nabla f(x_{t-1},\xi_t))$ [L:175-191]. SPIDER recursion [L:154-157].
- Online mirror descent step with preconditioner $H_t\in\mathbb R^{d\times d}$: $x_{t+1}=\arg\min_x\{\eta_t\langle m_t,x\rangle+\frac12\|x-x_t\|_{H_t}^2\}$ [L:220-229].
- Scaled correction [L:269-276]: $c_t=\nabla f(x_t,\xi_t)+\gamma_t\frac{\beta_1}{1-\beta_1}(\nabla f(x_t,\xi_t)-\nabla f(x_{t-1},\xi_t))$ [L:272]; $\gamma_t=1$ recovers STORM, $\gamma_t=0$ the stochastic gradient [L:276].
- Clip [L:280-283]: $\tilde c_t=\mathrm{Clip}(c_t,1)=c_t/\|c_t\|_2$ if $\|c_t\|_2>1$, else $c_t$. Clipping-by-norm on the intermediate estimator $c_t$, contrasted with Sophia's clipping-by-value on the preconditioned gradient [L:285].
- AdaGrad $[H_t]_{ii}=\sqrt{\sum_\tau[\nabla f(x_\tau,\xi_\tau)]_i^2}$ [L:353]; Adam as EMA $[H_t]_{ii}=\beta[H_{t-1}]_{ii}+(1-\beta)[\nabla f(x_t,\xi_t)]_i^2$ [L:357] with $[x_{t+1}]_i=[x_t]_i-\eta[m_t]_i/[H_t]_{ii}$ [L:360].

## 3. Assumptions (for the theorems) [L:772-808]

- `assum:variance` (bounded variance): $\mathbb E\|\nabla f(x,\xi)-\nabla F(x)\|_2^2\le\sigma^2$ [L:774-777].
- `assum:L-smooth`: for every $\xi$, $\|\nabla f(x,\xi)-\nabla f(y,\xi)\|_2\le L\|x-y\|_2$ [L:787-790].
- `assum:H-bound`: there is $\rho>0$ with $H_t\succ\rho I$ for all $t>0$ [L:802]. Remark: "implicitly satisfied by the instantiations of MARS since we add a small $\epsilon$" [L:805].
- Theorem `thm:weight-decay` additionally assumes $\|x_t\|_2\le D$ [L:826].
- "For theoretical analysis, it is necessary to consider time-varying parameters $\beta_{1,t}$ and $\beta_{2,t}$. However, in practice, these parameters are typically set as constants" [L:808].

## 4. Rules / parameterization tables

### 4.1 MARS, Algorithm `varga_meta` [L:289-302]
Input $x_0,\beta_1,\{\gamma_t\},\{\eta_t\}$; $m_0=0$, $x_1=x_0$. For $t=1..n$: sample $\xi_t$; $c_t=\nabla f(x_t,\xi_t)+\gamma_t\frac{\beta_1}{1-\beta_1}(\nabla f(x_t,\xi_t)-\nabla f(x_{t-1},\xi_t))$ [L:296]; clip: if $\|c_t\|_2>1$ then $\tilde c_t=c_t/\|c_t\|_2$ else $\tilde c_t=c_t$ [L:297]; $m_t=\beta_1m_{t-1}+(1-\beta_1)\tilde c_t$ [L:298]; $x_{t+1}=\arg\min_x\{\eta_t\langle m_t,x\rangle+\frac12\|x-x_t\|_{H_t}^2\}$ [L:299].

### 4.2 Exact versus approximate (Remark `exact-vs-approx`) [L:422-431]
- Exact MARS needs $\nabla f(x_{t-1},\xi_t)$: a second gradient at the previous iterate on the current batch [L:423].
- MARS-approx: $c_t\approx\nabla f(x_t,\xi_t)+\gamma_t\frac{\beta_1}{1-\beta_1}(\nabla f(x_t,\xi_t)-\nabla f(x_{t-1},\xi_{t-1}))$ [L:427]. "MARS provides only marginal improvements over MARS-approx in practice. Thus, we recommend using MARS-approx" [L:430]; main experiments use MARS-approx [L:677 footnote].
- Appendix: exact version "consistently better" on GPT-2 small and medium, "recommended" "in settings where maximizing validation accuracy is crucial" [L:1867-1870].

### 4.3 MARS-AdamW, Algorithm `adorm_alg` [L:455-473]
- Input $x_0,\lambda,\beta_1,\beta_2,\{\gamma_t\},\{\eta_t\}$; $m_0=v_0=0$, $x_1=x_0$ [L:459-460].
- $c_t$ as in 4.1 [L:462]; clip $\tilde c_t$ [L:464-465]; $m_t=\beta_1m_{t-1}+(1-\beta_1)\tilde c_t$ [L:467]; $v_t=\beta_2v_{t-1}+(1-\beta_2)\tilde c_t^2$ [L:468]; $\hat m_t=m_t/(1-\beta_1^t)$, $\hat v_t=v_t/(1-\beta_2^t)$ [L:469]; $x_{t+1}=x_t-\eta_t\big(\hat m_t/(\sqrt{\hat v_t}+\epsilon)+\lambda x_t\big)$ [L:470].
- AdamW as mirror descent: $H_t:=\sqrt{\mathrm{diag}(v_t)}\cdot\frac{1-\beta_1^t}{\sqrt{1-\beta_2^t}}$ [L:388]; "the same definitions for $H_t$, $\epsilon$, and weight decay as those specified in AdamW" [L:391].
- Text version of the moments: $c_t$ [L:394-401], $m_t=\beta_1m_{t-1}+(1-\beta_1)c_t$ [L:403], $v_t=\beta_2v_{t-1}+(1-\beta_2)c_t^2$ [L:405]; "$v_t$ as the EMA of $c_t^2$" rather than of the squared stochastic gradient, "crucial for accommodating the right scale of updates on a coordinate-wise basis" [L:392, L:414-415].
- $\gamma_t=0$ reduces to AdamW; $\gamma_t=1$ aligns $m_t$ with STORM; "in practice, $\gamma_t$ is often set between $0$ and $1$" [L:407, L:409]. Clipping is "at Line 5" [L:409].

### 4.4 MARS-Lion, Algorithm `varga-lion` [L:493-508]
- Lion as stated: $m_t=\beta_1u_t+(1-\beta_1)\nabla f(x_t,\xi_t)$ [L:481], $u_{t+1}=\beta_2u_t+(1-\beta_2)\nabla f(x_t,\xi_t)$ [L:483], $x_{t+1}=x_t-\eta_t(\mathrm{sign}(m_t)+\lambda x_t)$ [L:485]; $H_t:=\sqrt{\mathrm{diag}(m_t^2)}$ [L:489].
- Algorithm: input $x_0,\lambda,\beta_1,\{\gamma_t\},\{\eta_t\}$ (one $\beta$) [L:497]; $c_t$ as in 4.1 [L:500]; clip [L:502-503]; $m_t=\beta_1m_{t-1}+(1-\beta_1)\tilde c_t$ [L:504]; $x_{t+1}=x_t-\eta_t(\mathrm{sign}(m_t)+\lambda x_t)$ [L:505].
- Lion as a special case (Lemma `lem:momentum_lion` [L:513-528]; mapping [L:529-542]): Lion's two-EMA momentum is $m_t=\beta_2m_{t-1}+(1-\beta_2)\nabla f(x_t,\xi_t)+(\beta_2-\beta_1)(\nabla f(x_t,\xi_t)-\nabla f(x_{t-1},\xi_{t-1}))$ [L:531-533]; MARS with $\beta_1\leftrightarrow\beta_2$ swapped and $\gamma_t=(\beta_2-\beta_1)/\beta_2$ gives the same with $\xi_t$ in place of $\xi_{t-1}$ in the second gradient [L:535-541]; "ignoring the gradient clipping" Lion is a special case of MARS-Lion with the approximate gradient [L:542].

### 4.5 MARS-Shampoo, Algorithm `VARGA_Shampoo` [L:578-591]
- Shampoo as stated: $L_t=L_{t-1}+M_tM_t^\top$, $R_t=R_{t-1}+M_t^\top M_t$, $x_{t+1}=x_t-\eta_tL_t^{-1/4}M_tR_t^{-1/4}$ with $M_t:=\nabla f_t(x_t,\xi_t)\in\mathbb R^{m\times n}$ [L:547-558]; with EMA in place of sums, simplified to $x_{t+1}=x_t-\eta_t(M_tM_t^\top)^{-1/4}M_t(M_t^\top M_t)^{-1/4}$ [L:565-569], equal to $x_{t+1}=x_t-\eta_tU_tV_t^\top$ with $U_t,\Sigma_t,V_t=\mathrm{SVD}(M_t)$ [L:572-574]. Eigenspace preconditioning for "any matrix-shaped update" [L:576].
- Algorithm: input $x_0,\lambda,\beta_1,\{\gamma_t\},\{\eta_t\}$ [L:582]; $c_t$ as in 4.1 [L:585]; $m_t=\beta_1m_{t-1}+(1-\beta_1)c_t$ [L:586]; $U_t,\Sigma_t,V_t=\mathrm{SVD}(m_t)$ [L:587]; $x_{t+1}=x_t-\eta_t(U_tV_t^\top+\lambda x_t)$ [L:588]. Any of the four SVD / sketching / Newton / Newton-Schulz approaches is allowed [L:593-594].
- Muon as a special case [L:597-638]: Muon's momentum $u_t=\mu u_{t-1}+\nabla f(x_t,\xi_t)$, $m_t=\mu u_t+\nabla f(x_t,\xi_t)$ [L:599-601], $x_{t+1}=x_t-\eta_t(\mathrm{NewtonSchulz}(m_t)+\lambda x_t)$ [L:603-605], equals $m_t=\mu m_{t-1}+\nabla f(x_t,\xi_t)+\mu(\nabla f(x_t,\xi_t)-\nabla f(x_{t-1},\xi_{t-1}))$ [L:609-612] (Lemma `lem:momentum` [L:1259-1270]); MARS with $\beta_1=\mu$, $\gamma_t=1-\mu$ gives $m_t/(1-\mu)$ of the same form with $\xi_t$ in both gradients [L:614-638].
- Adan [L:433-453]: with $\beta_2=\beta_1$ Adan's momentum is a special case of MARS-approx with $\gamma_t=1-\beta_1$ [L:443-452]. Nesterov [L:753-765].

### 4.6 Defaults and tuned values
| Quantity | Value | Anchor |
|---|---|---|
| $\gamma_t$ | constant 0.025 for all MARS experiments (best of constant and linearly changing schedules on GPT-2 small) | [L:2057, L:2175] |
| $(\beta_1,\beta_2)$, MARS-AdamW | (0.95, 0.99) for small / medium / large | [L:2190] |
| $(\beta_1,\beta_2)$, AdamW baseline | (0.9, 0.95) | [L:2190] |
| Muon momentum $\mu$ | 0.95 | [L:2175] |
| Max learning rate, small / medium / large | AdamW 6e-4 / 3e-4 / 2e-4; Muon 2e-2 / 1e-2 / 6.67e-3; MARS-AdamW 6e-3 / 3e-3 / 2e-3 | [L:2184-2186] |
| Min learning rate, small / medium / large | 3e-5 / 6e-5 / 1e-5 (all three optimizers) | [L:2187-2189] |
| Learning-rate grid | $\{1e{-4},1.5e{-4},3e{-4},6e{-4},1e{-3},1.5e{-3},3e{-3},6e{-3}\}$ | [L:2119] |
| Weight-decay grid | $\{1e{-1},1e{-2},1e{-3}\}$; the selected value is not stated | [L:2119] |
| Steps / batch / context | 100,000 steps; total batch 480; context 1024 | [L:2156-2158] |
| Gradient clipping threshold | 1.0 | [L:2159] |
| Schedule | cosine; warm-up 2000 steps; dropout 0.0; base seed 5000 | [L:2160-2163] |
| CIFAR | MARS $(\beta_1,\beta_2)=(0.95,0.99)$, $\gamma=0.025$; AdamW / Muon $\beta_1=0.9$, $\beta_2\in\{0.99,0.999\}$; Lion $\beta_1=0.9$; lr grid $\{10^{-5},\dots,10^0\}$, wd grid $\{0,\dots,1.0\}$ | [L:1950] |
| FineWeb-Edu 100B | XL (1.5B) uses the learning rates of GPT-2 large | [L:1888] |
| Batch-size study | 240 / 480 / 960 on GPT-2 small, 80,000 steps, other hyperparameters as the main runs | [L:2105-2110] |

Not stated in the TeX: $\epsilon$ (no numeric value anywhere), the selected weight decay, MARS-Lion and MARS-Shampoo hyperparameters for the GPT-2 runs, the selected Lion learning rates, seeds beyond "base seed 5000". How vectors (norms, biases, embeddings, output head) are treated is not stated: the framework applies to any $x\in\mathbb R^d$ [L:132-137], and MARS-Shampoo is for "any matrix-shaped update" [L:576]; no 1D-parameter or embedding rule is given.

No lr, $\epsilon$, $\beta$, $\gamma$ or weight-decay scaling rule with width, depth, batch size or duration is stated; the learning rate falls with model size by hand-picked values [L:2184-2186].

## 5. Theorems, lemmas, propositions, corollaries

**Lemma `lem:momentum_lion`** [L:513-528]: for $m_t=b_1u_t+b_2g_t$, $u_{t+1}=a_1u_t+a_2g_t$, the updates are equivalent to $m_t=a_1m_{t-1}+(b_1a_2-a_1b_2+b_2)g_t+(a_1b_2-b_1a_2)(g_t-g_{t-1})$.

**Lemma `lem:momentum`** [L:1259-1270]: for $u_t=a_1u_{t-1}+a_2g_t$, $m_t=b_1u_t+b_2g_t$: $m_t=a_1m_{t-1}+(b_1a_2-a_1b_2+b_2)g_t+a_1b_2(g_t-g_{t-1})$.

**Control-variate $\gamma^*$** [L:305-337]: with $X=(1-\beta)\nabla f(x_{t+1},\xi_{t+1})$, $Y=\beta[\nabla f(x_{t+1},\xi_{t+1})-\nabla f(x_t,\xi_{t+1})]$, $Z_t=m_t-\nabla F(x_t)$, $U:=X-\mathbb E[X]+Z_t$ [L:320-324]: $\gamma^*=1-\frac{\mathbb E[UY]+\mathrm{Var}(Y)}{\mathbb E[Y^2]}$ [L:328], and $\mathbb E[U+(\gamma^*Y-\mathbb E Y)]^2=\mathbb E[U+(Y-\mathbb EY)]^2-\frac{(\mathbb E[UY]+\mathrm{Var}(Y))^2}{\mathbb E[Y^2]}$ [L:333-335]. The classical control variate optimum is $\gamma=\mathbb E[(X-\mathbb EX)(Y-\mathbb EY)]/\mathrm{Var}(Y)$ [L:310-316].

**Theorem `thm:no-weight-decay`** [L:809-824], Algorithm `varga_meta`, Assumptions `assum:variance`, `assum:L-smooth`, `assum:H-bound`: with $\eta_t=(s+t)^{-1/3}$, $s\ge8L^3/\rho^3$, $c\ge32L^2\rho^{-2}+1$, $\beta_{1,t+1}=1-c\eta_t^2$, $\beta_{2,t+1}=1-\eta_t^6$, for all $T\ge s$:
$\frac1T\sum_{t=1}^T\mathbb E\|\nabla F(x_t)-m_t\|_2^2\le\big(2\rho G+\frac{\rho c^2\sigma^2}{4L^2}\log(s+T)\big)T^{-2/3}-\frac{\rho^2\sum_tM_{t+1}}{8L^2T^{1/3}}$ and
$\frac1T\sum_{t=1}^T\frac1{\eta_t}\mathbb E\|x_{t+1}-x_t\|_2^2\le\big(\frac{16G}{3\rho}+\frac{2c^2\sigma^2}{3L^2}\log(s+T)\big)T^{-2/3}-\frac{\sum_tM_{t+1}}{6L^2T^{1/3}}$,
with $G=F(x_1)-\min_xF(x)+\frac{\rho s^{1/3}\sigma^2}{16L^2}$ and $M_{t+1}$ from `eq:M_value` [L:811-823].

**Theorem `thm:weight-decay`** [L:826-835], Algorithm `adorm_alg`, same assumptions and $\|x_t\|_2\le D$: same $\eta_t,\beta_{1,t+1},\beta_{2,t+1}$, $s\ge\max(8L^3/\rho^3,64\lambda^3)$; bounds $\frac1T\sum\mathbb E\|\nabla F(x_t)-m_t\|_2^2\le\big(2\rho(G+\lambda D^2\log(s+T))+\frac{\rho c^2\sigma^2}{4L^2}\log(s+T)\big)T^{-2/3}-\frac{\rho^2\sum M_{t+1}}{16L^2T^{1/3}}$ and $\frac1T\sum\frac1{\eta_t}\mathbb E\|x_{t+1}-x_t\|_2^2\le\big(\frac{16(G+\lambda D^2\log(s+T))}{\rho}+\frac{2c^2\sigma^2}{L^2}\log(s+T)\big)T^{-2/3}-\frac{\sum M_{t+1}}{L^2T^{1/3}}$, with $G=F(x_1)-\min F+\frac\lambda2D^2(1+\epsilon)+\frac{\rho s^{1/3}\sigma^2}{16L^2}$ [L:828-835].

Paper's reading: "The theorems above guarantee the convergence rate of $O(\log(T)/T^{1/3})$"; weight decay "may result in slower convergence" but performs better in practice; $M_{t+1}\ge0$ always and $M_{t+1}=0$ when $\gamma_{t+1}=1$, so convergence is faster with a flexible $\gamma_t$ schedule [L:837-838]. Headline: "$O(T^{-1/3})$, outperforming the $O(T^{-1/4})$ rate attainable by AdamW" [L:341]; SGD needs $O(\varepsilon^{-4})$, STORM $O(\varepsilon^{-3})$ [L:142-145, L:193].

**Lemma `lem:recursion`** [L:850-890] (Algorithm `varga_meta`, `assum:variance`, `assum:L-smooth`, $1\ge\beta_{1,t+1}\ge0$, "approximate choice of $\gamma_{t+1}$ as in `eq:gamma_choice`"): $\mathbb E\|\nabla F(x_{t+1})-m_{t+1}\|_2^2\le\beta_{1,t+1}^2\mathbb E\|\nabla F(x_t)-m_t\|_2^2+2\beta_{1,t+1}^2L^2\mathbb E\|x_{t+1}-x_t\|_2^2+2(1-\beta_{1,t+1})^2\sigma^2-M_{t+1}$ with $M_{t+1}:=\mathbb E\|\nabla f(x_{t+1},\xi_{t+1})-\nabla f(x_t,\xi_{t+1})\|_2^2\big(A_{t+1}^2-(\beta_{1,t+1}(1-\gamma_{t+1})-A_{t+1})^2\big)$ [L:858-876], $A_{t+1}:=\frac{G_{t+1}+\beta_{1,t+1}\mathrm{tr}(\mathrm{Var}(\nabla f(x_{t+1},\xi_{t+1})-\nabla f(x_t,\xi_{t+1})))}{\mathbb E\|\nabla f(x_{t+1},\xi_{t+1})-\nabla f(x_t,\xi_{t+1})\|_2^2}$ [L:878], $G_{t+1}$ [L:882-888]. The choice `eq:gamma_choice`: $\gamma_{t+1}=1-\frac{G_{t+1}+\beta_{1,t+1}(\mathbb E\|\Delta_t\|_2^2-\|\mathbb E\Delta_t\|_2^2)}{\beta_{1,t+1}\mathbb E\|\Delta_t\|_2^2}$ [L:1544-1547].

**Lemma `lem:v_bound`** [L:842-846] (Algorithm `adorm_alg`, $0\le\beta_{2,t}\le1$): $\|\sqrt{v_t}-\sqrt{v_{t+1}}\|_\infty\le\sqrt{2(1-\beta_{2,t})}$; proof uses $\|\tilde c_t\|_2\le1$ to get $\|v_t\|_2\le1$ [L:1379-1383].

**Lemma `lem:function_value_gap_no_decay`** [L:893-898] (Algorithm `varga_meta`, `assum:L-smooth`, `assum:H-bound`, $\eta_t\le\rho/(2L)$): $F(x_{t+1})\le F(x_t)-\frac\rho{2\eta_t}\|x_t-x_{t+1}\|_2^2+\frac{\eta_t}\rho\|\nabla F(x_t)-m_t\|_2^2$.

**Lemma `lem:function_value_gap`** [L:901-906] (Algorithm `adorm_alg`, $\eta_t\le\min\{(4\lambda)^{-1},\rho/(2L)\}$): $F(x_{t+1})+\frac\lambda2x_{t+1}^\top H_{t+1}x_{t+1}\le F(x_t)+\frac\lambda2x_t^\top H_tx_t-\frac\rho{4\eta_t}\|x_t-x_{t+1}\|_2^2+\frac{\eta_t}\rho\|\nabla F(x_t)-m_t\|_2^2+\frac\lambda2\sqrt{2(1-\beta_{2,t})}D^2$.

**Lemma `lem:eta_diff`** [L:911]: for $\eta_t=(s+t)^{-1/3}$, $s\ge1$: $\eta_t^{-1}-\eta_{t-1}^{-1}\le\eta_t$.

Lemma `lem:cross_term` [L:1314] (Algorithm `adorm_alg`, needs $\|x_t\|_2\le D$ and $0\le\beta_{2,t}\le1$) is auxiliary.

## 6. Derivation logic / heuristics

1. Newton step $x_{t+1}=x_t-H_t^{-1}\nabla F(x_t)$ from the second-order Taylor expansion [L:205-218]; generalised to mirror descent with $H_t$ [L:219-229]; with STORM momentum gives the preconditioned VR update [L:232-262].
2. Add $\gamma_t$ to scale the correction and clip $c_t$ by norm [L:268-286]; $\gamma_t$ justified by the control-variate argument: dynamically tuning $\gamma_t$ minimises the variance of the estimator [L:305-337].
3. Instances differ only in $H_t$: Adam $\sqrt{\mathrm{diag}\,v_t}$ with the VR second moment $v_t$ [L:388-405]; Lion $\sqrt{\mathrm{diag}\,m_t^2}$ [L:489]; Shampoo via SVD of $m_t$ [L:571-576]. Full matrices capture correlations and rotation; diagonals only scale [L:363].
4. Existing optimizers are recovered by special $\gamma_t$: Adan ($1-\beta_1$), Lion ($(\beta_2-\beta_1)/\beta_2$ after relabelling), Muon ($1-\mu$) [L:452, L:535, L:614].
5. Difference from Nesterov: STORM subtracts $\nabla f(x_{t-1},\xi_t)$ (same sample, cancels noise), Nesterov subtracts $\nabla f(x_{t-1},\xi_{t-1})$ [L:765].
6. Difference from SuperAdam: $v_t$ from $c_t^2$, $\gamma_t$, clipping, bias correction and weight decay [L:265-266, L:414-418].

## 7. Empirical claims

- GPT-2 large, OpenWebText: AdamW needs 50B tokens to reach validation loss 2.58, MARS 28B; final MARS validation loss 2.51 [L:121]. Best validation losses: MARS-AdamW 2.511, MARS-Lion 2.534; AdamW 2.568, Lion 2.565, Muon 2.606 [L:690]. HellaSwag (0-shot) 44.64 vs 41.70 for AdamW [L:121, L:1789, L:1792]. 5-shot averages (large): AdamW 48.64, Lion 48.61, Muon 47.31, MARS-AdamW 50.15, MARS-Lion 49.80 [L:665-669].
- Gap grows with model size; MARS has slightly higher per-iteration cost than AdamW, much less than Muon [L:689, L:693].
- Exact MARS-AdamW beats MARS-approx on GPT-2 small and medium [L:1867-1870]. FineWeb-Edu 100B: MARS-AdamW-approx beats AdamW and Muon at 125M and 1.5B [L:1888]. CIFAR: MARS instances beat AdamW, Lion, Shampoo [L:1974, L:1988-1992].
- $\gamma$ sensitivity (GPT-2 small): slight differences; 0.025 best [L:2057]. Constant lr and WSD schedules: MARS keeps an edge [L:2069, L:2087-2090]. Batch size 240 / 480 / 960: MARS-AdamW beats AdamW, with a gap that widens at smaller batch [L:2105-2110].
- Seeds: only a base seed 5000 is stated [L:2163].

## 8. Reference code pointers

- Code: https://github.com/AGI-Arena/MARS [L:121]. Built on nanoGPT [L:680]; evaluation with lm-evaluation-harness [L:696]; Distributed Shampoo used for the Shampoo baseline on CIFAR [L:1950 footnote].
- Pseudocode in the paper: Algorithms `varga_meta`, `adorm_alg`, `varga-lion`, `VARGA_Shampoo` (Section 4 above, exact).

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

- AMBIGUITY: clipped vs unclipped second moment. Algorithm `adorm_alg` uses $v_t=\beta_2v_{t-1}+(1-\beta_2)\tilde c_t^2$ [L:468] while the text defines $v_t$ as the EMA of $c_t^2$ [L:392, L:405]; Section 3 leaves $m_t$ unclipped too [L:403].
- VERIFIED: the theory ignores the clip on $m_t$. Algorithms `varga_meta` and `adorm_alg` set $m_t=\beta_1m_{t-1}+(1-\beta_1)\tilde c_t$ [L:298, L:467], but the proof of Lemma `lem:recursion` starts "by the definition of $m_t$ in Algorithm `varga_meta`" with $c_t$ unclipped [L:1405-1406], while Lemma `lem:v_bound` uses clipping ($\|\tilde c_t\|_2\le1$) [L:1379]. The theorems therefore analyse unclipped $m_t$ and clipped $v_t$, i.e. neither stated algorithm exactly (audit mars-9a-2, arXiv 2411.10438v4).
- AMBIGUITY: Algorithm `VARGA_Shampoo` has no clipping line [L:582-589], while the framework (Algorithm `varga_meta` [L:297]), MARS-AdamW [L:464] and MARS-Lion [L:502] clip $c_t$.
- VERIFIED: $H_t$ for Adam is defined inconsistently. [L:357] sets $[H_t]_{ii}$ to the EMA of squared gradients and [L:360] divides $m$ by $[H_t]_{ii}$ (no square root); [L:388] sets $H_t=\sqrt{\mathrm{diag}(v_t)}\cdot(1-\beta_1^t)/\sqrt{1-\beta_2^t}$, and AdaGrad's $H_t$ has a square root [L:353].
- VERIFIED (typo): in $G_{t+1}$ the second inner product is $\langle\nabla F(x_{t+})-\nabla F(x_t),\,F(x_t)-m_t\rangle$ [L:887-888]: $x_{t+}$ should be $x_{t+1}$ and $F(x_t)$ (a scalar) should be $\nabla F(x_t)$.
- VERIFIED (wording): the introduction says "GPT-2 fine-tuning tasks" [L:121] while the experiments are pre-training from scratch [L:697, L:1888].
- AMBIGUITY (tension): MARS exact "provides only marginal improvements over MARS-approx" [L:430] vs "consistently better performance" with the exact version recommended when validation accuracy matters [L:1869-1870].
- VERIFIED: $M_{t+1}\ge0$ "always" [L:838] holds only for $\gamma_{t+1}$ near the data-dependent choice `eq:gamma_choice` that Lemma `lem:recursion` assumes [L:851, L:1547]: from `eq:M_value` [L:868-874], $\gamma_{t+1}=0$ gives $M_{t+1}\propto\beta_{1,t+1}(2A_{t+1}-\beta_{1,t+1})$, negative whenever $A_{t+1}<\beta_{1,t+1}/2$. The theorem statements fix $\eta_t,\beta_{1,t},\beta_{2,t}$ but not $\gamma_t$ [L:809, L:826], and `eq:gamma_choice` involves expectations the algorithm cannot compute; practice uses constant $\gamma=0.025$ [L:2175] (audit mars-9a-8, arXiv 2411.10438v4).
- AMBIGUITY: Remark [L:805] says $H_t\succ\rho I$ is "implicitly satisfied by the instantiations" because of $\epsilon$; but $H_t$ for MARS-AdamW [L:388] contains no $\epsilon$ and MARS-Lion has $H_t=\sqrt{\mathrm{diag}(m_t^2)}$ [L:489], which is singular wherever a coordinate of $m_t$ is 0; MARS-Shampoo has no stated $H_t$.
- SUSPECTED: the rate is stated as $O(T^{-1/3})$ [L:341] and as $O(\log(T)/T^{1/3})$ [L:837]; the displayed bounds carry a $\log(s+T)$ factor [L:811-835].
- AMBIGUITY: [L:568] equates $(M_tM_t^\top)^{-1/4}M_t(M_t^\top M_t)^{-1/4}$ with $U_tV_t^\top$; the inverse powers exist only for full-rank $M_t$, and this "Shampoo" has $L,R$ computed from the current matrix only (no accumulation), unlike [L:550-558].
- AMBIGUITY: the stated learning-rate grid tops out at $6e{-3}$ [L:2119], but Muon's reported maximum learning rates are $2e{-2}$, $1e{-2}$, $6.67e{-3}$ [L:2184-2186], outside it (the grid sentence may refer only to AdamW / MARS).
- Notation clash: $M_t$ / $m_t$ denotes the gradient matrix in Shampoo [L:547], the momentum elsewhere, and Muon's Nesterov direction [L:601]; Lemma `lem:momentum` is applied with "$m_t=\nabla f$" meaning its $g_t$ [L:607].

Checked and correct: $\gamma^*$ and the variance-reduction identity [L:328, L:333-335]; Lemma `lem:momentum_lion` and `lem:momentum` algebra; Adan, Lion and Muon special-case coefficients [L:452, L:535, L:622].

### 9b. Discrepancies with our files

- `docs/research/scion_lmo.md:63` says "MARS-Shampoo: SCG with spectral ball and STORM estimator". This paper's MARS-Shampoo takes $x_{t+1}=x_t-\eta_t(U_tV_t^\top+\lambda x_t)$ of the SVD of the VR momentum [L:587-588]: a spectral-norm LMO step with a STORM-type momentum, with decoupled weight decay and no ball constraint; the paper does not mention SCG, spectral balls or radii.
- Our optimizer brief, item 6: "MARS: variance-reduced gradients, if its scaling can be stated cleanly". The paper gives no scaling rule; its own observation is that $\gamma_t$ is a constant 0.025 with $(\beta_1,\beta_2)=(0.95,0.99)$ and a learning rate about 10x AdamW's ($6e{-3}$ vs $6e{-4}$ at 125M) [L:2175, L:2184-2190]. With $\beta_1=0.95$, $\gamma=0.025$: the correction coefficient is $\gamma\beta_1/(1-\beta_1)=0.475$ on $\nabla f(x_t,\xi_t)-\nabla f(x_{t-1},\xi_{t-1})$ [L:427].
- Engine: `filter_transforms.MARS`, `MARS_LION` (Lion at betas $(\beta_1,\beta_1)$ [L:493-508]), `MARS_SHAMPOO` (Newton-Schulz of the EMA of $c_t$, no clip [L:578-594]), all MARS-approx (`Corrected`; $c_1=g_1$, the correction being 0 at $t=1$ as $x_1=x_0$ [L:460]); `tests/references.py` `MARS_FIXED_STEPS` records the batch study's "the same as the main experiments" [L:2106].

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. `tests/references.py` points every sourced value here.

`mars/main.tex`:

```tex
\mathbf{c}_t = \nabla f(\xb_t, \bxi_t)+\underbrace{{\color{red}\gamma_t} \frac{\beta_{1}}{1-\beta_{1}} \big(\nabla f(\xb_t, \bxi_t)-\nabla f(\xb_{t-1}, \bxi_t)\big)}_{\text{scaled gradient correction}}. % [L:272]
\end{align*} % [L:273]
\end{small} % [L:274]
When $\gamma_t = 1$, the above reduces to the second term of~\eqref{eq:new momentum}. On the other hand, when $\gamma_t = 0$, it reduces to the stochastic gradient. Thus, $\mathbf{c}_t$ can be seen a gradient estimator with adjustable variance control. % [L:276]
\tilde{\mathbf{c}}_t = \text{Clip}(\mathbf{c}_t,1) = \begin{cases} % [L:280]
\frac{\mathbf{c}_t}{\|\mathbf{c}_t\|_2} & \text{if } \|\mathbf{c}_t\|_2 > 1,\\ % [L:281]
\mathbf{c}_t & \text{otherwise}. % [L:282]
\end{cases}\label{eq:grad_clip} % [L:283]
\STATE \textbf{input:} $\xb_0, \beta_1, \{\gamma_t\}, \{\eta_t\}$ % [L:293]
\STATE Set $\mb_0\leftarrow \mathbf{0}$ and $\xb_1\leftarrow\xb_0$ % [L:294]
\FOR {$t=1,$ \textbf{to} $ n$} % [L:295]
\STATE Sample $\bxi_t$ and let $\mathbf{c}_t = \nabla f(\xb_t, \bxi_t)+\gamma_t \frac{\beta_{1}}{1-\beta_{1}} \big(\nabla f(\xb_t, \bxi_t)-\nabla f(\xb_{t-1}, \bxi_t)\big)$\label{line:VR gradient} % [L:296]
\STATE if $\|\mathbf{c}_t\|_2 > 1$, then $\Tilde{\mathbf{c}}_t=\frac{\mathbf{c}_t}{\|\mathbf{c}_t\|_2}$ else $\tilde{\mathbf{c}}_t = \mathbf{c}_t$\label{line:gradient clipping} % [L:297]
\STATE $\mb_t = \beta_1 \mb_{t-1} + (1-\beta_{1})\Tilde{\mathbf{c}}_t$ % [L:298]
\STATE $\xb_{t+1} =\arg\min_{\xb}\left\{\eta_t \left\langle \mb_t, \xb\right\rangle+\frac12 \|\xb - \xb_t\|_{\Hb_t}^2\right\}$ % [L:299]
\ENDFOR % [L:300]
[\Hb_t]_{ii} = \sqrt{\sum_{\tau=0}^t \big[\nabla f(\xb_\tau, \bxi_\tau)\big]_i^2}. % [L:353]
\end{align*} % [L:354]
On the other hand, \text{Adam} can be seen as using a diagonal $\Hb_t$, where each diagonal element is the EMA of $[\nabla f(\xb_t, \bxi_t)]_i^2$: % [L:355]
\begin{align} % [L:356]
[\Hb_t]_{ii} = \beta [\Hb_{t-1}]_{ii} + (1 - \beta) [\nabla f(\xb_t, \bxi_t)]_i^2. % [L:357]
\label{eq:adam_hessian} % [L:358]
\end{align} % [L:359]
Therefore, the update simplifies to elementwise adaptive gradient update, i.e., $[\xb_{t+1}]_i = [\xb_{t}]_i - \eta [\mb_t]_i/[\Hb_t]_{ii}$. % [L:360]
\mb_t&=\beta_1 \mb_{t-1}+(1-\beta_1)\nabla f(\xb_t, \bxi_t),\label{eq:adam_momentum} % [L:378]
\\ % [L:379]
\mathbf{v}_t&=\beta_2 \mathbf{v}_{t-1}+(1-\beta_2) \big(\nabla f(\xb_t, \bxi_t)\big)^2,\label{eq:adam_v} % [L:380]
\\ % [L:381]
\hat{\mb}_t&= \frac{\mb_t}{1-\beta_1^t},~~\hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t},\notag % [L:382]
\\ % [L:383]
\xb_{t+1}&= \xb_t-\eta_t\bigg(\frac{\hat{\mb}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}+\lambda \xb_t\bigg).\notag % [L:384]
\end{align} % [L:385]
\Hb_t := \sqrt{\text{diag}\Big(\mathbf{v}_t\Big)}\cdot \frac{1 - \beta_1^t}{\sqrt{1 - \beta_2^t}}. % [L:388]
For $\mathbf{v}_t$, different from the EMA of squared gradients $\mb_t^2$ in \text{AdamW}, we redefine it to fit our variance-reduced stochastic gradient. Specifically, we denote the summation of the stochastic gradient and the scaled gradient correction term by $\mathbf{c}_t$ and define $\mathbf{v}_t$ as the EMA of $\mathbf{c}_t^2$ as follows: % % [L:392]
\begin{align} % [L:393]
\mathbf{c}_t &:= \nabla f(\xb_t, \bxi_t)\notag % [L:394]
\\&+ % [L:395]
{\color{red}\gamma_t} \frac{\beta_1}{1 - \beta_1} % [L:396]
\big( % [L:397]
\nabla f(\xb_t, \bxi_t) % [L:398]
- % [L:399]
\nabla f(\xb_{t-1}, \bxi_t) % [L:400]
\big),\label{eq:adorm_c} % [L:401]
\\ % [L:402]
\mb_t &= \beta_1 \mb_{t-1} + (1 - \beta_1)\mathbf{c}_t,\label{eq:adorm_m} % [L:403]
\\ % [L:404]
\mathbf{v}_t &= \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2) \mathbf{c}_t^2.\label{eq:adorm_v} % [L:405]
\end{align} % [L:406]
Here, $\gamma_t$ is a scaling parameter that controls the strength of gradient correction. When $\gamma_t = 0$, the algorithm reduces to \text{AdamW}. Conversely, when $\gamma_t = 1$, \eqref{eq:adorm_m} aligns with the STORM momentum. % [L:407]
Combining~\eqref{eq:adorm_c},~\eqref{eq:adorm_m},~\eqref{eq:adorm_v} together with~\eqref{eq:adamw_H} and the mirror descent update~\eqref{eq:mirror_descent}, we derive the \text{\method-AdamW} algorithm in Algorithm \ref{adorm_alg}. % [L:408]
In practice, $\gamma_t$ is often set between $0$ and $1$. Moreover, we employ gradient clipping-by-norm to $\mathbf{c}_t$ at Line 5, following the standard gradient clipping technique performed in neural network training. % % [L:409]
Compared with SuperAdam~\citep{huang2021super}, one key difference is that our algorithm defines the second-order momentum $\mathbf{v}_t$ as the exponential moving average of the square norm of $\mathbf{c}_t$ rather than the square norm of the stochastic gradient. % [L:414]
This new definition of second-order momentum is crucial for accommodating the right scale of updates on a coordinate-wise basis. % [L:415]
\mathbf{c}_t &\approx \nabla f(\xb_t, \bxi_t) % [L:426]
+\gamma_t \frac{\beta_1}{1 - \beta_1}\big(\nabla f(\xb_t, \bxi_t) -\nabla f(\xb_{t-1}, \bxi_{t-1})\big). % [L:427]
\end{align*} % [L:428]
\end{small} % [L:429]
To avoid confusion, we refer to the approximate version as \text{\methodap}. While \text{\method} and \text{\methodap} differ in their updates and may theoretically exhibit distinct convergence guarantees, our experiments show that \text{\method} provides only marginal improvements over \text{\methodap} in practice. Thus, we recommend using \text{\methodap} for practical applications. % % [L:430]
\STATE \textbf{input:} $\xb_0, \lambda, \beta_1, \beta_2, \{\gamma_t\}, \{\eta_t\}$ % [L:459]
\STATE Set $\mb_0\leftarrow \mathbf{0}$, $\mathbf{v}_0\leftarrow \mathbf{0}$ and $\xb_1\leftarrow\xb_0$ % [L:460]
\FOR {$t=1,$ \textbf{to} $ n$} % [L:461]
\STATE Sample $\bxi_t$ and let $\mathbf{c}_t = \nabla f(\xb_t, \bxi_t)+\gamma_t \frac{\beta_{1}}{1-\beta_{1}} \big(\nabla f(\xb_t, \bxi_t)-\nabla f(\xb_{t-1}, \bxi_t)\big)$ % [L:462]
\STATE % [L:463]
if $\|\mathbf{c}_t\|_2 > 1$, then $\Tilde{\mathbf{c}}_t=\frac{\mathbf{c}_t}{||\mathbf{c}_t||_2}$ % [L:464]
else $\tilde{\mathbf{c}}_t = \mathbf{c}_t$ % [L:465]
\label{line:norm_c} % [L:466]
\STATE $\mb_t = \beta_1 \mb_{t-1} + (1-\beta_{1})\Tilde{\mathbf{c}}_t$ % [L:467]
\STATE $\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1}+(1-\beta_2) \Tilde{\mathbf{c}}_t^2$ % [L:468]
\STATE $\hat{\mb}_t=\frac{\mb_t}{1-\beta_1^t}$, $\hat{\mathbf{v}}_t=\frac{\mathbf{v}_t}{1-\beta_2^t}$ % [L:469]
\STATE $\xb_{t+1} = \xb_t - \eta_t\Big(\frac{\hat{\mb}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon} + \lambda \xb_t\Big)$ % [L:470]
\mb_t &= \beta_1 \ub_{t} + ( 1 - \beta_1) \nabla f(\xb_t, \bxi_t),\label{eq:lion_momentum} % [L:481]
\\ % [L:482]
\ub_{t+1} &= \beta_2 \ub_{t} + (1 - \beta_2)\nabla f(\xb_t, \bxi_t),\label{eq:lion_u} % [L:483]
\\ % [L:484]
\xb_{t+1}&= \xb_t-\eta_t\Big(\text{sign}(\mb_t)+\lambda \xb_t\Big).\notag % [L:485]
\end{align} % [L:486]
Instead of employing an EMA of gradient norms as in \eqref{eq:adam_v} and \eqref{eq:adamw_H} of AdamW, the sign preconditioning mechanism in \text{Lion} utilizes % [L:487]
\begin{align} % [L:488]
\Hb_t := \sqrt{\text{diag}(\mb_t^2)}.\label{eq:lion_H} % [L:489]
\STATE \textbf{input:} $\xb_0, \lambda, \beta_1, \{\gamma_t\}, \{\eta_t\}$ % [L:497]
\STATE Set $\mb_0\leftarrow \mathbf{0}$ and $\xb_1\leftarrow\xb_0$ % [L:498]
\FOR {$t=1,$ \textbf{to} $ n$} % [L:499]
\STATE Sample $\bxi_t$ and let $\mathbf{c}_t = \nabla f(\xb_t, \bxi_t)+\gamma_t \frac{\beta_{1}}{1-\beta_{1}} \big(\nabla f(\xb_t, \bxi_t)-\nabla f(\xb_{t-1}, \bxi_t)\big)$ % [L:500]
\STATE % [L:501]
if $\|\mathbf{c}_t\|_2 > 1$, then $\Tilde{\mathbf{c}}_t=\frac{\mathbf{c}_t}{\|\mathbf{c}_t\|_2}$\label{line:lion_clip_c} % [L:502]
else $\tilde{\mathbf{c}_t} = \mathbf{c}_t$ % [L:503]
\STATE $\mb_t = \beta_1 \mb_{t-1} + (1-\beta_{1})\Tilde{\mathbf{c}}_t$ % [L:504]
\STATE $\xb_{t+1} = \xb_t - \eta_t\Big(\text{sign}(\mb_t) + \lambda \xb_t\Big)$ % [L:505]
\mb_t &=\beta_2 \mb_{t-1} + (1 - \beta_2) \nabla f(\xb_t, \bxi_t)\notag % [L:531]
\\ % [L:532]
&\qquad+(\beta_2 - \beta_1)\big(\nabla f(\xb_t, \bxi_t) - \nabla f(\xb_{t-1}, \bxi_{t-1})\big).\label{eq:lion_simplified} % [L:533]
\end{align} % [L:534]
On the other hand, by redefining $\beta_1 = \beta_2$, $\beta_2 = \beta_1$, and setting $\gamma_t = \tfrac{\beta_2 - \beta_1}{\beta_2}$ in the core updates of \text{\method}~\eqref{eq:adorm_c} and~\eqref{eq:adorm_m}, we obtain the update for $\mb_t$: % [L:535]
Given the gradient matrix $\mb_t := \nabla f_t(\xb_t, \bxi_t) \in \RR^{m\times n}$, % [L:547]
the update rules of Shampoo are displayed as follows: % [L:548]
\begin{align} % [L:549]
\Lb_t &= \Lb_{t-1} + \mb_t \mb_t^\top \nonumber, % [L:550]
\\ % [L:551]
\Rb_t &= \Rb_{t-1} + \mb_t^\top \mb_t \nonumber, % [L:552]
\\ % [L:553]
\xb_{t+1} % [L:554]
&= % [L:555]
\xb_t % [L:556]
- % [L:557]
\eta_t \Lb_t^{-1/4} \mb_t \Rb_t^{-1/4},\label{eq:shampoo} % [L:558]
In practice, an exponential moving average (EMA) is often used in place of the direct summation. The update rule in~\eqref{eq:shampoo} can be simplified to % [L:565]
$ % [L:566]
\xb_{t+1} = % [L:567]
\xb_t - \eta_t \big(\mb_t \mb_t^\top\big)^{-1/4} \mb_t \big(\mb_t^\top \mb_t\big)^{-1/4} % [L:568]
$. % [L:569]
This is equivalent to performing preconditioning on the eigenspace of $\mb_t$: % [L:570]
\begin{align} % [L:571]
\mathbf{U}_t, \mathbf{\Sigma}_t, \mathbf{V}_t &= \text{SVD}(\mb_t),\nonumber % [L:572]
\\ % [L:573]
\xb_{t+1}&=\xb_t-\eta_t\mathbf{U}_t\mathbf{V}_t^\top.\label{eq:SVD} % [L:574]
\STATE \textbf{input:} $\xb_0, \lambda, \beta_1, \{\gamma_t\}, \{\eta_t\}$ % [L:582]
\STATE Set $\mb_0\leftarrow \mathbf{0}$ and $\xb_1\leftarrow\xb_0$ % [L:583]
\FOR {$t=1,$ \textbf{to} $ n$} % [L:584]
\STATE sample $\bxi_t$ and let $\mathbf{c}_t = \nabla f(\xb_t, \bxi_t)+\gamma_t(\frac{\beta_1}{1-\beta_1})\big(\nabla f(\xb_t, \bxi_t)-\nabla f(\xb_{t-1}, \bxi_t)\big)$ % [L:585]
\STATE $\mb_t = \beta_1 \mb_{t-1} + (1-\beta_1)\mathbf{c}_t$ % [L:586]
\STATE $\mathbf{U}_t, \mathbf{\Sigma}_t, \mathbf{V}_t = \text{SVD}(\mb_t)$ % [L:587]
\STATE $\xb_{t+1} = \xb_t - \eta_t(\mathbf{U}_t\mathbf{V}_t^\top + \lambda \xb_t)$ % [L:588]
\ub_t &= \mu \ub_{t-1} + \nabla f(\xb_{t}, \bxi_{t}),\label{eq:muon_u} % [L:599]
\\ % [L:600]
\mb_t &= \mu \ub_t + \nabla f(\xb_{t},\bxi_{t}),\label{eq:muon_m} % [L:601]
\\ % [L:602]
\mathbf{O}_t &= \text{NewtonSchulz}\left(\mb_t\right),\nonumber%\label{eq:muon_NS} % [L:603]
\\ % [L:604]
\xb_{t+1} &= \xb_t-\eta_t(\mathbf{O}_t+\lambda\xb_t).\nonumber%\label{eq:muon_final} % [L:605]
\mb_t &= \mu \mb_{t-1} % [L:609]
+ % [L:610]
\nabla f(\xb_{t}, \bxi_{t}) \nonumber\\ % [L:611]
&\qquad+ \mu \big(\nabla f(\xb_{t}, \bxi_{t}) - \nabla f(\xb_{t-1}, \bxi_{t-1})\big).\label{eq:muon_momentum} % [L:612]
We assume that the variance of gradient estimator is bounded by $\sigma^2$. i.e., for any noise $\bxi$, parameter $\bx$, and $\nabla F(\bx) = \EE [\nabla f(\bx, \bxi)]$, there exists a positive $\sigma$ such that: % [L:774]
\begin{align} % [L:775]
\EE\big[\|\nabla f(\xb, \bxi)-\nabla F(\xb)\|_2^2\big]\le \sigma^2. % [L:776]
\end{align} % [L:777]
We assume that for arbitrary $\bxi$, $f(\bx, \bxi)$ is $L$-smooth: % [L:787]
\begin{align} % [L:788]
\|\nabla f(\xb, \bxi)-\nabla f(\yb, \bxi)\|_2\le L\|\xb-\yb\|_2,~\forall \xb,\yb. % [L:789]
\end{align} % [L:790]
We assume that there is a constant $\rho > 0$ such that for all $\Hb_t, t>0$, $\Hb_t \succ \rho \bI$. % [L:802]
\end{assumption} % [L:803]
\begin{remark} % [L:804]
Note that this is implicitly satisfied by the instantiations of MARS since we add a small $\epsilon$ to semi-positive definite $\Hb_t$ for computational stability. % [L:805]
\end{remark} % [L:806]
We proposed Theorem~\ref{thm:no-weight-decay} for our main Algorithm~\ref{varga_meta} and Theorem~\ref{thm:weight-decay} for MARS-AdamW (Algorithm~\ref{adorm_alg}, where an additional weight decay is involved). % [L:807]
We note that for theoretical analysis, it is necessary to consider time-varying parameters $\beta_{1,t}$ and $\beta_{2,t}$. However, in practice, these parameters are typically set as constants. % [L:808]
\begin{theorem}\label{thm:no-weight-decay} In Algorithm~\ref{varga_meta}, under Assumptions~\ref{assum:variance},~\ref{assum:L-smooth} and~\ref{assum:H-bound}, when choosing $\eta_t=(s+t)^{-1/3}, s\ge 8L^3/\rho^3$. Suppose $c\ge 32L^2\rho^{-2}+1$, $ \beta_{1, t+1}= 1 - c\eta_t^2$ and $\beta_{2, t+1} = 1 - \eta_t^6$, then $\forall T\ge s$, it holds that % [L:809]
\begin{align*} % [L:810]
\frac{1}{T}\sum_{t=1}^{T}\EE\|\nabla F(\xb_t)-\mb_t\|_2^2&\le \Big(2\rho G+\frac{\rho c^2\sigma^2}{4L^2}\cdot\log(s+T)\Big)\cdot\frac{1}{T^{2/3}} % [L:811]
- % [L:812]
\frac{\rho^2 % [L:813]
\sum_{t=1}^T M_{t+1} }{8L^2 T^{1/3}},\\ % [L:814]
\frac{1}{T}\sum_{t=1}^T\frac{1}{\eta_t}\cdot\EE\|\xb_{t+1}-\xb_t\|_2^2 % [L:815]
&\le % [L:816]
\Big(\frac{16G}{3\rho}+\frac{2c^2\sigma^2}{3L^2}\cdot\log(s+T)\Big) \cdot % [L:817]
\frac{1}{T^{2/3}} % [L:818]
- % [L:819]
\frac{ % [L:820]
\sum_{t=1}^T M_{t+1} }{6L^2 T^{1/3}}, % [L:821]
\end{align*} % [L:822]
where $G=F(\xb_1)-\min_\xb F(\xb)+\frac{\rho s^{1/3}\sigma^2}{16L^2}$ and $M_{t+1}$ is defined in~\eqref{eq:M_value}. % [L:823]
\begin{theorem}\label{thm:weight-decay} In Algorithm~\ref{adorm_alg}, under Assumptions~\ref{assum:variance},~\ref{assum:L-smooth} and~\ref{assum:H-bound}, when choosing $\eta_t=(s+t)^{-1/3}, s\ge\max(8 L^3 / \rho^3, 64 \lambda^3)$. Suppose $||\xb_t||_2\le D$, $c\ge 32L^2\rho^{-2}+1$, $ \beta_{1, t+1}= 1 - c\eta_t^2$ and $\beta_{2, t+1} = 1 - \eta_t^6$, then $\forall T\ge s$, it holds that % [L:826]
\begin{align*} % [L:827]
\frac{1}{T}\sum_{t=1}^{T}\EE\|\nabla F(\xb_t)-\mb_t\|_2^2&\le \Big(2\rho (G+\lambda D^2 \log(s+T))+\frac{\rho c^2\sigma^2}{4L^2}\cdot\log(s+T)\Big)\cdot\frac{1}{T^{2/3}} % [L:828]
- % [L:829]
\frac{\rho^2 % [L:830]
\sum_{t=1}^T M_{t+1} }{16L^2 T^{1/3}},\\ % [L:831]
\frac{1}{T}\sum_{t=1}^T\frac{1}{\eta_t}\cdot\EE\|\xb_{t+1}-\xb_t\|_2^2&\le \Big(\frac{16(G+\lambda D^2 \log(s+T))}{\rho }+\frac{2c^2\sigma^2}{L^2}\cdot\log(s+T)\Big) \cdot \frac{1}{T^{2/3}}- % [L:832]
\frac{\sum_{t=1}^TM_{t+1}}{L^2 T^{1/3}}. % [L:833]
\end{align*} % [L:834]
where $G=F(\xb_1)-\min_\xb F(\xb)+\frac{\lambda}{2}D^2(1 + \epsilon)+\frac{\rho s^{1/3}\sigma^2}{16L^2}$ and $M_{t+1}$ is defined in~\eqref{eq:M_value}. % [L:835]
\end{theorem} % [L:836]
The theorems above guarantee the convergence rate of $O(\log(T)/T^{1/3})$. We remark that even though it seems that the involvement of weight decay may results in slower convergence, it performs better in practice, à la \citet{Adamw}. % [L:837]
Finally, the term $M_{t+1}$ is always greater or equal to $0$, and when $\gamma_{t+1} = 1$, we would have $M_{t+1} = 0$. The dependency of $M_{t+1}$ on $\gamma_{t+1}$ is shown in \eqref{eq:M_value} and Lemma~\ref{lem:recursion}. This proves that the convergence is faster if we allow a flexible $\gamma_t$ schedule. % [L:838]
We do grid search to explore the best hyper-parameters for each of these optimization methods. We search over $\{10^{-5},...,10^{0}\}$ for the learning rate and $\{0, ..., 1.0\}$ for the weight decay. We set $\beta_1=0.9$ and search over $\{0.99, 0.999\}$ for $\beta_2$ for AdamW and Muon; fix $\beta_1=0.9$ and search $\beta_2$ over $\{0.99,0.999\}$ for Lion; search over $\{0.9,0.95\}$ for $\beta_1$ and $\{0.95, 0.99, 0.999\}$ for $\beta_2$ for Shampoo; and we fix the $(\beta_1,\beta_2)=(0.95,0.99)$ and $\gamma=0.025$ for \method~models. We train for 200 epochs with training batch size 128 on 1 NVIDIA A6000 GPU. And we also apply MultiStepLR scheduler so that the learning rate would decrease to 10\% of the original rate at the 100th epoch and to 1\% at the 150th epoch. We display the test loss and test accuracy for CIFAR-10 and CIFAR-100 datasets in Figures \ref{fig:cifar10} and \ref{fig:cifar100}, respectively. The results show that our algorithm can achieve better validation loss after the decay of learning rate and better test accuracy within the final stage of training. % [L:1950]
\subsection{Sensitivity to $\gamma$.} To explore the impact of $\gamma_t$, we test various $\gamma$s on GPT-2 small model, including constant and linearly changing schedules. And we plot the training and validation curves in Figure~\ref{fig:gamma}. It can be observed that there are slight differences among different $\gamma$s where 0.025 is the best $\gamma$. Therefore, we used $\gamma=0.025$ for other experiments in this paper. % [L:2057]
We also investigate the sensitivity to batch size of our algorithm. We implement experiments with MARS-AdamW on GPT-2 small with batch size 240, 480 or 960, and compare them to AdamW. We fix other hyper-parameters the same as the main experiments and trained with 80,000 steps. The results are plotted in Figure~\ref{fig:sens_bsz}. It can be seen that MARS-AdamW consistently outperforms AdamW, with the performance gap widening at smaller batch sizes—supporting the intuition that variance reduction is especially effective in high-variance (small-batch) settings. % [L:2106]
For training parameters, we did a grid search over learning rates between $\{1e-4, 1.5e-4, 3e-4, 6e-4, 1e-3, 1.5e-3, 3e-3, 6e-3\}$, for weight decay coefficient, we did a grid search over $\{1e-1, 1e-2, 1e-3\}$. For AdamW baseline, although we utilized the golden standard learning rates in literature (a parameter search for AdamW have been done in~\citet{liu2023sophia}), we also did a grid search on different parameters. Part of the results of different learning rates and learning rate schedules are also shown in Section~\ref{app:const} and~\ref{app:wsd}, respectively. % [L:2119]
Steps & 100,000 \\ % [L:2156]
Batch size in total & 480 \\ % [L:2157]
Context length & 1024 \\ % [L:2158]
Gradient clipping threshold & 1.0 \\ % [L:2159]
Dropout & 0.0 \\ % [L:2160]
Learning rate schedule & Cosine \\ % [L:2161]
Warm-up steps & 2000 \\ % [L:2162]
Base seed & 5000 \\ % [L:2163]
\caption{Hyper-parameters for GPT-2 experiments. We use $\gamma_t\equiv0.025$ for \method~and $\mu=0.95$ for Muon.} % [L:2175]
\multirow{3}{*}{Max learning rate} & small (125M) & 6e-4 & 2e-2 & 6e-3 \\ % [L:2184]
& medium (355M) & 3e-4 & 1e-2 & 3e-3 \\ % [L:2185]
& large (770M) & 2e-4 & 6.67e-3 & 2e-3 \\ \hline % [L:2186]
\multirow{3}{*}{Min learning rate} & small (125M) & 3e-5 & 3e-5 & 3e-5 \\ % [L:2187]
& medium (355M) & 6e-5 & 6e-5 & 6e-5 \\ % [L:2188]
& large (770M) & 1e-5 & 1e-5 & 1e-5 \\ \hline % [L:2189]
$(\beta_1, \beta_2)$ & small/medium/large & (0.9,0.95) & - & (0.95,0.99) \\ \hline % [L:2190]
```
