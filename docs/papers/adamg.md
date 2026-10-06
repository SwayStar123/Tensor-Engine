# Towards Reliability of Parameter-free Optimization
arXiv 2405.04376v3 · Yijiang Pang, Shuyang Yu, Bao Hoang, Jiayu Zhou · source: references/papers/adamg/00_main.tex (the only `\documentclass` file; it `\input`s `math_commands.tex` (notation macros only), `00_body.tex` (main text, [main:104]) and `01_body.tex` (appendix, [main:109]); `README.md` and `arxiv.sty` belong to the arXiv style template, `00_main.bbl` is the bibliography). The method is named **AdamG** ("Adam with the golden step size") and its AdaGrad-Norm counterpart **GOG** ("Golden step size over Gradients").

Anchor convention: `[B:N]` = `[tex: 00_body.tex:N]`, `[A:N]` = `[tex: 01_body.tex:N]`, `[M:N]` = `[tex: 00_main.tex:N]`, all relative to `references/papers/adamg/`. Lines starting with `%` in the TeX are commented out and are not transcribed (the source contains several commented-out tables and derivations, e.g. a quadratic-regression table at [A:536-572], a "failure cases" table at [B:836-862]). Theorem/table numbers are computed from the `\newtheorem` counters (`Theorem` counter shared by assumption, corollary, definition, theorem within each section, [M:35-44]) and table order, not from a compiled PDF. Table numbering: Table 1 = `tab_intro_probility`, 2 = `tab_cifar10`, 3 = `tab_bert`, 4 = `tab_stability`, then appendix Tables 5-9 (`app_tab_cifar10`, `app_tab_cifar100`, `app_tab_imagenet`, `app_tab_bert`, `app_tab_gpt2`), 10-11 (`tab_cifar10_robust_decay`, `tab_bert_robust_decay`), 12-14 (`append_tab_cifar10`, `append_tab_bert`, `append_tab_stability`).

## 1. Scope and setting

- Problem: minimise a differentiable (possibly non-convex) $f:\mathbb R^d\to\mathbb R$ with the Euclidean norm, under $L$-smoothness and affine noise variance [B:142-155]. Optimizers: AdaGrad-Norm-based GOG (Algorithm 1) and Adam-based AdamG (Algorithm 2).
- Scaling axes: none. No width, depth, batch size or duration scaling analysis; no weight decay or warmup study (none mentioned in the source).
- Goal: a parameter-free optimizer (no learning-rate tuning) with a new evaluation criterion, **reliability** (Definition 4.1), "in addition to classical performance criteria" [M:99, B:58]. Claim: AdamG "achieves superior performance, which is consistently on par with Adam using a manually tuned learning rate across various optimization tasks" (abstract, [M:100]).
- Proved vs empirical: one corollary (a variant of Wang et al. 2023, Theorem 2) for AdaGrad-Norm with a *constant* learning rate; the "golden step size" is *derived* by an expectation-maximisation argument over an assumed uniform distribution of the accumulated squared-gradient norm (with big-$\mathcal O$ estimates, not a theorem); AdamG has no convergence proof. The conclusion lists this as limitation 1 [B:903-905]: "understanding the theoretical guarantees of the proposed approach is crucial". Experiments: 42 tasks (image classification and GLUE fine-tuning).

## 2. Notation and definitions

Macros: `\rvx`, `\rvg` etc. come from `math_commands.tex` (the standard "random vector" macros, $\rvx\mapsto\mathbf x$, $\rvg\mapsto\mathbf g$; used as bold vectors). `\argmax` = $\arg\max$. Unless stated, $\|\cdot\|$ is the Euclidean norm [B:142].

- $\rvx_k$ parameters, $\rvg_k\in\partial f(\rvx_k,\xi_k)$ stochastic gradient; $\mathcal F_k=\sigma(g_{k-1},\dots,g_1)$, "the sigma field of historical gradients up to $k-1$" [B:157].
- $v_k$: accumulated sum of squared gradient norms in GOG, $v_1=0$, $v_{k+1}=v_k+\|\rvg_k\|^2$ [B:309,314]; in AdamG, $v_k$ is the (coordinate-wise) EMA of squared gradients with decay $\beta_2$ [B:330]. $K$: total steps; $v_K$ its final value.
- $\eta$, $\eta_k$: step size / learning rate (default 1 in Algorithms 1 and 2, [B:308,324]). $L$: smoothness constant; $D_0,D_1$: affine-noise constants; $f^\star$ minimum value; $\xi(\cdot)$ appears in the corollary (inherited from Wang et al.; not defined in this paper's text).
- $\gamma_1,\gamma_2,\gamma_3$: "problem-dependent values for simplification purpose" [B:183] (the text prints "$\gamma_1,\gamma_1,$ and $\gamma_3$", a typo for $\gamma_1,\gamma_2,\gamma_3$).
- $h(\eta)$ and $h(x,\eta)$ [B:180-181, 210]: $h(\eta):=\dfrac1{\sqrt{v_K}}\Big(\gamma_1\eta^2+\gamma_2\eta\ln v_K+\dfrac{\gamma_3}\eta\Big)$; with $x:=v_K$, $h(x,\eta)=\dfrac1{\sqrt x}\Big(\gamma_1\eta^2+\gamma_2\eta\ln x+\dfrac{\gamma_3}\eta\Big)$.
- **Tuning-free convergence** [B:162]: "differences in initial learning rates solely impact practical convergence speed rather than the final convergence" (property of AdaGrad-Norm, used as a design constraint).
- $\eta^{\text{opt}}$, $\eta^{\text{div}}$ [B:198]: "the (worst-case) optimal progressive step-size $\eta^{\text{opt}}=\frac12\eta^{\text{div}}$", $\eta^{\text{div}}$ the step size that leads to divergence ($\forall\eta>\eta^{\text{div}}$ diverges).
- **Golden step size** (Equation `eq_defination_opt`) [B:208-211]:
$$\eta^{\text{gold}}=\frac12\arg\max_\eta\ \mathbb E_{x\in\mathbb R^+}h(x,\eta)\quad\text{s.t.}\quad\lim_{x\to+\infty}h(x,\eta)=\lim_{x\to+\infty}\frac1{\sqrt x}\Big(\gamma_1\eta^2+\gamma_2\eta\ln x+\frac{\gamma_3}\eta\Big)=0.$$
  Interpretation as stated [B:212]: the expectation over $x\in\mathbb R^+$ "denotes various settings", the constraint "ensures reservation of tuning-free convergence", and "$\arg\max_\eta h(x,\eta)$ approximates the step size that drives the objective function to diverge, i.e., the potentially largest $h(x,\eta)$".
- **Numerator function** $s(x):=px^q$ with $p\to\frac12$, $q\to\frac14^-$ [B:294]; $r_{k+1}=s(v_{k+1})$ in GOG [B:315], EMA of it in AdamG [B:332].
- **Scale-free property** [B:260]: adopted from DoWG (Khaled et al.): "multiplying $f$ by a constant factor $\alpha>0$ and minimizing $\alpha f$ does not change the method's trajectory at all".
- **Reliability** (Definition 4.1, `Definition[Reliability]`) [B:390-392]: "Given a set of optimization tasks, we initially group all the conducted optimization tasks into four categories based on the optimizers among Adam(1e-2), Adam(1e-3), Adam(1e-4), and Adam(1e-5), whichever yields the best performance measure, such as test accuracy. Reliability is calculated by averaging the practical ratio in each category, where the ratio is the statistical information about specific parameter-free optimizers achieving less than a 5% performance drop compared to the corresponding best Adam on all tasks in that category."
- **Solution quality** [B:421]: $\frac1n\sum_{i=1}^n\max\big(\text{Perf}_i^{\text{best Adam}}-\text{Perf}_i^{\text{parameter-free}},0\big)$ over all $n$ tasks, "the average performance gap between the best Adam optimizer and the specific parameter-free optimizer". In Table 4 the per-category numbers are averaged with equal category weights (footnote [c], [B:711]).
- **Convergence speed**: loss curves in Appendix B (figures only) [B:426-433].
- Parameter-free vs scale-free [B:261-267]: parameter-free methods are "devoid of tuning parameters, with scale-free being one of the preferred properties"; takeaways: (1) a scale-free method's derived step size is not correlated with the scale $\alpha$, (2) "parameter-free does not imply the ability to arbitrarily scale the derived step size".

## 3. Assumptions

- **Assumption 3.1** ($L$-smooth condition, `ass_lsmooth`) [B:145-151]: for any $\rvx_1,\rvx_2$, $f$ is differentiable and $L$-gradient Lipschitz: $\|\nabla f(\rvx_1)-\nabla f(\rvx_2)\|\le L\|\rvx_1-\rvx_2\|$.
- **Assumption 3.2** (Affine noise variance, `ass_l0l1`) [B:152-155]: there exist positive constants $D_0,D_1$ with $\mathbb E_{\mathcal F_k}[\|\rvg_k\|^2]\le D_0+D_1\|\nabla f(\rvx_k)\|^2$ for all $k\ge1$. (Stated "as in Wang et al. 2023" [B:143].)
- Both used by Corollary 3.3 and Theorem 3.4 (Assumption 3.1 only).
- Derivation assumption (not labelled) [B:228,240]: $x=v_K\sim\mathcal U(C_1,C_2)$ "bounded and uniformly distributed", $C_2\gg C_1>1$.
- Approximation assumption [B:299, A:511-513]: GOG/AdamG replace $v_K$ (the final accumulated value, unknown during training) by the current $v_k$; "The approximation is intuitive and can be improved along with training", compared with DoG's $\max_{i\le K}\|x_i-x_0\|\to\|x_0-x^\star\|$.
- For the dynamic-$\eta_k$ discussion [A:527]: requires $\sum_{k=1}^K(v_k)^q\approx\frac1{q+1}(v_K)^{q+1}$, "which imposes requirements on the sequence $\{v_1,\dots,v_K\}$ ... and leads to future investigations".

## 4. Rules / parameterization tables

There is no parameterization table. The algorithmic rules:

**Algorithm 1: GOG based on AdaGrad-Norm** (`alg_god`) [B:304-319] (grey highlighting in the paper marks the modifications relative to AdaGrad-Norm: $p,q$, $s(x)=px^q$, $r_{k+1}$ in the update):
- Input: initial parameter $\rvx_1$, step size $\eta_k$ (default 1), objective $f(\rvx)$, $p,q$ [B:308]
- Initialize $v_1=0$ [B:309]; $s(x)=px^q$ [B:311]
- for $k=1$ to $K$ [B:312]:
  - $\rvg_k\in\partial f(\rvx_k,\xi_k)$ [B:313]
  - $v_{k+1}=v_k+\|\rvg_k\|^2$ [B:314]
  - $r_{k+1}=s(v_{k+1})$ [B:315]
  - $\rvx_{k+1}=\rvx_k-\eta_k\dfrac{r_{k+1}}{\sqrt{v_{k+1}}}\rvg_k$ [B:316]

**Algorithm 2: AdamG based on Adam** (`alg_adamg`) [B:320-339] (grey = changes relative to Adam):
- Input: initial parameter $x_1$, step size $\eta_k$ (default 1), $p,q$, $\beta_1,\beta_2,\beta_3$, $\epsilon$ [B:324]
- Initialize $m_1=0$, $v_1=0$, $r_1=0$ [B:325]; $s(x)=px^q$ [B:327]
- for $k=1$ to $K$ [B:328]:
  - $g_k\in\partial f(x_k,\xi_k)$ [B:329]
  - $v_{k+1}=\beta_2v_k+(1-\beta_2)g_k^2$ [B:330]
  - $\hat v_{k+1}=v_{k+1}/(1-\beta_2^k)$ [B:331]
  - $r_{k+1}=\beta_3r_k+(1-\beta_3)s(v_{k+1})$ [B:332]
  - $m_{k+1}=\beta_1m_k+(1-\beta_1)\,r_{k+1}\,g_k$ [B:333]
  - $\hat m_{k+1}=m_{k+1}/(1-\beta_1^k)$ [B:334]
  - $x_{k+1}=x_k-\min(\eta_k,1/\sqrt k)\dfrac{\hat m_{k+1}}{\sqrt{\hat v_{k+1}}+\epsilon}$ [B:336]
- Defaults [B:343]: "$\beta_1,\beta_2,\beta_3,\epsilon$ in Algorithm 2 have default values of 0.95, 0.999, 0.95, and $10^{-8}$ respectively."
- Text on the design [B:348-361]: $r_{k+1}=\beta_3r_k+(1-\beta_3)s(v_{k+1})$ "approximate[s] Adam's update of the Exponential Moving Average (EMA) w.r.t. the golden step size", $\beta_3\in[0,1)$; "inspired by D-Adapt Adam, we use EMA golden step size, $r_{k+1}$, in the gradient of first-moment estimation instead of the raw coefficient in the parameter updating step"; the term $1/\sqrt k$ "is a commonly adopted strategy appearing in optimizing stochastic problems against error caused by randomness in gradient estimation. We refer to it as a piratical practice [sic]".- Values used in all experiments [B:403]: $s(x)=0.2x^{0.24}$ ($p=0.2$, $q=0.24$), "the final formula slightly differs from our theoretical derivation, $p\to1/2,q\to1/4^-$, by a small coefficient" (Appendix `append_scale_golden`, [A:409-419]).
- $\eta_k$ in experiments [B:396-397]: "Unless otherwise specified, all Adam and Adam-type parameter-free optimizers are paired with a cosine learning rate scheduler. I.e., the default value of $\eta_k$ in AdamG, D-Adapt Adam and Prodigy Adam is set to 1 with extra cosine annealing decay strategy". Appendix A.3 compares with constant $\eta_k=1$ (Tables 10-11, section 7).
- Per-coordinate vs global: in GOG, $v$ is a scalar (sum of whole-vector squared norms); in AdamG, the Adam recursions are written with $g_k^2$ and $\sqrt{\hat v}$, i.e. coordinate-wise as in Adam. The paper does not state either explicitly in words; the notation ($\|\rvg_k\|^2$ in Algorithm 1, $g_k^2$ in Algorithm 2) is the evidence.

**Baselines and Adam grid** (setup, [B:395-396]): AdamG vs DoG (Ivgi et al.), DoWG (Khaled et al.), D-Adapt Adam (Defazio & Mishchenko), Prodigy Adam (Mishchenko & Defazio), Adam(1e-3) with cosine, and Adam at 1e-2, 1e-3, 1e-4, 1e-5; Appendix Tables 5-9 also list SGD-M at 1e-2, 1e-3, 1e-4 and SGD at 1e-2, 1e-3, 1e-4 for the CIFAR-10 table only (Table 5, [A:43-48]).

## 5. Theorems, lemmas, propositions, corollaries

**Corollary 3.3** (`corollary_convergence`; "A simple variant of Thm. 2 in Wang et al. 2023") [B:167-176]. Given Assumptions 3.1 and 3.2, for AdaGrad-Norm with any learning rate $\eta>0$, we have in expectation that
$$\min_{k\in[K]}\|\nabla f(\rvx_k)\|^2\le\frac1{\mathcal O(\sqrt{v_K})}\bigg(\frac4\eta(f(\rvx_1)-f^\star)+2D_1\xi(0)+\Big(2(L\eta D_1)^2+D_1(L\eta)^2+\tfrac12D_0\Big)\frac4{\sqrt{v_0}}+2L\eta\ln v_K\bigg),$$
where $K$ denotes total steps and $v_K$ "is accumulated sum of the squared gradient norm (see Algorithm 1)". Restated as Corollary C.1 (`app_corollary_convergence`) [A:372-379] with the same display. Proof idea [A:381-403]: start from the inequality extracted from Wang et al.'s Theorem 2, $\frac14\eta\sum_k\mathbb E\big[\|f(\rvx_k)\|^2/\sqrt{v_{k-1}}\big]\le f(\rvx_1)-\mathbb E f(\rvx_K)+\frac{\eta D_1}2\mathbb E[\xi(0)-\xi(T)]+(2\eta(L\eta D_1)^2+\eta D_1(L\eta)^2+\frac\eta2D_0)\frac1{\sqrt{v_0}}+\frac L2\eta^2(\mathbb E\ln v_K-\mathbb E\ln v_0)$ [A:384-385] (the source writes $\|f(\rvx_k)\|^2$ in this display; see 9a); use the Wang et al. fact $\sum_k\mathbb E\big[\|\nabla f\|^2/\sqrt{v_{k-1}}\big]\ge\mathbb E\big[\sum\|\nabla f\|^2/\sqrt{v_K}\big]\ge(\mathbb E\sqrt{\sum\|\nabla f\|^2})^2/\mathbb E\sqrt{v_K}$ [A:389], multiply through by $\mathbb E\sqrt{v_K}$ [A:393-395], and apply the fact that $\mathbb E[\sqrt{v_K}/K]=\mathcal O(1/\sqrt K)$ (cited to Wang et al.) [A:397-401].

**Consequences used for the design** [B:179-190]: write the right-hand side as $h(\eta)$ in $\eta$. "We note that the accumulated gradient norm $v_K$ increases; therefore, $h(\eta)$ must be a decreasing sequence to achieve tuning-free convergence." Two cases preserving tuning-free convergence: Case 1, $\eta$ constant; Case 2, $\eta$ "constant but dynamic w.r.t. $K$", one solution $\eta=(v_K)^q$ with $0<q<\frac14$ and $v_K>1$, so that $h(\eta)=\gamma_1(v_K)^{2q-\frac12}+\gamma_2(v_K)^{q-\frac12}\ln v_K+\gamma_3(v_K)^{-q-\frac12}$ is continually decreasing as $v_K$ grows.

**Descent-lemma remark** [B:193-198]: "the general updating step, which can be easily derived from the descent lemma of smooth function: $f(\rvx_{k+1})\le f(\rvx_k)-\eta_k\nabla f(\rvx_k)\rvg_k+\eta_k^2L\|\rvg_k\|^2$. Since the right-hand side ... forms a quadratic function w.r.t. $\eta$, the (worst-case) optimal progressive step-size $\eta^{\text{opt}}=\frac12\eta^{\text{div}}$."

**Domain of $\eta$** [B:219-223]. From requiring each of $\frac{\gamma_1\eta^2}{\sqrt x}$, $\frac{\gamma_2\eta\ln x}{\sqrt x}$, $\frac{\gamma_3}{\eta\sqrt x}$ to vanish as $x\to\infty$: $\mathcal O(\eta)=\big(<\mathcal O(x^{1/4})\big)\cap\big(<\mathcal O(\sqrt x/\ln x)\big)\cap\big(>\mathcal O(x^{-1/2})\big)=\mathcal O(x^t)$ with $t\in(-\frac12,\frac14)$. Two cases then considered: $\eta:=x^t$ with $t\in(-\frac12,\frac14)$ (Case 2) and $\eta$ constant (Case 1), "which covers the above domain".

**Case 2 expectation** [B:228-238]. For $x\sim\mathcal U(C_1,C_2)$, $C_2\gg C_1>1$, $\eta=x^t$:
$$\mathbb E\frac1{\sqrt x}\Big(\gamma_1\eta^2+\gamma_2\eta\ln x+\frac{\gamma_3}\eta\Big)=\frac1{C_2-C_1}\int_{C_1}^{C_2}\gamma_1x^{-\frac12+2t}+\gamma_2x^{-\frac12+t}\ln x+\gamma_3x^{-\frac12-t}\,dx$$
$$=\frac1{C_2-C_1}\bigg(\frac{\gamma_1}{\frac12+2t}x^{\frac12+2t}+\frac{\gamma_2}{\frac12+t}x^{\frac12+t}\ln x-\frac{\gamma_2}{(\frac12+t)^2}x^{\frac12+t}+\frac{\gamma_3}{\frac12-t}x^{\frac12-t}\bigg)\Big|_{C_1}^{C_2}\approx\mathcal O\Big(\frac{C_2^{\frac12+2t}-C_1^{\frac12+2t}}{C_2-C_1}\Big)\approx\mathcal O\big(C_2^{-\frac12+2t}\big).$$
"Since $t\in(-\frac12,\frac14)$, it is straightforward to observe that $\eta=\lim_{t\to\frac14^-}x^t$ attains highest expectation value with $\mathbb E[h(x,\eta)]\approx\mathcal O(C_2^{-\frac12+2\cdot\frac14})=\mathcal O(1)$."

**Case 1 expectation** [B:240-247]. For $\eta$ constant:
$$\mathbb E\frac1{\sqrt x}\Big(\gamma_1\eta^2+\gamma_2\eta\ln x+\frac{\gamma_3}\eta\Big)=\frac1{C_2-C_1}\Big(2\big(\gamma_1\eta^2+\tfrac{\gamma_3}\eta\big)\sqrt x\Big|_{C_1}^{C_2}+\gamma_2\eta\big(2\sqrt x\ln x-4\sqrt x\big)\Big|_{C_1}^{C_2}\Big)\approx\mathcal O\Big(\frac{\ln C_2-\ln C_1}{\sqrt{C_2-C_1}}\Big)\approx\mathcal O\Big(\frac{\ln C_2}{\sqrt{C_2}}\Big).$$

**Conclusion of the derivation** [B:252]: "Since $\eta^{\text{gold}}$ desires the maximum expectation and $\mathcal O_{\text{Case 1}}(\frac{\ln C_2}{\sqrt{C_2}})\ll\mathcal O_{\text{Case 2}}(1)$, we conclude that $\eta^{\text{gold}}=\frac12\lim_{t\to\frac14^-}x^t$, where $\to1/4^-$ denotes approaching from the negative side, is the desired golden step size that achieves the maximum expectation under the defined constraint." Hence the numerator $s(x)=px^q$ with $p\to\frac12$, $q\to\frac14^-$ [B:294]. The paper remarks that $\eta^{\text{gold}}$ is independent of $\gamma_1,\gamma_2,\gamma_3$, "further reinforcing the notion that rescaling function will not alter its trajectory" [B:269].

**Theorem 3.4** (`theorem_ngd`; "Example adopted from Levy 2017, Grimmer 2019") [B:272-279]. Suppose that $f$ is convex (bounded below by $f^\star:=f(\rvx^\star)$) and satisfies Assumption 3.1. If we run NGD $\rvx_{k+1}=\rvx_k-\eta\frac{\nabla f(\rvx)}{\|\nabla f(\rvx)\|}$, we have
$$\min_{k=0,\dots,K-1}(f(\rvx_k)-f^\star)\le\frac L2\Big(\frac{D_0^2}{2\eta K}+\frac\eta2\Big)^2,$$
where $D_0:=\|\rvx_0-\rvx^\star\|$, and $\eta^{\text{opt}}=\frac{D_0}{\sqrt K}$. Used only to illustrate scale-freeness: NGD is scale-free, $\eta^{\text{opt}}$ unchanged under $f\to\alpha f$; "if we can approximate $D_0$ dynamically, then NGD qualifies as parameter-free" [B:263]. No proof is given in the paper (cited).

**Dynamic step size, Appendix D.2** [A:509-529]. Considering $\eta_k:=(v_k)^q$ (lower-case $k$): "we can update our Corollary 3.3 as a time-varying learning rate $\eta_k$, then, we have a similar form of conclusion"
$$\min_{k\in[K]}\|\nabla f(x_k)\|^2\le\frac1{\mathcal O(\sqrt{v_K})}\Big(c_1\frac{\sum_{k=1}^K\eta_k^3}{\sum_{k=1}^K\eta_k}+c_2\frac{\sum_{k=1}^K\eta_k^2}{\sum_{k=1}^K\eta_k}\ln v_K+c_3\frac1{\sum_{k=1}^K\eta_k}\Big),$$
$c_1,c_2,c_3$ "the corresponding coefficients" (stated without proof). Substituting $\eta_k=(v_k)^q$ and assuming $\sum_k(v_k)^q\approx\frac1{q+1}(v_K)^{q+1}$: right-hand side $\to\mathcal O\big(\frac1{\sqrt{v_K}}((v_K)^{2q}+(v_K)^q\ln v_K+(v_K)^{-q-1})\big)$ [A:522-526]. The paper states that the first two terms match the constant-$\eta$ analysis and that "the difference in the last term does not affect the conclusion" [A:529]; hence "our algorithm design, $\eta_k=(v_k)^q$, is (possibly) naturally compatible with analysis". The text says the first and second terms need the $\sum v_k^q$ condition ("which imposes requirements on the sequence... and leads to future investigations") and calls these "some wild assumptions" [A:515].

**Dynamic step size, case 2 w.r.t. $K$** [A:511]: "$\eta:=(v_K)^q$ can be considered as a constant value that obeys Corollary 3.3 and the analysis in Section 3.2."

## 6. Derivation logic / heuristics

In the paper's order ([B:128-137, 159-269, 284-299, 345-361]):
1. Choose AdaGrad-Norm as the base because it "converges when optimizing non-convex objectives under affine noise variance and bounded smoothness" and has tuning-free convergence (final convergence unaffected by $\eta$) [B:161-163].
2. Corollary 3.3 gives a bound that, as a function of $\eta$, is $h(\eta)=\frac1{\sqrt{v_K}}(\gamma_1\eta^2+\gamma_2\eta\ln v_K+\gamma_3/\eta)$. $h$ must decrease as $v_K$ grows to retain tuning-free convergence; this restricts $\eta$ (constant, or $(v_K)^q$ with $0<q<\frac14$) [B:179-190].
3. From the descent lemma, the worst-case optimal step is half the divergence threshold [B:193-198].
4. Combine: golden step size $=\frac12\arg\max_\eta\mathbb E_xh(x,\eta)$ subject to the convergence constraint (the maximum of the bound being used as the proxy for the largest/divergent step) [B:206-212].
5. Solve by comparing the constant-$\eta$ and $\eta=x^t$ families under a uniform prior on $x=v_K$; the exponent $t\to\frac14^-$ wins [B:217-252].
6. Embed as numerator $s(x)=px^q$; replace the unknown $v_K$ by the running $v_k$ (analogy with DoG's distance approximation) to get GOG [B:287-299].
7. Move to Adam: an EMA $r_{k+1}$ of the numerator folded into the first moment (as in D-Adapt Adam), plus a $\min(\eta_k,1/\sqrt k)$ factor "against error caused by randomness" [B:345-364].
8. Practical constants: $p=0.2$ and $q=0.24$ instead of $\frac12$ and $\frac14^-$ [B:403]; the effect of $p=0.5$ is studied in Appendix D.1 [A:409-419].
9. Motivation for reliability [B:34-58]: "the state-of-the-art parameter-free optimizers exhibit unstable performance when confronted with diverse optimization problems", e.g. "a default choice like Adam(1e-3) with a cosine decay learning rate scheduler outperformed existing parameter-free optimizers in certain optimization scenarios" [B:34-36].
10. Scale-free discussion [B:258-269]: see sections 2 and 5.
11. Related work claims [B:110-126]: search-based parameter-free methods are expensive; estimating problem properties (Polyak step size, DoG-type distance ratio $\frac{\max_{i\le K}\|\rvx_i-\rvx_0\|\to\|\rvx_0-\rvx^\star\|}{\sqrt{\sum_{i=1}^K\|\rvg_i\|^2}}$) "lacks convincing theoretical guarantees over nonconvex problems" [B:123-124]; coin-betting approaches [B:121].

## 7. Empirical claims

**Tasks and setup** [B:394-404, A:15-23]. 42 tasks [B:404,409] (see 9a on a 43 in a footnote). Image: full fine-tuning of pretrained (20 epochs) and training from random initialisation (100 epochs) DenseNet121, ResNet18, ViT-B/16, VGG11 on CIFAR10, CIFAR100, Tiny-ImageNet (3 datasets x 4 models x 2 = 24 tasks); batch size 1024; input sizes 32x32, 32x32, 64x64 [A:17]. Language: full fine-tuning of pretrained BERT on GLUE (3 epochs) (9 tasks) and LoRA fine-tuning of GPT2 on GLUE (9 tasks); batch size 32, LoRA rank 4 [A:19]. 3 seeds; all experiments on a single NVIDIA RTX A5000 (24 GB); image task per setting "within 5 hours" using less than 15 GB; language "within 8 hours" under 10 GB [A:23]. Hyperparameters of the optimizers: as in section 4 (AdamG: $p=0.2$, $q=0.24$, $\eta_k=1$ with cosine, $\beta=(0.95,0.999,0.95)$, $\epsilon=10^{-8}$). No other baseline hyperparameter is stated.

**Table 1** (`tab_intro_probility`) [B:65-85]: "Practical probability of achieving close performance of best manually tuning Adam" and "Averaged Performance Gap with best manually tuning Adam. (%)"; derived from Table 4. Cells (columns DoG, DoWG, GOG, D-Adapt Adam, Prodigy Adam, Adam(1e-3), AdamG): probability 0.49, 0.31, 0.53, 0.46, 0.56, 0.56, **0.76**; gap (%) 9.9, 12.9, 9.3, 18.5, 8.2, 15.5, **3.0**.

**Table 4** (`tab_stability`) [B:679-716] ("Reliability demonstrates the statistical property of parameter-free optimizers. Solution quality shows an average performance gap to the solution from the best manual tuned Adam."), columns Adam(1e-2), Adam(1e-3), Adam(1e-4), Adam(1e-5), Avg.:

| Metric | Algorithm | 1e-2 | 1e-3 | 1e-4 | 1e-5 | Avg. |
|---|---|---|---|---|---|---|
| Reliability ratio | DoG | 2/5 | 7/14 | 7/15 | 5/8 | 0.49 |
| | DoWG | 2/5 | 3/14 | 8/15 | 1/8 | 0.31 |
| | GOG | 2/5 | 2/14 | 9/15 | 8/8 | 0.53 |
| | D-Adapt Adam | 4/5 | 10/14 | 3/15 | 1/8 | 0.46 |
| | Prodigy Adam | 1/5 | 12/14 | 7/15 | 6/8 | 0.56 |
| | Adam(1e-3) | 4/5 | 14/14 | 7/15 | 0/8 | 0.56 |
| | AdamG | 2/5 | 11/14 | 15/15 | 7/8 | **0.76** |
| Solution quality | DoG | 9.0 | 13.1 | 13.8 | 3.8 | 9.9 |
| | DoWG | 13.5 | 10.6 | 8.3 | 19.0 | 12.9 |
| | GOG | 13.2 | 17.5 | 5.3 | 1.1 | 9.3 |
| | D-Adapt Adam | 2.6 | 11.3 | 23.2 | 37.0 | 18.5 |
| | Prodigy Adam | 7.6 | 5.5 | 14.4 | 5.5 | 8.2 |
| | Adam(1e-3) | 2.6 | 0.0 | 10.9 | 48.4 | 15.5 |
| | AdamG | 6.5 | 3.5 | 0.3 | 1.6 | **3.0** |

Footnotes [B:708-711]: $^{[a]}$ "The denominators of each entity in a row denote that the numbers of best optimizer for each task count for Adam(1e-2), Adam(1e-3), Adam(1e-4), and Adam(1e-5) are 5, 14, 15, 8 regarding the total 43 tasks." $^{[b]}$ "Each entity, e.g., 2/5 denotes that the parameter-free optimizer has less than 5% performance drop compared to the corresponding best hand-tuning Adam for 2 tasks in all 5 tasks." $^{[c]}$ "The average operation considers an even task distribution over Adam optimizers."

Claims [B:415-424, 435-438]: AdamG "exhibits the highest average reliability ratio" and "achieves the best average solution quality"; "In terms of convergence speed, the proposed AdamG achieves competitive performance with the best optimizer across all the conducted optimization tasks" [B:433]; GOG "achieves the best performance in terms of reliability and solution quality" among the non-accelerated optimizers (comparing GOG, DoG, DoWG; Table 4) [B:437-438].

**Tables 2 and 3** (test accuracy / GLUE metric, mean of 3 seeds; $^\times$ = "at least 5% lower than the best Adam, which is highlighted in bold" [B:514]). Table 2 columns: pretrained 20-epoch DenseNet, ResNet, ViT-B, VGG, then random-init 100-epoch DenseNet, ResNet, ViT-B, VGG. `*` = the paper's bold (best Adam), `x` = the paper's $^\times$. (Standard deviations are in Tables 5-9.) [B:457-519]

| CIFAR10 | DN pre | RN pre | ViT pre | VGG pre | DN rand | RN rand | ViT rand | VGG rand |
|---|---|---|---|---|---|---|---|---|
| Adam(1e-2) | 69.4 | 80.5 | 21.2 | 13.1 | *79.6 | *85.3 | 25.6 | 10.0 |
| Adam(1e-3) | *88.1 | *92.4 | 75.8 | 84.5 | 75.4 | 84.9 | 36.4 | *77.3 |
| Adam(1e-4) | 81.2 | 85.4 | *77.3 | *84.6 | 53.4 | 63.2 | *56.3 | 71.0 |
| Adam(1e-5) | 64.3 | 72.3 | 57.9 | 77.2 | 48.2 | 58.3 | 29.3 | 61.8 |
| DoG | 78.4x | 88.3 | 63.7x | 80.5 | 62.2x | 71.1x | 54.8 | 72.9 |
| DoWG | 80.4x | 86.4x | 67.1x | 80.7 | 53.9x | 65.5x | 50.8x | 52.7x |
| GOG | 79.5x | 85.7x | 68.6x | 82.6 | 54.7x | 66.3x | 53.7 | 66.3x |
| D-Adapt Adam | 88.2 | 91.6 | 77.3 | 71.2x | 72.3x | 83.3 | 11.3x | 49.1x |
| Prodigy Adam | 87.4 | 90.9 | 79.5 | 86.1 | 64.0x | 73.7x | 21.1x | 75.5 |
| AdamG | 86.1 | 91.1 | 78.6 | 87.3 | 68.1x | 75.9x | 58.1 | 77.4 |

| CIFAR100 | DN pre | RN pre | ViT pre | VGG pre | DN rand | RN rand | ViT rand | VGG rand |
|---|---|---|---|---|---|---|---|---|
| Adam(1e-2) | 37.3 | 45.0 | 7.3 | 1.0 | *47.2 | 52.1 | 8.4 | 1.0 |
| Adam(1e-3) | *65.2 | *72.8 | 49.7 | 53.6 | 45.0 | *57.5 | 13.1 | 13.4 |
| Adam(1e-4) | 55.7 | 62.3 | *51.1 | *60.1 | 23.2 | 36.4 | *27.8 | *33.5 |
| Adam(1e-5) | 20.6 | 29.0 | 13.8 | 43.5 | 20.0 | 32.1 | 8.9 | 24.3 |
| DoG | 50.6x | 69.0 | 30.7x | 56.4 | 33.6x | 47.4x | 29.2 | 31.8 |
| DoWG | 55.7x | 65.3x | 40.4x | 56.2 | 26.7x | 38.1x | 24.9 | 1.0x |
| GOG | 54.2x | 61.7x | 35.7x | 56.8 | 25.0x | 33.7x | 27.2 | 25.0x |
| D-Adapt Adam | 65.4 | 71.8 | 53.6 | 43.0x | 43.7x | 55.7 | 1.0x | 29.2 |
| Prodigy Adam | 64.4 | 72.1 | 55.9 | 62.4 | 42.0x | 53.7 | 5.7x | 41.2 |
| AdamG | 62.6 | 70.4 | 54.5 | 63.1 | 35.4x | 44.9x | 31.5 | 42.1 |

| Tiny-ImageNet | DN pre | RN pre | ViT pre | VGG pre | DN rand | RN rand | ViT rand | VGG rand |
|---|---|---|---|---|---|---|---|---|
| Adam(1e-2) | 38.5 | 43.4 | 3.9 | 0.5 | 37.2 | 45.5 | 1.6 | 0.5 |
| Adam(1e-3) | *62.9 | *63.0 | *57.3 | 12.1 | *39.2 | *50.9 | 7.4 | 16.9 |
| Adam(1e-4) | 59.5 | 60.0 | 56.5 | *59.6 | 16.8 | 35.7 | *16.4 | *35.2 |
| Adam(1e-5) | 35.2 | 24.8 | 20.9 | 51.3 | 16.0 | 24.9 | 10.9 | 22.0 |
| DoG | 61.4 | 69.1 | 49.5x | 57.4 | 34.5 | 45.5x | 14.2 | 24.9x |
| DoWG | 60.7 | 61.1 | 45.3x | 57.2 | 24.4x | 28.5x | 15.5 | 7.8x |
| GOG | 60.4 | 58.4 | 41.2x | 58.4 | 22.4x | 31.1x | 17.2 | 20.4x |
| D-Adapt Adam | 60.2 | 60.3 | 64.5 | 23.1x | 36.0 | 47.3 | 1.2x | 27.4x |
| Prodigy Adam | 62.0 | 63.6 | 63.2 | 58.8 | 40.5 | 53.6 | 8.1x | 33.8 |
| AdamG | 62.7 | 64.2 | 60.2 | 59.7 | 26.3x | 39.0x | 16.9 | 35.9 |

Table 3 (`tab_bert`, "Performance of fine-tuning pre-trained BERT with GLUE benchmark & Epoch 3 under 3 different seeds") [B:592-636]; metrics CoLA Matthews corr., SST-2 Acc., MRPC F1, STS-B Pearson corr., QQP F1, MNLI matched acc., QNLI Acc., RTE Acc., WNLI Acc.:

| BERT | CoLA | SST-2 | MRPC | STS-B | QQP | MNLI | QNLI | RTE | WNLI |
|---|---|---|---|---|---|---|---|---|---|
| Adam(1e-2) | 0.0 | 50.3 | 54.1 | nan | 17.9 | 33.0 | 49.5 | 49.1 | *52.1 |
| Adam(1e-3) | 0.0 | 50.3 | 81.2 | nan | 0.0 | 32.1 | 49.8 | 50.9 | 52.1 |
| Adam(1e-4) | 48.4 | 77.1 | 87.0 | 88.0 | 17.9 | 77.7 | 85.3 | 63.9 | 47.4 |
| Adam(1e-5) | *57.2 | *92.5 | *88.5 | *88.5 | *87.2 | *84.1 | *91.3 | *65.8 | 38.0 |
| DoG | 51.3x | 91.4 | 83.2x | 88.2 | 85.5 | 83.1 | 90.6 | 51.9x | 57.3 |
| DoWG | 17.5x | 74.8x | 82.3x | 88.1 | 55.8x | 59.5x | 74.68x | 51.1x | 52.1 |
| GOG | 53.8 | 91.5 | 89.7 | 88.5 | 85.1 | 82.5 | 90.8 | 66.2 | 52.1 |
| D-Adapt Adam | 0.0x | 76.6x | 81.2x | nan x | 0.0x | 66.1x | 73.9x | 61.3 | 52.1 |
| Prodigy Adam | 53.5 | 91.5 | 82.0x | 57.6x | 87.3 | 83.1 | 90.8 | 65.8 | 46.5x |
| AdamG | 50.6x | 90.9 | 87.0 | 88.7 | 87.1 | 83.9 | 89.8 | 65.2 | 52.1 |

| GPT2 + LoRA | CoLA | SST-2 | MRPC | STS-B | QQP | MNLI | QNLI | RTE | WNLI |
|---|---|---|---|---|---|---|---|---|---|
| Adam(1e-2) | 0.0 | 50.3 | 70.8 | 1.2 | 32.7 | 32.3 | 50.0 | 52.5 | *48.4 |
| Adam(1e-3) | *13.0 | 88.1 | *84.5 | *84.9 | 67.3 | 75.6 | 82.4 | 60.0 | 42.3 |
| Adam(1e-4) | 9.0 | *90.8 | 81.3 | 83.7 | *81.8 | *78.8 | *84.9 | *61.6 | 44.1 |
| Adam(1e-5) | 1.3 | 88.1 | 78.1 | 14.7 | 77.1 | 72.8 | 79.8 | 51.5 | 47.9 |
| DoG | 3.0x | 64.2x | 80.4 | -18.3x | 43.0x | 43.8x | 51.7x | 50.1x | 48.8 |
| DoWG | 3.5x | 90.4 | 80.7 | 77.7x | 77.4 | 72.8x | 81.9 | 50.8x | 46.9 |
| GOG | 3.1x | 90.0 | 52.6x | 13.5x | 77.2 | 73.7x | 81.4 | 53.1x | 52.1 |
| D-Adapt Adam | 0.5x | 55.2x | 63.5x | 4.5x | 27.6x | 32.8x | 50.2x | 50.8x | 50.7 |
| Prodigy Adam | 0.0x | 85.7x | 81.0 | 35.1x | 27.5x | 33.1x | 52.2x | 50.9x | 51.6 |
| AdamG | 24.2 | 90.9 | 82.6 | 83.9 | 80.8 | 78.8 | 86.0 | 58.0 | 49.8 |

(The GPT2 block is printed as the lower half of Table 3, [B:618-629]. Table 5's SGD-M and SGD baseline rows [A:43-48] are not transcribed here.) Appendix Tables 5-9 repeat these with $\pm$ standard deviations over 3 seeds ([A:31-211]); for BERT/GPT2 they report two metrics for MRPC (F1 & Acc.), STS-B (Pearson & Spearman), QQP (F1 & Acc.), MNLI (matched & mismatched); Table 5 additionally lists SGD-M(1e-2, 1e-3, 1e-4) and SGD(1e-2, 1e-3, 1e-4) for CIFAR10 [A:43-48]. Notable individual cells (from these tables): Prodigy Adam ViT-B/16 random init CIFAR10 21.1±8.2 (best Adam 56.3), CIFAR100 5.7±1.6 (best 27.8); D-Adapt Adam same tasks 11.3±1.2 and 1.0±0.1; D-Adapt Adam VGG11 random init CIFAR10 49.1±27.7 [A:61-62, 96-97]; on GPT2 LoRA, Prodigy Adam and D-Adapt Adam collapse on several tasks (e.g. QQP F1 27.5 and 27.6, MNLI matched 33.1 and 32.8) while AdamG scores 80.8 and 78.8 [A:198-200].

**Robustness against LR decay** (Appendix A.3, Tables 10 and 11) [A:214-273]: "AdamG is robust to the decay strategy ... The two methods show no noticeable performance gap" [A:218-220]. Table 10 (CIFAR10; DN, RN, ViT-B, VGG pretrained then random init): AdamG 86.1, 91.1, 78.6, 87.3, 68.1, 75.9, 58.1, 77.4; Modified AdamG ($\eta_k=1$) 85.6, 91.1, 77.6, 86.7, 68.3, 75.6, 57.1, 76.1. Table 11 (BERT, GLUE single metrics): AdamG 50.6, 90.9, 87.0, 88.7, 87.1, 83.9, 89.8, 65.2, 52.1; Modified AdamG 49.9, 90.3, 87.7, 88.5, 87.1, 83.5, 90.0, 67.3, 52.1.

**Scaling of $p$** (Appendix D.1, Tables 12-14) [A:409-506]. "AdamG (0.5)" uses $s(x)=0.5x^{0.24}$. Findings: AdamG (0.5) "generally improves the performance on image tasks and fine-tuning LoRA on GPT2, but results in performance decay when fine-tuning BERT"; reliability: "enhances adaptability on tasks that prefer a large LR Adam and reduces the adaptability on tasks that prefer a small LR Adam"; "the scaling $p$ potentially shifts the covering but may not damage the range" [A:415-419]. Table 14 (reliability): AdamG 2/5, 11/14, 15/15, 7/8, avg 0.76; AdamG (0.5) 4/5, 13/14, 15/15, 0/8, avg 0.68 [A:499-500]. Table 12 rows for AdamG (0.5): CIFAR10 87.4, 92.9, 79.6, 87.4, 74.5x, 82.4, 58.8, 78.8; CIFAR100 65.0, 74.0, 54.9, 63.7, 43.8, 53.4, 32.5, 42.7; Tiny-ImageNet 63.6, 65.4, 64.1, 57.7, 34.8, 45.4, 17.9, 33.7 [A:437,441,446]. Table 13 (BERT) AdamG (0.5): 0.0x, 50.9x, 81.2x, 26.3x, 0.0x, 36.6x, 49.5x, 50.9x, 52.1; (GPT2 LoRA) AdamG (0.5): 31.0, 90.4, 82.8, 85.4, 82.7, 79.9, 86.7, 56.4, 52.6 [A:472,479].

**Stated limitations** [B:902-907]: (1) theoretical guarantees: the convergence proof framework of Wang et al. "relies on the collective behavior of AdaGrad-Norm step size throughout the entire training trajectory. The diverging step size for AdaGrad-Norm is not directly connected to the one derived from the progressive updating formula"; (2) "it fails on some tail tasks possibly due to its expectation mechanism".

## 8. Reference code pointers

- No code repository is named in the source. The Computer-resources paragraph [A:23] lists only hardware. No pseudocode other than Algorithms 1 and 2 (section 4 above).
- External methods used as baselines are cited, not linked: DoG, DoWG, D-Adapt Adam, Prodigy Adam.

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. **VERIFIED, scale-free claim contradicts the algorithm.** The paper defines scale-free as "multiplying $f$ by a constant factor $\alpha>0$ ... does not change the method's trajectory at all" [B:260], then writes that $\eta^{\text{gold}}$ is independent of $\gamma_1,\gamma_2,\gamma_3$, "further reinforcing the notion that rescaling function will not alter its trajectory" [B:269]. But the implemented step contains $s(v)=pv^q$ of the (squared-)gradient accumulator. Under $f\to\alpha f$: $g\to\alpha g$, $v\to\alpha^2v$. GOG's update $\eta_k\,p\,v^q g/\sqrt v=\eta_k\,p\,v^{q-1/2}g$ scales as $\alpha^{2q-1}\cdot\alpha=\alpha^{2q}$ (for $q\to\frac14$: $\alpha^{1/2}$; for $q=0.24$: $\alpha^{0.48}$). AdamG's $\hat m/\sqrt{\hat v}$ contains $r\propto v^q$ the same way, so its per-coordinate step is also $\propto\alpha^{2q}$. So the trajectory is not scale-invariant (unlike Adam). The independence of $\gamma_i$ in the derivation does not imply trajectory invariance.
2. **VERIFIED, footnote count.** Table 4 footnote $^{[a]}$ says the category counts $5,14,15,8$ are "regarding the total 43 tasks" [B:708]; $5+14+15+8=42$, and the text says 42 tasks [B:404, 409, A:29]. (The bold marks in Tables 2-3 give 5, 14, 15, 8 categories: 5+14+15+8 = 42, consistent with 42.)
3. **VERIFIED, Table 4 arithmetic rounding.** The averages in the Reliability rows are truncated for most rows and rounded for others: recomputed averages of the four ratios are DoG 0.498 (printed 0.49), DoWG 0.318 (0.31), GOG 0.536 (0.53), D-Adapt 0.4598 (0.46), Prodigy 0.568 (0.56), Adam(1e-3) 0.567 (0.56), AdamG 0.765 (0.76). Differences $\le0.01$; the ranking is unaffected.
4. **VERIFIED by recomputation (consistency check, not an error).** Recomputing Table 4 from the transcribed Tables 2-3 (category = which Adam LR has the bold cell, success = drop $<5$ absolute points, `nan` scored as 0 for the gap) reproduces every reliability count exactly (e.g. AdamG 2/5, 11/14, 15/15, 7/8; Prodigy 1/5, 12/14, 7/15, 6/8) and all solution-quality entries within 0.1 (rounding of the 1-decimal table), except one: Adam(1e-3) in the 1e-5 column recomputes to 48.9, printed 48.4 (and the average 15.6 vs 15.5). Cause not identified (SUSPECTED: handling of the two `nan` STS-B cells). The 5% threshold is in absolute points: Prodigy BERT CoLA 53.5 vs best 57.2 (drop 3.7 absolute, 6.5% relative) carries no $^\times$.
5. **VERIFIED, undefined/zero $v_0$ in the corollary.** Corollary 3.3 contains $\frac4{\sqrt{v_0}}$ [B:173] but Algorithm 1 initialises $v_1=0$ [B:309] and no $v_0$ is defined; with $v_0=0$ the bound is infinite. (Wang et al.'s AdaGrad-Norm uses $v_0>0$; the paper does not state it.) Also the proof's inequality shows $\|f(\rvx_k)\|^2$ where $\|\nabla f(\rvx_k)\|^2$ is meant [A:384, 389], $\xi(T)$ where $\xi(K)$ presumably, and the final statement drops the $-\ln v_0$ term present in [A:385, 395].
6. **VERIFIED, constant-$\eta$ corollary vs state-dependent $\eta$.** Corollary 3.3 is for constant $\eta>0$; GOG/AdamG use $\eta_k r_{k+1}/\sqrt{v_{k+1}}$ with $r_{k+1}=s(v_{k+1})$ depending on the trajectory. The paper acknowledges the gap ("$v_K$ approximated with $v_k$", Appendix D.2, limitation 1), so this is a stated weakness rather than a hidden error; the Appendix D.2 time-varying bound is asserted without proof [A:517-520].
7. **SUSPECTED / VERIFIED (last part), logic of the "golden" definition.** The derivation maximises $\mathbb E_xh(x,\eta)$, an *upper bound* on the minimum squared gradient norm, and interprets the maximiser as the divergence step size [B:212]; a larger bound is not evidence of divergence (a loose bound can be large for a harmless step). Also, the paper's estimate [B:234-236] keeps only the $\gamma_1$ term, $\mathcal O(C_2^{-1/2+2t})$. Keeping all terms of the integral just above it, the order is $C_2^{-1/2+\max(2t,-t)}$: for $t<0$ the $\gamma_3x^{-1/2-t}$ term dominates. As $t\to-\frac12^+$ this gives $C_2^{0}=\mathcal O(1)$, the same order as $t\to\frac14^-$, so the two endpoints tie at the paper's own $\mathcal O(\cdot)$ level and [B:238]'s "$t\to\frac14^-$ attains the highest expectation" is not supported by its estimate (VERIFIED from [B:234-236]). The expectation has no maximiser on the open interval; the paper takes the boundary limit $t\to\frac14^-$, where the constraint $\lim h=0$ is borderline ($h\to\mathcal O(1)$ at $t=\frac14$). The uniform distribution assumed for $x=v_K$ [B:228] is not justified in the text.
8. **SUSPECTED, descent lemma constant.** [B:195] writes $f(\rvx_{k+1})\le f(\rvx_k)-\eta_k\nabla f(\rvx_k)\rvg_k+\eta_k^2L\|\rvg_k\|^2$ (missing inner-product notation, and a factor $L$ where the standard bound for an $L$-smooth function has $\frac L2$). The "half the divergence step" conclusion is independent of this constant.
9. **VERIFIED, typos.** "$\gamma_1,\gamma_1,$ and $\gamma_3$" [B:183]; "piratical practice" for "practical" [B:361]; Case 2 on [B:189] allows $0<q<\frac14$ while the domain derived later is $t\in(-\frac12,\frac14)$ [B:219]; in the integral at [B:231] the lower limit is written $C_{c1}$; Table 3 prints DoWG QNLI "74.68" [B:611] vs 74.6 in Table 8 [A:157].
10. **SUSPECTED, copy-paste in Table 8.** The BERT row Adam(1e-4), QQP entry is "17.9±25.4&54.4±12.4" [A:153], identical to the Adam(1e-2) row [A:151] although all other metrics for Adam(1e-4) are healthy (MNLI 77.7, QNLI 85.3) while the 1e-2 run is diverged. It does not change any category assignment (best BERT QQP is Adam(1e-5), 87.2).
11. **SUSPECTED, WNLI tasks.** The BERT WNLI column shows the identical value 52.1 (std 6.0) for Adam(1e-2), Adam(1e-3), DoWG, GOG, D-Adapt Adam and AdamG [A:151,152,157,158,159,161], consistent with majority-class prediction (WNLI is near chance). Two of the five tasks in the "Adam(1e-2)" category (BERT WNLI, GPT2 WNLI) are such chance-level tasks, so the reliability denominators in that category are partly noise.
12. **VERIFIED, missing marker.** Table 12 (appendix) Tiny-ImageNet, ResNet random-init, AdamG (0.5) = 45.4 versus best Adam 50.9 (Table 2): drop 5.5 $\ge5$, so it should carry $^\times$, and the reliability entry 13/14 in Table 14 (1e-3 category) counts it as a failure; the active line [A:446] has no $^\times$ (the commented-out line [A:445] had one).
14. **VERIFIED, Table 14 row.** GPT2 RTE for AdamG (0.5) is 56.4 [A:479] against the best Adam(1e-4) 61.6 [A:192], a 5.2-point drop that fails the 5-point rule. The recomputed AdamG (0.5) reliability row is 4/5, 13/14, 14/15, 0/8 (average 0.67), not the printed 4/5, 13/14, 15/15, 0/8 and 0.68 [A:500].
15. **Nit.** The appendix corollary says "Let Assumptions 1 and 2 hold" [A:374]; the main text numbers them 3.1 and 3.2.
13. **Ambiguity (not an error).** The paper does not say whether the cosine factor in $\eta_k$ is applied as $\eta_k=\text{cosine}(k)\in[0,1]$ nor what horizon it uses; with $\min(\eta_k,1/\sqrt k)$ the cosine factor matters only when it falls below $1/\sqrt k$.

### 9b. Discrepancies between this paper and our files

Compared: `docs/research/param_free_reliability.md` (interpretive note), `experiments/xarch_adamg.py` (our implementation), `docs/findings*.md`, CLAUDE.md. `tests/references.py` does not record this paper. Table/section numbers in the note are checked against the counters above.

1. Implementation: `experiments/xarch_adamg.py:26-53` implements Algorithm 2 line by line (uncorrected $v$ in $s(\cdot)$ with $r\leftarrow\beta_3r+(1-\beta_3)p\,v^q$; $m\leftarrow\beta_1m+(1-\beta_1)rg$; bias corrections with $1-\beta^k$; step $\min(\text{lr},1/\sqrt k)\hat m/(\sqrt{\hat v}+\epsilon)$; defaults $\beta=(0.95,0.999)$, $\beta_3=0.95$, $\epsilon=10^{-8}$, $p=0.2$, $q=0.24$). No discrepancy with [B:324-336, 343, 403]. `experiments/xarch_common.py:30-32,345-347` uses $\eta_k=1$ with a cosine factor for `adamg-cos` and a constant for `adamg`, matching [B:396-397] and Tables 10-11.
2. `docs/research/param_free_reliability.md:5` says "v3, 27 May 2024"; the date is not in the TeX (unverifiable here). Its table/section pointers ("Corollary 3.3", "Definition 4.1", "Table 1 / 4", "Table 10/11", "Table 12-14", "App. D.2", "Appendix A.3", "Sec. 3.4") agree with the counters.
3. `docs/research/param_free_reliability.md:188`: "ADAMG robustness to removing cosine (Table 10/11): <= ~1 pt difference". From the paper's tables the differences are up to 1.3 points on CIFAR10 (VGG 77.4 vs 76.1, [A:234-235]) and 2.1 on BERT RTE (65.2 vs 67.3, [A:263-264]) and 1.0 (ViT-B). The paper's own words are "no noticeable performance gap" [A:220]. The "because of its $1/\sqrt k$" explanation in the note is the note's reading, not stated in the paper.
4. `docs/research/param_free_reliability.md:195`: "Why q = 0.24 not 0.25: numerical safety from the open constraint; p = 0.2 chosen empirically". The paper gives no reason for $q=0.24$ beyond $q\to\frac14^-$ [B:294, 403]; for $p$ it only says $0.2$ differs "by a small coefficient" from the derived $\frac12$ and studies $p=0.5$ [A:409-419]. So both explanations are the note's inference, not the paper's.
6. `docs/research/param_free_reliability.md:56-61, 194` ("not invariant to gradient/loss scale ... $\alpha^{0.48}$; the paper's scale-free claim refers to independence of $\gamma_1..\gamma_3$ in the derivation, not to invariance of the trajectory"). Agrees with 9a item 1: the paper's text [B:260, 269] defines scale-free as trajectory invariance and then argues from independence of $\gamma_i$; the algorithm's trajectory scales as $\alpha^{2q}$ (0.48 at $q=0.24$).
7. `docs/research/param_free_reliability.md:117` ("Unclear if 5% is absolute points or relative -- tables suggest absolute points"): confirmed absolute points by the Prodigy CoLA cell (9a item 4).
8. `docs/research/param_free_reliability.md:108` ("42-43 tasks") reflects the footnote inconsistency (9a item 2); the count is 42.
9. `docs/research/param_free_reliability.md:131-147` quote cells (Prodigy/D-Adapt/AdamG categories and notable failures) that match Tables 2-4 and 8-9 as transcribed in section 7 (checked: ViT-B/16 random init 21.1/11.3/58.1 vs 56.3; CIFAR100 5.7/1.0/31.5 vs 27.8; VGG11 D-Adapt 49.1±27.7; GPT2 QQP 27.5/27.6 vs 81.8, MNLI 33.1/32.8 vs 78.8, STS-B 35.1/4.5 vs 84.9, AdamG 80.8/78.8/83.9; BERT D-Adapt 0.0 CoLA / nan STS-B / 0.0 QQP; Prodigy MRPC 82.0, STS-B 57.6, WNLI 46.5; AdamG CoLA 50.6 vs 57.2).
10. `docs/findings.md:71` / `docs/findings_log.md:3271-3281` compare "AdamG (best)" (best of the cosine and constant variants) with our anytime recipe; no paper claim is involved, and the implementation matches Algorithm 2 (item 1).
