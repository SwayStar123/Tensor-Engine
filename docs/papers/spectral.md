# A Spectral Condition for Feature Learning
arXiv 2310.17813v2 · Greg Yang, James B. Simon, Jeremy Bernstein · source: references/papers/spectral/main.tex. main.tex is the only `\documentclass` file; it `\input`s `sections/{abstract,intro,preliminaries,warmup_and_extensions,implementation,comparisons,mup_vs_ntp_exp,formal_theory,related_work,discussion}` (main.tex:65-76) and, after `\appendix`, `apps/{experiment,tp_proofs,checking_assumptions,biases,nondimensionalization}` (main.tex:94-98). `old_sections/` is ignored. Unused files in the tree (never `\input`): `algorithm/*.tex`, `table/init.tex`, `table/update.tex`, `apps/comparison_appendix.tex`, `apps/picture_w_nonlin.tex`. `sections/formal_theory.tex` is entirely commented out; the section labelled `sec:formal_theory` ("Tensor programs theory") is actually in `apps/tp_proofs.tex:67-68`. `table/conversion.tex` is `\input` at `warmup_and_extensions.tex:276`.

Anchor convention: `[file:N]` = line N of that TeX file, relative to `references/papers/spectral/`. Short names: `abs`=sections/abstract.tex, `intro`=sections/intro.tex, `prel`=sections/preliminaries.tex, `warm`=sections/warmup_and_extensions.tex, `impl`=sections/implementation.tex, `comp`=sections/comparisons.tex, `mvn`=sections/mup_vs_ntp_exp.tex, `rel`=sections/related_work.tex, `disc`=sections/discussion.tex, `aexp`=apps/experiment.tex, `tp`=apps/tp_proofs.tex, `chk`=apps/checking_assumptions.tex, `bias`=apps/biases.tex, `nd`=apps/nondimensionalization.tex, `conv`=table/conversion.tex.

## 1. Scope and setting

- Architecture: the main text analyses a depth-$L$ MLP with no biases, $\vh_\ell=\mW_\ell\vh_{\ell-1}$ (linear, [warm:13-23]) then with a nonlinearity $\phi$ ([warm:177-188]). Biases are in appendix [bias:1-8]. Convolutions and other structured architectures: the condition "can be directly applied" by applying it to slices of the tensor, citing TP5 Table 8 and Sec. J.2 [disc:7-9]. No residual/depth analysis, no attention, no normalisation layers.
- Scaling axis: layer widths only. Depth, dataset size, schedule and global LR prefactor are hidden in big-$O$ [prel:17-18]. Input dimension $n_0$ and output dimension $n_L$ are held fixed; hidden widths $n_1,\dots,n_{L-1}$ scale [warm:23].
- Optimizer: SGD in the main text ($\Delta\mW_\ell=-\eta_\ell\nabla_{\mW_\ell}\mathcal L$, [warm:26], [impl:64-67]). Adam and other entrywise ("adaptive") optimizers are covered only by a sketch ([warm:263-268]) and by a tensor-programs argument in the appendix ([tp:67-269]); the paper gives no Adam learning-rate scaling rule. Parametrization 1 ([impl:9-27]) is stated for "(SGD) learning rate" ([impl:6]).
- Data: single example, then minibatch of fixed size $B=\Theta(1)$ ([warm:221-224]). Input norm assumed $\|\vx\|_2=\Theta(\sqrt{n_0})$ (dense inputs); one-hot inputs need $\sqrt{n_0}\to1$ [intro:52], handled by appendix `nd`.
- Proved vs heuristic: Sections 3-4 of the paper are heuristic scaling arguments resting on stated assumptions ([warm:158-224]) validated empirically ([chk]). The only formal statements are Theorem `thm:recovermuP`/`thm:main_abcd` and supporting propositions in [tp:67-269], under tensor-programs Assumption `assm:TP`.
- Claims: (i) Condition `cond:scaling` suffices for feature learning (Desideratum `des:scaling`); (ii) it is implemented by Parametrization `pzn:spectral_pzn`; (iii) this equals $\mu$P; (iv) SP, NTP, Frobenius-normalised updates do not satisfy it [intro:68-75].

## 2. Notation and definitions

- $\vx\in\mathbb R^{n_0}$ input; $\vh_\ell(\vx)\in\mathbb R^{n_\ell}$ feature (pre-activation) at layer $\ell$; $\Delta\vh_\ell$ its change after a gradient step; $\vh'_\ell=\phi(\vh_\ell)$ post-nonlinearity [warm:182-184]; $\mW_\ell\in\mathbb R^{n_\ell\times n_{\ell-1}}$; $\Delta\mW_\ell$ update; $L$ number of weight matrices; $\vh_L$ network output; loss $\mathcal L=g(\vh_L(\vx),\vy)$ [warm:25]; $\eta_\ell$ layerwise LR; $\sigma_\ell$ layerwise init standard deviation [impl:48]; $B$ batch size [warm:206]. Macro `\width` $=n$ (macros.sty:final line), so "width" $n_\ell$ in the source is written `\width_\ell`.
- Macros (macros.sty): `\norm{x}`$=\left\|x\right\|$ (written with thin spaces); `\nnorm{x}`$=\left\|x\right\|$ (same, used for natural norms); `\mW`$=\bm W$ etc.; `\DW`$=\Delta\!\bm W$; `\L`,`\el`$=\mathcal L$; `\E{a}{b}`$=\mathbb E_a[b]$; `\defeq`$=:=$; `\T`$=^\top$; `\muP`$=\mu$P. In `tp` additionally `\ket{x}`, `\braket{x}{y}` etc. denote tensor-programs kets/inner products, `\oplim{M}` the operator limit of $M$, `\tDW`$=\widetilde{\Delta W}$ [tp:2-65].
- $\|\cdot\|_2$: $\ell^2$ norm of vectors. $\|\cdot\|_*$: spectral norm; $\|\cdot\|_F$: Frobenius norm [prel:20-34].
- **Asymptotic notation** [prel:6-18]: $f=\Theta(g)$ iff $\exists c,C>0:\ c\,g(n)\le f(n)\le C\,g(n)$ for all sufficiently large $n$ (the text writes "$d$", [prel:13]); $O$, $\Omega$ give one-sided bounds. Only width dependence is tracked.
- **Definition (Spectral norm)** `def:spectral_norm` [prel:23-30]: $\|\mA\|_*\defeq\max_{\vv\in\mathbb R^n\setminus\{0\}}\frac{\|\mA\vv\|_2}{\|\vv\|_2}$ for $\mA\in\mathbb R^{m\times n}$; equals the largest singular value [prel:32]. $\|\mA\|_F^2=\sum_{ij}A_{ij}^2$ [prel:34].
- Properties [prel:38-49]: triangle inequality; $\|\mA\vv\|_2\le\|\mA\|_*\|\vv\|_2$ (the text writes $\|\mA\vv\|_*$ on the left, [prel:39]) and $\|\mA\mB\|_*\le\|\mA\|_*\|\mB\|_*$; for a vector viewed as $1\times n$, $\|\vv\|_2=\|\vv\|_*=\|\vv\|_F$; rank one $\mA=\vu\vv^\top$: $\|\mA\|_*=\|\mA\|_F=\|\vu\|_2\|\vv\|_2$; semi-orthogonal ($\mB^\top\mB=\mI_n$ or $\mB\mB^\top=\mI_m$): $\|\mB\|_*=1$.
- Stable rank $\mathrm{srank}(\Delta\mW)\defeq\|\Delta\mW\|_F^2/\|\Delta\mW\|_*^2$ [warm:249].
- **Desideratum 1 (Feature learning)** `des:scaling` [intro:19-28]: with $\vh_\ell(\vx)\in\mathbb R^{n_\ell}$ and $\Delta\vh_\ell(\vx)$ its change after a gradient step, we desire
$$\|\vh_\ell\|_2=\Theta(\sqrt{n_\ell})\quad\text{and}\quad\|\Delta\vh_\ell\|_2=\Theta(\sqrt{n_\ell}),\qquad\text{at layers }\ell=1,\dots,L-1.$$
  Interpreted as $\Theta(1)$ typical element size and $\Theta(1)$ entry updates [intro:31-32]; "we take Desideratum 1 as our definition of feature learning" [intro:33].
- **Condition 1 (Spectral scaling)** `cond:scaling` [intro:36-47]: for $\Delta\mW_\ell,\mW_\ell\in\mathbb R^{n_\ell\times n_{\ell-1}}$,
$$\|\mW_\ell\|_*=\Theta\!\Big(\sqrt{\tfrac{n_\ell}{n_{\ell-1}}}\Big)\quad\text{and}\quad\|\Delta\mW_\ell\|_*=\Theta\!\Big(\sqrt{\tfrac{n_\ell}{n_{\ell-1}}}\Big),\qquad\text{at layers }\ell=1,\dots,L.$$
  Implicitly assumes $\|\vx\|_2=\Theta(\sqrt{n_0})$; for one-hot inputs replace $\sqrt{n_0}$ by 1 [intro:52].
- **Parametrization 1 (Spectral parametrization)** `pzn:spectral_pzn` [impl:9-27]: stated in Section 4.
- **abc-parametrization** [tp:70-72]: "a recipe for scaling (as powers of width) the multiplier, initializer scale, and learning rate of all parameter tensors"; SP, NTP, $\mu$P are examples. A **stable** abc-parametrization is "one whose (pre)activations and output do not blow up with width at any step of training" [tp:72-73]. All hidden widths are assumed equal for the theorem [tp:70]. For the general (Adam etc.) case the paper uses, without restating, TP definitions from Yang & Littwin ("yang2023adaptive" = TP4b): representable architecture and matrix/vector/scalar parameters (Defn 2.9.1), abcd-parametrization (Defn 2.9.7), entrywise optimizer (Sec 2.1), kets and iid-copy notation (Sec 1.2) [tp:103-110]. The restatements in the TeX are commented out ([tp:119-160]) and "faithful" is not defined in the included text.
- **Natural $\ell^2$-norm** [nd:110-119]: for a dense vector $\vv\in\mathbb R^m$, $\|\vv\|_{\tilde2}\defeq\frac1{\sqrt m}\|\vv\|_2$ (RMS norm); for a sparse vector, $\|\vv\|_{\tilde2}\defeq\|\vv\|_2$. Dense: every entry contributes $\Theta(1)$ to the squared norm; sparse: only $\Theta(1)$ entries do [nd:100-102]. Input images dense, language one-hot input sparse, outputs dense, hidden vectors dense [nd:106].
- **Natural spectral norm** [nd:124-126]: induced spectral norm of $\mA$ when input and output spaces carry their natural norms. Example printed in the paper [nd:128-131]: for $\mA\in\mathbb R^{m\times n}$ with dense input and output spaces, $\|\mA\|_{\tilde*}\defeq\frac{\sqrt m}{\sqrt n}\|\mA\|_*$ (see 9a item 1).
- **Desideratum 1' / Condition 1' (natural norms)** [nd:138-162]: $\|\vh_\ell\|_{\tilde2}=\Theta(1)$ and $\|\Delta\vh_\ell\|_{\tilde2}=\Theta(1)$ at layers $\ell=1,\dots,L-1$ (RMS norm, "because we only talk about hidden vectors", [nd:149]); `cond:scaling_nondim`: $\|\mW_\ell\|_{\tilde*}=\Theta(1)$ and $\|\Delta\mW_\ell\|_{\tilde*}=\Theta(1)$ at layers $\ell=1,\dots,L$.

## 3. Assumptions

Main-text assumptions (each added in turn to the warmup, [warm:151]; validated empirically in `chk`):

- **Assumption 1** `assumption_1` [warm:158-169] (for steps after the first): "Updates do not perfectly cancel initial quantities":
$$\|\mW_\ell+\Delta\mW_\ell\|_*=\Theta(\|\mW_\ell\|_*+\|\Delta\mW_\ell\|_*),\qquad\|\vh_\ell(\vx)+\Delta\vh_\ell(\vx)\|_2=\Theta(\|\vh_\ell(\vx)\|_2+\|\Delta\vh_\ell(\vx)\|_2).$$
  Consequence: $\|\mW_\ell+\Delta\mW_\ell\|_*=\Theta(\sqrt{n_\ell/n_{\ell-1}})$ and $\|\vh_\ell+\Delta\vh_\ell\|_2=\Theta(\sqrt{n_\ell})$ [warm:172-174]. Remark: violation would be rare; "adding a small amount of randomness to the learning rate" fixes it with high probability [warm:170].
- **Assumption 2** `assumption_2` [warm:190-192] (nonlinearity): $\|\vh'_\ell(\vx)\|_2=\Theta(\|\vh_\ell(\vx)\|_2)$.
- **Assumption 3** `assumption_3` [warm:213-220] (batch size $>1$): $\|\Delta\mW_\ell\vh_\ell(\vx_i)\|_2=\Theta\big(\big\|\tfrac1B\Delta\mW^{(i)}_\ell\vh_\ell(\vx_i)\big\|_2\big)$, i.e. the aligned summand is not cancelled by the others.
- **Assumption 4** `assumption_4` [warm:222-224]: $B=\Theta(1)$ (width-independent).
- Implicit conditions: $\|\vx\|_2=\Theta(\sqrt{n_0})$ [warm:15]; fan-out $\ge$ fan-in ($n_\ell\ge n_{\ell-1}$) for Claim `claim:init`, "which we will assume is the case for all but the final layer" [warm:78]; the update claim `claim:update` is for batch size 1 and the same $\vx$ that induced the gradient [warm:73, 80 footnote]. Theory strictly for "a small number of gradient steps relative to network width" [aexp:68].
- **Assumption (tensor programs)** `assm:TP` [tp:113-115]: "Assume our architecture is representable by a $\textsc{Ne}{\otimes}\textsc{or}\top$ program with pseudo-Lipschitz nonlinearities, trained by an entrywise optimizer with pseudo-Lipschitz update functions." (Called "generous", [tp:73].) Used by every result in `tp`.

## 4. Rules / parameterization tables

### 4.1 Parametrization 1 (Spectral parametrization) `pzn:spectral_pzn` [impl:9-27]

"We claim that the spectral scaling condition is satisfied and feature learning is achieved (as per `des:scaling`) if the initialization scale and learning rate of each layer $\ell$ are chosen according to":
$$\sigma_\ell=\Theta\!\left(\frac1{\sqrt{n_{\ell-1}}}\min\Big\{1,\sqrt{\frac{n_\ell}{n_{\ell-1}}}\Big\}\right);\qquad\eta_\ell=\Theta\!\left(\frac{n_\ell}{n_{\ell-1}}\right).$$
Here $\sigma_\ell$ is the std of i.i.d. Gaussian entries of $\mW_\ell$ ($\mW_\ell=\sigma_\ell\mW'_\ell$, $\mW'_\ell$ i.i.d. $\mathcal N(0,1)$, [impl:48]); $\eta_\ell$ is the SGD LR [impl:6, 64-67]. For random semi-orthogonal $\mW'_\ell$ use $\sigma_\ell=\Theta(\sqrt{n_\ell/n_{\ell-1}})$ [impl:57]. The constant hidden by $\Theta$ is "usually small", e.g. $\sqrt2$ matches ReLU practice [impl:56].

Biases [bias:4-8]: $\vb_\ell\in\mathbb R^{n_\ell}$, $\vh_\ell=\mW_\ell\vh'_{\ell-1}+\vb_\ell$; viewed as an $n_\ell\times1$ matrix from a width-1 auxiliary layer. Condition 1 prescribes $\|\vb_\ell\|_2=\Theta(\sqrt{n_\ell})$ and $\|\Delta\vb_\ell\|_2=\Theta(\sqrt{n_\ell})$, and Parametrization 1 gives $\sigma^b_\ell=\Theta(1)$, $\eta^b_\ell=\Theta(n_\ell)$. "In practice, one may usually just take $\sigma^b_\ell=0$."

Direct normalisation alternatives [impl:32-43] (any width-independent $\sigma,\eta=\Theta(1)$):
$$\mW_\ell=\sigma\sqrt{\tfrac{n_\ell}{n_{\ell-1}}}\frac{\mW'_\ell}{\|\mW'_\ell\|_*}\ (\text{eq:spectral-init}),\qquad\Delta\mW_\ell=-\eta\sqrt{\tfrac{n_\ell}{n_{\ell-1}}}\frac{\nabla_{\mW_\ell}\mathcal L}{\|\nabla_{\mW_\ell}\mathcal L\|_*}\ (\text{eq:spectral-update}).$$
Cheap variant: since $\Delta\mW$ has low stable rank, approximate $\|\nabla\|_*\approx\|\nabla\|_F$ in eq:spectral-update [impl:61-62].

### 4.2 Table 1 `tab:norm_conversion` [conv:2-21], norm conversion

Caption [conv:20]: "Conversion between matrix norms for initial weights $\mW_\ell$ and updates $\Delta\mW_\ell$." Results first for square matrices and vectors, then for all shapes; entries are $\Theta$-scalings. Frobenius norm = spectral norm times $\sqrt{\text{stable rank}}$; RMS entry size = Frobenius norm divided by $\sqrt{\#\text{entries}}$. Column headers [conv:7]: Matrix | Shape | Stable Rank | Spectral Norm | Frobenius Norm | RMS Entry Size ($n\equiv$ `\width`). The caption also notes: an $n\times n$ initial $\mW_\ell$ with $\Theta(1)$ spectral norm has $\Theta(\sqrt{1/n})$ entry size, whereas an $n\times n$ update with $\Theta(1)$ spectral norm has only $\Theta(1/n)$ entry size, a factor $\sqrt n$ smaller (the caption writes "$n\times\width$"); "the truth of the statement 'the weights move only a negligible amount in wide neural networks' depends on whether this change is measured in entry size or spectral norm".

| Row [conv line] | Shape | Stable rank | Spectral norm | Frobenius norm | RMS entry size |
|---|---|---|---|---|---|
| $\mW_\ell$ [9] | $n\times n$ | $n$ | $1$ | $\sqrt n$ | $\sqrt{1/n}$ |
| $\Delta\mW_\ell$ [10] | $n\times n$ | $1$ | $1$ | $1$ | $1/n$ |
| $\mW_\ell$ [12] | $1\times n$ | $1$ | $\sqrt{1/n}$ | $\sqrt{1/n}$ | $1/n$ |
| $\Delta\mW_\ell$ [13] | $1\times n$ | $1$ | $\sqrt{1/n}$ | $\sqrt{1/n}$ | $1/n$ |
| $\mW_\ell$ [15] | $n_\ell\times n_{\ell-1}$ | $\min(n_\ell,n_{\ell-1})$ | $\sqrt{\frac{n_\ell}{n_{\ell-1}}}$ | $\sqrt{\min(n_\ell,n_{\ell-1})\cdot\frac{n_\ell}{n_{\ell-1}}}$ | $\sqrt{\frac{\min(n_\ell,n_{\ell-1})}{n_\ell\times n_{\ell-1}}\cdot\frac{n_\ell}{n_{\ell-1}}}$ |
| $\Delta\mW_\ell$ [16] | $n_\ell\times n_{\ell-1}$ | $1$ | $\sqrt{\frac{n_\ell}{n_{\ell-1}}}$ | $\sqrt{\frac{n_\ell}{n_{\ell-1}}}$ | $\sqrt{\frac1{n_\ell\times n_{\ell-1}}\cdot\frac{n_\ell}{n_{\ell-1}}}$ |

### 4.3 Parametrizations compared in the paper

SP [comp:38-45] ("Kaiming/Xavier/LeCun init with layer-independent learning rates", eq `eq:sp`):
$$\sigma_\ell=\Theta(1/\sqrt{n_{\ell-1}}),\qquad\eta_\ell=\Theta(1).$$
NTP [comp:50-57] ($\mW_\ell/\sqrt{n_{\ell-1}}$ with i.i.d. $\mathcal N(0,1)$ entries and layer-independent step size; equivalent in the paper's setup to, eq `eq:ntp`):
$$\sigma_\ell=\Theta(1/\sqrt{n_{\ell-1}}),\qquad\eta_\ell=\Theta(1/n_{\ell-1}).$$
Spectral parametrization: Section 4.1. $\mu$P: "as given in Table 3 of [TP5] may be recovered from `pzn:spectral_pzn` by setting $n_0=n_L=1$ and $n_1=n_2=\dots=n_{L-1}$" [comp:21-22]; the paper does not reproduce that table.

Concrete instances used in the experiment with $L=3$, $n_0=3072$, $n_1=n_2=d$, $n_3=1$, global LR $\eta=0.1$ [aexp:36-58]:

| Parametrization | $\sigma_1$ | $\sigma_2$ | $\sigma_3$ | $\eta_1$ | $\eta_2$ | $\eta_3$ |
|---|---|---|---|---|---|---|
| $\mu$P [aexp:41-48] | $\sqrt{2/n_0}$ | $\sqrt{2/d}$ | $\sqrt2/d$ | $\eta\cdot d/n_0$ | $\eta$ | $\eta\cdot1/d$ |
| NTP [aexp:53-57], all layers | $\sqrt{2/n_{\ell-1}}$ | $\sqrt{2/n_{\ell-1}}$ | $\sqrt{2/n_{\ell-1}}$ | $\eta\cdot1/n_{\ell-1}$ | $\eta\cdot1/n_{\ell-1}$ | $\eta\cdot1/n_{\ell-1}$ |

"These parameterizations are equivalent at $d=1$" [aexp:59]. Frobenius-normalised update rule contrasted [comp:68-70]: $\|\Delta\mW_\ell\|_F\propto\|\mW_\ell\|_F$ in LARS-type optimizers; the paper says it should be modified to $\|\Delta\mW_\ell\|_F\propto\|\mW_\ell\|_F/\sqrt{\min(n_\ell,n_{\ell-1})}$.

Not in the paper: batch-size, duration, weight-decay, $\epsilon$, depth rules (None in the source).

## 5. Theorems, lemmas, propositions, corollaries

Main-text claims (not rigorous theorems):

- **Claim 1 (Alignment of initial weight matrices)** `claim:init` [warm:61-70]: fix $\vh_{\ell-1}(\vx)\in\mathbb R^{n_{\ell-1}}$; assume $\mW_\ell\in\mathbb R^{n_\ell\times n_{\ell-1}}$ sampled with a common init (Gaussian or semi-orthogonal). If $n_\ell\ge n_{\ell-1}$, then with high probability $\|\mW_\ell\vh_{\ell-1}(\vx)\|_2=\Theta(\|\mW_\ell\|_*\cdot\|\vh_{\ell-1}(\vx)\|_2)$.
  Proof idea [warm:82-90]: semi-orthogonal: all singular values 1 and empty nullspace give equality. Gaussian entries std $\sigma_\ell$: by the law of large numbers $\|\mW_\ell\vh_{\ell-1}\|_2\approx\sigma_\ell\sqrt{n_\ell}\|\vh_{\ell-1}\|_2$, and from random matrix theory $\|\mW_\ell\|_*\approx\sigma_\ell(\sqrt{n_{\ell-1}}+\sqrt{n_\ell})$ (cites Rudelson-Vershynin and Vershynin 2018); combine.
- **Claim 2 (Alignment of updates)** `claim:update` [warm:71-77]: for a batch-size-1 gradient-descent update, $\|\Delta\mW_\ell\vh_{\ell-1}(\vx)\|_2=\|\Delta\mW_\ell\|_*\cdot\|\vh_{\ell-1}(\vx)\|_2$ (equality, constant exactly one, no dimensionality condition [warm:79]).
  Proof idea [warm:92-104]: $\Delta\mW_\ell=-\eta_\ell\nabla_{\vh_\ell}\mathcal L\,\vh_{\ell-1}^\top$ (eq `eqn:DW`) is rank one with right singular vector $\vh_{\ell-1}$, so $\|\Delta\mW_\ell\vh_{\ell-1}\|=\eta_\ell\|\nabla_{\vh_\ell}\mathcal L\|\|\vh_{\ell-1}\|^2=\|\Delta\mW_\ell\|_*\|\vh_{\ell-1}\|$.
- **Warmup result** [warm:44-130]: for a deep linear MLP, one SGD step, one example, if Condition 1 holds and layer $\ell-1$ obeys Desideratum 1, then so does layer $\ell$ (induction on $\ell$ with base case $\|\vx\|_2=\Theta(\sqrt{n_0})$).
  Proof idea: upper bounds by sub-additivity/sub-multiplicativity ([warm:47-52], eq `eqn:dh_upper_bound`); lower bounds via Claim 1 ($\|\vh_\ell\|_2=\Theta(\|\mW_\ell\|_*\|\vh_{\ell-1}\|_2)=\Theta(\sqrt{n_\ell})$, eq `eqn:vh_l_tight_scaling`) and, from $\Delta\vh_\ell=\Delta\mW_\ell\vh_{\ell-1}+\mW_\ell\Delta\vh_{\ell-1}+\Delta\mW_\ell\Delta\vh_{\ell-1}$ ([warm:117]), $\|\Delta\vh_\ell\|_2=\Omega(\|\Delta\mW_\ell\|_*\|\vh_{\ell-1}\|_2)=\Omega(\sqrt{n_\ell})$ "so long as the first term does not perfectly cancel with the latter two" (eq `eq:lower`, [warm:119-127]).
- **Extensions** (arguments, no new theorem): more steps via Assumption 1 [warm:153-175]; nonlinearity via Assumption 2 and eq `eqn:nonlin_update` ($\|\Delta\mW_\ell\vh'_{\ell-1}\|_2=\|\Delta\mW_\ell\|_*\|\vh'_{\ell-1}\|_2$, [warm:195-197]); batch $B>1$ via Assumptions 3-4, giving $\|\Delta\mW_\ell\vh_\ell(\vx_i)\|_2=\Theta(\|\Delta\mW_\ell\|_*\|\vh_\ell(\vx_i)\|_2)$, where "big-$\Theta$" alignment suffices [warm:226-232].
- **Uniqueness (maximality) remark** [warm:270-274]: Desideratum 1 can hold under other scalings (e.g. Condition 1 at the first layer and $\|\Delta\mW_\ell\|_*=0$ for $\ell\ge2$), but Condition 1 is "the unique maximal scaling: if any of $\|\Delta\mW_\ell\|_*$ or $\|\mW_\ell\|_*$ exceeds Condition 1, then training will blow up as width is increased". The paper points to `sec:formal_theory` for a proof (see 9a item 4).
- **Intro footnote** [intro:72-73]: Condition 1 "is the unique scaling on spectral norm that is equivalent to $\mu$P in its usual definition in terms of learning rate and initialization scaling (`thm:recovermuP`)".
- **Adam sketch** [warm:263-268]: Adam processes gradients by an entrywise function (momentum-free Adam is SignSGD); "all the above discussion holds for $\Delta\mW_\ell$ calculated from these optimizers", via (1) TP: gradients look like outer products of i.i.d. vectors, (2) entrywise processing preserves the Frobenius norm of such a matrix up to constants at large width.
- **Derivation of $\eta_\ell$ from $\sigma$-free gradient scaling** [impl:69-89]: with $\Delta\mathcal L=\Theta(1)$ and $\Delta\mathcal L=\Theta(\langle\Delta\mW_\ell,\nabla\mathcal L\rangle)=\Theta(\|\Delta\mW_\ell\|_F\|\nabla\mathcal L\|_F)=\Theta(\|\Delta\mW_\ell\|_*\|\nabla\mathcal L\|_*)$ (proportional and low-rank), Condition 1 gives $\|\nabla_{\mW_\ell}\mathcal L\|_*=\Theta(\sqrt{n_{\ell-1}/n_\ell})$ and hence $\eta_\ell=\Theta(n_\ell/n_{\ell-1})$.

Appendix (tensor programs), all under `assm:TP` [tp:113-115]:

- **Theorem 1** `thm:recovermuP` [tp:74-77]: "In $\mu$P, for almost every learning rate (in the measure-theoretic sense), Condition 1 is satisfied at any time during training for sufficiently large width. $\mu$P is the unique stable abc-parametrization with this property."
- **Lemma** `cor:DWstablerank` [tp:90-94]: unless $\Delta\mW_\ell=0$, $\|\Delta\mW_\ell\|_F/\|\Delta\mW_\ell\|_*=\Theta(1)$ as width $\to\infty$. Stated as the consequence of the "main insight" that $\Delta\mW_\ell/\|\Delta\mW_\ell\|_F$ converges to a Hilbert-Schmidt operator [tp:79-80]. These statements "are universal": any representable architecture and entrywise optimizer (CNNs, ResNets, transformers, RMSProp, Adam) [tp:96].
- **Proposition 1** `prop:randominit` [tp:168-171]: in any abcd-parametrization, any matrix parameter $\mW$ at random init has $\|\mW\|_F/\|\mW\|_*=\Theta(\sqrt n)$; any vector or scalar parameter has ratio $1$. Proof idea: classical random-matrix theory; $\|\mW\|_F\approx\sigma n$ (CLT), $\|\mW\|_*\approx2\sigma\sqrt n$ [tp:175]; vectors/scalars trivially 1.
- **Setup** [tp:183-186]: each program vector $x$ converges to a random variable $|x\rangle$ (a "ket") with $\langle x,y\rangle/n\to\langle x|y\rangle=\mathbb E|x\rangle|y\rangle$ a.s.; kets form a Hilbert space $\mathcal Z$; weights converge to linear operators $\mathcal Z\to\mathcal Z$.
- **Proposition 2** `prop:HilbertSchmidt` [tp:189-193]: in any abcd-parametrization, for any matrix or vector parameter $\mW$, at any step of training $\Delta\mW/\|\Delta\mW\|_F$ converges to a Hilbert-Schmidt integral operator. Proof idea [tp:195-205]: $\widetilde{\Delta W}=\Delta W/\|\Delta W\|_F$ is a nonlinear outer product $Q(\xx;\yy;\cc)$; its limit acts by $\mathbb E_{\bx1}Q(|\xx\rangle;|\yy\rangle^{\bx1};\mathring{\cc})|z\rangle^{\bx1}$ and has HS norm $\sqrt{\mathbb E_{\bx0,\bx1}Q(\cdot)^2}$, finite by the Master Theorem.
- **Proposition 3** `prop:paramnorms` [tp:215-219]: in `prop:HilbertSchmidt`, for large enough width, unless $\Delta\mW=0$, both spectral and Frobenius norms of $\Delta\mW/\|\Delta\mW\|_F$ are $\Theta(1)$ (implies `cor:DWstablerank`). Proof idea [tp:221-232]: Frobenius converges to the HS norm; for the spectral norm, build in an extended program a vector $z$ with $\||\widetilde{\Delta W}z\rangle\|=\theta\|\widetilde{\Delta W}\|_*\||z\rangle\|$, $\theta\in(1/2,1]$ (any $\theta\in[1-\epsilon,1]$ possible, footnote [tp:227]), and apply the Master Theorem to get $\frac\theta2\|\widetilde{\Delta W}z\|/\|z\|\le\|\widetilde{\Delta W}\|_*$ for large width.
- **Proposition 4** `prop:muPmatrix_param` [tp:241-244]: in $\mu$P, at any fixed time during training, as width $\to\infty$, any matrix parameter $\mW$ has spectral norm $\Theta(1)$ and Frobenius norm $\Theta(\sqrt n)$. Proof idea [tp:246-251]: in $\mu$P $\|\Delta\mW\|_F=\Theta(1)$, so nonzero $\Delta\mW$ has $\Theta(1)$ spectral and Frobenius norms (`prop:paramnorms`); $\|\mW\|_F=\Theta(\sqrt n)$ at init (`prop:randominit`) so quadratic mean of singular values is $\Theta(1)$, hence $\|\mW\|_*=\Omega(1)$; $O(1)$ because init and all updates have $O(1)$ spectral norm.
- **Theorem 2** `thm:main_abcd` [tp:254-257]: "In $\mu$P, for all but a measure-zero set of learning rates, Condition 1 is satisfied at any time during training for sufficiently large width. $\mu$P is the unique stable and faithful abcd-parametrization with this property." Proof idea [tp:259-267]: matrix parameters by `prop:muPmatrix_param`; vector parameters have $\Theta(1)$ Frobenius norm at init and during training unless a measure-zero LR makes them vanish after an update, then $\Theta(1)$ spectral norm by `prop:paramnorms`; scalars easier; uniqueness: "any other stable and faithful parametrization essentially just rescales the initialization and the update". Closing remark [tp:269]: for SGD all abc-parametrizations are equivalent to a faithful abcd-parametrization because $Q$ is the identity, so Theorem 2 recovers Theorem 1.

## 6. Derivation logic / heuristics

1. Start from Desideratum 1 (features and feature changes of $\Theta(\sqrt{n_\ell})$ $\ell^2$-norm) [intro:19-33].
2. Spectral condition (Condition 1) by the "quick intuition": if the input aligns with the top singular vector of $\mW_\ell$, $\|\vh_\ell\|=\|\mW_\ell\|_*\|\vh_{\ell-1}\|$; with $\|\vh_{\ell-1}\|=\Theta(\sqrt{n_{\ell-1}})$ and target $\Theta(\sqrt{n_\ell})$, $\|\mW_\ell\|_*=\Theta(\sqrt{n_\ell/n_{\ell-1}})$; the same with $\Delta\vh_\ell=\Delta\mW_\ell\vh_{\ell-1}+\dots$ gives the update condition. The missing step is justifying alignment, which training induces [intro:56-61].
3. Upper bounds from norm inequalities; lower bounds from alignment (Claims 1, 2) plus non-cancellation (Assumptions 1-4) [warm:44-130, 153-232].
4. Alignment: initial weights are random, so at fan-out $\ge$ fan-in they align "in the $\Theta$ sense" with any fixed vector (Claim 1); updates are rank one (batch 1), exactly aligned with the last input (Claim 2). Final-layer alignment of the random $\mW_L$ with its input is $\Theta(1/\sqrt n)$ at init and grows to $\Theta(1)$ under $\mu$P ([mvn:55-67]); this is why Desideratum 1 is stated only for $\ell\le L-1$ [intro:25] and Claim 1 excludes the last layer [warm:78].
5. Implementation: choose $\sigma_\ell$ so $\|\mW_\ell\|_*\approx\sigma_\ell(\sqrt{n_\ell}+\sqrt{n_{\ell-1}})=\Theta(\sqrt{n_\ell/n_{\ell-1}})$ [impl:47-57]; choose $\eta_\ell$ from the first-order loss change, $\Delta\mathcal L=\Theta(1)$ [impl:69-89].
6. Rank structure: updates have low stable rank ($\Theta(1)$), weights have high stable rank ($\min(n_\ell,n_{\ell-1})$) (Table 1); hence Frobenius-matched rules differ from spectral-matched rules [comp:66-70, rel:19-22].
7. Frobenius critique: the Fromage analysis assumed weights and perturbations share conditioning [comp:69, rel:4].
8. NTP failure [comp:58-60]: output-layer $\sigma_L$ is $\sqrt{n_{L-1}}$ larger than the spectral rule, so gradients to middle layers are $\sqrt{n_{L-1}}$ larger; NTP's $1/n_{\ell-1}$ LR then yields $\Delta\mW_\ell$ smaller than the spectral rule's by $\sqrt{n_{L-1}}/n_{\ell-1}$ (the text says "$\sqrt{n_{L-1}}/n_{\ell-1}$ (smaller)"), so $\Delta\mW_\ell\to0$ in spectral norm. "An MLP parameterized with the NTP can be made to undergo feature evolution by simply rescaling the network output (and appropriately scaling down the global learning rate)", which transforms NTP into $\mu$P [comp:63-64].
9. SP failure [comp:46]: SP init exceeds the spectral rule at any layer with fan-out smaller than fan-in (e.g. the final layer in wide networks), so outputs can blow up when training aligns inputs with the top singular subspace.
10. Natural-norm reformulation: with RMS norms for dense vectors and $\ell^2$ for sparse vectors, all quantities become $\Theta(1)$ ("nondimensionalized", [nd:179-180]).

## 7. Empirical claims

- **Fig. `batch_scaling`** [warm:240-261], details [aexp:4-33]: MLP depth $L=3$, widths $n_0=3072$, $n_1=n_2=d=300$, $n_3=10$ ([aexp:5]; the figure caption writes $n_1=n_2=300$ without $n_0,n_3$ [warm:245]), ReLU and tanh, CIFAR-10 batches of size $B$, one gradient step at layer 2 with arbitrary LR, 10 trials. Claims: stable rank of $\Delta\mW_\ell$ stays $<10$ even at large $B$ (max $\min(n_1,n_2)=300$); alignment $\|\Delta\mW_\ell\vh_{\ell-1}\|_2/(\|\Delta\mW_\ell\|_*\|\vh'_{\ell-1}\|_2)$ does not decay substantially with $B$; "Curves look similar after training" [warm:257].
- **Fig. `forwar\width_backwar\width_sranks`** [aexp:21-32]: stable ranks of the stacked forward vectors $\mH'_{\ell-1}$ and stacked backward vectors $\mG_\ell$ ($\ell=2$) are both much lower than $d=300$ at large $B$; $\Delta\mW_\ell\propto\mG_\ell\mH'^\top_{\ell-1}$ [aexp:16-19].
- **$\mu$P vs NTP experiment, Fig. `mup_vs_ntp_exp`** [mvn:5-34], details [aexp:35-70]: $L=3$ linear layers, no biases, ReLU, 200 CIFAR-10 samples from classes airplane/automobile with $\pm1$ targets, $n_0=3072$, $n_1=n_2=n\in[16,4096]$, $n_3=1$, full batch, $10^4$ steps, global LR $\eta=0.1$, hyperparameters as in 4.3, 10 trials, shaded one std. Panels: (A) $\mathbb E_\vx\|\vh_2(\vx)-\vh^0_2(\vx)\|_2/\|\vh^0_2(\vx)\|_2$: roughly fixed under $\mu$P, decays as $1/\sqrt n$ under NTP (as predicted by Lee et al. 2019); (B) $\|\mW_2-\mW^0_2\|_*/\|\mW^0_2\|_*$: fixed under $\mu$P, decays as $1/\sqrt n$ under NTP; (C) final-layer alignment $\mathbb E_x\frac{\|\mW_3\vh'_2\|_2}{\|\mW_3\|_*\|\vh'_2\|_2}$ (eq `eqn:final_layer_align`): $\Theta(1/\sqrt n)$ at init, grows to $\Theta(1)$ under $\mu$P, stays $\Theta(1/\sqrt n)$ under NTP; (D) $\|\mW_2-\mW^0_2\|_F/\|\mW^0_2\|_F$ can decay with width even when the spectral relative change is constant (the Frobenius norm is "deceptive"). The paper notes the experiment "worked much better than it had to" since net updates accumulate thousands of steps (more than width) while the theory is for few steps [aexp:67-70].
- **Assumption checks** (all use the `mup_vs_ntp_exp` setup, five trials [chk:10-11]): Fig. `assumption_1_check` [chk:33-50]: the Assumption 1 ratios are $\Theta(1)$ with no decay in width, including with total updates $\mW_\ell-\mW^0_\ell$, $\vh_\ell-\vh^0_\ell$ [chk:31]; Fig. `assumption_2_check` [chk:64-76]: activation/pre-activation norm ratio is near $1/\sqrt2$ at all layers before and after training; Fig. `assumption_3_check` [chk:91-105]: $\|\Delta\mW^{(i)}_\ell\vh_\ell(\vx_i)\|_2/\|\Delta\mW_\ell\vh_\ell(\vx_i)\|_2$ at layer 2 stays $\Theta(1)$ with width, "hovers around $1/\sqrt B$".
- No language-model, ViT or Adam experiments. Tuned base hyperparameters: only the fixed $\eta=0.1$ and $\sigma$ choices above (None otherwise in the source).

## 8. Reference code pointers

- None in the source (no repo link, no pseudocode in the included text). The unused `algorithm/*.tex` files (not `\input`; refer to a "Condition `def:convert`" that is not defined in the included text) contain three pseudocode blocks, transcribed here only for completeness:
  - Frobenius-$\mu$P [algorithm/frobenius.tex:2-21]: init $(\mW_\ell)_{ij}\sim\mathcal N(0,1)$, then $\mW_\ell\gets\frac{\mW_\ell}{\|\mW_\ell\|_F/\sqrt{\min(d_\ell,d_{\ell-1})}}\sqrt{\frac{d_\ell}{d_{\ell-1}}}$; update $\mW_\ell\gets\mW_\ell-\eta\frac{\nabla\mathcal L}{\|\nabla\mathcal L\|_F}\sqrt{\frac{d_\ell}{d_{\ell-1}}}$.
  - Vanilla-$\mu$P [algorithm/mup.tex:2-21]: init rescale $\mW_\ell\gets\frac{\mW_\ell}{\sqrt{d_\ell d_{\ell-1}}/\sqrt{\min(d_\ell,d_{\ell-1})}}\sqrt{\frac{d_\ell}{d_{\ell-1}}}$; update $\mW_\ell\gets\mW_\ell-\eta\frac{\nabla\mathcal L}{\sqrt{d_{\ell-1}/d_\ell}}\sqrt{\frac{d_\ell}{d_{\ell-1}}}$.
  - Spectral-$\mu$P [algorithm/spectral.tex:2-21]: init $\mW_\ell\gets\frac{\mW_\ell}{\|\mW_\ell\|_*}\sqrt{\frac{d_\ell}{d_{\ell-1}}}$; update $\mW_\ell\gets\mW_\ell-\eta\frac{\nabla\mathcal L}{\|\nabla\mathcal L\|_*}\sqrt{\frac{d_\ell}{d_{\ell-1}}}$.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED (appendix-only slip, v1 = v2; audit spectral-9a-1, arXiv 2310.17813v2), natural spectral norm formula inverted.** [nd:130] gives $\|\mA\|_{\tilde*}=\frac{\sqrt m}{\sqrt n}\|\mA\|_*$ for $\mA\in\mathbb R^{m\times n}$ with dense input and output. Induced norm with $\|v\|_{\tilde2}=\|v\|_2/\sqrt{\dim}$: $\sup\frac{\|\mA v\|_2/\sqrt m}{\|v\|_2/\sqrt n}=\sqrt{\frac nm}\|\mA\|_*$. The printed factor is the reciprocal. The paper's own Condition 1' ([nd:157-159], $\|\mW_\ell\|_{\tilde*}=\Theta(1)$) is equivalent to Condition 1 ($\|\mW_\ell\|_*=\Theta(\sqrt{n_\ell/n_{\ell-1}})$) only with $\sqrt{n/m}$. Counterexample: $m=1$, $\mA=e_1^\top$ ($1\times n$), $\|\mA\|_*=1$; with $v=e_1$ the induced ratio is $1/(1/\sqrt n)=\sqrt n=\sqrt{n/m}\,\|\mA\|_*$, whereas the printed formula gives $1/\sqrt n$.
2. **VERIFIED, wrong claim reference.** [warm:155] says $\mW_\ell$ "passes forward features $\vh_\ell(\vx)$ of the correct size ($\texttt{claim:update}$)". The forward-size statement is Claim `claim:init` ([warm:61-70], used in eq `eqn:vh_l_tight_scaling` [warm:114]); `claim:update` is about the alignment of updates.
3. **VERIFIED, notation.** [prel:39] writes $\|\mA\vv\|_*\le\|\mA\|_*\|\vv\|_2$ (should be $\|\mA\vv\|_2$); [prel:13] says "sufficiently large $d$" for a function of $n$; [conv:5] declares seven tabular columns for six columns of content. Cosmetic.
4. **AMBIGUITY (audit spectral-9a-4), maximality claim only partially proved.** [warm:273-274] asserts that exceeding Condition 1 in any $\|\Delta\mW_\ell\|_*$ or $\|\mW_\ell\|_*$ makes training blow up and refers to `sec:formal_theory` for a proof. The appendix proves (`thm:main_abcd`) only uniqueness of $\mu$P among stable and faithful abcd-parametrizations with Condition 1; "faithful" is not defined in the included text and the "blow up if exceeded" statement for arbitrary scalings is not proved there.
5. **AMBIGUITY (audit spectral-9a-5), Theorem 1 as stated omits "faithful".** [tp:75-76] says $\mu$P is the unique stable abc-parametrization with the property, while the proved version [tp:256] adds "faithful abcd"; [tp:269] reconciles this for SGD only (all abc-parametrizations equivalent to a faithful abcd for SGD).
6. **AMBIGUITY (audit spectral-9a-6), Adam scope.** [warm:267] "all the above discussion holds" for Adam-type updates, and Parametrization 1 ([impl:6]) is for SGD LRs. The paper does not state which $\eta_\ell$ scaling (with $\eta_\ell$ the Adam LR) satisfies Condition 1; the $\eta_\ell=\Theta(n_\ell/n_{\ell-1})$ rule must not be read as an Adam rule. The proof sketch in `tp` is by the Master Theorem (Hilbert-Schmidt limit), which shows the update's *shape* (stable rank $\Theta(1)$), not the LR exponent.
7. **ACKNOWLEDGED by the paper (not an error; audit spectral-9a-7), applicability of Claim 1 to layer $L$.** Claim 1 requires $n_\ell\ge n_{\ell-1}$ and is acknowledged not to hold at layer $L$ [warm:78], yet eq `eqn:vh_l_tight_scaling` is stated for general $\ell$ and Condition 1 is stated at $\ell=1,\dots,L$ [intro:44]; Desideratum 1 covers only $\ell\le L-1$, so the output-layer size $\|\vh_L\|$ is not covered by Desideratum 1 (it relies on the update alignment rather than init alignment).
8. **NOT A VIOLATION (audit spectral-9a-8), experiment's μP first layer differs from Parametrization 1 for $d<n_0$.** [aexp:42-45] uses $\sigma_1=\sqrt{2/n_0}$, $\eta_1=\eta d/n_0$ with $n_0=3072$ and $d\in[16,4096]$; Parametrization 1 gives $\sigma_1=\Theta(n_0^{-1/2}\min\{1,\sqrt{d/n_0}\})$ [impl:13-22], which differs when $d<n_0$, so it differs there; the experiment is labelled μP (TP5 Table 3 with the input dimension treated as fixed), not Parametrization 1. [comp:21-22] claims recovery of μP only for $n_0=n_L=1$, and a commented note at [aexp:51] suggests the authors knew.
9. **IMPRECISION, NTP comparison.** [comp:59] says Parametrization 1 prescribes $\eta_\ell=1$ for middle layers; that holds for equal hidden widths, which the μP comparison sets implicitly ([comp:22]; the rule is $n_\ell/n_{\ell-1}$).
10. Typo: "intialization" [warm:90]. (Labels with `\width` inside identifiers are never rendered.)

### 9b. Discrepancies between this paper and our files

There is no dedicated note for this paper in `docs/research/`, and `tests/references.py` records Parametrization 1 as `SPECTRAL_PZN` (all eight cells agree with the engine; grep for the arXiv id and "spectral condition"/"Yang, Simon, Bernstein" finds the following mentions; the list is not exhaustive: also `scion_lmo.md:10, 177, 183`, `ngpt.md:122`, `mup_tp4.md:143`, `gqa_mup.md:15`; `gqa_mup.md:123` concerns a different paper). `scion_lmo.md:177` ("sqrt(d_out/d_in) factor = RMS->RMS operator norm") is loosely worded: $\sqrt{d_{out}/d_{in}}$ is the target spectral scale, not the norm-conversion factor.

1. `docs/research/gqa_mup.md:9` states "‖W_0‖, ‖ΔW_t‖ = Θ(√(n/m)) for W ∈ R^{n×m}". Paper: $\|\mW_\ell\|_*,\|\Delta\mW_\ell\|_*=\Theta(\sqrt{n_\ell/n_{\ell-1}})$ for $\mW_\ell\in\mathbb R^{n_\ell\times n_{\ell-1}}$ [intro:41-43], i.e. $\sqrt{\text{fan-out}/\text{fan-in}}$. The note's "$n\times m$" matches if $n$ is rows (fan-out); consistent.
2. `docs/research/scion_lmo.md:82` says $\|A\|_{RMS\to RMS}=\sqrt{d_{in}/d_{out}}\|A\|_{2\to2}$, "i.e. the spectral condition's scaled spectral norm". This is the correct induced norm and matches the paper's Condition 1', but the paper's printed formula [nd:130] is the reciprocal (9a item 1). Our file is right; the paper's formula is wrong.
3. `docs/research/preconditioned_transfer.md:81` ("‖ΔW‖_2 = Θ(√(d_out/d_in)) (Yang, Simon, Bernstein 2023) is an equivalent characterization for all these optimizers") extends the condition to Muon-/Shampoo-style preconditioned updates. The paper only treats SGD explicitly and entrywise optimizers (SignSGD, Adam, RMSProp) via tensor programs [warm:263-268], [tp:96]; it does not discuss preconditioned/orthogonalised updates (None in the source).
4. `docs/research/u_mup.md:190-194` says "Same as the spectral μP condition (Yang, Simon, Bernstein)" for hidden Adam updates ±η/√fan_in per entry ×1/√fan_in, i.e. effective per-entry $\eta/\text{fan-in}$. The paper's hidden-layer SGD rule is $\eta_\ell=\Theta(n_\ell/n_{\ell-1})$ with $\sigma_\ell=\Theta(1/\sqrt{n_{\ell-1}})$ for $n_\ell\ge n_{\ell-1}$, and it states no per-entry Adam rule; the Adam statement is the note's own derivation, not the paper's.
5. `docs/research/hyperp.md:146-147` ("the spectral condition ... holds provided Frobenius ~ sqrt(rank) * spectral") is the identity $\|\cdot\|_F=\sqrt{\text{srank}}\|\cdot\|_*$ [conv:20]; the paper's stable rank for updates is $\Theta(1)$ (Table 1, Proposition 3), so the stated proviso is consistent with the paper.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`spectral/sections/implementation.tex`:

```tex
\sigma_\ell = % [impl:13]
\Theta % [impl:14]
\left( % [impl:15]
\frac{1}{\sqrt{\width_{\ell-1}}} % [impl:16]
\min % [impl:17]
\left\{ % [impl:18]
1, % [impl:19]
\sqrt{\frac{\width_\ell}{\width_{\ell-1}}} % [impl:20]
\right\} % [impl:21]
\right); % [impl:22]
\qquad % [impl:23]
\qquad % [impl:24]
\eta_\ell = \Theta \left( \frac{\width_{\ell}}{\width_{\ell-1}} \right). % [impl:25]
```

`spectral/apps/biases.tex`:

```tex
We may choose to view the bias vector as a weight matrix $\vb_\ell \in \R^{\width_\ell \times 1}$ connecting an auxiliary layer with width $1$ and output $1$ to the $\ell$th hidden layer, after which we may simply apply our scaling analysis for weight matrices. % [bias:6]
The spectral scaling condition (\cref{cond:scaling}) prescribes that $\norm{\vb_\ell}_2 = \Theta(\sqrt{\width_\ell})$ and $\norm{\Delta \vb_\ell}_2 = \Theta(\sqrt{\width_\ell})$, and \cref{pzn:spectral_pzn} prescribes that the initialization scale and learning rate should be $\sigma^{b}_\ell = \Theta(1)$ and $\eta^{b}_\ell = \Theta(\width_\ell)$. % [bias:7]
```
