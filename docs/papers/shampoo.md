# Shampoo: Preconditioned Stochastic Tensor Optimization
arXiv 1802.09568v2 · Vineet Gupta, Tomer Koren, Yoram Singer (Google Brain; Princeton) [main_arxiv:48-57] · source: references/papers/shampoo/main_arxiv.tex, which only `\include`s `header.tex` ([main_arxiv:36], macros and theorem environments) and `\input`s `adamoo.tex` ([main_arxiv:63]), the whole paper. Figure data files (`T1`, `tensors`, `train_*`, `cifar100_*`, `t2t_*`) are plots only. `adamoo.tex:1545-1615` ("Discussion / Other stuff / TEMP") follows `\end{document}` [adamoo:1543] and is ignored.

Anchor convention: `[adamoo:N]` = line N of `adamoo.tex`, relative to `references/papers/shampoo/`. The paper calls itself "Shampoo" (macro `\NAME`).

## 1. Scope and setting

- A preconditioned stochastic optimizer that keeps the gradient's tensor structure: one full preconditioner matrix per tensor dimension [adamoo:152-161]. Analysed in online convex optimization (regret) [adamoo:165-168]; used on non-convex nets in experiments.
- No parameterization, width/depth, lr-transfer, batch or weight-decay content (None in the source). Learning rate $\eta$ is a free constant; Section 6 gives no exponents.
- Each tensor of a model is an independent variable (block-diagonal preconditioner across tensors) [adamoo:963-971].

## 2. Notation

- Matrix case: $W_t\in\mathbb R^{m\times n}$, $G_t=\nabla f_t(W_t)$, left $L_t\in\mathbb R^{m\times m}$, right $R_t\in\mathbb R^{n\times n}$ [adamoo:225-236].
- $A\succeq0$ symmetric PSD; $A^\alpha$ applies $x\mapsto x^\alpha$ to the eigenvalues [adamoo:296-300]. $\vec(A)$ flattens by rows (not column-major) [adamoo:410-414].
- Order-$k$ tensor $A\in\mathbb R^{n_1\times\dots\times n_k}$, $n=\prod n_i$, $n_{-i}=\prod_{j\ne i}n_j$ [adamoo:765-771]. Matricization $\mathrm{mat}_i(A)\in\mathbb R^{n_i\times n_{-i}}$ [adamoo:808-815]. Mode product $A\times_iM$ with $\mathrm{mat}_i(A\times_iM)=M\,\mathrm{mat}_i(A)$ [adamoo:818-826]. Contraction $A^{(i)}=\mathrm{mat}_i(A)\mathrm{mat}_i(A)^\top\in\mathbb R^{n_i\times n_i}$ [adamoo:830-841].
- Regret $\mathcal R_T=\sum_tf_t(w_t)-\min_{w\in\mathcal W}\sum_tf_t(w)$ [adamoo:328-331]; $D=\max_{t\in[T]}\|W_t-W^*\|_F$ [adamoo:507].

## 3. Assumptions

- Losses $f_t$ convex over $\mathcal W=\mathbb R^{n_1\times\dots\times n_k}$ [adamoo:849-851]; $\epsilon\ge0$ [adamoo:922].
- Matrix theorem: $\mathrm{rank}(G_t)\le r$ for all $t$ [adamoo:494-495]. Tensor theorem: $\mathrm{rank}(\mathrm{mat}_i(G_t))\le r_i$, $r=(\prod_ir_i)^{1/k}$ [adamoo:896].
- No projection onto a bounded domain; $D$ may grow with $T$ and is "not necessarily bounded by a constant" [adamoo:524-536].
- Worked $O(\sqrt T)$ example needs $\|G_t\|_2\le1$ (spectral-norm Lipschitz) and $\epsilon=0$ [adamoo:516-522].

## 4. Rules

| Item | Rule | Anchor |
|---|---|---|
| Matrix init | $W_1=0_{m\times n}$, $L_0=\epsilon I_m$, $R_0=\epsilon I_n$ | [adamoo:193] |
| Matrix statistics | $L_t=L_{t-1}+G_tG_t^\top$, $R_t=R_{t-1}+G_t^\top G_t$ (running sums, no decay) | [adamoo:201-202] |
| Matrix step | $W_{t+1}=W_t-\eta L_t^{-1/4}G_tR_t^{-1/4}$ | [adamoo:208] |
| Tensor init | $W_1=0$, $H^i_0=\epsilon I_{n_i}$ for $i\in[k]$ | [adamoo:868-869] |
| Tensor statistics | $H^i_t=H^i_{t-1}+G_t^{(i)}$ | [adamoo:877] |
| Tensor step | $\tilde G_t\leftarrow\tilde G_t\times_i(H^i_t)^{-1/(2k)}$ for $i=1..k$ (order irrelevant), $W_{t+1}=W_t-\eta\tilde G_t$ | [adamoo:878-880], [adamoo:858-861] |
| Exponent | $1/4$ "arises from our analysis"; it gives an overall step-size decay $O(1/\sqrt t)$ | [adamoo:251-254] |
| Equivalent flat step | $w_{t+1}=w_t-\eta H_t^{-1}g_t$ with $H_t=L_t^{1/4}\otimes R_t^{1/4}$ (matrix), $H_t=(\bigotimes_iH^i_t)^{1/(2k)}$ (tensor) | [adamoo:672-678], [adamoo:946-949] |
| Diagonal variant | $L_t=L_{t-1}+\mathrm{diag}(G_tG_t^\top)$, same for $R_t$; same step; used per dimension when it is too large (threshold "around 1200") | [adamoo:1119-1123], [adamoo:973-980] |
| Vectors / scalars | order $k=1$ in the tensor rule, exponent $-1/2$ (not stated separately; follows from [adamoo:859]) | [adamoo:859], [adamoo:878] |
| Practical changes (not in the analysed algorithm) | roots recomputed every 20-100 steps; momentum $\bar G_t=\alpha\bar G_{t-1}+(1-\alpha)G_t$, $\alpha=0.9$ | [adamoo:998-1001] |
| Implementation | matrix powers via SVD; TensorFlow `tensordot` | [adamoo:958-961] |

The paper never states the $\epsilon$ value used, nor any $\epsilon$ scaling (None in the source).

## 5. Theorems

- **Lemma `lem:regret-md`** [adamoo:361-369]: for any $H_1..H_T\succ0$ the OMD regret is $\le\frac1{2\eta}\sum_t(\|w_t-w^*\|^2_{H_t}-\|w_{t+1}-w^*\|^2_{H_t})+\frac\eta2\sum_t(\|g_t\|^*_{H_t})^2$.
- **Lemma `lem:adareg`** [adamoo:375-388] (Gupta et al. 2017): $H_t=\arg\min_{H\succ0}\{M_t\bullet H^{-1}+\Phi(H)\}$, $M_t=\sum_{s\le t}g_sg_s^\top$ gives $\sum_t(\|g_t\|^*_{H_t})^2\le\sum_t(\|g_t\|^*_{H_T})^2+\Phi(H_T)-\Phi(H_0)$.
- **Lemma `thm:moo-lower`** [adamoo:543-554]: rank $\le r$ gradients, $\epsilon\ge0$: $\epsilon I_{mn}+\frac1r\sum_tg_tg_t^\top\preceq(\epsilon I_m+\sum_tG_tG_t^\top)^{1/2}\otimes(\epsilon I_n+\sum_tG_t^\top G_t)^{1/2}$. Built on `lem:kron-base` [adamoo:563-576]: $\frac1rgg^\top\preceq I_m\otimes G^\top G$ and $\preceq GG^\top\otimes I_n$; and the geometric-mean monotonicity `lem:geomean` [adamoo:460-471] (commuting case, Ando 2004) and `lem:monotone` [adamoo:479-482] ($x^\alpha$ operator-monotone, $\alpha\in[0,1]$).
- **Theorem 1** `thm:regret-2d` [adamoo:493-508]: regret of Alg. 1 vs any $W^*$ is $\le\sqrt{2r}\,D\,\mathrm{tr}(L_T^{1/4})\mathrm{tr}(R_T^{1/4})$, with $L_T=\epsilon I_m+\sum_{t=1}^TG_tG_t^\top$, $R_T=\epsilon I_n+\sum_{t=0}^TG_t^\top G_t$. Proof [adamoo:666-751]: flatten via `lem:vec-kron` [adamoo:445-450]; $\mathrm{tr}$ telescoping with $H_0=0$ [adamoo:684-691]; $\hat H_t=(r\epsilon I+\sum g_sg_s^\top)^{1/2}\preceq\sqrt rH_t$ [adamoo:701-706]; `lem:adareg` with $\Phi(H)=\mathrm{tr}(H)+r\epsilon\,\mathrm{tr}(H^{-1})$ gives $\sum(\|g_t\|^*_{\hat H_t})^2\le2\,\mathrm{tr}(\hat H_T)$ [adamoo:708-728]; total $(\frac{D^2}{2\eta}+\eta r)\mathrm{tr}(H_T)$, optimised at $\eta=D/\sqrt{2r}$ [adamoo:741-749].
- **Rate remark** [adamoo:510-514]: each trace term is $O(T^{1/4})$ "under mild conditions", so regret is $O(\sqrt T)$; with $\|G_t\|_2\le1$, $\epsilon=0$: $\mathrm{tr}(L_T^{1/4})\le mT^{1/4}$, $\mathrm{tr}(R_T^{1/4})\le nT^{1/4}$ [adamoo:516-522].
- **Lemma `thm:moo-tensor`** [adamoo:918-928]: $\epsilon I_n+\sum_tg_tg_t^\top\preceq r\bigotimes_{i=1}^k(\epsilon I_{n_i}+\sum_tG_t^{(i)})^{1/k}$. **Lemma `lem:vec-kron-tensor`** [adamoo:931-938]: $(\bigotimes_iM_i)\vec(G)=\vec(G\times_1M_1\cdots\times_kM_k)$.
- **Theorem 2** `thm:sham-kd` [adamoo:895-906]: regret of Alg. 2 vs any $W^*$ is $\le\sqrt{2r}\,D\prod_{i=1}^k\mathrm{tr}((H^i_T)^{1/(2k)})$, $H^i_T=\epsilon I_{n_i}+\sum_{t=1}^TG_t^{(i)}$. Proof "identical to that of the matrix case" [adamoo:943-952]; trace terms are $O(T^{1/(2k)})$, product $O(\sqrt T)$ [adamoo:909].
- **Theorem 3** `thm:regret-2d-diag` [adamoo:1161-1175]: diagonal variant, same bound with $D_\infty=\max_t\|W_t-W^*\|_\infty$ and $L_T,R_T$ built from $\mathrm{diag}(\cdot)$ (the $R_T$ sum again starts at $t=0$ [adamoo:1172]).

## 6. Derivation logic

1. Full-matrix AdaGrad on the flattened parameters needs $m^2n^2$ memory; keep $L$ ($m\times m$) and $R$ ($n\times n$) instead, $m^2+n^2$ space, $O(m^3+n^3)$ time [adamoo:230-244].
2. The step equals a preconditioned step with $L_t^{1/4}\otimes R_t^{1/4}$ on the flattened gradient, and that Kronecker product dominates (up to $\sqrt r$) the full AdaGrad preconditioner (`thm:moo-lower`), so small eigenvalues are not lost [adamoo:255-259, 556-558].
3. The exponent $1/4$ per side makes the combined preconditioner $\sim$ the square root of the accumulated second moment, the AdaGrad $O(1/\sqrt t)$ decay [adamoo:251-254]; for order $k$ each of the $k$ modes gets $1/(2k)$ [adamoo:859].
4. Compared with K-FAC: no model-specific structure or Fisher sampling, only gradients [adamoo:285-289].

## 7. Empirical claims

- Setup [adamoo:993-1001]: batch 128 (gradient averaged; preconditioners updated once per batch); delayed roots and momentum $\alpha=0.9$ as in Section 4.
- Steps/s on a Tesla K40 (Table `tab:runtimes`) [adamoo:1011-1020]: SGD / Adam / AdaGrad / Shampoo: CIFAR10 ResNet-32 2.184 / 2.184 / 2.197 / 2.151; CIFAR10 Inception 3.638 / 3.667 / 3.682 / 3.506; CIFAR100 ResNet-55 1.210 / 1.203 / 1.210 / 1.249; LM1B Attention 4.919 / 4.871 / 4.908 / 3.509.
- CIFAR-10: ResNet-32 (2.4M params, 5% error) and small Inception (1.65M, 7.5%); for each optimizer 10 learning rates in $[0.01,10]$ (range rescaled for Adam), best chosen [adamoo:1057-1063]. CIFAR-100: 55-layer ResNet, 13.5M params, all order-4 tensors, largest $(256,3,3,256)$, no batch norm, 24% error [adamoo:1065-1067]. LM1B: 9.8M-param Attention model, largest $(2000,256)$; Shampoo at default $\eta=1.0$, others swept [adamoo:1081-1084]. Qualitative claim of faster convergence in training loss [adamoo:183-186]; the figures are plots, not tables.

## 8. Reference code pointers

- None in the source; PyTorch implementation only "planned" [adamoo:961]. Pseudocode: [adamoo:190-216] (matrix), [adamoo:865-886] (tensor), [adamoo:1130-1156] (diagonal).

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. **VERIFIED, sum index.** $R_T$ is defined with $\sum_{t=0}^T$ [adamoo:506, 1172] but $L_T$ with $\sum_{t=1}^T$ [adamoo:505] and the algorithm accumulates from $t=1$ [adamoo:202]; there is no $G_0$. Tensor theorem uses $t=1$ for every mode [adamoo:904].
2. **VERIFIED, theorem omits the step size it needs.** Theorems 1-3 bound the regret of the algorithm for any $\eta$ [adamoo:496-503, 897-903], but the proof sets $\eta=D/\sqrt{2r}$ [adamoo:741]. The algorithm's $\eta$ is free [adamoo:208] and $D$ depends on the iterates (so on $\eta$), so the bound is for a tuned, circular $\eta$; with other $\eta$ the proof gives $(\frac{D^2}{2\eta}+\eta r)\mathrm{tr}(H_T)$ [adamoo:747].
3. **VERIFIED, $H_0$.** The telescoping uses $H_0=0$ [adamoo:691] while the algorithm starts at $L_0=\epsilon I$ [adamoo:193]; the bound still holds because $H_t-H_{t-1}\succeq0$ and $\mathrm{tr}$ telescopes, but the stated initial value differs from the pseudocode's.
4. **SUSPECTED, "$O(T^{1/4})$ under mild conditions"** [adamoo:511-512] is shown only for bounded spectral-norm gradients with $\epsilon=0$ [adamoo:516-520]; with $\epsilon>0$ the $\mathrm{tr}$ includes $m\,\epsilon^{1/4}$, and $D$ is unbounded without projection [adamoo:524-528], so the $O(\sqrt T)$ claim is conditional on $D=O(1)$.
5. **SUSPECTED, experimental baselines.** Shampoo is run at its default $\eta=1.0$ on LM1B while the other optimizers are swept [adamoo:1084]; CIFAR sweeps use 10 values in $[0.01,10]$, with the grid rescaled for Adam [adamoo:1058-1059]. The practical Shampoo (delayed roots, momentum, diagonal fallback above ~1200) is not the algorithm the theorems cover [adamoo:997-1001, 980].
6. Cosmetic: with $\epsilon=0$ the step $L_t^{-1/4}$ needs invertible $L_t$, which only $\epsilon>0$ guarantees [adamoo:193, 208]; `lem:adareg` uses $H_0$ without defining it [adamoo:386].

### 9b. Discrepancies between this paper and our files

Grep of "shampoo" (case-insensitive) in `tensor_engine/`, `README.md`, `docs/findings.md`, `docs/research/`, `tests/references.py` found the mentions used below; `tests/references.py` has none.

1. **Exponents match.** `tensor_engine/calculus.py:1379` `SHAMPOO = Chain(Kronecker(0.25, 0.25), "shampoo")` and the default fields at `calculus.py:836-837` equal the paper's $L^{-1/4}GR^{-1/4}$ for $k=2$ [adamoo:208, 878]. `SHAMPOO2 = Kronecker(0.5, 0.5)` (`calculus.py:1380`; "Shampoo$^2$" in `docs/research/preconditioned_transfer.md:21`) is not in this paper; it is the practical exponent of other work (see `docs/papers/soap.md:82`, its idealised Shampoo is $\hat H^{-1/2}G$ with $\hat H=L\otimes R/\mathrm{Trace}(L)$, i.e. $L^{-1/2}GR^{-1/2}$ up to a scalar) and is a different optimizer from the paper's.
2. **Statistics differ (EMA vs sum).** The engine executes $L\leftarrow\beta_2L+(1-\beta_2)GG^\top$, bias-corrected, with an EMA momentum $M$ and inverse roots every `every=10` steps (`calculus.py:930-938`, `840`). The paper's $L_t$ is an undecayed running sum starting at $\epsilon I$ [adamoo:193, 201-202], i.e. $t$ times the mean, which is where the paper's $O(1/\sqrt t)$ step decay [adamoo:251-254] comes from. The engine's bias-corrected EMA is a mean, so the executed step does not decay in $t$ (a $\sqrt t$ factor larger for $e_L+e_R=1/2$). The engine's momentum $(1-\beta_1)$ form matches the paper's practical $\bar G_t$ [adamoo:1000]; its refresh period (10) is below the paper's 20-100 [adamoo:998]. The engine's exponents are unaffected; the absolute lr scale is not the paper's.
3. **$\epsilon$.** Engine: $\epsilon I$ added to the (bias-corrected) statistic at root time and eigenvalues clamped at $\epsilon$ (`calculus.py:918-919`), damping "in eigenvalue units" (`calculus.py:831`, `claims/calculus.py:401-403`). Paper: $\epsilon I$ is the initial value of the undecayed sum [adamoo:193], so $\epsilon$ is damping relative to the sum; the experiments (Section 7) give no $\epsilon$ value. Same placement (added to $L,R$), different normalisation; the eigenvalue-scale tracking rule is ours.
4. **First step.** `Kronecker.first_step` (`calculus.py:940-949`) uses $L=GG^\top$, $R=G^\top G$ with damping negligible, giving singular-value map $s\mapsto s^{1-2(e_l+e_r)}$. This is exactly the paper's $t=1$ step with $\epsilon\to0$: $(GG^\top)^{-1/4}G(G^\top G)^{-1/4}=UV^\top$ for $G=U\Sigma V^\top$ (derived here from [adamoo:201-208]; not stated in the paper).
5. **"~ orthogonalisation" (`calculus.py:832`).** True only for the first step, or for a step with unaccumulated statistics ($e_l+e_r=1/2$ gives exponent $0$, `calculus.py:949`, matching `docs/research/preconditioned_transfer.md:73`). The paper never mentions orthogonalisation, Muon or the polar factor (grep: none in `adamoo.tex`). With accumulated statistics $L_t\approx t\,\mathbb E[GG^\top]$ the paper's step is a $1/\sqrt t$-scaled preconditioned step, not $UV^\top$; the docstring's "~" is a first-step/stationary-rank-one statement from our theory, not the paper's.
6. **Tensors and vectors.** Paper: any order $k$, exponent $1/(2k)$ per mode, vectors are $k=1$ with exponent $-1/2$ [adamoo:859, 878]; conv kernels are order-4 [adamoo:1066]. Engine: matrices only (`execute` assumes 2-D `g.shape[0], g.shape[1]`, `calculus.py:928-929`); "Vectors run Adam" (`calculus.py:835, 907-908`). Adam's $\sqrt{v}$ is the paper's $k=1$ exponent $-1/2$ with diagonal EMA statistics, so the exponent agrees; the full-matrix $k=1$ preconditioner and the order-$k$ rule are not modelled.
7. **Blocking and diagonal fallback.** Engine `block=(b_in, b_out)` (`calculus.py:833-834`, source Qiu et al.) is not in this paper; the paper's diagonal-per-dimension fallback above ~1200 [adamoo:973-980, 1119-1123] has no engine counterpart (blocked Shampoo is not executable, `calculus.py:870-871`).
8. **No regret content in the engine.** The engine uses only the update rule; none of the regret bounds or their assumptions (convexity, rank $\le r$, bounded $D$) appears in `tensor_engine/`, `README.md:98, 227`, or `docs/findings.md:510`; those mentions only name Shampoo as an optimizer.
