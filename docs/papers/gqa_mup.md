# GQA-μP: The Maximal Parameterization Update for Grouped Query Attention
arXiv 2605.15290v1 · Kyle R. Chickering, Huijuan Wang, Mengxi Wu, Alexander Moreno, Muhao Chen, Xuezhe Ma, Daria Soboleva, Joel Hestness, Zhengzhong Liu, Eric Xing · source: references/papers/gqa_mup/iclr2026_conference.tex (the only `toplevel` file in 00README.json; it `\input`s `_content/00_abstract`, `sections/01_introduction`, `05_related_work`, `02_spectral_feature_learning`, `03_empirical_results`, `06_conclusions`, and appendices `appen/01_detailed_math`, `appen/06_extended_experimental` [m:93-117]; appendices 02-05 are commented out and not transcribed)

Anchor convention, all paths relative to `references/papers/gqa_mup/`: `[m:N]` = `iclr2026_conference.tex:N`, `[abs:N]` = `_content/00_abstract.tex:N`, `[s1:N]` = `sections/01_introduction.tex:N`, `[s2:N]` = `sections/02_spectral_feature_learning.tex:N`, `[s3:N]` = `sections/03_empirical_results.tex:N`, `[s5:N]` = `sections/05_related_work.tex:N`, `[s6:N]` = `sections/06_conclusions.tex:N`, `[a1:N]` = `appen/01_detailed_math.tex:N`, `[a6:N]` = `appen/06_extended_experimental.tex:N`. TeX lines starting with `%` are commented out and are not part of the paper; they are not transcribed (this includes an earlier, commented-out rule table with extra rows [s2:18-67] and an earlier commented-out depth derivation [s2:278-314]).

## 1. Scope and setting

- Architecture: Transformers with grouped-query attention (GQA); $H$ query heads, $p$ distinct key/value heads, $r=H/p$ the number of repetitions of each K/V head [s2:207-208]. Experiments: untied embeddings, GELU, sequence length 8192 [a6:4-5].
- Optimizer: Adam / AdamW (PyTorch implementation, "coupled" weight decay in the paper's terminology, see footnote at [s2:176]) [s2:175-182, s2:Table 1 caption]. The paper says the framework "extends well" to Muon with weight decay [s2:175] but derives nothing for it.
- Scaling axes with rules: width $n$ (embedding dimension), K/V repetition $r$, weight decay (coupled), residual depth $L$ (a single exponent, $\beta=\Theta(L^{-1})$) and Adam $\epsilon$ (appendix, $\epsilon\propto1/n$). Batch size and duration are not parameterized; batch size in experiments follows $B=0.000733\sqrt{n_\text{tokens}}$ [a6:7-9].
- Method: spectral-norm condition of Yang, Simon, Bernstein (2023) is promoted to the *definition* of feature learning [s2:123], applied to every compositional unit [s2:125-127], and the spectral norm is replaced by an "expectation operator norm" for rank-degenerate matrices [s2:98-102].
- Proved vs empirical: heuristic derivations at the level of asymptotic $\Theta(\cdot)$ arguments (Bai-Yin theorem, LLN/CLT), two lemmas in the appendix [a1:43, a1:98], and experiments. No theorem environments.

## 2. Notation and definitions

Macros (`math_commands.tex`): `\mup` = $\mu$P [math_commands.tex:513]; `\norm{A}` = $\left\|\,A\,\right\|$ [math_commands.tex:512]; `\E` = $\mathbb E$, `\R` = $\mathbb R$ [math_commands.tex:478-480]; `\ep` = $\varepsilon$ [math_commands.tex:514]; `\bigcomp` = $\bigcirc$ (composition operator) [math_commands.tex:505]; `\bm` bold math.

- $\bm W^\ell\in\mathbb R^{n_\ell\times m_\ell}$ weight matrices indexed by layer $\ell$ [s2:69]. $\bm W_t^\ell=\bm W_0^\ell+\sum_{k=1}^t\Delta\bm W_k^\ell$ with $\Delta\bm W_t^\ell=\bm W_t^\ell-\bm W_{t-1}^\ell$ [s2:70] (the sum index is printed as $\Delta\bm W_t^\ell$ inside a sum over $k$; see 9a).
- $n$: embedding (input) dimension [Table 1 caption, s2:133]; $r$: K/V head repetition count [s2:133, s2:208].
- Spectral norm: $\|\bm W\|:=\sup_{\|x\|_2=1}\|\bm Wx\|_2$ [s2:74].
- **Spectral condition** (Eq. `eq:spectral_condition`, from Yang et al. 2023) [s2:71-73]:
$$\|\bm W^\ell_0\|=\Theta(\sqrt{n_\ell}/\sqrt{m_\ell}),\qquad \|\Delta\bm W_t^\ell\|=\Theta(\sqrt{n_\ell}/\sqrt{m_\ell}).$$
- **Yang feature learning** (Eq. `eq:yang_feature`, "in the sense of \cite{yangtensoriv}") [s2:108-110]: for all pre-activations $h^\ell$,
$$\|h^\ell_0\|_2=\Theta(\sqrt n),\qquad \|\Delta h^\ell_t\|_2=\Theta(\sqrt n).$$
- **Expectation operator norm** (Eq. `eq:expected_operator_norm`) [s2:98-101]: for input distribution $\Omega$,
$$\|\bm A\|_{\mathbb E,\Omega,p}:=\mathbb E_{x\sim\Omega}\left[\frac{\|\bm Ax\|_p}{\|x\|_p}\right].$$
Convention: $\|\bm A\|_E=\|\bm A\|_{\mathbb E,\mathcal N(0,1),2}$ with $x$ having i.i.d. entries [s2:102]. Footnote [s2:98]: this is only a seminorm unless $\text{supp}\,\Omega=\mathbb R^n$ (inputs could lie in the nullspace); the paper says this does not occur in training.
- **Concatenation:** $\bm W_{p,K},\bm W_{p,V}\in\mathbb R^{\frac nr\times n}$; full weights $\bm W_K^\oplus=\bigoplus_{m=1}^r\bm W_{p,K}$, $\bm W_V^\oplus=\bigoplus_{m=1}^r\bm W_{p,V}$, $\oplus$ = concatenation along the first (output) dimension [s2:210-214]. Footnote [s2:214]: $\bm A^\oplus x=(\bm Ax)^\oplus$. Standard MHA: $\bm W_K,\bm W_V\in\mathbb R^{n\times n}$ partitioned into $H$ heads of size $n/H$, $k_i=(\bm W_Kx)_i$, $v_i=(\bm W_Vx)_i$ [s2:207].
- **Adam** [a1:5-15]: $g_t=\nabla_{\bm W}f(\bm W_{t-1})$, $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$, $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$, $\hat m_t=m_t/(1-\beta_1^t)$, $\hat v_t=v_t/(1-\beta_2^t)$, update $\bm W_t=\bm W_{t-1}-\eta\,\hat m_t/(\sqrt{\hat v_t}+\varepsilon)$ (Eq. `eq:adam_update`). $\hat{\bm r}_t:=\hat m_t/(\sqrt{\hat v_t}+\varepsilon)$ (Eq. `eq:adam_r`) "will always have typical size 1 (for $\varepsilon$ sufficiently small)" [a1:16-20].
- **AdamW** (Eq. `eq:adamw_update`) [s2:180-182]: $\Delta\bm W_t=-\lambda\eta\bm W_t-\eta\hat{\bm r}_t$.
- Decoupled weight decay as the paper writes it [s2:176]: $\Delta\bm W_t=-\lambda\bm W_t-\eta\hat{\bm r}_t$.
- $\tau_\text{epoch}=(\lambda_0\times\eta_0\times\text{iters})^{-1}$ [s3:147].
- $\lambda_0,\eta_0,\sigma_0$: base weight decay, learning rate, init scale; $\sigma$ init scale (std in eq. `eq:learning_rate_scale`) [s2:261].
- Depth notation: $G^\ell(x)=x+\beta g^\ell(x)$, $\overline G_t^\ell=\bigcirc_{k=1}^\ell G_t^k$, $\beta$ the residual-branch multiplier independent of $\ell$ [s2:319-332].

## 3. Assumptions

- **Spectral condition as definition of feature learning** [s2:123]: "we propose using it as the definition of feature learning" (applies Eq. `eq:spectral_condition` to weights and, recursively, to every compositional unit $\varphi^\ell:\mathbb R^m\to\mathbb R^n$ [s2:125-127]).
- **Adam step size** [a1:20]: $\hat{\bm r}_t$ has typical entry size 1 for small $\varepsilon$; its spectral norm is then estimated by Bai-Yin "depending on whether the layer is vector-like or matrix-like". Used for LR derivations [a1:20-31] and [s2:254-258].
- **Inputs i.i.d.** [s2:95]: "the inputs to a GQA layer during training are i.i.d." (attributed to Tensor Programs); used to justify the expectation operator norm in place of the spectral norm.
- **LLN and CLT** applied to the expected operator norm of $\bm W_0^\oplus$ [s2:216], and to $\mathbb E\|Ax\|_2^2=\Theta(\sigma^2n^2)$ [a1:107-108].
- **Depth section, stated assumptions** [s2:323-327]:
  - Assumption 1 (Input Scaling): $\|x\|_2=\Theta(\sqrt n)$, so base units satisfy the spectral condition.
  - Assumption 2 (Stable Operator Norms): $\|g^\ell\|=\Theta(1)$, $\|\Delta g^\ell\|=\Theta(1)$, $g^\ell$ full-rank, and $\beta\|g^\ell\|<1$.
  - Assumption 3 (No Exact Cancellation): "standard assumption in the $\mu$P and Tensor Programs literature"; intuition in [a1:113-117] (weights and their updates act on weakly correlated, nearly orthogonal directions, so the norm of a sum stays on the order of the combined contribution).
  - Also $\beta<1$ is used in the induction [s2:343] and $L\ge$ large (asymptotic) [s2:355].
- **Asymptotics in $r$ are formal** [s2:269-270]: $n\ge r$; $r$ is not scaled to infinity in practice (typically $\le16$); the primary objective of scaling with $r$ is empirical, to prevent learning-rate drift.
- **Coupled weight decay** is the type studied; the decoupled version "prescribes the scaling $\lambda=\lambda_0$" [s2:176].
- **Adam $\varepsilon$ derivation** uses the gradient scaling $\Theta(1/n)$ for a hidden layer, attributed to Yang et al. (Tensor Programs V) [a1:36].

## 4. Rules / parameterization tables

### 4.1 Table 1 `tab:mup-gqa` [s2:130-170]

Caption [s2:133]: "The table summarizes the parameterization of Transformers with Grouped-Query Attention (GQA), where $n$ denotes the input dimension and $r$ is the number of key-value head repetitions. Modifications specific to GQA are highlighted in blue. The derivations of learning rate and weight decay follow the AdamW implementation in PyTorch." Columns: Embed. | Unemb. | Attn. (Q, O) | Attn. (K, V) | Feed-forward [s2:138]. Entries are gray except the two blue (GQA-specific) cells in the K,V column's LR and Weight Decay rows. There is a single parameterization (no SP column, no separate unit-scaling column). Only one optimizer is covered (AdamW); no SGD rules. The table has no rows for $\epsilon$, residual multiplier, attention-logit scale, biases or layer norms, and no depth or batch/duration factors.

| Row (TeX line) | Embed. | Unemb. | Attn. (Q, O) | Attn. (K, V) | Feed-forward |
|---|---|---|---|---|---|
| Init. Var. [140-145] | $1$ | $1$ | $1/\sqrt n$ | $1/\sqrt n$ | $1/\sqrt n$ |
| Multiplier [147-152] | $1$ | $1/n$ | $1$ | $1$ | $1$ |
| LR [154-159] | $1$ | $1$ | $1/n$ | (blue) $(1+\sqrt r)/(2n)$ | $1/n$ |
| Weight Decay [161-166] | $1$ | $1$ | $n$ | (blue) $2n/(1+\sqrt r)$ | $n$ |

The row is labelled "Init. Var." but the entries are written as $1/\sqrt n$; see 9a. The text states the matching init rule in terms of $\sigma$ (Eq. `eq:learning_rate_scale`) [s2:260-263]:
$$\sigma=\frac1{\sqrt n}\sigma_0,\qquad \eta=\frac{1+\sqrt r}{2n}\eta_0.$$
The paper normalizes by a factor of two "to ensure that when $r=1$ our scalings agree with the usual full-rank hidden layer scalings" [s2:259].

### 4.2 Learning-rate rules from the Adam re-derivation, Appendix A.1 [a1:20-31]

Multiplier-free form; each is $\|\Delta\bm W_t\|=\Theta(\eta\cdot\text{Bai-Yin})$ set equal to the spectral condition:

| Layer | Computation (as printed) | Result |
|---|---|---|
| input layer $\bm W^0$ [a1:21-23] | $\|\Delta\bm W_t^0\|=\Theta(\eta^0\sqrt n)=\Theta(\sqrt n)$ | $\eta^0=\Theta(1)$ |
| hidden layers $\bm W^\ell$ [a1:25-27] | $\|\Delta\bm W_t^\ell\|=\Theta(\eta^\ell n)=\Theta(1)$ | $\eta^\ell=\Theta(n^{-1})$ |
| output layer $\bm W^{L+1}$ [a1:29-31] | $\|\Delta\bm W_t^{L+1}\|=\Theta(\eta^{L+1}\sqrt n)=\Theta(n^{-1/2})$ | $\eta^{L+1}=\Theta(n^{-1})$ |

### 4.3 K/V projection rule, Section 3.2 [s2:216-263]

- Init: $\|\bm W_0^\oplus\|_E=\Theta(\sigma n^{1/2})$ so $\sigma=\Theta(n^{-1/2})$ [s2:229-232].
- Spectral norm of the constituent matrix: $\|\bm W_0\|=\Theta\!\left(\sigma\left(\sqrt n+\sqrt n/\sqrt r\right)\right)=\Theta\!\left(\frac{1+\sqrt r}{\sqrt r}\right)$ (Eq. `eq:gqa_deriv`) [s2:233-235].
- Update: with Adam, $\|\Delta\bm W_t\|=\eta\|\hat{\bm r}_t\|=\Theta\!\left(\frac{\eta n}{\sqrt r}\right)=\Theta\!\left(\frac{1+\sqrt r}{\sqrt r}\right)$, hence $\eta=\Theta\!\left(\frac{1+\sqrt r}{n}\right)$ [s2:254-259], normalized to $\frac{1+\sqrt r}{2n}\eta_0$ (Eq. `eq:learning_rate_scale`). The requirement used is $\|\Delta\bm W_t\|=\Theta(\|\bm W_0\|)$ [s2:254].

### 4.4 Weight decay rules, Section 3.1 [s2:172-200]

- Balance condition [s2:184-186]: $\|\Delta\bm W_t\|=\Theta(\lambda\eta\|\bm W_t\|)=\Theta(\eta\|\bm r_t\|)=\Theta(1)$. With $\|\Delta\bm W_t\|\approx\|\bm W_t\|$ in the feature-learning limit, $\lambda\eta=\Theta(1)$ [s2:188].
- $\mu$P learning rates recalled [s2:188]: $\eta=\Theta(1)$ input layers, $\eta=\Theta(1/n)$ hidden and output layers. Hence $\lambda^0=\Theta(1)$ for input layers and $\lambda^\ell=\Theta(n)$ for hidden and output layers [s2:188].
- Sensitivity argument [s2:190-198]: $\lambda^\ell=\lambda_0n^{1+\delta}$ makes weights decay toward 0 ignoring data; $\lambda=\lambda_0n^{1-\delta}$ makes decay negligible ("collapses back to standard Adam"). "Thus, the scaling $\lambda=\Theta(n)$ maintains the necessary equilibrium" [s2:198].
- Decoupled weight decay [s2:176]: $\lambda=\lambda_0$, "the base weight decay term should not scale with model size".
- The text states $\lambda=\Theta(n)$ for "hidden and output layers" [s2:188]; Table 1's Unemb. WD cell is $1$ [s2:163] (discussed in 9a-5).

### 4.5 Adam $\varepsilon$ rule, Appendix A.1 [a1:32-40]

- With $\beta_1=\beta_2=1$: $\hat{\bm r}_t=g_t/(|g_t|+\varepsilon)$ [a1:34]. Hidden-layer gradient $\Theta(1/n)$ (Yang et al.) [a1:36]; with $\bar g_t=g_t/n$: $\hat{\bm r}_t=\bar g_t/(|\bar g_t|+n\varepsilon)$ [a1:38], which is not $\Theta(1)$ for $n=\Omega(\varepsilon^{-1})$, "the Adam updates decay like $n^{-1}$".
- Rule: "we must scale $\varepsilon=\varepsilon_0/n$" [a1:40]. In practice the subtlety "can be avoided by setting $\varepsilon=10^{-12}$ instead of the usual default of $10^{-8}$". The paper says Dey et al. 2023 and Everett et al. 2024 make the same conclusion about scaling $\varepsilon$ [a1:40]. The rule is stated for hidden layers; no per-parameter-type $\varepsilon$ table is given.

### 4.6 Residual depth rule, Section 3.3 [s2:317-355]

- Residual block $G^\ell(x)=x+\beta g^\ell(x)$; result $\beta=\Theta(L^{-1})$ [s2:352]. $\beta=\Theta(L^{-\alpha})$ with $\alpha>1$ "causes the residual branches to vanish entirely, degenerating into trivial dynamics" (citing Tensor Programs VI) [s2:355]. The paper does not discuss $\alpha\in[\tfrac12,1)$ in the active text. It claims the same result as Dey et al. 2025 (Complete-P) [s2:355, s2:317].

### 4.7 Not given in the source

Attention-logit scale ($1/d_\text{head}$ vs $1/\sqrt{d_\text{head}}$), layer-norm and bias rules, per-parameter $\epsilon$ table, residual-multiplier row, batch-size and duration factors, MoE, and any rule for varying head size or number of query heads independent of $n$ are not given. The only GQA-specific structure is the $r$-dependence of the K/V LR and weight decay (Table 1); experiments keep head size 64 [a6:32-37, a6:60-65].

## 5. Theorems, lemmas, propositions, corollaries

**Lemma 1 `lem:concat` (Scaling Concatenated Spectral Norms)** [a1:43-48]. Let $A\in\mathbb R^{n\times\frac nr}$ for some integer $r\ge1$, where $r$ is the number of repetitions of key and value heads, be a matrix with $\|A\|>0$. Then with $A^\oplus:=\bigoplus_{j=1}^rA$,
$$\|A^\oplus\|=\sqrt r\,\|A\|.$$
Proof idea [a1:50-96]: writes the $r$-fold repetition as $A^*=[A\,A\cdots A]$ (horizontal), takes the SVD $A=U\Sigma V^T$, factors out $U$, and shows $A^*A^{*T}=U\,\text{diag}(r\Lambda^2,0,\dots)\,U^T$, so the largest eigenvalue of $AA^T$-type product is $r\lambda_{\max}^2$. Uses only unitarity of $U,V$. (The dimensions and direction of concatenation in the statement and proof differ from Section 3.2; see 9a.)

**Lemma 2 `lem:asymptotc_equivalence_of_norms`** [a1:98-103]. Let $A\in\mathbb R^{n\times n}$ have i.i.d. entries. For $x\sim\mathcal N(0,1)$ with i.i.d. entries,
$$\|\bm A\|_{\mathbb E}=\Theta(\|\bm A\|).$$
Proof idea [a1:105-111]: $\|\bm A\|=\Theta(\sigma\sqrt n)$ ($\sigma$ called "the variance of the i.i.d. entries" in the proof); LLN and CLT give $\mathbb E\|Ax\|_2^2=\mathbb E\sum_i(\sum_jA_{ij}x_j)^2=\Theta(\sigma^2n^2)$; the result follows since $\|x\|_2=\Theta(\sqrt n)$. The main text cites this for "when $A$ is square with i.i.d. entries" [s2:102].

**Depth-composition bound** (derivation in main text, not labelled a theorem) [s2:334-352]. Under Assumptions 1-3, $\|\overline G_t^\ell\|=\Theta(\|\overline G_t^{\ell-1}\|+\beta\|g_t^\ell\|\|\overline G_t^{\ell-1}\|)$ [s2:336], and by induction $\|\overline G_t^L\|=\Theta(1+L\beta)$ [s2:349]. Proof idea [s2:339-346]: base case $\|\overline G_t^0\|=\|I\|=1$; the step $\|\overline G^{\ell+1}\|\le\Theta((1+\ell\beta)+\beta(1+\ell\beta))=\Theta(1+\ell\beta+\beta+\ell\beta^2)$ and the claim that the higher-order term $\ell\beta^2$ is dominated because $\beta^2<\beta$. Requiring depth-independence forces $L\beta=\Theta(1)$, i.e. $\beta=\Theta(L^{-1})$ [s2:352].

**Weight decay and GQA derivations** are in Section 4 above; the paper has no other lemma/theorem.

## 6. Derivation logic / heuristics

In the paper's order:

1. **Spectral condition** [s2:69-74]: Yang et al. prove that Eq. `eq:spectral_condition` on weights implies Yang feature learning (Eq. `eq:yang_feature`) [s2:107-111]. The converse is said not to hold: [s2:113-121] consider $h(x)=\bm Wx$, $\bm W\in\mathbb R^{n\times n}$, $\|\bm W_0\|=\Theta(1)$, $\|x\|_2=\Theta(\sqrt n)$, and an update with $\|\Delta\bm W_t\|=\Theta(L^{-\alpha})$, $\alpha>0$; $\Delta h_t=\Delta\bm W_tx_t+\bm W_{t-1}\Delta x_t$; with $\|\Delta x_t\|_2=\Theta(\sqrt n)$ and no cancellation, $\|\Delta h_t\|=\Theta(\sqrt n(1+L^{-\alpha}))=\Theta(\sqrt n)$ so feature learning in the sense of Eq. `eq:yang_feature` holds although the spectral condition fails. The paper says this precise situation arises for GQA [s2:121]. Therefore the spectral condition is the stronger notion and is used as the definition [s2:123]; it also implies that coordinate checks should examine weight norms (Figure `fig:df_input_norm` vs `fig:dw_adam`) [s2:123].
2. **Spectral norm fails for rank-degenerate matrices** [s2:91-96]: for $n\times n$ i.i.d. $A$, $\|A\|=2\sqrt n$ asymptotically [s2:92]; for GQA's rank-degenerate matrices, the maximizing direction "occurs with probability zero" for i.i.d. inputs, so use the expectation operator norm. Figure `fig:expected_norms` [s2:76-87] demonstrates this (see Section 7).
3. **Functional-analytic view** [s2:125-127]: apply the first spectral condition to each compositional unit $\varphi^\ell$, recursively from the end-to-end computation; together with requiring all trainable parameters to satisfy both parts, this gives a unified residual-layer treatment.
4. **Weight decay** [s2:172-200]: balance $\lambda\eta\|\bm W\|\sim\eta\|\bm r\|\sim1$ gives $\lambda\eta=\Theta(1)$ and thus $\lambda=\Theta(n)$ for layers with $\eta=\Theta(1/n)$.
5. **GQA K/V** [s2:206-263]: init from the expected operator norm of the concatenation; LR from the spectral norm of the constituent matrix via Bai-Yin (Eq. `eq:gqa_deriv`) with target $\|\Delta\bm W_t\|=\Theta(\|\bm W_0\|)$; factor $2$ normalization so $r=1$ recovers the dense hidden rule. The paper notes that, as $r\to\infty$ is not realistic (since $n\ge r$), the targeted use is preventing LR drift when changing $r$ [s2:269-270].
6. **Depth** [s2:317-355]: composition-norm recursion under assumptions 1-3 gives $\beta=\Theta(1/L)$; the paper says this is obtained "without recourse to lazy-learning" [abs:4] and "we do not need this additional assumption" [s2:317].
7. **Adam re-derivation** [a1:3-40]: spectral-norm estimates from Bai-Yin per layer type (input/hidden/output) and the $\varepsilon\propto1/n$ correction.

Dichotomy claim [s3:115-118]: "one may achieve feature learning in the sense of [spectral condition] and thereby obtain learning rate transfer, but at the cost of increasingly noisy dynamics as the number of KV heads decreases; alternatively, one may constrain the variance as we decrease the number of KV heads to stabilize the training, but this leads to a shift in optimal learning rate." Consequently the paper suggests that "it may be preferable to avoid using GQA altogether" when transferable dynamics are critical [s3:118]. Contribution 2 states that transferring across different numbers of GQA repetitions "leads to noisy transfer dynamics" [s1:30].

## 7. Empirical claims

Common setup [a6:1-21]: Transformer LMs, untied embeddings, GELU; OpenWebText [a6:21]; sequence length 8192; batch size $B=0.000733\times\sqrt{n_\text{tokens}}$ (Eq. `eq:batch_tokens`) [a6:9], following Bergsma et al. (isoloss sweeps; their estimated exponent 0.46 rounded to 0.5; own sweeps, so "specific to our setup") [a6:11]; cosine LR schedule with warmup $n_\text{warmup}=\min(\text{int}(0.02\,n_\text{training}),\ \text{int}(375\text{e}6/(B\times L)))$ (Eq. `eq:warmup`, from Dey et al. 2025, $B$ batch size, $L$ sequence length) [a6:13-19].

- **Figure 1 `fig:gqa_ablation_no_fsdp`** [s1:35-44]: standard parameterization (left), vanilla Adam-$\mu$P (middle), GQA-$\mu$P (right); fixed model size, varying number of KV heads; dashed lines mean optimal LR, grey band their standard deviation; 10 TPP. Claim [s3:106-112]: vanilla Adam-$\mu$P (KV heads initialized as hidden layers) does not account for the shift due to GQA, GQA-$\mu$P brings the optimal LRs into "a much narrower region"; noise grows as KV heads decrease. Setup (App. `app:gqa_exp`) [a6:48-68]: Table `tab:gqa_exp`: width 768, depth 7, 12 heads, head size 64, KV heads $\in\{1,2,3,4,6,12\}$ (reps $12,6,4,3,2,1$), params 125.55M-133.12M (non-embedding 80.62M-88.19M), 10 TPP, dataset 806.2M-881.9M tokens, batch 262144 tokens (32 sequences; 33 sequences/270336 tokens for 12 KV heads), iterations 3075, 3102, 3128, 3154, 3207, 3262. Base weight decay $\lambda_0=0.1$; base Adam $\varepsilon=10^{-9}/n$ ($n$ embedding dimension, "to match the predicted Adam $\varepsilon$ scaling of Dey et al. 2025"); 3 runs per point, seeds 42, 43, 44 [a6:50]. The base LR is the swept variable; its chosen values are not stated in the TeX (the figure is a PDF).
- **Coordinate checks** (App. `app:cc_exp`) [a6:43-45]: Table `tab:cc_exp` [a6:23-41]: width 576, depth 8, 12 heads, head size 64, KV heads $\{1,2,3,4,6,12\}$ (reps $12,6,4,3,2,1$); weight decay 0, float32, Adam $\varepsilon=10^{-12}$, initial std $0.02$, other Adam settings PyTorch defaults, seeds 1-10 (average and confidence interval), batch size 1, sequence length 1024.
  - Fig. `fig:df_input_norm` [s3:58-66]: Yang-style check of $\|\Delta h_t^\ell\|_2$ under vanilla Adam-$\mu$P across KV heads; claim: passes (stable), "indicate that the implementation is correct", yet LR does not transfer [s3:61-63, s3:93-94, a6:109-112].
  - Fig. `fig:dw_adam` [s3:69-78]: coordinate check of $\|\Delta\bm W\|$ under vanilla Adam-$\mu$P; claim: fails the spectral condition, "a clear non-linear dependence on the number of KV heads" [s3:95].
  - Fig. `fig:dw_gqa` [s3:80-86]: same check under GQA scalings, eight hidden layers; claim: passes [s3:99-100]. The two schemes "share the same initialization scaling", so $\|\bm W\|$ is not compared directly [s3:98].
  - Fig. `fig:expected_norms` [s2:76-87]: $r$ = number of KV repetitions; caption claim: spectral norm fails to capture low-rank behavior for i.i.d. $\mathcal N(0,1)$ inputs. (The explanatory sentences about the plotted lines are commented out in the TeX [s2:82, s2:84]; the figure is a PNG.)
- **LR transfer at 20 TPP** (Fig. `fig:tpp20_lr_transfer`, App. "Transfer at Compute-Optimal Training Horizons") [a6:98-107, a6:115-121]: 136M proxy swept at $r\in\{1,2,4,8\}$ on a half-power LR grid, 1.2B target swept at $r=4$ on whole-power steps. Target optimum $2^{-9}$ under both parameterizations. Vanilla $\mu$P: proxy optima for $r\in\{1,2,4\}$ at $2^{-8.5}$, only $r=8$ at $2^{-9}$. GQA-$\mu$P: $r\in\{4,8\}$ at $2^{-9}$, $r\in\{1,2\}$ at $2^{-8.5}$. Conclusion: GQA-$\mu$P "reduces but does not eliminate the residual $r$-dependence" [a6:121].
- **Weight decay transfer** (Fig. `fig:voronoi_wd`, `fig:voronoi_tau`; App. `app:wd_exp`) [s3:45-56, s3:120-128, a6:70-96]: random sweeps over (LR, weight decay) at constant initial standard deviation, grid sampled uniformly in log-log space, 250 points per implementation and model size, 1 trial per point, 3 TPP. Models (Table `tab:wd_exp` [a6:74-87]): jwd-small (width 384, depth 4, 6 heads, KV heads 6, 48.82M params, 26.38M non-embedding, 966 iterations, batch 81920 tokens), jwd-medium (768, 6, 12 heads, 125.96M / 81.07M, 1649 iterations, 147456 tokens), jwd-large (1024, 10, 16 heads, 237.17M / 177.31M, 2497 iterations, 212992 tokens); head size 64, KV reps 1. Hidden dimension, depth, batch size and iterations are all scaled [s3:52]. Rows: SP, vanilla Adam-$\mu$P, ours. Claims: under SP neither LR nor WD transfers; vanilla $\mu$P and the proposed scaling "preserve their qualitative properties" across sizes [s3:122-123]; both $\lambda$ and $\tau_\text{epoch}$ transfer, $\tau_\text{epoch}$ "slightly better" [s3:148-152].
  - Table `tab:voronoi_batch` (variance of optimal values across sizes, Fig. `fig:voronoi_wd`) [a6:124-139]:

| Implementation | Var. LR | Var. WD | Var. Loss |
|---|---|---|---|
| SP | $1.34$ | $3.83\times10^{-1}$ | $4.87\times10^{-1}$ |
| $\mu$P | $4.75\times10^{-2}$ | $1.38$ | $4.87\times10^{-1}$ |
| $\mu$P + WD | $5.54\times10^{-3}$ | $7.51\times10^{-1}$ | $4.77\times10^{-1}$ |

  - Table `tab:voronoi_tau` (same experiment, $\tau_\text{epoch}$) [s3:130-144]:

| Implementation | Var. LR | Var. $\tau_\text{epoch}$ | Var. Loss |
|---|---|---|---|
| SP | $1.34$ | $2.78$ | $4.87\times10^{-1}$ |
| $\mu$P | $4.75\times10^{-2}$ | $1.49$ | $4.87\times10^{-1}$ |
| $\mu$P + WD | $5.54\times10^{-3}$ | $6.56\times10^{-1}$ | $4.77\times10^{-1}$ |

  - The row labelled "$\mu$P + WD" is the paper's proposed implementation ("our implementations") [a6:141, s3:127]. The caption of the Table `tab:voronoi_tau` says "comparing our implementations" [s3:132].
- **Conclusions** [s6:1]: with the standard $\mu$P implementation weight decay can "nearly" transfer; with theirs "much closer" to true transfer for both LR and WD; GQA-$\mu$P "reduces the variance in optimal learning rate".

## 8. Reference code pointers

None in the source. No repository or code is named; no pseudocode. The only code reference is to "the AdamW implementation in PyTorch" [s2:133, s2:176] and the PyTorch default Adam settings in the coordinate checks [a6:45].

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. **VERIFIED: "Init. Var." row holds standard deviations.** Table 1 row label is "Init. Var." [s2:140] with entries $1/\sqrt n$ for hidden-type layers [s2:143-145], while the text defines $\sigma=\sigma_0/\sqrt n$ [s2:261] for the quantity $\sigma$ appearing in $\|\bm W_0^\oplus\|_E=\Theta(\sigma n^{1/2})$ [s2:229], where $\sigma^2$ is the variance of the entries ($r\cdot\frac nr\cdot n\cdot\sigma^2$ under the root [s2:229]). So $\sigma$ is the standard deviation and the variance is $\propto1/n$. Lemma 2's proof calls $\sigma$ "the variance" [a1:106], also inconsistent. Experiments use "initial standard deviation of $0.02$" [a6:45].
2. **VERIFIED (inside the paper): concatenation shapes in Lemma 1 contradict Section 3.2.** Main text: $\bm W_{p,K}\in\mathbb R^{\frac nr\times n}$, concatenated along the first dimension [s2:210-214]. Lemma 1: $A\in\mathbb R^{n\times\frac nr}$ and the proof concatenates horizontally, $A^*=[A\,\cdots\,A]$ [a1:44, a1:53]. The result $\sqrt r$ is unaffected (singular values of $[A\cdots A]$ and of the stacked matrix agree up to transposition), but the printed statement does not match the object it is applied to.
3. **VERIFIED: summation index typos.** $\Delta\bm W_t^\ell$ inside $\sum_{k=1}^t$ should be $\Delta\bm W_k^\ell$ [s2:70]; in the expected-norm display the denominator sums over $k$ but its summand uses $x_j$ [s2:223].
4. **AMBIGUITY: the K/V LR derivation mixes two norms.** Init is set from the expected operator norm of $\bm W^\oplus$, giving $\sigma=n^{-1/2}$ independent of $r$ [s2:229-232]. The update target is $\|\Delta\bm W_t\|=\Theta(\|\bm W_0\|)$ with $\|\bm W_0\|$ the spectral norm of the constituent matrix $\Theta((1+\sqrt r)/\sqrt r)$ [s2:233-235, s2:254-258]. Had the update also been set by the expected operator norm of $\bm W^\oplus$ (target $\Theta(1)$ as for dense layers) the $r$-dependence would not appear. The factor $(1+\sqrt r)/2$ is exactly the Bai-Yin aspect-ratio factor $\sqrt n+\sqrt{n/r}$ relative to $2\sqrt n$. The paper does not justify why the update uses a different norm from the init. Also the left side $\Theta(\eta n/\sqrt r)$ [s2:257] is not derived on the page: for an $(n/r)\times n$ matrix with $\Theta(1)$ entries the spectral norm is $\Theta(\sqrt n)$-to-$\Theta(n/\sqrt r)$ depending on whether it is random (Bai-Yin: $\sqrt n+\sqrt{n/r}$) or rank-one-like (Frobenius-scale $\sqrt{n/r\cdot n}=n/\sqrt r$). The input-layer line of Appendix A.1 uses the Bai-Yin (random) form ($\eta^0\sqrt n$) [a1:22], the hidden line uses the low-rank form ($\eta n$) [a1:26]. Both forms appear in the paper without remark.
5. **DIFFERING ASSUMPTION: appendix LR for the output layer vs Table 1.** Appendix gives multiplier-free $\eta^{L+1}=\Theta(n^{-1})$ [a1:31]; Table 1 gives Unemb. LR $=1$ with multiplier $1/n$ [s2:149, s2:156]. These can be consistent as a gauge change (effective update $\frac1n\cdot\eta\cdot\sqrt n$) for Adam when $\varepsilon$ is treated consistently, but the paper does not say so. Likewise the Weight Decay row (Unemb. $=1$ [s2:163]) differs from the text's "hidden and output layers $\lambda=\Theta(n)$" [s2:188]: the text's rule follows from $\eta=\Theta(1/n)$ for output layers, whereas the table's Unemb. LR is $1$, so $\lambda\eta=\Theta(1)$ gives $\lambda=1$. The table and text therefore agree only if read in different gauges (my reading, not stated in the paper).
6. **VERIFIED: depth-induction step is not valid as written.** [s2:341-346] sums $\Theta(1+\ell\beta+\beta+\ell\beta^2)$ and says $\ell\beta^2$ is dominated by the linear terms because $\beta^2<\beta$. Dropping $\ell\beta^2$ at each of $L$ induction steps compounds a constant per step; the exact recursion $\|\overline G^{\ell+1}\|\le(1+\beta)\|\overline G^\ell\|$ gives $(1+\beta)^L\approx e^{L\beta}$, not $1+L\beta$ (they agree up to a constant only when $\beta=O(1/L)$, the conclusion being assumed in the bound). The conclusion $\beta=O(1/L)$ is still what the recursion needs for a depth-independent bound, but the claimed $\Theta(1+L\beta)$ for all $\beta<1$ is not what the recursion gives (for constant $\beta$ it gives exponential growth). Numbers: for $\beta=1/L$, $(1+1/L)^L=2.44$ to $2.71$ against $1+L\beta=2$, so within a constant; for $\beta=\tfrac12$ and $L=16$, $(1+\beta)^{16}=657$ against $1+L\beta=9$. (Confirmed invalid step; the conclusion $\beta=\Theta(1/L)$ survives. Audit gqa-9a-6, arXiv 2605.15290v1.)
7. **DIFFERING ASSUMPTION: the depth derivation excludes $\alpha<1$ by its own bound.** It concludes $\beta=\Theta(L^{-1})$ [s2:352] and that $\alpha>1$ degenerates [s2:355]. Its bound $\Theta(1+L\beta)$ [s2:349] also diverges for $\beta=L^{-\alpha}$, $\alpha<1$, so the argument singles out $\alpha=1$, whereas CompleteP's family is $\alpha\in[\tfrac12,1]$ (see `docs/papers/completep.md`, scope section, anchored at main.tex:98). The cause is the worst-case norm recursion with coherent accumulation. The paper says it arrives at "the exact same bound as Dey et al. 2025" [s2:355] without mentioning the $\alpha<1$ members of that family.
8. **DIFFERING CONVENTION: terminology for weight decay.** The paper calls $\Delta\bm W_t=-\lambda\eta\bm W_t-\eta\hat{\bm r}_t$ (Eq. `eq:adamw_update`) "coupled", the "type of weight decay included in PyTorch", and $\Delta\bm W_t=-\lambda\bm W_t-\eta\hat{\bm r}_t$ "decoupled" [s2:176]. In Loshchilov-Hutter terminology both terms are decoupled from the gradient (not passed through Adam's normalization); the distinction here is only whether $\lambda$ is multiplied by $\eta$.
9. **AMBIGUITY: batch-size formula does not reproduce the tabulated batch sizes.** Eq. `eq:batch_tokens` $B=0.000733\sqrt{n_\text{tokens}}$ [a6:9] with $n_\text{tokens}=806.2\times10^6$ gives $B\approx20.8$ (sequences of 8192) while Table `tab:gqa_exp` lists 32 sequences [a6:60]; for jwd-small ($79.14\times10^6$ tokens) the formula gives $\approx6.5$ while the table lists 10 [a6:82]; jwd-large ($531.93\times10^6$) gives $\approx16.9$ vs 26 [a6:84]. Computed formula/table ratios: $0.650$, $0.653$, $0.656$, $0.660$ (kvr1/2/3/12) and $0.652$, $0.635$, $0.650$ (jwd small/medium/large), so the table is about $1.5\times$ the formula uniformly. Iterations equal tokens divided by batch tokens exactly. The unit of $B$ in the formula is not stated.
10. **AMBIGUITY: identical "Var. Loss" for SP and $\mu$P.** $4.87\times10^{-1}$ in both rows of both variance tables [s3:139-140, a6:134-135]; plausible but looks like a copy; the SP row also has a lower Var. WD ($3.83\times10^{-1}$) than both $\mu$P rows in `tab:voronoi_batch` [a6:134-136], which the text does not mention (the text compares only $\mu$P rows [s3:127]).
11. **Claim/table mismatch (VERIFIED by reading Table 1):** abstract and conclusion say the framework yields "Complete-P depth and weight-decay scalings" [abs:4, s6:1], but Table 1 contains no depth row, no residual multiplier, and its weight decay row is stated only for coupled AdamW. The depth rule is only the derivation in Section 3.3.
13. **VERIFIED: impossible repetition value.** The text lists $r\in\{1,2,3,4,5,6,12\}$ [s2:267], but $r=5$ cannot occur with 12 heads; the experiments use $r\in\{12,6,4,3,2,1\}$ [a6:60-65] plus $\{1,2,4,8\}$ at 20 TPP [a6:116].
12. **Minor:** `\bm{R}` is used where `\R` is meant (`\bm{R}^{n \times \frac{n}{r}}` [a1:44], `\bm{R}^{n\times n}` for $\bm W_V$ [s2:207]); the section label `eq:detailed_math` is attached to a `\section` [a1:2].

### 9b. Discrepancies with our files

Compared `docs/research/gqa_mup.md` (note) and `tests/references.py` (the `GQA_MUP` entry).

- Table 1 transcription in the note [docs/research/gqa_mup.md:20-26] agrees with the paper cell by cell (rows Init, Multiplier, LR, Weight decay; blue cells $(1+\sqrt r)/(2n)$ and $2n/(1+\sqrt r)$) and also flags the "Init. Var." labelling [docs/research/gqa_mup.md:26] (matches 9a-1).
- Note [docs/research/gqa_mup.md:45-46] says the multiplier-free output rule is $\eta=\Theta(1/n)$ and that Table 1's $1/n$ multiplier with LR $\Theta(1)$ is "the same thing in another gauge". The paper does not say this; it is the note's reading (see 9a-5). Not a mismatch with the paper's numbers.
- Note [docs/research/gqa_mup.md:55] states "‖ΔW_t‖ = η‖r̂_t‖ = Θ(η n/√r) (sign-like (n/r)×n matrix, ‖·‖ ≈ √(n/r · n))". The paper prints the value $\Theta(\eta n/\sqrt r)$ [s2:257] but gives no justification for it; the "sign-like low-rank" justification is the note's addition (the note says as much at [docs/research/gqa_mup.md:47-48, 113-115]).
- Note [docs/research/gqa_mup.md:37-39] describes the toy example as "ΔW = o(1) ... paired with Θ(1) change of an extra factor". The paper's example is $\|\Delta\bm W_t\|=\Theta(L^{-\alpha})$ with $\|\Delta x_t\|_2=\Theta(\sqrt n)$ giving $\|\Delta h_t\|=\Theta(\sqrt n(1+L^{-\alpha}))$ [s2:113-121]; the note's paraphrase is loose but not contradictory.
- Note [docs/research/gqa_mup.md:68-69] says the depth argument "cannot distinguish α = 1/2"; the paper's own text concludes $\beta=\Theta(L^{-1})$ and says nothing about $\alpha=\tfrac12$ (9a-7). Consistent.
- Note [docs/research/gqa_mup.md:123-124] cites Zheng et al. 2026, arXiv:2603.00541; the paper's bib entry for `zheng2026spectral` reads "arXiv preprint arXiv:2603.00541v2" with title "Spectral Condition for μP under Width-Depth Scaling" (neurips_2026.bib:409-414) [paper cites it at s5:13]. Agrees.
- `tests/references.py:289-304` (`KNOWN_DISAGREEMENTS[("GQA_MUP","kv_projection","growing_repetition")]`) quotes the paper as giving "K/V init 1/sqrt(n) and lr (1+sqrt r)/(2n)": matches Table 1 [s2:143-144, s2:158]. Its statement that GQA-$\mu$P's formula "would give n^-1/2 for both" init and lr in the regime where $r\sim n$ is the repo's reading; the paper's formula gives LR $\propto(1+\sqrt r)/(2n)$, which for $r\sim n$ is $\propto n^{-1/2}$ and init $n^{-1/2}$, so the reading agrees with Table 1 extended formally to $r\propto n$. The paper itself says the $r\to n$ limit is "not a realistic scenario" [s2:269].
- `docs/research/mup_tp4.md:141-142` says "GQA-μP shows RMS-of-activation coordinate checks can pass while spectral conditions fail": matches [s3:90-95].
