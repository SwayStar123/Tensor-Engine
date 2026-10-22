# $\mu$-Parameterization for Mixture of Experts
arXiv 2508.09752v2 · Jan Małaśnicki, Kamil Ciebiera (equal contribution), Mateusz Boruń, Maciej Pióro, Jan Ludziejewski, Maciej Stefaniak, Michał Krutul, Sebastian Jaszczur, Marek Cygan, Kamil Adamczewski, Jakub Krajewski [L:75-98] · source: references/papers/mup_moe/iclr2026_conference.tex (single file; the only `toplevel` entry in 00README.json; `math_commands.tex` is `\input` and only defines notation)

Anchor convention: `[L:N]` = `[tex: iclr2026_conference.tex:N]`, relative to `references/papers/mup_moe/`. TeX lines starting with `%` are commented out and are not part of the paper; they are not transcribed (this includes an earlier version of Table 1 with different red/green cells [L:173-190], the earlier derivation intuition [L:254-279], the "Conclusions"/limitations draft [L:460-465] and a Polish-language comment [L:456]). Paper labels are given as `label`. Table numbers are by order of appearance (tab:simple_parameterization = Table 1, tab:tp5_parameterization = Table 2). Figures are PDFs; their content is not available in the TeX.

## 1. Scope and setting

- Architecture: decoder-only Transformer whose FFN is replaced by a Switch-style MoE layer [L:220, L:628]: a router matrix and a fixed number of two-layer ReLU MLP experts, softmax gating followed by top-$k$ [L:238-243, L:163].
- Optimizer: Adam (AdamW in the experiments) [L:628]. Learning rates in the tables are "LR (Adam)". No SGD table; the lemma proof mentions "$\mu$-SGD/Adam" [L:619].
- Scaling axis with a derivation: model width $n$ only, "with the number of experts and top-$k$ kept fixed"; expert hidden dimension grows proportionally with width [L:220]. Number of experts and granularity are studied empirically only; no rules for them [L:429-431]. Depth, batch size and duration are not parameterized. All layers outside MoE blocks "are assumed to follow the TP5 parameterization" [L:252].
- Proved vs empirical: a heuristic derivation in the style of Tensor Programs V (TP5) plus one lemma (expert-gradient covariance, with a proof sketch) [L:315-408, L:510-625]. Experiments check LR transfer across widths and also across number of experts and granularity.
- The paper presents two parameterizations: the theoretically derived "$\mu$P for MoE" and an empirical "simpleP" that applies dense $\mu$P to each expert and leaves the router unmodified; "simpleP is not a $\mu$-Parameterization, as it lacks theoretical guarantees for feature learning" [L:417].

## 2. Notation and definitions

Macros: `\R` = $\mathbb R$ (math_commands.tex:480); `\citep`, `\citet` are bibliography commands. No other macro affects the math.

- $n$: model width, scaled to infinity [L:236]. $d_\text{input}$: dimensionality of the weight input (fan-in) [L:208].
- Router $R_0\in\mathbb R^{n_\text{experts}\times n}$; expert MLP weights $E_1\in\mathbb R^{n_\text{experts}\times4n\times n}$, $E_2\in\mathbb R^{n_\text{experts}\times n\times4n}$ [L:227-232].
- MoE layer forward [L:239-243]:
$$\mathrm{MoE}(x)=E(x)^TR(x),\qquad E(x)=E_2\,\mathrm{ReLU}(E_1x),\qquad R(x)=\text{top-}k(\mathrm{softmax}(R_0x)).$$
- $\Theta(n^a)$ notation (from TP5) [L:245-249]: $v\in\mathbb R^n$ is $\Theta(n^a)$ if $\|v\|^2/n=\Theta(n^{2a})$, "a typical entry of $v$ has magnitude $\Theta(n^a)$"; analogous for $O$ and $\Omega$, extended to matrices.
- Weight types from TP5 (sufficient conditions) [L:283-288]:
  - *Input weight*: maps fixed-size $\to$ unbounded; initialized as $\Theta(1)$; gradient updates of size $\Theta(1)$.
  - *Hidden weight*: unbounded $\to$ unbounded; initialized as $\Theta(1)$; gradient updates $\Theta(1/n)$.
  - *Output weight*: unbounded $\to$ fixed-size; initialized as $\Theta(1)$; gradient updates $\Theta(1)$.
- **Desiderata** [L:292-305] ("Following TP5, a $\mu$-parameterized model must satisfy"):
  1. At initialization, all hidden representations $h(x)$ should scale as $\Theta(1)$.
  2. The model output logits $f(x)$ should be $O(1)$ at initialization.
  3. After one optimization step, the changes to hidden representations $\Delta h(x)$ and output logits $\Delta f(x)$ should be $\Theta(1)$.

  "These conditions guarantee stable layer weights and outputs across model widths, ensuring feature learning."
- **Granularity** $G$ [L:165]: in fine-grained MoE, "the hidden size of each expert is reduced by a factor of $G$, while the number of experts and the router's top-$k$ value are both multiplied by $G$."
- $\mu$P vs simpleP vs SP: SP "initializes weights with the usual variance scaling (variance $\propto1/d_\text{in}$ for many layers)" with width-independent LRs [L:167].

## 3. Assumptions

- Fixed number of experts and fixed top-$k$ as width grows; "constant router output dimensions" [L:220, L:431]. The paper says its theory assumes this and that granularity or expert-count changes "lie outside the assumptions of our theory" [L:431].
- Experts have hidden dimension $4n$ (proportional to width) [L:230-231, L:220].
- All non-MoE layers follow the TP5 parameterization [L:252].
- Other modules satisfy the desiderata, so gradients with respect to hidden-layer outputs are $\Theta(1/n)$ [L:365].
- "$\nabla\mathrm{MoE}(x)=\Theta(1/n)$" for MoE as a consequence [L:365-368]; "the summation is over a finite number of experts, so it does not change the asymptotic scaling" [L:378]; "The Softmax and top-k over constant k do not change the size of the gradient" [L:404].
- Correlation of $E(x)$ and $\nabla\mathrm{MoE}(x)$ so that $v^Tu$ has expected size $\Theta(v)\Theta(u)\,\text{corr}(v,u)\,n$ by the Law of Large Numbers [L:401]; proved as Lemma `lem:eg-cov` (appendix).
- Lemma hypotheses (see Section 5): $n\to\infty$, $n_\text{experts}=O(1)$, top-$k=O(1)$, inductive hypothesis (H$_\ell$) $\frac1n\sum_j(\delta_j^{(\ell)})^2=\Theta(n^{-2})$ [L:512-533].
- Weights initialized as a normal distribution, as Tensor Programs assumes [L:628].

## 4. Rules / parameterization tables

### 4.1 Table 1 `tab:simple_parameterization` [L:192-211]

Caption [L:208]: "The table presents parameterizations of dense and MoE Transformers, showing parameter scaling in big-$\Theta$ notation, $d_\text{input}$ is the dimensionality of the weight input. Dense transformer $\mu$P is indicated in blue. MoE parameterizations build on dense $\mu$P. simpleP MoE is heuristics marked in red, while the full-fledged theoretically grounded $\mu$P MoE is shown in green." Gray entries are unchanged from SP (per the colour scheme of Table 2 [L:330]). Columns: Init. Var. | Multiplier | LR (Adam). An entry "a | b" is a cell with two values: gray/red first, green second (for the router row, gray first and green second).

| Component [L] | Init. Var. | Multiplier | LR (Adam) |
|---|---|---|---|
| Embedding [198] | $1.0$ (gray) | $1.0$ (gray) | $1.0$ (gray) |
| Unembedding [199] | $1.0$ (blue) | $1/d_\text{input}$ (blue) | $1.0$ (gray) |
| Attention (Q, K, V, O) [200] | $1/d_\text{input}$ (gray) | $1.0$ (gray) | $1/d_\text{input}$ (blue) |
| Feed-forward (dense) [201] | $1/d_\text{input}$ (gray) | $1.0$ (gray) | $1/d_\text{input}$ (blue) |
| Experts (MoE) [203] | $1/d_\text{input}$ (gray) | $1.0$ (gray) | simpleP: $1/d_\text{input}$ (red) $\mid$ $\mu$P: $1/d_\text{input}$ (green) |
| Router (MoE) [204] | simpleP: $1/d_\text{input}$ (gray) $\mid$ $\mu$P: $1.0$ (green) | simpleP: $1.0$ (gray) $\mid$ $\mu$P: $1/d_\text{input}$ (green) | $1.0$ (gray), same for simpleP and $\mu$P |

So the $\mu$P-for-MoE rule: experts are parameterized like hidden weights (init var $1/d_\text{input}$, multiplier 1, LR $1/d_\text{input}$); the router like the unembedding (init var $1.0$, multiplier $1/d_\text{input}$, LR $1.0$). simpleP: experts as dense FFN, router with the SP-like entries (init var $1/d_\text{input}$, multiplier 1, LR 1). The table has no rows for weight decay, $\epsilon$, biases, norm gains, residual multipliers, or attention-logit scaling.

### 4.2 Table 2 `tab:tp5_parameterization` [L:318-333]

Caption [L:330]: "Parameterization from TP5 used in our derivation. Changes introduced by $\mu$P are highlighted in blue; quantities unchanged from SP are shown in gray." The text says it "is analogous to the parameterization from Table 1, on which we performed our experiments (See Yang et al. 2022 Appendix B)" [L:316].

| Weight type [L] | Init. Var. | LR (Adam) |
|---|---|---|
| Input weight [324] | $1/d_\text{input}$ (gray) | $1.0$ (gray) |
| Output weight [325] | $1/d_\text{input}^2$ (blue) | $1/d_\text{input}$ (blue) |
| Hidden weight [326] | $1/d_\text{input}$ (gray) | $1/d_\text{input}$ (blue) |

### 4.3 Derived classification [L:335-408]

"$E_1,E_2$ should be parameterized as hidden weights, while $R_0$ should be treated as an output weight" [L:408]. Initialization: "If $E_1,E_2$ are initialized like hidden weights, and $R_0$ with the variance of an output weight (See Table 2), thus we obtain: $E(x)=\Theta(1)$, $R_0x=O(1)$, $R(x)=\Theta(1)$, $\mathrm{MoE}(x)=\Theta(1)$" [L:339-352]. "The term $R_0x$ is non-standard, but it does not affect the overall output scale, which remains $\Theta(1)$" [L:355].

### 4.4 Not given in the source

No rule for number of experts, top-$k$, granularity, or expert hidden-width ratio; no $\epsilon$, weight decay, depth, batch or duration factor; no router normalization or load-balancing rule beyond the auxiliary losses used in experiments (Section 7). Attention and other layers are "assumed to follow TP5" [L:252] without stating the rules.

## 5. Theorems, lemmas, propositions, corollaries

**Lemma `lem:eg-cov` (Expert-gradient covariance)** [L:510-552]. Let an $L$-block Switch-MoE be $\mu$P-parametrized with width $n\to\infty$, a fixed number of experts $n_\text{experts}=O(1)$, and fixed top-$k=O(1)$. For each block $\ell$ define (Eq. `eq:block-def`)
$$y^{(\ell)}=\sum_{e=1}^{n_\text{experts}}R_e^{(\ell)}(x^{(\ell)})\,E_e^{(\ell)}(x^{(\ell)}),\qquad\delta^{(\ell)}=\nabla_{y^{(\ell)}}L\in\mathbb R^n.$$
Assume the inductive hypothesis (H$_\ell$)
$$\frac1n\sum_{j=1}^n(\delta_j^{(\ell)})^2=\Theta(n^{-2})\ \Longrightarrow\ \delta_j^{(\ell)}=\Theta(n^{-1})\ \text{for typical }j.$$
Then for every block $\ell$ and any active expert $e$, at both $t=0$ (immediately after initialization) and $t=1$ (after one $\mu$-SGD/Adam step) (Eq. `eq:lemma-result`):
$$\operatorname{Cov}\!\big(E_{e,j}^{(\ell)},\delta_j^{(\ell)}\big)=\Theta(n^{-1}),\qquad\big\|\nabla_{r^{(\ell)}}L\big\|_2=\Theta(1).$$
The symbol $r^{(\ell)}$ is not defined in the appendix.

Proof idea [L:554-625]:
- Notation: $\mathbf e_e=E^{(2)}_{\ell,e}\mathrm{ReLU}(E^{(1)}_{\ell,e}x^{(\ell)})\in\mathbb R^n$, $R_e=R_e^{(\ell)}(x^{(\ell)})$, $\delta=\delta^{(\ell)}$, $J^{(\ell)}=\partial y^{(\ell)}/\partial x^{(\ell)}$; $\delta^{(\ell-1)}=(J^{(\ell)})^\top\delta$ and "$J_{ij}^{(\ell)}\sim\mathcal N(0,1/n)$ under $\mu$P" [L:556-573].
- Step 1 (Stein's lemma; $t=0,1$) [L:576-597]: $Z=\mathbf e_{e,j}\sim\mathcal N(0,\sigma^2)$, $c=\sum_{e'\ne e}R_{e'}\mathbf e_{e',j}$, $g(z)=[L'(y^{(\ell)})]_j$, $y_j^{(\ell)}=R_ez+c$. Then $g'(z)=R_e[L''(y^{(\ell)})]_j$ and "by (H$_\ell$), $[L''(y^{(\ell)})]_j=\Theta(n^{-1})$", so $\operatorname{Cov}(Z,g(Z))=\sigma^2\mathbb E[g'(Z)]=\sigma^2R_e\mathbb E[L''(y^{(\ell)})]_j=\Theta(1)\Theta(1)\Theta(n^{-1})=\Theta(n^{-1})$. Remark [L:599]: the Hessian entries of block $\ell+1$ scale like $\Theta(n^{-1})$; passing back through a $\mu$P-linear layer multiplies each term by another $1/n$ but sums over $n$ terms, so the net scale stays $\Theta(n^{-1})$.
- Step 2 (router gradient norm) [L:603-615]: $\mathbb E[\mathbf e_e^\top\delta]=\sum_j\operatorname{Cov}(\mathbf e_{e,j},\delta_j)=n\cdot\Theta(n^{-1})=\Theta(1)$; "Since $\operatorname{Var}(\mathbf e_e^\top\delta)=O(n^{-1})$, Chebyshev's inequality gives $\mathbf e_e^\top\delta=\Theta(1)$ with high probability."
- Step 3 (one step) [L:618-619]: "Under $\mu$-SGD/Adam with LR $\eta/n$ on experts and $\eta$ on router, the factors in Eq. `eq:stein` and Eq. `eq:router-norm` change by at most a $(1+O(n^{-1}))$ factor."
- Step 4 (depth induction) [L:622-624]: via $\delta^{(\ell-1)}=(J^{(\ell)})^\top\delta^{(\ell)}$ and $J_{ij}\sim\mathcal N(0,1/n)$, $\frac1n\sum_j(\delta_j^{(\ell-1)})^2=\Theta(n^{-2})$, establishing (H$_{\ell-1}$); "The base case $\ell=L$ is given by Tensor-Programs V."

The lemma is invoked in the main text for the factor $n$ in $\nabla R(x)=\Theta(1)$ [L:401].

## 6. Derivation logic / heuristics

In the paper's order.

1. **Classify the MoE weights by TP5 type** [L:283-290]: expert weights map unbounded to unbounded, so "candidate" hidden weights; router weight maps unbounded to fixed-size ($n_\text{experts}$), so candidate output weight; verified by checking init and gradient scales [L:290].
2. **Initialization** [L:335-355]: initialize $E_1,E_2$ like hidden weights and $R_0$ with the variance of an output weight (Table 2: $1/d_\text{input}^2$). Result $E(x)=\Theta(1)$, $R_0x=O(1)$, $R(x)=\Theta(1)$, $\mathrm{MoE}(x)=\Theta(1)$.
3. **Optimizer step** [L:357-408]: assuming other modules satisfy the desiderata, gradients w.r.t. hidden-layer outputs are $\Theta(1/n)$, so $\nabla\mathrm{MoE}(x)=\Theta(1/n)$.
   - $\nabla E(x)=R(x)\nabla\mathrm{MoE}(x)^T=\Theta(1)\cdot\Theta(1/n)=\Theta(1/n)$ (Eq. 1) [L:371-376]; "Since $R(x)$ and $\mathrm{MoE}(x)$ are 1-dimensional vectors, each entry of $\nabla E(x)$ is simply the product of the corresponding entry sizes" [L:380].
   - $\nabla R(x)=E(x)\nabla\mathrm{MoE}(x)=\Theta(1)\cdot\Theta(1/n)\cdot n=\Theta(1)$ (Eq. 2) [L:386-391]; the factor $n$ comes from $E(x)$ and $\nabla\mathrm{MoE}(x)$ being correlated (LLN), proved in the appendix lemma [L:401].
   - $\nabla E_1x$ and $\nabla E_2\mathrm{ReLU}(E_1x)$ are $\Theta(1/n)$ "since they mimic standard MLP layers" [L:403]. Since $R_0x$ is $O(1)$ the gradient over $R_0$ is $\Theta(1)$ [L:405].
   - Conclusion [L:406-408]: $E_1,E_2,R_0$ receive the same gradient sizes as hidden weights and an output weight, respectively, so they behave as their TP5 weight types.
4. **simpleP** [L:416-417]: apply dense $\mu$P to each expert directly, leave the router unmodified. Included as an empirical alternative; no theory.
5. **Scaling other MoE dimensions** [L:426-431] (empirical, no derivation). Number of experts: "models with more experts achieve lower final loss, while the optimal learning rate shifts slightly downward"; the shift is small and "comparable to that observed under width scaling"; "At the scale of our experiments, however, verifying a dedicated parameterization for expert scaling is infeasible, as the results under SP remain within the margin of error" [L:429]. Granularity: "breaks learning rate transfer", attributed to scaling top-$k$ or the reduced hidden dimension of each expert, both of which "alter router output dimensions", outside the theory's assumptions [L:431].

## 7. Empirical claims

Setup (App. "Experimental setup") [L:627-634]:
- Decoder-only Transformers on C4, GPT-2 tokenizer, AdamW, cosine decay with linear warmup over the first 1% of steps, normal init, mixed precision with attention in high precision, ReLU MLPs, Switch Transformers. Standard MoE: 8 experts, 1 activated per token. Attention head dimension 64. Router auxiliary losses: z-loss weight $0.001$ and load balancing weight $0.01$ [L:628].
- Fig. `fig:lr_plot_moe` models: 5.2B tokens, 16 layers. Dense models for Fig. `fig:mup_dense`: 24 layers, 16B tokens. Fig. `fig:other_moe_aspects`: 12 blocks, 2.5B tokens. Fig. `fig:lr_plot_moe_small`: 8 layers, 1B tokens. Width sweeps use a base width of 128; at width 128 all parameterizations coincide, so those runs are reused across panels [L:630]. Expert-count and granularity ablations: simpleP at base width 256 and model width 768 [L:634]. The paper notes that token counts and layer counts differ across figures "from experiments conducted at different times under changing compute budgets" [L:632]. Absolute width values of the sweeps, the LR grids, the optimal LR values, and the number of seeds are not stated in the TeX.

Claims:
- **Fig. `fig:lr_plot_moe`** [L:307-313]: LR transfer in MoE. Left: SP; middle: simpleP; right: $\mu$P for MoE (router and experts). "Under SP, the optimal learning rate depends strongly on width, while both reparameterizations achieve transfer across widths." Fig. `fig:lr_plot_moe_small` (smaller models, appendix) [L:642-650]: same conclusion.
- Text on widths [L:420-421]: "For both $\mu$P and simpleP, the optimal learning rate shifts slightly upward as width increases", similar to TP5 and the paper's dense runs (Fig. `fig:mup_dense`); hypothesis: instabilities in architectures with large depth-to-width ratios; "Overall, these results support the transferability of learning rates under both $\mu$P and simpleP."
- **Fig. `fig:mup_dense`** [L:496-503]: dense models, "SP on the left has a different optimal learning rate for each model width, while $\mu$P has a mostly stable optimum (with slight upward shift, same as TP5 and MoE sweeps)".
- **Fig. `fig:other_moe_aspects`** [L:434-453]: (a) varying number of experts: "Given our $\mu$P for MoE, the optimal learning rate is preserved across a varied number of experts"; (b) varying granularity: "Learning rate is not preserved across different granularities."
- **Computational savings** [L:424]: a width-2048 run needs roughly $4\times10^{18}$ FLOPs; tuning on a width-128 model needs $1.5\times10^{16}$ FLOPs, "over 250 times cheaper".
- Conclusions [L:469-471]: $\mu$P for MoE (experts hidden, router output) preserves feature learning across widths and the optimal LR "transfers reliably"; simpleP also enables LR transfer "in the scope of our experiments"; more experts improves loss with a minor LR shift; granularity breaks transfer.
- Tuned base hyperparameters: none stated.

## 8. Reference code pointers

None in the source (no repository, URL or pseudocode). The only external reference for the parameterization table form is TP5 Appendix B [L:316]. A Colab link appears only in a TeX comment [L:500].

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. **VERIFIED: expert-count figure is attributed to $\mu$P in the caption but run under simpleP according to the appendix.** Caption [L:450]: "Given our $\mu$P for MoE, the optimal learning rate is preserved across a varied number of experts"; appendix [L:634]: "The expert-count and granularity ablations are run under simpleP at base width 256 and model width 768". The next sentence says that because width is fixed within each sweep, the parameterization "only induces a global shift in the learning-rate scale" and "the same conclusions would hold under SP or $\mu$P" [L:634]. So the caption's attribution to $\mu$P and the appendix's simpleP do not agree, and a fixed-width sweep cannot test the $\mu$P-versus-simpleP distinction.
2. **VERIFIED: undefined symbol.** The lemma's second conclusion uses $\nabla_{r^{(\ell)}}L$ [L:548] but $r^{(\ell)}$ is never defined (the block definition uses $R_e^{(\ell)}$ [L:517]; $\mathbf e_e^\top\delta=\partial L/\partial R_e$ is what Step 2 computes).
3. **SUSPECTED: Step 1 derives the size of $[L'']_j$ from (H$_\ell$), which is a statement about the first derivative.** (H$_\ell$) says $\delta_j=[\nabla_yL]_j=\Theta(n^{-1})$ [L:526-530]; Step 1 states "by (H$_\ell$), $[L''(y)]_j=\Theta(n^{-1})$" [L:587]. A second-derivative scale does not follow from a first-derivative scale without a further argument (the Remark at [L:599] sketches one by induction on block Hessians but does not prove it). In addition Stein's lemma needs $Z=\mathbf e_{e,j}$ Gaussian and the proof treats $J_{ij}\sim\mathcal N(0,1/n)$ as given [L:573]; neither is established.
4. **SUSPECTED: Step 3 contradicts desideratum 3.** Step 3 says that after one step the quantities in Eqs. `eq:stein` and `eq:router-norm` "change by at most a $(1+O(n^{-1}))$ factor" [L:619], but desideratum 3 requires $\Delta h=\Theta(1)$ relative to $h=\Theta(1)$ [L:302], i.e. an $O(1)$ relative change of $E(x)$ after one step. The factors in Eq. `eq:stein` include $\sigma^2$, the variance of an expert output entry, which a maximal update changes by $\Theta(1)$, not $1+O(n^{-1})$. The conclusion that the orders ($\Theta(n^{-1})$, $\Theta(1)$) persist at $t=1$ may still hold, but the stated $(1+O(n^{-1}))$ factor is not consistent with a maximal update.
5. **SUSPECTED: Chebyshev step.** $\operatorname{Var}(\mathbf e_e^\top\delta)=O(n^{-1})$ [L:614] is what independence across $j$ gives ($n$ terms of variance $n^{-2}$); the correlation used for the mean is within one coordinate ($\mathbf e_{e,j}$ with $\delta_j$), so there is no internal tension. The variance bound is asserted, needs approximate independence across $j$ ($J_{ij}\sim\mathcal N(0,1/n)$ at L:573 is itself unproved), and no proof is given.
6. **Typographical.** "does not alter the stability of the under $muP$" [L:429] (garbled phrase, `$muP$` unescaped); the sentence "If we initialize $E_1,E_2$ as in a dense MLP, and set the router ... we obtain:" is followed by an empty line and then restated [L:336-340] (the first copy has no list).
7. **Observation (VERIFIED by reading the paper's own claims, not an error).** Both simpleP (router left unmodified: init var $1/d_\text{input}$, multiplier 1, LR 1) and $\mu$P (router as an output weight) are reported to transfer LR across widths [L:420-421, L:469]. The experiments therefore do not separate the router rule that the theory prescribes from the unmodified one; the paper acknowledges simpleP "also enables learning rate transfer in the scope of our experiments" [L:469] and says it is not a $\mu$P [L:417]. Which rule the theory implies is the router-as-output-weight rule (Section 4.3).
8. **Check, no error found:** "$4\times10^{18}/1.5\times10^{16}\approx267$" is consistent with "over 250 times cheaper" [L:424].

### 9b. Discrepancies with our files

Compared `docs/research/*.md` for this paper (grep for "Małaśnicki", "Malanicki", "malasnicki", "2508.09752", "mup_moe", "simpleP", "μP for MoE": the only hits are below) and `tests/references.py` (no entry for this paper).

- **No dedicated research note.** There is no `docs/research/` note for this paper. It is referenced only in passing: `docs/research/lr_large_scale.md:33` ("Width init per Malanicki et al. for MoE; everything else per Complete(d)P"). The surname is spelled "Malanicki" there; the paper's first author is "Jan Małaśnicki" [L:76]. That note does not say which rule "per Malanicki et al." means; the rule in this paper is the Table 1 $\mu$P column: expert init var $1/d_\text{input}$, LR $1/d_\text{input}$; router init var $1.0$, multiplier $1/d_\text{input}$, LR $1.0$ [L:203-204].
- **Router rule vs `docs/research/complete_mue.md`.** The Complete-muE note records the router readout as ordinary backbone $\mu$P with init std $\rho_d^{-1/2}$ and LR $\rho_d^{-1}$ (hidden-layer entries) [docs/research/complete_mue.md:29, 69, 144]. This paper's $\mu$P for MoE classifies the router as an *output weight*: init var $1.0$, multiplier $1/d_\text{input}$, LR $1.0$ (Table 1, [L:204], derived at [L:408]). Transcriber's arithmetic (not in either paper): the two rules give the same size of logit change per Adam step (effective weight LR $1/d_\text{input}$ in both) but different logits at initialization, about $d^{-1/2}$ for the output-weight rule (init std $1/d_\text{input}$ on the effective weight) against $\Theta(1)$ for the hidden-weight rule (init std $d^{-1/2}$). This is a disagreement between the two papers about the same layer; our note does not mention it. See also `docs/papers/complete_mue.md` 9a-3.
- **Scope vs `docs/research/complete_mue.md:148-150`.** That note says a large-scale LR paper "used Malanicki et al. MoE init and did not use an active-width/route-scale rule". Consistent with this paper: it has no route scale or active-width rule (the router output is $\text{top-}k(\text{softmax})$ with no scaling factor, $k$ fixed [L:242, L:220]).

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`mup_moe/iclr2026_conference.tex`:

```tex
\textbf{Component} & \textbf{Init. Var.} & \textbf{Multiplier} & \textbf{LR (Adam)} \\ % [L:196]
Router (MoE) & \textcolor{gray}{$1/d_\text{input}$} \textcolor{gray}{$|$} \textcolor{darkgreen}{$1.0$} & \textcolor{gray}{$1.0$} \textcolor{gray}{$|$} \textcolor{darkgreen}{$1/d_\text{input}$} & \textcolor{gray}{$1.0$} \\ % [L:204]
```
