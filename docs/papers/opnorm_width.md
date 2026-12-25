# On the Width Scaling of Neural Optimizers Under Matrix Operator Norms I: Row/Column Normalization and Hyperparameter Transfer
arXiv 2603.09952v1 · Ruihan Xu, Jiajin Li, Yiping Lu [t:301-318] · source: references/papers/opnorm_width/template.tex (single content file; `experiments/*.png` are the plots)

Anchor convention: `[t:N]` = `template.tex:N`, relative to `references/papers/opnorm_width/`. Commented-out (`%`, `comment`) text is not transcribed.

## 1. Scope and setting

- Optimizers as steepest descent under matrix operator norms; mean-normalised norms $(p,\mathrm{mean})\to(q,\mathrm{mean})$ give width-independent Lipschitz / smoothness bounds and width-aware step factors, called MOGA [t:353-355, t:2652-2668].
- Theory: scalar-output feedforward net, $\mathbf y_i=\sigma(\mathbf W_i\mathbf y_{i-1}+\mathbf b_i)$, $\mathbf W_1\in\mathbb R^{w\times d}$, $\mathbf W_i\in\mathbb R^{w\times w}$, $\mathbf W_K\in\mathbb R^{1\times w}$ [t:688-699]. Transformer treatment is by analogy [t:3011-3306].
- Scaling axis: width only. No rule for depth, batch, duration, init, weight decay or $\epsilon$.

## 2. Notation and definitions

- $\|\mathbf D\|_{\mathrm{in}\to\mathrm{out}}=\sup_{\|\mathbf x\|_{\mathrm{in}}=1}\|\mathbf D\mathbf x\|_{\mathrm{out}}$ [t:448-450].
- $\|\mathbf x\|_{(p,\mathrm{mean})}=(\frac1n\sum_i|x_i|^p)^{1/p}$; $p=1$ MAV, $p=2$ RMS, $p=\infty$ max [t:1100-1104].
- Steepest descent $\mathbf D^\star=\arg\min_{\|\mathbf D\|_{p\to q}\le1}\langle\nabla f,\mathbf D\rangle$ [t:789-790].
- $d_{\mathrm{in}},d_{\mathrm{out}}$: $\mathbf D\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$ [t:2640]. $q^\ast=q/(q-1)$ [t:898].
- $\mathrm{colnorm}_q(\mathbf G)_{:,c}=\mathrm{sign}(\mathbf G_{:,c})\odot|\mathbf G_{:,c}|^{q^\ast-1}/\|\mathbf G_{:,c}\|_{q^\ast}^{q^\ast-1}$ [t:895-896].
- $\mathrm{rownorm}_p(\mathbf G)_{r,:}=\mathrm{sign}(\mathbf G_{r,:})\odot|\mathbf G_{r,:}|^{p-1}/\|\mathbf G_{r,:}\|_p^{p-1}$ [t:904].
- Block norm (Eq. `eq:block_norm`): max of $\|\mathbf W_1\|_{1\to(q,\mathrm{mean})}$, $\max_{2\le i<K}\|\mathbf W_i\|_{(p,\mathrm{mean})\to(q,\mathrm{mean})}$, $\|\mathbf W_K\|_{(p,\mathrm{mean})\to\infty}$, $\max_i\|\mathbf b_i\|_\infty$ [t:1183-1188].

## 3. Assumptions

- $|\sigma'|\le L_\sigma$, $|\sigma''|\le M_\sigma$ [t:703-707]; $|\mathcal L'|\le L_J$, $|\mathcal L''|\le M_J$ [t:708-713].
- Theorems: $\|\mathbf x\|_2\le C$, parameters in $\Omega_C=\{\|\Theta\|_{\mathrm{block}}\le C\}$ [t:1174-1179, t:1866-1868].
- The bounded set is motivated by decoupled weight decay with unit-norm directions, $\sup_t\|\Theta^t\|=O(1/\lambda)$ [t:1260-1266].
- The Lipschitz proof also uses $\sigma(0)=0$ [t:1331] and $\|\mathbf x\|_1\lesssim C$ [t:1418].

## 4. Rules / parameterization tables

All factors multiply a schedule $\eta^t$ on a unit-norm direction (SGD on a normalised direction); derived from the norm identity, not fitted. Coupled/decoupled decay and $\epsilon$ do not enter.

### 4.1 Geometries and step factors

| geometry | update direction | width factor | anchor | status |
|---|---|---|---|---|
| general | $p\to q$ direction | unit ball rescales by $d_{\mathrm{out}}^{1/q}/d_{\mathrm{in}}^{1/p}$, from $\|\mathbf D\|_{(p,\mathrm{mean})\to(q,\mathrm{mean})}=\frac{d_{\mathrm{in}}^{1/p}}{d_{\mathrm{out}}^{1/q}}\|\mathbf D\|_{p\to q}$ | [t:2652] | derived |
| $(1,\mathrm{mean})\to\infty$ (Adam / SignSGD) | $\mathrm{sign}(\mathbf G)$ | $1/d_{\mathrm{in}}$ ("recovers $\mu$P") | [t:806, t:2899-2901] | derived; base fact cited |
| $(1,\mathrm{mean})\to(q,\mathrm{mean})$, $q\ge2$ (column) | $\mathrm{colnorm}_q$ | $d_{\mathrm{out}}^{1/q}/d_{\mathrm{in}}$ | [t:2661, t:2905-2907] | derived |
| $(p,\mathrm{mean})\to\infty$ (row) | $\mathrm{rownorm}_p$ | $d_{\mathrm{in}}^{-1/p}$ | [t:2665, t:2910-2911] | derived |
| $(2,\mathrm{mean})\to(2,\mathrm{mean})$ (Muon), table | $\mathbf U\mathbf V^\top$ [t:863-867] | $\sqrt{d_{\mathrm{in}}/d_{\mathrm{out}}}$ (inverted; 9a.1) | [t:2916, t:2948] | derived (claimed) |
| Muon, industrial | $\mathbf U\mathbf V^\top$ | $\eta_{\mathrm{Muon}}=\sqrt{\max\{d_{\mathrm{out}},d_{\mathrm{in}}\}}\,\eta_{\mathrm{AdamW}}$; with $\eta_{\mathrm{AdamW}}=\Theta(1/w)$, $\Theta(1/\sqrt w)$ | [t:2956-2965] | cited (Moonlight; TP) |

The two Muon rules are hypothesised to belong to different training regimes (near init vs late) [t:2969-2974].

### 4.2 Per layer role (Algorithm `alg:scaled_normalization`, FFN)

| branch | parameter | step | anchor |
|---|---|---|---|
| column, $q\ge2$ | every $\mathbf W_i$, $i=1..\ell$ | $-\eta^t(d^i_{\mathrm{out}})^{1/q}/d^i_{\mathrm{in}}\cdot\mathrm{colnorm}_q(\tilde{\mathbf M}^t)$ | [t:2734-2738] |
| row | every $\mathbf W_i$ | $-\eta^t(d^i_{\mathrm{in}})^{-1/p}\,\mathrm{rownorm}_p(\tilde{\mathbf M}^t)$ | [t:2754-2759] |
| both | biases | $-\eta^t\,\mathrm{sign}(\tilde{\mathbf M}^t_{\mathbf b})$, no width factor (column branch: or steepest descent under $(q,\mathrm{mean})$) | [t:2750-2751, t:2768] |

- Momentum: $\mathbf M^t=\beta_1\mathbf M^{t-1}+(1-\beta_1)\mathbf G$, $\tilde{\mathbf M}^t=\beta_2\mathbf M^{t-1}+(1-\beta_2)\mathbf G$, $\beta_1,\beta_2\in(0,1)$; no width rule for them [t:2726-2732]. No weight decay, $\epsilon$ or bias correction in the algorithm.
- Reading (ours) for $\mathbf W_1$ ($d_{\mathrm{in}}=d$ fixed), hidden ($w,w$), $\mathbf W_K$ ($w\to1$), exponent of $w$ in the step factor: column $1/q,\ 1/q-1,\ -1$; row $0,\ -1/p,\ -1/p$; Muon by [t:2652] $1/2,\ 0,\ -1/2$; by the table [t:2916] $-1/2,\ 0,\ +1/2$.

### 4.3 Transformer (section `section:adaptation`)

| parameter | rule | anchor | status |
|---|---|---|---|
| token / positional embedding ($d_{\mathrm{in}}$ = vocab / context, not scaling with $d_{\mathrm{model}}$) | SignSGD ($1\to\infty$), or $d_{\mathrm{out}}^{1/q}\,\mathrm{colnorm}_q$ ($1\to(q,\mathrm{mean})$); Adam-type entry updates $\mathcal O(1)$ | [t:3033-3045, t:3074-3085] | derived / cited ($\mu$P) |
| row-norm on embeddings | "performs poorly" | [t:3110-3113] | empirical |
| LayerNorm weight and bias, MLP bias | SignSGD, no width factor | [t:3126-3131] | derived |
| attention, MLP matrices | the geometric rule of 4.1-4.2 ("most weight matrices") | [t:3018-3022] | by analogy |
| MLP shapes | $\mathbf W_1$: $(d_{\mathrm{in}},d_{\mathrm{out}})=(d_{\mathrm{model}},d_{\mathrm{ffn}})$, $\mathbf W_2$ reversed, $d_{\mathrm{ffn}}=4d_{\mathrm{model}}$ | [t:3285-3288] | |
| unembedding | tied to embedding; "we do not scale down the learning rate" | [t:3302-3306] | cited ($\mu$P) |
| attention logits, row norm | $1/d_v$ (not $1/\sqrt{d_v}$) | [t:3212-3219, t:3263] | derived |
| attention logits, column norm | box $d_v^{-\max\{1,2/q\}}$; text $d_v^{-\max\{1,2/p\}}$ | [t:3227-3231, t:3264] | derived |
| attention logits, Adam / SignSGD | $1/d_v$, as $\mu$P | [t:3187-3194, t:3265] | cited |

No residual-branch, head-count, output-multiplier or init rule is stated.

### 4.4 Smoothness and admissible weight scale

| item | rule | anchor | status |
|---|---|---|---|
| smoothness constant | $\le L_{\mathrm{net}}\,w^{\max(0,\,2/q-1/p)}$; width-free whenever $q\ge2p$ | [t:1874, t:1885-1888] | proved (upper bound) |
| Muon | $\mathcal O(\sqrt w)$ | [t:3830-3831, t:3903] | $p=q=2$ of the bound |
| optimal step | $\eta=\|\nabla f\|_\ast/L$ | [t:1795-1800] | textbook descent step |
| weight scale in the unit ball | column $\mathcal O(w^{-(q-1)/q})$, row $\mathcal O(w^{-1/p})$, Muon $\mathcal O(1)$ | [t:3905-3908] | heuristic (9a.6) |

### 4.5 Fixed hyperparameters in experiments (tuned, none width-scaled by rule)

| item | value | anchor |
|---|---|---|
| lr transfer | MOGA row norm, $p\in\{1.5,2,3\}$, GPT-2 Small to XL, width 768 to 1600 (124M to 1.5B), 3B tokens, $1024\times512$ tokens/step | [t:3351-3360] |
| schedule | 10% linear warm-up, cosine to $\mathrm{lr\_max}/10$ | [t:3356-3358] |
| sweep | $\mathrm{lr\_max}\in\{1,2,4,10,20,40\}\times10^{-3}$ | [t:3361-3362] |
| GPT-2 AdamW / Muon | AdamW $\beta=(0.9,0.95)$, $\lambda=0.1$; Muon $\beta_1=0.95$, $\beta_2=0$, $\lambda=0.1$ | [t:3418] |
| LLaMA-130M AdamW / Muon | AdamW $(0.9,0.999)$, $\lambda=0$; Muon $(0.95,0)$, $\lambda=0$ | [t:3418] |
| MOGA $\beta_1,\beta_2,\lambda$ | not stated | [t:3418] |

## 5. Theorems, lemmas, propositions, corollaries

- Fact (Bernstein, Prop. 3): $\|\mathbf D\|_{1\to\infty}=\max_{ij}|D_{ij}|$; steepest direction $-\mathrm{sign}(\nabla f)$ [t:798-808].
- Proposition `rowcolnorm`: for $1\to q$ and $p\to\infty$, $p,q\ge1$, $\mathbf D^\star=\mathrm{colnorm}_q(\mathbf G)$ resp. $\mathrm{rownorm}_p(\mathbf G)$ [t:879-924]. Proof: decouple by column / row, Hölder.
- Fact (monotonicity): $\|\mathbf x\|_{(p,\mathrm{mean})}\le\|\mathbf x\|_{(q,\mathrm{mean})}$ for $p<q$ [t:1139-1147]. Proof: power mean.
- Theorem `width-lip`: under Assumptions 1-2, $1\le p\le q<\infty$, $\|\mathbf x\|_2\le C$: $f$ is $M_{\mathrm{net}}$-Lipschitz on $\Omega_C$ in the block norm, $M_{\mathrm{net}}$ depending on $C,K$ and the constants only, independent of all widths [t:1171-1229]. Proof: layerwise chain-rule induction.
- Theorem `Lsmooth`: same setting with $1\le p\le q\le\infty$: $\|\nabla f(\Theta)-\nabla f(\Theta')\|_{\mathrm{block},\star}\le L_{\mathrm{net}}w^{\max(0,2/q-1/p)}\|\Theta-\Theta'\|_{\mathrm{block}}$ [t:1864-1881]. Proof: bound the directional Hessian by the mean-norm Hadamard lemma.
- Fact `mogascaling`: the norm identity of 4.1 and the factors of the column / row updates [t:2639-2668]. Proof: substitute $\|\mathbf x\|_{(p,\mathrm{mean})}=n^{-1/p}\|\mathbf x\|_p$.
- Lemma `Mlip-set`: bounded directional derivatives on a convex ball imply Lipschitz [t:4030-4051]. Lemma `directional_hessian`: bounded directional Hessian implies $L$-smooth [t:4081-4102]. Both by the fundamental theorem of calculus.
- Lemma `stnorm`: $\|\mathbf x\|_{(p,\mathrm{mean})}\le n^{\max(0,1/q-1/p)}\|\mathbf x\|_{(q,\mathrm{mean})}$ [t:4151-4160].
- Lemma `montomeannorm`: $\|\mathbf x\odot\mathbf y\|_{(p,\mathrm{mean})}\le n^{\max(0,2/q-1/p)}\|\mathbf x\|_{(q,\mathrm{mean})}\|\mathbf y\|_{(q,\mathrm{mean})}$ [t:4200-4210]. Proof: Cauchy-Schwarz and `stnorm`.
- Lemma `mean-holder`: $|\langle\mathbf x,\mathbf y\rangle|\le n^{\max\{1,1/p+1/q\}}\|\mathbf x\|_{(p,\mathrm{mean})}\|\mathbf y\|_{(q,\mathrm{mean})}$ [t:4258-4269]. Proof: Hölder and `stnorm`.

## 6. Derivation logic / heuristics

1. Adam / RMSprop as smoothed sign descent ($\beta_2\to0$, $\epsilon\to0$), sign as the $1\to\infty$ direction, Muon as $2\to2$ [t:812-868].
2. Plain $p\to q$ norms do not compose across layers; mean norms do, since $\|\cdot\|_{\mathrm{in}}\le\|\cdot\|_{\mathrm{out}}$ [t:1098-1147].
3. $\eta$ is set by the smoothness constant, so choose geometries with width-free $L$ [t:1771-1800, t:1883-1890].
4. Relation to $\mu$P: MOGA "exactly recovers" $\mu$P for Adam but from optimisation geometry rather than feature learning [t:2828-2831]; the spectral condition is read as a width-free $(2,\mathrm{mean})\to(2,\mathrm{mean})$ update norm [t:2832-2848].
5. Claimed to go beyond it: $D_{i1}=d^{-1/3}$ has unit $(3,\mathrm{mean})\to\infty$ norm and RMS operator norm $d^{1/6}$, yet $p=3$ transfers empirically [t:2851-2865].
6. Choice among width-free geometries by approximation capacity: row norm shrinks the unit ball less than column norm [t:3858-3875].

## 7. Empirical claims

- LR transfer: optimal $\mathrm{lr\_max}$ of MOGA row norm nearly invariant from GPT-2 Small to XL for $p\in\{1.5,2,3\}$ [t:3351-3362, t:3390-3400]; plots only, no table.
- Standard budget: on LLaMA-130M comparable to Muon, both faster than AdamW; on GPT-2 Small between Muon and AdamW [t:3444-3449].
- Large budget ($\sim8\times$ Chinchilla): faster late; best overall on LLaMA-130M [t:3514-3517].

## 8. Reference code pointers

- https://github.com/ruihanxx/rownorm [t:3329]. No code in the TeX.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, Muon factor inverted.** By the paper's own identity [t:2652] at $p=q=2$, $\|c\,\mathbf U\mathbf V^\top\|_{(2,\mathrm{mean})\to(2,\mathrm{mean})}=c\sqrt{d_{\mathrm{in}}/d_{\mathrm{out}}}=1$ gives $c=\sqrt{d_{\mathrm{out}}/d_{\mathrm{in}}}$, not the $\sqrt{d_{\mathrm{in}}/d_{\mathrm{out}}}$ of [t:2916, t:2948]. Likewise a spectral norm $\sqrt{d_{\mathrm{in}}/d_{\mathrm{out}}}$ [t:2833] is not the stated width-free RMS operator norm [t:2836-2837], which needs $\|\mathbf D\|_2=\Theta(\sqrt{d_{\mathrm{out}}/d_{\mathrm{in}}})$. Square layers are unaffected.
2. **VERIFIED, reversed inequality** [t:2841-2843]: $\|\cdot\|_{(1,\mathrm{mean})\to\infty}\le\|\cdot\|_{\mathrm{RMS}\to\mathrm{RMS}}$ fails for $\mathbf D=\mathbf e_1\mathbf e_1^\top\in\mathbb R^{d\times d}$ (left $d$, right $1$). The reverse holds ($\|\mathbf D\|_2\le\sqrt{d_{\mathrm{in}}d_{\mathrm{out}}}\max|D_{ij}|$) and is what the conclusion [t:2845-2848] needs.
3. **VERIFIED, Theorem 1 hypothesis.** $\|\mathbf x\|_2\le C$ does not give $\|\mathbf x\|_1\lesssim C$ [t:1418, used at t:1341]: $\mathbf x=(C/\sqrt d)\mathbf 1$ has $\|\mathbf x\|_1=C\sqrt d$, and an appendix bound on the same $\Delta\mathbf W_1\mathbf x$ factor carries $\sqrt d$ [t:2261]. $d$ is fixed when $w$ grows, so width independence survives. $\sigma(0)=0$ [t:1331] is not among the assumptions.
4. **VERIFIED, $q=\infty$ excluded** from Theorem 1 ($q<\infty$) [t:1174] although the row and Adam geometries are $q=\infty$; only Theorem 2 allows it [t:1864].
5. **VERIFIED (recomputation), the theorems' set excludes standard wide init for row / column geometries.** Hidden $W_{ij}=\pm w^{-1/2}$ ($\mu$P variance $1/w$): row ball norm $w^{1/p}\max_r\|W_{r,:}\|_{p^\ast}=w^{1/p}\,w^{-1/2}w^{1-1/p}=\sqrt w$; column $(1,\mathrm{mean})\to(q,\mathrm{mean})$ also $\sqrt w$. Bounded norm needs entries $O(1/w)$. Muon's ball does contain it (random signs, $\|W\|_2\approx2$; numpy, $w=64..4096$). So the width-free constants are not shown for a $\mu$P-initialised network; the paper states no init.
6. **VERIFIED (recomputation), "row is less restrictive than column"** [t:3858-3875, t:3905-3908] compares $\ell_{p^\ast}$ row norms with $\ell_q$ column norms; for dense weights both balls require the same entry scale $\Theta(1/w)$ (item 5). The stated exponents are entry scales only for one-nonzero rows / columns.
7. SUSPECTED, unembedding (declared as a special case [t:3021], but unsupported by the norms): Algorithm and Fact give the output layer $d_{\mathrm{in}}^{-1/p}$ / $d_{\mathrm{out}}^{1/q}/d_{\mathrm{in}}$ with $d_{\mathrm{in}}=w$ [t:2737, t:2758], Theorem 1 puts $\mathbf W_K$ in $(p,\mathrm{mean})\to\infty$ [t:1186]; the Transformer section does not scale its lr down [t:3302-3306] and states no output multiplier.
8. **VERIFIED, attention exponent symbol:** $d_v^{-\max\{1,2/p\}}$ [t:3231] vs $d_v^{-\max\{1,2/q\}}$ [t:3264]; `mean-holder` with both vectors in $(q,\mathrm{mean})$ gives $2/q$.
9. **VERIFIED, signs.** Proposition states $\mathbf D^\star=+\mathrm{colnorm}_q$ / $\mathrm{rownorm}_p$ [t:893, t:902] for an $\arg\min$ [t:789] (its proof has the minus [t:953]). The descent analysis writes $\mathbf Z^{t+1}=\mathbf Z^t-\eta\mathbf D^t$ with $\mathbf D^t$ already the descent direction [t:1778-1783].
10. SUSPECTED: "Muon can suffer" $\sqrt w$ worst-case smoothness [t:355] rests on an upper bound only [t:1874]; no network attaining it is given.
11. SUSPECTED: $\tilde{\mathbf M}^t$ uses $\mathbf M^{t-1}$ [t:2732]; a Nesterov look-ahead would use $\mathbf M^t$.
12. SUSPECTED: the lr-transfer ladder is not width-only: $(1600/768)^2\approx4.3$ but parameters grow $\approx12\times$ [t:3351], so depth grows too and no depth rule is stated.
13. Typos: "parrow q" [t:754], "arrow" for $\to$ [t:2837-2848]; $\mathbf W_o$ given two transposed shapes [t:3163, t:3185].

### 9b. Discrepancies between this paper and our files

- `docs/research/scion_lmo.md:177` and `docs/papers/scion.md:79` give the RMS→RMS step as $\sqrt{d_{\mathrm{out}}/d_{\mathrm{in}}}\,UV^\top$: the inverse of this paper's table [t:2916], agreeing with its identity [t:2652] (9a.1).
- `docs/papers/scion.md:79` RowNorm $d_{\mathrm{in}}^{-1/2}$ equals MOGA row at $p=2$; Scion ColNorm $\sqrt{d_{\mathrm{out}}}$ is $1\to\mathrm{RMS}$ (the paper's embedding rule [t:3080-3085]), not the $(1,\mathrm{mean})\to(q,\mathrm{mean})$ rule, which has an extra $1/d_{\mathrm{in}}$ [t:2661].
- `tests/references.py:106` `MOONLIGHT_MUON` hidden $+1/2$ is the multiplier at fixed $\eta$; the paper composes the same $\sqrt{\max}$ with $\eta_{\mathrm{AdamW}}=\Theta(1/w)$ to $-1/2$ [t:2956-2965].
- Reading (ours): for a dense gradient $\mathrm{rownorm}_p$ entries are $\Theta(d_{\mathrm{in}}^{-(p-1)/p})$ and $\mathrm{colnorm}_q$ entries $\Theta(d_{\mathrm{out}}^{-1/q})$, so both MOGA rules move each entry by $\Theta(1/d_{\mathrm{in}})$ for every $p,q$, the same as sign / Adam. The paper does not say this.
- Engine comparison (`OPNORM_WIDTH`, `tests/test_mlp_width.py`): Adam/SignSGD $1/d_\mathrm{in}$ [t:2901] agrees for input, hidden and output weights. Muon's printed $\sqrt{d_\mathrm{in}/d_\mathrm{out}}$ [t:2916] agrees only where the fans are equal; for input and output weights the engine has the inverse, which is what [t:2652] gives (9a, VERIFIED paper error). Row/column normalisation has no engine transform and is not recorded; the paper states no init.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX.

`opnorm_width/template.tex`:

```tex
where $\bm{W}_1\in\mathbb{R}^{w\times d}$, $\bm{W}_i\in\mathbb{R}^{w\times w}$ for % [t:693]
$i=2,\dots,K-1$, and $\bm{W}_K\in\mathbb{R}^{1\times w}$. % [t:694]
\[ |\sigma'(z)|\le L_\sigma,\quad \text{and} \quad |\sigma''(z)|\le M_\sigma, \qquad \forall z \in \mathbb{R}.\] % [t:706]
\left|\mathcal{L}'(z)\right|\le L_J ,\quad \text{and} \quad \left|\mathcal{L}''(z)\right|\le M_J, \qquad \forall z \in \mathbb{R}. % [t:712]
\bm{D}^\star := \mathop{\arg\min}_{\left\|\bm{D}\right\|_{p\rightarrow q} \le 1} % [t:789]
\,\langle \nabla f(\bm{\Theta}), \bm{D}\rangle . % [t:790]
Then, the steepest-descent subproblem \eqref{eq:steep_descent} admits the closed-form solution $\bm{D}^\star = -\textrm{sign}(\nabla f(\bm{W}))$, where $\textrm{sign}(\cdot)$ is applied entrywise. Consequently, the induced update direction recovers the \textrm{SignSGD} algorithm. % [t:806]
\bm{D}^\star = -\textrm{matrixsign}(\nabla f(\bm{\Theta})), % [t:863]
$\textrm{matrixsign}(\nabla f(\bm{\Theta}))=\bm{U}\bm{V}^\top$. % [t:867]
\bm{D}^\star = \textrm{colnorm}_q(\bm{G}) % [t:893]
\textrm{colnorm}_q(\bm{G})_{:,c} % [t:895]
:= \dfrac{\mathrm{sign}(\bm{G}_{:,c}) \odot |\bm{G}_{:,c}|^{q^\ast-1}}{\left\|\bm{G}_{:,c}\right\|_{q^\ast}^{q^\ast-1}}, % [t:896]
where $q^\ast = q/(q-1)$ is the dual exponent. % [t:898]
\bm{D}^\star = \textrm{rownorm}_p(\bm{G}) % [t:902]
\textrm{rownorm}_p(\bm{G})_{r,:} := \dfrac{\mathrm{sign}(\bm{G}_{r,:}) \odot |\bm{G}_{r,:}|^{p-1}}{\left\|\bm{G}_{r,:}\right\|_p^{p-1}}. % [t:904]
= -\,\dfrac{\mathrm{sign}(\bm{G}_{:,c}) \odot |\bm{G}_{:,c}|^{q^\ast-1}}{\left\|\bm{G}_{:,c}\right\|_{q^\ast}^{q^\ast-1}}, % [t:953]
\left\|\x\right\|_{\pmean} % [t:1101]
:= % [t:1102]
\left(\frac{1}{n}\sum_{i=1}^n |x_i|^p\right)^{1/p}. % [t:1103]
\begin{fact}[Monotonicity of $(p,\mathrm{mean})$ norms] % [t:1139]
\label{fact:pmean-monotone} % [t:1140]
Let $\x \in \mathbb{R}^n$ and $1 \le p < q \le \infty$. Then % [t:1141]
Assumptions~\ref{assump:boundedderivativeactivation}--\ref{assump:boundedderivativeloss}. Let $1 \le p \le q < \infty$, and suppose the input satisfies $\|\x\|_2 \le C$ for some $C>1$. % [t:1174]
\|{\bm{\Theta}}\|_{\mathrm{block}} \le C % [t:1178]
\max\left\{ % [t:1183]
\left\|\bm{W}_1\right\|_{1\to(q,\mathrm{mean})}, % [t:1184]
\max_{2\le i\le K-1}\left\|\bm{W}_i\right\|_{(p,\mathrm{mean})\to(q,\mathrm{mean})}, % [t:1185]
\left\|\bm{W}_K\right\|_{(p,\mathrm{mean})\to\infty}, % [t:1186]
\max_i \left\|\b_i\right\|_\infty % [t:1187]
\right\}. % [t:1188]
{\bm{\Theta}}^{t+1} = (1-\eta\lambda){\bm{\Theta}}^t + \eta \bm{D}^t, % [t:1260]
where $\eta>0$, $0<\lambda<1$ and $\|\bm{D}^t\|\le 1$, we have $ % [t:1262]
\|{\bm{\Theta}}^t\| \le (1-\eta\lambda)^t \|{\bm{\Theta}}^0\| + 1/\lambda, % [t:1265]
$ and hence $\sup_t \|{\bm{\Theta}}^t\| \lesssim O(1/\lambda)$. Thus, weight decay together with bounded update directions keeps the parameters in a uniformly bounded ball. Moreover, several modern optimizers admit equivalent formulations as optimization under explicit norm constraints % [t:1266]
Since $\sigma(0)=0$ and $|\sigma'(z)|\le L_\sigma$, the mean-value theorem implies % [t:1331]
\le L_\sigma\left(\left\|\bm{W}_1\right\|_{1\to(q,\mathrm{mean})}\left\|\x\right\|_1+\left\|\b_1\right\|_\infty\right) % [t:1341]
where the last inequality uses $\|\Delta \bm{W}_1\|_{1\to(q,\mathrm{mean})}\le 1$ and $\|\x\|_1\lesssim C$. % [t:1418]
-\frac{\nabla f(\bm{Z}^t)}{\left\|\nabla f(\bm{Z}^t)\right\|_*}, % [t:1781]
and the update rule becomes $\bm{Z}^{t+1}=\bm{Z}^t-\eta^t \bm{D}^t$. % [t:1783]
L_{\mathrm{net}}\, w^{\max\left(0,\,\tfrac{2}{q}-\tfrac{1}{p}\right)} % [t:1874]
a width dependence of order $w^{\max\{0,\,2/q-1/p\}}$ under the % [t:1885]
$(p,\mathrm{mean}) \to (q,\mathrm{mean})$ geometry. % [t:1886]
In particular, the smoothness becomes width independent whenever % [t:1887]
$q \ge 2p$. % [t:1888]
& \left\|\Xi^{\bm W,\bm b}_{1,1,1}\right\|_\pmean\le \left\|\bm \Gamma_{1}\right\|_\infty\left\|(\Delta \bm W_1^1\y_0)\odot \Delta\bm b_1^2\right\|_\infty\le M_\sigma \sqrt{d} C,\\ % [t:2261]
Let $\bm{D} \in \mathbb{R}^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$ and % [t:2640]
\left\|\bm{D}\right\|_{{(p,\textrm{mean})}\rightarrow {(q,\textrm{mean})}}= \boxed{\frac{d_{\mathrm{in}}^{1/p}}{d^{1/q}_{\mathrm{out}}}}\cdot \left\|\bm{D}\right\|_{p\rightarrow q}. % [t:2652]
\bm{D}^\star = \boxed{\frac{d_{\mathrm{out}}^{1/q}}{d_{\mathrm{in}}}}\cdot\textrm{colnorm}_q(\bm{G}).\] % [t:2661]
\bm{D}^\star = \boxed{\frac{1}{d^{1/p}_{\mathrm{in}}}}\cdot \textrm{rownorm}_p(\bm{G}). % [t:2665]
\Require Learning rates $\{\eta^t\}_{t\ge 0}$, momentum parameters $\beta_1,\beta_2\in(0,1)$, % [t:2726]
\State Exponential moving average: $\bm{M}^{t} \gets \beta_1 \bm{M}^{t-1} +(1-\beta_1)\bm{G}$ % [t:2731]
\State Lookahead (Nesterov-type) momentum: $\tilde{ \bm{M}}^{t} \gets \beta_2 \bm{M}^{t-1} +(1-\beta_2)\bm{G}$ % [t:2732]
\If{Descent under $(1,\mathrm{mean})\to(q,\mathrm{mean})$} \Comment{$q\ge 2$} % [t:2734]
\State $\bm{W}^t_i \gets \bm{W}^{t-1}_i - \eta^t \cdot \boxed{\frac{(d^{i}_{\mathrm{out}})^{1/q}}{d^{i}_{\mathrm{in}}}} % [t:2737]
\cdot \textrm{colnorm}_q(\tilde{\bm{M}}^t_{\bm{W}^{t-1}_i})$ % [t:2738]
\State $\b_i^{t} \gets \b_i^{t-1} - \eta^{t}\,\mathrm{sign}(\tilde{\bm{M}}^{t}_{\b_i})$ % [t:2750]
\Comment{or steepest descent under $(q,\mathrm{mean})$ norm} % [t:2751]
\ElsIf{Descent under $(p,\mathrm{mean})\to\infty$} % [t:2754]
$\bm{W}^t_i \gets \bm{W}^{t-1}_i - \eta^t \cdot \boxed{\frac{1}{(d^{i}_{\mathrm{in}})^{1/p}}} % [t:2758]
\cdot \textrm{rownorm}_p(\tilde{\bm{M}}^t_{\bm{W}^{t-1}_i})$ % [t:2759]
\State $\b_i^{t} \gets \b_i^{t-1} - \eta^{t}\,\mathrm{sign}(\tilde{\bm{M}}^{t}_{\b_i})$ % [t:2768]
Moreover, MOGA scaling exactly recovers the Maximal Update Parametrization ($\mu$P scaling) \citep{yang2021tensor} in the special case of \textrm{Adam}. Importantly, the underlying principles are conceptually distinct: % [t:2828]
feature-learning considerations, without a formal theoretical analysis. Later, the work of \citep{yang2023spectral} proposes a spectral condition requiring the update % [t:2832]
direction to have spectral norm $\sqrt{\tfrac{d_{\mathrm{in}}}{d_{\mathrm{out}}}}$, which % [t:2833]
recovers the $\mu$P scaling for SGD. % [t:2834]
From the perspective of our operator-geometry framework, % [t:2835]
this spectral condition is equivalent to requiring that the update direction has a width-independent % [t:2836]
$\|\cdot\|_{(2,\textrm{mean})arrow(2,\textrm{mean})}$ norm. We first verify that MOGA scaling for \textrm{Adam}/\textrm{SignSGD} % [t:2837]
\|\cdot\|_{(1,\textrm{mean})arrow \infty} % [t:2841]
\le % [t:2842]
\|\cdot\|_{(2,\textrm{mean})arrow(2,\textrm{mean})}. % [t:2843]
and the rank-one matrix $\bm D\in \mathbb{R}^{d\times d}$ defined by $\bm{D}_{i,1} = d^{-1/3}$ and $\bm{D}_{i,j}=0$ when $j\neq 1$. % [t:2852]
It is straightforward to verify that $\|\bm D\|_{(3,\mathrm{mean})\to\infty}=1$. % [t:2853]
In contrast, its spectral norm satisfies % [t:2854]
$ % [t:2855]
\|\bm D \|_{(2,\mathrm{mean})\to(2,\mathrm{mean})} % [t:2856]
=d^{1/6}, % [t:2857]
Adam / SignSGD % [t:2899]
& $(1,\mathrm{mean})\to\infty$ % [t:2900]
& $\displaystyle 1/{d_{\mathrm{in}}}$ % [t:2901]
& $(1,\mathrm{mean})\to(q,\mathrm{mean})$ % [t:2905]
& $\displaystyle d_{\mathrm{out}}^{1/q}/d_{\mathrm{in}}$ % [t:2906]
& $q\ge2$ \\ % [t:2907]
Row Normalization % [t:2909]
& $(p,\mathrm{mean})\to\infty$ % [t:2910]
& $\displaystyle {d_{\mathrm{in}}^{-1/p}}$ % [t:2911]
& \multirow{2}{*}{$(2,\mathrm{mean})\to(2,\mathrm{mean})$} % [t:2915]
& $\displaystyle \sqrt{{d_{\mathrm{in}}}/{d_{\mathrm{out}}}}$ % [t:2916]
& & $\displaystyle \sqrt{\max\{d_{\mathrm{out}},d_{\mathrm{in}}\}}$ & \\ % [t:2919]
$\sqrt{d_{\mathrm{in}}/d_{\mathrm{out}}}$ % [t:2948]
\eta_{\mathrm{Muon}} % [t:2956]
= % [t:2957]
\sqrt{\max\{d_{\mathrm{out}},d_{\mathrm{in}}\}}\; % [t:2958]
\eta_{\mathrm{AdamW}}, % [t:2959]
suggest that $\eta_{\mathrm{AdamW}} = {{\Theta}}(1/w)$ as the network width % [t:2963]
$w$ varies, implying that the above rule corresponds to % [t:2964]
$\eta_{\mathrm{Muon}} = {{\Theta}}(1/\sqrt{w})$. % [t:2965]
Throughout this section, we adopt the $(p,\mathrm{mean}) \to (q,\mathrm{mean})$ % [t:3018]
operator-norm geometry introduced in Section~\ref{sec:main}. For most weight % [t:3019]
matrices in the Transformer block, the scaling rules follow directly from the % [t:3020]
same geometric principle. Vector parameters and a few special weight matrices require slightly different treatment, % [t:3021]
Importantly, the ${\textrm{d}_{\textrm{in}}}$ dimensions of these embedding layers % [t:3040]
are determined by the vocabulary size or context length and therefore do not % [t:3041]
scale with the model width $d_{\textrm{model}}$. % [t:3042]
this implies that for Adam-type optimizers the magnitude of parameter % [t:3044]
updates remains at an $\mathcal{O}(1)$ scale throughout training. % [t:3045]
$1 \rightarrow (q,\textrm{mean})$ operator geometry. % [t:3082]
The corresponding steepest--descent update takes the form $ % [t:3083]
In practice, we therefore apply pure \textrm{SignSGD} updates to all vector parameters, including LayerNorm weights, LayerNorm biases, and MLP biases. This scaling is consistent with the parametrization recommended by the % [t:3130]
\frac{\bm{Q}_i \bm{K}_i^\top}{\sqrt{d_v}} % [t:3174]
\frac{\bm{Q}_i \bm{K}_i^\top}{{d_v}} % [t:3193]
so we apply a normalization factor $1/d$ to keep the attention logits % [t:3218]
\mathcal{O}\!\left(d_v^{\,\max\{1,\tfrac{2}{p}\}}\right), % [t:3227]
d_v^{-\max\{1,2/p\}}, % [t:3231]
\item $(p,\textrm{mean}) \!\to\! \ell_\infty$ (row normalization): scale by $1/d_v$. % [t:3263]
\item $(1,\textrm{mean}) \!\to\! (q,\textrm{mean})$ (column normalization): scale by $d_v^{-\max\{1,2/q\}}$. % [t:3264]
\item For \textrm{Adam/SignSgd} case, we recover the normalization in $\mu$P parameterization \citep{yang2022tensor}.. % [t:3265]
$d_{\textrm{ffn}} = 4 d_{\textrm{model}}$. % [t:3285]
Accordingly, the $\textrm{d}_{\textrm{in}}$ and $\textrm{d}_{\textrm{out}}$t are % [t:3286]
$(d_{\textrm{model}},\, d_{\textrm{ffn}})$ for $\bm{W}_1$ % [t:3287]
and $(d_{\textrm{ffn}},\, d_{\textrm{model}})$ for $\bm{W}_2$. % [t:3288]
\emph{unembedding} matrix is tied to the word \emph{embedding} matrix. % [t:3303]
Consequently, the unembedding parameters follow the same scaling as % [t:3304]
the embedding parameters, i.e., we do not scale down the learning rate % [t:3305]
for the unembedding layer. % [t:3306]
\item \textit{Models. }We experiment on GPT-2 models ranging from Small to XL, with hidden dimensions from 768 to 1600 and parameter counts from 124M to 1.5B. % [t:3351]
using norm parameters $p\in\{1.5,2,3\}$. % [t:3353]
Due to a limited token budget, we adopt the LR schedule consisting of a linear warm-up over % [t:3356]
10\% of the training steps followed by cosine decay. % [t:3357]
The learning rate increases linearly from zero to the peak value $ \textrm{lr\_max}$, after which it follows a cosine annealing schedule down to the terminal learning rate $\textrm{lr\_min} = \textrm{lr\_max} /10$. % [t:3358]
\item \textit{Training configurations. } The total batch size corresponds to $1024\times512=524{,}288$ tokens per step. % [t:3360]
We sweep the peak learning rate $\textrm{lr\_max}$ over % [t:3361]
$\{1\times10^{-3},2\times10^{-3},4\times10^{-3},1\times10^{-2},2\times10^{-2},4\times10^{-2}\}$. % [t:3362]
For the GPT-2 models, \textrm{AdamW} uses $\beta_{1}=0.9$, $\beta_{2}=0.95$, and weight decay $\lambda=0.1$, while \textrm{Muon} follows the configuration of~\citep{liu2025mars} with $\beta_1=0.95, \beta_2 = 0$ and weight decay $\lambda=0.1$. For the LLaMA models, \textrm{AdamW} uses $\beta_{1}=0.9$, $\beta_{2}=0.999$, and weight decay $\lambda=0$, and \textrm{Muon} uses $\beta_1=0.95, \beta_2=0$ with weight decay $\lambda=0$. For each optimizer, the peak learning rate $\textrm{lr\_max}$ is tuned via a logarithmic sweep during the first training epoch. Specifically, for GPT-2 we search over $\textrm{lr\_max}\in[8\times10^{-5},\,8\times10^{-4}]$ for \textrm{AdamW}, and $\textrm{lr\_max}\in[4\times10^{-4},\,4\times10^{-3}]$ for \textrm{Muon}, and $\textrm{lr\_max}\in[4\times10^{-3},\,4\times10^{-2}]$ for \textrm{MOGA} instantiated with row normalization using $p=2$. For LLaMA we search over $\textrm{lr\_max}\in[4\times10^{-5},\,4\times10^{-4}]$ for \textrm{AdamW}, $\textrm{lr\_max}\in[4\times10^{-4},\,4\times10^{-3}]$ for \textrm{Muon}, and $\textrm{lr\_max}\in[4\times10^{-3},\,4\times10^{-2}]$ for \textrm{MOGA} instantiated with row normalization using $p=2$. All models are subsequently trained using the optimizer-specific $\textrm{lr\_max}$ that achieves the best validation performance. % [t:3418]
\item \textbf{\textrm{Muon} under $(2,\textrm{mean})\to (2,\textrm{mean})$ Geometry.} Under this geometry, the $L$-smoothness constant scales as % [t:3830]
$\mathcal{O}(\sqrt{w})$, indicating that the optimization landscape % [t:3831]
requires the weight magnitudes to shrink by a factor % [t:3848]
$\mathcal{O}(w^{-(q-1)/q})$. % [t:3849]
$\mathcal{O}(w^{-1/p})$, while the $\ell_\infty$ output norm remains % [t:3860]
magnitudes to shrink at a rate $\mathcal{O}(w^{-1/p})$. % [t:3863]
& $\mathcal{O}(1)$ % [t:3901]
& $\mathcal{O}(1)$ \;($q\ge2$) % [t:3902]
& $\mathcal{O}(\sqrt{w})$ \\ % [t:3903]
Weight scaling % [t:3905]
& $\mathcal{O}(w^{-1/p})$ % [t:3906]
& $\mathcal{O}(w^{-(q-1)/q})$ % [t:3907]
& $\mathcal{O}(1)$ % [t:3908]
n^{\,\max \left(0,\,\tfrac{2}{q}-\tfrac{1}{p}\right)}\, % [t:4206]
n^{\max\left\{1,\tfrac{1}{p}+\tfrac{1}{q}\right \}}\; % [t:4265]
```
