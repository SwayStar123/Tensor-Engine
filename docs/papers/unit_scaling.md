# Unit Scaling: Out-of-the-Box Low-Precision Training
arXiv 2303.11257v2 · Charlie Blake, Douglas Orr, Carlo Luschi · source: references/papers/unit_scaling/main.tex (+ `sections/*.tex` via `\s{...}{N_name.tex}` at main.tex:89-103 and `\input{sections/appendix.tex}` at main.tex:119; code figures from `code/*.py` via `\codefig`)

Main-file choice: `main.tex` is the arXiv main file. It is the only file with the paper's title and body (main.tex:71, `\s{Abstract}` ... `\s{Discussion}`), it has the matching `main.bbl`, and `latexmkrc` points TEXINPUTS at `icml2023/` only for the style files. `icml2023/example_paper.tex` and `icml2023old/example_paper.tex` are the unmodified ICML template ("Submission and Formatting Instructions for ...", line 63; zero occurrences of "unit scaling") and are not read by `main.tex`; ignored.

Anchor convention (all relative to `references/papers/unit_scaling/`): `[main:N]` = `main.tex:N`; `[abs:N]` `[intro:N]` `[bg:N]` `[an:N]` `[us:N]` `[res:N]` `[rel:N]` `[disc:N]` = `sections/1_abstract.tex`, `2_introduction.tex`, `3_background.tex`, `4_analysis.tex`, `5_unit_scaling.tex`, `6_results.tex`, `7_related_work.tex`, `8_discussion.tex`; `[app:N]` = `sections/appendix.tex`; `[code:file.py:N]` = `code/file.py`. Because `main.tex` turns every `\s` into a `\section`, section numbers are Abstract 1, Introduction 2, Background 3, Analysis 4, Unit Scaling 5, Results 6, Related Work 7, Discussion 8. The theorem numbers below ("Proposition 5.1", "Theorem 5.2", appendix "Proposition E.1/E.2") are inferred from `\newtheorem{...}[section]` and the section order (main.tex:50-51), not read from a PDF; the `\label` is given as well. Appendix table/figure numbers are "A.n" (main.tex:113-118).

## 1. Scope and setting

- Method: "unit scaling", a design principle: seek approximately unit variance of all activations, weights and gradients at initialisation, by inserting fixed scalar factors into the forward and backward pass of every op [abs:5, us:3-7]. Aim: range for FP16/FP8 low-precision training without loss scaling and without per-tensor dynamic scaling [abs:3-7].
- Architectures: generic computational graph (DAG of differentiable ops) [us:15-19]; experiments on Transformer-decoder-style character language models (Attention, Conv, RNN context layers; Pre/Post/No norm) and BERT$_\text{BASE}$/BERT$_\text{LARGE}$ [res:3-9, res:63].
- Optimisers: theory for SGD and Adam ($\epsilon=0$) [app:114-183]; experiments use SGD and Adam for character LM [app:656-657, app:612] and LAMB for BERT [app:722].
- Scaling axes: none. No width/depth/batch/duration scaling rules; scale is set at initialisation only. "Unit scaling does not address the issue of adapting scales during training" [us:9].
- Proved vs empirical: the framework statements (equivalence of scaled ops to unscaled ops under SGD and Adam$_{\epsilon=0}$; constraint-scaled graphs represent a scaled op) are proved; per-op scale constants come from independence/Gaussian assumptions. Stated as analytic only for ReLU (App. E.1) and softmax cross-entropy [app:342, app:356-385]; GELU, tanh, sigmoid and the softmax backward factor are empirical [app:342, app:354]; the paper does not say how the sum, weighted_add or layer_norm factors were derived.

## 2. Notation and definitions

- **Scale** = standard deviation, for normally distributed tensors [an:2]. $\mathcal N(0,\sigma^2)$ notation; $\sigma_X^2$ etc. variances.
- A model is **unit-scaled** "if its activations, weight and gradients have approximately unit variance at initialisation" [us:3].
- **Computational graph** [us:15-19]: model $f_\text{model}(x_1,\dots,x_m)$ is a composition of differentiable $f_1,\dots,f_n$; DAG $\mathcal G=(\mathcal V,\mathcal E)$, vertex $v_i\leftrightarrow f_i$, edge $(v_a,v_b)\in\mathcal E$ when the vector-valued output of $f_a$ is an input to $f_b$. Vertices = nodes, functions = ops.
- **Forward / backward graph** [us:23-27]. Backward op of $f$:
$$f_\text{grad}(x_1,\dots,x_k,g)_j\triangleq g^\top\frac{\partial f}{\partial x_j}(x_1,\dots,x_k),\quad\forall j\in[1..k].$$
  (`\pdv{a}{b}` from the `physics` package, main.tex:9, = $\partial a/\partial b$.)
- **Scaled op** [us:31-35]: for $f(x_1,\dots,x_k)$ define $f^*(x_1,\dots,x_k,\alpha,\beta_1,\dots,\beta_k)$ with scaling factors $\alpha,\beta_1,\dots,\beta_k\in\mathbb R^+$:
$$f^*\triangleq\alpha\cdot f(x_1,\dots,x_k),\qquad f^*_\text{grad}(x_1,\dots,x_k,g)_i\triangleq\beta_i\cdot f_\text{grad}(x_1,\dots,x_k,g)_i,\ \forall i\in[1..k].$$
- **Scaled computational graph** [us:46]: every forward op $f$ replaced by a scaled $f^*$, backward graph generated to produce $f^*_\text{grad}$ for each $f_\text{grad}$, "using any choice of scaling factors".
- **Cut-edge** [us:52 footnote]: an edge in the equivalent undirected graph where the number of connected components increases upon its deletion. $\mathcal C\subseteq\mathcal E$ = set of cut-edges.
- **Constraint-scaled computational graph** [us:52]: a scaled graph where, for any edge $e\notin\mathcal C$, the op consuming the variable $x_e$ has scaling factors $\alpha=\beta_e$.
- **Unit-scaled computational graph** [us:65-69]: a constraint-scaled graph with scales chosen by (1) setting aside constraints and computing the scaling factors that give each op expected unit-variance outputs; (2) resolving constraints by taking each constrained group $\{\alpha,\beta_1,\dots,\beta_l\}$ and selecting the geometric mean $(\alpha\cdot\beta_1\cdot\ldots\cdot\beta_l)^{\frac1{l+1}}$.
- **Selecting scaling factors** [us:75]: assuming unit-scaled inputs to $y=f(x_i,\dots,x_k)$, derive the output scale $\sigma_Y$ and set $\alpha=1/\sigma_Y$; repeat for $x_i'=f_\text{grad}(\dots)_i$ to get $\sigma_{x_i'}$ and set $\beta_i=1/\sigma_{x_i'}$.
- **Scaled identity** $\mathrm{id}^*(x,\alpha,\beta)$ [us:108, app:560]; implemented as `scaled(X, alpha, beta)` (forward $\alpha X$, backward $\beta\cdot$grad) [code:appendix.py:13-16].
- Floating point format [bg:31-38]: $E$ exponent bits, $M$ mantissa bits; $\text{exponent}=b_\text{exp}-\text{bias}$ with $\text{bias}=2^{E-1}-1$; $\text{mantissa}=1+b_\text{mant}/2^M$; $\text{value}=(-1)^{b_\text{sign}}\times2^{\text{exponent}}\times\text{mantissa}$. FP8 "E4" $=(E,M)=(4,3)$, "E5" $=(5,2)$ [bg:41].
- Quantisation error [bg:46]: clipping (saturation) error (outside range) + rounding error. SNR [bg:48]: $\mathbb E[X^2]/\mathbb E[(q(X)-X)^2]$, $q$ = quantisation to nearest representable value.
- Tensor names in BERT plots: *gradx*, *gradw* = gradients w.r.t. activations / weights [an:20].
- `\B`=`\textbf`, `\s{title}{file}` = `\section{title}\input{sections/file}`, `\codefig{f}` = `\inputminted{python}{code/f}` (main.tex:15-28).

## 3. Assumptions

- Local distributional assumptions: analysis is done per op with independent zero-mean elements and propagated forwards and backwards through the graph [an:8-10]; the base case is unit-scaled parameters and normalised input data [us:77].
- Table A.2 caption [app:388]: scaling factors "based on simple distributional assumptions on inputs and gradients, most often that they are unit normal".
- Projection [app:100-102]: $X$, $W$ each have independently distributed zero-mean elements with variances $\sigma_X^2$, $\sigma_W^2$; products uncorrelated. For the backward pass, $\nabla_ZL$ is assumed zero mean and "not correlated with $W$"; footnote [app:102]: "This is likely to be a very bad assumption, since $W$ was used to generate $Z$ and therefore $\nabla_ZL$. But it is hard to avoid this assumption without doing a global analysis of the model."
- Activation [app:105-107]: ReLU analysis assumes $Z\sim\mathcal N(0,1)$ input; the paper notes ReLU output is not zero mean (He et al.), "the corrections for such invalid assumptions are often small, and can be ignored for sake of expedience".
- Softmax [app:346-354]: output of a softmax over $s$ normally distributed elements is taken to be "uniformly $1/s$" (mean $1/s$, zero variance); assumes a following matmul. Backward pass found empirically to need scale $s$, "generating normally distributed values".
- Softmax cross-entropy [app:358-362]: softmax output uniform $1/s$ at the beginning of training; the composition is the final layer producing the loss, so forward scaling is not needed.
- Matmul scale factors assume large $b$, $m$, $n$ [us:143].
- Typical cut-edges: parameters and any encoder/decoder layers (anything before/after a stack of residual layers) [us:121]; for a projection, the weight edge is a cut-edge, the input edge is not [us:143].
- Residual branches: "the residual layer output variance should not be allowed to grow with depth" for alternative residual schemes to be compatible [rel:2].
- Unit scale as target [an:5, app:36-54]: $\sigma=1$ is a "sweet spot ... a sensible compromise" (justification in App. C, Section 6 below).
- No assumption on the optimizer beyond SGD / Adam$_{\epsilon=0}$ in the dynamics-equivalence proofs [app:114, app:170].

## 4. Rules / parameterization tables

### 4.1 Table A.2 `tab:ops_compendium`: unit scaling factors for common ops [app:387-441]

Caption [app:388]: "Table of unit scaling factors, based on simple distributional assumptions on inputs and gradients, most often that they are unit normal." Notation: $\alpha$ forward factor, $\beta$ (or $\beta_X,\beta_W,\beta_x,\beta_w,\beta_c,\beta_i$) backward factor of the named input. Dimensions: $X^{b\times m}$, $W^{m\times n}$, output $b\times n$; $s$ = softmax length. These are the *unconstrained* factors (before the geometric-mean constraint step) [us:121].

| Group | Op [line] | Unit scaling factors [line] |
|---|---|---|
| Linear | $\mathrm{matmul}(X^{b\times m},W^{m\times n})^{b\times n}=XW$ [400] | $\alpha=m^{-\frac12}$, $\beta_X=n^{-\frac12}$, $\beta_W=b^{-\frac12}$ [401] |
| Linear | $\mathrm{sum}(x)=\sum_{i=1}^nx_i$ [403] | $\alpha=n^{-\frac12}$, $\beta=1$ [404] |
| Linear | $\mathrm{weighted\_add}(x_{i\in1\dots n},\gamma_{i\in1\dots n})=\sum_{i=1}^n\gamma_ix_i$ [406] | $\alpha=\left(\sum_i\gamma_i^2\right)^{-\frac12}$, $\beta_i=\gamma_i^{-1}$ [407-408] |
| Activations | $\mathrm{relu}(x)=\max(x,0)$ [413] | $\alpha=\sqrt{2/(1-1/\pi)}$, $\beta=\sqrt2$ [414] |
| Activations | $\mathrm{gelu}(x)=x\cdot\Phi(x)$ [416] | $\alpha=1.701$, $\beta=1.481$ [417] |
| Activations | $\mathrm{tanh}(x)=(e^{2x}-1)/(e^{2x}+1)$ [419] | $\alpha=1.593$, $\beta=1.467$ [420] |
| Activations | $\mathrm{sigmoid}(x)=(1+e^{-x})^{-1}$ [422] | $\alpha=4.802$, $\beta=4.722$ [423] |
| Other | $\mathrm{softmax}(x)_i=e^{x_i}/\sum_{j=1}^se^x_j$ [428] (as printed: `e^x_j`) | $\alpha=s$, $\beta=s$ [429] |
| Other | $\mathrm{softmax\_xent}(x,t)=\log\mathrm{softmax}(x)_t$ [431] (as printed, no leading minus) | $\alpha=1$, $\beta=s/\sqrt{s-1}$ [432] |
| Other | $\mathrm{layer\_norm}(X^{b\times n},w,c)_{ij}=c_j+w_j\cdot(X_{ij}-\mu_i)/\sigma_i$, with $\mu_i=\frac1n\sum_{j=1}^nX_{ij}$, $\sigma_i=\sqrt{\frac1n\sum_{j=1}^nX_{ij}^2-\mu_i^2}$ [434-436] | $\alpha=1$, $\beta_x=1$, $\beta_w=\beta_c=b^{-\frac12}$ [437] |

Text notes [app:342]: ReLU is calculated analytically (from App. E.1); the other activation functions "are not amenable to the same procedure, so we calculate their scaling empirically (this is done through the use of short programs, which only need consider functions in isolation rather than within a larger model)". Softmax is "followed by matmul" (that op's own scale is then $m^{-1/2}$ as for a unit normal input) [app:344-354]. Softmax-xent is assumed to be the last layer [app:358].

### 4.2 Constraint rule and combination

- Constraint [us:52]: non-cut-edge input $e$ of an op requires $\alpha=\beta_e$.
- Combination [us:68]: geometric mean over the constrained group: $(\alpha\beta_1\cdots\beta_l)^{1/(l+1)}$. Claim [us:71]: "This compromise is necessary to ensure valid gradients, but diverges from strict unit scale. In practice though, we observe that the scales going into our geometric mean are often similar enough to preserve approximate unit variance."
- Projection example [us:135-143]: scaled matmul $\mathrm{matmul}^*(X,W)=\alpha XW$, $\mathrm{matmul}^*_\text{grad}(X,W,G)_1=\beta_1GW^\top$, $\mathrm{matmul}^*_\text{grad}(X,W,G)_2=\beta_2X^\top G$ for $X\in\mathbb R^{b\times m}$, $W\in\mathbb R^{m\times n}$, $G\in\mathbb R^{b\times n}$. Unconstrained: $\alpha=m^{-1/2}$, $\beta_1=n^{-1/2}$, $\beta_2=b^{-1/2}$. With $W$ a cut-edge and $X$ not, constrain $\alpha=\beta_1$ by the geometric mean:
$$\alpha=\beta_1=(m\cdot n)^{-\frac14},\qquad\beta_2\text{ unchanged}=b^{-1/2}.$$
- Three-way constraint in the code (`scaled_matmul`, both inputs constrained) [code:appendix.py:26-28]: $\alpha=\beta_A=\beta_B=(\alpha\beta_A\beta_B)^{1/3}$; one input constrained [code:appendix.py:29-32]: $(\alpha\beta_X)^{1/2}$.
- Other schemes expressed as constraint-scaled graphs [app:317-328]:
  - Glorot initialisation: for $Y=f(XW)$ consider $\sigma_Y$ and $\sigma_{\nabla_XL}$, ignoring $\sigma_{\nabla_WL}$; apply full constraints, "typically use arithmetic mean rather than geometric mean" to combine, and push the combined scale into the initialisation of $W$.
  - Loss scaling: a single scaled identity op before the loss, $f^*(x)=\alpha x$, $f^*_\text{grad}(x,g)=\beta g$; the edge is always a cut-edge, set $\alpha=1$ and use $\beta$ to give all gradients one shared scale.
  - Scaled dot-product attention: $A=QK^\top$, $Q,K\in\mathbb R^{s\times d}$, fully constrained: $\alpha=\beta_1=\beta_2=\frac1{\sqrt d}$.

### 4.3 Residual / weighted addition [us:93-108]

- Naive conversion of `add` to unit-scaled equivalents "place equal weight on their inputs, which can be detrimental to performance"; use `weighted_add` (Table A.2). Its hyperparameters "can be chosen by design principle, empirically by sweep, or selected to match a reference model (see Appendix `app:aligning`)" [us:98].
- Residual layers (based on NF-ResNets, Brock et al.) [us:100-106]:
  - *default:* $x_{l+1}=x_l+f(x_l)$ (not suitable for unit scaling)
  - *fixed($\tau$):* $x_{l+1}=\sqrt{1-\tau}\cdot x_l+\sqrt\tau\cdot f(x_l)$
  - *running-mean:* $x_{l+1}=\sqrt{l/(l+1)}\cdot x_l+\sqrt{1/(l+1)}\cdot f(x_l)$
- Special-case rewrite [us:108]: weighting rules may give small gradient scales in the residual branch, which is not a cut-edge and cannot be rescaled independently. Replace $\gamma\cdot f(x)$ with $\mathrm{id}^*(f(\mathrm{id}^*(x,1,\gamma)),\gamma,1)$, which "maintains unit scale for the backward pass $f_\text{grad}$, while preserving $\mathcal G$ as a scaled op".
- In the character-LM models (App. J) [app:619-624]:
$$\mathrm{res}^\text{NoNorm}(f,z)=\mathrm{interp}(z,f(z)),\quad\mathrm{res}^\text{PreNorm}(f,z)=\mathrm{interp}(z,f(\mathrm{layernorm}(z))),\quad\mathrm{res}^\text{PostNorm}(f,z)=\mathrm{layernorm}(\mathrm{interp}(z,f(z)))$$
$$\mathrm{interp}^\text{default}(a,b)=a+b,\quad\mathrm{interp}^\text{fixed}(a,b;\tau)=\sqrt{1-\tau}\,a+\sqrt\tau\,b,\quad\mathrm{interp}^\text{mean}(a,b;l)=\sqrt{l/(l+1)}\,a+\sqrt{1/(l+1)}\,b.$$
  Layer: $x_{l+1}=\mathrm{res}(\mathrm{ffn},\mathrm{res}(\mathrm{context},x_l))$, $\mathrm{ffn}(z)=W_2\max(0,W_1z+b_1)+b_2$ [app:617-625].

### 4.4 Recipe [us:113-121]

1. Initialise non-bias parameters with unit variance.
2. Calculate scaling factors for all scaled ops.
3. Identify non-cut-edges, and constrain the ops consuming them to have $\alpha=\beta$ by taking the geometric mean.
4. Replace adds with weighted adds.

"After applying this recipe, training and inference proceed as usual." [us:121]. Also normalise the input data [us:77].

### 4.5 Learning-rate / optimiser statements [us:123, app:636]

- [us:123] "One notable difference is that unit scaled models have different effective optimiser step sizes across their parameters versus unscaled models" (footnote: e.g. "a larger effective step size for bias parameters when using unit scaling"; *effective step size* = effect of an update on model output). Can be compensated by per-tensor step-size modifiers; "training dynamics may be different by default".
- [app:636] Character LM: "When applying unit scaling, we also reduce the learning rate for non-projection parameters by $1/\sqrt{\mathrm{hidden\_size}}$ to compensate for the relative step size increase implied by unit scaling." (Stated for the character-LM experiments; the BERT section states no such rule.)
- No width/depth LR transfer rule.

### 4.6 Aligning with an existing model (App. H) [app:443-555]

- Activation alignment [app:455-467]: $\hat f(\hat x)=f(s_1\cdot\hat x)\cdot s_2$ with $\hat x$ unit-normal, $s_1=\sigma(x)$ (so $\sigma(s_1\hat x)=\sigma(x)$) and $s_2=\frac1{\sigma(f(x))}$, giving $\sigma(\hat f(\hat x))=\frac{f(\sigma(x)\hat x)}{\sigma(f(x))}=1$ (as printed; the paper writes the numerator as $f(\sigma(x)\cdot\hat x)$). $\sigma(x)$, $\sigma(f(x))$ taken analytically or empirically from the base model.
- Softmax alignment [app:473-477]: same $s_1,s_2$; equivalent to tuning the softmax temperature.
- Residual weighted add alignment [app:479-504]: to match $\alpha(x+f(x))$ with a fixed($\tau$) layer, with $\hat x=x/\sigma(x)$, $\hat f(\hat x)=f(x)/\sigma(f(x))$:
$$\frac{\sqrt{1-\tau}}{\sigma(x)}=\frac{\sqrt\tau}{\sigma(f(x))}\ \Rightarrow\ \tau=\frac{\sigma(f(x))^2}{\sigma(x)^2+\sigma(f(x))^2},\qquad\alpha=\frac1{\sqrt{\sigma(x)^2+\sigma(f(x))^2}}.$$
  "For typical models, the correct value of $\tau$ is the same across layers" [app:504].
- Shared parameters [app:506-512]: weight gradients from several uses are summed; match the ratio of scales going into the sum as in the base model (same analysis as the residual add, with weight-gradient scales in place of branch scales).
- BERT example [app:514-555]: embedding sum $x_\text{emb}=\mathrm{weighted\_add}(x_\text{word},x_\text{seg}x_\text{pos},\frac1{\sqrt3},\frac1{\sqrt3},\frac1{\sqrt3})$ [app:528] (as printed); FFN gelu aligned; multi-head attention uses the softmax-followed-by-matmul alignment, with a "slight correction" for the $V$ matmul because the segment embedding correlates elements across the sequence [app:539]; NSP head tanh aligned; MLM head reuses word-embedding weights (shared-parameter rule); softmax cross-entropy tuned to match the base model; $\sigma$ values always computed analytically then checked empirically [app:521]. Sequence length used in scale factors = average number of non-padding tokens (about 77% of the padded length) [app:553]; backward sequence-length calculation for the last layer reduced because gradients there are sparse [app:555].

### 4.7 Floating-point formats, Table A.1 `tab:fp_formats` [app:4-23]

Caption [app:5]: $E$ exponent bits, $M$ mantissa bits; "Max exp." and "Min exp." are the max/min exponent values, excluding special values. E5 (a) and E4 (a) are the FP8 formats of Noune et al. 2022; E5 (b) and E4 (b) those of Micikevicius et al. 2022.

| Format | $E$ | $M$ | Max exp. | Min exp. |
|---|---|---|---|---|
| FP32 | 8 | 23 | 127 | -126 |
| TF32 | 8 | 10 | 127 | -126 |
| BFLOAT16 | 8 | 7 | 127 | -126 |
| FP16 | 5 | 10 | 15 | -14 |
| FP8 E5 (a) | 5 | 2 | 15 | -15 |
| FP8 E5 (b) | 5 | 2 | 15 | -14 |
| FP8 E4 (a) | 4 | 3 | 7 | -7 |
| FP8 E4 (b) | 4 | 3 | 8 | -6 |

### 4.8 Table 1 `tab:method_comparison`: low-precision training techniques [bg:10-24]

Caption [bg:11]: "`$\sim$' indicates that this method ideally requires no tuning, but in practice may introduce hyperparameters that need to be swept."

| Method | Fine-grained scaling | No tuning required | Adapts during training |
|---|---|---|---|
| Loss scaling | × | × | × |
| Automatic loss scaling | × | ✓ | ✓ |
| Automatic per-tensor scaling | ✓ | $\sim$ | ✓ |
| Unit scaling | ✓ | ✓ | × |

## 5. Theorems, lemmas, propositions, corollaries

### Proposition 5.1 `theorem:dynamics` [us:37-40]

Statement: "For any scaled op, there is an equivalent unscaled op with the same training dynamics under a first-order optimiser." Demonstrated for SGD and Adam in Appendix `app:theory_dynamics` [us:42].

### Proposition E.1 (SGD) [app:131-155]

Setup [app:118-129]: a model is an op with scalar output and trainable inputs $\theta_i$, $f(\theta_{i\in1\dots n},x_{j\in1\dots k})$. SGD: $\theta^{(t+1)}_i=\theta^{(t)}_i-\eta f_\text{grad}(\dots,1)_i$; scaled-op trajectory $\theta^{*,(t+1)}_i=\theta^{*,(t)}_i-\eta f^*_\text{grad}(\dots,1)_i$.

Statement: "For any scaled op with training trajectory $\theta^{*,(t)}_i$ under SGD, there exists an equivalent unscaled op with training trajectory $\theta^{(t)}_i=\sqrt{\alpha/\beta_i}\cdot\theta^{*,(t)}_i$."

Proof idea: take the unscaled op $\hat f(\theta,x)\triangleq\alpha\cdot f(\sqrt{\beta_i/\alpha}\,\theta,x)$; the chain rule gives $\partial\hat f/\partial\theta_i=\alpha\sqrt{\beta_i/\alpha}\,\partial f(\dots)/\partial\theta_i$, so $\theta^{(t+1)}_i=\theta^{(t)}_i-\eta\sqrt{\alpha/\beta_i}\,\beta_i\,\partial f(\sqrt{\beta/\alpha}\,\theta^{(t)},\dots)$. With $\theta^*_i\triangleq\sqrt{\beta_i/\alpha}\,\theta_i$ this is exactly the scaled-op SGD update, so the relation holds for all $t$ if it holds at $t=0$. Uses only the chain rule.

### Proposition E.2 (Adam, $\epsilon=0$) [app:169-183]

Statement: "For any scaled op with training trajectory $\theta^{(t)}_i$ under Adam with $\epsilon=0$, there exists an equivalent unscaled op with the same training trajectory." Facts used [app:159-167]: Adam is invariant to diagonal rescaling of gradients (cited as `Kingma15`): $\mathrm{adam}(\theta^{(t)},\partial f/\partial\theta)=\mathrm{adam}(\theta^{(t)},s\odot\partial f/\partial\theta)$ for any positive scaling vector $s$ constant over timesteps.

Proof idea: the unscaled op $\hat f=\alpha f$ has trajectory $\mathrm{adam}(\theta_i,\alpha\,\partial f/\partial\theta_i)$; the scaled op has $\mathrm{adam}(\theta^*_i,\beta_i\,\partial f/\partial\theta_i)=\mathrm{adam}(\theta^*_i,(\beta_i/\alpha)\cdot\alpha\,\partial f/\partial\theta_i)$; by diagonal invariance and equal initial conditions the trajectories coincide.

### Example (scaled graph not necessarily a scaled op) [app:185-201]; referenced at [us:48]

For $f(x)=x^2$, graph $x+f^*(x,\alpha,\beta)$ with $f^*=\alpha x^2$, $f^*_\text{grad}(x,\alpha,\beta,g)_i=2\beta_ix_ig_i$. A scaled op $h^*$ would need $\alpha'h(x)=x+\alpha x^2$ and $\beta'_ig^\top\partial h/\partial x_i=g_i+2\beta_ig_ix_i$, which gives $\frac{\beta_i'}{\alpha'}g_i(1+2\alpha x_i)=g_i+2\beta_ig_ix_i$. For $g_i\ne0$ and $\alpha\ne\beta_i$ no $(\alpha',\beta'_i)$ matches, so the scaled graph does not implement a scaled op.

### Theorem 5.2 `theorem:constraintgraph` [us:54-58]

Statement: "A constraint-scaled computational graph itself represents a scaled op." Proven in Appendix `app:theory_constraint_graph` [app:203-314]: "This is sufficient to show that we've achieved the property we set out to: valid gradients, up to a constant multiplicative factor" [us:58].

Proof idea [app:206-314]: multi-output generalisation of ops (gradient $f_\text{grad}(x,g)_i\triangleq\sum_jg_j^\top\partial f(x)_j/\partial x_i$), with $f_{\mathcal G}$, $f_{\text{grad},\mathcal G}$ defined by recursive forward value $z$ and backward value $h$ on edges. Unscaled graph: $h$ equals the chain-rule gradient. Constraint-scaled graph (single output): $h((u,v))=\frac{\beta_{v,u}}{\alpha_v}\sum_wh((v,w))^\top\partial f^*_v/\partial x_{v,u}$; define $\hat h((u,v))=h((u,v))/s((u,v),\mathrm{out})$ with $s(a,b)\triangleq\prod_{(u,v)\in\mathcal E^{\text{cut}(a,b)}}\beta_{v,u}/\alpha_v$ ($\mathcal E^{\text{cut}(a,b)}$ = edges whose removal leaves no path connecting the head of $a$ and the head of $b$). Adjacent edges satisfy $\frac{s((v,w),\mathrm{out})}{s((u,v),\mathrm{out})}=\alpha_v/\beta_{v,u}$ if $(u,v)$ is a cut-edge, else $1$. Hence $\gamma(u,v,w)\triangleq\frac{\beta_{v,u}}{\alpha_v}\frac{s((v,w),\mathrm{out})}{s((u,v),\mathrm{out})}=1$ in both cases (non-cut-edge: the constraint gives $\beta_{v,u}=\alpha_v$; cut-edge: the ratio cancels), so $\hat h$ obeys the exact chain rule and $\mathcal G$ represents a scaled op with $\beta_i=s(\mathrm{in}_i,\mathrm{out})$.

## 6. Derivation logic / heuristics

1. **Why unit scale** [an:5, app:36-54]: Fig. 2 (`fig:signal_to_noise`, SNR of quantised $\mathcal N(0,\sigma^2)$ in FP16/FP8) shows each format's SNR curve is roughly flat over a width set by its range, with subnormals sloping away on the left [bg:50]. Argument (App. C): for the folded normal with unit variance, the central 90% of mass lies in $[2^{-4},2^1]$ [app:43]; the IEEE normal range is about $[2^{2^{E-1}},2^{2-2^{E-1}}]$ (as printed), centre in log space $2^1$ [app:45]; so unit std puts values "very near to, but slightly below the centre". For sub-central scaling: subnormals give extra range at the low end, and underflow is "less detrimental" than overflow; for super-central scaling: gradients may shrink during training (BERT's *gradw* yes, *gradx* no, per the paper) [app:50-52]. Conclusion: $\sigma=2^0$ "is still a strong choice" and aligns with Glorot-type schemes [app:54].
2. **Scale is predictable at initialisation** [an:8-10]: parameters have known distributions, so given the input distribution, analysis or simulation gives each tensor's scale; make local distributional assumptions per op, characterise each op's scaling effect, propagate forwards and backwards.
3. **Existing initialisation schemes** [an:13-15]: Glorot/He trade off forward and backward variance by choosing initial parameter variance; developed to avoid exploding/vanishing gradients in MLPs; they "do not seek to constrain the scale of parameters and parameter gradients" and are "limited to computations where scale factors can be moved into trainable parameters".
4. **Worked analysis (App. E.1)** [app:95-107] (reproducing Glorot-style analysis for $X_{l+1}=f(X_lW_l)$, split into $Z=XW$, $Y=f(Z)$):
   - Projection forward: $Z_{ik}=\sum_jX_{ij}W_{jk}$ is a sum over $m$ uncorrelated products each of variance $\sigma_X^2\sigma_W^2$, so $\sigma_Z^2=m\,\sigma_X^2\sigma_W^2$.
   - Projection backward: $\nabla_XL=(\nabla_ZL)W^\top$ gives $\sigma^2_{\nabla_XL}=n\,\sigma^2_{\nabla_ZL}\sigma_W^2$; and $\sigma^2_{\nabla_WL}=b\,\sigma^2_{\nabla_ZL}\sigma_X^2$.
   - ReLU, $Z\sim\mathcal N(0,1)$: forward $\mathrm P(f(Z)=y)=\frac12\delta(y)+H(y)\mathrm P_\mathcal N(y)$, variance $\sigma_Y^2=\frac12(1-1/\pi)$; backward $\mathrm P(\nabla_ZL=z')=\frac12\delta(z')+\frac12\mathrm P_\mathcal N(z')$, variance $\sigma^2_{\nabla_ZL}=\frac12$.
   - Giving Table A.2: $\alpha=1/\sigma_Y$, $\beta=1/\sigma_{x'}$ for each op.
5. **Softmax followed by matmul** [app:344-354]: output taken as uniformly $1/s$; scale by $s$ so the output is about a vector of ones; the following matmul then needs the same factor $m^{-1/2}$ as with unit normal input.
6. **Softmax cross-entropy** [app:356-385]: with uniform softmax output $1/s$, the gradient is
$$x'_i=\begin{cases}\frac{1-s}{s},&i=t\\\frac1s,&\text{otherwise}\end{cases}\qquad x\in\mathbb R^s.$$
   $\mathbb E[x']=\frac1s\left(\frac{1-s}{s}+(s-1)\frac1s\right)=0$; $\sigma(x')^2=\frac1s\left(\left(\frac{1-s}{s}\right)^2+(s-1)\left(\frac1s\right)^2\right)=\frac{s-1}{s^2}$; $\beta=s/\sqrt{s-1}$.
7. **Weighted addition** [us:96-98]: scale of tensors in unscaled models rarely matters except when tensors of different scales are added (residual layers, losses, positional encodings); weights chosen by design principle, sweep, or alignment.
8. **Overheads** [disc:2, app:579-599]: only fixed scalar multiplications $\gamma\cdot X$, fusable into preceding ops. FLOPs: matmul forward+2 backward = $6bnm$ (multiply-add counted separately); rescaling costs $bn+nm+bm$; ratio
$$\frac{\mathrm{FLOP_{rescaling}}}{\mathrm{FLOP_{matmul}}}=\tfrac16\left(b^{-1}+m^{-1}+n^{-1}\right)\le(2\min(b,n,m))^{-1},\qquad\frac{\mathrm{FLOP_{rescaling}}}{\mathrm{FLOP_{unscaled}}}=\frac{\mathrm{ops\_per\_matmul}}{2\cdot\mathrm{hidden\_size}}.$$
   BERT$_\text{LARGE}$: hidden size 1024, ops_per_matmul $=4$ (pessimistic), overhead $0.2\%$.
9. **Emergent outliers** (App. D) [app:56-87]: unit scaling does not change outlier magnitude (layernorms control scale), and FP8 handles outliers better than INT8 because of its exponential value distribution. Setting: Dettmers et al. median outlier magnitude 60, non-outliers $<6$, assumed unit scaled; INT8 scaled by $127/(3\times60)$ (max outlier $3\times$ median); FP8 E4 max value 240 needs no rescale. Stated results: non-outlier SNR of 2.03 for INT8 (14.8 if scaling for the median outlier) vs $1.29\times10^3$ for FP8 E4 ("635x higher"); INT8 puts the lower 95% of non-outliers into 3 of 256 bins, FP8 uses 90 bins [app:68-78]. The paper adds: "one challenge for FP8 is the scenario in which outlier magnitude increases" [app:76].

## 7. Empirical claims

- **Stated contributions** [intro:32-43]: analysis of how scale changes through typical ops; unit scaling with recipe and code; empirical validation across models and optimisers; first BERT$_\text{BASE}$/BERT$_\text{LARGE}$ training in FP16 without loss scaling, then FP8 without degradation; "no extra sweeps or hyperparameters".
- **Discussion claims** [disc:2-8]: overhead of scale factors is negligible when fused (0.2% FLOPs for BERT$_\text{LARGE}$); automatic loss scaling must discard overflowing batches, which may be intolerable for FP8; per-tensor scaling has potential overheads (statistics, cross-device sync); unit scaling uses fixed precomputed factors.
- **App. K (BERT histograms)** [app:756-791]: histograms of absolute tensor values for FP16 BERT$_\text{BASE}$ (9 layers) at start and end of training; unit scaling centres values without a tuned hyperparameter; gelu sits slightly below unit scale due to alignment; layer-8 *gradx* is sparse; *gradx* shows three groups of gradient scales (NSP head, MLM head, attention-mixed) that the single-normal assumption does not capture.
- **Fig. 1 `fig:illustration`** [intro:7-22]: unit scaling of an FFN layer; scalar factors per tensor give consistent scale, no loss scale needed for $\nabla_{x_4}$; hyperparameters those of BERT$_\text{LARGE}$ (Table A.5). Below: histogram of exponent values at initialisation; FP8 E4 (Noune et al.) max/min exponents shown.
- **BERT without loss scaling** (Section 4 example) [an:17-22]: BERT initialises non-bias parameters from $N(0,(0.02)^2)$ and uses $1/\sqrt d$ on $QK^\top$. Histograms at start and end of training (App. K figures `fig:bert_scaling_reg_init`, `_reg_end`, `_us_init`, `_us_end`) show loss scaling merely shifts the *gradx*/*gradw* histograms by $\log_2(\text{loss scale})$; "BERT with loss scaling illustrates the drawbacks of having just three scales: weight initialisation scale, loss scale, and $QK^\top$ scale". Regular BERT$_\text{BASE}$ needed loss scale $2^{15}$ for stable training [app:796].
- **Character language modelling** (Fig. 4 `fig:char_sweep`, `fig:char_residual`) [res:1-15, app:607-641]: WikiText-103 raw characters, causal LMs shaped like a Transformer decoder layer; variants Attention/RNN/Conv, PreNorm/PostNorm/NoNorm, residual default/fixed/running-mean, SGD/Adam, 2 or 8 layers; baseline vs unit scaling in FP32 and FP16, plus baseline FP16 with loss scaling (factor 2048 resolves FP16 underflow). The text says the configurations amount to a 2092-run sweep [res:13]. Claims: FP16 needs scaling due to gradient underflow; unit scaling matches or slightly improves on baseline in almost all cases; no tuning is needed switching unit scaling to FP16; performance is not sensitive to residual scheme, running-mean or fixed are reasonable [res:13-15]. Fig. `fig:char_residual` caption [app:737]: (a) default scaling in regular models performs like fixed interpolation $\tau=0.5$; (b) running-mean is similar or better than fixed except 2-layer attention models (hypothesis: running mean puts too much weight on the first layer).
- **Table 2 `tab:bert_squad_results`** [res:21-60]: downstream SQuAD, mean over 15 runs (3 pretrainings x 5 fine-tunes per SQuAD version), ± = standard deviation across the 3 sub-group means. † published result from Devlin et al.; ‡ published result from Noune et al., "this model also adds an activation scale alongside the loss scale".

| Model | Method | Precision | v1.1 EM | v1.1 F1 | v2.0 EM | v2.0 F1 |
|---|---|---|---|---|---|---|
| Base | No Scaling † | FP32 | 80.8 | 88.5 | — | — |
| Base | Loss Scaling | FP16 | 80.55 (±0.16) | 88.19 (±0.16) | 73.36 (±0.27) | 76.47 (±0.23) |
| Base | Unit Scaling | FP16 | 79.96 (±0.31) | 87.86 (±0.44) | 72.31 (±0.60) | 75.70 (±0.53) |
| Base | Unit Scaling | FP8 | 80.15 (±0.18) | 88.04 (±0.12) | 72.28 (±0.02) | 75.67 (±0.01) |
| Large | No Scaling † | FP32 | 84.1 | 90.9 | 78.7 | 81.9 |
| Large | Loss Scaling | FP16 | 84.23 (±0.20) | 90.93 (±0.14) | 77.52 (±0.63) | 80.54 (±0.61) |
| Large | Loss Scaling ‡ | FP8 | 83.40 (±0.23) | 90.69 (±0.16) | — | — |
| Large | Unit Scaling | FP16 | 85.67 (±0.10) | 92.14 (±0.08) | 79.94 (±0.10) | 82.97 (±0.09) |
| Large | Unit Scaling | FP8 | 85.22 (±0.03) | 91.77 (±0.10) | 79.29 (±0.31) | 82.29 (±0.29) |

  Claims [res:69-76]: unit scaling attains the baseline's performance in FP16 without a loss scale sweep; differences are due to different effective optimiser step sizes (BERT$_\text{BASE}$ slightly below baseline, BERT$_\text{LARGE}$ slightly above); FP8 (matmul inputs quantised, E4 activations/weights, E5 gradients, vocabulary-embedding matmul excluded, simulated from FP16 with no hardware FP8) works with "no additional techniques"; "first time BERT$_\text{BASE}$ or BERT$_\text{LARGE}$ have been trained in either FP16 or FP8 without requiring a form of loss scaling". No additional hyperparameters swept for unit-scaled BERT or character LM relative to baselines [res:67].
- **Table A.4 `tab:char_results_test`** [app:679-693]: test BPC, 3 runs per LR, best LR by validation BPC, 95% CI $\pm0.010$, all PreNorm and 8 layers except as noted:

| Model | Regular FP32 | Unit scaling FP32 | Unit scaling FP16 |
|---|---|---|---|
| Attention (PostNorm) | 1.548 | 1.540 | 1.540 |
| Attention | 1.582 | 1.562 | 1.567 |
| Convolution | 1.625 | 1.620 | 1.622 |
| RNN (2 layers) | 1.674 | 1.677 | 1.673 |

- **Compute overhead** [disc:2]: FLOPs of unit-scaled BERT$_\text{LARGE}$ are 0.2% above baseline.
- **Base hyperparameters used.** Table A.3 `tab:char_hyperparameters` [app:643-677]: sequence length 256 characters; sequence mask 32 characters; batch size 2048 characters; training duration $2^{19}$ steps; LR decay half-life $2^{16}$ steps; Adam $(\beta_1,\beta_2)=(0.9,0.999)$; SGD momentum 0.9; vocabulary 5008 characters; hidden size 128; FFN size 512; depth $[2,8]$; attention heads 2; head size 64; relative positional frequency components 128 bases, period $[1\dots1024]$ characters; convolution kernel size 7, group size 16. Typical LR ranges (learning rates swept from a low value in steps of $\times2$ [app:610]): Regular SGD $2^{-8}\dots2^{-4}$; Regular Adam $2^{-12}\dots2^{-8}$; Unit SGD $2^{-14}\dots2^{-10}$; Unit Adam $2^{-8}\dots2^{-4}$. Table A.5 `tab:mask_hyperparameters` [app:695-732] (BERT, [base/large] or [phase 1/2]): sequence length [128, 384]; depth [12, 24]; hidden [768, 1024]; FFN [3072, 4096]; heads [12, 16]; head size 64; vocabulary 30400; total batch size [16320, 4080] seqs (phase 1/2); micro-batch [8, 2]; data-parallel count 4; gradient accumulation 510; training duration [28266, 8437] steps; learning rate [0.0045, 0.0015]; warmup [2827, 275] steps; LR decay linear; optimiser LAMB, $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-6}$, weight decay 0.01; weight init std 0.02 (unit scaling = n/a); loss scaling [512, 512, 32768, 128] (base phase 1/2, large phase 1/2; unit scaling = n/a). Mixed precision: all tensors and optimiser state in FP16 except Adam's/LAMB's second moment (FP32) [app:612, app:747]. Hardware: IPUs (Bow Pod$_{16}$ or IPU-POD16 Classic), 4-way model parallel x 4-way pipeline [app:753]. Seeds: 3 pretraining runs per model-method-format for BERT [res:22]; 3 runs per LR for Table A.4.
- **Related-work claims** [rel:4]: the reparameterisation implied by unit scaling is used by Jacot et al. (NTK) and exploited by Yang et al. (TP) for training-behaviour analysis; "Motivated by low-precision computation rather than training dynamics, unit scaling applies scaling factors locally ... but the effect on training hyperparameter scaling is similar."

## 8. Reference code pointers

- Demo repository `https://github.com/graphcore-research/unit-scaling-demo` (BERT-style experiments, a unit-scaled NanoGPT notebook) and PyTorch library `https://graphcore-research.github.io/unit-scaling` ("should be considered a definitive reference for unit scaling") [res:78-80].
- Code figures in the paper (exact text of the four files; the `projection.py` file shows only the `scaled` stub signature and comments):

`code/appendix.py` (Fig. `code:appendix`) [code:appendix.py:1-53]:
```python
class ScaledGrad(autograd.Function):
  @staticmethod
  def forward(ctx, X, alpha, beta):
    ctx.save_for_backward(
      tensor(beta, dtype=X.dtype))
    return alpha * X

  @staticmethod
  def backward(ctx, grad_Y):
    beta, = ctx.saved_tensors
    return beta * grad_Y, None, None

def scaled(X, alpha=1, beta=1):
  # Forward: Y = X * alpha
  # Backward: grad_X = grad_Y * beta
  return ScaledGrad.apply(X, alpha, beta)

def scaled_matmul(
  A, B, constrain_A=True, constrain_B=True,
):
  (m, k), (_, n) = A.shape, B.shape
  alpha = k ** -(1/2)
  beta_A = n ** -(1/2)
  beta_B = m ** -(1/2)

  if constrain_A and constrain_B:
    alpha = beta_A = beta_B = \
      (alpha * beta_A * beta_B) ** (1/3)
  elif constrain_A:
    alpha = beta_A = (alpha * beta_A) ** (1/2)
  elif constrain_B:
    alpha = beta_B = (alpha * beta_B) ** (1/2)

  A = scaled(A, beta=beta_A)
  B = scaled(B, beta=beta_B)
  return scaled(matmul(A, B), alpha)

def scaled_gelu(X):
  return 1.5876 * gelu(X)

class ScaledLayerNorm(nn.LayerNorm):
  def forward(self, x):
    beta = (
      np.prod(self.normalized_shape)
      / x.nelement()
    ) ** 0.5
    return nn.functional.layer_norm(
        x,
        self.normalized_shape,
        scaled(self.weight, beta=beta),
        scaled(self.bias, beta=beta),
        self.eps,
    )
```
`code/projection.py` (Fig. `code:main`, left) [code:projection.py:1-11]:
```python
def scaled(X, alpha=1, beta=1):
  #  Forward: Y = X * alpha
  # Backward: grad_X = grad_Y * beta

def scaled_projection(X, W):
  (b, _), (m, n) = X.shape, W.shape
  alpha = beta_X = (m * n) ** -(1/4)
  beta_W = b ** -(1/2)
  X = scaled(X, beta=beta_X)
  W = scaled(W, beta=beta_W)
  return scaled(matmul(X, W), alpha)
```
`code/ffn.py` (centre, unscaled) [code:ffn.py:1-16]:
```python
class FFN(nn.Module):
  def __init__(self, d, h):
    super().__init__()
    self.norm = LayerNorm(d)
    sigma = (d * h) ** -(1/4)
    self.W_1 = Parameter(
      randn(d, h) * sigma)
    self.W_2 = Parameter(
      randn(h, d) * sigma)

  def forward(self, X):
    Z = self.norm(X)
    Z = matmul(Z, self.W_1)
    Z = gelu(Z)
    Z = matmul(Z, self.W_2)
    return X + Z
```
`code/ffn_scaled.py` (right, scaled) [code:ffn_scaled.py:1-16]:
```python
class ScaledFFN(nn.Module):
  def __init__(self, d, h, tau):
    super().__init__()
    self.norm = ScaledLayerNorm(d)
    self.W1 = Parameter(randn(d, h))
    self.W2 = Parameter(randn(h, d))
    self.tau = tau

  def forward(self, X):
    a = (1 - self.tau) ** (1/2)
    b = self.tau ** (1/2)
    Z = self.norm(scaled(X, beta=b))
    Z = scaled_projection(Z, self.W1)
    Z = scaled_gelu(Z)
    Z = scaled_projection(Z, self.W2)
    return X * a + scaled(Z, b)
```
- Caption of `code:main` [us:89]: changes from unscaled to scaled FFN: (a) initialise weights with unit scale, (b) replace unscaled with scaled ops, (c) replace residual add with interpolation according to $\tau$, moving the backward pass scale as in Section 5.2 (`sec:scaling_strategy`). The left panel "implicitly constrains $\beta_X$".
- Code notes [app:563-571]: `scaled` "enables independent control of forward and backward pass scaling factors, and as such must be used with care"; `scaled_matmul` shows combining multiple constraints by geometric mean; `scaled_gelu` implements only fully constrained scaling "for brevity", where custom gradients are optional; `ScaledLayerNorm` uses the usual assumption: weights are cut-edges, activations are not.

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. **[VERIFIED] Sign missing in softmax_xent definition** [app:431]: table row writes $\mathrm{softmax\_xent}(x,t)=\log\mathrm{softmax}(x)_t$, but the text defines $\mathrm{softmax\_xent}(x,t)=-\log\mathrm{softmax}(x)_t$ [app:358] and the gradient formula [app:364-368] ($\frac{1-s}{s}$ at $i=t$, i.e. softmax minus one-hot) is that of the negative log. The scaling factors are unaffected.
2. **[VERIFIED] $\tau$ vs $\sqrt\tau$ in the residual-alignment derivation** [app:491]: the displayed left side is $\sqrt{1-\tau}\,\hat x+\tau\,\hat f(\hat x)$; the preceding requirement [app:487] and the right-hand side of the same line have $\sqrt\tau$. The subsequent equation [app:495] uses $\sqrt\tau$, so this is a typo.
3. **[VERIFIED] Interval endpoints in the "absolute range of normal values" are swapped** [app:45]: written $[2^{2^{E-1}},2^{2-2^{E-1}}]$, i.e. lower bound $2^{2^{E-1}}$ (e.g. $2^{16}$ for FP16) larger than the upper bound $2^{2-2^{E-1}}$ ($2^{-14}$). The two endpoints are right, their order is reversed; the stated log-space centre $2^1$ is then correct: $\frac12\left(2^{E-1}+2-2^{E-1}\right)=1$.
4. **[VERIFIED] Missing separator in the BERT embedding sum** [app:528]: $\mathrm{weighted\_add}(x_\text{word},x_\text{seg}x_\text{pos},\frac1{\sqrt3},\frac1{\sqrt3},\frac1{\sqrt3})$ has two operand slots but three weights; the text at [app:525] says three embeddings are combined, so it should read $x_\text{seg},x_\text{pos}$.
5. **[VERIFIED, minor numeric] Sigmoid $\alpha$ and GELU code constant.** Numerical integration of the paper's own definition (unit normal input, unit normal incoming gradient; $\alpha=1/\mathrm{std}(f(x))$, $\beta=1/\mathrm{rms}(f'(x))$) gives relu 1.712859/1.414214, gelu 1.700926/1.481114, tanh 1.592537/1.467414, sigmoid 4.801313/4.722646 (reviewer's quadrature agrees to these digits). All Table A.2 activation entries are reproduced to the printed digits except the two sigmoid entries, printed 4.802 and 4.722 vs 4.801 and 4.723 (last digit; consistent with the paper's statement that GELU, tanh and sigmoid were computed empirically by short programs [app:342], i.e. sampling noise). The code constant `scaled_gelu` $=1.5876$ [code:appendix.py:39] vs the constrained value $\sqrt{1.701\cdot1.481}=1.5872$ ($\sqrt{\alpha_\text{gelu}\beta_\text{gelu}}=1.58722$ from the exact values; the geometric mean of Table A.2's gelu factors, what `scaled_gelu`'s "fully constrained" comment implies [app:569]); differs in the 4th digit.
6. **[Not an error; reviewer check] Outlier SNR numbers match truncating quantisation** [app:74]: round-to-nearest INT8 does not reproduce them (our simulation gave about 6.0 and 54), but round-toward-zero (a float-to-int cast) with unit-normal values, scale $127/(3\times60)$, clip $\pm127$ and 4M samples gives SNR 2.11 (paper 2.03) and 14.83 at $127/60$ (paper 14.8); the "3 bins" claim also reproduces and FP8 E4 gives about $1.42\times10^3$ (paper $1.29\times10^3$). **[SUSPECTED]** only for the residual gaps 2.03 vs 2.11 and $1.29\times10^3$ vs $1.42\times10^3$; the paper does not state its rounding mode.
7. **[SUSPECTED] Proposition 5.1 is stated for "a first-order optimiser" in general** [us:39] but only proved for SGD and Adam with $\epsilon=0$ [app:114, app:170]. Reasoning: for Adam with $\epsilon>0$ the update is not invariant to a constant rescaling of the gradient by $\beta_i/\alpha$; weight decay and momentum variants are not addressed. The paper's wording at [us:42] ("We demonstrate this for SGD and Adam") is narrower than the statement.
8. **[SUSPECTED] Theorem 5.2 proof covers a single output and does not state the forward scale** [app:206, app:314]: the proof ends with "$\mathcal G$ represents a scaled op with $\beta_i=s(\mathrm{in}_i,\mathrm{out})$", without giving the graph's forward factor $\alpha$ (presumably $\prod_v\alpha_v$ over nodes) or treating multiple outputs, although ops are generalised to multiple outputs [app:209]. The notion of "cut-edge" in the theorem statement ([us:52], graph-level bridge) and in the proof's $\mathcal E^{\text{cut}(a,b)}$ ([app:276], bridge separating two heads) are used interchangeably in Case 1/Case 2 [app:297-299] without an explicit equivalence.
9. **[SUSPECTED] The text of the softmax scaling is an assumption, not a derivation** [app:346-350]: "output ... is uniformly $1/s$" with zero variance, yet a softmax over iid normal logits has non-zero variance (the paper acknowledges "some variance across output elements ... small enough to ignore"). The factor $\alpha=s$ and $\beta=s$ are therefore stated for this approximation; $\beta=s$ is "found through empirical analysis" [app:354] with no value shown.

### 9b. Discrepancies between this paper and our files

No dedicated note exists for this paper, and `tests/references.py` does not record any rule from it (its only mention of unit scaling is u-µP, `tests/references.py:31-36`). Compared against `docs/research/u_mup.md` (which restates parts of this paper) and `docs/research/munit_scaling.md`.

1. Agreement: `docs/research/u_mup.md:77-79` (matmul $\alpha=1/\sqrt{\text{fan-in}}$, $\beta_x=1/\sqrt{\text{fan-out}}$, $\beta_w=1/\sqrt{\text{batch}}$) matches Table A.2 [app:401] ($m=$fan-in, $n=$fan-out, $b$=batch). `docs/research/u_mup.md:92` (softmax_xent $\alpha=1$, $\beta=s/\sqrt{s-1}$) matches [app:432]. `docs/research/u_mup.md:108` ("Unit Scaling (2023) used geometric mean of fwd/bwd") matches [us:68].
2. `docs/research/u_mup.md:91` attributes the delayed residual-multiplier backward application to "Unit Scaling Fig. 3c". In this TeX the construct is the $\mathrm{id}^*$ rewrite at [us:108] and the right-hand code panel `ffn_scaled.py` of the figure labelled `code:main` [us:79-91]. Figure numbers are not in the TeX; the third figure by order of appearance is `code:main` (after `fig:illustration` [intro:7] and `fig:signal_to_noise` [bg:1]), which is consistent with "Fig. 3c" if the three minipages are panels a-c.
3. `docs/research/u_mup.md:89` writes the residual merge as $a=\tau/\sqrt{\tau^2+1}$, $b=1/\sqrt{\tau^2+1}$ (u-µP's parameterisation); this paper's $\tau$ has a different meaning: fixed($\tau$) has branch weight $\sqrt\tau$ and skip weight $\sqrt{1-\tau}$ [us:104]. Same symbol, different parameterisation; not an error in our file, but a reading hazard when mixing the two papers.
4. `docs/research/munit_scaling.md:167` ("Unit Scaling (original) diverges early at 7B FP8 while μS converges") is a claim of the µnit Scaling paper (`references/papers/munit/example_paper.tex:680-689`), not of this paper; this paper contains no experiment above BERT$_\text{LARGE}$ and no claim about scale.
5. `docs/research/munit_scaling.md:131-134` states µS "uses a single 1/sqrt(fan_in) for both passes (simplest valid choice under the cut-edge rule; no separate grad_x = 1/sqrt(fan_out))". In this paper the unconstrained $\beta_X=n^{-1/2}$ is distinct from $\alpha=m^{-1/2}$ and the constrained choice is the geometric mean $(mn)^{-1/4}$ for both [us:143]; µS's $m^{-1/2}$ for both is neither the paper's unconstrained values nor its geometric mean. Consistent with the note's description of µS as a different policy, but not something this paper prescribes.
