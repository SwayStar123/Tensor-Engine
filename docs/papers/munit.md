# µnit Scaling: Simple and Scalable FP8 LLM Training
arXiv 2502.05967v3 · Saaketh Narayan, Abhay Gupta, Mansheej Paul, Davis Blalock · source: references/papers/munit/example_paper.tex (single file; `00README.json` lists it as the only `toplevel` source, no `\input`s; the `.bib`/`.bst` are marked `ignore`)

Anchor convention: `[tex:N]` = `example_paper.tex:N` (relative to `references/papers/munit/`). Table/figure numbers are the order of appearance in the TeX (the paper has no explicit numbers in the source; the `\label` is given as well). The paper writes µ (micro sign) for μ; "µS" = µnit Scaling, "US" = Unit Scaling, "SP" = standard parametrization.

## 1. Scope and setting

- Architecture: decoder-only transformer, multi-head attention, GELU activation. µS uses Res-Post-LayerNorm placement (LayerNorm is the last op of each residual branch) [tex:176, tex:300-301, tex:405]. SP baselines use Pre-LayerNorm [tex:405]. Activation: GELU for all µS models, chosen for lower final training loss though ReLU has less FP8 underflow [tex:718].
- Optimizer: Lion with fully decoupled weight decay, cosine schedule decaying to 10% of max LR [tex:405]. Lion is argued to be "Adam-like" for hyperparameter transfer (Appendix, `subsec:lion`, [tex:657-678]). The transfer rules are stated for "Adam-like" optimizers [tex:352, tex:377].
- Scaling axes: width (hyperparameter transfer of $\eta$ and $\lambda$ from base width 256 to 8192 in 4-layer models, and to 5120 in 1B-13B models) [tex:405-409, tex:504]. Depth is handled by the residual coefficient $\tau$ chosen from a sweep (Appendix `subsec:residual-modification`), not by a transfer rule [tex:646]. Batch size and duration are not studied.
- Precision: FP8 for all hidden linear layers (E4M3 weights and activations, E5M2 gradients, clip to FP8 max before cast); embedding table and LM head stay BF16 [tex:179]. No dynamic scale factors [tex:150, tex:504].
- Proved vs empirical: one proposition on softmax attention output variance (first-order Taylor approximation, iid assumptions) [tex:194]; the LR rule is derived from the abc-equivalence of Yang et al. (TP5) [tex:334-362]; everything else (residual coefficient $\tau$, norm placement, weight decay constant, FP8 results) is empirical.

## 2. Notation and definitions

- $\eta$ learning rate, $\lambda$ weight decay, $\tau$ residual coefficient [tex:393]. $d_\text{base}$ base model width, $d_\text{new}$ new width, $d_\text{model}$ model width [tex:180, tex:332, tex:364]. $\eta^*_\text{base},\lambda^*_\text{base}$ optimal base-model hyperparameters; $\eta^*_\text{new},\lambda^*_\text{new}$ transferred values [tex:364, tex:456-457].
- fan_in: contraction dimension of a linear layer [tex:573].
- Hidden layer definition (Eqs. `eq:weight_init`, `eq:hidden_layer`, `eq:weight_update`) [tex:334-351]:
$$\mathbf W_0\sim\mathcal N(0,b^2),\qquad \mathbf Y=a\cdot\mathbf X\mathbf W_t,\qquad \mathbf W_{t+1}=\mathbf W_t+c\cdot\mathbf\Phi_t(\nabla\mathcal L_0,\dots,\nabla\mathcal L_t).$$
$b^2$ = init variance, $c$ = learning rate, $a$ = output multiplier, $\mathbf X,\mathbf Y$ input/output activation matrices, $t$ time step, $\mathbf\Phi_t$ the weight update given prior gradients [tex:334]. The paper attributes this setup to Yang et al. (TP5) Appendix J.2.1 and to u-µP [tex:334].
- abc-equivalence (Eq. `eq:ABC_equivalence`) [tex:352-356]: under Adam-like optimizers the layer output is invariant to any $\theta>0$ applied as
$$a\leftarrow a\theta,\qquad b\leftarrow b/\theta,\qquad c\leftarrow c/\theta.$$
- Softmax notation in Proposition 1 [tex:195-196]: $\mathbf x\in\mathbb R^k$, $\mathbf V\in\mathbb R^{k\times m}$, $\mathbf s\triangleq\mathrm{softmax}(\mathbf x)$, $\mathbf a\triangleq\mathbf s^T\mathbf V$, $\sigma_\mathbf a^2\triangleq\mathrm{Var}[\mathbf a]$; $\mathbf n$ = vector of numerators $e^{x_i}$, $\mathbf d$ = denominators $\sum_j e^{x_j}$ so $\mathbf s=\mathbf n/\mathbf d$ [tex:199]. $\me$ is `\mathrm{e}` (preamble, tex:62).
- Standard attention (Eq. `eq:standard_attn`) [tex:190-193]: $\text{Attention}(\mathbf Q,\mathbf K,\mathbf V)=\text{softmax}\!\left(\frac{\mathbf Q\mathbf K^T}{\sqrt d}\right)\mathbf V$.
- Residual schemes (Eqs. `eq:res-mod-standard`, `eq:res-mod-fixed`, `eq:res-mod-running-mean`) [tex:307-318]:
$$\text{standard}: x_{l+1}=x_l+f(x_l)$$
$$\text{fixed}(\tau): x_{l+1}=\sqrt{1-\tau}\cdot x_l+\sqrt{\tau}\cdot f(x_l)$$
$$\text{running-mean}: x_{l+1}=\sqrt{\tfrac{l}{l+1}}\cdot x_l+\sqrt{\tfrac{1}{l+1}}\cdot f(x_l)$$
  Weights $a,b$ of skip and branch satisfy $a^2+b^2=1$ [tex:305]. The paper attributes both weighted schemes to Unit Scaling [tex:305].
- GEMM (Eq. `eq:gemm-eq`) [tex:520-523]: $\mathbf C\leftarrow\alpha\mathbf A\mathbf B+\beta\mathbf C$; the paper uses $\alpha=\frac1{\sqrt{\text{fan\_in}}}$ in hidden linear layers' GEMM calls [tex:519].

## 3. Assumptions

- Proposition 1 [tex:196]: logits $x_i$ iid $\mathcal N(0,1)$; entries $V_{ij}$ independent with mean 0 and variance 1; first-order Taylor (delta-method) approximation of the ratio $\mathbf n/\mathbf d$ [tex:208]; $k\gg1$.
- Square-root softmax variance preservation [tex:231-242]: variance of a sum with coefficients $\mathbf c$ is $\sum_ic_i^2\mathrm{Var}[X_i]$ if all $X_i$ are independent; $v_i=1$.
- Appendix requirements (the "relaxed" unit-variance constraints) [tex:561-567]: (1) each residual branch has exactly unit variance; (2) weight tensors have unit variance at initialization; (3) linear layer outputs have unit variance at initialization, assuming iid unit-variance inputs; (4) weight updates should preserve weight and activation variances "to the extent that this is possible without significant overhead". The paper says the last three mirror Unit Scaling and the first is stronger [tex:568].
- Hyperparameter transfer rules assume an Adam-like optimizer [tex:352]; weight decay is "fully decoupled" and its constancy in width is an empirical claim [tex:407-409, tex:581].
- Value tokens in real text are correlated (repeated tokens), which breaks the independence assumption of the attention analysis [tex:257-262].

## 4. Rules / parameterization tables

### 4.1 Table 1 `modifications_table`: components of the µS training scheme [tex:168-184]

Caption [tex:169]: modifications to standard decoder-only transformer training; deeper explanation in Appendix `subsec:why-modifications`.

| Modification [row line] | Description |
|---|---|
| Linear layer scaling factors [175] | $\frac1{\sqrt{\text{fan\_in}}}$ static scaling factor applied in *both* forward and backward pass. The final LM head uses a multiplier of $\frac1{\text{fan\_in}}$ instead, in line with µP. |
| Res-Post-LayerNorm [176] | LayerNorm is the last operation in each residual branch instead of the first. |
| "Fixed" residual modification [177] | Use a fixed constant $\tau$ to make residuals variance-preserving, according to Eq. `eq:res-mod-fixed`. |
| Unit variance initialization [178] | All linear layer weights initialized with variance 1. |
| FP8 hidden layers [179] | Use FP8E4M3 for weights and activations, FP8E5M2 for gradients. Before casting, clip BF16 values to FP8 dtype max. Keep embedding table and LM head in BF16. |
| Learning rate ($\eta$) scaling [180] | Optimal $\eta$ stays constant for input and output layers, but is scaled by $\frac{\sqrt{d_\text{base}}}{\sqrt{d_\text{model}}}$ for all hidden layers, when transferring from a base model with width $d_\text{base}$. |
| Weight decay ($\lambda$) scaling [181] | With fully decoupled weight decay, optimal $\lambda$ stays constant for all layers with increasing width. |

### 4.2 Table 2 `µS_table`: µS scaling rules [tex:366-380]

Caption [tex:368]: "To transfer hyperparameters across model widths with µS, initialize layers, scale their outputs, and modify their learning rates as shown here." The LR row is labelled "Adam-like LR".

| Row [line] | Input Layer | Final Layer | Hidden Layers |
|---|---|---|---|
| Init. Var. [375] | 1 | 1 | 1 |
| Output Mult. [376] | 1 | $1/\text{fan\_in}$ | $1/\sqrt{\text{fan\_in}}$ |
| Adam-like LR [377] | 1 | 1 | $1/\sqrt{\text{fan\_in}}$ |

Text accompanying the table [tex:364]: "in practice" µS keeps $\eta^*_\text{new}$ constant for the embedding table, all LayerNorm parameters, and the LM head; only hidden layers change, with
$$\eta^*_\text{new}=\eta^*_\text{base}\frac{\sqrt{d_\text{base}}}{\sqrt{d_\text{new}}}.$$
The table has no LayerNorm column; LayerNorm parameters are covered only by this sentence.

### 4.3 Transfer rules used for the 1B-13B runs [tex:453-458]

Base width $d_\text{base}=256$; $\eta,\lambda$ swept on small models, then transferred to width $d_\text{new}$:

- **SP**, all layers: $\eta^*_\text{new}=\eta^*_\text{base}\frac{d_\text{base}}{d_\text{new}}$, $\ \lambda^*_\text{new}=0.5\,\lambda^*_\text{base}$ [tex:456].
- **µS**, hidden layers: $\eta^*_\text{new}=\eta^*_\text{base}\frac{\sqrt{d_\text{base}}}{\sqrt{d_\text{new}}}$, $\ \lambda^*_\text{new}=\lambda^*_\text{base}$; other layers: $\eta^*_\text{new}=\eta^*_\text{base}$, $\ \lambda^*_\text{new}=\lambda^*_\text{base}$ [tex:457].

### 4.4 Table 3 `hparams_table`: required hyperparameters per scheme [tex:384-399]

Caption [tex:385]: hyperparameters used in practice to train transformer models under various schemes.

| Scheme [line] | # Hparams | Hparams |
|---|---|---|
| µS (ours) [393] | 3 | $\eta,\lambda,\tau$ |
| SP [394] | 3 | $\eta,\lambda,\sigma_\text{init}$ |
| µP [395] | 6 | $\eta,\lambda,\sigma_\text{init},\alpha_\text{res},\alpha_\text{attn},\alpha_\text{out}$ |
| u-µP [396] | 7 | $\eta,\lambda,\alpha_\text{ffn-act},\alpha_\text{attn-softmax},\alpha_\text{res},\alpha_\text{res-attn-ratio},\alpha_\text{loss-softmax}$ |

### 4.5 Table 4 `model-config-table`: large-model configurations [tex:423-440]

Caption [tex:424]: only µS models use the residual coefficient $\tau$, "dictated by model depth using results in Appendix `subsec:residual-modification`". "TPR" = tokens per parameter (column header; not otherwise defined).

| Model [line] | Params | Tokens | TPR | Steps | Batch Sz. | Seq. Len. | Width | Depth | # Heads | $\tau$ |
|---|---|---|---|---|---|---|---|---|---|---|
| 1B [432] | 1.6B | 31.5B | 19.4 | 7.5k | 1024 | 4096 | 2048 | 24 | 16 | 0.3 |
| 3B [433] | 3.0B | 62.9B | 20.8 | 15k | 1024 | 4096 | 2560 | 32 | 20 | 0.3 |
| 7B [434] | 7.3B | 140.0B | 19.3 | 16.7k | 2048 | 4096 | 4096 | 32 | 32 | 0.3 |
| 13B [435] | 13.6B | 260.1B | 19.1 | 31k | 2048 | 4096 | 5120 | 40 | 40 | 0.2 |

Other $\tau$ values: 0.4 for the four-layer width-transfer models [tex:407]; 0.1 for the 100-layer residual-scheme comparison (Fig. `res-mod-runs`) [tex:326].

### 4.6 Table 6 `modifications_schemes`: µS components vs other schemes [tex:597-613]

Caption [tex:598]: µS components have commonalities and differences with existing schemes; µS is "the only one which combines scalable, complete FP8 LLM training with hyperparameter transfer".

| µS Component [line] | µP | Unit Scaling | u-µP |
|---|---|---|---|
| Linear layer scaling factors [604] | Not used | Used, but can be different in forward and backward pass. | Used |
| Res-Post-LayerNorm [605] | Not used | Not used | Not used |
| "Fixed" residual modification [606] | Not used | Proposed | Not used |
| Unit variance initialization [607] | Not used | Used | Used |
| FP8 hidden layers [608] | Not used | Used, but not at scale | Used, but restricted only to some layers |
| Learning rate ($\eta$) scaling [609] | Used | Not used | Used |
| Weight decay ($\lambda$) scaling [610] | Not used | Not used | Used |

### 4.7 Residual coefficient $\tau$ vs depth

The relationship is only given as a plot (Fig. `optimal-res-coeff-depth`, `figures/optimal_residual_coefficients.png`, [tex:648-654]); the text says $\tau^*$ "decreases as network depth increases", is consistent across widths, and "can be coarsely swept" [tex:646]. No formula in the TeX. The values actually used are in Table 4 and [tex:407].

### 4.8 Square-root softmax attention (Eq. `eq:sqrt_softmax_attn`) [tex:244-247]

$$\text{Attention}(\mathbf Q,\mathbf K,\mathbf V)=\sqrt{\text{softmax}\!\left(\frac{\mathbf Q\mathbf K^T}{\sqrt{d_k}}\right)}\,\mathbf V.$$
Presented as a fix for independent value tokens [tex:243]; the paper's chosen remedy for real data is Res-Post-LayerNorm instead (Section 6). Table 1 does not list square-root softmax as a µS component and the paper does not say µS models use it.

## 5. Theorems, lemmas, propositions

### Proposition 1 `proof:attn-output-variance` [tex:194-197]

Statement: suppose $\mathbf x\in\mathbb R^k$, $\mathbf V\in\mathbb R^{k\times m}$; $\mathbf s\triangleq\mathrm{softmax}(\mathbf x)$, $\mathbf a\triangleq\mathbf s^T\mathbf V$, $\sigma_\mathbf a^2\triangleq\mathrm{Var}[\mathbf a]$. Assume each $x_i\overset{\text{iid}}{\sim}\mathcal N(0,1)$ and entries $V_{ij}$ independent with $\mu_\mathbf V\triangleq E[\mathbf V]=0$, $\sigma_\mathbf V^2\triangleq\mathrm{Var}[\mathbf V]=1$. Then, up to a first-order Taylor approximation, $\sigma_\mathbf a^2\propto\frac1k$ for $k\gg1$.

Proof (as in the paper) [tex:198-228]:
$$\mu_\mathbf n=e^{1/2},\ \sigma_\mathbf n^2=e(e-1),\quad \mu_\mathbf d=ke^{1/2},\ \sigma_\mathbf d^2=ke(e-1),\quad \mathrm{Cov}[\mathbf n,\mathbf d]=\sigma_\mathbf n^2=e(e-1)\quad(\texttt{eq:softmax-dist-properties})$$
$$\mu_\mathbf s=\mathrm E\!\left[\tfrac{\mathbf n}{\mathbf d}\right]=\tfrac{\mu_\mathbf n}{\mu_\mathbf d}=\tfrac1k\quad(\texttt{eq:softmax-mean};\ \text{"holds exactly" since entries are positive and sum to 1})$$
$$\sigma_\mathbf s^2=\mathrm{Var}\!\left[\tfrac{\mathbf n}{\mathbf d}\right]\approx\frac{\sigma_\mathbf n^2}{\mu_\mathbf d^2}+\frac{\mu_\mathbf n^2\sigma_\mathbf d^2}{\mu_\mathbf d^4}-2\frac{\mu_\mathbf n\mathrm{Cov}[\mathbf n,\mathbf d]}{\mu_\mathbf d^3}=\frac{e-1}{k^2}-\frac{e-1}{k^3}$$
$$\mu_\mathbf a=\sum_{i=1}^k\mu_\mathbf s\mu_\mathbf V=0,\qquad \sigma_\mathbf a^2=\sum_{i=1}^k\left(\sigma_\mathbf s^2\sigma_\mathbf V^2+\sigma_\mathbf s^2\mu_\mathbf V^2+\sigma_\mathbf V^2\mu_\mathbf s^2\right)=\frac ek-\frac{e-1}{k^2}.$$
"The first term dominates for large $k$ and so $\sigma_\mathbf a^2\sim\frac1k$." Uses: lognormal moments of $e^{x_i}$, the first-order ratio moment approximation (cited as `statisticalInference`, [tex:208]), independence of $\mathbf V$ entries.

Consequence stated [tex:229]: in causal attention, the row for a token at position $k$ has length $k$, so output variance is inversely related to $k$; later tokens have smaller variance.

### Appendix `subsec:softmax-covariance`: $\mathrm{Cov}[\mathbf n,\mathbf d]=\mathrm{Var}[\mathbf n]$ [tex:617-640]

Because $d=\sum n_i$, $\mu_\mathbf d=k\mu_\mathbf n$; expanding, $\mathrm{Cov}[\mathbf n,\mathbf d]=\mathrm E[(n_i-\mu_\mathbf n)^2]+\sum_{j\ne i}\mathrm E[(n_i-\mu_\mathbf n)(n_j-\mu_\mathbf n)]$; the cross terms vanish by independence of the $n_j=e^{x_j}$.

### Unnumbered result: square-root softmax is variance-preserving for independent values [tex:231-243]

With $\mathbf a(k)$ the output over length $k$: $\mathrm{Var}[\sum_ic_iX_i]=\sum_ic_i^2\mathrm{Var}[X_i]=\mathbf c^T\mathbf v$ (equality if $X_i$ independent), $v_i=\mathrm{Var}[X_i]$. If $v_i=1$ the paper writes $\sigma^2_{\mathbf a(k)}=\|\mathbf c\|_2$ [tex:237]. Setting $c_i=\sqrt{s_i}$ the paper writes $\sigma^2_{\mathbf a(k)}=\|\mathbf c\|_2=\sqrt{\sum_ic_i^2}=\sqrt{\sum_is_i}=1$ [tex:241].

## 6. Derivation logic / heuristics

1. Goal: unit variance of all weight and activation tensors for FP8 representability, relaxed to the four requirements in Section 3 (full exact unit variance would need extra normalization ops) [tex:561-567].
2. Unit-variance init + linear scaling [tex:572-573]: with unit-variance weights and iid standard normal inputs, the outputs have variance of order fan_in (the paper writes "$\chi^2$ random variables with $k$ degrees of freedom", mean fan_in and variance $2\,\text{fan\_in}$), violating requirement (3). The usual fix, initializing with $1/\sqrt{\text{fan\_in}}$, violates requirement (2). Following Unit Scaling, reconcile by scaling the outputs down by $\sqrt{\text{fan\_in}}$ at runtime inside the GEMM call (an extra multiply "essentially free", fused in Hopper `wgmma`).
3. LR scaling [tex:352-362, tex:576]: µP hidden layer has $a=1$, $b=\frac1{\sqrt{\text{fan\_in}}}$, $c=\frac1{\text{fan\_in}}$. Apply the abc-equivalence with $\theta=\frac1{\sqrt{\text{fan\_in}}}$ (Eq. `eq:µS_equivalence`):
$$a=\frac1{\sqrt{\text{fan\_in}}},\qquad b=1,\qquad c=\frac1{\sqrt{\text{fan\_in}}}.$$
   $a=\frac1{\sqrt{\text{fan\_in}}}$ and $b=1$ are exactly the output multiplier and unit init Unit Scaling requires, so the hidden LR scales as $\frac1{\sqrt{\text{fan\_in}}}$. Appendix [tex:576]: since init variance is fixed to 1 and the output scaling to $\text{fan\_in}^{-1/2}$, the LR scale $\text{fan\_in}^{-1/2}$ "is uniquely determined", implying a factor $\frac{\sqrt{d_\text{base}}}{\sqrt{d_\text{new}}}$ when fan_in goes from $d_\text{base}$ to $d_\text{new}$. The paper does not write the derivation for input and final layers; Table 2 gives their entries.
4. Weight decay [tex:581]: decoupled weight decay "amounts to multiplying weights by a constant $1-\lambda$, $0<=\lambda<1$ during each update", with "the same semantics across model widths", so no scaling. Also stated: "µP does not give a theoretical basis for $\lambda$ transfer over width" [tex:407].
5. Attention variance [tex:188-248]: Proposition 1 gives $\sigma_\mathbf a^2\sim1/k$; square-root softmax fixes this for independent values; in real text, correlated value tokens make the output variance higher than predicted (standard attention decays more slowly; square-root attention's $\sigma$ increases with position instead). Conclusion [tex:248, tex:300-301, tex:590]: neither attention variant gives a consistent scale; since the variance collapse is input-dependent, use a runtime normalization, and place it at the end of each residual branch (Res-Post-LayerNorm), chosen because it adds no extra operations, normalizes both the stream's token embeddings and their updates, is consistent with prior work, and worked in ablations.
6. Residual stream [tex:305, tex:588]: replace summation by weighted summation with $a^2+b^2=1$; two schemes from Unit Scaling compared, fixed wins empirically; $\tau$ set from depth by a sweep. Rationale for decreasing $\tau^*$ with depth [tex:646]: "the contribution of each residual branch exponentially decays with depth, a lower $\tau$ ensures a lower rate of decay".
7. Lion as Adam-like (Appendix `subsec:lion`) [tex:659-678]. Both Adam and Lion are written as
$$\theta_{t+1}=\theta_t-\eta\frac{\beta_1m_t+(1-\beta_1)g_t}{\sqrt{s_t}}\quad(\texttt{eq:adam-like-update})$$
$$s_t^\text{Adam}=\beta_2v_t+(1-\beta_2)g_t^2+\epsilon\quad(\texttt{eq:adam-second-moment})$$
$$s_t^\text{Lion}=c_t^2=\beta_1^2m_t^2+2\beta_1(1-\beta_1)m_tg_t+(1-\beta_1)^2g_t^2\quad(\texttt{eq:lion-second-moment})$$
   For Lion this follows by "expressing $\text{sign}(c_t)$ as $c_t/c_t^2$" [tex:666] (as printed). The paper concludes the coordinatewise-normalized results of TP5 Appendix J.1.3 apply to both, "justifying" Lion as Adam-like [tex:659, tex:678].

## 7. Empirical claims

- **Fig. 1 `methods-comparison-table`** [tex:141-146]: comparison table of low-precision methods (an image, `figures/LP_methods_table.png`); claims µS is the only one with no dynamic scaling, few hyperparameters, FP8 in all hidden layers, and easier quantization for inference.
- **Fig. 2 `attn-output-variance`** [tex:250-255]: attention output $\sigma$ vs sequence position; standard attention decreases both in iid-value simulation and in training; square-root attention is constant in simulation but increases in training.
- **Fig. 3 `values-cossim`** [tex:259-265]: value tokens in text are more correlated (cosine similarity) than iid $\mathcal N(0,1)$ tokens.
- **Fig. 4 `combined_respostln`** [tex:267-298]: (a) Pre-LN vs Res-Post-LN diagram; (b) 100-layer models: µS with Res-Post-LN nearly matches SP with Pre-LN; (c) 100-layer models: Res-Post-LN converges better than Pre-LN under µS.
- **Fig. 5 `res-mod-runs`** [tex:322-328]: for deep transformers, fixed ($\tau=0.1$) beats running-mean, and both beat standard residual.
- **Hyperparameter transfer (Fig. 6 `hparam_transfer`)** [tex:405-417]: 4-layer decoder-only LLMs, widths 256 to 8192, SP (Pre-LN, BF16 and FP8 via TransformerEngine) and µS (Res-Post-LN, BF16 and FP8), base width 256, 10,000 steps, global batch 64, sequence length 1024 (655M tokens), Lion with fully decoupled weight decay, cosine to 10%; $\eta$ and $\lambda$ jointly swept over powers of 2; $\tau=0.4$. Claim: µS has stable $\eta^*$ and $\lambda^*$ from 256 to 8192; SP's $\eta^*$ decreases as the inverse of width; $\lambda^*$ is relatively stable for both, µS most consistent. No seed count or numeric optimum is given in the TeX.
- **Large runs (Table 4, Fig. 7 `big_runs_loss_curves`)** [tex:419-448, tex:450-458, tex:504-506]: 1B, 3B, 7B, 13B at about 20 tokens per parameter, SP and µS in BF16 and FP8. Claim: µS trains stably in FP8 at all sizes, final loss close to BF16 and SP; SP FP8 with TransformerEngine had frequent loss spikes and did not converge at 13B (different $\lambda$ values tried, no help). 20x width transfer (256 to 5120), "$\sim$400x fewer FLOPs per run" [tex:504]. Final loss is averaged over the last 41.9M tokens [tex:462].
- **Table 5 `model-evals-table`** [tex:464-502]: Final Train Loss row [tex:479], columns (1B SP BF16, FP8; µS BF16, FP8 ... 13B):

| | 1B SP BF16 | 1B SP FP8 | 1B µS BF16 | 1B µS FP8 | 3B SP BF16 | 3B SP FP8 | 3B µS BF16 | 3B µS FP8 |
|---|---|---|---|---|---|---|---|---|
| Final Train Loss | 2.590 | 2.588 | 2.580 | 2.590 | 2.399 | 2.400 | 2.381 | 2.390 |

| | 7B SP BF16 | 7B SP FP8 | 7B µS BF16 | 7B µS FP8 | 13B SP BF16 | 13B SP FP8* | 13B µS BF16 | 13B µS FP8 |
|---|---|---|---|---|---|---|---|---|
| Final Train Loss | 2.228 | 2.231 | 2.216 | 2.226 | 2.112 | 2.211 | 2.108 | 2.119 |

  The remaining 16 rows are Databricks Model Gauntlet task accuracies (ARC Easy, Jeopardy, SQuAD, HellaSwag, BIG-bench Wikidata QA, WinoGrande, OpenBookQA, PIQA, TriviaQA, Winograd, LAMBADA, CoQA, ARC Challenge, COPA, BIG-bench Operators, GSM8K) at [tex:481-496], not transcribed here; the bold best-per-row marks in the source are dropped here; the caption claims µS has equal or better quality than SP and the asterisked 13B SP FP8 failed to converge [tex:465].
- **Fig. 8 `mus-fp8-training-speedup`** [tex:508-517]: on 64 H100s, FP8 with µS is 25-33% faster than BF16 and 1-6% faster than FP8 with TransformerEngine, using operator fusion and static scaling; TE's fused LayerNorm-Linear modules not used for equal comparison. Fused Triton kernel for clip + FP8 cast + transpose [tex:526].
- **Appendix `subsec:residual-modification`, Fig. 9 `optimal-res-coeff-depth`** [tex:644-654]: joint sweep of $\tau,\eta,\lambda$ for widths 256, 512, 1024, 2048 and depths 20, 40, 60, 80, 100; each model 10.5B tokens, global batch 256, sequence length 4096; optimal subset = final cross-entropy loss (averaged over the last 10 steps, 10.5M tokens) within 0.25% of optimum. Claim: $\tau^*$ decreases with depth, consistent across widths.
- **Appendix `subsec:convergence-scaling`, Fig. 10** [tex:680-689]: at 7B in FP8, Unit Scaling diverges early, µS converges smoothly; no final US runs were done at 1B-13B.
- **Appendix `subsec:activation-outliers`, `activation-distributions` (figure number ambiguous: afterpage blocks with ContinuedFloat, caption at tex:806)** [tex:691-695, tex:721-811]: activation distributions (32,768 tokens, every 10th layer, FP8 final models) show SP models have outliers in attention and FFN block inputs while µS models do not; the paper notes Pre-LN SP models normalize the stream before subsequent operations [tex:693].
- **Appendix `subsec:activation-functions`, Figs. `act-fn-underflow-dist` and `training-act-fn-underflow`** [tex:697-718]: FP8 (E4M3) underflow fraction (fraction flushed to 0 in BF16 to FP8 cast): during unit-scaled 4-layer training, FFN down-projection inputs reach up to 30% underflow with GELU, up to 7% with SiLU, max 0.04% with ReLU; GELU and SiLU models have about twice the low-precision convergence error of ReLU; GELU still gives lower final loss, so µS uses GELU.
- Intro claims [tex:148, tex:152]: hyperparameter transfer of $\eta$ and $\lambda$ to models up to 20x larger widths; in u-µP with "critical matmuls" (attention out projection, FFN down projection) kept in BF16, 41.7% of hidden linear layer FLOPs are not FP8 for a conventional transformer with MLP expansion ratio 4; abstract: quality equal to higher-precision baselines while training up to 33% faster [tex:130].

## 8. Reference code pointers

- Training stack named: Databricks MosaicML LLMFoundry, Composer, Streaming (citations `foundry`, `composer`, `streaming`) [tex:405]; NVIDIA TransformerEngine [tex:150, tex:510]; Triton kernel for fused clip/cast/transpose [tex:526]; `cublasLtMatmul()` for FP8 GEMMs [tex:524]; FlexAttention for square-root softmax [tex:243]. No repository URL is given in the TeX.
- No code or pseudocode in the paper.

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. **[VERIFIED] Variance written as $\|\mathbf c\|_2$ instead of $\|\mathbf c\|_2^2$** [tex:237, tex:241]. The preceding line gives $\mathrm{Var}=\mathbf c^T\mathbf v=\sum c_i^2$ [tex:234], which for $v_i=1$ is $\|\mathbf c\|_2^2$. The chain at [tex:241] then writes $\|\mathbf c\|_2=\sqrt{\sum c_i^2}$, whose value 1 is right only because $\sum s_i=1$; the variance is $\sum c_i^2$, not its square root. Harmless numerically.
2. **[VERIFIED] "$\chi^2$ with $k$ degrees of freedom" for the unit-weight linear output** [tex:573]. For $y=\sum_{i=1}^kx_iw_i$ with $x_i,w_i$ iid $\mathcal N(0,1)$, $\mathrm E[x_iw_i]=0$ and $\mathrm{Var}[x_iw_i]=1$, so $\mathrm E[y]=0$ and $\mathrm{Var}[y]=k$. A $\chi^2_k$ variable (mean $k$, variance $2k$) is $\sum x_i^2$, a different quantity. The TeX sentence is itself garbled as printed: "This has a mean and variance of fan_in and variance of 2* fan_in" [tex:573]. The conclusion (variance of order fan_in, so the output must be scaled by $1/\sqrt{\text{fan\_in}}$) is unaffected.
3. **[VERIFIED] Sign-vs-second-moment identity for Lion** [tex:666]: "expressing $\text{sign}(c_t)$ as $c_t/c_t^2$" is not an identity; $\text{sign}(c)=c/\sqrt{c^2}=c/|c|$, while Eq. `eq:adam-like-update` divides by $\sqrt{s_t}$ with $s_t^\text{Lion}=c_t^2$ [tex:662, tex:674], which is $c/|c|$. So Eqs. `eq:adam-like-update` and `eq:lion-second-moment` are consistent, and the prose at tex:666 is the typo (missing square root).
4. **[SUSPECTED] The shared update form conflates the two optimizers' numerators** [tex:661-664, tex:669, tex:674]. Eq. `eq:adam-like-update` is claimed for both Adam and Lion with numerator $\beta_1m_t+(1-\beta_1)g_t$, and $s_t^\text{Lion}$ is then exactly the square of that numerator; but $m_t$, $v_t$ and $\beta_1,\beta_2$ are never defined, and for Adam the momentum $m_t$ itself (not an interpolation of $m_t$ and $g_t$) is the usual numerator. Reasoning: the claim is stated without definitions, so it cannot be checked inside the paper.
5. **[SUSPECTED] Inconsistent LR statement for LayerNorm and bias-like parameters.** Table 2 [tex:371-378] lists only input, final and hidden layer types; LayerNorm parameters appear only in the prose at [tex:364]. Table 1 [tex:180] says "input and output layers" constant and "all hidden layers" scaled, silent on LayerNorm. Not a contradiction, an incompleteness.
6. **[SUSPECTED] TPR column vs Tokens/Params in Table 4** [tex:432-435]: $31.5/1.6=19.7$ (stated 19.4), $62.9/3.0=21.0$ (20.8), $140.0/7.3=19.2$ (19.3), $260.1/13.6=19.1$ (19.1). Differences are consistent with rounding of the Params column.
7. **[SUSPECTED] Proposition 1 conclusion "$\propto\frac1k$"** [tex:196] vs "$\sim\frac1k$" [tex:227]: the derived expression is $\frac ek-\frac{e-1}{k^2}$, i.e. $\sim\frac ek$, not $\frac1k$ with unit constant. Only the scaling exponent is claimed.

### 9b. Discrepancies between this paper and our files

Compared against `docs/research/munit_scaling.md` and `tests/references.py` (the latter only mentions µS in one comment).

1. `docs/research/munit_scaling.md:83-84` gives specific $\tau^*$-vs-depth values ("$\tau^*\approx0.3$-$0.37$ at depth 20, $\approx0.18$-$0.2$ at 40, $\approx0.17$-$0.2$ at 60, $\approx0.15$ at 80, $\approx0.1$ at 100"). The TeX has no such numbers; the relationship is only in Fig. `optimal-res-coeff-depth` (image, [tex:648-654]) and the text says only "decreases" [tex:646]. The note's numbers presumably come from reading the plot; they cannot be checked against the TeX. The explicit values in the TeX are depth 4: 0.4 [tex:407]; depth 24: 0.3; 32: 0.3; 32: 0.3; 40: 0.2 [tex:432-435]; 100: 0.1 [tex:326].
2. `docs/research/munit_scaling.md:187-188` says u-µP differs from µS in "attention scaling (1/sqrt(d) vs 1/d)". The µS paper only writes $1/\sqrt d$ and $1/\sqrt{d_k}$ in its attention equations [tex:192, tex:245]; it makes no statement about what u-µP or µS use as the actual scaling or about $1/d$.
3. `docs/research/munit_scaling.md:176-178` calls the LR rule "uniquely determined" only for Adam-like optimizers with $\epsilon$ negligible, and `docs/research/munit_scaling.md:172-174` says "the second-moment framing is cosmetic". The paper's wording is "uniquely determined" given fixed init variance and output scaling [tex:576], with no mention of $\epsilon$ and no statement about SGD or spectral optimizers. These are our reading, not the paper's claim; not a mismatch of fact.
4. `docs/research/munit_scaling.md:78-79` and `docs/research/munit_scaling.md:139-141` (variance weights $(1-\tau)^L$, $\tau(1-\tau)^{L-l}$, $w_l=\sqrt\tau(1-\tau)^{(L-l)/2}$) are derivations of ours, not in the paper; the paper only says the branch contribution "exponentially decays with depth" [tex:646]. Stated as ours in the note (marked "Observation (mine)" only at line 85).
5. `docs/research/munit_scaling.md:94` labels the configuration table "Table 4"; it is the fourth table in the TeX (`model-config-table`, [tex:423]), consistent with our numbering. The note's equation numbers (Eq. 11 fixed residual at line 28, Eq. 13-17 at line 44, Eq. 8 at line 63, Eq. 9 at line 64) agree with the order of the `equation` environments in the TeX (counting each `split` environment as one equation); this file cites labels instead.
6. `docs/research/munit_scaling.md:131-134` says µS uses a "single 1/sqrt(fan_in) for both passes ... no separate grad_x = 1/sqrt(fan_out)" and the backward is "off by $\sqrt{\text{fan\_out}/\text{fan\_in}}$". The paper states "applied in both forward and backward pass" [tex:175]; the backward-RMS consequence is the note's own analysis, not in the paper.
7. `tests/references.py:149-152` says "muS also uses a constant" for the embedding (input layer) LR. Matches Table 2 [tex:377] (input layer Adam-like LR = 1) and [tex:364].
