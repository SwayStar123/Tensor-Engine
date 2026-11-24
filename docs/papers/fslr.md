# Function-Space Learning Rates
arXiv 2502.17405v2 · Edward Milsom, Ben Anson, Laurence Aitchison · source: references/papers/fslr/icml2025.tex (single file, no `\input`s; `.bbl`/`.bib`/`.sty` are style and bibliography only)

Anchor convention: `[tex:N]` = `icml2025.tex:N`, relative to `references/papers/fslr/`. Equation numbers are those `amsmath` would assign by order of appearance (every `align` line without `\nonumber` counts, each `subequations` block counts as one number with letters); the `\label` is given as well and is the safer reference. Figures are PDF images in `figures/` and `figures_lora/`; the TeX has no `table` environment.

## 1. Scope and setting

- Subject: *layerwise function-space learning rates* (FSLR), "the magnitude of the change in a neural network's output function in response to an update to a parameter tensor" [tex:134]; an efficient Monte-Carlo plus Kronecker-factored estimator for it in arbitrary networks [tex:243-376]; and *FLeRM* (Function-space Learning Rate Matching): set per-layer parameter-space learning rates in a scaled model so its FSLRs match those recorded in a small base model [tex:379-394].
- Architectures: ResMLP (4 residual blocks, one linear each, no norms) on flattened CIFAR-10; decoder-only transformers (2 blocks) on Wikitext-103, in three layer-norm placements; LoRA adapters on GPT-2 and Llama-3.2-1B [tex:409-414, tex:526-557].
- Optimisers: Adam (default settings, constant LR) in the main experiments; SGD with momentum, SignSGD, AdamW, Adamax, Adagrad in an appendix check; cosine annealing in an appendix check [tex:414, tex:729-764].
- Scaling axes: width, depth (number of residual blocks), initialisation scale, LoRA rank [tex:433]; width and depth together in one appendix check [tex:749-750]. Not batch size or training duration (aside from the LR schedule check).
- The estimator needs only first-order Taylor expansion of the output in one tensor at a time [tex:191]. The method makes no architecture assumption ("any network architecture and at any point during training") [tex:152]. Proved vs empirical: the estimator identities are derived (exact under stated Gaussian and Kronecker assumptions); all transfer claims are empirical.

## 2. Notation and definitions

- $N$ = number of datapoints in the minibatch (index $n$), $K$ = number of output features (index $k$); $f_{nk}$ the network output; $\ell$ indexes parameter tensors; $\mathbf W^\ell\in\mathbb R^{N_\ell\times N_{\ell-1}}$ treated as a matrix "but can be a tensor of any rank" [tex:190-196]. $\Delta\mathbf W^\ell$ the change in $\mathbf W^\ell$ from an update; $W^\ell_{ij}$ its elements; $i$ indexes rows, $j$ columns [tex:287].
- First-order output change, Eq. (1) `eq:Delta_f` [tex:191-195]:
$$\Delta_\ell f_{nk}=\sum_{ij}\Delta W^\ell_{ij}\frac{df_{nk}}{dW^\ell_{ij}}.$$
- **Layerwise function-space learning rate**, Eq. (2) `eq:fslr` [tex:197-201]: the RMS norm of $\Delta_\ell\mathbf f$,
$$\|\Delta_\ell\mathbf f\|_\text{RMS}^2=\tfrac1{NK}\textstyle\sum_{nk}(\Delta_\ell f_{nk})^2.$$
  "(L2-norm can be used if preferred, the only difference is the term $\frac1{NK}$)" [tex:202].
- Random projection, Eq. (3) `eq:phi` [tex:247-248]: $\phi=\tfrac1{\sqrt{NK}}\sum_{nk}\omega_{nk}f_{nk}$, $\omega_{nk}\sim\mathcal N(0,1)$. Its change, Eq. (4) `eq:Delta_phi` [tex:253]: $\Delta_\ell\phi=\sum_{ij}\Delta W^\ell_{ij}\frac{d\phi}{dW^\ell_{ij}}$.
- $\mathbf Z\in\mathbb R^{N_\ell\times N_{\ell-1}}$, Eq. (8) `eq:delta_phi_z` [tex:289]: $\Delta_\ell\phi=\sum_{ij}Z_{ij}$, $\ Z_{ij}=\Delta W^\ell_{ij}\frac{d\phi}{dW^\ell_{ij}}$.
- Kronecker-factored covariance assumption, Eq. (11) [tex:309-312]: with $\mathbf U\in\mathbb R^{N_\ell\times N_\ell}$ over rows and $\mathbf V\in\mathbb R^{N_{\ell-1}\times N_{\ell-1}}$ over columns, $\mathrm{Cov}[Z_{ij},Z_{i'j'}]=U_{ii'}V_{jj'}$ (cites `martens2015kfac`).
- FLeRM quantities [tex:382-392]: $\|\Delta_\ell\mathbf f\|^{(\text{base},t)}_\text{RMS}$ base-model FSLR at iteration $t$; $\|\Delta_\ell\mathbf f\|^{(t)}_\text{RMS}$ current; $\eta_0$ base-model LR; $\eta^\ell$ per-layer LR of the scaled model; $\beta$ the EMA parameter ("EMA decay rate $\beta=0.9$" [tex:420]); $T$ training iterations; $\mathbf X'$ a fresh data batch [tex:223].
- Tensor-normal (Appendix B) [tex:563-570]: $D$-dimensional tensor $\mathbf X\in\mathbb R^{n_1\times\cdots\times n_D}$; $\mathrm{vec}(\mathbf X)\sim\mathcal N(\mathrm{vec}(\mathbf M),\mathbf U^{(D)}\otimes\cdots\otimes\mathbf U^{(1)})$; with $\mathbf M=0$, $\mathbb E(X_{i_1,\dots,i_D}X_{j_1,\dots,j_D})=\prod_{d=1}^DU^{(d)}_{i_d,j_d}$. Contraction over all but dimension $d$ [tex:576]:
$$(\mathbf A\times_d\mathbf B)_{ij}=\sum_{k_1\dots k_{d-1}k_{d+1}\dots k_D}A_{k_1\dots k_{d-1}ik_{d+1}\dots k_D}B_{k_1\dots k_{d-1}jk_{d+1}\dots k_D}.$$
- Layer-norm placements (norm without affine) [tex:411-412, tex:539-540]: PostNorm $\mathrm{Norm}(x+f(x))$; PreNorm $x+f(\mathrm{Norm}(x))$; PreNormPostMod $x+\mathrm{Norm}(f(x))$.
- Macros (preamble tex:38-50): `\b{X}`=$\left(X\right)$, `\sqb`=$[\,\cdot\,]$, `\abs`=$\lvert\cdot\rvert$, `\ab`=$\langle\cdot\rangle$, `\cb`=$\{\cdot\}$, `\lrms{X}`=$\lVert X\rVert_\text{RMS}$, `\frob{X}`=$\lVert X\rVert_{\mathcal F}$, `\tsum`=textstyle $\sum$, `\flerm`=FLeRM. Note `\renewcommand{\b}` redefines `\b` as the parenthesis macro.

## 3. Assumptions

- First-order Taylor approximation of the output change due to one tensor's update, tensors treated in isolation [tex:191]. The paper does not discuss cross-layer or second-order terms.
- $\omega_{nk}$ iid standard Gaussian; given a fixed update, $\Delta_\ell\phi\sim\mathcal N(0,\|\Delta_\ell\mathbf f\|^2_\text{RMS})$, Eq. (7) `eq:deltaphi` [tex:268-271].
- $Z_{ij}$ are zero-mean Gaussian, being linear in the $\omega_{nk}$ [tex:296-299].
- Kronecker-factored (matrix-normal) covariance of $\mathbf Z$ over the draw of $\omega$ (Eq. (11)) [tex:309-312]; extended to separable tensor-normal covariance for tensors of rank $D$ [tex:559-570]. Paper notes this is a modelling choice that trades bias for lower variance [tex:301, tex:711, tex:715]. The iid assumption "Var$[\Delta_\ell\phi]=\sum_{ij}\mathrm{Var}[Z_{ij}]$" is called "one possibly restrictive example" [tex:301].
- Readout-layer independence (Appendix D) [tex:818-830]: for the final layer $\mathbf f_n=\mathbf W^L\mathbf h^{L-1}_n+\mathbf b^L$ each row of $\mathbf Z$ depends on a single $\omega$ row, so rows are independent and $\mathbf U$ is diagonal; for biases the entries are independent.
- EMA estimates are valid if the learning rate seen by the EMA is constant: always compute the implied update at LR $=1$ [tex:386-388].
- A fresh batch $\mathbf X'$ is used for $\phi$ [tex:223].
- Depth: the base model's FSLR for a block is shared equally among the replicated blocks of a deeper model [tex:394]; depth invariance at initialisation by the factor $\frac1{\sqrt L}$ and width invariance at initialisation by Kaiming initialisation [tex:434].
- Comparison with earlier work states analytic methods need "restrictive assumptions, including that the network is wide, and close to a random initialisation" [tex:166]; FSLR measurement does not [tex:162, tex:179].

## 4. Rules / parameterization tables

The paper has no table of parameterization rules (no `table` environment). Its rules are as follows.

### 4.1 FLeRM learning-rate rule, Eq. (19) [tex:389-392] (Alg. 1 line [tex:235])

$$\eta^\ell=\frac{\eta_0\,\|\Delta_\ell\mathbf f\|^\text{base}_\text{RMS}}{\|\Delta_\ell\mathbf f\|_\text{RMS}}$$
where $\eta_0$ is the learning rate of the base model; both FSLRs are computed with the update implied by learning rate 1 [tex:387-388]. In the algorithm: $\eta^\ell\leftarrow\eta_0\|\Delta_\ell\mathbf f\|^{(\text{base},t)}_\text{RMS}/\|\Delta_\ell\mathbf f\|^{(t)}_\text{RMS}$.

How often it is applied [tex:383, tex:420, tex:434-436]: "usually done at regular intervals or once at the start of training, rather than at every iteration". Main-text experiments: record base FSLRs (8 random seeds, averaged, repeated for every LR in the plots), warm up the EMAs on 40 batches in the scaled model, set $\eta^\ell$ once, keep fixed; the periodic variant (every 100 iterations, one batch, $\beta=0.9$) gives "very similar" results (Appendix C.2) [tex:436, tex:642].

### 4.2 Depth rule [tex:394, tex:494-496, tex:667, tex:692]

If the scaled model has more blocks than the base, one-to-one matching is impossible; heuristic: share the base block's FSLR among the new blocks. Example: base parameter with $\|\Delta_\ell\mathbf f\|^\text{(base)}=1$ and a scaled model with $4\times$ as many blocks: the corresponding first 4 blocks use a base target of $\frac14$. Embedding and readout layers are not replicated, so their target FSLR stays constant as depth grows [tex:495].

### 4.3 Estimator for a matrix parameter [tex:336-372, tex:229-233]

Eq. (16) `eq:kfac_ltwo:final`:
$$\|\Delta_\ell\mathbf f\|^2_\text{RMS}=\frac{\mathbb E\left(\sum_{ii'}[\mathbf Z\mathbf Z^T]_{ii'}\right)\mathbb E\left(\sum_{jj'}[\mathbf Z^T\mathbf Z]_{jj'}\right)}{\mathbb E[\|\mathbf Z\|_\mathcal F^2]},$$
with $\sum_{ii'}[\mathbf Z\mathbf Z^T]_{ii'}=\sum_k(\sum_iZ_{ik})^2$. Three scalar expectations, Eq. (18) `eq:emas`:
$$\mathbb E[\|\mathbf Z\|_\mathcal F^2],\qquad\mathbb E\Big[\textstyle\sum_k\big(\sum_iZ_{ik}\big)^2\Big],\qquad\mathbb E\Big[\textstyle\sum_k\big(\sum_jZ_{kj}\big)^2\Big],$$
estimated with exponential moving averages (EMAs) [tex:373]. In the algorithm: `EMA_Z2`$\leftarrow(1-\beta)$`EMA_Z2`$+\beta\sum_{ij}Z_{ij}^2$; `EMA_ZZT`$\leftarrow(1-\beta)$`EMA_ZZT`$+\beta\sum_k(\sum_iZ_{ik})^2$; `EMA_ZTZ`$\leftarrow(1-\beta)$`EMA_ZTZ`$+\beta\sum_k(\sum_jZ_{kj})^2$; $\|\Delta_\ell\mathbf f\|^{(t)}_\text{RMS}\leftarrow\sqrt{\texttt{EMA\_ZZT}\,\texttt{EMA\_ZTZ}/\texttt{EMA\_Z2}}$ ("EMA bias correction hidden") [tex:229-233]. EMA warm-up: "run below code for a few different $\mathbf X'$" [tex:220]; 40 batches [tex:420, tex:434]; measured every 100 iterations [tex:221, tex:420].

### 4.4 Estimator for tensors of rank $D$ (Appendix B) [tex:559-627]

Eq. (28), numbered equation at [tex:624-626]:
$$\|\Delta_\ell\mathbf f\|_\text{RMS}\approx\sqrt{\frac{\prod_{d=1}^D\mathbb E\left(\texttt{Z.sum(d).square().sum()}\right)}{\mathbb E\left(\texttt{Z.square().sum()}\right)^{D-1}}}.$$
Only $D+1$ scalar EMAs; "For numerical stability, it is wise to compute this quotient in log-domain" [tex:627]. The main text says $R+1$ scalar EMAs, $R$ the rank [tex:375].

### 4.5 Readout and bias estimators (Appendix D) [tex:811-850]

Readout weight $\mathbf W^L\in\mathbb R^{K\times d_\text{model}}$ (as printed): $\|\Delta_{\mathbf W^L}\mathbf f\|^2_\text{RMS}=\mathbb E\left(\sum_{jj'}[\mathbf Z^T\mathbf Z]_{jj'}\right)$ [tex:833-835]. Bias $\mathbf b^L\in\mathbb R^K$: $\|\Delta_\ell\mathbf f\|^2_\text{RMS}=\mathbb E\left[\sum_{i=1}^K(z_i^{(\mathbf b^L)})^2\right]$ [tex:842-844]; the iid assumption gives the same value [tex:846-850].

### 4.6 Initialisation and architecture rules used in the experiments [tex:530-548]

- Weights: Kaiming/He, iid Gaussian with variance $\frac1{\texttt{fan\_in}}$ times an activation-specific scalar (2 for ReLU, 1 for no activation); biases 0 [tex:532, tex:544].
- Depth invariance at initialisation: multiply each layer's weight matrix by $\frac1{\sqrt L}$ in the ResMLP (equivalent at initialisation to a forward multiplier, but does not continue to affect the forward pass during training) [tex:534]. Transformers: multiply the residual branch by $\frac1{\sqrt L}$ in the forward pass [tex:546]: PostNorm becomes $\mathrm{Norm}(x+\frac1{\sqrt L}f(x))$, PreNorm becomes $x+\frac1{\sqrt L}f(\mathrm{Norm}(x))$, PreNormPostMod becomes $x+\frac1{\sqrt L}\mathrm{Norm}(f(x))$. Reason: for PreNormPostMod the layer norm at the end of the branch makes the branch's init size 1 regardless of $f$'s init, so the factor must stay in the forward pass; applied uniformly to all variants [tex:546].
- Widths: ResMLP hidden dimension 128 times the width multiplier; transformers multiply number of heads, $d_\text{model}$ and $d_\text{ff}$ by the width multiplier, base $d_\text{model}=128$, $d_\text{ff}=512$, 2 heads per layer [tex:530, tex:542].
- Query-key normalisation (layer norm on queries and keys), layer norms with affine transform disabled [tex:539].

### 4.7 LoRA specifics [tex:555-557]

LoRA $\Delta W=BA$. Learning rates of $A$ and $B$ swept separately: sweeping $B$ uses fixed $A$ LR $10^{-4}$; sweeping $A$ fixes $B$'s LR at $10^{-3}$ (GPT-2), $10^{-4}$ (Llama-3.2-1B / Cold French Law), $5\times10^{-5}$ (Llama-3.2-1B / Mathpile). Because $B$ is zero-initialised, the gradient of $A$ is 0 at the first iteration so $\|\Delta_\ell\mathbf f\|=0$ and Algorithm 1 divides by zero; workaround: warm up FLeRM on the fifth iteration and record/set learning rates on the 6th [tex:557]. The base model for LoRA is rank 2 with one seed of FSLR measurements [tex:483, tex:488, tex:557].

### 4.8 Schedules [tex:730]

Record the ratio of the current scheduled LR to the starting LR in the base model, and apply these ratios as the scheduler in the scaled model; "equivalent to scheduling the target function-space learning rate for each layer".

## 5. Theorems, lemmas, propositions, corollaries

None as formal environments (the theorem environments are defined at [tex:58-67] but not used). The derived statements are:

### D1. Monte-Carlo identity, Eqs. (5)-(7) [tex:261-272]

$\Delta_\ell\phi=\sum_{nk}\omega_{nk}\tfrac1{\sqrt{NK}}\Delta_\ell f_{nk}\sim\mathcal N\left(0,\|\Delta_\ell\mathbf f\|^2_\text{RMS}\right)$. Proof idea: substitute Eq. (3) into Eq. (4) to recognise the inner sum as $\Delta_\ell f_{nk}$ (Eq. (1)); a linear combination of iid Gaussians with fixed coefficients has variance $\sum_{nk}\Delta_\ell f_{nk}^2/(NK)$. Hence $\|\Delta_\ell\mathbf f\|^2_\text{RMS}$ is estimated as the variance of $\Delta_\ell\phi$ over samples of $\omega$ ($\Delta_\ell\phi$ costs one backward pass) [tex:255, tex:272].

### D2. Variance as sum of covariances, Eq. (9) `eq:onlyneedsumovercov` [tex:293-295]

$\|\Delta_\ell\mathbf f\|^2_\text{RMS}=\mathrm{Var}[\Delta_\ell\phi]=\sum_{ij,i'j'}\mathrm{Cov}[Z_{ij},Z_{i'j'}]$ (from $\Delta_\ell\phi=\sum_{ij}Z_{ij}$).

### D3. Kronecker closed form, Eqs. (12)-(17) [tex:314-372]

Under Eq. (11): $\|\Delta_\ell\mathbf f\|^2_\text{RMS}=(\sum_{ii'}U_{ii'})(\sum_{jj'}V_{jj'})$ (Eq. (12) `eq:kfac_ltwo`). $\mathbf Z$ is zero-mean matrix-normal, so (Eq. (13) `eq:matrixnormalsecondordermoments`, citing `gupta1999matrix`)
$$\mathbb E[\mathbf Z\mathbf Z^T]=\mathbf U\,\mathrm{tr}(\mathbf V),\qquad\mathbb E[\mathbf Z^T\mathbf Z]=\mathbf V\,\mathrm{tr}(\mathbf U).$$
Dividing by $\mathrm{tr}(\mathbf V)$, $\mathrm{tr}(\mathbf U)$ gives $\mathbf U$, $\mathbf V$ (Eq. (14) `eq:kfac_ltwo_denom`); taking the trace, $\mathrm{tr}(\mathbf U)\mathrm{tr}(\mathbf V)=\mathrm{tr}(\mathbb E[\mathbf Z\mathbf Z^T])=\mathbb E\|\mathbf Z\|_\mathcal F^2$ (Eq. (15) `eq:kfac_ltwo:inter`); substituting yields Eq. (16). The numerator sums cost quadratic time: $\sum_{ii'}[\mathbf Z\mathbf Z^T]_{ii'}=\sum_k(\sum_iZ_{ik})^2$ (Eq. (17)) [tex:358-365].

### D4. Tensor generalisation, Appendix B [tex:572-627]

For tensor-normal $\mathbf X$: $\mathbb E(\mathbf X\times_d\mathbf X)=\mathbf U^{(d)}\prod_{d'\ne d}\mathrm{tr}(\mathbf U^{(d')})$ (cites Prop. 2.1 of `hoff2010separablecovariancearraystucker`) [tex:572, tex:589]; the sum over all elements of the Kronecker covariance is $\prod_d(\sum_{i_dj_d}U^{(d)}_{i_dj_d})=\prod_{d=1}^D\sum_{i_d,j_d}\mathbb E(\mathbf X\times_d\mathbf X)_{i_dj_d}\big/\prod_{d=1}^D\mathrm{tr}(\mathbf U^{(d)})^{D-1}$ [tex:595-596]; $\prod_d\mathrm{tr}(\mathbf U^{(d)})=\mathbb E\|\mathbf X\|_\mathcal F^2$ [tex:603-608]; numerator terms equal $\mathbb E\,\texttt{X.sum(d).square().sum()}$ [tex:616-621]. Giving the estimator of Section 4.4.

### D5. Readout independence, Eqs. (29)-(35) [tex:818-850]

For the readout, $Z^{(\mathbf W^L)}_{ij}=\Delta W^L_{ij}\frac1{\sqrt{NK}}\sum_n\omega_{ni}h^{L-1}_{ni}$ (as printed, see 9a) depends on one random row of $\omega$, hence rows are independent, $\mathbf U$ is diagonal, and $\|\Delta_{\mathbf W^L}\mathbf f\|^2_\text{RMS}=\mathrm{tr}(\mathbf U)(\sum_{jj'}V_{jj'})=\mathbb E(\sum_{jj'}[\mathbf Z^T\mathbf Z]_{jj'})$. For biases, diagonal and iid assumptions give the same sum of variances: the sum over variances is all that matters, and equal-variance knowledge adds no information [tex:846-850].

## 6. Derivation logic / heuristics

1. Motivation [tex:140-150]: parameter-space learning rates do not say how much the function changes; optimal LRs change with width/depth [tex:149]; want a *measurement* of the function-space change, valid for any architecture and any point in training.
2. Direct computation of Eq. (2) via Eq. (1) is intractable: "requires $NK$ backward passes" [tex:203].
3. Replace by the scalar random projection $\phi$ (one backward pass for all layers at once) [tex:243-272], then reduce sample count by Kronecker structure of $\mathbf Z$ [tex:282-372], then EMAs for variance [tex:373-377].
4. FLeRM [tex:379-394]: record the base model's FSLRs; in the large model, scale each layer's LR so FSLR matches. Computed with LR-1 updates so schedules and FLeRM itself do not bias the EMAs [tex:386-388].
5. Depth: the heuristic of dividing the base block's FSLR among new blocks (Section 4.2) [tex:394]; its role vs Modula's "mass": "mass" ... "can be seen as analagous to the layerwise function-space learning rate in our work, for the first step of the optimiser" [tex:170-171].
6. Positioning vs other work [tex:154-179]: µP (analytic, wide and near-initialisation), Modula (metrisation with user-set "masses"), Chizat et al. feature speed, Everett et al. (alignment is dynamic; measuring avoids alignment assumptions).
7. Init-scale invariance rationale [tex:477-479]: in PreNormPostMod with QK-norm, every learnable function except input embedding and readout is followed by a layer norm, so the network should be invariant to the magnitude of those parameters; under standard Adam training the loss and optimal LR nevertheless vary with init scale; FLeRM makes updates invariant in function space.

## 7. Empirical claims

Setup common to all: Adam, constant LR (cosine in one appendix check), train loss averaged over the last 200 batches [tex:414]. ResMLP: 4 hidden layers (blocks), 50 epochs, flattened CIFAR-10 [tex:409, tex:536]. Transformer: decoder-only, two self-attention + feedforward blocks, roughly $\frac1{10}$ of Wikitext-103, batch size 20, sequence length 256, GPT-2 tokenizer, 1 epoch (each token seen once); widest about 814M parameters [tex:410, tex:548]. FSLR measurement: 40 batches warm-up, every 100 iterations, $\beta=0.9$ [tex:420]. FLeRM runs: base-model FSLRs from 8 seeds averaged, per LR value [tex:434]. Multipliers (exact ranges) appear only in the figures. Seeds for the scaled models are not stated.

- **Fig. 1 `fig:fslr_vs_time_mainpaper`** [tex:274-280, tex:420-428]: FSLRs over time for ResMLP and Transformer (PostNorm). Claims: FSLRs change over time despite fixed parameter-space LRs; "fall monotonically for all parameters, except the input embedding layer" (implicit scheduling under Adam); in the ResMLP hidden and input layers eventually increase again while the output layer plateaus; in the transformer the embedding FSLR increases over time; layer types form clear bands (caption [tex:278]: "QK Weights" = $W_	ext{Q}$ or $W_	ext{K}$; "VO Weights" = $W_	ext{V}$ or $W_	ext{O}$); second feedforward matrices have FSLRs "an order of magnitude larger than those of the readout layer". Appendix Fig. `fig:fslr_vs_time_appendix`: PreNorm and PreNormPostMod are "very similar" [tex:632].
- **Width (Fig. 2 `fig:widthtransfer_onlyfirststepflerm_mainpaper`)** [tex:302-308, tex:446-448]: standard practice shows a significant optimal-LR shift for all models; FLeRM "either entirely removed or dramatically reduced" it; improves loss at high widths for transformers.
- **Depth (Fig. 3 `fig:depthtransfer_onlyfirststepflerm_mainpaper`)** [tex:401-407, tex:459-472]: ResMLP: significant shift in standard practice, FLeRM brings optima "much closer together" though a slight shift to larger LR at higher depth remains. PostNorm transformer: relatively unstable; instability LR shifts lower with depth in standard practice (deeper models worse); with FLeRM instabilities stay at the base model's LR "or the one before it"; "dramatic improvements" for deeper models. PreNorm: small shift in standard practice, rectified by FLeRM. PreNormPostMod: depth-invariant already; FLeRM preserves it.
- **Init scale (Fig. 4 `fig:initscaletransfer_onlyfirststepflerm_mainpaper`)** [tex:438-444, tex:474-479]: PreNormPostMod; standard-practice loss "varies wildly" with init scale and optimal LR shifts; with FLeRM curves "line up very closely".
- **LoRA rank (Fig. 5 `fig:lora_rank_transfer`)** [tex:450-456, tex:481-488, tex:550-557]: GPT-2 and Llama-3.2-1B, about 4M-token subsets of Cold French Law and Mathpile, 500 iterations, batch size 8, sequence length 512; Adam, constant LR; `peft` `gaussian` initialisation; adapters on default GPT-2 modules and `q/v/k/o_proj` in Llama. Claim: in standard AdamW the optimal LR (of $B$) increases with rank (more than an order of magnitude for Llama from rank 2 to 32), and FLeRM with rank 2 as base removes or greatly reduces the shift; instabilities mostly align. App. C.5 `fig:lora_rank_transfer_fix_b`: sweeping the LR of $A$: transfer holds even for standard AdamW because the LR of $A$ barely matters until large; FLeRM mostly preserves transfer and shifts the instability left.
- **Naive-FSLR ablation (Section `sec:experiments:flerm:naivecomparison`, Figs. in App. C.3-C.4)** [tex:490-496, tex:665-699]: replacing recorded base FSLRs with uniform vectors summing to 1 (depth still splitting among new blocks): transfer retained, training loss "slightly worse". Making all FSLRs equal and summing to 1 at every depth (embedding and readout shrink with depth): PreNormPostMod loses depth transfer, consistent with Modula; deepest PreNormPostMod model slightly better than standard, but "performance in this ablation is also far worse on other models like PostNorm at high depths" [tex:692].
- **Estimator quality (Fig. 15 `fig:biasvariance`)** [tex:710-717]: computed over 10,000 batches at the first step for a feedforward layer; IID: extremely low variance, very high bias; "no assumption": unbiased, very high variance; KFAC: small bias, much smaller variance than no-assumption.
- **Other appendix checks** [tex:719-764]: test loss for width transfer (Fig. `fig:testlosswidthtransfer`; transformer test loss like train loss; ResMLP test curves "do not line up perfectly", optima closer with FLeRM); cosine annealing, PreNormPostMod width transfer (`fig:schedulerwidthtransfer`); layer-norm elementwise affine enabled, "no issues" (`fig:elementwiseaffine`); simultaneous width+depth, transfer holds (`fig:widthdepthsimultaneous`); other optimisers on PreNormPostMod width transfer: SGD momentum 0.9, SignSGD/Signum momentum 0.9, AdamW weight decay 0.1, Adamax, Adagrad ("FLeRM improves hyperparameter transfer in all cases"; SGD curves noisy with and without FLeRM), ResMLP with SGD momentum 0.9 ("very cleanly improves"); output-independence tricks of App. D reduce noise in the ResMLP FLeRM width plot (`fig:outputindependencewidth`) [tex:852].
- **Periodic updates** (App. C.2) [tex:640-663]: updating FLeRM LRs every 100 iterations with one batch and $\beta=0.9$ gives width, depth and init-scale plots "very similar" to the one-shot version (the paragraph concludes that the effects of increasing width, depth or init scale "can be effectively cancelled-out using a learning rate computed purely at the start of training", agreeing with µP and "Module" [sic, Modula], which also use static LRs [tex:642]).
- **Base hyperparameters tuned/used**: base transformer $d_\text{model}=128$, $d_\text{ff}=512$, 2 heads per layer, 2 blocks; base ResMLP width 128, 4 blocks; learning rates are swept per plot (grid values only in the figures); no base LR value is stated in the TeX.

## 8. Reference code pointers

- Code: `https://github.com/edwardmilsom/function-space-learning-rates-paper` [tex:409 footnote].
- Algorithm 1 `alg:combinedrecordandset` [tex:206-242] "Recording (red) or setting (FLeRM, blue) function-space learning rates in a training loop" (exact steps; red = recording, blue = FLeRM):

```
Input (blue): ||Delta_l f||_RMS^(base,:)          # Base model function-space LRs
EMA_Z2[l], EMA_ZZT[l], EMA_ZTZ[l] = 0
for t = 1 to T:
  f <- f(X)                                       # Std. forward pass
  L <- loss(targets, f)                           # Std. loss
  g^l_ij <- dL/dW^l_ij                            # Std. backward pass
  W^l_buffer <- W^l                               # Save weights before update
  (red)  W^l <- optimiser(eta_0, W^l, g^l)        # Std. update (base LR)
  (blue) W^l <- optimiser({eta^l}_{l=1..L}, W^l, g^l)   # (or FLeRM LR)
  # EMA warmup: run below code for a few different X'
  if t % 100 == 0:
    omega_nk ~ N(0,1)
    f' = f(X')                                    # Fresh batch of data for phi
    phi <- (1/sqrt(NK)) * sum_nk omega_nk f'_nk   # Compute phi (Eq. phi)
    g^l_ij <- dphi/dW^l_ij                        # Backward pass for phi
    Delta W^l <- (1/eta^l) (W^l - W^l_buffer)     # LR=1 update
    Z^l_ij <- g^l_ij Delta W^l_ij                 # Compute Z_ij as in Eq. (delta_phi_z)
    # Update EMAs
    EMA_Z2[l]  <- (1-beta) EMA_Z2[l]  + beta sum_ij Z_ij^2
    EMA_ZZT[l] <- (1-beta) EMA_ZZT[l] + beta sum_k (sum_i Z_ik)^2
    EMA_ZTZ[l] <- (1-beta) EMA_ZTZ[l] + beta sum_k (sum_j Z_kj)^2
    # Function-space LR (EMA bias correction hidden)
    ||Delta_l f||_RMS^(t) <- sqrt( EMA_ZZT[l] * EMA_ZTZ[l] / EMA_Z2[l] )
    # Set parameter-space learning rates (FLeRM)
    (blue) eta^l <- eta_0 * ||Delta_l f||_RMS^(base,t) / ||Delta_l f||_RMS^(t)
Output (red): ||Delta_l f||_RMS^(:)               # Recorded function-space LRs
```
  (Paraphrased layout of the algorithm environment; the math is the paper's. `\comment` = gray comments, `\different` unused.)
- Pseudocode in Appendix B [tex:621, tex:625]: `X.sum(d).square().sum()`, `Z.sum(d).square().sum()`, `Z.square().sum()`.
- Libraries named: HuggingFace `peft` for LoRA (`gaussian` init), HuggingFace transformers tokenizer (GPT-2) [tex:548, tex:551].

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. **[VERIFIED inconsistency; audit fslr-9a-1, arXiv 2502.17405v2] "Monotonically" contradicted two sentences later** [tex:423 vs tex:424]: the text says FSLRs "fall monotonically for all parameters, except the input embedding layer", then says that in the ResMLP the hidden and input layers "eventually start increasing again, whilst the output layer plateaus". The ResMLP hidden layers therefore are not monotone.
2. **[VERIFIED] Wrong index in the readout $Z$** [tex:826]: $Z^{(\mathbf W^L)}_{ij}=\Delta W^L_{ij}\frac1{\sqrt{NK}}\sum_n\omega_{ni}h^{L-1}_{ni}$ uses $h_{ni}$; from $\phi$ at [tex:822] ($f_{nk}=b_k+\sum_\alpha W^L_{k\alpha}h^{L-1}_{n\alpha}$), $\partial\phi/\partial W^L_{ij}=\frac1{\sqrt{NK}}\sum_n\omega_{ni}h^{L-1}_{nj}$, so the activation index should be $j$ (column), as in `docs/research/function_space_lr.md:49`. The independence argument (one $\omega$ index $i$ per row) is unaffected.
3. **[VERIFIED, minor] Typo "Module"** [tex:642]: "µP ... and Module" should be Modula (cited as `large2024scalableoptimizationmodularnorm`).
4. **[VERIFIED] Garbled sentence in the LoRA discussion** [tex:488]: "for example for $=2^4$ and $r=2^5$" (a missing symbol before `=`).
5. **[VERIFIED, minor] Mixed index range for the bias dimension** [tex:843, tex:848]: $\mathbf b^L\in\mathbb R^K$ [tex:837], but the sums are written $\sum_{i=1}^n\sigma_i^2$ and $n\sigma^2$ in places and $\sum_{i=1}^K$ in others.
6. **[VERIFIED, minor] Unbalanced parentheses** [tex:540, tex:546]: "PreNorm is $x+f(\text{Norm}(x)$".
7. **[AMBIGUITY] EMA convention vs "decay rate"** [tex:229-231 vs tex:420, tex:642]: the algorithm updates $\mathtt{EMA}\leftarrow(1-\beta)\mathtt{EMA}+\beta\,x$, so $\beta=0.9$ puts weight 0.9 on the newest sample, whereas the text calls $\beta=0.9$ the "EMA decay rate", which conventionally is the weight on the old value. Under the algorithm's formula, $\beta=0.9$ averages over about one sample and gives little variance reduction; under the usual convention the formula would read $\beta\,\mathtt{EMA}+(1-\beta)x$. The TeX does not say which is intended.
8. **[AMBIGUITY, methodological; not an error] EMAs average over different updates, not different $\omega$ for one update** [tex:301, tex:373, tex:386]: Eq. (9)/(16) are expectations over the draw of $\omega$ with $\Delta\mathbf W$ and the network fixed, but the three EMAs are accumulated across iterations $t$ (and, in the warm-up, across fresh batches $\mathbf X'$), where $\Delta\mathbf W^\ell$ and $\|\Delta_\ell\mathbf f\|$ themselves change (Fig. 1 shows they drift). The paper only corrects the bias from a changing learning rate (LR-1 updates), not from changing $\Delta\mathbf W$. Reasoning: a ratio of averages of products from different times is not an estimate of the product's value at one time.
9. **[AMBIGUITY; not an error] The LR-1 update under decoupled weight decay** [tex:226, tex:783]: $\Delta\mathbf W^\ell=\frac1{\eta^\ell}(\mathbf W^\ell-\mathbf W^\ell_\text{buffer})$ implied by an optimiser with decoupled weight decay (the AdamW appendix run uses weight decay 0.1) contains a term $-\lambda\mathbf W$ that is not proportional to $\eta^\ell$ in the same way as the gradient-driven part; and Adam's $\epsilon$ makes the update not exactly proportional to the LR either. The paper does not discuss either.

### 9b. Discrepancies between this paper and our files

Compared against `docs/research/function_space_lr.md`; `tests/references.py` records no rules from this paper (grep for FSLR/function-space/FLeRM: none).

1. `docs/research/function_space_lr.md:130-132` says "one-shot matching at step ~40 suffices". The TeX says 40 batches of data are used to *warm up the EMAs* and the learning rates are then set *at the first iteration* and fixed ([tex:434] "use 40 batches of data to warm up the EMAs, and then modify the initial learning rate"; [tex:485] "run 40 EMA warm-up iterations and then normalise the learning rates using FLeRM at the first iteration"). There is no statement that matching happens at training step 40.
2. `docs/research/function_space_lr.md:100-102` and `docs/research/function_space_lr.md:151` summarise the dynamics as "monotonic decay ... except the input embedding". The TeX makes this claim for all parameters at [tex:423] but then states the ResMLP hidden and input layers increase again [tex:424]; see 9a.1. The note's "(which rises in transformers)" matches [tex:425] only for the embedding in transformers.
3. `docs/research/function_space_lr.md:138`, `:140`, `:143` give multiplier ranges ("Width ×1..×32", "Depth ×2^0..×2^6", "Init scale ×4^-2..×4^4"). None of these ranges appears in the TeX text, captions or appendix (they are only in the plotted PDFs `figures/*.pdf`); the TeX states only the base sizes and "widest transformer ... 814M parameters" [tex:410], LoRA rank 2 to 32 [tex:488], and the existence of the sweeps. The note's "32× width" at `:133` and "optimal η_0 fixed across 32× width" are therefore not verifiable from the source text.
4. `docs/research/function_space_lr.md:62` writes "(bias-corrected EMAs; β = 0.9 in the paper's notation)". TeX: "EMA bias correction hidden" [tex:232] and "EMA decay rate $\beta=0.9$" [tex:420]; the algorithm's convention makes $\beta$ the weight of the new sample (see 9a.7), which the note does not flag.
5. `docs/research/function_space_lr.md:12-15` calls the estimator "Monte-Carlo, Hutchinson-style" and `:13` "one extra forward+backward pass". The TeX does not use the word Hutchinson; it says "a single additional backward pass" [tex:144] and, in the summary, "a single forward pass and backward pass using a fresh batch" [tex:376]. Agreement on substance.
6. Agreements spot-checked: Eq. (28) form `docs/research/function_space_lr.md:45` = [tex:625]; readout formula `:49-52` = [tex:826-835] (the note has the correct $h_{nj}$, see 9a.2); depth heuristic `:69-72` = [tex:394, tex:495]; appendix numbering C.2-C.8, C.11, D = the appendix section order in the TeX ([tex:640, tex:665, tex:690, tex:701, tex:710, tex:719, tex:729, tex:739, tex:749, tex:759, tex:808]); model details `:75-84` = [tex:529-557].
7. `docs/research/function_space_lr.md:170-171` says weight decay and Adam $\epsilon$ effects on the LR-1 update are "not discussed"; confirmed, the TeX has no such discussion (9a.9).
