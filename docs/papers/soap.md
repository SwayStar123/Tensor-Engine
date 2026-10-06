# SOAP: Improving and Stabilizing Shampoo using Adam
arXiv 2409.11321v2 · Nikhil Vyas, Depen Morwani, Rosie Zhao, Mujin Kwun, Itai Shapira, David Brandfonbrener, Lucas Janson, Sham Kakade · source: references/papers/soap/main.tex (the only content file; `math_commands.tex` only defines notation, `main.bbl` is the bibliography)

Anchor convention: `[L:N]` = `[tex: main.tex:N]`, relative to `references/papers/soap/`. Paper labels are given as `label`. Lines starting with `%` are commented out and not transcribed.

## 1. Scope and setting

- Optimizer paper. It shows that Shampoo with exponent $1/2$ (plus two modifications, Section 3) equals Adafactor run in the eigenbasis of Shampoo's preconditioner [L:67, L:240-289], then proposes SOAP = Adam(W) run in that eigenbasis [L:83, Algorithm `alg:SOAP`].
- Architecture: decoder-only transformers (OLMo codebase), 210m / 360m / 660m non-embedding parameters, trained on C4 [L:569-571].
- Scaling axes studied empirically: model size (360m, 660m), batch size (2m and 256k tokens; critical-batch-size study 256k to 2m; the 2m batch baseline is at [L:417]) [L:419], training duration (Chinchilla-optimal 20x tokens, and 100x for longer runs, [L:98, L:386]) [L:432], preconditioning frequency $f$ (1 to 100) [L:395-397]. No parameterization or hyperparameter-transfer theory (no $\mu$P, width/depth LR scaling) is in the paper.
- Proved vs empirical: one claim (Claim `claim:eq`, idealized equivalence, [L:286-303]); everything else is empirical. Scale is small relative to recent LLMs; the authors state the generalisation to larger scales is a hypothesis "yet to be validated" [L:540].

## 2. Notation and definitions

Macros: `\E` = $\mathbb E$ (math_commands.tex:438), `\eps` = $\epsilon$ (math_commands.tex:46); `\red{x}` = text in red, used in the algorithm boxes to mark the first occurrence of the modifications [L:21, L:247]; `\Cref`/`\citet`/`\citep` are cross-reference/citation macros.

- $W\in\mathbb R^{m\times n}$ weight matrix of a layer, $G\in\mathbb R^{m\times n}$ its gradient; $W_t,G_t$ at step $t$; $B_t$ batch at time $t$; $\phi_{B_t}(W_t)$ loss, $\nabla_W\phi_{B_t}(W_t)$ its gradient [L:115-119].
- Adagrad [L:121-123]: $g_t=\mathrm{vec}(G_t)\in\mathbb R^{mn}$, $H_t=H_{t-1}+g_tg_t^\top$, $w_t=w_{t-1}-\eta H_t^{-1/2}g_t$.
- Adam [L:125-133]: $M_t$ EMA of $G_t$, $V_t$ EMA of elementwise squared gradients $G_t^2$; $W_t\leftarrow W_{t-1}-\eta M_t/\sqrt{V_t}$ (elementwise division).
- Adafactor [L:135-143] (the version of Zhai et al. and Zhao et al.): $V_t$ replaced by its best rank-1 approximation $V_t'$: $W_t\leftarrow W_{t-1}-\eta M_t/\sqrt{V_t'}$.
- Shampoo [L:145-151]: preconditioners $L_t\in\mathbb R^{m\times m}$, $R_t\in\mathbb R^{n\times n}$: $L_t\leftarrow L_{t-1}+G_tG_t^T$, $R_t\leftarrow R_{t-1}+G_t^TG_t$, $W_t\leftarrow W_{t-1}-\eta L_t^{-1/4}G_tR_t^{-1/4}$. Practical Shampoo uses layerwise learning-rate grafting and exponents other than $-1/4$; the paper uses the DistributedShampoo implementation [L:153].
- SOAP symbols (Algorithm `alg:SOAP`): $Q_L\in\mathbb R^{m\times m}$, $Q_R\in\mathbb R^{n\times n}$ eigenvector matrices of $L,R$; $M,V\in\mathbb R^{m\times n}$; $\beta_1,\beta_2$; $\epsilon$; preconditioning frequency $f$; "$t\%f==0$" test [L:325].
- Eigenvectors function (Algorithm `alg:eigenvectors`) [L:335-343].
- Idealized-algorithm symbols (Section 3): $\mathbb E_B$ expectation over a random batch $B$ ("dataset average"); $\mathrm{Trace}(L)$; $\hat H=L\otimes R/\mathrm{Trace}(L)$; $\mathbf 1_m,\mathbf 1_n$ all-ones vectors; $\odot$ elementwise product [L:254-257, L:268-280].
- Critical batch size (definition cited from McCandlish et al.): the batch size at which "doubling the batch size halves the steps" breaks down [L:417].

## 3. Assumptions

- The equivalence (Claim `claim:eq`) is for the idealized algorithms with three modifications of Shampoo [L:240-245]: (1) power $1/2$ instead of $1/4$; (2) "the scalar correction to per layer learning rates" of Ren and Goldfarb (`yi21`) and Morwani et al. (`whyshampoo`) (the $/\mathrm{Trace}(L)$ factor in $\hat H$); (3) dataset averages $\mathbb E_B[\cdot]$ instead of running averages of $L,R$. Momentum is omitted but the paper states the equivalence "also holds with momentum" [L:240]. No $\epsilon$ in Algorithm `alg:shampoo_ideal`; Algorithm `alg:shampoo_adafactor` line 278 has $\epsilon$ [L:278].
- Practical differences from the idealized equivalence [L:305-306]: running averages vs dataset averages; eigendecomposition not done every step, so Shampoo's "adaptivity" is limited to updates of $L,R$, while SOAP updates the second-moment estimate every step in the current (slowly changing) basis.
- Implementation conditions [L:347-350]: Algorithm `alg:SOAP` is for 2D layers; 1D layers use standard AdamW (following GaLore); for very large dimensions (first and last layers of language-model transformers) $Q_L$ or $Q_R$ is fixed to the identity; fixing both to the identity recovers Adam; bias correction and weight decay are used in practice "identical to their use in AdamW" [L:350].

## 4. Rules / parameterization tables

No parameterization table. The algorithm and defaults:

### 4.1 SOAP, Algorithm `alg:SOAP` [L:308-332], "Single step of SOAP for a $m\times n$ layer"
Per layer four matrices: $L\in\mathbb R^{m\times m}$, $R\in\mathbb R^{n\times n}$, $V,M\in\mathbb R^{m\times n}$. Hyperparameters: learning rate $\eta$, betas $(\beta_1,\beta_2)$, epsilon $\epsilon$, preconditioning frequency $f$. Initialization and boundary effects (bias correction) ignored [L:330].

1. Sample batch $B_t$ [L:311].
2. $G\in\mathbb R^{m\times n}\leftarrow-\nabla_W\phi_{B_t}(W_t)$ [L:312].
3. $G'\leftarrow Q_L^TGQ_R$ [L:313].
4. $M\leftarrow\beta_1M+(1-\beta_1)G$ [L:314].
5. $M'\leftarrow Q_L^TMQ_R$ [L:315].
6. "Now we run Adam on $G'$" [L:316]: $V\leftarrow\beta_2V+(1-\beta_2)(G'\odot G')$ [L:317].
7. $N'\leftarrow M'/(\sqrt{\hat V_t}+\epsilon)$, elementwise [L:318].
8. $N\leftarrow Q_LN'Q_R^T$ [L:320].
9. $W\leftarrow W-\eta N$ [L:321].
10. "End of gradient step, we now update $L$ and $R$ and possibly also $Q_L$ and $Q_R$": $L\leftarrow\beta_2L+(1-\beta_2)GG^T$, $R\leftarrow\beta_2R+(1-\beta_2)G^TG$ [L:323-324].
11. If $t\%f==0$: $Q_L\leftarrow\texttt{Eigenvectors}(L,Q_L)$, $Q_R\leftarrow\texttt{Eigenvectors}(R,Q_R)$ [L:325-328].

Momentum $M$ is stored in the original space and re-rotated each step (so it need not be rotated when $Q$ changes; [L:183-185] contrasts this with GaLore).

### 4.2 Eigenvectors, Algorithm `alg:eigenvectors` [L:335-343]
Inputs: PSD matrix $P$, eigenvector estimate $Q$ ("if the estimate was exact we would have $P=QDQ^T$"). $S\leftarrow PQ$; $Q\leftarrow\texttt{QR}(S)$ [L:338-339]. One step of power iteration followed by QR (following Wang et al. 4-bit Shampoo) [L:348]; "For the first iteration, eigenvectors are initialized by doing a standard eigenvector decomposition" [L:348].

### 4.3 Variants
- Adafactor instead of Adam in the eigenbasis ("SOAP (factorized)"): one can use any diagonal-preconditioner optimizer (Lion, Sophia, Schedule-Free AdamW) in place of Adam [L:306 footnote]; AdamW gives only very small improvements over Adafactor [L:306, Figure `fig:factor`].
- One-sided SOAP [L:450-451]: if $m<n$ set $Q_R=I_n$, if $m>n$ set $Q_L=I_m$ (i.e. rotate only the smaller side; GaLore does this).

### 4.4 Default hyperparameters [L:575-580]
| Quantity | Value | Anchor |
|---|---|---|
| $\beta_1$ (AdamW, SOAP) | 0.95 (outperformed 0.9 in 360m sweeps) | [L:575] |
| $\beta_2$ | 0.95 at 2m batch; 0.99 at 256k batch (small improvement, all three optimizers) | [L:358], [L:618], [L:636] |
| Weight decay | decoupled, coefficient $10^{-4}$ (following Wortsman et al.) | [L:575] |
| z-loss coefficient | $10^{-4}$ | [L:575] |
| $\epsilon$ (AdamW, SOAP, GaLore, also when AdamW is used for grafting) | $10^{-8}$ | [L:575] |
| LR schedule | warmup followed by cosine decay; warmup start and cosine end at $0.1\times$ the maximum learning rate | [L:575] |
| Preconditioning frequency | 10 for the 2m-batch main results; 80 for 256k batch (right panel of Figure `fig:bsz`); swept 1-100 | [L:379], [L:408], [L:395] |
| Warmup | 600 steps (360m), 1200 steps (660m); shorter runs 360m: 400, 400, 500, 525 steps for fractions 0.5, 0.625, 0.75, 0.875; 660m: 600, 750, 900, 1050; 360m at 256k batch: 4000 steps of 25000 | [L:642] |
| Sequence length / batch / duration | sequence 1024; token batch 2048k about 2m; about 20x parameters in tokens ("Chinchilla optimal"): 210m 1600 steps (about 3.3b tokens), 360m 3200 steps, 660m 6400 steps | [L:583] |
| Learning rate | swept over $\{.1,.0316,.01,\ldots,3.16\times10^{-4}\}$ for each optimizer; the selected values are not given in the TeX | [L:591], [L:601], [L:609] |
| DistributedShampoo exponent | $-1/2.5$ for both 1D and 2D parameters (DistributedShampoo authors report $-1/2$ or $-1.82/4\approx-1/2.2$ optimal) | [L:578] |
| DistributedShampoo $\epsilon_{\text{shampoo}}$, $\beta_{\text{shampoo}}$ | $10^{-12}$, $0.95$ (0.99 at 256k batch) | [L:578], [L:627] |
| GaLore | scale $\alpha=1$ (full-rank version) | [L:580] |

Hyperparameter-count claim: SOAP has "only one additional hyperparameter compared to AdamW: preconditioning frequency" [L:88].

## 5. Theorems, lemmas, propositions, corollaries

**Algorithm `alg:shampoo_ideal`** (idealized Shampoo with power $1/2$) [L:249-261]: sample $B_t$; $G_t\leftarrow-\nabla_W\phi_{B_t}(W_t)$; $L\leftarrow\mathbb E_B[G_BG_B^T]$; $R\leftarrow\mathbb E_B[G_B^TG_B]$; $\hat H\leftarrow L\otimes R/\mathrm{Trace}(L)$; $W_t\leftarrow W_{t-1}-\eta\hat H^{-1/2}G_t=W_{t-1}-\eta L^{-1/2}G_tR^{-1/2}/\mathrm{Trace}(L)^{-1/2}$ [L:252-257].

**Algorithm `alg:shampoo_adafactor`** (idealized Adafactor in Shampoo's eigenspace) [L:263-284]: same $L,R$; $Q_L\leftarrow\texttt{Eigenvectors}(L)$, $Q_R\leftarrow\texttt{Eigenvectors}(R)$; $G_t'\leftarrow Q_L^TG_tQ_R$; $G_B'\leftarrow Q_L^TG_BQ_R$; $A=\mathbb E_B[G_B'\odot G_B']\mathbf 1_m$; $C=\mathbf 1_n^\top\mathbb E_B[G_B'\odot G_B']$; $\hat V_t=AC^T/(\mathbf 1_n^\top A)$ (elementwise division); $G_t''\leftarrow G_t'/(\sqrt{\hat V_t}+\epsilon)$; $G_t'''\leftarrow Q_LG_t''Q_R^T$; $W_t\leftarrow W_{t-1}-\eta G_t'''$ [L:266-280].

**Claim `claim:eq`** [L:286-289]: "Algorithms `alg:shampoo_ideal` and `alg:shampoo_adafactor` are equivalent."
Proof idea [L:290-303]: rotate $G_t$ into the basis $Q_L,Q_R$. With $\lambda_i,\mu_j$ the eigenvalues of $\mathbb E_B[G_BG_B^T]$ and $\mathbb E_B[G_B^TG_B]$, Algorithm 1 scales coordinate $(i,j)$ by $(\lambda_i\mu_j/\sum_i\lambda_i)^{-1/2}$ and Algorithm 2 by $(A_iC_j/\sum_iA_i)^{-1/2}$. It shows $A_i=\lambda_i$ via $A_i=\mathbb E_B[\sum_j(G_B')_{ij}^2]=\mathbb E_B[\sum_j(u_i^TG_Bv_j)^2]=\mathbb E_B[\|u_i^TG_B\|^2]=\mathbb E_B[u_i^TG_BG_B^Tu_i]=\lambda_i$ (the $v_j$ form a basis, $u_i$ eigenvectors of $L$); "an analogous argument shows $C_j=\mu_j$". Uses only that $Q_L,Q_R$ are orthogonal eigenvector matrices of the dataset averages.

No other formal statements. Footnote [L:80]: given the connection, the results of Morwani et al. ("whyshampoo") "can be interpreted as showing that the eigenbasis provided by Shampoo's preconditioner is close to the optimal basis for running Adafactor".

## 6. Derivation logic / heuristics

1. Shampoo exponent $1/2$ (rather than $1/4$) is already recommended in practice (Anil et al.; DistributedShampoo) and corresponds to the optimal Kronecker approximation of Adagrad (Morwani et al.) [L:78, L:242].
2. Equivalence (Claim `claim:eq`): Shampoo with the three modifications $=$ Adafactor in Shampoo's eigenbasis [L:240-289].
3. Practical gaps [L:305-306]: with running averages and infrequent eigendecompositions, Shampoo's learning-rate adaptivity is limited to updates of $L,R$ (practical grafting gives one scalar per layer); in the eigenbasis, second moments $A,C$ (or $V$) are cheap and can be updated every step.
4. Hence SOAP: run Adam (rather than Adafactor, for generality) in the eigenbasis, with $V$ updated every step in the current basis and $Q_L,Q_R$ refreshed every $f$ steps; momentum stays in the original space and is rotated each step [L:306-320, L:183-185].
5. Robustness to $f$: because $V$ keeps updating every step in the (stale) rotated basis [L:70].
6. Batch-size study design [L:417]: when batch size is decreased by a factor $k$, the preconditioning frequency is increased by the same factor, to keep the FLOPS / wall-clock overhead of eigenvector computation consistent with the 2m-batch setting. The authors note that the product of batch size and frequency being constant "may not be optimal" [L:422].

## 7. Empirical claims

- Main results (Figures `fig:main`, `fig:main360`, `fig:prec_overhead`) [L:107-112, L:376-389, L:359-364]: at 2m batch, $f=10$, 360m and 660m, Chinchilla-optimal tokens: SOAP reduces iterations by $\ge40\%$ and wall-clock time by $\ge35\%$ vs AdamW and about $20\%$ vs Shampoo [L:110, L:386]. Efficiency calculation: run SOAP with a cosine schedule on $.5,.625,.75,.875$ of the data, fit $a+bN^{-\beta}$ to the final losses, read off where the fit reaches AdamW's / Shampoo's final loss [L:369]. Throughput measured on a single H100 with gradient accumulation [L:367].
- Frequency (Figure `fig:main` right) [L:395-400]: for all $f\in[1,100]$ both SOAP and Shampoo outperform AdamW; at $f=1$ SOAP and Shampoo are quite close; at higher $f$ both degrade but SOAP "significantly slower".
- Critical batch size (Figure `fig:bsz`) [L:414-422]: 360m, target loss 2.842 = AdamW at batch 256k and Chinchilla-optimal tokens; SOAP needs fewer steps at all batch sizes and tracks linear scaling closer than AdamW; at 256k batch SOAP reduces iterations by 25% vs AdamW and about 10% vs Shampoo, wall-clock $\ge15\%$ vs AdamW and about 10% vs Shampoo [L:422]. Presented as preliminary.
- Longer runs (Figure `fig:long`) [L:429-439]: SOAP maintains its advantage over Adam for runs with #tokens = 100x model size.
- Variants (Figure `fig:factor`) [L:447-462]: Adafactor instead of Adam gives a negligible loss increase; one-sided gives a larger increase but still performs on par with or marginally better than Shampoo; factorized + one-sided still beats AdamW with smaller space than AdamW [L:453, L:490].
- Space (for $m>n$) [L:476]: $2m^2$ ($L,Q_L$) $+\,2n^2$ ($R,Q_R$) $+\,3mn$ (gradient, $M$, $V$); same as DistributedShampoo; AdamW $3mn$. One-sided: $2\min(m,n)^2+3mn$; Adafactor variant saves $mn$; both: $2\min(m,n)^2+2mn$ [L:484-486].
- Time overhead [L:497-499, L:520-522]: per step SOAP overhead $m^3+n^3+2m^2n+2mn^2$ (Shampoo $m^3+n^3+m^2n+n^2m$). Adafactor variant: $m^3+n^3+m^2n+n^2m+\max(m,n)^2\min(m,n)+\min(m,n)^3$; one-sided: $\min(m,n)^3+2\min(m,n)^2\max(m,n)$; both: $\min(m,n)^2\max(m,n)+2\min(m,n)^3$. Using QR power iteration performs as well as fresh `eigh` across frequencies (Figure `fig:linalg-runtime`) [L:501-509]; overhead has a non-zero asymptote in $f$ from the per-step matmuls [L:514].
- GaLore (Appendix `app:galore`) [L:686-699]: 210m only; sweeps over LR $\{3.16\times10^{-4},10^{-3},3.16\times10^{-3},10^{-2}\}$, frequency $\{10,50,200\}$, one/two-sided, $\beta_2=.99$, $\beta_1=.9$; best GaLore final loss 3.12 vs best Shampoo 3.10.
- Tuning protocol [L:358, L:585-642]: LR sweep, then two-dimensional sweeps (LR x another hyperparameter) around the best three LRs. AdamW (360m, 2m batch): $\beta_1,\beta_2\in\{0.9,0.95,0.99\}$ gave no benefit [L:592-596]. DistributedShampoo: $\epsilon_{\text{shampoo}}\in\{10^{-11},10^{-12},10^{-13}\}$, $\beta_{\text{shampoo}}\in\{.9,.95,.975\}$, exponents $(e_1,e_2)\in\{(2,2),(2.5,2.5),(3,3),(2,4)\}$, gains $<.004$ [L:602-607]. SOAP: LR only [L:609]. For 660m and shorter runs only LR is swept over the best three LRs of the standard-length run [L:596, L:607, L:640].
- Models [L:571]: OLMo-based decoder-only; widths 1024 / 1024 / 1408 and depths 12 / 24 / 24 for 210m / 360m / 660m (non-embedding parameters); MLP hidden 4x width; GeLU; RoPE; attention head dimension 64; PyTorch default LayerNorm; QK layer norm; no biases in linear layers or LayerNorms; bf16 mixed precision.
- Seeds: not stated in the TeX.

## 8. Reference code pointers

- SOAP implementation: https://github.com/nikhilvyas/SOAP/tree/main [L:70, L:330].
- DistributedShampoo (Shi et al.) implementation used for Shampoo; OLMo codebase for models; official GaLore implementation; SOAP and GaLore implemented "starting from an older version of Pytorch implementation of AdamW" [L:571-573].
- Pseudocode in the paper: Algorithms `alg:shampoo_ideal`, `alg:shampoo_adafactor`, `alg:SOAP`, `alg:eigenvectors` (Sections 4-5 above, exact).

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

- VERIFIED (sign): Algorithms `alg:shampoo_ideal`, `alg:shampoo_adafactor` and `alg:SOAP` define $G\leftarrow-\nabla_W\phi_{B_t}(W_t)$ [L:253, L:267, L:312] and then update $W\leftarrow W-\eta(\cdot)$ [L:257, L:280, L:321]. With $G$ the negative gradient, $W-\eta\,\mathrm{precond}(G)$ ascends the loss. The sign of the update or of $G$ is a typo (the pseudocode is otherwise consistent with a descent step if $G=+\nabla$).
- VERIFIED (dimensions): in Algorithm `alg:shampoo_adafactor`, $G_B'$ is $m\times n$, but $A=\mathbb E_B[G_B'\odot G_B']\mathbf 1_m$ [L:275] multiplies an $m\times n$ matrix by $\mathbf 1_m$ (should be $\mathbf 1_n$ to give $A\in\mathbb R^m$), $C=\mathbf 1_n^\top\mathbb E_B[\cdot]$ [L:276] should be $\mathbf 1_m^\top$, and $\hat V_t=AC^T/(\mathbf 1_n^\top A)$ [L:277] should have $\mathbf 1_m^\top A$. The same $\mathbf 1_m$ appears in the proof ($A_i=e_i^T\mathbb E_B[G_B'\odot G_B']\mathbf 1_m$, [L:295]) where the next line sums over $j\in[n]$ [L:296].
- VERIFIED (typing): even with the indices fixed, $C=\mathbf 1_m^\top\mathbb E_B[\cdot]$ is a row vector, so $AC^T$ [L:277] is ill-typed; it should be $AC$.
- VERIFIED: Algorithm `alg:SOAP` line 318 uses $\hat V_t$ but only $V$ is defined (line 317); $\hat V_t$ is the bias-corrected second moment, which the caption says is omitted [L:330]. $t$ is used in `t % f == 0` [L:325] without $t$ being defined in the box.
- SUSPECTED: the proof of Claim `claim:eq` and the algorithm differ by $\epsilon$: Algorithm 2 divides by $\sqrt{\hat V_t}+\epsilon$ [L:278] while Algorithm 1 has no $\epsilon$; the claimed equivalence holds only for $\epsilon=0$. The Claim does not say so.
- SUSPECTED: the proof assumes $Q_L,Q_R$ are the exact eigenvectors of the dataset averages and in the proof "$u_i$", "$v_j$" are used without being defined (eigenvectors of $L$ and $R$ respectively; inferred from [L:297-300]). Distinct eigenvalues are not assumed, but with repeated eigenvalues the eigenbasis is not unique; the proof does not depend on the choice since it only uses orthonormality and the eigen-equation.
- Appendix sweeps say "256 batch size" [L:612, L:621, L:630] where the batch is 256k tokens (matching [L:408]).
- Two "Discussion" sections appear in the TeX [L:531, L:539] (one is likely a leftover; the second contains the limitations statement).

### 9b. Discrepancies with our files

- `docs/research/preconditioned_transfer.md:21` writes "SOAP $e_L,e_R\in\{0,1\}$ = which sides are rotated". This paper's default SOAP rotates both sides ($e_L=e_R=1$); the one-sided variant ($Q=I$ on the larger side) is at [L:450-451]. Consistent, with the note that the paper's default is both sides rotated and 1D parameters use AdamW [L:347], and fixes huge dimensions to identity [L:349].
- `docs/research/preconditioned_transfer.md:142` lists "SOAP LR 3.2e-2" and "β1 0.95" as another paper's tuned values (the precond_transfer paper's experiments), not this paper's. The "SOAP LR 3.2e-2" is SOAP's; the "β1 0.95" there belongs to Muon, not SOAP. This paper's selected learning rates are not stated in the TeX [L:609], so there is nothing to compare. This paper's default $\beta_1=0.95$ is at [L:575].
- `docs/research/preconditioned_transfer.md:42-48,77-78` derives SOAP's width/depth LR and $\epsilon$ rules; this paper contains no LR/$\epsilon$-scaling rules for SOAP, so these are not comparable to this paper. Our note's picture "rotate $G$ into eigenbases of $L,R$ and apply Adam-style elementwise normalisation" matches Algorithm `alg:SOAP` lines 313-320.
- `tests/references.py` has no SOAP entry (`grep -i soap tests/references.py` is empty).
