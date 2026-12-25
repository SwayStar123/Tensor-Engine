# Let's Scale Step by Step: Compute-Efficient Hyperparameter Transfer for Large-Scale Mixture-of-Experts
arXiv 2608.20061v1 · Nayeon Kim, Hojin Lee, Yunju Bak, Jaesun Park, Boseop Kim (Kakao Corp., Upstage AI) [L:45-49] · source: references/papers/moe_step/colm2026_conference.tex (single content file; figures are PDFs in `img/`)

Anchor convention: `[L:N]` = `[tex: colm2026_conference.tex:N]`, relative to `references/papers/moe_step/`. TeX lines starting with `%` are commented out and are not transcribed.

## 1. Scope and setting

- Two steps: $\mu$P transfer of the learning rate across model width, then a fitted regression of the optimal lr against the token budget [L:78-80, L:173].
- Architecture: MoE Transformer with Multi-head Latent Attention (MLA) [L:333, L:565]; dense MLA models as a preliminary check [L:572]. Optimizer: Muon [L:324].
- Scaling axis: width, with the number of experts growing with it; depth fixed [L:221, L:223, L:566].
- No derivation or theorem: the width table follows $\mu$-Transfer [L:181]; the token law is an empirical regression [L:286-292].
- Batch size is deliberately not parameterized; it is fixed to maximize GPU efficiency [L:241, L:245].

## 2. Notation and definitions

- $\mathrm{fan\_in}$, $\mathrm{fan\_in_{base}}$: fan-in in the width-scaled model and the base proxy [L:215].
- Vector-like: "exactly one infinitely expandable dimension" (embeddings, biases, expert FC2 weights) [L:190]. Matrix-like: two (FFN, attention, router, expert FC1 weights) [L:192]. No parameter is scalar-like [L:182].
- $d_\text{model}$ hidden size, $n_\text{experts}$ total experts [L:332]; $d_\text{expert}$ expert intermediate size, $k$ active experts, $d_\text{ff}=k\times d_\text{expert}$ [L:559, L:567]; $\lambda_\text{routed}$ routed scaling factor [L:559].
- $\eta$ lr, $B$ token budget, $\eta^*$ optimal lr, $\mathcal L$ validation loss [L:274, L:286]; $\beta,\gamma$ regression coefficients [L:292]; $\alpha$ EMA smoothing factor [L:266-269].

## 3. Assumptions

- Depth is not scaled, because depth transfer is unstable [L:221]. Head dimension fixed, number of heads proportional to hidden size [L:221].
- MoE: active experts per token and MoE intermediate dimension fixed; total experts and hidden size grow [L:223, L:567]. Total scale, active scale and sparsity are coupled, not independent axes [L:227]; "changing the active ratio" adds no change of each expert's fan-in or fan-out beyond width [L:228].
- MLA: the query and key-value low-rank projection dimensions are fixed under width scaling [L:215].
- Learning-rate scaling of matrix-like weights alone preserves $\mu$P (cited, Wortsman et al.) [L:220].
- Proxy runs stopped in the stable phase with EMA of weights stand in for runs with lr decay [L:255, L:258].

## 4. Rules / parameterization tables

### 4.1 Width table `tab:dense-mup` [L:200-218] (cited from $\mu$-Transfer [L:181]; dense and MoE [L:215])

| Quantity | I/O embeddings and all biases (vector-like) | Hidden weights (vector-like) | Hidden weights (matrix-like) | anchor |
|---|---|---|---|---|
| Init variance | $0.04$ | $\mathrm{fan\_in_{base}}/\mathrm{fan\_in}$ | $\mathrm{fan\_in_{base}}/\mathrm{fan\_in}$ | [L:209] |
| LR scaling factor | $1$ | $1$ | $\mathrm{fan\_in_{base}}/\mathrm{fan\_in}$ | [L:211] |

- The factor multiplies the lr of the parameter's update [L:215]. Vector-like parameters get init only; matrix-like get init and lr scaling [L:183, L:220].
- MLA up-projections have the fixed low-rank dimension as fan-in, so their factor is 1 [L:215].
- Router and expert FC1 are matrix-like; expert FC2 is vector-like because its effective input is bounded by the fixed active experts and intermediate dimension [L:195]. FFN and attention weights are matrix-like [L:192]; in the dense models all fully connected MLP layers are [L:573].
- The table has no multiplier row. The paper states nothing on forward or logit multipliers, attention-logit scaling or norm gains, and leaves a per-expert lr to future work [L:493].

### 4.2 Muon, AdamW, decay, epsilon

| Quantity | Rule | Basis | anchor |
|---|---|---|---|
| Muon lr | scaled by $0.2\sqrt{\max(A,B)}$, $A,B$ = fan-in and fan-out of the full-rank matrix, to match AdamW's update RMS | cited (Liu et al.) | [L:519] |
| Muon vs AdamW transfer | the adjustment lets the tuned lr and weight decay be reused between AdamW and Muon | cited | [L:519] |
| Parameter groups | which parameters use Muon and which AdamW: not stated | | [L:324] |
| Weight decay | $1\times10^{-1}$, constant in all experiments (every width); decayed parameters and coupling not stated | fixed | [L:520] |
| Router auxiliary z-loss | $5\times10^{-6}$, constant | fixed | [L:520] |
| Epsilon, betas, momentum, Newton-Schulz | not stated | | |
| $\lambda_\text{routed}$ | adjusted per size after Liu et al.'s gate scaling factor; $2.428, 2.442, 2.446, 2.448$ at $n_\text{experts}=16,32,64,128$ | cited; formula not given | [L:335, L:540-543] |

### 4.3 Held fixed and scaled (Table `tab:model-configs`)

| Family | layers | $d_\text{model}$ | $d_\text{ff}$ | heads | experts | anchor |
|---|---|---|---|---|---|---|
| Dense, $\mu$P test | 48 | 384, 768, 1536, 3072 | $4d_\text{model}$ | 4, 8, 16, 32 | - | [L:535-538] |
| MoE, $\mu$P test | 48 | 256, 512, 1024, 2048 | 6144 | 4, 8, 16, 32 | 16, 32, 64, 128 | [L:540-543] |
| MoE, 100B-token study | 32 | 1024, 2048 | 11264 | 16, 32 | 32, 64 | [L:547-548] |
| MoE, 10T-token study | 62 | 1024, 1536, 2048, 4096 | 12288 | 16, 24, 32, 64 | 32, 48, 64, 128 | [L:552-555] |

- In the 10T study the first MoE layer is replaced by a dense layer of intermediate size $k\times d_\text{expert}$ [L:568]. The values of $k$, $d_\text{expert}$ and the latent dimensions are not stated.

### 4.4 Token-horizon law (fitted, not derived)

| Item | Statement | anchor |
|---|---|---|
| Per budget $B$ | $\mathcal L(\eta)=a(\log\eta)^2+b\log\eta+c$, $\eta^*=\exp(-b/2a)$ | [L:278, L:281] |
| Law | $\log\eta^*=\beta\log B+\gamma$ (a power law $\eta^*\propto B^\beta$), linear regression | [L:286-292] |
| $\beta,\gamma$ | values not stated; the text reports only the direction, "a slight downward trend" (100B study) | [L:364] |
| Fit range | 255B to 502B tokens, after the batch increase has stabilized | [L:393, L:410] |
| Fit quality and output | $R^2=0.95$; $\eta^*=3.85\times10^{-4}$ at 10T tokens | [L:393, L:411] |
| Points | $\eta^*$ estimated every 10B tokens (EMA every 2B); total number not stated | [L:407] |
| Proxy | 10.8B total / 3.3B active, 1/4 width of the 155B / 17B target, trained about 500B tokens | [L:407] |
| Batch | 8M tokens, raised to 32M after 200B (10T study); 8M (100B study); 0.5M ($\mu$P test) | [L:523-524] |
| EMA | $\theta_\text{EMA}^{(t)}=\alpha\theta_\text{EMA}^{(t-1)}+(1-\alpha)\theta^{(t)}$, $\alpha=0.6$, about every 2B tokens | [L:266, L:269-270] |
| Schedule | WSD for the long runs; cosine with minimum lr $10^{-5}$ for the $\mu$P test | [L:251, L:521] |
| Scheduled batch size | regression restricted to points after the dynamics stabilize | [L:295] |

## 5. Theorems, lemmas, propositions, corollaries

None.

## 6. Derivation logic / heuristics

1. Classify parameters by the number of width-expandable dimensions; apply $\mu$-Transfer's init to vector- and matrix-like, lr scaling to matrix-like only [L:181-183, L:220].
2. Experts grow with width while active experts and expert size are fixed, so no expert's fan-in or fan-out changes beyond width scaling (appeal to the spectral condition) [L:228].
3. The Muon rescale $0.2\sqrt{\max(A,B)}$ [L:519] and the $\mu$P factor [L:215] both multiply the lr; the paper does not write out the composition.
4. Token law: parabola vertex per budget, then a line in log-log space [L:274-292].

## 7. Empirical claims

- Width transfer, MoE ($1\times$ to $8\times$, 1.3B tokens, batch 0.5M, lr grid $\{1,3,6\}\times10^{-4},\{1,3,4,6\}\times10^{-3},\{1,3\}\times10^{-2}$): the optimum transfers under $\mu$P and shifts under standard parameterization [L:336-340, L:523]. Dense models: the same [L:578-579]. Optimal values are only in the figures.
- 100B study: fitted parabolas of the proxy and the $2\times$ model agree in curvature and vertex at 40B to 100B tokens [L:349, L:368]; lr grid $6\times10^{-4},\{1,3,6\}\times10^{-3}$ [L:362].
- Held-out check: fit on the first 11 budgets (about 255B-350B), predict five budgets near 500B; mean discrepancy about 4.4% [L:621-623, L:643]. Table `tab:heldout_lr` [L:632-636]:

| Budget | predicted | actual | ratio |
|---|---|---|---|
| 462.7B | $9.57\times10^{-4}$ | $9.26\times10^{-4}$ | 1.033 |
| 472.6B | $9.53\times10^{-4}$ | $9.22\times10^{-4}$ | 1.034 |
| 482.5B | $9.49\times10^{-4}$ | $8.97\times10^{-4}$ | 1.058 |
| 492.4B | $9.45\times10^{-4}$ | $8.99\times10^{-4}$ | 1.052 |
| 502.3B | $9.41\times10^{-4}$ | $9.01\times10^{-4}$ | 1.045 |

- The 155B / 17B model trained for 10T tokens with the predicted lr had a stable loss; no sweep at full scale checks its optimality [L:440, L:484].
- The effect of sparsity is not separated from width [L:495].

## 8. Reference code pointers

None; an internal fork of Megatron-LM [L:327].

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

- SUSPECTED (definition does not produce the classification): matrix-like means two expandable dimensions [L:192], but each expert's FC1 maps $d_\text{model}$ to the fixed $d_\text{expert}$ [L:223, L:567], as each MLA down-projection ("attention", listed matrix-like [L:192]) maps to a fixed latent width [L:215]: one expandable dimension each. Counting the stacked expert index instead gives FC1 two, but then FC2 has two as well and is excepted only for its bounded effective input [L:195]; the same bound on FC1's output is not applied. The factor $\mathrm{fan\_in_{base}}/\mathrm{fan\_in}$ is what an AdamW-like maximal update needs for both; the rule in effect follows the growth of fan-in.
- Omitted row (not an error): the table has no multiplier row, and the unembedding has init variance $0.04$ and lr factor 1 [L:206-211]. Logits $f_i=\sum_{j\le n}U_{ij}h_j$ with $\Theta(1)$ activations have variance $0.04\sum_j h_j^2=\Theta(n)$; an AdamW-like step of size $\eta$ per entry, correlated with $h$, moves $f_i$ by $\eta\sum_j|h_j|=\Theta(n)$. Neither is width-stable as tabled; with $\mu$-Transfer's $1/d_\text{model}$ output multiplier, which the paper cites but does not restate, both cells are $\mu$P's.
- SUSPECTED: "Init. Var $=\mathrm{fan\_in_{base}}/\mathrm{fan\_in}$" [L:209] has no base variance: every hidden weight would have unit variance in the base model. A factor $\sigma_\text{base}^2$ (perhaps the 0.04 of the first column) seems to be missing; the exponent is unaffected.
- SUSPECTED: Muon "scaling the learning rate" by $0.2\sqrt{\max(A,B)}$ [L:519] read literally also multiplies an lr-multiplied decoupled weight decay, so decay would grow as $\sqrt{\max(A,B)}$, against the stated reuse of the AdamW weight decay [L:519]. Liu et al. scale only the orthogonalised update (`docs/papers/muon_scalable.md` [2:79-81]).
- VERIFIED (recomputation from the paper's table): the held-out predictions [L:632-636] give $\beta\approx\ln(9.41/9.57)/\ln(502.3/462.7)=-0.205$ for the 255B-350B fit (about $-0.19$ to $-0.22$ within rounding), which extrapolates to about $5.1\times10^{-4}$ at 10T, $1.3\times$ the $3.85\times10^{-4}$ of the full-range fit [L:411]. The check covers $1.4\times$ beyond its fit range [L:621-623], the target lies $20\times$ beyond the data; "high fidelity" at 10T [L:80] is not tested.
- SUSPECTED: an lr law "robust regardless of the batch size" [L:246] is claimed, but each fit is at one batch schedule [L:524] and batch is never varied against $\eta^*$.
- Gap: $\beta$, $\gamma$, the number of regression points, the Muon/AdamW split, $\epsilon$, betas and momentum, $k$, $d_\text{expert}$ and latent dimensions are not stated.

### 9b. Discrepancies with our files

- No rule in `tests/references.py` or `tensor_engine/` predates this transcription (`grep` for the id and title).
- Composing [L:519] with [L:211] (our arithmetic), the width exponent of the factor on the raw orthogonalised update is $-\tfrac12$ for square, FC1, router and down-projection matrices, and $+\tfrac12$ for up-projections and for expert FC2 (factor 1, fan-out $d_\text{model}$), if these use Muon.
- Router: hidden-like here (both dimensions grow) [L:192, L:195], output-like in `docs/papers/mup_moe.md:76` [L:408] (fixed number of experts): differing assumption, not a conflict.
- Engine comparison (`MOE_STEP`, `tests/test_mlp_width.py`): hidden init variance $\propto1/\text{fan-in}$ and AdamW lr factor $\propto1/\text{fan-in}$ agree, as do the input embedding's cells. The output embedding's width-free init fixes an output multiplier $1/\text{fan-in}$ in the engine ($\mu$-Transfer's, omitted from the table), and its lr factor 1 agrees in that gauge. The lr factor is recorded as AdamW's and as Muon's (the paper does not say which parameters use which); bias cells are not recorded. Disagreement: the Muon step, lr factor $1/\text{fan-in}$ on top of $0.2\sqrt{\max(A,B)}$, has spectral norm $n^{-1/2}$ against the engine's $n^0$ (the same composition as `muon_completep`'s Muon-paper rule; neither factor is derived here).

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX.

`moe_step/colm2026_conference.tex`:

```tex
Second, we extend this transferability along the token dimension by establishing a predictive scaling law. By applying linear regression to the optimal values derived from small proxy models on limited budgets, we successfully extrapolate the ideal learning rate to massive training horizons (e.g., 10 trillion tokens) with high fidelity ($R^2=0.95$). % [L:80]
Since none of our parameters have shapes invariant to model width (i.e., tied to fixed constants such as vocabulary size or context length), we exclude scalar-like parameters. % [L:182]
Vector-like parameters receive $\mu$P initialization only, while matrix-like parameters are subject to both $\mu$P initialization and learning rate scaling, as detailed in Table \ref{tab:dense-mup}. % [L:183]
\textbf{Vector-like} & Parameters that contain exactly one infinitely expandable dimension. & Embeddings, biases, expert FC2 weights \\ % [L:190]
\textbf{Matrix-like} & Parameters that contain two infinitely expandable dimensions. & FFN, attention, router, expert FC1 weights \\ \bottomrule % [L:192]
\caption{Parameter classification by shape invariance to model width. For MoE layers, router parameters and expert FC1 weights are classified as matrix-like parameters, while expert FC2 weights are treated as vector-like since their effective input dimensionality remains bounded by the fixed number of active experts and the fixed MoE intermediate dimension.} % [L:195]
& \textbf{I/O Embeddings \& All Biases} & \textbf{Hidden Weights} & \textbf{Hidden Weights} \\ % [L:206]
& \textbf{(Vector-like)} & \textbf{(Vector-like)} & \textbf{(Matrix-like)} \\ % [L:207]
\textbf{Init. Var} & 0.04 & $\mathrm{fan\_in_{\text{base}}/\mathrm{fan\_in}}$ & $\mathrm{fan\_in_{\text{base}}/\mathrm{fan\_in}}$ \\ % [L:209]
\textbf{LR Scaling Factor} & 1 & 1 & $\mathrm{fan\_in_{\text{base}}/\mathrm{fan\_in}}$ \\ % [L:211]
\caption{$\mu$P and learning rate scaling factors for dense and MoE models. $\mathrm{fan\_in}$ and $\mathrm{fan\_in_{\text{base}}}$ are the fan-in values of the width-scaled model and the base proxy model, respectively. Learning rate scaling factors are multiplied by the learning rate when updating the corresponding parameters. Notably, for MLA, the low-rank projection dimensions for query and key-value are kept fixed during width scaling. Since these serve as the $\mathrm{fan\_in}$ of the corresponding up-projection matrices, the learning rate scaling applied to these matrices has no effect, as the scaling factor reduces to 1.} % [L:215]
Following the findings of \citet{wortsman2024small}, which show that the properties of $\mu$P can be maintained by solely scaling the learning rates for linear layers, we apply learning rate scaling exclusively to matrix-like hidden weights. % [L:220]
As depth scaling is known to be highly unstable for $\mu$P-based hyperparameter transfer \citep{yang2022tensor, wortsman2024small}, we consider only width scaling while keeping the depth (i.e., number of layers) fixed. For attention, the head dimension remains fixed while the number of heads scales proportionally with the hidden dimension \citep{yang2022tensor,wortsman2024small}. % [L:221]
When scaling up the MoE models, we fix the number of active experts per token and the MoE intermediate dimension, while increasing the total number of experts and the hidden dimension. % [L:223]
Under this scaling path, total scale, active scale, and sparsity are coupled rather than treated as independent axes. % [L:227]
This coupling is consistent with the spectral-condition view of $\mu$P: changing the active ratio by increasing the number of experts does not introduce any additional change to the fan-in or fan-out of each individual expert beyond that induced by width scaling, and therefore remains compatible with the same $\mu$P scaling rule \citep{yang2023spectral}. % [L:228]
Given these contradictions and practical constraints, we fix the batch size to maximize GPU efficiency and treat the learning rate as the primary transfer target. % [L:245]
By decoupling learning rate optimization from batch size, we propose a learning rate scaling law that remains robust regardless of the batch size chosen to maximize throughput in a given hardware environment. % [L:246]
To overcome these limitations, we instead terminate proxy runs during the stable phase without decay and apply Exponential Moving Average (EMA) to the model weights. % [L:255]
\theta_{\text{EMA}}^{(t)} = \alpha \cdot \theta_{\text{EMA}}^{(t-1)} + (1 - \alpha) \cdot \theta^{(t)} % [L:266]
We set the smoothing factor to $\alpha=0.6$, placing substantial weight on recent updates while mitigating the influence of unstable dynamics during the early stages of training. % [L:269]
Model checkpoints are updated via EMA at approximately 2B-token intervals, and the resulting checkpoints at every 10B tokens are used for subsequent analysis. % [L:270]
\mathcal{L} (\eta) = a (\log \eta)^2 + b (\log \eta) + c % [L:278]
The vertex of this parabola, $\log \eta^* = -b / 2a$, yields the estimated optimal learning rate ($\eta^* = \exp(-b / 2a)$) for the given token budget ($B$). % [L:281]
\log(\eta^*) = \beta \cdot \log(B) + \gamma % [L:289]
where $\beta$ and $\gamma$ represent the regression coefficients. % [L:292]
In experiments that employ batch size scheduling---increasing the batch size after a predetermined number of steps---we restrict the regression to data points collected after the training dynamics have stabilized following the batch size increase. This ensures that the optimization regime is consistent across the fitted points and avoids artifacts arising from transient instabilities during the batch size transition. % [L:295]
We use the Muon optimizer \citep{jordan2024muon}, which has been shown to accelerate convergence while maintaining competitive performance compared to conventional optimizers (e.g., AdamW \citep{loshchilov2017decoupled}). % [L:324]
We set the base proxy MoE model's hidden dimension ($d_\text{model}$) to 256, the total number of experts ($n_\text{experts}$) to 16, and the number of attention heads to 4. % [L:332]
We then scale the model width by factors of $2\times$, $4\times$, and $8\times$, proportionally increasing the hidden dimension, total number of experts, and number of attention heads. % [L:334]
As the total number of experts increases, the MoE routed scaling factor \citep{liu2024deepseek} is adjusted for each model size, following the gate scaling factor calculation defined by \citet{liu2025muon}. Detailed model configurations are listed in Table \ref{tab:model-configs} in Appendix \ref{Appendix:model-configs}. % [L:335]
As the token budget increases, the optimal learning rate exhibits a slight downward trend. % [L:364]
\caption{(a) Second-order polynomials fitted between the log-transformed learning rate and validation loss for the base proxy MoE model (10.8B total, 3.3B active) at representative token scales (a subset of all scales is shown for visual clarity). The $\bigstar$ markers denote the optimal learning rates derived from the vertex of each parabola. (b) Linear regression in log-log space over these optimal learning rates across token scales ranging from 255B to 502B. The fitted model achieves $R^2=0.95$, enabling a reliable extrapolation of the optimal learning rate $3.85\times10^{-4}$ for the 10T-token pretraining.} % [L:393]
We first train the base proxy model (10.8B total, 3.3B active; corresponding to $1/4\times$ width-scale of the target MoE model size, 155B total and 17B active parameters) for approximately 500B tokens. Both model configurations are listed in Table \ref{tab:model-configs} in Appendix \ref{Appendix:model-configs}. We then estimate the optimal learning rate at 10B-token intervals, utilizing EMA weights computed every 2B tokens. % [L:407]
Following the methodology in Section \ref{sec:2.2.2}, we fit a linear regression model to extrapolate the optimal learning rate for larger token horizons. Specifically, we restrict the fitted data points to token budgets after 255B, ensuring that training dynamics have stabilized following the batch size increase. % [L:410]
As shown in Figure \ref{fig:moe10t-regression}, the linear fit achieves a high $R^2$ score of 0.95, predicting an optimal learning rate of $3.85\times10^{-4}$ for 10T-token training. This demonstrates that the optimal learning rate can be reliably inferred by extrapolating the linear regression from small proxy runs. % [L:411]
We match Muon optimizer's update RMS to that of AdamW by scaling the learning rate by $0.2 \cdot \sqrt{\max (A,B)}$, where $A$ and $B$ are the dimensions of the full-rank matrix parameter (i.e., $\mathrm{fan\_in}$ and $\mathrm{fan\_out}$), following \citet{liu2025muon}. This adjustment allows for the direct transfer and reuse of the tuned learning rate and weight decay between the AdamW and Muon optimizers. % [L:519]
We use weight decay with a coefficient of $1\times10^{-1}$ and the auxiliary z-loss \citep{chowdhery2022palm} with a coefficient of $5\times10^{-6}$, both fixed as constants throughout all experiments. % [L:520]
For validating $\mu$P for MoE with small-scale runs in Section \ref{lrmup}, we employ the cosine learning rate scheduler \citep{loshchilov2016sgdr} with a fixed minimum learning rate of $1\times10^{-5}$, varying only the maximum learning rate following \citet{wortsman2024small} and \citet{li2025predictable}. All other experiments use WSD scheduler \citep{hu2024minicpm}. % [L:521]
We use a fixed batch size of 0.5M tokens for experiments in Section \ref{lrmup} and 8M tokens for Section \ref{lrmup100B}. % [L:523]
For Section \ref{lrmup10T}, we increase the batch size from 8M tokens to 32M tokens after training on 200B tokens. % [L:524]
\textbf{Dense} Base proxy & 0.24B & 0.24B & 48 & 384 & 1536 & 4 & - & - \\ % [L:535]
\textbf{Dense} $2\times$ scale & 0.7B & 0.7B & 48 & 768 & 3072 & 8 & - & - \\ % [L:536]
\textbf{Dense} $4\times$ scale & 2.27B & 2.27B & 48 & 1536 & 6144 & 16 & - & - \\ % [L:537]
\textbf{Dense} $8\times$ scale & 8.02B & 8.02B & 48 & 3072 & 12288 & 32 & - & - \\ % [L:538]
\textbf{MoE} Base proxy & 0.6B & 0.3B & 48 & 256 & 6144 & 4 & 16 & 2.428 \\ % [L:540]
\textbf{MoE} $2\times$ scale & 2.2B & 0.7B & 48 & 512 & 6144 & 8 & 32 & 2.442 \\ % [L:541]
\textbf{MoE} $4\times$ scale & 8B & 1.5B & 48 & 1024 & 6144 & 16 & 64 & 2.446 \\ % [L:542]
\textbf{MoE} $8\times$ scale & 30.7B & 3.6B & 48 & 2048 & 6144 & 32 & 128 & 2.448 \\ % [L:543]
\textbf{MoE} Base proxy & 5.6B & 1.8B & 32 & 1024 & 11264 & 16 & 32 & 2.442 \\ % [L:547]
\textbf{MoE} $2\times$ scale & 20.7B & 3.8B & 32 & 2048 & 11264 & 32 & 64 & 2.446 \\ % [L:548]
\textbf{MoE} Base proxy & 10.8B & 3.3B & 62 & 1024 & 12288 & 16 & 32 & 2.442 \\ % [L:552]
\textbf{MoE} $1.5\times$ scale & 23B & 4.9B & 62 & 1536 & 12288 & 24 & 48 & 2.445 \\ % [L:553]
\textbf{MoE} $2\times$ scale & 40.2B & 6.9B & 62 & 2048 & 12288 & 32 & 64 & 2.446 \\ % [L:554]
\textbf{MoE} $4\times$ scale & 155B & 17B & 62 & 4096 & 12288 & 64 & 128 & 2.448 \\ % [L:555]
For the MoE models, we keep both the intermediate dimension of the expert MLP layers ($d_\text{expert}$) and the number of active experts ($k$) fixed during width-scaling. As a result, $d_\text{ff}=k\times d_\text{expert}$ remains unchanged. % [L:567]
Furthermore, for the experiments in Section \ref{lrmup10T} and Section \ref{ourmodel}, we replace the first layer of the MoE model with a single dense layer whose intermediate dimension equals the activated intermediate dimension of the MoE layers (i.e., $k\times d_\text{expert}$). % [L:568]
For MLP layers in dense models, all fully connected layers are considered as the matrix-like hidden weights (Table \ref{tab:params}). % [L:573]
Specifically, among the token-budget data points in the 255B--500B range, we use only the first 11 budgets (approximately 255B--350B) to fit the extrapolation model. % [L:621]
462.7B & $9.57\times10^{-4}$ & $9.26\times10^{-4}$ & $1.033\times$ \\ % [L:632]
472.6B & $9.53\times10^{-4}$ & $9.22\times10^{-4}$ & $1.034\times$ \\ % [L:633]
482.5B & $9.49\times10^{-4}$ & $8.97\times10^{-4}$ & $1.058\times$ \\ % [L:634]
492.4B & $9.45\times10^{-4}$ & $8.99\times10^{-4}$ & $1.052\times$ \\ % [L:635]
502.3B & $9.41\times10^{-4}$ & $9.01\times10^{-4}$ & $1.045\times$ \\ % [L:636]
As shown in Table \ref{tab:heldout_lr}, the predicted optimal learning rates (Predicted Optimal LR) closely match the independently estimated optima using Eq. \eqref{eq:parabola} (Actual Optimal LR), with an average discrepancy of $\approx 4.4\%$. % [L:643]
```
