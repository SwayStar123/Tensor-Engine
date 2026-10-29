# NorMuon: Making Muon more efficient and scalable
arXiv 2510.05491v1 · Zichong Li, Liming Liu, Chen Liang, Weizhu Chen, Tuo Zhao (Georgia Tech, Microsoft) [L:100] · source: references/papers/normuon/main.tex (single content file; `reference.bib`/`main.bbl` are the bibliography, `figures/` the plots)

Anchor convention: `[L:N]` = `[tex: main.tex:N]`, relative to `references/papers/normuon/`. Paper labels are given as `label`. Lines starting with `%` are commented out and not transcribed. Algorithm line numbers in the paper's own text count `\State` lines inside the box (Input = 1).

## 1. Scope and setting

- Optimizer paper: Muon's orthogonalised update followed by a per-neuron (row-wise) second-moment normalisation, "Neuron-wise Normalized Muon" [L:116]. Also a distributed implementation under FSDP2 [L:116, L:318-326].
- Applies to 2D hidden weight matrices; "scalar parameters, bias vectors, embeddings, and unembedding layers continue to use standard optimizers such as Adam" is stated for Muon in general [L:247]. The algorithm boxes take "2D weights" [L:275, L:332]. The paper does not say which optimizer or lr the non-matrix parameters get in its own runs.
- No theory beyond one remark on idealised orthogonalisation [L:314]; everything else is empirical. No width / batch / duration transfer claim. Depth: lr scaled by Depth-$\mu$P in the 1.1B / 5.4B runs [L:383]; no claim of lr transfer from AdamW.
- Scales: 124M, 350M (Modded-NanoGPT, FineWeb), 1.1B, 5.4B (SlimPajama, 50B tokens) [L:368, L:381, L:635].

## 2. Notation and definitions

- $W\in\mathbb R^{m\times n}$ weights, $L$ loss, $\eta$ learning rate, $(\beta_1,\beta_2)$ momentum parameters, $\varepsilon$ "perturbation parameter", $\lambda$ weight decay [L:275]. $\mathbf M_t\in\mathbb R^{m\times n}$ first-order momentum, $\mathbf v_t\in\mathbb R^m$ per-neuron second-order momentum, both initialised to $\mathbf 0$ [L:276]. A "neuron" is a row [L:308]; per [L:606], up-projection matrices are the $m>n$ ones, i.e. rows index output units.
- $\operatorname{mean}_{\text{cols}}$ mean over columns (one scalar per row) [L:281]; $\mathrm{ExpandRows}(\mathbf v_t)\in\mathbb R^{m\times n}$ [L:282]; $\oslash$ element-wise division [L:283]; $\mathrm{NS5}$ Newton-Schulz orthogonaliser [L:239].
- Muon background (momentum $\mu$, non-EMA form) [L:237-241]: $M_t=\mu M_{t-1}+\nabla L(W_{t-1})$, $O_t=\mathrm{NS5}(M_t)$, $W_t=W_{t-1}-\eta_tO_t$, $M_0=\mathbf 0$.
- $\mathrm{Ortho}(M)=\arg\min_O\{\|O-M\|_F:O^\top O=I\text{ or }OO^\top=I\}$ [L:243]. Newton-Schulz: $X_0=M_t/\|M_t\|_F$, $N$ iterations ("typically $N=5$") of $X_k=aX_{k-1}+b(X_{k-1}X_{k-1}^\top)X_{k-1}+c(X_{k-1}X_{k-1}^\top)^2X_{k-1}$, $O_t=X_N$; "The coefficients $(a,b,c)$ are carefully chosen such that singular values of the update matrix converge toward unity" (values not given) [L:244-247].

## 3. Assumptions

- Idealised case: "the per-neuron norm would be strictly 1 for full-rank matrix with $m\leq n$" when $O_t$ is strictly orthogonalised [L:314]. The paper argues normalisation is still helpful because orthogonalisation is approximate in practice [L:314].
- The Adam / Adam-mini description "without exponential moving averages (EMAs)... apply $L^2$ normalization at the per-coordinate and per-neuron levels respectively" [L:166].
- No other stated assumptions.

## 4. Rules / parameterization tables

**Algorithm `algo:main` (NorMuon)** [L:271-289]:

| line | step | anchor |
|---|---|---|
| in | $\mathbf W_0\in\mathbb R^{m\times n}$, loss $L$, $\eta$, $(\beta_1,\beta_2)$, $\varepsilon$, $\lambda$ | [L:275] |
| init | $\mathbf M_0\leftarrow\mathbf 0\in\mathbb R^{m\times n}$, $\mathbf v_0\leftarrow\mathbf 0\in\mathbb R^m$ | [L:276] |
| 4 | $\mathbf G_t\leftarrow\nabla_{\mathbf W}L(\mathbf W_t)$ | [L:278] |
| 5 | $\mathbf M_t\leftarrow\beta_1\mathbf M_{t-1}+(1-\beta_1)\mathbf G_t$ | [L:279] |
| 6 | $\mathbf O_t\leftarrow\mathrm{NS5}(\mathbf M_t)$ | [L:280] |
| 7 | $\mathbf v_t\leftarrow\beta_2\mathbf v_{t-1}+(1-\beta_2)\operatorname{mean}_{\text{cols}}(\mathbf O_t\odot\mathbf O_t)$ | [L:281] |
| 8 | $\mathbf V_t\leftarrow\mathrm{ExpandRows}(\mathbf v_t)$ | [L:282] |
| 9 | $\widehat{\mathbf O}_t\leftarrow\mathbf O_t\oslash(\sqrt{\mathbf V}_t+\varepsilon)$ | [L:283] |
| 10 | $\hat\eta=0.2\,\eta\sqrt{mn}/\|\widehat{\mathbf O}_t\|_F$ | [L:284] |
| 11 | $\mathbf W_{t+1}\leftarrow\mathbf W_t-\eta\lambda\mathbf W_t-\hat\eta\widehat{\mathbf O}_t$ | [L:286] |

Text: the second moment is on the orthogonalised update (not the gradient), per row; "$\mathbf v_t$ requires minimal additional memory overhead, storing only $m$ scalars" [L:294-295]. After row-normalisation "the resulting direction has a much larger norm. Hence, during the update, we add a learning rate scaling following \citep{muon} to keep a similar RMS norm to match Adam's RMS norm (line 10)" [L:312]. The weight-decay term uses $\eta$, not $\hat\eta$ [L:286].

**Distributed NorMuon** (`alg:distributed`) [L:328-349]: same update per shard, with $\hat\eta=0.2\eta\sqrt{\mathrm{Numel}(\widehat{\mathbf O}^{(i)}_{\text{shard}})}/\|\widehat{\mathbf O}^{(i)}_{\text{shard}}\|_F$ [L:344] (the RMS alignment is per local shard); parameters sorted by `Numel` and assigned round-robin; only the assigned device gathers the momentum and runs NS5 [L:324]; row normalisation is shard-local because FSDP2 shards row-wise [L:326].

**Hyperparameters and defaults** (all that the TeX states):

| Item | Value | Anchor |
|---|---|---|
| Newton-Schulz coefficients | not stated | [L:247] |
| NS steps | "typically $N=5$" (Muon background); `NS5` used in both algorithms | [L:244, L:280] |
| $\varepsilon$ | symbol only; no value, no placement beyond $\sqrt{\mathbf V}_t+\varepsilon$ | [L:275, L:283] |
| bias correction of $\mathbf v_t$ | none in the algorithm | [L:281] |
| $\beta_1$, $\beta_2$ (1.1B / 5.4B) | NorMuon $(0.95,0.95)$; Muon $\beta_1=0.95$; Adam $(0.9,0.95)$ | [L:385] |
| $\beta_2$ (NanoGPT 124M) | NorMuon $\beta_2=0.95$; $\beta_1$ grid-searched over $\{0.9,0.95\}$, best reported (Muon and NorMuon) | [L:639] |
| $\beta_1$ (NanoGPT 350M) | $\beta_1$ selected from $\{0.9,0.95\}$ by validation | [L:641] |
| weight decay (1.1B / 5.4B) | 0.1 for 2D parameters in hidden layers, zero for others | [L:384] |
| lr (1.1B / 5.4B) | Depth-$\mu$P: lr $\propto1/\sqrt d$ with $d$ the depth; base lr $4\times10^{-4}$ at base depth 16 (listed under the shared "Hyperparameters" paragraph, optimizer-specific lrs not given) | [L:383] |
| lr schedule (1.1B / 5.4B) | 1B-token warmup, then linear decay to 0 | [L:383] |
| batch / sequence (1.1B / 5.4B) | 2M tokens / 4096 | [L:384] |
| architecture rule (1.1B / 5.4B) | depth $d$, hidden $\alpha d$ ($\alpha=128$), $d$ query heads, $d/4$ KV heads, MLP $4\alpha d$; $d=16$ (1.1B), $d=28$ (5.4B) | [L:379] |
| QKV | orthogonalisation (NS) applied to the concatenated QKV matrix, not separately | [L:387] |
| NanoGPT 124M | Adam lr $3.6\times10^{-3}$, $(0.9,0.95)$; Muon and NorMuon lr $3.6\times10^{-4}$ | [L:639] |
| NanoGPT 350M | Adam lr 0.3 (embedding), $3\times10^{-3}$ (output layer), $(\beta_1,\beta_2)=(0.8,0.95)$; Muon and NorMuon hidden-layer lr $7.5\times10^{-4}$ | [L:641] |
| NanoGPT common | batch 512, sequence 1024, WSD schedule, 6,200 / 7,500 iterations (124M / 350M); "we adopt their optimized configurations except for $\beta_1$" | [L:637] |

Vectors, embeddings and the head: the paper's only statement is the general one for Muon [L:247] and the NanoGPT Adam settings above (separate Adam lrs for embedding and output layer [L:641]).

## 5. Theorems, lemmas, propositions, corollaries

None. Closest: the remark on idealised orthogonalisation [L:314] (Section 3).

## 6. Derivation logic / heuristics

1. Observation (1.1B, 8th-layer MLP up-projection at the middle checkpoint, Figure `fig:intro`): raw momentum and AdamW's update have high condition numbers; Muon's orthogonalisation removes this; but the $L^2$ norm of individual neuron updates still has high variance under Muon, while AdamW's are much more uniform [L:153, L:182-183].
2. Hence "incorporate second-order momentum to normalize these disparate scales", inspired by Adam-mini's per-neuron adaptive lrs [L:191]. The statistic is the row mean-square of the orthogonalised update [L:306].
3. Row-normalisation inflates the norm, so the lr is rescaled to RMS $0.2$ ("to match Adam's RMS norm") [L:312, L:284].
4. For $m\le n$ and exact orthogonalisation, rows have unit norm so the normalisation would be vacuous; the paper keeps it because NS5 is approximate [L:314].
5. Cost analysis [L:353-361]: optimizer-state memory per $W\in\mathbb R^{m\times n}$: Adam $2mn$, Muon $mn$, NorMuon $m(n+1)$ [L:353]. Communication, fp32 AdamW: $4+4+4=12$ bytes per parameter; NorMuon with NS5 in BF16: $12+2+2=16$ bytes, "a 33% increase", 50% with BF16 parameters [L:357-361].

## 7. Empirical claims

- Headline [L:117]: "21.74% better training efficiency than Adam and 11.31% improvement over Muon on 1.1B pretraining setting".
- **Table `tab:efficiency-gain_1_5B`** (percentage reduction in training steps to reach Adam's final validation loss) [L:420-436]; Dion's 5.4B entry excluded [L:423]:

| Optimizer | 1.1B (%) | 5.4B (%) | anchor |
|---|---|---|---|
| Muon | 10.43 | 6.08 | [L:430] |
| Dion | 10.43 | -- | [L:431] |
| NorMuon | 21.74 | 13.91 | [L:432] |

- **Table `tab:overhead_analysis`** (5.4B; memory of optimizer states GB / optimizer step s / training step s) [L:489-505]: AdamW 40.56 / 0.02 / 28.73 [L:497]; Muon 21.14 / 0.83 / 29.56 (2.8% up) [L:498]; Muon+Adam 40.56 / 0.85 / 29.58 (3.0% up) [L:499]; NorMuon 21.19 / 0.84 / 29.57 (2.9% up) [L:501]; NorMuon without orthogonalisation distribution - / 2.29 / 31.04 (8.1% up) [L:502]. Text: "approximately 2.7x" step time without distribution [L:484].
- NanoGPT: NorMuon beats Muon on 124M and 350M; Muon needs 6% (124M) and 15% (350M) more iterations to reach NorMuon's validation loss ("Muon-rescale") [L:539-541].
- Ablations (1.1B, Figure `fig:1B_abla`) [L:445-451]: "Muon+Adam" (Adam's coordinate-wise normalisation after orthogonalisation, as in AdaMuon "though we removed the sign stabilization component as we found it performs better without it") improves on Muon but underperforms NorMuon and doubles state memory [L:445]; "NorMuon (Front)" (neuron-wise normalisation before orthogonalisation) is slightly worse than NorMuon [L:448]; "NorMuon ($m>n$ only)" underperforms full NorMuon [L:450-451].
- NanoGPT 350M ablation [L:597-606]: "Muon w/ normalization" (update normalised to norm $\sqrt{m\times n}$) is better than Muon early and eventually surpassed by Muon, so NorMuon's gain "cannot be attributed to normalization" [L:602, L:606]; NorMuon only on $m>n$ matrices gives a marginal gain [L:604-606].
- No lr sweep, no width or batch transfer experiment, no comparison of the optimal lr against AdamW's.

## 8. Reference code pointers

- "We open-source our implementation at https://github.com/zichongli5/NorMuon.git" [L:117]. No code in the TeX.

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

- VERIFIED (arithmetic): the abstract's "11.31% improvement over Muon" [L:117] equals $21.74-10.43$, the difference of two reductions both measured against Adam's step count [L:430, L:432]. Measured against Muon's own steps the reduction is $1-(1-0.2174)/(1-0.1043)\approx12.6\%$. The abstract does not define the metric.
- VERIFIED (unspecified): the update's $\varepsilon$ has no value or scale anywhere in the TeX [L:275, L:283], nor do the NS coefficients or the NorMuon NS step count [L:247]; the Muon momentum form changes between background (non-EMA, [L:238]) and the algorithm (EMA, [L:279]), harmless for the direction since NS5 is scale-invariant but not stated.
- SUSPECTED: the NanoGPT runs reuse Muon's tuned lrs (Muon/NorMuon $3.6\times10^{-4}$ vs Adam $3.6\times10^{-3}$, [L:639]) "except for $\beta_1$" [L:637], although NorMuon's update is rescaled to RMS 0.2 [L:284] while original Muon's is not. The lr was therefore not tuned for NorMuon's scaling, and the text's motivation "match Adam's RMS norm" [L:312] is not reflected in a shared lr (the lrs differ 10x).
- SUSPECTED: Depth-$\mu$P lr $\propto1/\sqrt d$ [L:383] is applied to models whose width is $128d$ [L:379], so width and depth grow together; the paper gives no derivation of why a depth rule suffices, nor which optimizer's lr it scales (the sentence sits in a paragraph shared by Adam, Muon and NorMuon).
- Minor: line-9 equation writes $\sqrt{\mathbf V}_t$ [L:283] with the root over $\mathbf V$ only; reads as $\sqrt{\mathbf V_t}$. The loop uses $\mathbf W_t$ for the gradient and $\mathbf W_{t+1}$ for the result [L:278, L:286]; the Muon background uses $W_{t-1}\to W_t$ [L:238-240].
- Not an error: the $m\le n$ remark [L:314] is correct for exact $O$ with orthonormal rows ($OO^\top=I$): each row has unit norm.

### 9b. Discrepancies with our files

- `grep -ri normuon` over the repo (excluding `references/`) finds only `docs/cloud_leads/24.md:17` (a candidate list item: "NorMuon / AdaMuon-style Muon variants: orthogonalisation plus per-row or second-moment normalisation"). No research note, engine rule or test uses this paper.
- Engine Muon constants (`tensor_engine/newton_schulz.py:27-28`: $(3.4445,-4.7750,2.0315)$, 5 steps) are those of `docs/papers/muon_scalable.md` [2:21, 2:86]; this paper states neither [L:247]. Any NorMuon rule that depended on the NS spectrum would rest on the engine's, not on this paper.
- No transform in `tensor_engine/calculus.py` or `tensor_engine/update_norms.py` computes a per-row second moment of an orthogonalised update (`update_norms.Balanced` is a Sinkhorn row/column normalisation of a different kind; per-row spheres in `torch_bridge.py` are a weight manifold). For $m\le n$ the paper itself says exact orthogonalisation gives unit row norms [L:314], so with an exact polar factor the row mean-square is $1/n$ in every row and the normalisation is the identity up to a scalar that the 0.2 RMS rescale [L:284] removes.
- The 0.2 RMS rule here ($\hat\eta=0.2\eta\sqrt{mn}/\|\widehat O\|_F$ on the post-normalisation matrix [L:284]) divides by the measured norm: it is `update_norms.UnitRMS(by="actual")` with `gamma=0.2` (`tensor_engine/update_norms.py:51-59`), not the published `by="shape"` Moonlight rule $0.2\sqrt{\max(A,B)}\,O_t$ on the raw NS output (`docs/papers/muon_scalable.md` [2:79-81]). It is the same form as AdaMuon's $\gamma_t$ (`docs/papers/adamuon.md` [3:80]). `docs/papers/precond_transfer.md:209` records that the $0.2\sqrt{\max}$ form fails to transfer.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX.

`normuon/main.tex`:

```tex
M_t &= \mu\, M_{t-1} + \nabla L(W_{t-1}), \\ % [L:238]
O_t &= \mathrm{NS5}(M_t), \\ % [L:239]
W_t &= W_{t-1} - \eta_t\, O_t, % [L:240]
\end{align}where $M_0 = \mathbf{0}$ and $\mu$ is the momentum coefficient. The critical component is the orthogonalization operator $\mathrm{NS5}(\cdot)$, which aims to approximate the orthogonal projection of the momentum matrix: % [L:241]
\text{Ortho}(M) = \arg \min_{O}\{\|O-M\|_{F}: O^{\top}O=I \text{ or } OO^{\top}=I\}. % [L:243]
\end{align}Muon approximates this orthogonalization through a fixed number of Newton-Schulz iterations. Starting with the Frobenius-normalized momentum $X_0 = M_t/\|M_t\|_F$, the algorithm performs $N$ iterations (typically $N=5$): % [L:244]
X_k = a\,X_{k-1} + b\,(X_{k-1}X_{k-1}^{\top})\,X_{k-1} + c\,(X_{k-1}X_{k-1}^{\top})^{2}\,X_{k-1}, \quad k=1,\ldots,N, % [L:246]
\State \textbf{Input:} Initial weights $\mathbf{W}_0 \in \mathbb{R}^{m\times n}$, loss $L$, learning rate $\eta$, momentum parameters $(\beta_1, \beta_2)$, perturbation parameter $\varepsilon$, weight decay $\lambda$.\ % [L:275]
\State Initialize $\mathbf{M}_0 \in\mathbb{R}^{m\times n} \leftarrow \mathbf{0}$, $\mathbf{v}_0 \in\mathbb{R}^{m}\leftarrow\mathbf{0}$ % [L:276]
\State $\mathbf{G}_t \leftarrow \nabla_{\mathbf{W}}L(\mathbf{W}_t)$ % [L:278]
\State $\mathbf{M}_t \leftarrow \beta_1\mathbf{M}_{t-1} + (1-\beta_1)\mathbf{G}_t$ % [L:279]
\State $\mathbf{O}_t \leftarrow \mathrm{NS5}(\mathbf{M}_t)$ % [L:280]
\State $\mathbf{v}_t \leftarrow \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\operatorname{mean}_{\text{cols}}(\mathbf{O}_t \odot \mathbf{O}_t)$ % [L:281]
\State $\mathbf{V}_t \leftarrow \mathrm{ExpandRows}\left(\mathbf{v}_t\right)$ \hfill ($\mathbf{V}_t\in\mathbb{R}^{m\times n})$ % [L:282]
\State $\widehat{\mathbf{O}}_t \leftarrow \mathbf{O}_t \oslash \left(\sqrt{\mathbf{V}}_t + \varepsilon\right)$ % [L:283]
\State $\hat{\eta} = 0.2 \eta\sqrt{mn}/||\widehat{\mathbf{O}}_t||_F$ % [L:284]
\State $\mathbf{W}_{t+1} \leftarrow \mathbf{W}_t - \eta\lambda\mathbf{W}_t - \hat{\eta}\widehat{\mathbf{O}}_t$ % [L:286]
We observe that after the row-normalization the resulting direction has a much larger norm. Hence, during the update, we add a learning rate scaling following \citep{muon} to keep a similar RMS norm to match Adam's RMS norm (line 10). % [L:312]
\State $\hat{\eta} = 0.2 \eta\sqrt{\text{Numel}(\widehat{\mathbf{O}}_{\text{shard}}^{(i)})}/||\widehat{\mathbf{O}}_{\text{shard}}^{(i)}||_F$ % [L:344]
\State $\mathbf{W}_{\text{shard}}^{(i)} \leftarrow \mathbf{W}_{\text{shard}}^{(i)} - \eta\lambda\mathbf{W}_{\text{shard}}^{(i)} - \hat{\eta}\widehat{\mathbf{O}}_{\text{shard}}^{(i)}$ % [L:345]
\textbf{Hyperparameters.} We employ Depth-$\mu$p \citep{depthmup} to scale the learning rate inversely proportional to $\sqrt{d}$ based on model depth. The base learning rate is set to $4 \times 10^{-4}$ with a base model depth of 16. The learning rate schedule consists of a 1B token warmup phase followed by linear decay to 0. % [L:383]
We apply 0.1 weight decay for 2D parameters in hidden layers and zero weight decay for others to enhance training stability \citep{phi4miniflash}. The batch size is fixed at 2M tokens with a sequence length of 4096 tokens. % [L:384]
For optimization, we use the following configurations: Adam optimizer with $(\beta_1, \beta_2) = (0.9, 0.95)$, Muon optimizer with $\beta_1 = 0.95$ following \cite{muon}, and our proposed NorMuon optimizer with $(\beta_1, \beta_2) = (0.95, 0.95)$. % [L:385]
\textbf{Hyperparameters}: Since Muon has already performed extensive hyperparameter tuning in this setting \citep{muon}, we adopt their optimized configurations except for $\beta_1$, which we slightly tune. We use a batch size of 512, sequence length of 1024, and the Warmup-Stable-Decay (WSD) learning rate schedule. Training iterations are set to 6,200 for the 124M model and 7,500 for the 350M model. % [L:637]
For the 124M model, Adam's parameters uses a learning rate of $3.6 \times 10^{-3}$ with momentum parameters $(\beta_1, \beta_2) = (0.9, 0.95)$. For Muon and NorMuon, we set the learning rate to $3.6 \times 10^{-4}$ and conduct a grid search over $\beta_1 \in \{0.9, 0.95\}$, reporting the best result. For NorMuon, $\beta_2$ is set to 0.95. % [L:639]
For the 350M model, Adam employs differentiated learning rates: $0.3$ for the embedding layer and $3 \times 10^{-3}$ for the output layer, with momentum parameters $(\beta_1, \beta_2) = (0.8, 0.95)$. For hidden layers, Muon and NorMuon use a learning rate of $7.5 \times 10^{-4}$, with $\beta_1$ selected from $\{0.9, 0.95\}$ based on validation performance. % [L:641]
```
