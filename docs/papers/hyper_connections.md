# Hyper-Connections
arXiv 2409.19606v3 · Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, Xun Zhou (Seed-Foundation-Model Team, ByteDance) [M:67-69] · source: references/papers/hyper_connections/iclr2025_conference.tex (the only `\documentclass` file; `\input`s `math_commands.tex` [M:6], `sec_visualization.tex` [M:592] and, after the conclusion, `app.tex` [M:617]).

Anchor convention: `[M:N]` = `iclr2025_conference.tex:N`, `[app:N]` = `app.tex:N`, `[vis:N]` = `sec_visualization.tex:N`, all relative to `references/papers/hyper_connections/`. `\newtext{}` (black text, no effect) wraps camera-ready additions. This is the original HC paper; DeepSeek's constrained variant is `docs/papers/mhc.md` and `docs/papers/deepseek_v4.md`.

## 1. Scope and setting

- Replace the residual connection of a transformer by learnable connections between $n$ copies of the hidden vector ("depth-connections" and "width-connections") [M:152-154]. Claimed to address the Pre-/Post-Norm "seesaw" between gradient vanishing and representation collapse [M:126-127, 94].
- Main experiments: LLM pre-training, dense OLMo 1B / 7B and MoE OLMoE-1B-7B, 500B tokens [M:429]; also DiT image generation and ViT classification [app:143-172]. Baseline is Pre-Norm [M:157].
- No parameterization, width / depth / lr-transfer theory, optimizer rules or scaling exponents (None in the source); the only theory is the Pre-/Post-Norm reduction and sequential-parallel duality (Section 5).

## 2. Notation

- $\mathbf h^{k-1}\in\mathbb R^d$ input of layer $k$; $\mathbf H\in\mathbb R^{n\times d}$ the hyper hidden matrix, rows $\mathbf h_i^\top$; $n$ the expansion rate; $\mathbf H^0=(\mathbf h^0\ \cdots\ \mathbf h^0)^\top$ ($n$ copies) [M:167-170]. After the last layer the rows are summed, then the final norm and unembedding follow [M:170].
- $\mathcal T$ the layer (self-attention or FFN; each transformer layer has two HC modules) [M:190, app:21].
- $\mathcal{HC}\in\mathbb R^{(n+1)\times(n+1)}=\begin{pmatrix}0&\mathbf B\\ \mathbf A_m&\mathbf A_r\end{pmatrix}$, $\mathbf B=(\beta_1..\beta_n)\in\mathbb R^{1\times n}$, $\mathbf A_m\in\mathbb R^{n\times1}$ ($\alpha_{i,0}$), $\mathbf A_r\in\mathbb R^{n\times n}$ [M:174-188].
- $\mathcal{DC}=\begin{pmatrix}\mathbf B\\ \mathrm{diag}(\mathbf A_r)\end{pmatrix}\in\mathbb R^{2\times n}$ depth-connections [M:224-235]; $\mathcal{WC}=(\mathbf A_m\ \ \mathbf A_r)\in\mathbb R^{n\times(n+1)}$ width-connections [M:237-243].

## 3. Assumptions

- Pre-Norm layers: the norm is absorbed into the layer, $\mathcal T:=\mathcal T\circ\mathrm{Norm}$ [app:344]. Post-Norm derivation takes Norm as LayerNorm with the affine part absorbed into the next layer and the mean-subtraction into the current one, so the layer output has mean 0 [app:386-391]; RMSNorm "almost identical" [app:386].
- Expansion rate $n>1$ is argued necessary: for $n=1$ the seesaw persists and DHC is worse than the baseline [M:153, 439]. Claim from experiments and the visualization, not a theorem.
- Nothing is assumed about the data or width limit.

## 4. Rules

| Item | Rule | Anchor |
|---|---|---|
| Static HC output | $\hat{\mathbf H}=\mathbf B^\top\mathcal T(\mathbf H^\top\mathbf A_m)^\top+\mathbf A_r^\top\mathbf H$ | [M:190-193] |
| Layer input / residual part | $\mathbf h_0^\top=\mathbf A_m^\top\mathbf H$; $\mathbf H'=\mathbf A_r^\top\mathbf H$; $\hat{\mathbf H}=\mathbf B^\top(\mathcal T\mathbf h_0)^\top+\mathbf H'$ | [M:197-221] |
| Dynamic HC (DHC) | $\mathcal{HC}(\mathbf H)=\begin{pmatrix}0&\mathcal B(\mathbf H)\\ \mathcal A_m(\mathbf H)&\mathcal A_r(\mathbf H)\end{pmatrix}$ | [M:251-258] |
| DHC parameters | $\overline{\mathbf H}=\mathrm{norm}(\mathbf H)$; $\mathcal B=s_\beta\circ\tanh(\overline{\mathbf H}\mathbf W_\beta)^\top+\mathbf B$; $\mathcal A_m=s_\alpha\circ\tanh(\overline{\mathbf H}\mathbf W_m)+\mathbf A_m$; $\mathcal A_r=s_\alpha\circ\tanh(\overline{\mathbf H}\mathbf W_r)+\mathbf A_r$ ("a small initial learnable factor" $s$; one $s_\alpha$ shared by $\mathcal A_m,\mathcal A_r$) | [M:265-280] |
| Static init | $\mathbf B^k=\mathbf 1_{1\times n}$, $\mathbf A_m^k=\mathbf e_{k\bmod n}$, $\mathbf A_r^k=\mathbf e_{n\times n}$ (identity [app:456]); "equivalent to Pre-Norm" | [M:288-299] |
| Dynamic init | $\mathbf W_\beta,\mathbf W_m,\mathbf W_r=0$ | [M:288] |
| Code init | `static_beta = ones(n)`; `static_alpha = [e_{layer_id % n} \| I_n]`; `dynamic_*_fn = zeros`; **`dynamic_alpha_scale = dynamic_beta_scale = 0.01`**; LayerNorm on $\mathbf h$ | [app:616-627] |
| Code form | $\alpha=\tanh(\mathrm{LN}(h)W_\alpha)\,s_\alpha+\alpha_{\rm static}$ ($W_\alpha\in\mathbb R^{d\times(n+1)}$); $\beta=\tanh(\mathrm{LN}(h)W_\beta)\,s_\beta+\beta_{\rm static}$ ($W_\beta\in\mathbb R^{d}$); `mix_h = alpha^T h`; layer input `mix_h[...,0,:]` then the layer's norm; output `einsum(h_o, beta) + mix_h[...,1:,:]` | [app:629-658, 684-694] |
| Output scale | std of every layer's output-module weights (FFN second linear, attention output projector) scaled by $\sqrt n$ at init, to keep the final std consistent | [M:431] |
| Weight decay | none on the static component, applied to the dynamic component | [M:431] |
| Param count | SHC $n(n+2)$ per HC, two per layer; DHC $|\theta_{\rm norm}|+d_{\rm model}(n+2)+n(n+2)+2$ | [app:19, 33] |

## 5. Theorems / derivations (no formal theorems)

- **Pre-Norm as HC, $n=1$** [M:316-319, app:351-369]: $\mathcal{HC}_{\rm PreNorm}=\begin{pmatrix}0&1\\1&1\end{pmatrix}$ gives $\hat h=\mathcal T(h)+h$.
- **Post-Norm as HC, $n=1$** [M:324-331, app:395-440]: $\mathcal{HC}_{\rm PostNorm}=\begin{pmatrix}0&c\\1&c\end{pmatrix}$, $c=(\sigma_i^2+\sigma_o^2+2\sigma_{io})^{-1/2}$ (std and covariance of layer input and output); uses $\sigma_{h+h'}^2=\sigma_h^2+\sigma_{h'}^2+2\sigma_{hh'}$ [app:414]. Called "non-trainable" [M:333].
- **Sequential arrangement** [M:350-358, app:449-503]: $\mathcal{HC}=\begin{pmatrix}0&\mathbf 1_{1\times n}\\ \mathbf e_1&\mathbf e_{n\times n}\end{pmatrix}$ keeps all $n$ rows identical and $\mathbf h_i^{k+1}=\mathcal T^k(\mathbf h_i^k)+\mathbf h_i^k$ (induction from identical copies $\mathbf H^0$ [app:462]).
- **Parallel arrangement** [M:360-380, app:505-547]: groups of $n$ layers; $k-1\equiv0\ (\mathrm{mod}\ n)$: $\begin{pmatrix}0&\mathbf e_1^\top\\ \mathbf 1_{n\times1}&\mathbf 1_{n\times n}\end{pmatrix}$; $k-1\equiv i\ne0$: $\begin{pmatrix}0&\mathbf e_i^\top\\ \mathbf e_i&\mathbf e_{n\times n}\end{pmatrix}$ [app:518-535]; $n=2$ instances in [M:364-378]. Group output $\mathbf h^{k+1}=\sum_{i=1}^n(\mathcal T^{kn+i}(\mathbf h^k)+\mathbf h^k)$ [app:510]. Proof omitted ("quite obvious through drawing") [app:547].
- **Unfolded connections** [vis:14-18]: $\mathbf h_0^k=\sum_{j<k}c^{(0)}_{kj}\mathcal T^j(\mathbf h_0^j)$, $\mathcal T^0$ = identity on the embedding, $\mathbf h_0^{L+1}=\sum_j\mathbf h_j^L$.
- **Cost** [app:66-68, 93]: HC cost $O(d\,n(n+1))$ per layer, negligible vs FFN and attention projections; activation memory extra $2nsbd_{\rm model}L$ against $sbd_{\rm model}L(34+5as/d_{\rm model})$.

## 6. Derivation logic

1. Residual variants fix the connection strength; HC learns it, with $n$ streams giving different depth-connection patterns [M:127, 148-153].
2. Pre- and Post-Norm are the $n=1$ non-trainable members; the init (4) makes HC equal to a Pre-Norm network at step 0 because all rows stay identical [M:288, app:458-502].
3. Learned $\mathbf A_r$ off-diagonals (width-connections) let layers rearrange between sequential and parallel [M:335-382]; DHC makes the arrangement token-dependent [M:382].
4. Empirical support: connection matrices of OLMo-1B-DHC$\times$4 show a $\Lambda$-shaped pattern, embedding removed from the last layer, parallel-block-like pairs [vis:20-31].

## 7. Empirical claims

- Setup [M:429-433]: OLMo setup (dense, `dolmap-v1.5-sample`), OLMoE (`OLMOE-MIX`, 1.3B of 7B active), 500B tokens; OLMo-1B ablations, 7B and MoE at $n=4$. Hyperparameters of the baselines are inherited, not listed.
- Expansion rate (Table `tab:olmo_dhc`) [M:411-420], V2 loss / V3 loss / avg acc: OLMo-1B 2.811 / 2.544 / 62.5; DHC$\times$1 2.819 / 2.556 / 62.3; $\times$2 2.802 / 2.534 / 63.0; $\times$4 2.781 / 2.514 / 63.8; $\times$8 2.778 / 2.516 / 62.8; without tanh $\times$1 2.822 / 2.556 / 62.3, $\times$2 2.792 / 2.537 / 63.8, $\times$4 2.779 / 2.516 / 64.4, $\times$8 2.777 / 2.514 / 63.8. $n=1$ worse than baseline; $n=8$ adds little [M:439].
- Static vs dynamic (Table `tab:1b_shc_dhc`) [M:453-460]: SHC$\times$2 2.799 / 2.538 / 63.4; SHC$\times$4 2.791 / 2.528 / 63.6; DHC$\times$4 2.781 / 2.515 / 63.8. Not training $\mathcal{WC}$ costs +0.021 V2 loss, not training $\mathbf B$ much less [M:466, 476-481].
- Related work, OLMo-1B [M:494-499]: ResiDual 2.825 / 2.551 / 62.0; Altup$\times$2 2.827 / 2.558 / 62.4; DHC$\times$2 2.802 / 2.534 / 63.0.
- 7B [M:542-543]: OLMo-7B 2.581 / 2.322 / 70.1; DHC$\times$4 2.559 / 2.304 / 71.0; 6.9B params, FLOPs 13.36 vs 13.38 G. OLMoE (Table `tab:olmoe_result`) [M:579-580]: ARC-C 41.8 → 47.8, MMLU Var 38.5 → 39.7, HellaSwag 69.5 → 70.2; 1.8$\times$ faster convergence claim [M:157]. No loss spikes with DHC [M:439, 550].
- Overhead [app:50-60, 77-87, 104-114]: extra params +0.00002% (SHC$\times$2) to +0.03349% (DHC$\times$4, 1B); FLOPs +0.038% to +0.208%; measured memory +15.7% ($n=2$), +26.0% ($n=4$, 1B), +28.28% (7B), +9.7% (OLMoE).
- Vision [app:155-160, 191-193]: DiT-XL/2 FP16 FID 2.36 vs SHC$\times$2 2.18 (DiT-1B/2: 2.13); ViT/16-Base 76.38 → SHC 77.60 / DHC 77.26; Large 77.25 → 78.38 / 79.94. ViT: lr 0.003, batch 4096, AdamW (0.9, 0.999, 1e-8), WD 0.3, 300 epochs [app:228-235].

## 8. Reference code pointers

- No repository link in the TeX. Python listings [app:605-659] (`HyperConnection` module: `width_connection`, `depth_connection`) and [app:679-696] (transformer block usage); pseudocode [app:553-582].

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. **VERIFIED, parameter table off by 10 for SHC.** Formula $|\theta_{\rm SHC}|=n(n+2)$ and the example $4\cdot6\cdot2\cdot16=768$ [app:19, 25] give 7.68e-7 B (and $2\cdot4\cdot2\cdot16=256$ = 2.56e-7 B for $n=2$), matching the table's own total-parameter differences ($1.17676518-1.17676442$ B), but the "HC Params(B)" column prints 0.0000077 and 0.0000026 [app:51-52], ten times too large. The DHC rows check out (394,048 = 0.0003940 B [app:39, 54]).
2. **VERIFIED, ablation tables disagree on the same models.** DHC$\times$4: V2 PPL 17.509 [M:419] vs 17.835 [M:481]; DHC$\times$4 without tanh: 17.451 [M:414] vs 17.773 [M:478]; DHC$\times$4 V3 loss 2.514 [M:419] vs 2.515 [M:459, 481]; DHC$\times$2 without tanh V3 loss 2.537 [M:413] vs 2.529 [M:456, 499] (same V3 PPL 14.033).
3. **VERIFIED, text vs table.** "reduction in V3 Eval Loss by 0.029" for DHC$\times$8 without tanh [M:439]; table gives $2.544-2.514=0.030$ [M:411, 415].
4. **SUSPECTED, $\sqrt n$ output scale.** [M:431] scales output-module init std up by $\sqrt n$ "to keep the std of the output consistent". At the paper's own init all $n$ rows are identical (induction [app:458-502]) so the final row-sum [M:170] is $n$ times a Pre-Norm stream; scaling the branch outputs up by $\sqrt n$ moves the stream scale in the same direction rather than compensating, and no derivation is given. The sum of $n$ independent rows would give $\sqrt n$, which the identical-row init does not.
5. **SUSPECTED, "Post-Norm is non-trainable HC".** The Post-Norm matrix entries are data-dependent ($\sigma_i,\sigma_o,\sigma_{io}$ of the current activations, [M:326]) and the derivation needs a zero-mean layer output and absorbed affine [app:386-391]; it is a fixed-rule dynamic HC, only for $n=1$.
6. **SUSPECTED, memory.** "$n=2$ contributes less than 15% to the total memory" [app:93] (activation formula: $2n/34\approx11.8\%$) vs measured +15.7% [app:105].
7. Notation (cosmetic): $\mathbf e_{n\times n}$ is undefined in the main text [M:297] (identity, [app:456]); the base of the layer index $k$ in $\mathbf e_{k\bmod n}$ is unstated, and the sequential matrix uses $\mathbf e_1$ [app:453] (equal only for $k\equiv1$ mod $n$); the proofs index streams over $\{0..n\}$ although $\mathbf H$ has rows $1..n$ and the hypothesis has an off-by-one [app:458, 465, 491]; Post-Norm proof writes $\mathbf A_r\mathbf H$ for $\mathbf A_r^\top\mathbf H$ and lacks a line break [app:432, 436]; $s_\alpha,s_\beta$ initial value 0.01 appears only in the code [app:624, 626], not in the text [M:265].

### 9b. Discrepancies between this paper and our files

The engine models mHC (DeepSeek, `docs/papers/mhc.md`), not the original HC. `tensor_engine/primitives/hyper_residual.py` is `X'_k = sum_j M_jk X_j + scale * c_k b` (`hyper_residual.py:1, 51`). Grep for `hyper_residual`, `hyper_stream`, `HyperResidual`, "hyper-connection" in `tensor_engine/`, `README.md`, `docs/findings.md`, `docs/research/`: no file cites this paper's rules except `docs/research/frontier_deepseek_v4.md:14` (as the ancestor of mHC).

1. **Mixing is refused if unconstrained.** HC's $\mathcal A_r=\mathbf I+s_\alpha\tanh(\cdot)$ [M:279, 297] has no bound on its entries; `HyperResidual.hyper_residual` raises unless the mixing comes from an op with a `mixing_bound` (Sinkhorn), "an unconstrained mixing's products grow geometrically in depth" (`hyper_residual.py:72-77`). So original HC cannot be built with the primitive. `README.md:247` ("Hyper-connections / mHC (StreamMix)": `mix`, `sinkhorn`, `hyper_residual`) overstates this: only the mHC variant is covered.
2. **Mixing family.** Engine: doubly-stochastic Sinkhorn (`models.py:485`, `hyper_residual.py:323`), zero-logit init gives the uniform matrix $\mathbf 1\mathbf 1^\top/n$. HC: static identity plus $s\tanh$, init $\mathbf I$ [M:297, app:620]. Both keep identical copies identical at init (`copy_flow`, `hyper_residual.py:96-105`; [app:458-502]), but the init matrices differ.
3. **Read and write gates.** Engine: read $A=\sigma(\cdot)$ and write $C=\sigma(\cdot)$ per stream with zero-init bias (0.5 at init) (`hyper_residual.py:321-322`; `models.py:483-484`); `mix` carries the read (`mix.py:5`). HC: $\mathbf A_m$ is an unconstrained vector with one-hot init $\mathbf e_{k\bmod n}$, $\mathbf B=\mathbf 1$ at init, tanh-scaled dynamic offsets [M:288-299, app:616-620]. (mHC's own read/write are $\sigma$ and $2\sigma$, `docs/papers/deepseek_v4.md:21`; the engine's write uses plain $\sigma$, noted in `docs/papers/mhc.md:105`.)
4. **Dynamic scale.** Engine gate = `linear(norm(X, gain=False))` + zero-init bias, with no scalar $s$ and no tanh (`hyper_residual.py:316-319`); `FIXED_MIXING` cites "alpha ~ 0.01 at init" from mHC (`hyper_residual.py:13-17`). HC: $s\circ\tanh(\overline{\mathbf H}\mathbf W)+$ static with $s=0.01$ in the code [M:268-280, app:624-626]. The engine's $W$ plays the role of $s\,W$ at init; the tanh saturation and the separate $s$ are not modelled. Normalisation before the gates matches [M:270].
5. **Final collapse.** HC sums rows with fixed unit weights [M:170, app:576]; engine collapses with a learned sigmoid weighted sum (`hyper_residual.py:328-329`, `models.py:492-493`; mHC head read).
6. **Static HC.** Engine has only dynamic gates plus a bias (`hyper_residual.py:319`); SHC (bias only, no $\mathbf W$) is not a separate variant and is not tested.
7. **Expansion rate.** Both fix $n$: the engine requires the stream axis size to be $O(1)$ (`hyper_residual.py:59-62`), as HC's $n$ is a constant [M:169]. HC's $\sqrt n$ output-scale rule [M:431] has no counterpart: the engine derives the branch `scale` coefficient instead (`hyper_residual.py:53-54, 88`) and does not use $n$-dependent constants.
8. **Layer-reduction claims.** The engine states no Pre-Norm / Post-Norm reduction for $n=1$ (plain `residual` is separate, `primitives/residual.py`); HC's $\mathcal{HC}_{\rm PreNorm}$ identity [M:316-319] is consistent with a stream of one copy but is not asserted anywhere in `tensor_engine/`.
9. **Weight decay.** HC exempts the static component from decay and decays the dynamic [M:431]; no engine rule for hyper-connection parameters' decay (None found in `hyper_residual.py` or `docs/research/`).
