# Arithmetic-Mean μP for Modern Architectures: A Unified Learning-Rate Scale for CNNs and ResNets
arXiv 2510.04327v2 · Haosong Zhang, Shenxi Wu, Yichi Zhang, Xi Chen, Wei Lin · source: references/papers/am_mup/iclr2026_conference.tex (single content file; `math_commands.tex` holds macros)

Anchor convention: `[tex:N]` = `iclr2026_conference.tex:N`, relative to `references/papers/am_mup/`.

## 1. Scope and setting

- One rule: the depth exponent of the maximal-update LR for CNNs (1D/2D), MLPs and pre-activation ResNets [tex:75, tex:125]. No rule for $\epsilon$, weight decay, betas, batch size, duration, heads or per-parameter-role LRs.
- Optimizer: plain SGD, one step (derivation $\Delta\mu=-\eta_\mu\sum\dots$ [tex:752]; experiments SGD without momentum, batch 128 [tex:407, tex:473]).
- Loss: MSE with random labels in the derivation, cross-entropy in experiments [tex:397, tex:707-708, tex:1457].
- Networks: ReLU, stride 1, circular padding, fan-in init, zero (or independent zero-mean) biases [tex:245-257]; identity-skip residual blocks without normalisation [tex:269-282, tex:1007].
- Width: $\eta^\star$ is claimed independent of channels, kernels and spatial size [tex:315], and transferable to any width "without retuning" [tex:318, tex:365]. No width exponent for init or LR beyond fan-in init.
- Proved vs empirical: Theorems 1-3 with appendix proofs; slopes are fits of one-epoch best-accuracy LRs [tex:387-390].

## 2. Notation and definitions

- $S_\ell:=\mathbb E_{x\sim\mathcal D}[(\Delta z^{(\ell)}_i(x))^2]$, the one-step pre-activation update [tex:204]; $\bar S:=\frac1L\sum_{\ell=1}^LS_\ell$ [tex:206].
- **AM-μP regime**: $\bar S=1$ [tex:208-210] ($\bar S=C=O(1)$ in the appendix [tex:537]).
- $L$: "minimal depth", the number of residual blocks, each counting 1 whatever its internal depth $m_\ell$ [tex:284]; in CNNs, conv+nonlinearity blocks [tex:408]. $K$: number of residual blocks [tex:95], so $K=L$ by [tex:284].
- $C_\ell$ channels, $N_\ell=|\Lambda_\ell|$ spatial length, $k_\ell=|\mathcal K_\ell|$ kernel size [tex:229-231]; "width" $M_\ell=C_\ell N_\ell$ [tex:237-238]; $s_\ell$ is the stride at [tex:231] and the kernel half-span at [tex:337].
- $T_h(\mu_1,\mu_2)=\frac1{C_hN_h}\sum_{j,p}\partial_{\mu_1}z^{(h)}_{j,p}\partial_{\mu_2}z^{(h)}_{j,p}$ [tex:615-616].

## 3. Assumptions

- Independent zero-mean weights; spatial side much larger than the kernel span; channels "not pathologically small" [tex:248, tex:259].
- Residual branch: $m_\ell$ layers "linear, ReLU" with $\sup_\ell m_\ell/L\to0$ [tex:274, tex:295]; FC or 1D conv, groups and dilation $O(1)$ [tex:280]; $O(1)$ projection blocks [tex:282].
- Labels independent of the network, zero mean, variance $\sigma_y^2$ [tex:706-707].
- Infinite width or "independence approximation between the ReLU gate and parameter-direction derivatives" [tex:688-689].
- Arithmetic-mean axioms: permutation invariance, positive homogeneity, merge consistency [tex:543-550].

## 4. Rules / parameterization tables

| quantity | rule | status | anchor |
|---|---|---|---|
| LR criterion | $\bar S=\frac1L\sum_\ell S_\ell=1$ | definition | [tex:206, tex:210] |
| init var, conv | $\mathrm{Var}(W^{(\ell)}_{j,i,\Delta})=2/(C_{\ell-1}k_\ell)$ (in general $1/(q\,n_{\rm in})$, $q=\mathbb E\sigma'^2$) | cited (He) | [tex:250, tex:252] |
| init var, FC | $2/n_{\ell-1}$, biases zero | cited | [tex:255, tex:257] |
| init var, ResNet | $\mathrm{Var}[W]=c/(K\cdot\text{fan-in})$, $c=O(1)$ (residual-branch weights) | cited (Taki 2017) | [tex:97, tex:185-187, tex:359] |
| init, ResNet experiments | each branch conv (two per block) multiplied by $1/\sqrt K$ | experiment | [tex:469-472] |
| init var, GELU experiments | He variance times $\sqrt2$ | experiment | [tex:1249] |
| LR, CNN | $\eta^\star(L)=\kappa L^{-3/2}$, $\kappa$ independent of $\{C_\ell,\mathcal K_\ell,\Lambda_\ell\}$ | proved (Thm 1) | [tex:313, tex:315] |
| LR, CNN corrections | $\kappa L^{-3/2}\big(1+O(\max_\ell 1/C_{\ell-1}+\max_\ell\mathrm{bdry}+1/B)\big)$; bdry $=s_\ell/N_\ell$ (1D), $s_{\ell,h}/H_\ell+s_{\ell,w}/W_\ell$ (2D) | proved (Thm 2) | [tex:327-330, tex:337-338] |
| LR, ResNet | $\eta^\star(L)=\Theta(L^{-3/2})$ | proved (Thm 3) | [tex:361] |
| LR, ResNet, $m=o(L)$ weights per branch (FC or conv) | each weight $c/(K\cdot$fan-in); $\eta^\star=\Theta(L^{-3/2})$ | proved (corollaries; 9a.7) | [tex:1188, tex:1198, tex:1222] |
| LR, MLP | $\eta^\star(L)\propto L^{-3/2}$ | cited (Jelassi 2023) | [tex:154] |
| LR transfer | $\eta^\star(L)=\eta^\star(L_0)(L/L_0)^{-3/2}$ | from the above | [tex:498] |

Conventions: variances (not std); the LR multiplies the gradient of the raw weight $W$ (no forward multipliers, no weight decay); the depth scaling of the branch sits in the init only.

## 5. Theorems, lemmas, propositions, corollaries

- **Theorem 1** [tex:309-316]: homogeneous conv block, $d\in\{1,2\}$, stride 1, circular padding, ReLU, He fan-in: the LR "that preserves width-invariant training dynamics" is $\kappa L^{-3/2}$. Proof: Lemmas 1-2, then $\mathbb E[T_\ell^2]=c\min\{h_1,h_2\}$ and a triple sum.
- **Theorem 2** [tex:320-343]: the same with zero padding, channel heteroscedasticity and batch $B$: relative correction as in section 4. Proof: stated as subleading terms [tex:897-909].
- **Theorem 3** [tex:356-363]: ResNet of minimal depth $L$, $\mathrm{Var}[w]=c/(Kn)$: $\eta^\star=\Theta(L^{-3/2})$. Proof: Lemma 3, then the CNN counting.
- **Lemma 1** [tex:609-626]: $\mathbb E[T_h\mid z^{(h-1)}]=T_{h-1}$. Proof: diagonal weight terms and uniform visit count. Corollary [tex:686-694]: in expectation.
- **Lemma 2** [tex:702-741]: after one SGD step $\mathbb E(\Delta z^{(\ell)})^2=A+B$, $B$ the label-noise term with $T_{L+1}$, $A$ with $S_{L+1}$. Proof: chain rule and label expectation. $A=O((C_{L+1}N_{L+1})^{-1})$ is neglected [tex:785-797]. Corollary [tex:764-774]: $T_{L+1}\to T_L$.
- **Lemma 3** [tex:1001-1021]: one-layer residual block, $\mathbb E[T_\ell\mid z^{(\ell-1)}]=(1+\frac c{2K})T_{\ell-1}$. Proof: cross terms vanish, diagonal gives $c/2K$.
- **Lemma 4** [tex:1074-1099]: $B_{\rm res}$ proportional to $\sum\eta\eta\,T_\ell^2$; proof sketch. Then $e^{-c/2}B_{\rm MLP}\le B_{\rm res}\le e^{c/2}B_{\rm MLP}$ [tex:1129-1133].
- **Corollary (minimal depth)** [tex:1140-1162]: $\mathbb E(\Delta z^{(\ell)})^2=\Theta(\eta^2\ell^3)$, so $\eta^\star=\Theta(L^{-3/2})$.
- **Corollaries (deeper / convolutional branches)** [tex:1179-1198, tex:1212-1222]: the same for $m=o(L)$ branch layers, each "$O(1/K)$" [tex:1202-1203].

## 6. Derivation logic / heuristics

1. One SGD step: $\Delta z^{(\ell)}=\sum_{\mu\le\ell}\partial_\mu z^{(\ell)}\Delta\mu$, $\Delta\mu=-\eta_\mu\sum\partial_\mu z^{(L+1)}(z^{(L+1)}-y)$ [tex:749-752].
2. Keep the label-noise term, replace $T_{L+1}$ by $T_\ell$ [tex:806], then claim $\mathbb E[T_\ell(\mu_1,\mu_2)^2]=c\min\{h_1,h_2\}$ for $\mu_i$ in layer $h_i$ [tex:862-864].
3. $\sum_{h_1,h_2\le\ell}\min\{h_1,h_2\}=\ell(\ell+1)(2\ell+1)/6$ [tex:880], so $\bar S=\Theta(\eta^2L^3)$ [tex:886] and $\bar S\asymp1$ gives the law [tex:889-891].
4. ResNet: the factor $(1+c/2K)^\ell\le e^{c/2}$ is $O(1)$ [tex:1113, tex:1123], so the CNN count is reused [tex:1167-1169].
5. Why the arithmetic mean: A1-A7 [tex:540-599].

## 7. Empirical claims

- LR grid: 40 log points in $[10^{-4},10^1]$, $\eta^\star$ = best validation accuracy after one epoch [tex:387, tex:415].
- CIFAR-10 slopes: CNN ReLU $-1.337$ [tex:454], ResNet $-1.435$ [tex:485], CNN GELU $-1.38$ [tex:1258]. CIFAR-100 CNN $-1.392$ [tex:1294].
- ResNet variants (C10 / C100): dropout $-1.568/-1.543$, BatchNorm $-1.869/-1.399$, both $-1.803/-1.320$, none (C100) $-1.793$ [tex:1317-1372].
- ImageNet: CNN $-1.329$, ResNet dropout $-1.663$, ResNet plain $-1.567$ [tex:1428-1430].
- A channel-width ablation is announced [tex:409] but no width result is reported.

## 8. Reference code pointers

- "We release complete source code" [tex:511]; no URL in the TeX.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, the ResNet law is $L^{-1}$, not $L^{-3/2}$, under the paper's own setting** (one weight per branch, $\mathrm{Var}[W]=c/(Ln)$ as init, [tex:358-361]). The blocks' Jacobians are $O(1)$ in norm, and to first order, with $g^h=\partial\mathcal L/\partial z^{(h)}$, $\langle g^\ell,\Delta z^{(\ell)}\rangle=-\eta\sum_{h\le\ell}|\sigma(z^{(h-1)})|^2\|g^h\|^2$ (input layer: $|x|^2$) has $\ell+1$ same-sign terms of equal order, so $\Delta z^{(\ell)}\sim\eta\ell$, $\bar S=\Theta(\eta^2L^2)$, $\eta^\star=\Theta(L^{-1})$. Numpy (one sample, MSE, all weights stepped, $c=2$, 10 outputs, input dim = width $n$; fitted $d\log\bar S/d\log L$, mean ± sd over seeds): residual $1.90\pm0.22$, $1.94\pm0.29$, $1.98\pm0.17$ ($n=250,500,1000$; 8, 8, 6 seeds; $L=8\to256$), $2.08\pm0.12$ ($n=2000$, 3 seeds, $L\le128$); the actual nonlinear step solved for $\bar S=1$ gives $\eta^\star$ slope $-0.94\pm0.11$, $-0.97\pm0.12$ ($n=500,1000$; $L=8\to128$). Plain ReLU net, same code, $L\le128$, slope of the seed geometric mean: $2.73\pm0.13$ ($n=1000$, 24 seeds), $3.07\pm0.17$ ($n=2000$, 10 seeds), i.e. $L^3$. The plain net's $\ell^3$ comes from $\mathbb ET_\ell^2$ growing with depth; [tex:1117, tex:1165-1169] import it although Lemma 3 bounds only the first moment. Depth-μP agrees: with $W=w/\sqrt L$, constant SGD LR on $w$ (`docs/papers/tp6.md`:84, :97) is $\eta/L$ on $W$.
2. **VERIFIED, under the summed update of [tex:752] no SGD LR is width-independent at fan-in init.** With $m=C_{L+1}N_{L+1}$ outputs, two layers give $\Delta z^{(1)}_i=-\eta|x|^2\sigma'\sum_{j\le m}e_jW^{(2)}_{ji}=\Theta(\eta\sqrt{nm})$ ($|x|^2=n$, $\mathrm{Var}W^{(2)}=2/n$): $\eta^\star\propto n^{-1}$ if $m\propto n$ (the paper's wide-output limit [tex:796]), $n^{-1/2}$ at fixed $m$. Numpy ($L=8$, $n=250\to2000$, 12 seeds), $d\log\bar S/d\log n$ residual / plain: $m=n$ 2.05 / 2.02; $m=10$ 0.98 / 1.15; $m=10$, input dim 32: 0.89 / 1.01. Contradicts [tex:315, tex:365]. Width independence does hold for a loss averaged over $m\propto n$ outputs (0.05 / 0.02), which the paper does not write. The single $1/(C_{L+1}N_{L+1})$ of [tex:722] matches neither the sum ($m\,T_{L+1}$) nor the mean ($T_{L+1}/m$).
3. **VERIFIED, $A$ is not negligible.** With [tex:752] the term $A$ is $m^2S_{L+1}$ and $B$ is $\sigma_y^2m\,T_{L+1}$; with the paper's own $S_{L+1}=O(1/m)$ [tex:785] both are order $m$, contrary to [tex:791-796]. Numpy ($\sigma_y=1$, residual, $L=8$, $n=250\to2000$, 12 seeds): $A/B\approx33$–$41$ at $m=n$, $4$–$8$ at $m=10$, not decaying in $n$.
4. **VERIFIED, factor $M_\ell$.** [tex:821-824] has $\frac1{M_\ell}\sum_{a,b}U_aU_b=M_\ell T_\ell^2$; [tex:847] has $T_\ell^2$.
5. SUSPECTED: $\mathbb E[T_\ell(\mu_1,\mu_2)^2]=c\min\{h_1,h_2\}$ [tex:863] is asserted from a first-moment invariance [tex:620], which says nothing about squares; it is also per parameter pair while the sum over parameters in each layer is dropped [tex:872-875]. The resulting $\ell^3$ for plain ReLU nets does agree with item 1's measurement.
6. **VERIFIED, Lemma 1 is false as conditioned.** Its proof ends at $\frac2{CN}\sum\mathbf 1\{z>0\}\partial z\partial z$ [tex:677-681], not $T_{h-1}$ [tex:620] (all $z^{(h-1)}<0$ gives 0); it holds only after also averaging the gates. Lemma 3 likewise sets $\mathbb E[\sigma'(u_k)^2\mid z^{(\ell-1)}]=\frac12$ [tex:1064] although $u_k$ is fixed by the conditioning.
7. **VERIFIED, the deeper-branch corollaries are false.** With $m$ weights each of variance $c/(K\cdot$fan-in) [tex:1188] the factors compose: branch output variance $\propto K^{-m}$, not $m$ additive $O(1/K)$ increments [tex:1202-1203]. A block's own update is then $O(\eta K^{-(m-1)})$, so for $m\ge2$ the trained input layer and the block sum give $\bar S=\Theta(\eta^2)$, $\eta^\star=\Theta(1)$, not $\Theta(L^{-3/2})$. Numpy ($m=2$, 10 outputs, $n=500,1000$; 6, 4 seeds; $L=8\to128$): $d\log\bar S/d\log L=-0.18\pm0.07$, $-0.23\pm0.07$ (flattening); $-0.24$, $-0.29$ if $1/\sqrt K$ is a forward multiplier instead.
8. **VERIFIED, the ResNet experiments are not Theorem 3's init.** Both convs of each block [tex:469] are multiplied by $1/\sqrt K$ [tex:471], the $m=2$ case of item 7 (std $1/K$ on the branch), where item 7's prediction (FC analogue), under either reading of "multiplied", is depth-independent, not the fitted $-1.435$ [tex:485] (their $\eta^\star$ is a one-epoch accuracy optimum with cross-entropy, not this quantity).
9. **VERIFIED, (A3) inequality is false.** $\frac1L\sum S_\ell\ge L^2/\sum(w_\ell/S_\ell)$ [tex:570]: $L=2$, $S=w=(1,1)$ gives $1\ge2$.
10. **VERIFIED, (A5) limit is false.** $H=L\,S_i+O(S_i^2)$ as $S_i\to0$, so $\partial H/\partial S_i=H^2/(LS_i^2)\to L$, not $\infty$ [tex:590].
11. **VERIFIED, (A1) is circular**: axiom (iii) writes the arithmetic mean into the required property [tex:547-549].
12. **VERIFIED, GELU alignment.** $\mathbb E\,\mathrm{GELU}(z)^2\approx0.425$ for $z\sim\mathcal N(0,1)$ (quadrature), so variance $2\sqrt2/$fan-in [tex:1249] multiplies variance by $1.20$ per layer, not 1 [tex:1440]. ($\mathbb E\,\phi'^2\approx0.456$ [tex:1446] is correct.)
13. SUSPECTED: the $1/B$ correction [tex:330] has no derivation; the analysis follows one sample $\alpha$ [tex:749].
- Not an error: the depth exponent is the same under $\bar S=1$ and a top-layer criterion when $S_\ell\propto\ell^p$; the mean changes only $\kappa$.
- Typos: "$\max_\ell 1/(C_\ell-1)$" [tex:905] for $1/C_{\ell-1}$; "see Fig." mid-sentence [tex:284]; $s_\ell$ used for both stride and half-span [tex:231, tex:337].

### 9b. Discrepancies between this paper and our files

- Nothing in `docs/`, `tests/references.py` or `tensor_engine/` cites arXiv 2510.04327. Related: `docs/papers/tp6.md`:59 reports the $L^{-3/2}$ law (Jelassi) for MLPs without skips and says it "is not suitable for architectures with residual connections"; this paper's Theorem 3 [tex:361] contradicts that and Depth-μP's SGD row (`docs/papers/tp6.md`:84).
- Engine comparison (`AM_MUP`, `tests/test_optimizer_references.py::test_single_sgd_lr_depth_laws`): in the paper's gauge (branch variance $c/(K\,\text{fan-in})$, no multiplier) the engine's hidden SGD lr on a one-weight-per-branch pre-norm stack (the paper's ResNet has no normalisation) is $L^{-1}$, against Theorem 3's $L^{-3/2}$ [tex:361]. 9a.1's hand derivation and measurement give $L^{-1}$: paper error (VERIFIED for the fully connected analogue), no engine bug. The engine's input and output weights keep $L^0$, so no single lr is maximal for every layer; the width claim (9a.2) is not recorded.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. `tests/references.py` points every sourced value here.

`am_mup/iclr2026_conference.tex`:

```tex
We pair the above LR scale with a residual-aware He initialization: for a model with $K$ residual blocks, we scale residual-branch weights with variance % [tex:95]
\mathrm{Var}[W] \;=\; c\big/\!\big(K\cdot \mathrm{fan\_in}\big), % [tex:97]
\eta^\star(L) \propto L^{-3/2}, % [tex:154]
\mathrm{Var}(W_{\text{res}})=\frac{c}{K\,n}, % [tex:185]
S_\ell \;\equiv\; \mathbb{E}_{x \sim \mathcal{D}}\!\left[(\Delta z_i^{(\ell)}(x))^2\right], % [tex:204]
\bar S \;\equiv\; \frac{1}{L}\sum_{\ell=1}^L S_\ell. % [tex:206]
We say the network is in the \emph{AM-$\mu$P regime} if % [tex:208]
\bar S \;=\; 1. % [tex:210]
$k_\ell := |\mathcal{K}_\ell|$ the kernel size. Convolutions use stride $s_\ell \equiv 1$; % [tex:231]
$M_\ell := C_\ell N_\ell$ (the total number of channel–position units). For fully-connected % [tex:237]
\mathrm{Var}\!\big(W^{(\ell)}_{j,i,\Delta}\big)\;=\;\frac{2}{C_{\ell-1}\,k_\ell}\,,\qquad \Delta\in\mathcal{K}_\ell. % [tex:250]
Equivalently, with $n_{\mathrm{in}}=C_{\ell-1}k_\ell$, the general form $1/(q\,n_{\mathrm{in}})$ (for a generic activation with $q=\mathbb{E}[\sigma'(z)^2]$) reduces to $2/n_{\mathrm{in}}$ for ReLU since $q=\tfrac12$. % [tex:252]
\mathrm{Var}\!\big(W^{(\ell)}_{j,i}\big)\;=\;\frac{2}{n_{\ell-1}}\,, % [tex:255]
and all biases are zero (or are independent with zero mean). % [tex:257]
where the residual branch $\mathcal{F}_\ell$ is a composition of $m_\ell \ge 1$ layers of the form ``linear map $\rightarrow$ ReLU'', i.e., % [tex:274]
We define the \emph{minimal depth} $L$ of the network as the number of residual blocks, counting each block as one unit regardless of its internal depth $m_\ell$.see Fig.~\ref{fig:depth-convention}. % [tex:284]
\sup_\ell \frac{m_\ell}{L} \to 0, % [tex:295]
\eta^\star(L)=\kappa\,L^{-3/2}, % [tex:313]
where $\kappa$ depends only on the activation/initialization fixed point and is independent of $\{C_\ell,\mathcal{K}_\ell,\Lambda_\ell\}$. % [tex:315]
=\kappa\,L^{-3/2}\!\left(1+ % [tex:327]
O\!\left(\underbrace{\max_\ell \tfrac{1}{C_{\ell-1}}}_{\text{width}} % [tex:328]
+\underbrace{\max_\ell \mathrm{bdry}(\Lambda_\ell,\mathcal{K}_\ell)}_{\text{boundary}} % [tex:329]
+\underbrace{\tfrac{1}{B}}_{\text{batch}}\right)\right), % [tex:330]
\displaystyle \frac{s_\ell}{N_\ell}, & \text{(1D), with } s_\ell:=\max_{\Delta\in \mathcal{K}_\ell}|\Delta|,\\[6pt] % [tex:337]
\displaystyle \frac{s_{\ell,h}}{H_\ell}+\frac{s_{\ell,w}}{W_\ell}, & \text{(2D), with } % [tex:338]
s_{\ell,h}:=\max_{\Delta\in \mathcal{K}_\ell}|\Delta_h|,\ % [tex:339]
s_{\ell,w}:=\max_{\Delta\in \mathcal{K}_\ell}|\Delta_w|. % [tex:340]
For a ResNet of minimal depth $L$ initialized with scaled He initialization % [tex:358]
\(\mathrm{Var}[w] = c/(Kn)\) for $K$ residual blocks of width $n$, the learning-rate scale that preserves width-invariant training dynamics satisfies % [tex:359]
\eta^\star(L) = \Theta\!\big(L^{-3/2}\big). % [tex:361]
This scaling law matches the exponent in the MLP setting, indicating that the residual connection structure does not alter the asymptotic depth dependence when depth is measured in minimal-depth units. Consequently, a learning rate tuned for a small-width ResNet can be transferred directly to any width without retuning. The proof is deferred to Appendix~\ref{app:resnet-proof}. % [tex:365]
For each depth $L$, we sweep $\eta$ on a logarithmic grid and record the maximal-update learning rate $\eta^\star$ at the end of \emph{one epoch}\footnote{We adopt a single-epoch proxy for efficiency and comparability, consistent with the architecture-aware scaling protocol (base maximal LR determined at one epoch) \citep{Chen2024} and with the $\mu$P view that optimal LRs are governed by early-training dynamics \citep{Jelassi2023}.}. % [tex:387]
\log_{10}\eta^\star \;=\; \beta_0 \;-\; \alpha\,\log_{10}L \;+\; \varepsilon, % [tex:390]
\item \textbf{Initialization \& optimizer.} He fan-in initialization; SGD without momentum; batch size $128$. % [tex:407]
\item \textbf{Depth counting.} $L$ counts \texttt{conv + nonlinearity} blocks; classifier: global pooling $\to$ linear head. % [tex:408]
\item \textbf{Ablations.} When specified, vary channel widths $\{C_\ell\}$, kernel sizes $\{k_\ell\}$, spatial resolutions $\{N_\ell\}$, and mini-batch size $B$ to probe finite-width/boundary/batch corrections. % [tex:409]
We sweep $\eta$ from $10^{-4}$ to $10^{1}$ (40 log-spaced points) and take $\eta^\star$ that maximizes validation accuracy after the proxy training. % [tex:415]
Each unit contains two $3{\times}3$ conv layers (64 channels, stride 1, same spatial size) with an identity skip. % [tex:469]
\item \textbf{Initialization and optimizer.} Scaled He fan-in initialization; % [tex:470]
conv weights on the residual branches are multiplied by $1/\sqrt{K}$ for $K$ residual blocks % [tex:471]
to stabilize depth-wise variance (affecting the prefactor $\kappa$ but not the exponent). % [tex:472]
Optimization uses SGD without momentum; batch size $128$. % [tex:473]
\eta^\star(L)=\eta^\star(L_0)\big(\tfrac{L}{L_0}\big)^{-3/2}, % [tex:498]
\bar S \;=\; C \;=\; O(1). % [tex:537]
A network-level aggregator $\mathcal{M}$ should be % [tex:543]
\mathcal{M}(S_1,\dots,S_L) % [tex:547]
=\mathcal{M}(\underbrace{m_1,\dots,m_1}_{|G_1|},\dots,\underbrace{m_k,\dots,m_k}_{|G_k|}) % [tex:548]
=\frac{\sum_{j=1}^k |G_j|\,m_j}{\sum_{j=1}^k |G_j|}. % [tex:549]
\;\ge\; \frac{L^2}{\sum_{\ell}\frac{w_\ell}{S_\ell}} % [tex:570]
S_i\downarrow 0 \;\Rightarrow\; \frac{\partial H}{\partial S_i}\uparrow\infty. % [tex:590]
\mathbb{E}\!\left[\,T_h(\mu_1,\mu_2)\,\middle|\,z^{(h-1)}\right]\;=\;T_{h-1}(\mu_1,\mu_2). % [tex:620]
&= \frac{2}{C_{h-1}N_{h-1}} % [tex:677]
\sum_{i=1}^{C_{h-1}}\sum_{u\in\Lambda_{h-1}} % [tex:678]
\mathbf{1}\!\big\{z^{(h-1)}_{i,\,u}>0\big\}\, % [tex:679]
\partial_{\mu_1} z^{(h-1)}_{i,\,u}\, % [tex:680]
\partial_{\mu_2} z^{(h-1)}_{i,\,u}. % [tex:681]
and assuming labels are independent of the network with % [tex:706]
$\mathbb{E}[y_{j,p;\alpha}]=0$ and $\mathrm{Var}(y_{j,p;\alpha})=\sigma_y^2$, % [tex:707]
B^{(\ell)}_{\mathrm{cnn}} % [tex:715]
\partial_{\mu_1} z^{(\ell)}_{i,p;\alpha}\; % [tex:719]
\underbrace{\frac{1}{C_{L+1} N_{L+1}}\!\sum_{(j,p')} % [tex:722]
= \sum_{\mu \le \ell} \partial_\mu z^{(\ell)}_{i,p;\alpha} \, \Delta \mu, % [tex:749]
\quad % [tex:750]
\bigl(z^{(L+1)}_{j,p';\alpha} - y_{j,p';\alpha}\bigr). % [tex:752]
\mathbb{E}\big[S_{L+1}(\mu_1,\mu_2)\big]=O\!\big((C_{L+1} N_{L+1})^{-1}\big), % [tex:785]
A^{(\ell)}_{\mathrm{cnn}}=O\!\big((C_{L+1} N_{L+1})^{-1}\big). % [tex:791]
T_{\ell}(\mu_1,\mu_2)\right]. % [tex:806]
Define the single–unit quantity % [tex:809]
=\frac{\sigma_y^2}{M_\ell}\, % [tex:821]
\mathbb{E}\!\left[ % [tex:822]
\sum_{\mu_1,\mu_2\le \ell}\eta_{\mu_1}\eta_{\mu_2} % [tex:823]
\sum_{a,b} U^{(\ell)}_{a}(\mu_1,\mu_2)\,U^{(\ell)}_{b}(\mu_1,\mu_2)\right]. % [tex:824]
T_{\ell}(\mu_1,\mu_2)^2 % [tex:847]
\eta_{\mu_1}\eta_{\mu_2}\; % [tex:856]
T_{\ell}(\mu_1,\mu_2)^2 % [tex:857]
= c_{\mathrm{cnn}}\cdot \min\{h_1,h_2\}, % [tex:863]
=\frac{\ell(\ell+1)(2\ell+1)}{6} % [tex:880]
=\Theta(\ell^3), % [tex:881]
=\Theta\!\big(\eta^2\,L^3\big). % [tex:886]
\(\tfrac{1}{L}\sum_{\ell}\EE[(\Delta z^{(\ell)})^2]\asymp 1\) yields % [tex:889]
\boxed{\,\eta^\star(L)=\kappa\,L^{-3/2}\,} % [tex:891]
\underbrace{\max_\ell\tfrac{1}{C_\ell-1}}_{\text{width term}} % [tex:905]
+\underbrace{\max_\ell\tfrac{s_\ell}{N_\ell}}_{\text{boundary term}} % [tex:906]
+\underbrace{\tfrac{1}{B}}_{\text{batch variance}} % [tex:907]
$\mathrm{Var}\!\big(W^{(\ell)}_{ik}\big)=\tfrac{c}{K n}$, and % [tex:1009]
=\Bigl(1+\tfrac{c}{2K}\Bigr)\,T_{\ell-1}(\mu_1,\mu_2).\;} % [tex:1020]
&=\frac{c}{2K}\,T_{\ell-1}(\mu_1,\mu_2), % [tex:1064]
$\mathrm{Var}[W]=\tfrac{c}{Kn}$, and $\mathbb{E}[\sigma'(u)^2]=\tfrac12$. % [tex:1067]
r_\ell\;:=\;\Bigl(1+\tfrac{c}{2K}\Bigr)^{\ell} % [tex:1113]
B^{(\ell)}_{\mathrm{res}} % [tex:1117]
1 \;=\;\Bigl(1+\tfrac{c}{2K}\Bigr)^{0} % [tex:1123]
e^{-c/2}\,B^{(\ell)}_{\mathrm{MLP}} % [tex:1129]
\ \le\ % [tex:1132]
=\Theta\!\big(\eta^2\,\ell^{3}\big). % [tex:1151]
=\Theta\!\big(\eta^2\,L^{3}\big). % [tex:1156]
\boxed{\;\eta^\star(L)=\Theta\!\big(L^{-3/2}\big)\;} % [tex:1162]
$\Var[W]=c/(K\cdot\text{fan-in})$, and no normalization. % [tex:1188]
\boxed{\;\eta^\star(L)=\Theta\!\big(L^{-3/2}\big)\;} % [tex:1198]
increment proportional to $\Var[W]=O(1/K)$, so the total branch-level increment % [tex:1202]
is $m\cdot O(1/K)=o(1)$ and is absorbed into the $\Theta(\cdot)$ constants. % [tex:1203]
\eta^\star(L)=\Theta\!\big(L^{-3/2}\big). % [tex:1222]
We use the same homogeneous 2D convolutional blocks (stride $1$, circular padding), optimizer (SGD without momentum, batch size $128$), and one-epoch protocol as in Sec.~\ref{sec:exp-setup}. The only differences are: (i) the activation is GELU; (ii) we adjust He fan-in initialization by multiplying the variance by $\sqrt{2}$ to align the activation fixed point with ReLU.\footnote{This alignment keeps pre-activation variance approximately depth-stationary, isolating the activation effect on the exponent; see \citep{Chen2024,Jelassi2023}.} Depth $L$ counts \texttt{conv + nonlinearity} blocks; the classifier is global pooling followed by a linear head. A complete panel for CIFAR-10 with GELU is shown in Fig.~\ref{fig:app-cnn-c10-gelu}. % [tex:1249]
With fan-in initialization adjusted to keep $z\sim\mathcal N(0,1)$ (as in Sec.~\ref{app:cnn-extra}), ReLU satisfies % [tex:1440]
\mathbb{E}[\phi'(z)^2] \approx 0.456. % [tex:1446]
```
