# Rethinking Language Model Scaling under Transferable Hypersphere Optimization (HyperP)
arXiv 2603.28743v2 · Liliang Ren, Yang Liu, Yelong Shen, Weizhu Chen (Microsoft) · source: references/papers/hyperp/neurips_2023.tex (the only `toplevel` source in `00README.json`; `references.bib` is ignored; there is no `\input`, the paper is one file)

Anchor convention: `[tex:N]` = `neurips_2023.tex:N`, relative to `references/papers/hyperp/`.

## 1. Scope and setting

- Architecture "Transformer-Next": dense pre-norm transformer, GQA with 4 KV heads, head dim 128, width $w=128d$ ($d$ = depth), $n_\text{head}=2d$, QK-Norm, headwise gated attention, SwiGLU with intermediate size $4w$; $d\in\{8,12,16,20,24\}$ = 208M-3.8B dense params. MoE variant "Transformer-Next-MoE": same, with SqrtGate and a shared expert, softmax after top-$k$ selection, sparsity 8 gives 913M-22.9B total params [tex:491].
- Optimizers: MuonH (Muon + Frobenius-sphere weight and update normalisation) for hidden matrices, AdamH (same normalisation with AdamW) for the LM-head matrix, plain AdamW for "the remaining vector parameters and embeddings" [tex:191].
- Scaling axes: width (theory, Thm 2), depth (theory, Thm 3 + experiments), training tokens $T$ (empirical power law only), batch size (measured, not part of HyperP), MoE sparsity $S$ and granularity $k$.
- Proved: first-order form of Frobenius-sphere update and weight-decay no-op (Thm 1, Cor 1); width transfer (Thm 2, under an isotropy assumption); depth scaling (Thm 3, worst-case first-order bound); bounded logits (Prop 1); classical-gating and SqrtGate RMS (Props 2-3). Empirical only: $\eta^*\propto T^{-0.32}$, batch exponent 0.558, all validation losses.

## 2. Notation and definitions

- $W\in\mathbb R^{d_\text{out}\times d_\text{in}}$ weight; $G$ update/gradient; $\eta$ learning rate; $\lambda$ weight decay; $\|\cdot\|_F$ Frobenius norm; $\|W\|_\text{rms}=\|W\|_F/\sqrt{d_\text{out}d_\text{in}}$ (used at [tex:882]); $\|x\|_\text{rms}=\|x\|_2/\sqrt{d_\text{in}}$ [tex:911].
- $w$ model width, $d$ model depth, $T$ training tokens (Table 1 caption) [tex:356]; $L$ = number of residual layers in Thm 3 [tex:297]; $\alpha_L$ = depth-dependent residual scaler [tex:299] (not to be confused with aspect ratio "$\alpha=128$" at [tex:491]).
- $c_W$ weight sphere radius, $c_G$ update norm. Generic hypersphere step [tex:179] (Eq. `eq:hyper_opt`):
  $$W\leftarrow C\,\frac{W-\eta G}{\|W-\eta G\|}$$
  with $C$ a constant and $\|\cdot\|$ the chosen matrix norm.
- MuonH step [tex:188] (Eq. `eq:muonh_update`):
  $$\widehat G=c_G\frac{G}{\|G\|_F},\qquad W^+=c_W\frac{W-\eta\widehat G}{\|W-\eta\widehat G\|_F},$$
  with $c_W=\|W_0\|_F$ (initial weight norm), $c_G=c_W$, and $G$ "the standard Muon update" [tex:191]. The paper says the update normalisation makes $\|\Delta W\|_F/\|W\|_F$ constant per layer so the same LR scale serves MuonH and AdamH [tex:191]. Thm 3 later allows $c_W\ne c_G$ [tex:302].
- Tangent projection $\Pi_T(\Delta)=\Delta-\frac{\langle\Delta,W\rangle_F}{\|W\|_F^2}W$ [tex:232].
- Operational names in Table 1 [tex:354-356]: *LR mult.* = per-parameter multiplier on the global LR $\eta$; *Init. std.*; *Res. mult.* = multiplier on residual-branch outputs; *Weight mult.*; *WD*.
- TPP = tokens per parameter $=T/N$ ($N$ = parameter count) [tex:494]. CEL (compute efficiency leverage) $\rho=C_\text{base}/C^*$ [tex:500].
- $S$ = MoE sparsity ratio, $k$ = number of active routed experts (granularity), layer has $kS$ routed experts [tex:418].

## 3. Assumptions

- Thm 1: $\|W\|_F=c_W$, $\|\Delta\|_F$ sufficiently small [tex:216-223].
- Thm 2: $\|W\|_\text{rms}=C/\sqrt{d_\text{in}}$ i.e. $\|W\|_F=C\sqrt{d_\text{out}}$ with $C=O(1)$ width-independent; $W$ approximately isotropic on its input space (nonzero singular values "sufficiently uniform"), equivalently for typical $X$: $\|WX\|_2\approx\frac{\|W\|_F}{\sqrt{\min(d_\text{in},d_\text{out})}}\|X\|_2$ [tex:273-280]; $\sqrt{d_\text{in}/\min(d_\text{in},d_\text{out})}=O(1)$ [tex:281]. Motivation: Muon's orthogonalised updates tend to keep a flat singular profile [tex:269].
- Thm 3: residual net with local Jacobians $O(1)$ under the width parameterization; small step so first-order linearisation holds ("$\eta\|G_l\|_F\ll\|W_l\|_F$") [tex:307, tex:328]. Part 1 additionally assumes $\|G_l\|_F=O(\alpha_L)$ (and, in the appendix, "$\|J^{(l)}_{f,x}\|_F=O(1)$ with depth", "$\|J^{(l)}_{f,W}\|_F=O(1)$", upstream signal $O(1)$) [tex:309, tex:1077, tex:1083, tex:1085]. Part 3 assumes $\sigma_l=O(1)$ with depth [tex:1198]. The paper states that no independence across layers is assumed; the bound is a deterministic triangle-inequality worst case [tex:328].
- Prop 1: $\|W\|_F=C$, $\|x\|_\text{rms}=O(1)$ [tex:396].
- Props 2-3: active expert outputs have equal RMS $r$ and are approximately pairwise uncorrelated, $\langle E_i,E_j\rangle\approx0$ [tex:431-437]. The paper argues hypersphere optimisation makes the equal-RMS assumption natural and Muon makes the uncorrelated approximation more realistic [tex:453].
- Data scaling: no theory; "there is no clear theory on how the learning rate should scale with the training tokens" [tex:331].
- LR-estimation: quadratic fit in $\log\eta$ with $R^2>0.99$ [tex:737].

## 4. Rules / parameterization tables

### Table 1 (`tab:mup-families`) [tex:351-389]: differences between $\mu$P, $\mu$P++ and HyperP under Muon-based optimizers

Caption [tex:354-356]: $\mu$P and $\mu$P++ apply Muon for matrix-like parameters "with adjustments of LR and WD following \cite{chen2025how}" and AdamW for unembedding and vector-like parameters; HyperP uses MuonH for matrix-like parameters, AdamH for unembedding weights and AdamW for vector-like parameters. $w$ width, $d$ depth, $T$ training tokens. $\mu$P++ is the Ren et al. 2025 scheme (cited, not defined in this paper).

| Parameter | Scheme | LR mult. | Init. std. | Res. mult. | Weight mult. | WD |
|---|---|---|---|---|---|---|
| Embedding/Vector | $\mu$P | $\propto1$ | $\propto1$ | — | $\propto1$ | $\propto1$ |
| Embedding/Vector | $\mu$P++ | $\propto1/\sqrt d$ | $\propto1$ | — | $\propto1$ | $0$ |
| Embedding/Vector | HyperP | $\propto1/\sqrt d$ | $\propto1$ | — | $\propto1$ | $0$ |
| Unembedding | $\mu$P | $\propto1$ | $\propto1$ | — | $\propto1/w$ | $\propto1$ |
| Unembedding | $\mu$P++ | $\propto1/\sqrt d$ | $\propto1$ | — | $\propto1/w$ | $0$ |
| Unembedding | HyperP | $\propto1/\sqrt d$ | $\propto1$ | — | $\propto1$ | $0$ |
| Hidden Weights | $\mu$P | $\propto\sqrt{d_{out}/d_{in}}$ | $\propto1/\sqrt{d_{in}}$ | $1$ | $\propto1$ | $\propto1/w$ |
| Hidden Weights | $\mu$P++ | $\propto\sqrt{d_{out}/(d_{in}d)}$ | $\propto1/\sqrt{d_{in}}$ | $1/\sqrt{2d}$ | $\propto1$ | $\propto1/w$ |
| Hidden Weights | HyperP | $\propto1/(T^{0.32}\sqrt d)$ | $\propto1/\sqrt{d_{in}}$ | $1/\sqrt{2d}$ | $\propto1$ | $0$ |

Text around the table [tex:350]: HyperP "eliminates the weight decay entirely" (Sec 3.1), "inherits native width transfer from the Frobenius-sphere constraint" (Sec 3.2), "applies the depth scaling" (Sec 3.3), and "incorporates the data scaling $\eta\propto T^{-0.32}$" (Sec 3.4). The paper gives no base-point normalisation (no $d_0$, $T_0$) for the proportionalities; Table 1 states only "$\propto$".

### Other rules stated in the text

- Sphere radius / update norm: $c_W=\|W_0\|_F$, $c_G=c_W$ [tex:191]. Weight-decay is set to 0 for MuonH [tex:507, tex:384].
- Initialisation actually used in the experiments: "The PyTorch default initialization from Kaiming uniform distribution is adopted" [tex:494]. The "vanilla MuonH" baseline uses "$\propto1/\sqrt{d_{in}}$ initialization" [tex:677].
- Width rule: with $\|W\|_F=C\sqrt{d_\text{out}}$ "hypersphere optimization ... preserves width transfer without explicit $1/w$ learning rate scaling as in standard $\mu$P" [tex:289].
- Depth rule (Thm 3 part 2) [tex:313]: $\eta_l=O\!\big(\frac1{L\alpha_L}\big)$; with $\alpha_L=L^{-1/2}$, $\eta_l=O(L^{-1/2})$.
- Data rule [tex:342] (Eq. `eq:data-scaling`): $\eta^*=24.27\cdot T^{-0.320}$, $T$ total training tokens; fitted at $d=8$ (208M params), 10.4B-166.4B tokens.
- Batch (measured, not a HyperP rule) [tex:561]: $\eta^*=4.66\times10^{-6}\cdot B^{0.558}$ ($B$ in tokens, 256K-2M), "exponent $\approx0.56$ sitting between the linear scaling rule (exponent 1.0) and the square-root rule (exponent 0.5, predicted by SDE analysis)". Batch fixed to 2M tokens afterwards [tex:561].
- MoE: SqrtGate replaces $g_i$ by $\sqrt{g_i}$; with a shared expert also multiply the final output $y$ by $1/\sqrt2$ [tex:453, tex:475]. Auxiliary load balancing weight $\gamma=0.1$ [tex:594]; loss in Section 7.
- Optimizer hyperparameters: momentum 0.95 for Muon and MuonH; linear LR decay to 10% of peak, no warm-up; independent weight decay for Muon [tex:494]. The MuonH momentum / Newton-Schulz details are not given.
- Base LRs of the compared methods (Sec 7) are in Section 7.

## 5. Theorems, lemmas, propositions, corollaries

(The paper's counters: `\newtheorem{theorem}`, `corollary` numbered within theorem, `lemma`/`proposition`/`remark` sharing the theorem counter [tex:70-74]. Labels are given instead of numbers.)

**Theorem (`thm:fnorm_tangent_update`, first-order form of Frobenius-sphere updates)** [tex:214]. Let $\|W\|_F=c_W$, $\widetilde W=W+\Delta$, $W^+=c_W\widetilde W/\|\widetilde W\|_F$. For sufficiently small $\|\Delta\|_F$:
$$W^+-W=\Pi_T(\Delta)+O(\|\Delta\|_F^2).$$
Proof idea [tex:927]: vectorise; expand $\|w+\delta\|_2=c_W(1+\langle w,\delta\rangle/c_W^2)+O(\|\delta\|^2)$ using $(1+z)^{1/2}=1+z/2+O(z^2)$; invert and multiply by $w+\delta$.

**Corollary (`cor:wd_noop`, weight decay is a first-order no-op)** [tex:242]. If $\Delta=-\eta G-\eta\lambda W$ then $W^+-W=-\eta\Pi_T(G)+O(\eta^2)$. Proof [tex:1005]: linearity of $\Pi_T$ and $\Pi_T(W)=0$. The paper states only the first-order result and leaves "the formal uniqueness characterization" of Frobenius as future work [tex:257].

**Theorem (`thm:width-scaling-hyperball`, width transfer under Frobenius sphere)** [tex:271]. Under the assumptions of Sec 3: $\|Y\|_\text{rms}\approx C\|X\|_\text{rms}$ for $Y=WX$. Proof idea [tex:879]: $\|W\|_\text{rms}=\|W\|_F/\sqrt{d_\text{out}d_\text{in}}$ gives $\|W\|_F=C\sqrt{d_\text{out}}$; isotropy gives $\|WX\|_2\approx\|W\|_F\|X\|_2/\sqrt{\min(d_\text{in},d_\text{out})}$ (the proof writes it first as $\|WX\|_2\le\|W\|_2\|X\|_2\approx\dots$ [tex:893]); then divide by $\sqrt{d_\text{out}}$ and use $\sqrt{d_\text{in}/\min}=O(1)$.

**Lemma (`lem:spectral-frobenius-sandwich`)** [tex:835]. $\|W\|_2\le\|W\|_F\le\sqrt r\|W\|_2$, $r=\operatorname{rank}W$, hence $\le\sqrt{\min(d_\text{in},d_\text{out})}\|W\|_2$; the upper bound is attained iff $r=\min(d_\text{in},d_\text{out})$ and all nonzero singular values are equal.

**Theorem (`thm:depth_scaling_fnorm`, depth scaling under Frobenius-sphere optimization)** [tex:305]. Residual net $x_{l+1}=x_l+\alpha_Lf_l(x_l;W_l)$, $\|W_l\|_F=c_W$ [tex:299]; assumptions as in Sec 3.
1. *Weight renormalization under scale-dependent optimizers.* If only the weights are renormalised as in Eq. `eq:hyper_opt` and $\|G_l\|_F=O(\alpha_L)$, the total first-order function perturbation is $O(L\alpha_L^2\eta_l)$. For $\alpha_L=L^{-1/2}$ a depth-independent $\eta_l=O(1)$ gives an $O(1)$ function-space update.
2. *Normalizing both weight and update.* If $\|U_l\|_F=c_G$, the perturbation is $O(L\alpha_L\eta_l)$, so $\eta_l=O\!\big(\frac1{L\alpha_L}\big)$; for $\alpha_L=L^{-1/2}$, $\eta_l=O(L^{-1/2})$.
3. *Post-norm.* For $x_{l+1}=\mathrm{LayerNorm}(x_l+\alpha_Lf_l(x_l;W_l))$ the same exponent holds because the standard deviation of the LayerNorm input is $O(1)$ with depth.

Proof idea [tex:1027-1202]: first-order Taylor expansion makes the total perturbation additive over layers [tex:1034]. For the pre-norm block, $\Delta x_{l+1}=A_l\Delta x_l+b_l$ with $A_l=I+\alpha_LJ^{(l)}_{f,x}$, $b_l=\alpha_LJ^{(l)}_{f,W}\Delta W_l$ [tex:1064-1066], unrolled as $\Delta x_L=\sum_{l=1}^L(\prod_{k=l+1}^{L-1}A_k)b_l$ [tex:1068-1075]; the $A_k$ products are treated as $O(1)$ so only $\|b_l\|$ is tracked. Part 1: $\|\Delta W_l\|_F=O(\eta_l\|G_l\|_F)=O(\eta_l\alpha_L)$ (gradient has one factor $\alpha_L$ from differentiating the block), $\|b_l\|=O(\eta_l\alpha_L^2)$, triangle inequality over $L$ layers gives $O(L\eta_l\alpha_L^2)$; with $\alpha_L=L^{-1}$ one gets $O(L^{-1}\eta_l)$, requiring $\eta_l=O(L)$ [tex:1093-1098]. Part 2: $\Delta W_l=-\eta_l\Pi_T(\widehat G_l)+O(\eta_l^2)$ with $\|\widehat G_l\|_F=c_G$ so $\|\Delta W_l\|_F=O(\eta_l)$, $\|b_l\|=O(\alpha_L\eta_l)$, total $O(L\alpha_L\eta_l)$; $\alpha_L=L^{-1/2}\Rightarrow\eta_l=O(L^{-1/2})$ and $\alpha_L=L^{-1}\Rightarrow\eta_l=O(1)$ [tex:1118-1139]. Part 3: the LayerNorm Jacobian (below) is $O(1)$ in operator norm, so the local weight sensitivity keeps the factor $\alpha_L$ [tex:1198-1202].

LayerNorm Jacobian used in the proof [tex:1177]: with $u=x+\alpha_Lf$, $\mu=\frac1d\mathbf 1^\top u$, $v=u-\mu\mathbf 1$, $\sigma=\sqrt{\frac1d\|v\|^2+\varepsilon}$, $P=I-\frac1d\mathbf 1\mathbf 1^\top$ (gain/bias ignored):
$$J_\text{LN}(u)=\frac1\sigma P-\frac1{\sigma^3d}vv^\top=\frac1\sigma\Big(P-\frac1{d\sigma^2}vv^\top\Big).$$

**Proposition (`prop:bounded`, bounded logits under hypersphere constraint)** [tex:395]. For $\|W\|_F=C$ and $\|x\|_\text{rms}=O(1)$:
$$\|Wx\|_2\le\|W\|_F\|x\|_2=C\|x\|_2=C\|x\|_\text{rms}\sqrt{d_\text{in}},\qquad |[Wx]_j|\le C\|x\|_2,\qquad \|Wx\|_\text{rms}\le C\sqrt{d_\text{in}/d_\text{out}}\,\|x\|_\text{rms}.$$
"The proposition similarly applies to the spectral sphere scenario where $\|W\|_2=C$." No separate proof is given.

**Proposition (`prop:moe-classical-gating`, classical gating is $k$-dependent)** [tex:425]. With $y_\text{route}=\sum_{i=1}^kg_iE_i(x)$, equal RMS $r$, pairwise uncorrelated: $\|y_\text{route}\|_\text{rms}\approx r\sqrt{\sum_ig_i^2}$; for $g_i\approx1/k$ this is $r/\sqrt k$; $\approx r$ only if routing is nearly one-hot.

**Proposition (`prop:moe-sqrt-gating`, SqrtGate is approximately $k$-invariant)** [tex:455]. $y'_\text{route}=\sum_{i=1}^k\sqrt{g_i}E_i(x)$ with $\sum g_i=1$ gives $\|y'_\text{route}\|_\text{rms}\approx r\sqrt{\sum_i(\sqrt{g_i})^2}=r$.

## 6. Derivation logic / heuristics

1. Weight decay: after Frobenius re-projection only the tangent component of an update survives to first order, so $\lambda W$ (radial) drops out; hence the $(\eta,\lambda)$ search reduces to $\eta$ [tex:212, tex:258].
2. Width: Frobenius and spectral norms are sandwiched (Lemma); Muon's orthogonalised updates favour a flat spectrum so $\|W\|_F/\sqrt r$ is a good proxy for $\|W\|_2$, "which leads to the same width-transfer property as in $\mu$P" [tex:269]. Fixing $\|W\|_F=C\sqrt{d_\text{out}}$ then gives width-stable output RMS without a $1/w$ LR scaling [tex:289].
3. Depth: first-order Taylor + triangle inequality over $L$ layers. A scale-dependent optimizer gives $\|G_l\|=O(\alpha_L)$ (one factor of $\alpha_L$); a normalised update removes it. Result: Depth-$\mu$P for both optimizer types is preserved on the sphere, and "the optimizer is not inherently transferable across model depth" as claimed by the MuonH authors, because the cumulative angular drift of the summed residual connections is neglected [tex:328].
4. Data: empirical power law (no derivation) [tex:331, tex:347]; the exponent matching Bjorck et al.'s AdamW value is read as possible universality, left as future work.
5. Logits: $\|W\|_F$ constraint bounds attention / router / LM-head logits, so no $Z$-loss is needed [tex:393].
6. MoE: expert outputs of equal RMS and weak correlation (hypersphere + Muon) make $\sum_ig_iE_i$ shrink with $k$ for softmax gating; $\sqrt{g_i}$ gating restores RMS $r$ [tex:453].

## 7. Empirical claims

General setup [tex:491-500]: SlimPajama, context 4K, batch 2M tokens, Chinchilla-style token scaling (50 TPP in FLOPs scaling), PyTorch Kaiming-uniform init, momentum 0.95, linear decay to 10% of peak, no warm-up. FLOPs per Chinchilla accounting incl. embedding/head/attention. Seeds are not mentioned in the paper; no error bars are given.

- **MuonH vs Muon** [tex:507-533]. $d=8$ dense, 10.4B tokens. Muon sweep $\eta\in\{4\text{e-}3,8\text{e-}3,10^{-2},2\text{e-}2,4\text{e-}2\}$, $\lambda\in\{4\text{e-}4,8\text{e-}4,10^{-3},2\text{e-}3,4\text{e-}3\}$, MuonH $\lambda=0$. Table 2 (`tab:muonh-vs-muon`): Muon (best $\lambda=10^{-3}$): fitted $\eta^*=0.0222$, loss 2.479; MuonH: $\eta^*=0.0155$, loss 2.475. MuonH optimal LR "$\sim1.4\times$ smaller"; Muon $\lambda=4\text{e-}3$ gives 2.500 ($+0.021$).
- **Data scaling** [tex:331-347], Table `tab:data-scaling` [tex:1214]: $d=8$, LR grid $\{0.004,\dots,0.018\}$ step 0.002, quadratic fit in $\log\eta$. Tokens 10.4B/20.8B/41.6B/83.2B/166.4B: $\eta^*=0.01515/0.01208/0.00958/0.00772/0.00635$, min loss $2.4741/2.4189/2.3773/2.3456/2.3214$. Fit $24.27\,T^{-0.320}$; leave-one-out mean absolute error 1.50%.
- **Depth** [tex:538-547], Tables `tab:depth-scaling`, `tab:depth-scaling-mup`, `tab:depth-mup` [tex:1233-1290]: co-scaled width and depth ($w=128d$), 10.4B tokens, LR grid $\{0.002,\dots,0.020\}$. Without Depth-$\mu$P $\eta^*=0.016/0.012/0.010/0.008/0.008$ at $d=8/12/16/20/24$ (losses 2.4693/2.3079/2.2196/2.1656/2.1263); with Depth-$\mu$P $\eta^*=0.014/0.016/0.016/0.016/0.014$ (losses 2.4734/2.3150/2.2250/2.1690/2.1320). Params 208M/570M/1.24B/2.31B/3.90B. At $\eta=0.020$ vs optimum without Depth-$\mu$P: $+0.023$ at $d=8$ (2.492 vs 2.469), $+0.098$ at $d=20$ (2.264 vs 2.166). "Depth-$\mu$P" here means the Table 1 hidden-weight residual multiplier and LR factor; the exact implementation of the "without" arm is not spelled out.
- **Batch size** [tex:551-561], Table `tab:bsz-scaling` [tex:1292]: 256K/512K/1M/2M tokens: $\eta^*=0.00504/0.00706/0.01056/0.01562$, loss $2.4711/2.4697/2.4700/2.4741$.
- **Auxiliary loss** [tex:576-594]. Switch-style $\mathcal L_\text{aux}=\gamma N\sum_{i=1}^Nf_iP_i$ [tex:579] with $f_i=c_i/\sum_jc_j$ (hard counts, global batch), $P_i=\sum_tp_{t,i}/\sum_j\sum_tp_{t,j}$. MaxVio [tex:590]: $(\max_ic_i-\bar c)/\bar c$, $\bar c=\frac1N\sum_ic_i$. $S=8,k=4$, no SqrtGate/shared expert, 10.4B tokens. Table 3 (`tab:load-balance`): $\gamma=10^{-3}/10^{-2}/10^{-1}$: best loss $2.334/2.336/2.332$, mean MaxVio $0.848/0.132/0.086$, $\eta^*=0.012$ for all (Table `tab:auxloss`). $\gamma=0.1$ adopted afterwards.
- **MoE sparsity** [tex:626], Table `tab:sparsity`: $S=1,2,4,8,16,32$, $k=4$, 208M active params: $\eta^*=0.0163/0.0162/0.0145/0.0139/0.0124/0.0115$, loss $2.4766/2.4236/2.3705/2.3262/2.2861/2.2529$ (a $0.224$ reduction from $S=1$ to $32$, about $5.2\times$ more dense FLOPs).
- **MoE granularity** [tex:640], Table `tab:topk`: $k=2,4,8,16,32,64$ without SqrtGate $\eta^*=0.0140/0.0132/0.0137/0.0126/0.0127/0.0122$, loss $2.4306/2.3263/2.3220/2.3178/2.3186/2.3244$; with SqrtGate $\eta^*=0.0139/0.0139/0.0135/0.0129/0.0131/0.0128$, loss $2.4131/2.3262/2.3156/2.3111/2.3096/2.3154$. Best with SqrtGate at $k=32$ (2.3096); baseline saturates at $k=16$.
- **FLOPs scaling** [tex:654-683], Tables `tab:flops-scaling`, `tab:leverage` [tex:1366-1400]. $d\in\{8,12,16,20,24\}$, 50 TPP; each method tuned once at $d=8$ by a coarse sweep $\{2\text{e-}3,4\text{e-}3,8\text{e-}3,10^{-2},2\text{e-}2,4\text{e-}2\}$. Four configurations [tex:676-679]: **Muon** = $\mu$P++ with $\propto1/w$ WD scaling, base LR 0.02, base WD $10^{-3}$; **MuonH** = vanilla MuonH, $\propto1/\sqrt{d_\text{in}}$ init, base LR 0.01; **MuonH+HyperP** base LR 0.02; **MuonH+HyperP MoE** ($S=8,k=8$) base LR 0.01. Fit $L=A\,C^{-b}+C_0$; floors $C_0$: HyperP 0.85, Muon 1.23, MuonH 1.62, HyperP MoE 0.87. Losses (Muon / MuonH+HyperP / MuonH) at FLOPs $2.14\text{e}19,1.49\text{e}20,6.59\text{e}20,2.19\text{e}21,5.96\text{e}21$: $2.4777/2.4804/2.4845$; $2.2257/2.2192/2.2099$; $2.0671/2.0526/2.0500$; $1.9591/1.9311/1.9558$; $1.8785/1.8365/1.9015$. CEL over Muon: HyperP $0.99/1.04/1.16/1.35/1.58$, MuonH $0.96/1.19/1.17/0.99/0.70$; MoE up to $3.38\times$ over dense. Fig `fig:hyperp-transfer` [tex:656]: loss-vs-LR curves with HyperP stay aligned $d=8$ to $20$ with "common base optimum $\eta_0=0.02$".
- **Stability** [tex:701-714]: six metrics ($Z=\frac1{BT}\sum\mathrm{LSE}(\mathbf z)^2$ for attention and router, output RMS, outlier % beyond $5\sigma$ from per-token mean) for MoE at $d\in\{8,12,16,20\}$ under the same transferred LR are "bounded and non-increasing"; attention $Z\approx200$-$220$; router $Z$ peak $56\to33$ ($d=8\to20$).
- **LR-fit sensitivity** [tex:723-737], Table `tab:sensitivity`: with $n=5$ points worst-case LR error 4.1%, loss error 0.04%; loss estimate 50-140$\times$ less sensitive than LR.
- **Architecture ablations** [tex:752-808]: Table `tab:qknorm` GA QK-Norm/QK-Norm/Baseline $\eta^*=0.0158/0.0151/0.0149$, loss $2.4727/2.4823/2.4960$; Table `tab:moe-ablation` (SharedExp+SqrtGate / SqrtGate / SharedExp) $\eta^*=0.0135/0.0135/0.0137$, loss $2.3154/2.3210/2.3215$. LRs used in the architecture scaling comparisons: 0.015, 0.015, 0.016 (dense baseline/QKNorm/GatedAttn+QKNorm) and 0.014 (MoE variants) vs 0.01 for the SharedExp+SqrtGate suboptimal baseline [tex:786, tex:795]. SqrtGate cuts router $Z$ peak ($\sim25\to>190$ without; $<40$ with) [tex:808].
- Limitations stated [tex:818]: Chinchilla-optimality assumed; 0.32 empirical with no theory; other architectures and larger scale untested; the batch exponent 0.56 deviates from SDE-predicted 0.5; momentum terms not analysed.

## 8. Reference code pointers

- Training codebase: `https://github.com/microsoft/ArchScale` [tex:141]. No code snippets or pseudocode in the paper.

## 9. Notes (ours, not the paper's)

### 9a. Errors / inconsistencies in the paper

- VERIFIED: the Fig. `fig:flops-scaling` caption [tex:668] says MuonH+HyperP "achieves 1.58$\times$ CEL than the MuonH baseline", while the text [tex:683], the intro [tex:163] and Table `tab:leverage` [tex:1386] define CEL relative to the Muon baseline (HyperP/Muon = 1.58; MuonH/Muon = 0.70 at $d=24$). HyperP vs MuonH would be a different number.
- VERIFIED (minor): [tex:561] says the minimum loss is stable "within a 0.001 difference across batch sizes from 256K to 1M"; Table `tab:bsz-scaling` [tex:1301-1303] gives 2.4711, 2.4697, 2.4700, a spread of 0.0014. For 2M, 2.4741 vs the minimum 2.4697 is 0.0044, while the text says "within 0.004" (Table caption [tex:1294] also says 0.004).
- VERIFIED (index): the unrolled sum [tex:1068-1075] writes $\Delta x_L=\sum_{l=1}^{L}(\prod_{k=l+1}^{L-1}A_k)b_l$ but the recursion $\Delta x_{l+1}=A_l\Delta x_l+b_l$ [tex:1066] gives $\Delta x_{L}=\sum_{l=1}^{L-1}(\prod_{k=l+1}^{L-1}A_k)b_l$ (or $\Delta x_{L+1}$ with products to $L$). Does not affect the exponents.
- SUSPECTED: Thm 3 part 1 as stated in the theorem says the standard stabilising scaling is $\alpha_L=L^{-1/2}$; Table 1 gives the residual multiplier as $1/\sqrt{2d}$ with $d$ the number of transformer blocks, and the paper never states that $L=2d$ residual branches (attention + MLP). The mapping $L\leftrightarrow2d$ is an unstated assumption.
- SUSPECTED: Thm 3 is applied to HyperP's Table 1 row ($\eta\propto1/\sqrt d$) with $\alpha_L=1/\sqrt{2d}$, which is rule part 2 ($\eta=O(1/(L\alpha_L))=O(L^{-1/2})$) only if $L\propto d$. This holds for the width-and-depth co-scaling used ($w=128d$), consistent with the table, but the theorem is stated for $L$ layers.
- SUSPECTED: the Thm 2 statement is an "$\approx$" under an isotropy assumption on $W$ itself, while the stated motivation [tex:269] is that Muon's *updates* are flat. For $d_\text{in}>d_\text{out}$ the statement's own factor $\sqrt{d_\text{in}/\min(d_\text{in},d_\text{out})}=\sqrt{d_\text{in}/d_\text{out}}$ is constant only at fixed aspect ratio.
- SUSPECTED: Table 1 applies the $T^{-0.32}$ LR factor only to the hidden-weights row; the Embedding/Vector and Unembedding rows show only $\propto1/\sqrt d$ (the text at [tex:350] says HyperP "incorporates the data scaling" without restricting it to hidden weights). Intended or omitted is not stated.
- SUSPECTED: Table 1's unembedding "Weight mult. $\propto1$" with "Init. std. $\propto1$" is given without any derivation; the paper's width theorem (Thm 2) covers $\|W\|_F=C\sqrt{d_\text{out}}$ for a matrix with rms $C/\sqrt{d_\text{in}}$, which for the head would be an init std $\propto1/\sqrt{d_\text{in}}$ not $\propto1$. Not resolved in the text; the experiments use PyTorch's default Kaiming-uniform init [tex:494].
- Ambiguity (not an error): HyperP's base LR $\eta_0=0.02$ [tex:656, tex:678] is not tied to a reference $(d_0,T_0)$; the depth experiments with Depth-$\mu$P at 10.4B tokens find $\eta^*\approx0.014$-$0.016$ [tex:547]. The relation between these two numbers is not explained.

### 9b. Discrepancies with our files

Compared against `docs/research/hyperp.md`. `tests/references.py` records Table 1's width part as `HYPERP_TABLE1` (LR mult. has no width factor on any row); the engine agrees at full rank and reads $n^{-1/2}$ for hidden matrices past a fixed per-step rank (`HYPERP_TABLE1_FIXED_RANK`, a `KNOWN_DISAGREEMENTS` entry).

- `docs/research/hyperp.md:76` says Theorem 3 "Uses L = 2d residual branches (attention + MLP per block)"; the paper states only Res. mult. $1/\sqrt{2d}$ in Table 1 [tex:384] and does not say $L=2d$ (see 9a).
- `docs/research/hyperp.md:198` states a sparsity law "L* = 0.505 S^-0.171 + 1.973"; this expression does not appear in `neurips_2023.tex` (grep for 0.505, 0.171, 1.973 finds nothing). It may come from a figure image (`moe_s_scaling_laws.png`: "Right: Optimal loss follows a power law in the MoE sparsity" [tex:634]) which was not checked.
- `docs/research/hyperp.md:103` writes the operational rule $\eta_\text{hidden}(d,T)=\eta_0(T/T_0)^{-0.32}(d/d_0)^{-1/2}$ with $d_0=8$; the paper gives only the unnormalised "$\propto1/(T^{0.32}\sqrt d)$" [tex:384] and never defines $T_0$ or $d_0$ (our note's normalisation is an interpretation).
- `docs/research/hyperp.md:44-51`: our note's remark that decoupled WD is exactly an LR reparametrization on a norm sphere is our own result; the paper claims only the first-order statement [tex:242-254].
- `docs/research/hyperp.md:69` and `:72` ($\alpha_L=L^{-1}\Rightarrow\eta=O(L)$ in the raw-gradient case and $O(1)$ in the normalised case) match [tex:1098, tex:1139].
- `docs/research/hyperp.md:11-23` ("relative update $\|\Delta W\|_F/\|W\|_F=\eta$ ... by construction") restates [tex:191], which says the relative update magnitude "is constant for a given layer" without writing it as exactly $\eta$.
- Our note's remaining Table 1, Eq. 2, Eq. 8, batch-law and Tables 4-13 transcriptions were compared with the TeX and match (Table numbering in our note follows the order of appearance: main-text tables 1-3, appendix tables 4-13).

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed); `% [tex:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`neurips_2023.tex` (Table 1, the HyperP rows of Embedding/Vector, Unembedding and Hidden Weights):

```tex
& HyperP & $\propto 1/\sqrt{d}$ & $\propto1$ & — & $\propto 1$ & 0 \\ % [tex:372]
& HyperP & $\propto 1/\sqrt{d}$ & $\propto1$ & — & $\propto 1$ & 0 \\ % [tex:378]
& HyperP & $ \propto1/(T^{0.32}\sqrt{d})$ & $\propto 1/\sqrt{d_{in}}$ & $1/\!\sqrt{2d}$ & $\propto 1$ & 0\\ % [tex:384]
```
