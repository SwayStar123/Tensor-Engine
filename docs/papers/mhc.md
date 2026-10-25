# mHC: Manifold-Constrained Hyper-Connections
arXiv 2512.24880v2 · Zhenda Xie, Yixuan Wei, Huanqi Cao et al. (DeepSeek-AI) · source: `references/papers/mhc/main.tex` (single file; `commands.tex` only holds macros). Macros: `\hpre{l}`=$\mathcal H^{\rm pre}_l$, `\hpost{l}`, `\hres{l}`, `\tlhX`=tilde (raw, pre-constraint), `\ttlhX`=double tilde (unnormalised matmul output) [40-48].

Anchor convention: `[N]` = `main.tex:N`.

## 1. Scope

Architecture/systems paper on the residual stream: $n$ parallel streams, three learned maps per layer, the residual map constrained to doubly stochastic matrices [208-210, 319-326]. Pre-norm Transformer (MoE, MLA) in experiments [315, 452, 600]. No width/depth scaling exponents, no initialisation for $\phi$ or $b$, no hyperparameter-transfer claims (None in the source). Rigour: the stability properties are stated as properties of exact doubly stochastic matrices [331-333]; the implementation uses a finite iterate [363, 542].

## 2. Notation

- Single-stream residual $x_{l+1}=x_l+\mathcal F(x_l,\mathcal W_l)$, $x\in\mathbb R^C$ [169-173].
- Stream $x_l\in\mathbb R^{n\times C}$, $n$ = expansion rate [192, 234]. HC layer [187-190]:
$$x_{l+1}=\mathcal H^{\rm res}_lx_l+\mathcal H^{{\rm post}\top}_l\,\mathcal F(\mathcal H^{\rm pre}_lx_l,\mathcal W_l),$$
 $\mathcal H^{\rm res}\in\mathbb R^{n\times n}$ (mixes within the stream), $\mathcal H^{\rm pre}\in\mathbb R^{1\times n}$ (reads a $C$-vector), $\mathcal H^{\rm post}\in\mathbb R^{1\times n}$ (writes back) [193-194, 234]. So row $i$ of $\mathcal H^{\rm res}$ is output stream $i$'s weights over the sources.
- Depth unrolling [200-201]: $x_L=(\prod_{i=1}^{L-l}\mathcal H^{\rm res}_{L-i})x_l+\sum_{i}(\prod_j\mathcal H^{\rm res}_{L-j})\mathcal H^{{\rm post}\top}_i\mathcal F(\mathcal H^{\rm pre}_ix_i,\mathcal W_i)$.
- Amax Gain Magnitude [274, 286]: max absolute row sum of the composite $\prod\mathcal H^{\rm res}$ (forward signal) and max absolute column sum (backward gradient), averaged over tokens of a sequence.
- Manifold $\mathcal M^{\rm res}$ = Birkhoff polytope [321-324]: $\{H\in\mathbb R^{n\times n}\mid H\mathbf 1=\mathbf 1,\ \mathbf 1^\top H=\mathbf 1^\top,\ H\ge0\}$. $\mathcal T_r,\mathcal T_c$: row / column normalisation [361-362].
- HC dynamic/static decomposition [236]: "input-dependent" (dynamic) and "global" (static) coefficients.

## 3. Assumptions

- Gating factors $\alpha^{\rm pre},\alpha^{\rm post},\alpha^{\rm res}\in\mathbb R$ are "learnable gating factors initialized to small values" [246]; value 0.01 for all three, all sizes [609]. Static biases and $\phi,\theta$: init not stated (None in the source).
- $n=4$ throughout [212, 368, 453, 608].
- Sinkhorn truncated at $t_{\max}=20$ "as a practical value" [363, 610]; the iterate is only approximately doubly stochastic [542].
- Optimizer for all parameters: AdamW, betas (0.9, 0.95), $\epsilon=10^{-20}$, weight decay 0.1, step schedule [618-625]. The table does not split mHC parameters from the rest.
- Norm: RMSNorm over the flattened stream $\mathrm{vec}(x_l)\in\mathbb R^{1\times nC}$ [340-343], no tanh (HC's dynamic part uses tanh [240-242]).

## 4. Rules

### 4.1 HC coefficients (baseline) [237-246]
$\tilde x=\mathrm{RMSNorm}(x_l)$; $\mathcal H^{\rm pre}=\alpha^{\rm pre}\tanh(\theta^{\rm pre}\tilde x^\top)+b^{\rm pre}$, same for post and res; $\theta^{\rm pre},\theta^{\rm post}\in\mathbb R^{1\times C}$, $\theta^{\rm res}\in\mathbb R^{n\times C}$, $b^{\rm pre},b^{\rm post}\in\mathbb R^{1\times n}$, $b^{\rm res}\in\mathbb R^{n\times n}$ [246]. Disabled maps use fixed $1/n$ (pre), ones (post), identity (res) [255].

### 4.2 mHC coefficients [340-358]
$$\vec x'=\mathrm{RMSNorm}(\mathrm{vec}(x_l)),\quad \tilde{\mathcal H}^{\rm pre}=\alpha^{\rm pre}(\vec x'\phi^{\rm pre})+b^{\rm pre},\quad \tilde{\mathcal H}^{\rm post}=\alpha^{\rm post}(\vec x'\phi^{\rm post})+b^{\rm post},\quad \tilde{\mathcal H}^{\rm res}=\alpha^{\rm res}\,\mathrm{mat}(\vec x'\phi^{\rm res})+b^{\rm res}$$
$\phi^{\rm pre},\phi^{\rm post}\in\mathbb R^{nC\times n}$, $\phi^{\rm res}\in\mathbb R^{nC\times n^2}$ [349]. Constrained maps [352-358]:
$$\mathcal H^{\rm pre}=\sigma(\tilde{\mathcal H}^{\rm pre}),\qquad \mathcal H^{\rm post}=2\sigma(\tilde{\mathcal H}^{\rm post}),\qquad \mathcal H^{\rm res}=\text{Sinkhorn-Knopp}(\tilde{\mathcal H}^{\rm res}).$$
Non-negativity of pre/post "prevents signal cancellation" and is "a special manifold projection" [336].

### 4.3 Sinkhorn-Knopp [359-363]
Positivity by exponent: $M^{(0)}=\exp(\tilde{\mathcal H}^{\rm res})$ (no row-softmax, no $\epsilon$ stated). Iteration $M^{(t)}=\mathcal T_r(\mathcal T_c(M^{(t-1)}))$: column normalisation first, row normalisation last in each iteration. "Converges to a doubly stochastic matrix $\mathcal H^{\rm res}=M^{(t_{\max})}$ as $t_{\max}\to\infty$"; $t_{\max}=20$.

### 4.4 Fused-kernel form [383-394]
$[\tilde{\tilde{\mathcal H}}]=\vec x\,\phi$ (tf32 matmul, $\phi\in[nC,n^2+2n]$, RMSNorm weight absorbed); $r=\|\vec x\|_2/\sqrt{nC}$; $\tilde{\mathcal H}=\frac1r[\alpha\tilde{\tilde{\mathcal H}}]+b$ (the divide-by-norm moved after the matmul, "mathematically equivalent" [371]); then $\sigma$, $2\sigma$, Sinkhorn as above. $\alpha$, $b$ in float32.

### 4.5 Configuration [608-625]
| item | 3B | 9B | 27B | 3B/1T |
|---|---|---|---|---|
| layers | 12 | 18 | 30 | 12 |
| width $C$ | 1280 | 1920 | 2560 | 1280 |
| $n$ / $\alpha$ init / $t_{\max}$ | 4 / 0.01 / 20 | same | same | same |
| batch | 320 | 512 | 1280 | 2560 |
| base lr | 8.6e-4 | 5.9e-4 | 4.0e-4 | 9.0e-4 |

Warmup 2000 steps, seq 4096 [612-617]; $\alpha$ init does not vary with depth 12 / 18 / 30 [609].

## 5. Theorems and properties (stated, not proved)

- No numbered theorems. Properties of a doubly stochastic $\mathcal H^{\rm res}$ [331-333]: (1) norm preservation, $\|\mathcal H^{\rm res}\|_2\le1$, non-expansive; (2) closure under products, so the composite across depth stays doubly stochastic; (3) Birkhoff polytope = convex hull of permutations, "repeated application ... tends to increase the mixing of information across streams monotonically".
- $n=1$ degenerates to the scalar 1, the plain residual [328]. $\mathcal H^{\rm res}x$ is a convex combination of the inputs, "the feature mean is conserved, and the signal norm is strictly regularized" [210].
- Expansion of the HC composite: unconstrained, "fails to preserve the global mean", unbounded amplification or attenuation [205]; measured gain up to 3000 [274, 543].
- Recomputation block size [420-424]: $L_r^*=\arg\min[nC\lceil L/L_r\rceil+(n+2)CL_r]\approx\sqrt{nL/(n+2)}$.

## 6. Derivation logic

1. The identity map is what keeps deep residual training stable [176-182]; HC's unconstrained $\mathcal H^{\rm res}$ breaks it because the product of $\mathcal H^{\rm res}$ drifts [205, 270-271].
2. Fix: constrain $\mathcal H^{\rm res}$ to a set that is non-expansive, closed under products and allows mixing (identity alone forbids mixing) [319-321, 331-332]; the Birkhoff polytope is that set.
3. Realise it with Sinkhorn-Knopp on $\exp$ of the raw map [359-363].
4. Pre/post are only sign-constrained ($\sigma$, $2\sigma$) [336, 354-355]; the factor 2 on post is not motivated in the text (None in the source).
5. Accepting finite iteration: row sums are 1 after the last row step; the backward (column) gain deviates slightly from 1, and the composite deviation stays bounded [542].

## 7. Empirical claims

- Ablation [251-267]: loss gap vs baseline $-0.022$ ($\mathcal H^{\rm res}$ only), $-0.025$ (+pre), $-0.027$ (+post): the residual map gives most of the gain.
- 27B: HC shows a loss surge near step 12k tied to gradient-norm instability [273]; mHC final loss $-0.021$ vs baseline [496]. Benchmarks BBH 43.8 / 48.9 / 51.0 (baseline / HC / mHC), DROP 47.0 / 51.6 / 53.9, etc. [485-490].
- Gain: HC composite Amax gain peaks ~3000; mHC composite max about 1.6 (20 iterations; single-layer backward gain slightly off 1) [274, 542-543].
- Scaling 3B / 9B / 27B and a 1T-token 3B run: advantage "robustly maintained ... only marginal attenuation" [517-519]; no numbers in the text (figure only).
- Overhead 6.7% at $n=4$ [212, 368]; memory-access table (HC total read $(5n+1)C+n^2+2n$, write $(3n+1)C+n^2+2n$) [305-310].

## 8. Reference code pointers

None in the source (no repo link; kernels in TileLang, Eq. [383-394] only) [397].

## 9. Notes (ours, not the paper's)

### 9a. Errors/inconsistencies in the paper

1. **SUSPECTED, finite iterate called doubly stochastic.** [363] writes $\mathcal H^{\rm res}=M^{(t_{\max})}$ "doubly stochastic" and [331-332] claim closure and $\|\cdot\|_2\le1$; with $t_{\max}=20$ only the rows are exactly normalised (last step is $\mathcal T_r$); the paper itself concedes the column (backward) gain deviates and the composite reaches ~1.6 [542]. A composite max gain above 1 shows the finite iterates are not in the polytope, so properties (1)-(2) hold for the limit only.
2. **VERIFIED, `Table 5` is not the paper's label.** Appendix tables are renumbered with an `A` prefix [637-640]; the hyperparameter table is the first appendix table (Table A1, [628]). Our `docs/research/frontier_deepseek_v4.md:137` cites "Table 5" (see 9b).
3. **SUSPECTED, "entropically project" [209].** Sinkhorn-Knopp on $\exp(\tilde H)$ gives the KL-closest scaling of that matrix to the polytope's scaling orbit, not the Euclidean projection that "manifold projection" [321-322, 336] suggests; the text does not define the projection operator.
4. **SUSPECTED, "monotonically increase the mixing" [333]** is stated without proof or measurement.
5. **VERIFIED, notation.** The dimension of $x_l$ is $1\times C$ at [234] and $C$ at [173] (row vs column); $\mathcal H^{\rm post}$ "maps the layer output back" [194] but is applied as $\mathcal H^{{\rm post}\top}$ [188]; `\tilde{\mathcal H}` is the raw map at [344-346] but the post-scaled map at [390] (double tilde at [388] is the matmul output). Cosmetic.
6. **SUSPECTED, weight decay on $\alpha$, $b$.** [625] lists one weight decay 0.1 for everything; whether it applies to the gates and static biases is not stated.

### 9b. Discrepancies between this paper and our files

Orientation first: `torch_ops.mix_streams` computes $out_k=\sum_jM_{jk}x_j$ (`tensor_engine/torch_ops.py:165`), so the engine's mixing is $M=\mathcal H^{{\rm res}\top}$ (column $k$ of $M$ = row $k$ of $\mathcal H^{\rm res}$). `torch_ops.sinkhorn` (`torch_ops.py:52-59`) does softmax over $M$'s last dim (= normalising over $\mathcal H^{\rm res}$'s columns, $\mathcal T_c$ on exp), then a column step of $M$ (= $\mathcal T_r$ on $\mathcal H^{\rm res}$), then 19 rounds of the same pair; 20 $\mathcal T_c$ and 20 $\mathcal T_r$ steps, the last being $\mathcal T_r$. In $\mathcal H^{\rm res}$ terms this is exactly [359-363] (plus $\epsilon=10^{-6}$ in every divide, which the paper does not have).

1. `docs/findings_log.md:1246-1250` (2026-10-09) says the engine's order is "row-first/column-last" and "only a DeepSeek-style projection rather than an exact transcription" of the published iteration. Paper [361]: $\mathcal T_r\circ\mathcal T_c$ on $\mathcal H^{\rm res}$ ($\mathcal T_c$ first, $\mathcal T_r$ last), and DeepSeek-V4 says the same (`references/papers/deepseek_v4/main.tex:358-361`; `docs/papers/deepseek_v4.md:22`). The engine's "last = column" is in $M=\mathcal H^{\rm res\top}$ coordinates (`torch_ops.py:165, 55-58`), so it equals the paper's order; the finding's claim of a deviation is an orientation artefact (up to $\epsilon$). The row-normalisation-last claim itself is correct for both papers; V4 does not differ from mHC on order, $t_{\max}$ or $\exp$.
2. `tensor_engine/primitives/sinkhorn.py:1` ("Finite DeepSeek Sinkhorn ending in an epsilon-regularised column normalization") and `docs/research/mhc_executed_sinkhorn.md:5-6`, `docs/research/spectral_view.md:12` (column step last): true in $M$ coordinates, but nothing there says $M=\mathcal H^{\rm res\top}$; read against [361] they look like the opposite order. `tensor_engine/primitives/hyper_residual.py:108, 139, 311` and `claims/streammix.py:310` (`COLUMN_SUBSTOCHASTIC_TRANSPORT`) use "column sums" = the paper's row sums (forward gain, exact after the last $\mathcal T_r$ [361]); the paper's "column sum" = backward gain [274] is the engine's row sum.
3. `docs/research/frontier_deepseek_v4.md:128-132, 334` ("paper `T_r∘T_c`, column first, ends with rows; kernel: row softmax first, ends with columns") records the order as a paper/code difference; by the engine's own `comb[j,k]` convention (frontier_deepseek_v4.md:131, `hc_post out_k = Σ_j comb[j,k] X_j`) the kernel is the transposed form of [361], i.e. the same iteration, not a difference. (Kernel code is not anchored here; only the TeX side is.)
4. `docs/findings.md:518` and `docs/findings_log.md:1600, 3541, 3627` ("DeepSeek's constant gate", "constant α = 0.01"): paper [609] gives a constant *initial* $\alpha=0.01$, identical at 12 / 18 / 30 layers, but $\alpha$ is "learnable" [246] and trained with AdamW at one lr [618-625]; "constant" is true of the init across depth, not of the gate during training, and the paper never says $\alpha$ is frozen. V4 states only "initialized to small values" [`deepseek_v4/main.tex:347`]. The same entries do not distinguish $\alpha^{\rm pre/post/res}$; the paper uses 0.01 for all three.
5. `docs/research/frontier_deepseek_v4.md:137` cites "[mHC App. A.1 Table 5]" for $\alpha=0.01$; the TeX has it in the appendix table [609], numbered A1 (9a item 2).
6. `docs/research/frontier_deepseek_v4.md:139-142` says the composite value 1.6 appears "only in a secondary summary ... not verified"; the paper states it at [542] ("maximum value of approximately 1.6", 27B, 20 iterations).
7. `docs/research/frontier_deepseek_v4.md:27` ("sigmoid read/write vectors") vs [354-355]: read is $\sigma$, write is $2\sigma$ (the same file's line 127 has $C=2\sigma$ correctly). `tensor_engine/primitives/hyper_residual.py:322` (conformance graph) uses plain `sigmoid` for the write gate $C$; the paper's write gate is $2\sigma$ [355], a constant factor 2 (does not change exponents; `docs/research/cross_arch_constants.md:93` has $2\sigma$ right).
8. `tensor_engine/primitives/hyper_residual.py:321-326` conformance graph: gate = zero-init bias plus `W_*` on `norm(X, gain=False)` with no $\alpha$ scalars; paper [344-346] has $\alpha\cdot(\vec x'\phi)+b$ with $\alpha$ init 0.01 [609]. The engine's $W$ stands for $\alpha\phi$ (their product's init scale is not separated), so the $\alpha$-vs-$\phi$ split of init and lr is not a paper rule; the paper gives no init for $\phi$ or $b$.
9. `docs/research/frontier_deepseek_v4.md:301-302` assumes $S_{\rm res}=0$ so $B$ starts uniform; the paper states no static-bias init [None in the source], so uniform-at-init is our assumption (consistent with the paper's silence, not supported by it). Same for `docs/findings_log.md:1600` ("base_res = 0").
10. `docs/findings_log.md:3534` ("mHC carries no depth factor in DeepSeek") is consistent with the paper: no depth-dependent factor appears in [340-363, 609].
