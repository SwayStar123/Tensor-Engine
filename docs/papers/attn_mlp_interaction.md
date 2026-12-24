# Beyond Stability: Attention-to-MLP Interaction in Infinite-Depth Transformers

arXiv 2612.26055v1 · Zihan Yao, Ruoyu Wu, Tianxiang Gao · source: `references/papers/attn_mlp_interaction/iclr2027_conference.tex`, which `\input`s `math_commands.tex` (macros) and `\include`s `statement.tex` (AI-use statement, not transcribed), `app_initial.tex`, `app_training.tex`, `app_adam.tex`, `app_exp.tex`.

Anchors: [M:N] = line N of `iclr2027_conference.tex`; [I:N] `app_initial.tex`; [T:N] `app_training.tex`; [A:N] `app_adam.tex`; [E:N] `app_exp.tex`. Commented-out text ([A:272-305], an ε scaling remark; [T:2389-2403], an old proof) is dead and not transcribed. The paper states no parameterization table; its rate tables are in §4.

## 1. Scope and setting

- Question: the depth factor that stabilises residual accumulation also scales the attention output's contribution to the same block's MLP input [M:81-82].
- **Theory model**: depth $L$, width $n$, single head, no normalization, fixed sequence length $T$, attention output projection absorbed into the value map, no biases [M:145-163]. Logits $QK^\top/n$; all hidden entries iid $\mathcal N(0,n^{-1})$ [M:162-163].
- Stated scaling axes: depth, with width first ($n\to\infty$ at fixed $L$, then $L\to\infty$) in the training analysis [T:1309, T:1875-1878]; the initialization bounds are uniform in $n$ [I:208, I:399].
- Optimizer: SGD/GD on one sample, first update only [M:193, M:713, T:530]. Adam only through a signSGD surrogate, explicitly scaling predictions and not theorems [A:4].
- Proved: initialization stability (sufficient; necessary under causal masking), initialization interaction upper bounds, TP mean-field limit, one-update stability and interaction upper bounds (sufficient conditions, unmasked attention) [I:172-447, I:596-641, T:544-3151]. Empirical: standard multi-head pre-norm Transformers with AdamW [M:545].

## 2. Notation and definitions

- Block [M:88-95, M:147-161, I:39-49]:
  $$H_\ell=X_\ell+c_L\mathcal A_\ell(X_\ell),\qquad X_{\ell+1}=X_\ell+a_L\mathcal A_\ell(X_\ell)+b_L\mathcal M_\ell(H_\ell),$$
  $\mathcal A_\ell(X)=\mathrm{softmax}(Q_\ell K_\ell^\top/n)V_\ell$, $\mathcal M_\ell(H)=\phi(HW_{1,\ell}^\top)W_{2,\ell}^\top$. $a_L,b_L$: residual multipliers; $c_L$: **interaction coefficient**. The standard sequential block ties $c_L=a_L$ [M:97]; $c_L=0$ is the parallel block [E:26].
- **Within-block attention-to-MLP interaction** (same residual input, same MLP parameters) [M:166-178]:
  $$\mathcal I_\ell(X):=\mathcal M_\ell\big(X+c_L\mathcal A_\ell(X)\big)-\mathcal M_\ell(X).$$
- **Accumulated interaction**: $b_L\sum_{\ell=0}^{L-1}\mathcal I_\ell(X_\ell)$, the last term of the exact decomposition $X_L=X_0+a_L\sum\mathcal A_\ell(X_\ell)+b_L\sum\mathcal M_\ell(X_\ell)+b_L\sum\mathcal I_\ell(X_\ell)$; not a comparison of two separately propagated networks [M:182-191]. Measured as $\big(\tfrac1{nT}\mathbb E\|\cdot\|_F^2\big)^{1/2}$ [M:261-268], in the limit $\big(\tfrac1T\mathbb E\|\cdot\|_2^2\big)^{1/2}$ [M:498-503]. After one update both evaluations use the updated weights and the updated residual input [T:2750-2759].
- "Stability": the residual stream's scale stays uniformly bounded across layers [M:79].
- MLP names in training: $W_U:=W_1$, $W_M:=W_2$; $U=HW_U^\top$, $\Phi=\phi(U)$, $M=\Phi W_M^\top$ [T:57-67].
- $\eta_L$: common hidden-weight learning rate, $W^{k+1}=W^k-\eta_L\nabla_W\mathcal L$ [M:339-343]; $\eta_c>0$: a coefficient fixed independently of width and depth [M:285, M:484].

## 3. Assumptions

- Initialization: $\phi$ Lipschitz; $X_0$ independent of the hidden weights with $\sup\frac1{nT}\mathbb E\|X_0\|_F^2<\infty$; $T$ fixed [I:57-81].
- Necessity: causal masking; $\mathbb E_{Z}\phi(\sqrt qZ)^2\ge c_\phi q$; first-token input energy $\inf\frac1n\mathbb E\|[X_0]_{1,:}\|^2\ge c_0>0$ [I:479-495]. Verified for token embedding plus sinusoidal positions ($c_0=\tfrac12$) and ReLU ($c_\phi=\tfrac12$), SiLU, GELU ($c_\phi=\tfrac14$) [I:674-733].
- Training: embedding $\mathcal N(0,\sigma_E^2)$ with $\sigma_E^2>0$ width/depth independent, no positional encoding [T:19-31]; readout $\mathcal N(0,n^{-2})$, loss gradient Lipschitz [T:105-130]; $\phi\in C^2$ with bounded first and second derivatives [T:539]; $V,C,T,K$ fixed [T:530]; $c_L$ deterministic, fixed, $O(1)$ (learned gates not covered) [T:79]; **unmasked** attention [T:1309, T:1866, T:2747].
- Learning rates: embedding $n\eta_E$, hidden $\eta_\theta$, readout $\eta_{\rm out}/n$; $\eta_\theta$ width-independent but may depend on $L$ [T:428-433, T:1875-1878].

## 4. Rules / parameterization

**Stated rules.**

| quantity | rule | anchor |
|---|---|---|
| residual multipliers: stable if (iff with causal attention and nondegeneracy) | $L(a_L^2+b_L^2)=O(1)$; $a=L^{-\alpha},b=L^{-\beta}$: $\alpha,\beta\ge\tfrac12$ (given $c_L=O(1)$) | [M:213-246] |
| interaction coefficient | $c_L=O(1)$ suffices; $\Theta(1)$ admissible, need not decay | [M:229-234, I:288-292] |
| general-$c_L$ condition | $L[a_L^2+b_L^2(1+c_L^2)]=O(1)$ | [I:195-199, I:606-610] |
| SGD hidden lr, one update | $\eta_L(a_L+b_L)=O(1)$, $L\eta_L(a_L^2+b_L^2)=O(1)$ | [M:459-463] |
| ditto, $a=b=L^{-\alpha}$ | $\alpha\ge\tfrac12$, $\eta_L\lesssim\min\{L^\alpha,L^{2\alpha-1}\}$; $\eta_c$ at $\alpha=\tfrac12$, $\eta_cL$ at $\alpha=1$ | [M:478-486] |
| embedding, readout coefficients | $\eta_E=O(1)$, $\eta_{\rm out}=O(1)$ (rates $n\eta_E$, $\eta_{\rm out}/n$) | [T:2696, T:428-430] |
| SGD, per parameter | $\eta_V\sqrt{a^2+b^2c^2}+b(\eta_U+\eta_M)=O(1)$; $L[\eta_V(a^2+b^2c^2)+b^2(\eta_U+\eta_M)]=O(1)$ ($\eta_Q,\eta_K$ do not enter this forward pass) | [T:2687-2697, T:1961-1963] |
| signSGD (Adam surrogate) hidden lr | $\eta_{\theta,L}/n$; $a=b=L^{-\alpha}$: $\eta_L\lesssim\min\{1,L^{\alpha-1}\}$, chosen $\eta_cL^{\alpha-1}$ ($\alpha\in[\tfrac12,1]$) | [A:36-46, A:120-145] |
| signSGD, general | $\eta_{\rm att}+\eta_{\rm mlp}=O(1)$; $L[(a+b|c|)\eta_{\rm att}+b\,\eta_{\rm mlp}]=O(1)$; $\eta_E,\eta_{\rm out}=O(1)$ with embedding rate $\eta_E$ (not $n\eta_E$) | [A:97-116, A:73-84] |

**Accumulated-interaction upper bounds** ($a=b=L^{-\alpha}$) [M:282-316, T:3175-3191]:

| scaling | SGD $\eta_L$ | init, $c=a$ | init, $c=\Theta(1)$ | 1 update, $c=a$ | 1 update, $c=\Theta(1)$ |
|---|---|---|---|---|---|
| Depth-μP $L^{-1/2}$ | $\eta_c$ | $O(L^{-1/2})$ | $O(1)$ | $O((1+\eta_c)L^{-1/2})$ | $O(1+\eta_c)$ |
| CompleteP $L^{-1}$ | $\eta_cL$ | $O(L^{-3/2})$ | $O(L^{-1/2})$ | $O(L^{-3/2}+\eta_cL^{-1})$ | $O(L^{-1/2}+\eta_c)$ |

The signSGD table has the same bounds at $\eta_L=\eta_cL^{-1/2}$ and $\eta_c$ [A:239-269].

**Not specified**: Adam ε, weight decay, biases, normalization in theory, multi-head or growing head dimension, batch or duration scaling, the gate's depth rule beyond "μP hidden-layer weights" [E:36-38], any rule or lr for $c_L$ other than a fixed coefficient or a learned gate.

## 5. Theorems and propositions

- **Proposition (init stability)** (`prop:init-stability-main`) [M:209-227]: bounded input, Lipschitz $\phi$, $c_L=O(1)$, $L(a^2+b^2)=O(1)$ ⇒ $\sup\frac1{nT}\mathbb E\|X_\ell\|_F^2<\infty$. Proof [I:172-270]; explicit bound $\exp\{\ell[Ta^2+2C_\phi^2b^2(1+Tc^2)]\}[\ldots]$ [I:179-187].
- **Theorem (necessary and sufficient)** (`thm:init-stability-iff`) [M:238-247]: under causal attention and nondegeneracy, with $c_L=O(1)$, stability holds iff $L(a^2+b^2)=O(1)$. Proof [I:596-646]. Full self-attention: necessity only sketched under a token-Gram lower bound, left open [I:764-872].
- **Theorem (accumulated interaction at init)** (`thm:init-interaction-scaling`) [M:257-275]: $\sup_n(\ldots)^{1/2}=O(\sqrt L\,b_Lc_L)$. Proof: $\mathcal I_\ell$ are orthogonal across layers ($W_{2,\ell}$ independent, centred) and $\frac1{nT}\mathbb E\|\mathcal I_\ell\|^2\le C_\phi^2Tc_L^2\frac1{nT}\mathbb E\|X_\ell\|^2$ [I:317-392]. Tied: $O(L^{1/2-\alpha-\beta})$; $c=\Theta(1)$: $O(L^{1/2-\beta})$ [I:427-447].
- **Proposition (mean-field learning dynamics)** (`prop:mean-field-learning-main`) [M:351-408], fixed $L,K$: each learned linear field is Gaussian + response − $\eta_L\rho_{\theta,L}\bar C$ learning term, $\rho=a_L$ for $Q,K,V$, $b_L$ for $U,M$ [T:877-897]. Proof via TP Master Theorem [T:544-638, T:950-1100].
- **Lemma (first update)** [T:1537-1575, T:1891-1959]: $\delta\bar q^0=\delta\bar k^0=0$ and $\bar P^1=\bar P^0=\frac1T\mathbf 1\mathbf 1^\top$ (attention stays uniform).
- **Proposition (one-update joint stability)** (`prop:one-update-stability-main`) [M:453-475]: §4 conditions ⇒ $\sup_{L,\ell}[\frac1T\mathbb E\|\bar x^1_\ell\|^2+\|R^1_\ell\|_{\rm op}^2]<\infty$, $R^1_\ell=\mathbb E[D_{\delta\bar x^0_\ell}\bar x^1_\ell]$. Proof [T:2486-2601]. Sufficient only, first update only [T:2712-2713].
- **Theorem (accumulated interaction after one update)** (`thm:one-update-interaction-main`) [M:494-514]: $a=b=L^{-\alpha}$, $\alpha\ge\frac12$:
  $$\Big(\tfrac1T\mathbb E\big\|b_L\sum_\ell\bar{\mathcal I}^1_\ell\big\|^2\Big)^{1/2}=O\big(c_L[L^{1/2-\alpha}+\eta_LL^{1-2\alpha}]\big).$$
  Appendix form, general $a,b$: $\lesssim|c_L|[\sqrt L\,b_L+Lb_L^2(1+|c_L|\eta_V+\eta_U+\eta_M)]$, $\phi'$ Lipschitz [T:2926-2944]. Tied: $L^{1/2-2\alpha}+\eta_LL^{1-3\alpha}$ [T:3143-3150].
- **signSGD prediction** (not a theorem) [A:187-227]: $|c_L|[L^{1/2-\alpha}+\eta_LL^{1-\alpha}]$, assuming normalized-gradient contractions add no depth powers and the centred part keeps cross-layer cancellation [A:95, A:181-185, A:270].
- The paper states these are upper bounds: no lower bound, and no non-vanishing interaction is established [I:471, T:3169-3171, A:236-237].

## 6. Derivation logic / heuristics

1. Init: conditional centring kills cross terms, so second moments add: $L(a^2+b^2)$; $H$ is bounded only if $c\mathcal A$ is, so $c=O(1)$ [M:206-207].
2. First-order picture $\mathcal I_\ell\approx c_L\,D\mathcal M_\ell(X)[\mathcal A_\ell(X)]$; accumulation is set jointly by $b_L$ and $c_L$ [M:250-255]. Centred terms add as $\sqrt L$ [M:276].
3. One update: the Gaussian part still adds as $\sqrt L$; response and learning parts are correlated through the shared backward history and add linearly ($L$ terms of size $b_L^2\eta_L$ at $c_L=\Theta(1)$) [M:515, T:3100-3120].
4. Lr conditions: the first controls the local correction to each field ($\eta a,\eta b$), the second its accumulation in the stream ($L\eta a^2,L\eta b^2$) [M:443-444, M:477].
5. Sign updates remove $\rho_L/n$ from the step, so local scale $\eta_{\theta,L}$ and residual scale $\rho_L\eta_{\theta,L}$, versus $\rho_L\eta_\theta$ and $\rho_L^2\eta_\theta$ under SGD [A:93]; hence $\eta^{\rm sign}=L^{-\alpha}\eta^{\rm SGD}$ [A:132-141].
6. **Proposal**: treat $c_L$ as a design choice separate from residual scaling: keep it $\Theta(1)$ to retain interaction, or use explicitly parallel blocks [M:73, M:709]. No desideratum is formalised and no value of $c_L$ is derived.

## 7. Empirical claims

- Setup: dense multi-head pre-norm Transformers on English C4, $L\in\{4,16,64,128\}$, $n\in\{128,256,384\}$, Depth-μP and CompleteP, 1B tokens [M:545]. AdamW peak lr $6\times10^{-4}$, β $(0.9,0.95)$, ε $10^{-12}$, wd 0.1, batch $16\times8$, context 512, base width/depth 128/1, init std 0.02, seeds 1335-1337 [E:51-84]. Parameter-wise scaling per Depth-μP / CompleteP [E:46-48]. Results are figures only; no numeric result table.
- Tied interaction decays about $L^{-1/2}$ (Depth-μP) and $L^{-1}$ (CompleteP) once training begins, and grows during training; with $c=\Theta(1)$ it stays substantial [M:576, E:103-110].
- Tied beats parallel ($c=0$) at shallow depth; the gap nearly disappears at the largest depths [M:580].
- At $L=128$, fixed $c=x/L$, $x\in\{16,32,64,128\}$: suitable values beat tied; gains are sensitive, too much can degrade [M:605, E:175-178].
- Gates $H=X+\sigma_g(XW_g^\top)\odot\mathcal A(X)$ [E:31-33]: SiLU and linear beat sigmoid and fixed coefficients; at $n=384$ sigmoid gains are negligible [M:632]. Sigmoid gates concentrate near zero in deeper blocks and later training; signed gates keep both signs [M:700].

## 8. Reference code

None named.

## 9. Notes (ours)

### 9a. Errors and inconsistencies

1. **VERIFIED (claim exceeds what is proved).** "training can generate a non-vanishing interaction if its coefficient is decoupled" [M:519] and "can preserve an $O(1)$ interaction after learning" [M:517] rest on upper bounds only; the appendix says these estimates "do not establish a nonvanishing interaction" [T:3170-3171] (also [I:471]).
2. **VERIFIED (data budget).** Limitations give "up to width 384 and 5B tokens" [M:713]; the setup gives 1B [M:545, E:78].
3. **VERIFIED (hypothesis not stated).** The main-text one-update statements [M:453-475, M:494-514] never say attention is unmasked (only the mask-free softmax of the setup implies it [M:150-157]). The appendix setup admits a mask [T:50], but the one-update proofs require none ($P^0=\frac1T\mathbf1\mathbf1^\top$) [T:1866, T:2747], so they do not cover causal language models; the init necessity result assumes causal masking [M:240].
4. SUSPECTED (underspecified). [E:89-90] cites a "normalized accumulated-interaction measure defined in" the setup section, which defines the sum but no norm [M:180-191], and the paper does not say how $\mathcal I_\ell$ is taken through pre-norm in the experiments.

Recomputed and consistent: both rate tables, the tied rates [T:3149], the response identities and $B_\ell-B_{x,\ell}$ [T:2027-2056, T:3029-3034], and the $\eta_L$ bounds.

### 9b. Relation to our files

- **Hidden LRs AGREE** (tested on an MLP stack): SGD $\eta_c$ at $\alpha=\frac12$ and $\eta_cL$ at $\alpha=1$; signSGD (`LION`) $\eta_cL^{\alpha-1}/n$ (`tests/test_depth_zero_init.py::test_hidden_lrs_match_the_attention_mlp_interaction_paper`). The paper derives no $\epsilon$, decay or bias rule.
- **The paper's decoupled $c$ is expressible and derived.** Zoo graphs tie $c_L=a_L$ (`tensor_engine/model_zoo/models.py:66-68`, `:140-146`); with $H=h+c\cdot{\rm attn}$ read by the MLP as a separate add, a free $c$ derives $\Theta(1)$, the largest stable scale (with or without `non_lazy`; `non_lazy` only reports an imposed $c=L^{-1}$). Recorded as `ATTN_MLP_INTERACTION` (`tests/references.py`, [M:709]); AGREES (`tests/test_depth_zero_init.py::test_interaction_coefficient_against_the_attention_mlp_paper`, on a two-MLP block).
- **non_lazy gap (open, proposed todo), $c=L^{-1}$ imposed:** a gap in `non_lazy` when init may depend on depth: it is met by a depth-shrunk upstream init (embedding $L^{-1}$, `res_attn` and `res_mlp` $L^{-3/2}$, nothing unmet) because it compares own change with the init scale (`tensor_engine/solve.py:766`, `:817`; LP row `:2256-2261`; and `carries`, `:2155`, gives $H$ no witness of the stream's change); with depth-independent init (`init_independent_of=("depth",)`) the engine reports the lazy $H$ correctly (embedding $1$, `res_mlp` $L^{-1}$, unmet `non_lazy` `{'H': L^-1}`). Pinned as a strict xfail (`tests/test_depth_zero_init.py::test_non_lazy_is_not_met_by_shrinking_the_init`).
- **Related documented gap.** An imposed $\alpha>1$ derives silently (`lazy()` empty; only `_fading`, `tensor_engine/linting.py:259`, reports the fading writes), since `non_lazy` is documented as non-stream only (`tensor_engine/assumptions.py:2964-2966`).
- **TP VI.** `docs/papers/tp6.md:176` is a different within-block defect (product $\Delta W^{l2}\Delta W^{l1}$), not this paper's forward term.

Engine comparison (adjudicated 2026-12-24): hidden LRs AGREE (`ATTN_MLP_INTERACTION_LR`); decoupled coefficient derived (`ATTN_MLP_INTERACTION`); `non_lazy` gap (open, proposed todo, strict xfail) when $c=L^{-1}$ is imposed and init may depend on depth.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed); `% [prefix:N]` is the source line number, not TeX. `tests/references.py` points every sourced value here.

`attn_mlp_interaction/iclr2027_conference.tex`, `app_adam.tex`:

```tex
$\eta_L=\eta_c$ for $\alpha=1/2$ and % [M:485]
$\eta_L=\eta_cL$ for $\alpha=1$ are admissible hidden-weight learning rates. These conditions are sufficient for depth stability after one parameter update and, as at initialization in Proposition~\ref{prop:init-stability-main}, remain compatible with an independent interaction coefficient $c_L=\Theta(1)$. % [M:486]
In this paper, we studied how depth scaling affects accumulated attention-to-MLP interaction in Transformers. Our initialization analysis and one-update mean-field bounds show that the standard tied choice causes this interaction to vanish under both Depth-$\mu$P and CompleteP residual scalings. We identify stability conditions allowing $c_L=\Theta(1)$ independently of $a_L$ and $b_L$. Experiments with multi-head normalized Transformers show that suitable fixed coefficients retain interaction and improve learning over the tested depths, with further gains from signed adaptive gates. These gains do not imply universal superiority over parallel blocks, which allow concurrent attention and MLP computation. The choice therefore involves a trade-off between learning performance and training efficiency. By contrast, the standard tied design retains the sequential dependency while its explicit within-block interaction becomes negligible as depth increases. Our findings therefore motivate treating residual scaling and within-block interaction as separate design choices. % [M:709]
\eta_L=\eta_cL^{\alpha-1}, % [A:134]
$\eta_c/\sqrt L$ for $\alpha=1/2$ and $\eta_c$ for $\alpha=1$, while the actual hidden parameter learning rates include an additional factor $1/n$. These agree with the hidden-weight Adam scalings of Depth-$\mu$P and CompleteP, respectively. % [A:144]
```
