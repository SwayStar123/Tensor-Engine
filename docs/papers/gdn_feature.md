# Unlocking Feature Learning in Gated Delta Networks at Scale

arXiv 2606.04048v1 · Yifeng Liu, Quanquan Gu · source: references/papers/gdn_feature/paper.tex (single file, no `\input`)

Anchor convention: `[p:N]` = line N of `paper.tex`. Commented-out drafts of the $\alpha_t$ linearisation
[p:175-207] are dead text, not transcribed. Figures are cited by `\label`; their numbers are not in the TeX.

## 1. Scope and setting

- Architecture: Gated Delta Network (GDN) [p:99]:
  $S_t=S_{t-1}(\alpha_t(I-\beta_tk_tk_t^\top))+\beta_tv_tk_t^\top$ [p:101], $o_t=S_tq_t$ [p:105]; a short
  convolution and SiLU after the q, k, v projections, L2 normalisation of q and k, RMSNorm before the output
  projection [p:107].
- Axis: the width $d$ only [p:109]. The analysis has one $d$ with $W_q,W_k,W_v\in\mathbb R^{d\times d}$ [p:137]; no
  heads in the theory.
- Optimizers: SGD (main text [p:224-467]) and AdamW (appendix [p:607-704]).
- Proved vs empirical: coordinate-size (order-of-magnitude) estimates at initialization, with independence
  assumptions; no theorem or lemma environment, no infinite-width limit proof. One proof, of
  $|\partial\alpha_t/\partial z_{\alpha,t}|<1$ [p:209-213]. Transfer is shown experimentally [p:483-486].

## 2. Notation and definitions

- $\Theta(d^a)$-sized coordinates: $\|v\|^2/d=\Theta(d^{2a})$, entries regarded as roughly i.i.d. Gaussian
  [p:112-114]. For matrices: each entry of order $\Theta(c)$ [p:126].
- Desiderata: (pre)activations $\Theta(1)$, output $O(1)$, parameters updated as much as possible without divergence
  [p:116].
- $\tilde q_t,\tilde k_t,v_t$ = ShortConv of $W_qx_t,W_kx_t,W_vx_t$; $q_t=\tilde q_t/\|\tilde q_t\|$,
  $k_t=\tilde k_t/\|\tilde k_t\|$ [p:136-140].
- Gates [p:169-173]: $\beta_t=\sigma(W_\beta x_t)$;
  $\alpha_t=e^{g_t}$, $g_t=-e^{a_{\log}}\ln(1+e^{W_\alpha x_t+b})$; $W_\alpha,W_\beta\in\mathbb R^{1\times d}$;
  $a_{\log},b$ scalars shared within each head.
- $g_t=\partial\mathcal L/\partial o_t$ [p:259] (the symbol $g_t$ is used for both); $\eta^\ell$ per-layer SGD LR [p:237].
- Table shapes $W\in\mathbb R^{n_\ell\times n_{\ell-1}}$; input weights and biases have $n_{\ell-1}=\Theta(1)$
  [p:450].

## 3. Assumptions

- Hidden state: $\|x_t\|=\Theta(\sqrt d)$ and $\|\Delta x_t\|=\Theta(\sqrt d)$ [p:128-131].
- SiLU activations ignored; an approximation, "adequate for the initialization" [p:133, p:219-222].
- $\alpha_t,\beta_t$ bounded away from 0 and 1 (state contraction) [p:148].
- Entries of $S_t$ and $q_t$ approximately independent and zero-mean [p:151]; appendix: $S_{t-1}$ independent of
  $v_t,k_t$, $v,k$ zero-mean, $\mathbb E[\alpha_t^2]<1$ [p:561-567, p:596].
- Modules outside the GDN mixer follow μP: $\partial\mathcal L/\partial(\sqrt d\,o_t)=\Theta(1/d)$, so
  $g_t=\Theta(1/\sqrt d)$ [p:261].
- **Assumption (`ass:short_memory`)** [p:239-255]:
  $\partial\mathcal L/\partial S_t=g_tq_t^\top+$ BPTT tail; each tail term has the direct term's $d$-order;
  $L_{\rm eff}=\sum_{\tau=t}^T\prod_{s=t+1}^\tau\alpha_s=O(1)$ ($(1-\bar\alpha)^{-1}=O(1)$), so only $g_tq_t^\top$
  is used. For slow forgetting $L_{\rm eff}=O(T)$ and the LRs "should be scaled down by $1/L_{\rm eff}$" [p:254].
- $\langle q_t,k_t\rangle=\Theta(1/\sqrt d)$ (independent entries at initialization) [p:276].

## 4. Rules / parameterization tables

**SGD** (`tab:gdn_sgd_formulation`) [p:448-465]; entries in $n$ are orders:

| | input weights & all other biases | output weights | hidden weights (except $W_\alpha,W_\beta$) | $W_\alpha,W_\beta$ | $a_{\log},b$ |
|---|---|---|---|---|---|
| initial variance | $1/n_{\ell-1}$ | $1$ | $1/n_{\ell-1}$ | $1/n_{\ell-1}$ | $1$ |
| multiplier | $1$ | $1/n_{\ell-1}$ | $1$ | $1$ | $1$ |
| SGD LR | $n_\ell$ | $n_{\ell-1}$ | $1$ | $1/\sqrt{n_{\ell-1}}$ (original: 1) | $\sqrt{n_{\ell-1}}$ (original: 1) |

**AdamW** (`tab:gdn_formulation`) [p:609-623]; $W_\alpha,W_\beta$ are in the hidden column:

| | input weights & all biases | output weights | hidden weights | $a_{\log},b$ |
|---|---|---|---|---|
| initial variance | $1/n_{\ell-1}$ | $1$ | $1/n_{\ell-1}$ | $1$ |
| multiplier | $1$ | $1/n_{\ell-1}$ | $1$ | $1$ |
| LR | $1$ | $1$ | $1/n_{\ell-1}$ | $1$ |

Forward modification: multiply $o_t$ by $\sqrt d$ before RMSNorm, or replace q's L2 normalisation by RMSNorm
[p:159-164].

Not specified: Adam $\epsilon$ scaling; weight-decay scaling; depth, batch, duration, head-count, sequence-length
rules (only the $1/L_{\rm eff}$ remark [p:254]); short-convolution kernels and RMSNorm gains (no column named for
them); which column the tied embedding takes [p:473]; value width distinct from key width.

## 5. Theorems, lemmas, propositions, corollaries

No theorems. The derived statements, all order estimates:

- Forward: $\tilde q,\tilde k,v=\Theta(1)$; $q,k=\Theta(1/\sqrt d)$ [p:136-141].
- State: the write $\beta_tv_tk_t^\top$ has $\Theta(1/\sqrt d)$ entries [p:144-147]; so does $S_t$ (geometric sum)
  [p:148]; appendix recursion $V_t=\gamma V_{t-1}+\Theta(1/d)$,
  $\gamma=\mathbb E[\alpha_t^2(1-(2\beta_t-\beta_t^2)/d)]$, $V_\infty=\Theta(1/d)$ [p:556-605].
- Readout: $o_t=\Theta(1/\sqrt d)$ [p:151-158].
- Gates: $|\partial\alpha_t/\partial z_{\alpha,t}|<1$, with a proof [p:209-213];
  $\partial\beta_t/\partial z_{\beta,t}=\beta_t(1-\beta_t)=\Theta(1)$ [p:215].
- SGD LRs: $\eta_v=\eta_k=\eta_q=\Theta(1)$ [p:293-295, p:344-358]; $\eta_\alpha=\eta_\beta=\Theta(1/\sqrt d)$
  [p:401-403, p:434-437]; scalars $\Theta(\sqrt d)$ [p:440-444].
- Adam LRs: projections $1/d$ [p:639-661]; $W_\alpha,W_\beta$ $1/d$ [p:663-686]; scalars $1$ [p:688-704].

## 6. Derivation logic / heuristics

- SGD: size the gradient, then require $\Delta$preactivation $=\Theta(1)$ with the $d$ terms of $\Delta W\,x$ adding
  coherently [p:283-292].
  - $\partial\mathcal L/\partial v_t=\beta_tg_t\langle q_t,k_t\rangle=\Theta(1/d)$ [p:268-281].
  - $\partial\mathcal L/\partial k_t$: write term $\beta_tq_t\langle g_t,v_t\rangle=\Theta(1/\sqrt d)$ per entry; erase
    terms $\Theta(1/d)$ [p:299-336]; the L2 Jacobian gives $\partial\mathcal L/\partial\tilde k_t=\Theta(1/d)$
    [p:338-343].
  - $\partial\mathcal L/\partial q_t=S_t^\top g_t=\Theta(1/\sqrt d)$, then $\partial\mathcal L/\partial\tilde q_t=\Theta(1/d)$
    [p:349-353].
  - $\partial\mathcal L/\partial\alpha_t=g_t^\top S_{t-1}q_t-\beta_t(g_t^\top S_{t-1}k_t)\langle k_t,q_t\rangle
    =\Theta(1/\sqrt d)$, so $\Delta z_\alpha=\eta_\alpha\Theta(d^{-1/2})\Theta(d)$ [p:364-400].
  - $\partial\mathcal L/\partial\beta_t=(\langle g_t,v_t\rangle-\alpha_t\langle g_t,S_{t-1}k_t\rangle)
    \langle q_t,k_t\rangle=\Theta(1/\sqrt d)$ [p:406-418].
  - $\partial\alpha_t/\partial a_{\log}=\alpha_tg_t=\Theta(1)$ [p:441-444].
- Adam: $\Delta\theta\approx-\eta\,{\rm sign}(g)$ (gradients taken to dominate $\epsilon$) [p:629-637], so
  $\Delta z=\eta\,\Theta(d)$ for any weight of fan-in $d$, and $\eta$ for an additive scalar.

## 7. Empirical claims

- Setup [p:471-481]: 8 layers, 6 heads; head dim $d/8$ (q, k) and $d/4$ (v); q, k conv kernel 4; MLP $4d$; tied
  embeddings; base $d_0=256$ (std 0.02); $a_{\log}\sim U(0,16)$,
  $b=b_0+\ln(1-e^{-b_0})$, $b_0=10^{2\epsilon_b-3}$, $\epsilon_b\sim U(0,1)$ [p:209, p:475]; FineWeb-Edu, 20k steps,
  batch 480 x 1024, clip 1.0, cosine with 2000 warmup, one seed. AdamW wd 0.1, $\beta=(0.9,0.95)$, grid 1e-3 to 2e-2;
  SGD with Nesterov momentum 0.98 (plain SGD unstable), grid 0.1 to 1; 5-7 LRs per width.
- Widths: AdamW "$\{256,512,1024,1536\}$", SGD $\{256,512,768,1024\}$ [p:471].
- Claims (figures `fig:gdn`, `fig:gdn_sp`): AdamW optimal LR the same across widths under μP, shifting under SP; SGD
  transfers "perfectly" under the paper's table, not under SP or original μP [p:486]. No numbers in the text; the
  diagnostics quote optima $8\times10^{-3}$ (AdamW) [p:936] and 0.4 (SGD) [p:755].
- Diagnostics (figures): $\tilde q,\tilde k$ RMS and $\partial\mathcal L/\partial h,\tilde q,\tilde k$ times $d$ roughly
  width-independent [p:758-791]; $\beta_t$ centred near 0.5, $z_\alpha,z_\beta$ RMS $\Theta(1)$ [p:900];
  $\cos(q_t,k_t)\approx0$ at layer 4 [p:934, p:1068]. $d=768$ unstable in all configurations for some probes
  [p:758, p:900].

## 8. Reference code pointers

https://github.com/lauyikfung/gated_delta_net_mup [p:534]; Trainium port
https://github.com/lauyikfung/Amazon_Trainium_Optimizer/tree/main/gdn_mup_code [p:537]. nanoGPT re-implementation
[p:473]. Not checked by us.

## 9. Notes (ours, not the paper's)

### 9a. Errors and inconsistencies in the paper

1. **VERIFIED, the $\sqrt d$ multiplier before RMSNorm changes no parameter gradient.** [p:159] says the implicit
   rescaling "would disrupt the gradient scaling required by μP". With $\epsilon=0$,
   ${\rm RMSNorm}(\sqrt d\,o)={\rm RMSNorm}(o)$, so the loss as a function of every parameter is the same, and
   $g_t=\partial\mathcal L/\partial o_t=\Theta(1/\sqrt d)$ with or without it. The multiplier matters only through the
   norm's $\epsilon$; no LR in the tables depends on it.
2. **VERIFIED, contraction factor.** [p:148] bounds the contraction of $S\mapsto S\alpha(I-\beta kk^\top)$ by
   $\alpha(1-\beta\|k\|^2)$. With $\|k\|=1$ and $d\ge2$, $I-\beta kk^\top$ has singular value 1 on $k^\perp$, so the
   factor is exactly $\alpha$, larger than the stated bound. The conclusion used ($<1$) still holds, through
   $\alpha$ alone.
3. **VERIFIED, $\tilde q,\tilde k$ size.** [p:758] and [p:970] say Section 4 showed $\tilde q_t,\tilde k_t$ have
   $\Theta(1/\sqrt d)$ coordinates; Section 4 derives $\Theta(1)$ for them and $\Theta(1/\sqrt d)$ for the
   normalised $q_t,k_t$ [p:136-141].
4. **VERIFIED, gradient orders.** The Adam derivation says "the gradients in our model are order $\Theta(1/\sqrt d)$"
   [p:632]; the projection-weight gradients derived under the same forward pass are $\Theta(1/d)$ [p:285, p:341, p:353].
   The sign-descent LRs do not use the order while $\epsilon$ is negligible, but with the unscaled fixed $\epsilon$
   of [p:632] that holds only for practically sized $d$, not as $d\to\infty$.
5. **VERIFIED, missing BPTT analysis.** [p:254] postpones "the detailed derivations of the BPTT term" to the appendix;
   the appendix section that announces it [p:553-555] derives only the forward state variance [p:556-605]. The tail's order and the
   $1/L_{\rm eff}$ rescaling are asserted [p:250-254].
6. **VERIFIED, shifted loss.** The text defines it relative to the best run at the same width [p:484], the SGD
   figure's caption relative to the best at $d=1024$ [p:525].
7. **SUSPECTED, $a_{\log}$ init.** [p:209] attributes $a_{\log}\sim U(0,16)$ to Yang et al. Then $e^{a_{\log}}$ reaches
   $9\times10^6$, so most heads have $\alpha_t\approx0$, against [p:148]'s "bounded away from 0"; likely
   $a_{\log}=\log A$ with $A$ uniform up to 16 (9b item 6). Width-independent either way.
8. **SUSPECTED, initialization-only estimates.** $\eta_v,\eta_k,\eta_q,\eta_\alpha,\eta_\beta$ rest on $q,k,g,v,S$
   being independent. No argument covers later steps, where updates of order one in the gates and keys can align them
   and change these sums' orders. [p:934] reports $\cos(q,k)\approx0$, one of the pairs.
9. **VERIFIED, $a_{\log}$ is not additive.** [p:441] and [p:689] call $a_{\log}$ an additive scalar of the gating
   pre-activation; it multiplies the softplus as $e^{a_{\log}}$ [p:171], as [p:443] says. The $d$-orders are unaffected
   ($\partial g_t/\partial a_{\log}=g_t=\Theta(1)$).

### 9b. Our files against this paper

Records `GDN_FEATURE_ADAM` and `GDN_FEATURE_SGD` in `tests/references.py`, checked by
`test_fixed_heads_gdn_against_the_feature_learning_tables` (`tests/test_delta_mixers.py`: fixed heads, `bounded_decay`
for the gate).

1. **AdamW LRs AGREE** ($q,k,v$, gates, scalars); **SGD $q,k,v$ LR 1 AGREES**.
2. **$W_\alpha,W_\beta$ init (paper $n^{-1/2}$ std, variance $1/n$; engine $n^{-1}$) and SGD gate LRs (paper $W_\alpha,W_\beta$ $n^{-1/2}$, $a_{\log},b$ $n^{1/2}$; engine $n^{-1}$, 1) DISAGREE: differing assumption.** The paper sizes $\partial\mathcal L/\partial\alpha$ by a CLT sum at init [p:376], the engine by the aligned trained gradient (`tensor_engine/primitives/delta_rule.py:83-88`). An independent derivation ($g\perp o$ identity through the $\epsilon$-free RMSNorm) and a measurement (uncommitted probe) give $d^{-1/2}$ at init and $\Theta(1)$ after a few steps: they side with the engine.
3. **Engine looseness (not soundness), SUSPECTED (no reproducer committed)**: without SiLU, the `SGD_PEAK` onset-box corner (norm gain at init order × scan sums at trained order) is jointly unattainable through the scale-invariant norm, giving rates $\sqrt d$ below maximal (q/k/v $n^{-1/2}$ etc.). The paper drops SiLU [p:133].
4. **Exact gate gap**: the paper's softplus-exp decay gate leaves `unresolved` (`tensor_engine/defn/scan.py:366-368`: no contraction gap).
5. **Memory.** $L_{\rm eff}=O(1)$ [p:252] is the engine's fixed-memory case; its $1/L_{\rm eff}$ rescaling for long context [p:254] is not expressible for an erasing scan (`delta_rule.py:76-81`).
6. **Decay init.** `tests/test_frontend.py:5089-5096` records GDN's per-head $A_{\log}$ as $\log U(1,16)$; the paper says $U(0,16)$ for $a_{\log}$ itself [p:209] (9a.7).
7. **$\epsilon$, weight decay.** The paper states no scaling, so nothing to compare.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`gdn_feature/paper.tex` (SGD table, then AdamW table):

```tex
Multiplier & $1$ & $\frac{1}{n_{\ell-1}}$ & $1$ & $1$ & $1$ \\[6pt] % [p:461]
SGD LR & $n_{\ell}$ & $n_{\ell-1}$ & $1$ & $\frac{1}{\sqrt{n_{\ell-1}}}$ {\color{gray}(1)} & $\sqrt{n_{\ell-1}}$ {\color{gray}(1)} \\ % [p:462]
Initial variance & $\frac{1}{n_{\ell-1}}$ & $1$ & $\frac{1}{n_{\ell-1}}$ & $1$ \\ % [p:618]
Multiplier & $1$ & $\frac{1}{n_{\ell-1}}$ & $1$ & $1$ \\ % [p:619]
Learning rate & $1$ & $1$ & $\frac{1}{n_{\ell-1}}$ & $1$ \\ % [p:620]
```
