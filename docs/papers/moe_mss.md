# How to Scale Mixture-of-Experts: From $\mu$P to the Maximally Scale-Stable Parameterization
arXiv 2605.14200v1 · Leena Chennuru Vankadara, Moritz Haas, Luke Hayward, Sebastian Bordt, Alessandro Breccia · source: `references/papers/moe_mss/arxiv_v1.tex`
(main file; `00README.json` lists `arxiv_v1.tex` as the only `toplevel` source. Included content, all via `\input`: `neurips_appendix.tex` (arxiv_v1.tex:1095), which `\input`s `neurips-appendices/intuitive-scaling-explanation-restructured.tex` (neurips_appendix.tex:477), `neurips-appendices/heuristic_scaling_derivation.tex` (:509), `DMFT/regime-i-mssp-softmax.tex` (:513), `DMFT/regime-ii-mssp-topk.tex` (:519), `DMFT/regime-ii-mup-topk.tex` (:522), `DMFT/regime-iii-mssp-topk.tex` (:527), `DMFT/regime-iii-mup-topk.tex` (:530). Those sub-files start with their own `\documentclass`; arxiv_v1.tex loads `standalone` (:72), which makes `\input` take only the body. Not included: the `\iffalse ... \fi` blocks neurips_appendix.tex:93-159 (a roadmap table) and :1233-1626 (old SGD/Adam coordinate-check text); `tikz_files/` and `plots/` are figures only. A `tab:regime_summary` is referenced in the dead block but does not exist in the compiled text.)

All anchors below are `[tex: <file>:<line>]` relative to `references/papers/moe_mss/`. Files are abbreviated: `main` = arxiv_v1.tex, `app` = neurips_appendix.tex, `intu` = neurips-appendices/intuitive-scaling-explanation-restructured.tex, `heur` = neurips-appendices/heuristic_scaling_derivation.tex, `D-I` = DMFT/regime-i-mssp-softmax.tex, `D-II` = DMFT/regime-ii-mssp-topk.tex, `D-IIμ` = DMFT/regime-ii-mup-topk.tex, `D-III` = DMFT/regime-iii-mssp-topk.tex, `D-IIIμ` = DMFT/regime-iii-mup-topk.tex.

## 1. Scope and setting

- **Architecture.** A Mixture-of-Experts block (sigmoid or softmax gate, top-$K$ of $M$ experts, each expert a 2-layer MLP) inside a residual stream; the scaling prescriptions are stated to be local to the MoE block and to apply unchanged inside Transformers (attention, residuals, norms, non-MoE parts in $\mu$P/mean-field) [main:586-592]. Theory is written for a single block with no residual, input layer, router, 2-layer experts and a scalar readout ("minimal MoE", [app:67-86], [heur:59-75]); multi-block stacking is argued for MSSP-Regime II only [intu:461-538].
- **Optimizers.** SGD and Adam(W); the update is coordinatewise $W_t=W_{t-1}-\eta_t\Psi_t(g_0,\dots,g_t)$ [main:594]. SGD scaling is "formally justified" by DMFT; Adam scaling is "heuristically derived", guided by the DMFT [main:826-828], [intu:66]. Hard theory is physical-rigor DMFT; the paper says rigorous proofs remain open [main:1079-1080].
- **Scaling axes.** Embedding width $N$, expert width $N_e$, number of experts $M$, active experts $K$ ($1\le K\le M$), depth $L$ [main:597]. Three co-scaling regimes: (I) $M,K=\Theta(1)$, $N\asymp N_e\to\infty$; (II) $N_e=\Theta(1)$, $N\asymp M\asymp K\to\infty$ ("bottleneck"/fine-grained); (III) $N\asymp N_e\asymp M\asymp K\to\infty$ [main:515, 597]. Depth: handled by citing $L^{-1}$ residual scaling of Dey et al. and Bordelon et al. [main:1001-1006]. Batch size, training duration, sparsity $M/K\to\infty$ are not treated (the last is listed as future work [main:1080]). Weight decay and Adam $\beta$ are only "scale-independent" statements (Table caption, [main:617]).
- **Main claims.** (i) Unique $bcd\alpha$-parameterization satisfying the maximal-update ($\mu$) desiderata per regime and optimizer ("Result 1"). (ii) It does not reliably give LR transfer or monotone improvement in Regimes II and III. (iii) Refined desiderata "maximal scale stability" give MSSP: zero router init (Regime I), expert-output init variance $1/N_e\to M/N_e$ (Regime II), expert weights shared at init (Regime III) ("Result 2"). (iv) DMFT limits for each regime under both $\mu$P and MSSP.
- **Proved vs empirical.** No theorem is proved rigorously. Signal-propagation exponent derivations (heuristic, CLT/LLN/random-matrix) and physical-level DMFT; plus experiments on MLP MoEs (TinyImageNet, SGD/Adam) and GPT MoEs (Dolma3, Adam).

## 2. Notation and definitions

Macros: `\i`$=\text{in}$, `\o`$=\text{out}$ [main:274-275]; `\eps`$=\varepsilon$ [main:345]; `\1`$=\mathbf 1$; `\w{x}` = x in green (marks MSSP-changed or width entries in tables, no math meaning) [main:397]; `\dpt{x}` = x in wine colour (depth-related terms) [main:611]; `\tune{x}` = x in blue (additional tunables, unused in tables) [main:612]; `\sigmoid`$=\sigma_{\text{sig}}$ [main:360]; in `heur`: `\R,\E,\Var,\Cov,\pto`$=\propto$, `\diag,\Id,\wt` [heur:26-33, `\pto` at heur:30].

Symbols:
- $D$ input dim; $N$ embedding/residual width ($d_{\rm in}$ in the table is the input dimension of the embedding); $N_e$ expert hidden width; $M$ number of experts; $K$ number of active experts; $L$ depth; $\kappa=M/N$, $\iota=N_e/N$ (DMFT sections, [D-II:35], [D-III:34]); $\rho$ = top-$K$ density in the DMFT top-$K$ mask (§3, anchored there).
- Block, with residual stream $h^0_t=W^{\rm in}_tx_t$: [main:586-591]
$$h^l_t=h^{l-1}_t+K^{-\alpha_{\rm agg}}\sum_{i\in\text{top-}K}\phi^l_{t,i}\,W^{l,{\rm out},i}_t\,\varphi\big(W^{l,{\rm in},i}_th^{l-1}_t\big),\qquad \phi^l_{t,i}=\sigma\big(\beta (Q^l_th^{l-1}_t)_i\big),$$
  $f_t=(W^{\rm out}_t)^\top h^L_t$, $\varphi$ coordinatewise nonlinearity, $\beta$ inverse temperature, $\sigma\in\{\text{sigmoid},\text{softmax}\}$, $Q$ router.
- **$bcd\alpha$-parametrization** [main:599-605]: exponents $(b_W,c_W,d_W)$ per trainable tensor $W$ and $\alpha_{\rm agg}\in[0,1]$ with $W_0\sim\mathcal N(0,n^{-2b_W})$,
$$W_t=W_{t-1}-\eta\,n^{-c_W}\Psi_t\big(n^{d_W}g_0(W),\dots,n^{d_W}g_t(W)\big),\qquad h^l_t=n^{-\alpha_{\rm agg}}\sum_{i=1}^M\phi^l_{t,i}h^{l,{\rm out}}_{t,i}.$$
  (The table uses weight-multiplier-free form: all weight multipliers $a=0$ [app:403].) The table sets $\alpha_{\rm agg}=1$ for sigmoid routers [main:616].
- **Norms** [main:802]: $\|T\|_{\rm RMS}=(\frac1{|T|}\sum_iT_i^2)^{1/2}$; $\|W\|_{\rm op}=\sup_{x\ne0}\|Wx\|_{\rm RMS}/\|x\|_{\rm RMS}$.
- **Minimal MoE** [app:67-86]: $h^1=W^1x$, $\psi=Qh^1$, $\phi=\sigma(\psi)$, $h^{2,i}=W^{2,i}h^1$, $h^{3,i}=W^{3,i}h^{2,i}$, $h^3=\frac1M\sum_{i=1}^M\phi_ih^{3,i}$, $f=W^4h^3$; shapes $W^1\in\mathbb R^{N\times D}$, $Q\in\mathbb R^{M\times N}$, $W^{2,i}\in\mathbb R^{N_e\times N}$, $W^{3,i}\in\mathbb R^{N\times N_e}$, $W^4\in\mathbb R^{1\times N}$. "The same scaling exponents hold under sigmoid gating with aggregation factor $\alpha_{\rm agg}=1$ and under softmax gating without an explicit aggregation multiplier" [app:83]. Notation map: $h^{3,i}\leftrightarrow h^{l,{\rm out},i}$ (expert output), $W^{2,i}\leftrightarrow W^{l,{\rm in},i}$ (expert layer 1), $W^{3,i}\leftrightarrow W^{l,{\rm out},i}$ (expert layer 2), $W^4$ = readout/unembedding, $W^1$ = embedding.
- **Aggregation decomposition (Agg)** [main:896-902], with $h^{\rm agg}_t=\frac1M\sum_{i=1}^M\phi^l_i\big(\underbrace{W_0^{l,{\rm out},i}h^{l,{\rm in}}_{0,i}}_{\rm init}+\underbrace{\Delta W_t^{l,{\rm out},i}h^{l,{\rm in}}_{t,i}}_{\rm effective}+\underbrace{W_0^{l,{\rm out},i}\Delta h^{l,{\rm in}}_{t,i}}_{\rm propagating}\big)$ and $h^{l+1}_t=h^l_t+h^{\rm agg}_t$. Appendix form [intu:194-202] ($\sum$ without $1/M$): $h^{\rm agg}(t)=A_1+A_2+A_3$ with $A_1$ init, $A_2$ propagating, $A_3$ effective, and the four-term expansion $A_1+A_{2,1}+A'_{2,2}+A_3$, where $A_{2,1}=\frac1M\sum_i\phi_iW_0^{3,i}W_0^{2,i}\Delta h^1$ [heur:878] and $A'_{2,2}=\frac1M\sum_i\phi_{i}W_0^{3,i}\Delta_tW^{2,i}h_0^1$ [intu:311] (the second with $\phi_{i,2}$ in the source).
- **Backward aggregation** (eq:bwd_agg_decomp) [intu:209-218]: $\bar\delta^{1,{\rm exp}}(t)=\underbrace{\sum_i(W^{2,i}(0))^\top g^{2,i}(0)}_{A_4:\ \rm init}+\underbrace{\sum_i(W^{2,i}(0))^\top\Delta g^{2,i}(t)}_{A_5:\ \rm propagating}+\underbrace{\sum_i(\Delta W^{2,i}(t))^\top g^{2,i}(t)}_{A_6:\ \rm effective}$, where $g^{2,i}(t):=\nabla_{h^{2,i}(t)}\mathcal L$ (the $\phi_i(t)$ weights appear in the displayed first line [intu:209] but not in the underbraced line [intu:213-215]).
- **Alignment exponents** (eq:alignment-ratios) [intu:94-102]: $\|\Delta W^\ell_tx^{\ell-1}_t\|_{\rm RMS}=\Theta\big((n^\ell_{\rm in})^{p_\ell}\|\Delta W^\ell_t\|_{\rm RMS}\|x^{\ell-1}_t\|_{\rm RMS}\big)$, $\|W^\ell_0\Delta x^{\ell-1}_t\|_{\rm RMS}=\Theta\big((n^\ell_{\rm in})^{q_\ell}\|W^\ell_0\|_{\rm RMS}\|\Delta x^{\ell-1}_t\|_{\rm RMS}\big)$; $p^\nabla_\ell,q^\nabla_\ell$ analogous for backward.
- **Gradient-scale convention** [heur:113-119]: $\chi_t=\partial L/\partial f_t$; $\Delta_tW^\ell=W^\ell_t-W^\ell_0$; $\Delta_tX=X_t-X_{t-1}$ (the notes in `heur` say "cumulative", e.g. $\Delta_tW^\ell=W^\ell_t-W^\ell_0$ [heur:119, 855]); $X\in\Theta(\alpha)$ means entrywise scale.
- **Feature update decomposition** [heur:128-131]: $\Delta h^\ell=W_0^\ell\Delta h^{\ell-1}$ (propagating) $+\Delta W^\ell h_0^{\ell-1}$ (effective) $+\Delta W^\ell\Delta h^{\ell-1}$ (cross).

### Desiderata (exact)
- **$\mu$-1 Stability and feature learning** [main:809]: for every layer (router and expert sub-layers included), $\|h_t\|_{\rm RMS}=O(1)$ for all $t\ge0$ and $\|\Delta h_{t+1}\|_{\rm RMS}=\Theta(1)$ for some $t\ge0$.
- **$\mu$-2 Maximal effective and propagating updates** [main:813]: for any trainable layer with weights $W_t$, input $x_t$, $h_t:=W_tx_t$: $\Delta h_t=\Delta W_tx_t+W_0\Delta x_t$ (effective + propagating); both are $\Theta(1)$ at some $t\in O(1)$.
- **$\mu$-3 Faithfulness** [main:817]: the input to the update function $\Psi_t$ is $\Theta(1)$ at some $t>0$. For Adam, $\epsilon$ must scale as the layerwise gradient RMS norm; gradient scaling is equivalent to $\epsilon$ scaling, $\Psi(c\,g;\epsilon)=\Psi(g;c^{-1}\epsilon)$ under infinite precision [main:820-821]. For SGD / signSGD faithfulness imposes nothing (gradient rescalings absorb into the LR) [main:821].
- **Maximal Scale Stability** [main:938]: "every primitive interaction obtained by decomposing each weight as $W=W_0+\Delta W$ and propagating this split through the network should have a $\Theta(1)$ impact on the forward and (appropriately normalized) backward dynamics". Instantiated for MoEs [main:941-948]:
  1. *Forward.* $\mu$-1, $\mu$-2, $\mu$-3 hold.
  2. *Backward.* Along any linear map $h^\ell_t=W^\ell_tx^{\ell-1}_t$: $\bar\delta^{\ell-1}_t=(W^\ell_0)^\top\delta^\ell_t+(\Delta W^\ell_t)^\top\delta^\ell_t$, $\bar\delta^\ell_t:=\nabla_{x^\ell_t}\mathcal L$, $\delta^\ell_t:=\nabla_{h^\ell_t}\mathcal L$; both contributions balanced and $\Theta(1)$ under appropriate normalization.
  3. *Forward and backward aggregation.* Each of the init, propagating, effective contributions of (Agg) is $\Theta(1)$; the analogous requirement for the expert-aggregated gradient at the shared input $h^l$ (eq:bwd_agg_decomp).

  A parameterization satisfying these is the **Maximally Scale-Stable Parameterization (MSSP)** [main:950]. For fan-in $\asymp$ fan-out linear layers forward and backward coincide, and MSSP reduces to $\mu$-desiderata for dense MLPs/Transformers [main:950]. In the appendix the backward requirement is stated as *balance* (common scale within each decomposition) instead of "$\Theta(1)$", because the normalization is architecture dependent [intu:219].

## 3. Assumptions

- **Standing assumptions of the signal-propagation derivation** [heur:113-117]: (B1) $\chi_t=\partial L/\partial f_t\in\Theta(1)$ at every step; (B2) nonlinearities preserve leading scaling exponents; for sigmoid gating with $1/M$ aggregation $\phi_{i,t},\dot\phi_{i,t}\in\Theta(1)$. Only leading-order coordinate-scale exponents are tracked, $\Theta(1)$ prefactors ignored [heur:111].
- **Tools used without citation** [heur:121-126]: CLT for approximately independent sums; LLN for empirical averages; operator norm of iid sub-Gaussian $W\in\mathbb R^{n\times m}$, $\|W\|_{op}=\sigma(\sqrt n+\sqrt m)(1+o(1))$ w.h.p.
- **Number of steps needed** [heur:88]: after one SGD step "the full set of post-update correlations is already present", so the first two forward/backward passes suffice; with $W_0^{\rm out}=0$ only the readout moves at $t=1$ and a third pass at $t=2$ is needed.
- **Asymptotic notation** is along a trajectory $\mathcal S(n)=(N,N_e,M,K)(n)$, $n\to\infty$; all other quantities fixed $\Theta(1)$ [main:597].
- **Distributional**: Gaussian initializations, independent across experts except under shared init; $c_i\in\Theta(1)$ approximately independent of the weights (Lemmas in §5).
- **Time/alignment**: backward propagating contributions cross-expert behave as CLT unless a coherent direction exists; coherent direction from rank-1 gradients (effective) or from full-rank Gram (Regime III) [main:903-930]. SGD updates are rank-1, giving the prefactor $n$ (fan-in) rather than $\sqrt n$ [intu:178-182]; for Adam entrywise normalization sets $\Delta W$ entries to $\Theta(\eta_{\rm Adam})$ regardless of the gradient scale, so alignment alone fixes $\eta_{\rm Adam}=1/n$ (fan-in diverging) or $1$ (fan-in fixed) [intu:184].
- **Regime I DMFT**: router stochastic field vanishes, so without symmetry breaking (top-$K$, routing noise, random router biases) the router stays uniform and experts stay identical throughout training [main:1016].
- **Top-K in the DMFT** is represented by a mask $m_\mu(t)=\mathbf 1(\psi_\mu(t)-\tau_\mu(t))$ with $\tau$ chosen so that the density is $\rho=\langle m_\mu(t)\rangle$ [D-IIμ:137-138, D-III:1800, D-IIIμ:165] (the experimental top-$K$ uses $K=M/2$, [app:638]).
- **Loss/optimizer in the DMFT**: gradient flow, loss $\frac1P\sum_\mu\ell(f_\mu,y_\mu)$ (MSE example $\Delta_\nu=2(y_\nu-f_\nu)$) [D-I:134-160, D-II:171-185].

## 4. Rules / parameterization tables

### 4.1 Table 1 (main text): "MoE SGD and AdamW hyperparameter scaling" [main:614-793, `tab:moe_mixtral_summary_template_main`]

Caption conditions [main:616-618]: three regime columns; expert aggregation factor $\alpha^{\rm agg}=1$ for sigmoid routers; entries where $\mu$P and MSSP differ are written $\mu$P | **MSSP**; all other weight matrices scale as in $\mu$P; in AdamW (Loshchilov-Hutter) weight decay stays fixed across scales; in the PyTorch implementation the weight-decay multiplier should always be the inverse of the LR multiplier so that $\eta\cdot{\rm wd}$ stays scale-independent; Adam's $\beta_1,\beta_2$ scale-independent; `tied`: "In Regime III, expert weights should be shared at initialization." Column headers: Regime I $N,N_e\to\infty$, $M,K$ fixed; Regime II $N,M,K\to\infty$, $N_e$ fixed; Regime III $N,M,K,N_e\to\infty$ [main:636-638]. Entries are scaling factors (init std, LR, $\epsilon$) in the weight-multiplier-free form; $d_{\rm in}$ is the embedding input dimension.

| Parameter | Regime I | Regime II | Regime III | tex |
|---|---|---|---|---|
| Emb. Init. Std. | $d_{\rm in}^{-1/2}$ | $d_{\rm in}^{-1/2}$ | $d_{\rm in}^{-1/2}$ | main:641 |
| Emb. SGD LR | $N$ | $N$ | $N$ | main:644 |
| Emb. Adam LR | $d_{\rm in}^{-1}$ | $d_{\rm in}^{-1}$ | $d_{\rm in}^{-1}$ | main:647 |
| Emb. Adam $\epsilon$ | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | main:650 |
| Pre-LN Init. Std. | $1$ | $1$ | $1$ | main:655 |
| Pre-LN SGD LR | $N$ | $N$ | $N$ | main:658 |
| Pre-LN Adam LR | $1$ | $1$ | $1$ | main:661 |
| Pre-LN Adam $\epsilon$ | $N^{-1}L^{-1}$ | $N^{-1}L^{-1}$ | $N^{-1}L^{-1}$ | main:664 |
| Hidden Init. Std. | $N^{-1/2}$ | $N^{-1/2}$ | $N^{-1/2}$ | main:669 |
| Hidden SGD LR | $1$ | $1$ | $1$ | main:672 |
| Hidden Adam LR | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | main:675 |
| Hidden Bias SGD LR | $1$ | $1$ | $1$ | main:678 |
| Hidden Bias Adam LR | $1$ | $1$ | $1$ | main:681 |
| Hidden Adam $\epsilon$ | $N^{-1}L^{-1}$ | $N^{-1}L^{-1}$ | $N^{-1}L^{-1}$ | main:684 |
| *MoE routing & experts* | | | | main:689 |
| Router (gating) Init. Std. | $N^{-1}$ \| **$0$** | $N^{-1/2}$ | $N^{-1/2}$ | main:692 |
| Router (gating) SGD LR | $N^{-1}$ | $MN^{-1}$ | $1$ | main:695 |
| Router (gating) Adam LR | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | main:698 |
| Router Adam $\epsilon$ | $L^{-1}$ | $M^{-1}L^{-1}$ | $M^{-1}L^{-1}$ | main:701 |
| Expert Layer 1 Init. Std. | $N^{-1/2}$ | $N^{-1/2}$ | $N^{-1/2}$ \| **$(N^{-1/2})^{\texttt{tied}}$** | main:706 |
| Expert Layer 1 SGD LR | $1$ | $MN^{-1}$ | $M$ | main:709 |
| Expert Layer 1 Adam LR | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | main:712 |
| Expert Layer 1 Adam $\epsilon$ | $N^{-1}L^{-1}$ | $M^{-1}L^{-1}$ | $N^{-1}M^{-1}L^{-1}$ | main:715 |
| Expert Layer 2 Init. Std. | $N_e^{-1/2}$ | $N_e^{-1/2}$ \| **$M^{1/2}N_e^{-1/2}$** | $N_e^{-1/2}$ \| **$(N_e^{-1/2})^{\texttt{tied}}$** | main:720 |
| Expert Layer 2 SGD LR | $1$ | $MN$ | $M$ | main:723 |
| Expert Layer 2 Adam LR | $N_e^{-1}$ | $N_e^{-1}$ | $N_e^{-1}$ | main:726 |
| Expert Layer 2 Adam $\epsilon$ | $N^{-1}L^{-1}$ | $N^{-1}M^{-1}L^{-1}$ | $N^{-1}M^{-1}L^{-1}$ | main:729 |
| Aggregation multiplier | $K^{-1}$ | $K^{-1}$ | $K^{-1}$ | main:734 |
| Aux load-balancing loss multiplier | $1$ | $1$ | $1$ | main:740 |
| Router z-loss multiplier | $1$ | $1$ | $1$ | main:743 |
| MHA Residual | $X^l+L^{-1}\cdot{\rm MHA}({\rm LN}(X^l))$ | same | same | main:748 |
| MoE FFN Residual | $X^l+L^{-1}\cdot{\rm MoE}({\rm LN}(X^l))$ | same | same | main:753 |
| Final-LN Init. Std. | - | - | - | main:760 |
| Final-LN SGD LR | $N$ | $N$ | $N$ | main:763 |
| Final-LN Adam LR | $1$ | $1$ | $1$ | main:766 |
| Final-LN Adam $\epsilon$ | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | main:769 |
| Unemb. Init. Std. | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | main:775 |
| Unemb. SGD LR | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | main:778 |
| Unemb. Adam LR | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | main:781 |
| Unemb. AdamW $\epsilon$ | $1$ | $1$ | $1$ | main:784 |
| Unemb. Fwd. | $1$ | $1$ | $1$ | main:787 |

Every cell in the table is in the "μP" column unless marked **MSSP** (bold); the only $\mu$P | MSSP differences are: router init (Regime I), expert layer 2 init (Regime II), expert layer 1 and 2 init `tied` (Regime III). The per-regime text says the table gives the unique $\mu$ parameterization (Result 1) and that the same table satisfies the MSSP desiderata (Result 2) [main:830-837, 965-968].

### 4.2 Appendix Table "Complete MSSP for Mixtral-style MoEs" (AdamW only) [app:173-327, `tab:moe_mixtral_summary_template`]

Caption [app:178-181]: three regime columns; width ($\w{}$, green) and depth ($\dpt{}$, wine) control terms highlighted; in Regime II $N,M,K$ scale proportionally and "could be replaced by the width multiplier $m_N=N/N_0$ in relation to some base width $N_0$"; AdamW weight decay fixed across scales / PyTorch wd multiplier = inverse of LR multiplier; recommended minimal multiplier tuning: a global initialization multiplier and LR multipliers per layer type (embedding, readout, gain, router, expert in, expert out, other). Footnote $\ast$: "Router zero initialization requires initial randomness in the routing mechanism." `tied`: expert weights shared at init in Regime III. Rows (all Adam; SGD rows and the Pre-LN/Final-LN/Embedding SGD LR rows are absent):

| Parameter | Regime I | Regime II | Regime III | tex |
|---|---|---|---|---|
| Emb. Init. Std. | $d_{\rm in}^{-1/2}$ | $d_{\rm in}^{-1/2}$ | $d_{\rm in}^{-1/2}$ | app:204 |
| Emb. Adam LR | $d_{\rm in}^{-1}$ | $d_{\rm in}^{-1}$ | $d_{\rm in}^{-1}$ | app:207 |
| Emb. Adam $\epsilon$ | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | app:210 |
| Pre-LN Init. Std. / Adam LR | $1$ / $1$ | $1$ / $1$ | $1$ / $1$ | app:215, 218 |
| Pre-LN Adam $\epsilon$ | $N^{-1}L^{-1}$ | $N^{-1}L^{-1}$ | $N^{-1}L^{-1}$ | app:221 |
| Hidden Init. Std. | $N^{-1/2}$ | $N^{-1/2}$ | $N^{-1/2}$ | app:226 |
| Hidden Adam LR | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | app:229 |
| Hidden Bias Adam LR | $1$ | $1$ | $1$ | app:232 |
| Hidden Adam $\epsilon$ | $N^{-1}L^{-1}$ | $N^{-1}L^{-1}$ | $N^{-1}L^{-1}$ | app:235 |
| Router Init. Std. | $0^\ast$ | $N^{-1/2}$ | $N^{-1/2}$ | app:243 |
| Router Adam LR | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | app:246 |
| Router Adam $\epsilon$ | $L^{-1}$ | $M^{-1}L^{-1}$ | $M^{-1}L^{-1}$ | app:249 |
| Expert Layer 1 Init. Std. | $N^{-1/2}$ | $N^{-1/2}$ | $(N^{-1/2})^{\texttt{tied}}$ | app:254 |
| Expert Layer 1 Adam LR | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | app:257 |
| Expert Layer 1 Adam $\epsilon$ | $N^{-1}L^{-1}$ | $M^{-1}L^{-1}$ | $N^{-1}M^{-1}L^{-1}$ | app:260 |
| Expert Layer 2 Init. Std. | $N_e^{-1/2}$ | $M^{1/2}N_e^{-1/2}$ | $(N_e^{-1/2})^{\texttt{tied}}$ | app:265 |
| Expert Layer 2 Adam LR | $N_e^{-1}$ | $N_e^{-1}$ | $N_e^{-1}$ | app:268 |
| Expert Layer 2 Adam $\epsilon$ | $N^{-1}L^{-1}$ | $N^{-1}M^{-1}L^{-1}$ | $N^{-1}M^{-1}L^{-1}$ | app:271 |
| Aggregation multiplier | $K^{-1}$ | $K^{-1}$ | $K^{-1}$ | app:276 |
| Aux load-balancing / router z-loss multiplier | $1$ / $1$ | $1$ / $1$ | $1$ / $1$ | app:282, 285 |
| MHA / MoE FFN residual | $X^l+L^{-1}\cdot\{\rm MHA,MoE\}({\rm LN}(X^l))$ | same | same | app:290, 295 |
| Final-LN Init. Std. | - | - | - | app:302 |
| Final-LN Adam LR / $\epsilon$ | $1$ / $N^{-1}$ | $1$ / $N^{-1}$ | $1$ / $N^{-1}$ | app:305, 308 |
| Unemb. Init. Std. | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | app:314 |
| Unemb. Adam LR | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | app:317 |
| Unemb. AdamW $\epsilon$ / Fwd. | $1$ / $1$ | $1$ / $1$ | $1$ / $1$ | app:320, 323 |

This table lists only the MSSP column (no $\mu$P | MSSP pairs). It agrees cell-by-cell with the MSSP reading of Table 1 for the Adam rows.

### 4.2b Dense background tables (appendix) 

**`tab:mup_heuristic`** [app:430-444] ($\mu$P-heuristic $(b,c_{\rm SGD},c_{\rm Adam},d_{\rm Adam})$ by layer type). Caption [app:433]: both SGD and Adam share init $\mathcal N(0,N^{-b})$; SGD LR $\eta_N=N^{-c_{\rm SGD}}$; Adam LR $\eta_N=N^{-c_{\rm Adam}}$ and gradient scaling $N^{-d_{\rm Adam}}\cdot\nabla_W\mathcal L$ (see 9a-2: the caption's $N^{-b}$ must be a std for $b=\tfrac12$ to be the usual hidden init).

| Layer type | $b$ | $c_{\rm SGD}$ | $c_{\rm Adam}$ | $d_{\rm Adam}$ |
|---|---|---|---|---|
| Input-like | 0 | -1 | 0 | 1 |
| Matrix-like | 0.5 | 0 | 1 | 1 |
| Output-like | 1 | 1 | 1 | 0 |

Classification [app:452]: fixed$\to n$ input-like, $n\to n$ matrix-like, $n\to$fixed output-like.

**`tab:abc`** [app:405-428] (dense MLPs, SGD; $\alpha_l$ multiplier, $\sigma_l$ init std, $\eta_l$ LR; "$\propto$" entries; multiplier version | multiplier-free version; columns input-like, hidden-like, output-like):

| | | multiplier: in / hid / out | multiplier-free: in / hid / out |
|---|---|---|---|
| SP | $\alpha_l$ | - / - / - | $1$ / $1$ / $1$ |
| SP | $\sigma_l$ | - / - / - | $1$ / $N^{-1/2}$ / $N^{-1/2}$ |
| SP | $\eta_l$ | - / - / - | $N^{-c}$ / $N^{-c}$ / $N^{-c}$ |
| NTP | $\alpha_l$ | $1$ / $N^{-1/2}$ / $N^{-1/2}$ | $1$ / $1$ / $1$ |
| NTP | $\sigma_l$ | $1$ / $1$ / $1$ | $1$ / $N^{-1/2}$ / $N^{-1/2}$ |
| NTP | $\eta_l$ | $1$ / $1$ / $1$ | $1$ / $N^{-1}$ / $N^{-1}$ |
| $\mu$P | $\alpha_l$ | $N^{1/2}$ / $1$ / $N^{-1/2}$ | $1$ / $1$ / $1$ |
| $\mu$P | $\sigma_l$ | $N^{-1/2}$ / $N^{-1/2}$ / $N^{-1/2}$ | $1$ / $N^{-1/2}$ / $N^{-1}$ |
| $\mu$P | $\eta_l$ | $1$ / $1$ / $1$ | $n$ / $1$ / $N^{-1}$ |

(SP multiplier-version cells are empty in the source; the SP hidden-like multiplier cell is a merged "-". The source writes lowercase $n$ in the $\mu$P input-like multiplier-free LR.) Dense Adam statement [app:445]: Adam needs the same init as SGD; in multiplier-free form $\eta(W)=1/\texttt{fan-in}(W)$ for any linear $W$; for faithfulness $\epsilon(W)$ scales as the gradient RMS norm of $W$: $\Theta(1)$ for the readout and $\Theta(N^{-1})$ otherwise.

### 4.3 Per-layer parameterizations in the derivation (minimal MoE, all layers) [heur]

**$\mu$P baseline, Regime II** (Def. `def:mup_baseline_regime_ii`) [heur:212-231]: init $W^1_0\sim\mathcal N(0,D^{-1})$, $Q_0\sim\mathcal N(0,N^{-1})$, $W^{2,i}_0\sim\mathcal N(0,N^{-1})$, $W^{3,i}_0\sim\mathcal N(0,N_e^{-1})$, $W^4_0\sim\mathcal N(0,N^{-2})$, all independent; SGD LRs $\eta_1=\eta N$, $\eta_Q=\eta(M/N)$, $\eta_2=(M/N)\eta$, $\eta_3=(MN)\eta$, $\eta_4=\eta N^{-1}$; Adam LRs $\eta_1=\eta$, $\eta_Q=\eta_2=\eta_4=\eta N^{-1}$, $\eta_3=\eta/N_e$; Adam $\epsilon_1=\epsilon N^{-1}$, $\epsilon_Q=\epsilon M^{-1}$, $\epsilon_2=\epsilon M^{-1}$, $\epsilon_3=\epsilon N^{-1}M^{-1}$, $\epsilon_4=\epsilon$.

**SSP (= MSSP), Regime II** (Def. `def:ssp_regime_ii`) [heur:235-254]: identical to the above except $W^{3,i}_0\sim\mathcal N(0,MN_e^{-1})$ (variance $M/N_e$; std $M^{1/2}N_e^{-1/2}$). In the derivation text, additionally "with the user-specified modification $W^4_0=0$" [heur:937]; the Definition itself still writes $W^4_0\sim\mathcal N(0,N^{-2})$ (see 9a-1).

**$\mu$P baseline, Regime III** (Def. `def:mup_baseline_regime_iii`) [heur:1458-1476]: same init variances as Regime II $\mu$P ($W^1_0\sim\mathcal N(0,D^{-1})$, $Q_0\sim\mathcal N(0,N^{-1})$, $W^{2,i}_0\sim\mathcal N(0,N^{-1})$, $W^{3,i}_0\sim\mathcal N(0,N_e^{-1})$, $W^4_0\sim\mathcal N(0,N^{-2})$); SGD LRs $\eta_1=\eta N$, $\eta_Q=\eta$, $\eta_2=\eta_3=\eta M$, $\eta_4=\eta N^{-1}$; Adam LRs $\eta_1=\eta$, $\eta_Q=\eta_2=\eta_3=\eta_4=\eta N^{-1}$; Adam $\epsilon_1=\epsilon N^{-1}$, $\epsilon_Q=\epsilon M^{-1}$, $\epsilon_2=\epsilon_3=\epsilon N^{-1}M^{-1}$, $\epsilon_4=\epsilon$.

**MSSP, Regime III** (Def. `def:ssp_regime_iii`) [heur:1478-1484]: same per-layer init variances and LR scalings as the $\mu$P baseline "with the sole exception that expert weights are shared across experts at initialization": one pair $(W^2_0,W^3_0)$ sampled, $W^{2,i}_0=W^2_0$ and $W^{3,i}_0=W^3_0$ for all $i$. The step-by-step MSSP-III derivation uses "standing assumption $W^4_0=0$" [heur:2105].

**Regime I** has no derivation in the appendix ("omit the analysis for Regime I, which follows the known arguments for standard architectures" [heur:50]); only Table 1 values and the zero-router-init rule exist.

### 4.4 DMFT parameterizations (SGD, softmax routing, weight-multiplier form)

These differ in form from Table 1: all weights $\mathcal N(0,1)$ with explicit $1/\sqrt N$ multipliers and a $1/\gamma$ output.
- **Regime I** [D-I:46-80]: $h^1=W^1x$, $\psi=\frac1NQ\sigma(h^1)$, $\phi=\mathrm{softmax}(\psi)$ (softmax with inverse temperature $\beta$, [D-I:76]), $h^2_i=\frac1{\sqrt N}W^2_i\sigma(h^1)$, deeper expert layers $h^{\ell+1}_i=\frac1{\sqrt N}W^{\ell+1}_i\sigma(h^\ell_i)$ for $\ell\in\{2,\dots,L-1\}$, $h^L=\sum_i\phi^ih^L_i$ (no $1/M$ for softmax), $h^{L+1}=\frac1{\sqrt N}w^{L+1\top}h^L$, $f=h^{L+1}/\gamma$; $\eta=\eta_0\gamma^2$, $\gamma=\gamma_0\sqrt N$, all weights $\mathcal N(0,1)$.
- **Regime II (MSSP)** [D-II:35-84]: $\kappa=M/N=\Theta(1)$, $N_e=\Theta(1)$; $h^1=\frac1{\sqrt D}W^1x$, $\psi=\frac1{\sqrt N}Q\sigma(h^1)$, $h^{2,{\rm in}}_i=\frac1{\sqrt N}W^{2,\rm in}_i\sigma(h^1)$, $h^{2,\rm out}_i=\sqrt{\frac{\kappa N}{N_e}}W^{2,\rm out}_i\sigma(h^{2,\rm in}_i)$, $h^3=\sum_i\phi^ih^{2,\rm out}_i$, $h^4=\frac1{\sqrt N}w^{4\top}h^3$, $f=h^4/\gamma$; $\eta=\eta_0\gamma^2$, $\eta_Q=\eta_0\gamma^2\kappa$, $\gamma=\gamma_0\sqrt N$; weights $\mathcal N(0,1)$. Rescaled routing $\tilde\phi^i_\mu:=\kappa N\phi^i_\mu$.
- **Regime II ($\mu$P)** [D-IIμ]: same structure; only the final equations are given ("analogous derivation ... which we omit").
- **Regime III (MSSP)** [D-III:36-83]: $\kappa=M/N$, $\iota=N_e/N$; $h^{2,\rm out}_i=\frac1{\sqrt N}W^{2,\rm out}_i\sigma(h^{2,\rm in}_i)$ (no extra factor); $\eta=\eta_0\gamma^2$, $\eta_Q=\eta_0\gamma^2\kappa$, $\eta_E=\eta_0\gamma^2N$, $\gamma=\gamma_0\sqrt N$; weights $\mathcal N(0,1)$ and expert matrices *shared at init*: $W^{2,\rm in}_i(0)=W^{2,\rm in}(0)$, $W^{2,\rm out}_i(0)=W^{2,\rm out}(0)$.
- **Regime III ($\mu$P)** [D-IIIμ:1-40]: same structure with $\eta_E=\eta_0\gamma^2N$, $\eta_Q=\eta_0\gamma^2\kappa$ and independent experts.

### 4.5 What the paper does not specify
Base-width reference constants (the paper tunes global init multiplier, global LR and layerwise LR multipliers empirically, §7); batch-size/duration scaling; weight decay beyond "fixed" / "inverse of LR multiplier" [main:617]; Adam $\epsilon$ in Regime I for the derivation (only table values); SGD $\epsilon$ (n/a); the load-balancing or z-loss exponents beyond multiplier $1$; shared (always-on) experts in the DeepSeek sense (the paper's "shared" means shared *initial weights*, §6); the router temperature $\beta$ scaling; QK-norm/attention parameterization beyond "non-MoE components in $\mu$P/mean-field" [main:592].

## 5. Theorems, lemmas, propositions, corollaries

No theorem about the limit is stated with a proof ("Our DMFT derivations are at the level of physical rigor; fully rigorous proofs remain open" [main:1079]).

### 5.1 Results (boxed, informal)
- **Result 1 ($\mu$-parameterization for MoEs)** [main:830-837]. For each scaling regime (I–III) and each optimizer (SGD, Adam), there exists a unique $bcd\alpha$-parameterization under which MoE training dynamics satisfy $\mu$-1 to $\mu$-3. The exponents $(b_W,c_W,d_W,\alpha_{\rm agg})$ are in Table 1. *Proof idea:* solve the $\Theta(1)$ conditions for effective/propagating terms with alignment exponents ($p,q$), then $\epsilon$ by gradient scale; the "unique ... (up to the rescaling invariance of homogeneous optimizers)" qualifier is in [intu:65].
- **Result 2 (MSSP for MoEs)** [main:965-968]. The parameterization in Table 1 satisfies all MSSP desiderata in Regimes I and III. In Regime II it satisfies Desiderata 1–3 "except that the propagating update of $h^{3,i}$ is of order $\Theta(\sqrt M)$; however, its impact on the aggregate dynamics remains $\Theta(1)$."

### 5.2 Mechanisms (proof-like statements, intuitive appendix)
- **Random-matrix preliminary** [intu:123-134]: for $A\in\mathbb R^{n\times n}$ iid $\mathcal N(0,\sigma^2)$ and generic $x$ (possibly dependent on $A$), $\|Ax\|_2\asymp\sigma\sqrt n\|x\|_2$, i.e. $\|Ax\|_{\rm RMS}\asymp\sqrt n\|A\|_{\rm RMS}\|x\|_{\rm RMS}$ ("CLT-like"); LLN-like means prefactor $n$.
- **Remark** [intu:155]: in all regimes propagating updates (forward and backward) of layers with diverging input and output dimensions are CLT-like; in Regime III all layers except input and output layer.
- **Readout / low-dimensional layers** [intu:158-172]: readout $W_0\in\mathbb R^{k\times n}$ with fixed $k$: $\|W_0\Delta x\|_{\rm RMS}\asymp n\|W_0\|_{\rm RMS}\|\Delta x\|_{\rm RMS}$. Regime II first expert layer: CLT survives ($\sqrt n$) because independent experts prevent alignment of a shared $\Delta x$; second expert layer: $\asymp N_e\|W_0\|\|\Delta x\|\asymp\|W_0\|\|\Delta x\|$ ($N_e=\Theta(1)$).
- **Effective updates: rank-1 alignment** [intu:178-182]: $\Delta W=-\eta(\nabla_{x'}L)x^\top$ gives $\|\Delta Wx\|_{\rm RMS}\asymp n\|\Delta W\|_{\rm RMS}\|x\|_{\rm RMS}$ ($n$ = fan-in; backward: fan-out).
- **Expert hidden gradient $\partial f/\partial h^{2,i}$** [intu:230-258]: four-piece $(W_0^{3,i}+\Delta W^{3,i})^\top(W_0^4+\Delta W^4)^\top$. Under $\mu$P: CLT-like term $\sqrt N\cdot N_e^{-1/2}\cdot N^{-1}$ vs rank-1 term $N\cdot N_e^{-1}\cdot N^{-1}$. Regime III ($N_e\asymp N$): both $\Theta(1/N)$, balanced. Regime II: $1/\sqrt N$ vs $1$, imbalanced. MSSP-II boost raises $|W_0^{3,i}|$ from $\Theta(1)$ to $\Theta(\sqrt M)=\Theta(\sqrt N)$ with $|\Delta W^{3,i}|=\Theta(1)$ and $\eta_3=\eta MN$ unchanged, so all pieces sit at $\Theta(1/N)$.
- **Mechanism A (cross-expert CLT, init and propagating-1)** [intu:268-305]: $A=\frac1M\sum_i\phi_iW_0^{3,i}W_0^{2,i}v$, $\|A\|_{\rm RMS}\asymp\sigma_2\sigma_3\sqrt{NN_e/M}\,\|v\|_{\rm RMS}$ in both Regimes II and III; $\mu$P gives $\Theta(1/\sqrt M)$. MSSP fix: Regime III shared init makes summands correlated (CLT becomes LLN); Regime II $\sigma_3:1/\sqrt{N_e}\to\sqrt{M/N_e}$ compensates the $1/\sqrt M$.
- **Mechanism B (Gram on a shared vector, propagating-2 $A'_{2,2}$)** [intu:308-354]: each summand $G_iu$, $G_i=W_0^{3,i}(W_0^{3,i})^\top\approx(N\sigma_3^2)\Pi_i$, $\|\Pi_iu\|^2\asymp\frac{\min(N,N_e)}{N}\|u\|^2$. Regime III: $\Pi_i\approx I$, $G_iu\approx(N_e\sigma_3^2)u$, LLN, $\|A'_{2,2}\|=\Theta(1)$. Regime II: $\|G_iu\|_2\asymp\sigma_3^2\sqrt{NN_e}\|u\|_2$ in independent random $N_e$-dim subspaces, CLT, extra $1/\sqrt M$ suppression. MSSP-II: $\sigma_3^2=M/N_e$ amplifies by $\sqrt M$.
- **Mechanism C (expert sums of effective contributions, $A_3$)** [intu:359-384]: $\Delta_tW^{3,i}h^{2,i}_t=-\frac{\eta_3\chi\phi_{i,t-1}}{M}\langle h^{2,i}_{t-1},h^{2,i}_t\rangle(W^4_{t-1})^\top$; inner product dominated by $\|h^{2,i}_{t-1}\|^2>0$, so cross-expert average is LLN; regime-insensitive; $\Theta(1)$ in Regime II under $\mu$P and MSSP and in Regime III under both.
- **Mechanism D (scalar self-pairing, $A_6$)** [intu:388-415]: $S_i=u^\top G_iu=\|(W_0^{3,i})^\top u\|^2$, $u=(W_0^4)^\top$; $\mathbb E[S_i]=\|u\|^2=\Theta(1/N)$ in both regimes under $\mu$P ($\sigma_3^2=1/N_e$); so $A_6\in\Theta(1/N^2)$ in Regime II, $\Theta(1/N)$ in Regime III. MSSP-II: $\mathbb E[(G_i)_{aa}]=N_e\sigma_3^2=M$, $\mathbb E[S_i]=M\|u\|^2=\Theta(1)$, $A_6$ moves $\Theta(1/N^2)\to\Theta(1/N)$.
- **Summary** [intu:421-428]: Regime II: single change $\sigma_3^2=M/N_e$ fixes Mechanisms A, B, D and the expert-hidden-gradient imbalance. Regime III: single change (shared init) fixes Mechanism A; B, C, D and the hidden gradient already balanced. **The two fixes cannot be interchanged**: the Regime-II fix in Regime III makes the backward gradient at the expert hidden layer $\sqrt N$ above target; sharing experts in Regime II corrects only Mechanism A.
- **Justification of MSSP-II / $h^{3,i}$ non-primitive** [intu:430-459]: $h^{3,i}$ has coordinate scale $\Theta(\sqrt N)$ (initial and propagating parts). Claim: the dynamics never forms $h^{3,i}$ as a primitive; forward $h^3=\frac1M\sum\phi_iW^{3,i}h^{2,i}$, $\partial f/\partial h^{2,i}=\frac{\phi_i}{M}(W^{3,i})^\top(W^4)^\top$, $\partial L/\partial W^{3,i}=\frac{\chi\phi_i}{M}(W^4)^\top(h^{2,i})^\top$, $\partial f/\partial\phi_i=\frac1M(W^4W^{3,i})h^{2,i}$ [intu:437-446]; closed variable set $\mathcal V$ [intu:450]; DMFT order parameters $\bar G_t=\frac1M\sum_i\phi_{i,t}W_t^{3,i}W_t^{2,i}$, $\bar K_t=\frac1M\sum_i\phi_{i,t}^2(W_t^{2,i})^\top W_t^{2,i}$ [intu:456-458]. "MSSP-Regime-II is, up to structurally equivalent reformulations, the unique parameterization" achieving the correct $\Theta(1)$ scale for $h^3$ while confining amplification to a non-primitive quantity [intu:433] (stated, not proved).
- **Proposition (Forward depth composition)** [intu:482-494, `prop:ssp_r2_depth_forward`]: stacked MSSP-II blocks ($K\ge2$, independent weights across blocks, per block $\sigma_Q^2=1/N$, $\sigma_2^2=1/N$, $\sigma_3^2=M/N_e$, $W_0^4=0$, SGD LRs $\eta_Q=\eta_2=\eta M/N$, $\eta_3=\eta MN$, $\eta_4=\eta/N$ [intu:478]): at init, for every block $k$: (i) $h_0^{2,i,(k)}\in\Theta(1)$ entrywise; (ii) $h_0^{3,i,(k)}\in\Theta(\sqrt N)$; (iii) $h_0^{3,(k)}\in\Theta(1)$ via cross-$i$ CLT. *Proof idea:* induction on $k$; variance per entry $\sigma_2^2\|h\|^2=\Theta(1)$, $N_e\sigma_3^2=M$, aggregate variance $\Theta(\sigma_3^2/M)=\Theta(1)$.
- **Proposition (Backward depth composition)** [intu:498-519, `prop:ssp_r2_depth_backward`]: at $t=1$ (only $W^4$ updated, $W_1^4=-\eta_4\chi_0(h_0^{3,(K)})^\top$ with entries $\Theta(1/N)$): $\partial f_1/\partial h_0^{3,(k)}\in\Theta(1/N)$ entrywise for $k\in\{0,\dots,K-1\}$. *Proof idea:* reverse induction; the boost makes $(W_0^{3,i})^\top\partial f/\partial h$ of scale $\Theta(1)$, $(W_0^{2,i})^\top$ on a $\Theta(1)$ vector gives $\Theta(1/\sqrt N)$ per summand, cross-$i$ CLT gives $\Theta(1/\sqrt{MN})=\Theta(1/N)$.
- **Theorem (Depth composability of MSSP-Regime-II)** [intu:521-534, `thm:ssp_r2_depth`]: for every $K\ge1$ and block $k$: (i) every primitive variable at init has the single-block coordinate scale; (ii) every backward gradient at $t=1$ has the single-block scale and so the SGD updates $\Delta W^{2,i,(k)},\Delta W^{3,i,(k)},\Delta Q^{(k)}$ keep their single-block scales; (iii) $h^{3,i,(k)}$ stays non-primitive via $(h^{3,i,(k)})^\top v=(v^\top W^{3,i,(k)})h^{2,i,(k)}$ for $v$ at scale $\Theta(1/N)$ with $v^\top W^{3,i,(k)}\in\mathbb R^{N_e}$ at scale $\Theta(1)$. Hence composes with arbitrary depth without per-block modification. Proofs are sketches at $t\le1$ only. (This is the only depth theory in the paper; the $L^{-1}$ residual scaling itself is cited, not derived [main:1003].)

### 5.3 Lemmas (signal-propagation derivation)
- **Lemma (Gram concentration)** [heur:2059-2069, `lem:ssp_gram`]: $W\in\mathbb R^{m\times n}$ iid centered entries variance $\sigma_W^2$: $\mathbb E[(W^\top W)_{jk}]=m\sigma_W^2\delta_{jk}$, $\mathbb E[(WW^\top)_{ij}]=n\sigma_W^2\delta_{ij}$, off-diagonal fluctuations $\sigma_W^2\sqrt m$ (resp. $\sigma_W^2\sqrt n$). For $v$ independent of $W$ with $\|v\|^2\in\Theta(n)$: $W^\top Wv=m\sigma_W^2v+r$, $r$ at coordinate scale $\Theta(\sigma_W^2\sqrt{mn})$. Proof sketch from variance of the sum of $m$ products. Specializations [heur:2071-2078]: $(W^{2}_0)^\top W^2_0v=(N_e/N)v+r$, $W^2_0(W^2_0)^\top v'=v'+r'$, $(W^3_0)^\top W^3_0u=(N/N_e)u+r''$, $W^3_0(W^3_0)^\top u'=u'+r'''$ (proportional scaling, residual same order as the leading part). Regime-II specialization (rank-deficient Grams) [heur:286-290] and under MSSP [heur:972-977]: $W_0^{3,i}(W_0^{3,i})^\top$ has diagonal mean $M$ and every entry $\Theta(N)$; $(W_0^{3,i})^\top W_0^{3,i}$ has diagonal mean $\Theta(N^2)$.
- **Lemma (Cross-layer product sum across experts)** [heur:1491-1507, `lem:r3_cross_layer`]: $G:=\frac1M\sum_ic_i(W^{2,i})^\top(W^{3,i})^\top$ has zero mean, entries at scale $\Theta(1/\sqrt{NM})$, and $Gv$ has entries at scale $\Theta(\alpha/\sqrt M)=\Theta(\alpha/\sqrt N)$ for $v$ at scale $\Theta(\alpha)$ ($\sigma_2^2=1/N$, $\sigma_3^2=1/N_e$, independent across $i$).
- **Lemma (Gram concentration across experts)** [heur:1509-1527, `lem:r3_gram`]: $\frac1M\sum_ic_iG^{a,i}v=\bar c\,({\rm tr\text{-}dim}\cdot\sigma^2)v+r$, $r$ at scale $\Theta(\sigma^2\sqrt{mn/M}\,\alpha)$; leading constants $N_e/N$ ($W^2$ inner), $N/N_e$ ($W^3$ inner), $1$ (outer, both) are $\Theta(1)$ under proportional scaling.

### 5.4 DMFT statements (physical-level, no theorem numbers)
Each is the final self-consistent system, derived by MSRDJ path integrals, saddle point, Hubbard-Stratonovich and Stein's lemma [main:1014; D-II:1067-1235]. Summarised as statements with anchors (full equation systems are in the cited line ranges; they are not reproduced):
- **Regime I (MSSP, softmax)** [D-I:1502-1579, "Final DMFT"; main:1016]: finite-expert mean-field factorization: residual-stream neurons i.i.d. from a global single-site law, hidden neurons of each expert i.i.d. from an expert-local law, the (finite) expert index and router stay explicit; kernels $\Phi^\ell,G^\ell,A^\ell,B^\ell$; non-Gaussian corrections are $O(\gamma_0\eta_0)$ after rescaling $A,B\to\gamma_0\eta_0A,B$; output obeys $\frac{df_\mu}{dt}=\frac{\eta_0}{P}\sum_\nu[\dots]\Delta_\nu(t)$ (NTK-type sum of $G\Phi$ products); the router preactivation is $\psi^i_\mu(t)=\frac{\gamma_0\eta_0}{P}\int_0^tds\sum_\nu[A^\phi_{\nu\mu}+\Delta_\nu\Phi^1_{\nu\mu}][g^\phi_\nu(s)]_i$, so the router pre-activation vanishes at $t=0$. Statement [main:1016]: "Under soft routing, the stochastic router field vanishes in this limit, inducing deterministic routing"; experts remain identical without symmetry breaking.
- **Regime II (MSSP)** [D-II:1203-1235; main:1018]: finite-expert-width mean-field factorization: global single-site process (residual-stream coordinates and backward signals) and an expert/router single-site process (experts with router variables i.i.d.; hidden layer of a typical expert a finite-dimensional component). Order parameters: global kernels $\Phi^1,\Phi^3,G^1,G^3,A^{1,\phi},\bar A^1,\bar B^{2,\rm in}$ and routed expert-level kernels $\bar\Phi^{2,\rm in},\bar G^{2,\rm in},G^{1,\phi},\mathcal S_\mu(t)=\langle e^{\psi_\mu(t)}\rangle$; $\kappa$ enters the fields' covariances. (The final system includes the top-$K$ mask of §3.)
- **Regime II ($\mu$P)** [D-IIμ:1-155]: same architecture; the differences from MSSP in the final system are, e.g., $h^3_\mu(t)=\frac{\eta_0\gamma_0}{\kappa P}\int_0^t\!ds\sum_\nu\Delta_\nu(s)\bar\Phi^{2,\rm in}_{\mu\nu}(s,t)z^3_\nu(s)$ with no Gaussian initial field $\bar\alpha^3$ (init aggregate vanishes, CLT-suppressed), and $z^{2,\rm in}$ has no Gaussian initial field $\beta^{2,\rm in}$.
- **Regime III (MSSP)** [D-III:1759-1820; main:1021-1044]: *four-level conditional mean-field hierarchy*: $\mathcal X_{\rm glob}\sim P_{\rm glob}(\cdot;\mathcal K)$, $\mathcal F_{\rm sh}\sim P_{\rm sh}(\cdot;\mathcal K)$, $\mathcal E\mid\mathcal F_{\rm sh}\sim P_{\rm ex/r}(\cdot\mid\mathcal F_{\rm sh};\mathcal K)$, $\mathcal U\mid(\mathcal F_{\rm sh},\mathcal E)\sim P_{\rm loc}(\cdot\mid\mathcal F_{\rm sh},\mathcal E;\mathcal K)$ for the global single-site process, shared expert-hidden single-site process (induced by shared initial expert weights), expert/router single-site process, and within-expert hidden-neuron process; the four form a closed self-consistent system [main:1021-1044].
- **Regime III ($\mu$P)** [D-IIIμ:1-225]: three-level hierarchy (no shared expert-hidden process, "the limiting theory does not require a separate shared expert-hidden single-site process"); "the expert averages self-average directly over independently initialized experts" [D-IIIμ:185-189; main:536].
- **Comparison with Jiang et al. 2026** [main:535-536; app:465]: their signSGD parameterization in Regime III coincides with this paper's $\mu$P in Regime III "up to $\epsilon$ scaling and a larger router initialization" [main:536] (appendix [app:465] says "up to a larger router initialization"); their DMFT describes only the $\mu$P limit of Regime III and (per the dead roadmap block [app:155]) "is invalid in Regime II (finite expert width)".

## 6. Derivation logic / heuristics

1. **Desiderata fix per-layer scalings** [intu:65-108]. Each layer: given $(p_\ell,q_\ell)$ and $\Theta(1)$ inputs, choose $\|W_0\|_{\rm RMS}$ (init) so the propagating update $W_0\Delta x$ is $\Theta(1)$ and $\|\Delta W\|_{\rm RMS}$ (LR given gradient scale) so the effective update is $\Theta(1)$. $\epsilon$ then set to the layerwise gradient RMS scale ("faithfulness"). CLT-like layers (both dims diverge): $\sigma\asymp1/\sqrt n$. LLN-like (readout, fixed output dim): prefactor $n$.
2. **Adam LR from alignment alone** [intu:184]: $\eta_{\rm Adam}=1/n$ if the input dim diverges, $1$ if fixed. $\epsilon$ needs the gradient scale; the table's $\epsilon$ exponents follow gradient RMS: expert layer 2 gradient entries decay as $N^{-2}$ in Regimes II and III [app:1048, 1135] (layerwise gradient or Adam-moment scaling recommended to avoid underflow).
3. **First two (three, if $W^4_0=0$) forward/backward passes** determine all exponents [heur:88]; tabulated per quantity at $t=0,1,2$ [heur:858-927 ($\mu$P-II), 1314-1419 (MSSP-II), 1971-2036 ($\mu$P-III), 2346-2395 (MSSP-III)].
4. **Diagnosis of $\mu$P failure** [main:892-932]: aggregate $h^{\rm agg}$ has init $\Theta(1/\sqrt M)$ (CLT), effective $\Theta(1)$ (LLN, shared direction $\delta^{l+1}_t$ by rank-1 gradient), propagating = $\Theta(1/\sqrt M)$ first part + a second part $\frac1M\sum_i\phi_iG_iu$ ($G_i=W_0^{l,{\rm out},i}(W_0^{l,{\rm out},i})^\top$, $u\propto\delta^{l+1}_t$): $\Theta(1/\sqrt M)$ in Regime II ($G_i$ rank $N_e$, Haar-random $N_e$-dim subspaces, independent across experts), $\Theta(1)$ in Regime III ($G_i\approx cI_N$ by Marchenko-Pastur). So $\Delta h^{\rm agg}$ is dominated by suppressed terms early in training (delayed feature learning), more severe in Regime II.
5. **MSSP derivation** [main:938-995]: require every sub-term to be $\Theta(1)$. Regime II: raise $\sigma_3^2$ from $1/N_e$ to $M/N_e$ (all cross-expert sub-aggregates and per-expert gradients rebalanced simultaneously; only the per-expert $W_0^{l,{\rm out},i}h^{l,{\rm in},i}_t=\Theta(\sqrt M)$ is unbalanced, benign since the dynamics never uses it as a primitive). Regime III: amplifying $\sigma_3$ diverges the backward pass because $N_e\asymp N$; instead share $W_0^{l,{\rm out},i}=W_0^{l,{\rm out}}$, $W_0^{l,{\rm in},i}=W_0^{l,{\rm in}}$ for all $i$ and let routing diversify experts over time. Regime I: splitting $\Delta h^{l-1}$ into router-gradient and expert-gradient pathways, the router pathway is correlated with $Q_0$ ($\Theta(1)$ coherent) while the expert pathway is CLT-suppressed ($\Theta(1/\sqrt N)$); zero router init removes the imbalance [main:993-995].
6. **Why the two Regime-II/III fixes differ**: see §5.2 "cannot be interchanged".
7. **Shape-based $\mu$P heuristic fails under $M,K\to\infty$** [app:467]: treating the router as "output-like" (fixed output dim) is correct only in Regime I (heuristic coincides with $\mu$P there) [app:453, 467].
8. **Approaches tried that do not restore scale stability** [intu:546-562]: RMSNorm/post-aggregation norm after the aggregation (preserves ratios not balance, needs width-scaled $\epsilon$, introduces a width/time-dependent Jacobian $\propto1/\|h^{\rm agg}\|$, and cannot fix imbalances elsewhere such as $\partial f/\partial h^{2,i}$ and $A_6$).
9. **Depth** [main:1001-1006]: $\Theta(1/L)$ residual scaling [Dey et al.] with the MSSP block unchanged; "the analysis of Bordelon et al. 2024 extends with minimal modification to give a well-defined infinite-depth limit" (asserted, not proved). The table's $L^{-1}$ in Adam $\epsilon$ for hidden/router/expert/Pre-LN rows (but not Emb., Final-LN, Unemb.) is not derived in the text beyond the residual factor.

## 7. Empirical claims

**Setups.**
- *MLP MoE* [app:550-626]: embedding (linear + GeLU) - linear router - 2-layer GeLU expert MLPs - $M^{-1}\cdot$ sigmoid aggregation - linear output; no normalization and no residual. Data: single pass over all 50000 images of 100 TinyImageNet classes, 1000 steps, batch size 50; "initial experiments used CIFAR-10" [app:554]. "Unless otherwise specified, we initialize the last layer to zero" [app:563]. MSSP vs $\mu$P as in Table 1 (non-MoE weights in $\mu$P). For Regime I compares router init std $1/N$ vs $0$: "Both variants barely differ" [app:570]. Base width $1$ [app:584]. Tuned at $N=128$ with sizes: Regime I $N=N_e=128$, $M=8$; Regime II $N=128$, $M=N/16$, $N_e=16$; Regime III $N=N_e=128$, $M=N/16$ [app:584]. Tuned multipliers: global init variance, global LR, layerwise LR multipliers (input, router, expert input, expert output, output layer) = 6 parameters; tuning: LR at $N=128$, broad 6D grid, then 5-point-per-dimension grid at multiplicative resolution 4 centered at the previous optimum ($\ge5^6=15625$ runs, [main:607]); optimum selected by top-5 *validation* accuracy [app:598]. Optimal multipliers "can be as far as $10^6$ from all ones" [app:587]. 4 seeds, $2\sigma$ bands [app:624]. Soft routing unless stated [app:624].
- *GPT MoE* [app:630-659; main:609]: nanoGPT/nanoMoE; 8 MoE blocks (no dense layers) by default; heads scale with width, $d_{\rm head}=64$; $d_{\rm head}^{-1/2}$ attention scale; pre-attention and qk RMSNorm; 4768 steps AdamW, $(\beta_1,\beta_2)=(0.9,0.95)$, $\epsilon=10^{-8}$ [app:636], sequence length 1024, batch 512, 700 warmup steps then cosine decay to $10\%$, weight decay 0.1, gradient clipping; sigmoid gates; auxiliary load-balancing loss weight 0.01; token-choice routing, active experts = half of experts, no token dropping; last layer zero-init [app:650]; data: 2.5B tokens of dolma3_mix-150B-1025; width up to 2048. Regime III architecture: at $N=256$, 8 experts of width $N_e=N/2=128$; at $N=2048$, 64 experts of $N_e=1024$ [app:640]. Regime II coordinate checks: 8 MoE layers, $N_e=16$, $M=64$ at $N=256$ growing to $M=512$ at $N=2048$ (expansion ratio 4) [app:642]. Regime II LR sweeps: 4 blocks alternating Dense/MoE (Dense, MoE, Dense, MoE); $M=32$, $N_e=32$ at $N=256$ up to $M=256$ at $N=2048$ (408M parameters) [app:644]. Multipliers tuned at width 256 on 1B tokens (random search and round-robin both used); not a full grid [app:654]. Code: github.com/vankadara-lab/mssp-moe [main:609, app:546].
- Exponents "Expon$(v_N)$" in all plots are OLS fits of $\alpha$ in $v_N=C\cdot N^\alpha$ in log-log space over available widths [app:669].

**Claims by figure/section.**
- *Fig. `performance_transfer_main1`* [main:474-484]: across optimizers and regimes MSSP (solid) beats $\mu$P (dashed) at large scale for MLP MoEs; right: LR transfer in validation loss for GPT MoEs (Adam, MSSP, 2.5B tokens) when co-scaling width and active experts with fixed expert width (II) or co-scaled expert width (III). Left panel: top-5 train accuracy averaged over the last 50 steps, $\mu$P uses zero last-layer init where available; multipliers and LR from $N=128$ transferred upward [app:664].
- *Fig. `bottleneck_sgd_mup`* [main:840-850] (SGD, Regime II, MLP): training loss worse with scale in $\mu$P (delayed learning), monotone in MSSP; exponents of aggregation sub-terms $\approx0$ at all steps in MSSP. $\mu$P uses zero last-layer init; with the maximal stable last-layer init $\sigma\asymp1/N$ even more unstable [app:669].
- *Fig. `exponents_over_time`* [main:855-866]: $\mu$P propagating update after aggregation still vanishes after 1000 updates; MSSP: pre-aggregation propagating update diverges as predicted ($N^{1/2}$), effective updates width independent.
- *Fig. `mlp_transfer_sgd`* [main:910-918]: LR sweeps (top-5 train acc, SGD): optimal LR grows in $\mu$P saturating at the maximal stable LR; MSSP transfers. For Adam in $\mu$P Regime II the LR curves shift strongly; Regime III shift is weaker but performance saturates [app:676].
- *Fig. `llm_lr_sweep_main`* [main:951-959]: GPT MoE Adam Regime II and III, validation loss; MSSP gives LR transfer and monotone improvement. Appendix [app:697]: "at base width $N=256$ both parameterizations are equivalent"; both perform similarly well, MSSP slightly more variance in Regime II; $\mu$P-II optimal LR tends to grow.
- *Regime I, $\mu$P* [main:869-874; app:971-1034]: broadly behaves as expected (monotone loss, LR transfer); router propagating updates vanish empirically with router init $1/N$ even though predicted $\Theta(1)$; zero router init removes it; "negligible" effect on final performance [app:974]. Top-$k$ routing with $k\asymp M$ leaves all exponents unchanged [app:976].
- *Regimes II/III, $\mu$P* [main:876-884]: effective and propagating updates are not $\Theta(1)$ at init and drift over many steps; performance degrades with scale; optimal LR drifts to the maximal stable threshold which does not grow with width [app:846]. Under $\mu$P the router collapses to uniform routing under soft routing in Regime I (CIFAR-10 airplane vs automobile, single-pass SGD, MSE, batch 64) [app:1632-1640]; SP LR optimum shrinks with width, $\mu$P transfers.
- *Regime II, MSSP* [app:1036-1125]: all exponents $\approx0$ except expert output propagating exponent $0.5$ (desired, cancelled by the CLT in the aggregation); gradient entries of expert output layer decay as $N^{-2}$ in both SGD and Adam [app:1048].
- *Regime III, MSSP (shared init)* [app:1125-1230]: Adam $\mu$P is "surprisingly stable" but performance improves robustly with scale only under MSSP, soft and top-$k$ routing [app:1130]; training accuracy gain vs $\mu$P with both $1/N$ and $0$ last-layer init at $N=128$ [app:1150].
- *Layerwise multiplier tuning is essential* [app:1791-1841]: with all multipliers 1 and only global LR tuned (MSSP, SGD, Regime II) propagating terms dominate effective terms in absolute scale by $>10^6$ for several hundred steps (forward: propagating $\sim10^0$, effective $\sim10^{-6}$; backward $\sim10^{-9}$ vs $\sim10^{-18}$ at $N=1024$, $t=2$). After tuning, exponents match predictions. 2D sweeps after a random search do not suffice [app:1847-1871].
- *Global Adam $\epsilon$* [app:1875-1987]: a larger constant global $\epsilon$ (mimicking larger scale; figure labels `adam_eps1e-5`, [app:1877]) instead of layerwise scaling gives entangled, time-dependent exponents and reduced feature/router learning in Regime III MSSP (Adam).
- *Load-balancing / z-loss* [main:1069-1072]: "we verify empirically do not alter the scaling exponents".

**Not tuned/reported in the text**: numeric optimal values of the tuned multipliers (only in plots/code); batch/duration sweeps; Regime III GPT experiments use half-active top-$K$; Regime I GPT experiments are not described.

## 8. Reference code pointers

- Code: `https://github.com/vankadara-lab/mssp-moe` [main:609, app:546]; nanoGPT (`karpathy/nanoGPT`) and nanoMoE (`wolfecameron/nanoMoE`) adapted for the Transformers [app:632]; `torch-module-monitor` (`tml-tuebingen`) for refined coordinate checks [app:722, 658].
- No pseudocode or code snippet in the paper source. The "refined coordinate check" definition is described in prose: propagating-update exponent 0 verifies init variance given correctly scaled inputs; effective-update exponent 0 verifies LR scaling; check $\|x_{\rm in}\|_{\rm RMS}=\Theta(1)$ [app:722].

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. **VERIFIED inconsistency (audit moe_mss-9a-1, arXiv 2605.14200v1): the MSSP derivations use $W^4_0=0$, while Table 1, the appendix table and Def. `ssp_regime_iii` give nonzero unembedding init.** Table 1 lists "Unemb. Init. Std." $N^{-1}$ in all regimes [main:775]; appendix table [app:314] likewise; Def. `def:ssp_regime_iii` says same init as $\mu$P baseline, which has $W_0^4\sim\mathcal N(0,N^{-2})$ [heur:1470, 1480]. But the MSSP-II derivation says it differs from $\mu$P "in exactly two places": $W^{3,i}$ variance $M/N_e$ **and $W_0^4=0$** ("user-specified modification", [heur:937]) and Def. `def:ssp_regime_ii` writes $W_0^4\sim\mathcal N(0,N^{-2})$ [heur:247]; the MSSP-III derivation uses "standing assumption $W_0^4=0$" [heur:2105] and the MSSP summary tables list $(W_0^4)^\top=0$ [heur:1363] and a backward pass starting from $(\Delta_tW^4)^\top$ only [heur:2381]. The experiments initialize the last layer to zero by default [app:563, 650] and $\mu$P is tested with both zero and $1/N$ last-layer init [app:1040, 1150]. So "MSSP" as proven/tested is MSSP with zero unembedding init, not the $N^{-1}$ in the table (a nonzero $W_0^4\sim N^{-1}$ would add a $(W_0^4)^\top$ term of order $\Theta(1/N)$, the same order as $(\Delta W^4)^\top$ at $t\ge1$ [heur:1364]; this does not say the scalings change, only that the table's init is not what was derived or tested). The paper never states that the table's unembedding init is optional.
2. **VERIFIED: caption of `tab:mup_heuristic` uses $\mathcal N(0,N^{-b})$ for the initialization with $b=0,0.5,1$ for input/matrix/output-like** [app:433, 439-441], whereas the paper's $bcd\alpha$ definition is $W_0\sim\mathcal N(0,n^{-2b_W})$ [main:599]; with variance $N^{-b}$, $b=0.5$ would give hidden init variance $N^{-1/2}$, not the standard $N^{-1}$ (std $N^{-1/2}$ as in Table 1 [main:669]). The caption should read $N^{-2b}$ (or "std $N^{-b}$").
3. **INCONSISTENCY (same as 9a-1; audit moe_mss-9a-3): Mechanisms A–D in the intuitive appendix are stated in terms of $u=(W^4_0)^\top$ and $\sigma_3^2=1/N_e$, while MSSP uses $W_0^4=0$.** E.g. Mechanism D: "$S_i:=u^\top G_iu$, $u:=(W_0^4)^\top$", $\mathbb E[S_i]=\|u\|_2^2=\Theta(1/N)$, MSSP gives $\Theta(1)$ [intu:395-415]; with $W_0^4=0$, $u=0$ and the $A_6$ term is exactly zero at init. Mechanism B also uses $u=(W_0^4)^\top$ [intu:331-349], so $A'_{2,2}$ is exactly zero at init under $W_0^4=0$; and [intu:394] writes $A_6$ with $(W^4_t)^\top$ while defining $S_i$ with $W_0^4$. The mechanisms presumably carry over with $u\to(\Delta W^4)^\top$ (entries $\Theta(1/N)$, [heur:1364]), but the text never says so.
4. **SUSPECTED (notation): aggregation multiplier appears in three forms.** Main architecture uses $K^{-\alpha_{\rm agg}}\sum_{i\in{\rm top\text{-}K}}$ [main:588], the $bcd\alpha$ definition uses $n^{-\alpha_{\rm agg}}\sum_{i=1}^M$ [main:603], the decomposition (Agg) uses $\frac1M\sum_{i=1}^M$ [main:897], and Table 1 says "Aggregation multiplier $K^{-1}$" [main:734]. These coincide for $K\asymp M\asymp n$ (Regimes II, III) but not as written for Regime I ($M,K=\Theta(1)$), where $n^{-\alpha_{\rm agg}}$ with $\alpha_{\rm agg}=1$ would be $N^{-1}$ if $n=N$. Intended meaning is presumably $1/K$ (or $1/M$) throughout.
5. **VERIFIED (internal discrepancy, minor; audit moe_mss-9a-5, arXiv 2605.14200v1): relation to Jiang et al.** The introduction says the Regime III $\mu$P for Adam coincides with theirs for signSGD "up to $\epsilon$ scaling and a larger router initialization" [main:536]; appendix says "up to a larger router initialization" [app:465] (no $\epsilon$ caveat).
6. **AMBIGUITY (overclaim of scope): Result 1 asserts uniqueness for Adam in all regimes** [main:830-837], while the paper says Adam scalings are "heuristically derived" [main:828], the DMFT covers SGD only, and Regime I has no appendix derivation ("follows the known arguments for standard architectures" [heur:50]). I checked the table cells against the Regime II and III derivation definitions [heur:212-254, 1458-1484] and found them consistent (e.g. SGD expert layer 2 "$MN$" = $\eta_3=\eta MN$ [heur:227]; Adam $\epsilon_3=\epsilon N^{-1}M^{-1}$).

### 9b. Discrepancies with our files

No file in `docs/research/` mentions this paper (grep for `2605.14200`, "MSSP", "scale-stable", "Vankadara", "Chennuru" found nothing) and `tests/references.py` records Table 1's router rows (`MSSP_ROUTER_REGIME_I`, `MSSP_ROUTER_REGIME_III`). The closest note is `docs/research/complete_mue.md` (a different paper, arXiv 2605.23893, [complete_mue.md:4-5]). Differences between what that note records and what MSSP says; none of these is evidence of an error in either, they mark points the two analyses treat differently:

1. **Router parameters.** complete_mue.md:69 "Up/gate projections and router readout have fan-in d ⇒ ordinary backbone μP (no MoE rule)" and :144-145 "Router parameters: treated as ordinary backbone μP; router-specific dynamics ... and router gradient scale not analyzed". MSSP gives router-specific rules: init std $N^{-1/2}$ (II, III) / $0$ (I), Adam $\epsilon$ $M^{-1}L^{-1}$ (II, III) or $L^{-1}$ (I) vs $N^{-1}L^{-1}$ for ordinary hidden weights, SGD LR $N^{-1}$ (I), $MN^{-1}$ (II) and $1$ (III) vs $1$ for ordinary hidden weights [main:692-702, 669-685]. The router Adam LR $N^{-1}$ (all regimes) and, in Regimes II and III, init std $N^{-1/2}$ do match the ordinary-hidden rule; the $\epsilon$ and SGD LR do not, and Regime I MSSP uses zero init.
2. **Expert $\epsilon$.** complete_mue.md:141-142 notes that the $\epsilon$ of expert parameters "is not discussed". MSSP specifies it: expert layer 1 $\epsilon$ $N^{-1}L^{-1}$ (I), $M^{-1}L^{-1}$ (II), $N^{-1}M^{-1}L^{-1}$ (III); expert layer 2 $N^{-1}L^{-1}$ (I), $N^{-1}M^{-1}L^{-1}$ (II, III) [main:715-730]. These differ from the dense hidden-layer $\epsilon\propto N^{-1}L^{-1}$ [main:684] by $M^{-1}$ factors in Regimes II and III (expert layer 1 in II: $M^{-1}$ instead of $N^{-1}$).
3. **Route scale and active-width rule.** complete_mue.md:12, 31-37, 68 gives route scale $r_a=a$ with normalized routing ($\sum\pi_e=1$), down-projection multiplier $\rho_{H_a}^{-1}$ and init std $\propto\rho_{H_a}^{1/2}\rho_d^{-1/2}$ (so effective std $\propto H_a^{-1/2}$, :42-44), derived using Adam scale invariance only (complete_mue.md:98-99 notes it does not hold for SGD). MSSP uses an explicit $K^{-1}$ aggregation multiplier for sigmoid gates (softmax without multiplier, [app:83]) [main:734], expert layer 2 init std $N_e^{-1/2}$ (III, tied) or $M^{1/2}N_e^{-1/2}$ (II) and Adam LR $N_e^{-1}$ [main:720-727], and gives SGD rules too. Whether these two parameterizations are equivalent after the multiplier gauge is not established by either source; I did not check it here. Note the different axes: Complete-μE varies $d$ (residual width) separately from $h$, $a$, $N$ (their $N$ = expert count), MSSP co-scales embedding width with $N_e,M,K$ and distinguishes three joint limits.
4. **Initial-randomness requirement.** MSSP's Regime-I zero router init is flagged to need "initial randomness in the routing mechanism" (footnote $\ast$ [app:181]; DMFT [main:1016]); complete_mue.md has no analogous statement.
5. **Shared initialization (Regime III `tied`).** No note in `docs/` mentions tying experts at init as a parameterization rule (`docs/todo.md` mentions tied weights only in the sense of tied embeddings/heads, e.g. todo.md:89-91, 166-170). The paper's rule changes which cross-expert correlations exist at init (CLT becomes LLN) and so changes the alignment/coherence assumption the engine treats as an input (CLAUDE.md "Assumptions are explicit").
6. **Depth/Adam ε.** MSSP's table has $L^{-1}$ in the Adam $\epsilon$ of Pre-LN, hidden, router and expert rows with $L^{-1}$ residual multiplier, with no $L$-dependence in LR; complete_mue.md:51 (depth row) defers to CompleteP's per-group factors. Not compared further here.
7. **$\mu$P for MoE (Małaśnicki et al.), `docs/papers/mup_moe.md`.** This paper says they apply the shape-based $\mu$P heuristic to MoEs and treat the router as output-like in Regime I [app:467] and that it coincides with its $\mu$P only in Regime I [app:453, 467]. The Małaśnicki table row for the router is init var $1.0$, multiplier $1/d_{\rm input}$, LR (Adam) $1.0$ [docs/papers/mup_moe.md:60]; in multiplier-free form (standard $abc$ equivalence: effective init std $=a\sigma$, effective Adam LR $=a\eta$ for multiplier $a$) that is router init std $N^{-1}$ and Adam LR $N^{-1}$, which matches the Regime I $\mu$P column of Table 1 [main:692, 698]; for Regimes II and III the paper's router init std is $N^{-1/2}$ and $\epsilon$ is $M^{-1}L^{-1}$ [main:692, 701], which the Małaśnicki rule (derived for fixed number of experts, [docs/papers/mup_moe.md:10, 38]) does not cover. The conversion is checked against the Małaśnicki TeX: `references/papers/mup_moe/iclr2026_conference.tex:204` (init var 1, multiplier $1/d$, Adam LR 1) and `:322-326` (TP5 output weight: init var $1/d^2$, Adam LR $1/d$; the router uses "the same variance and scaling factor as the output layer in TP5") give effective std $N^{-1}$ and Adam LR $N^{-1}$, matching Table 1's Regime I $\mu$P column [main:692, 698]. `docs/research/lr_large_scale.md:33` only records that paper's MoE init as used by another work.
8. **`docs/findings.md`.** findings.md:68 reports "Along the experts axis the lr does not move"; MSSP's Adam LRs are likewise independent of $M$ (router, expert layers $N^{-1}$ / $N_e^{-1}$, [main:698, 712, 726]) but its SGD LRs and all expert/router $\epsilon$ depend on $M$ in Regimes II and III [main:695-730]. findings.md:83 says normalised top-$k$ routing shrinks the MoE output by $k^{-1/2}$ at init; MSSP does not use normalised gates in its table (sigmoid with $K^{-1}$, or softmax without multiplier [app:83]) and its init aggregate is $\Theta(1/\sqrt M)$ under $\mu$P by the same CLT effect, fixed by the Regime II init boost or the Regime III tie [main:905, 973-987].

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`moe_mss/arxiv_v1.tex`:

```tex
\textbf{Parameterization} & % [main:631]
\textbf{Regime I} & % [main:632]
\textbf{Regime II} & % [main:633]
\textbf{Regime III} \\ % [main:634]
& \makecell[c]{\scriptsize $N,N_e\to\infty$\\[-1pt]\scriptsize $M,K$ fixed} % [main:636]
& \makecell[c]{\scriptsize $N,M,K\to\infty$\\[-1pt]\scriptsize $N_e$ fixed} % [main:637]
& \makecell[c]{\scriptsize $N,M,K,N_e\to\infty$} \\ % [main:638]
\textbf{Router (gating) Init. Std.} & % [main:692]
$N^{-1}$ | {\color{darkforestgreen}$\mathbf{0}$} & $N^{-1/2}$ & $N^{-1/2}$ \\ % [main:693]
\textbf{Router (gating) SGD LR} & % [main:695]
$N^{-1}$ & $MN^{-1}$ & $1$ \\ % [main:696]
\textbf{Router (gating) Adam LR} & % [main:698]
$N^{-1}$ & $N^{-1}$ & $N^{-1}$ \\ % [main:699]
\textbf{Router Adam $\epsilon$} & % [main:701]
$L^{-1}$ & $M^{-1}L^{-1}$ & $M^{-1}L^{-1}$ \\ % [main:702]
```

`moe_mss/neurips_appendix.tex`:

```tex
\Cref{tab:abc} gives an overview over the most common $abc$-parameterizations for training dense networks with SGD. \citet{yang_feature_2021} use width-dependent weight multipliers $n^{-a}\cdot W$ to scale gradients and avoid layerwise learning rates. This extra degree of freedom introduces an equivalence class of valid $\mu$P $abc$-parameterizations. Mean field parameterization \citep{mei2018mean,chizat2018global,bordelon2022self} is equivalent to $\mu$P, using the multipliers \texttt{fan-in}$^{-1/2}$ except $N^{-1}$ in the output layer. For practical readability, we remove this extra degree of freedom in the main paper by using naive weight multipliers $a=0$ for all trainable weights. % [app:403]
```
