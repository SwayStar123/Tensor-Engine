# Paper-error audit: cluster `arch_misc`

TeX fetched to `references/arxiv/<id>vN/` (all gzipped tarballs, none PDF-only). Latest = cited version for every paper
except hybrid_ssm_transfer (cited v1, latest v2; both checked, quotes from v1 unless noted, v2 differences stated).
Versions: weight_sharing 1902.04760 v3; hybrid_ssm_transfer 2610.01172 v1+v2; mup_moe 2508.09752 v2; moe_mss
2605.14200 v1; lora_plus 2402.12354 v2; dit_mup 2505.15270 v3; fslr 2502.17405 v2; precond_transfer 2512.05620 v2;
second_order_mup 2312.12226 v2; width_depth_commute 2302.00453 v2; commutative_width_depth 2310.01683 v1;
hyper_connections 2409.19606 v3; mhc 2512.24880 v2.

Other sources searched: `tests/references.py` KNOWN_DISAGREEMENTS (only the two MSSP router-eps entries and the
Moonlight entry citing Qiu et al. touch this cluster), `docs/findings*.md` (no entry says one of these papers is wrong),
Lean claims / `formal/` (no counterexample or claim cites these papers), PRs #408-#428 (all TP1-TP4b; none mention
1902.04760 or any other paper here).

Safety key: H = high, M = medium, X = do not mention. "Fixed?" = fixed in latest version.

## Table

| ID | Paper (arXiv, versions) | Our claim (where) | Source quote (file:line) | Class | Fixed? | Safety | Footnote sentence |
|---|---|---|---|---|---|---|---|
| weight_sharing-9a-1 | 1902.04760 v3 | NTK 2nd form drops $(\sigma_w^{L+1})^2$ (`weight_sharing.md` 9a.1) | toolkit_wide_DNN.tex:1142 `\Pi^{L}\defeq(\sigma_w^{L+1})^2`; :1170-1172 second form `\bigodot_{m=l}^{L}\Vt\phi'(\Sigma^m)` with no $\Pi$ | genuine error (missing constant factor; forms agree only at $\sigma_w^{L+1}=1$) | no | M | The NTK formula's expanded second form omits the readout-variance factor $(\sigma_w^{L+1})^2$ carried by $\Pi^L$ in the first form. |
| weight_sharing-9a-2 | 1902.04760 v3 | input var $(\sigma_w^1/n^0)^2$ should be $(\sigma_w^1)^2/n^0$ (9a.2) | :1194 `\Gaus(0, (\sigma_w^1/n^0)^2)` vs :1121 `(\sigma_w^1)^2\f 1 {n^0}\sum x_i x'_i` | typo | no | X | A proof states the input-weight variance as $(\sigma_w^1/n^0)^2$ where $(\sigma_w^1)^2/n^0$ is needed. |
| weight_sharing-9a-3 | 1902.04760 v3 | pooling corollary divides by $\sigma_w$ not $\sigma_w^2$ (9a.3) | :1377,1383 `\f{\Sigma^{L}_{ab}+...}{\sigma^L_w}` vs :1166 `{(\sigma_w^l)^2}` | typo | no | X | The mean-pooling NTK corollary divides by $\sigma_w^l$ where the MLP theorem divides by $(\sigma_w^l)^2$. |
| weight_sharing-9a-4 | 1902.04760 v3 | ResNet $\Sigma^{L+1}$ uses $\Sigma^L$ not $\tilde\Sigma^L$ (9a.4) | :1855-1858 `\Sigma^{L+1}\defeq(\sigma_w^{L+1})^2\Sigma^{L}`; :1835 `f=\f1{\sqrt{n^L}}w^\trsp x^L` | typo | no | X | The residual network's output kernel should be $(\sigma_w^{L+1})^2\tilde\Sigma^L$ (the $x^L$ kernel). |
| weight_sharing-9a-5 | 1902.04760 v3 | "C* full rank" remark false; "upper" should be "lower" semicontinuity (9a.5) | :468 `...then the $C^*$s are all full rank, implying rank convergence by the upper semicontinuity of rank` | genuine error (side remark; duplicate Nonlin lines give rank-deficient $C^*$) + terminology slip | no | X | A side remark that $C^*$ is always full rank fails for repeated nonlinear lines, and the rank property used is lower, not upper, semicontinuity. |
| weight_sharing-9a-6 | 1902.04760 v3 | tied backward eqs index slips; no theorem licenses tied forward (9a.6) | :2127-2131 LHS `\hgradt t_i\hgradt s_i`, RHS `W_{ji}\hgrad t_j W_{j'i}\hgrad t_{j'}`, `\hgrad t_k\hgrad t_k` | typo + rigor gap | no | X | The weight-tied backward recursion has $t$/$s$ and $i$/$k$ index slips. |
| weight_sharing-9a-7 | 1902.04760 v3 | "for each i, j" (9a.7) | :392 `\gvar^{\cdcin t}_i \sim ... for each $i, j$` | typo | no | X | Stray index $j$. |
| weight_sharing-9a-8 | 1902.04760 v3 | bias term outside the sum (9a.8, SUSPECTED) | :2241-2244 `\sum_{l<L}\la...\ra + \la \Pi^l_{\bullet a,\bullet b}, \Vt\phi'(\Sigma^l)...\ra` | typo (confirmed: $l$ is unbound outside the sum) | no | X | The CNN NTK corollary leaves an $l$-indexed term outside its sum. |
| weight_sharing-9a-9 | 1902.04760 v3 | minus sign in Gaussian conditional mean (9a.9) | :2482 `\mu_1 - K_{12} K_{22}^+ (x_2 - \mu_2)` | typo (standard: plus) | no | X | The Gaussian conditioning formula has a sign typo in the conditional mean. |
| weight_sharing-9a-10 | 1902.04760 v3 | gradient statement normalisation wrong (9a.10) | :1159-1162 `\f{n^L}{n^l}\sum_{i=1}^{n^l}\psi(\{\pdf f{x^l_i}\})\asto\EV\psi(\zeta)`; :1235 `\underline\gvar^l` represents `\pdf f{x^l}\sqrt{n^L}` | genuine error (true only for quadratic $\psi$; $\psi\equiv1$ gives $n^L\to\infty$) | no | M | The gradient-law statement should read $\frac1{n^l}\sum_i\psi(\sqrt{n^L}\,\partial f/\partial x^l_i)$; as printed it holds only for quadratic test functions. |
| weight_sharing-9a-11 | 1902.04760 v3 | pooling NTK is limit of $n^L\cdot$NTK (9a.11, SUSPECTED) | :1313 `f=\f1{n^L}\onev^\trsp x^L`; :1324 backward seed represents `n^{L}\pdf f{x^l}` | genuine error (normalisation omitted; re-derived: NTK $=O(1/n^L)$) | no | X | With a $1/n^L$ mean-pooling readout the NTK vanishes; the corollary's limit is that of $n^L$ times the NTK. |
| weight_sharing-9a-12 | 1902.04760 v3 | recursion range $\{L-2..2\}$ should be $\{L..2\}$ (9a.12) | :1768 `\forall l \in \{L-2, \ldots, 2\}` with base $\gamma_{L+1},\rho_{L+1}$ at :1741 | typo | no | X | The autoencoder recursion's stated index range omits $l=L,L-1$. |
| weight_sharing-9a-13 | 1902.04760 v3 | $\sigma_a^2$ vs $(\sigma_a^l)^2$ (9a.13) | :1853 `+ \sigma_a^2` vs :1840 `(\sigma_a^l)^2` | typo | no | X | Missing layer index. |
| hybrid_ssm_transfer-9a-1 | 2610.01172 v1,v2 | SP $\mathcal N(0,1/\sqrt d)$ vs μP $\mathcal N(0,1/d)$ mix std/variance (9a.1) | s2 02_background.tex:7 `W\sim\mathcal{N}(0, 1/\sqrt{d})`; :8 `\mathcal{N}(0, 1/d)` | notation slip | no | X | The second argument of $\mathcal N$ is a standard deviation for SP and a variance for μP. |
| hybrid_ssm_transfer-9a-2 | 2610.01172 v1,v2 | μP's Frobenius ratio is $\eta/\sqrt d$, not width-independent (9a.2) | 05_analysis.tex:18 `\rho(W)=\|\Delta W\|_F/\|W\|_F`; :20 `Under SP, $\rho=\Ocal(\eta\sqrt{d})$ ...; under naive μP, $\rho=\Ocal(\eta)$ ... width-independent` | genuine error (with Adam entries $\approx$ lr: SP $\eta d/\sqrt d$, μP $(\eta/d)\cdot d/\sqrt d=\eta/\sqrt d$) | no (v2 line unchanged) | M | Under Adam-style steps μP keeps the spectral update ratio $\Theta(1)$, while the Frobenius ratio $\|\Delta W\|_F/\|W\|_F$ the paper uses decays like $d^{-1/2}$. |
| hybrid_ssm_transfer-9a-3 | 2610.01172 v1,v2 | same configs, different losses in two tables (9a.3) | C:35 `$d$=16, $w$=256 & 4.411 & 4.219 & 4.241` vs C:204 `256 & 4.411 & ... & 5.523` | ambiguity (likely reruns; unstated) | no | X | Two appendix tables report different losses for nominally identical runs. |
| hybrid_ssm_transfer-9a-4 | 2610.01172 v1,v2 | "~0.03 nats at both widths" is 0.032 / 0.017 (9a.4) | E:376 `($\sim 0.03$ nats better at both widths)`; E:367-368 `4.209 & \textbf{4.177}`, `4.167 & \textbf{4.150}` | genuine nit | no | X | Table arithmetic nit. |
| hybrid_ssm_transfer-9a-5 | 2610.01172 v1,v2 | +7.7% should be +7.6% / +7.8% (9a.5) | A:211-212 `3.495 & 3.762 & $+7.7\%$`, `3.158 & 3.403 & $+7.7\%$` | our misreading (within rounding of 3-decimal losses: 3.7625/3.4945 = 1.0767) | n/a | X | Not an error. |
| hybrid_ssm_transfer-9a-6 | 2610.01172 v1,v2 | anchoring makes scheme LRs differ by a constant (9a.6) | A:142 `all three LRs equal $\eta_{\text{base}}$ ... at the reference width`; A:119 `\eta_{A_{\log}} = \eta_{\text{base}} / N_u` | ambiguity / confound (naive μP's $A_{\log}$ LR unstated) | no | X | The faithful and approximated variants differ at the anchor width by a factor $N_u^{\rm ref}$, not only in exponent. |
| hybrid_ssm_transfer-9a-7 | 2610.01172 v1,v2 | unexplained $\sqrt{N_x}$ in $\eta_B$ (9a.7) | A:120 `\eta_B = \eta_{\text{base}} \sqrt{N_x} / N_u`; A:124 `replaces $\eta_B$'s $\Theta(1/\sqrt{N_u})$ with $\Theta(1/N_u)$` | ambiguity | no | X | Unexplained constant factor. |
| hybrid_ssm_transfer-9a-8 | 2610.01172 v1,v2 | 1.05M attention = full MHA despite "GQA"; "0.9:1" for 0.947 (9a.8) | D:134-136 `1.05M & 2.16M & 3.21M & 3.39M & 0.9:1`; s3:11 `grouped-query attention` | ambiguity (GQA ratio unstated); "0.9:1" part is our misreading (0.947 rounds to 0.9) | no | X | The T-block attention parameter count matches full multi-head attention; the GQA ratio is not stated. |
| hybrid_ssm_transfer-9a-9 | 2610.01172 v1,v2 | four list/number nits (9a.9 a-d) | s4:16 `(\MM, \texttt{MT})` vs B:27 `(\texttt{TM}, \texttt{MT}, \texttt{MM})`; A:204 `3.192` vs D:23 `3.191` | inconsistency nits | (d) yes, v2 A:205 reads 3.191; a-c no | X | Minor list and number inconsistencies. |
| hybrid_ssm_transfer-9a-10 | 2610.01172 v1,v2 | non-monotone AdamW rows (9a.10) | E:197 `4.018 & 9.909 & 5.445`; E:202 `\textit{div} & 4.542` | not an error (uncommented data) | n/a | X | Not an error. |
| hybrid_ssm_transfer-9a-11 | 2610.01172 v1,v2 | abstract compresses 2k vs 20k results (9a.11) | s0:3 `near-zero LR transfer gap across widths $256$--$2048$`; C:111-112 gaps 0.70%, 0.97% | not an error | n/a | X | Not an error. |
| hybrid_ssm_transfer-9a-12 | 2610.01172 v1,v2 | "within 0.5% in every cell" false at ε=1e-4; mixed baselines (9a.12) | E:376 `varying $\epsilon$ over $\{10^{-10},10^{-8},10^{-6}\}$ ... $\eta{=}1.0$ stays within $0.5\%$ ... in every cell`; E:377 `$+0.10$ ... $+0.30$` | first half our misreading (sentence is scoped to three ε; all six cells ≤0.48%); second half nit | no | X | Not an error (first half); arithmetic nit (second). |
| hybrid_ssm_transfer-9a-13 | 2610.01172 v1,v2 | min SGD delta is +1.0% not +1.1% (9a.13) | E:211 `delta $+1.1\%$ to $+8.6\%$`; E:204-205 `5.122`, `5.174` | genuine nit (5.1745/5.1215 ≤ 1.0104 even with rounding) | no | X | Table arithmetic nit. |
| mup_moe-9a-1 | 2508.09752 v2 | expert-count figure credited to μP but run under simpleP (9a.1) | :450 `Given our $\mu$P for MoE, the optimal learning rate is preserved`; :634 `run under \textit{simple}P at base width $256$` | inconsistency (caption vs appendix; paper says it does not matter at fixed width) | no | X | A figure caption attributes the expert-count sweep to μP, while the appendix says it ran under simpleP. |
| mup_moe-9a-2 | 2508.09752 v2 | undefined $r^{(\ell)}$ (9a.2) | :548 `\bigl\|\nabla_{r^{(\ell)}}L\bigr\|_2` | typo | no | X | Undefined symbol. |
| mup_moe-9a-3 | 2508.09752 v2 | $L''$ scale claimed from a first-derivative hypothesis (9a.3) | :587 `by \eqref{eq:H_l}, \([L''(y^{(\ell)})]_j=\Theta(n^{-1})\)`; (H$_\ell$) :526-530 is about $\delta_j$ | proof gap (heuristic; Remark :599 sketches it) | no | X | A second-derivative scale is attributed to a hypothesis about first derivatives. |
| mup_moe-9a-4 | 2508.09752 v2 | Step 3 "(1+O(1/n))" contradicts Θ(1) feature change (9a.4) | :619 `change by at most a $(1+O(n^{-1}))$ factor`; :302 `$\Delta h(x)$ ... should be $\Theta(1)$` | genuine error (proof step; the order conclusion may still hold) | no | X | A proof step bounds the one-step change by $1+O(1/n)$, which is inconsistent with the Θ(1) feature updates required. |
| mup_moe-9a-5 | 2508.09752 v2 | Chebyshev variance asserted (9a.5) | :614 `Since \(\operatorname{Var}(\mathbf e_e^\top\delta)=O(n^{-1})\)` | not an error (unproved step) | n/a | X | Not an error. |
| mup_moe-9a-6 | 2508.09752 v2 | garbled sentence; duplicated lead-in (9a.6) | :429 `stability of the under $muP$`; :336-340 | typo | no | X | Typo. |
| mup_moe-9a-7 | 2508.09752 v2 | experiments do not separate router rules (9a.7) | :469 `simple\textit{P} also enables learning rate transfer` | not an error (observation; paper states it) | n/a | X | Not an error. |
| moe_mss-9a-1 | 2605.14200 v1 | table's unembedding std $N^{-1}$ vs derivations' $W_0^4=0$ (9a.1) | arxiv_v1.tex:775-776 `Unemb. Init. Std. & $N^{-1}$`; heur:937 `with the user-specified modification $W_0^4 = 0$`; heur:2105 `standing assumption $W_0^4=0$`; app:563 `we initialize the last layer to zero` | inconsistency (scope: MSSP derived/tested with zero readout init) | no | M | The MSSP tables list a $1/N$ readout init, while the MSSP derivations and experiments use a zero-initialised readout. |
| moe_mss-9a-2 | 2605.14200 v1 | caption $\mathcal N(0,N^{-b})$ should be $N^{-2b}$ (9a.2) | app:433 `share the same initialization $\mathcal{N}(0,N^{-b})$`, matrix-like $b=0.5$ (:440); main:599 `W_0 \sim \mathcal{N}(0,n^{-2b_W})` | notation slip | no | X | Variance vs std notation slip. |
| moe_mss-9a-3 | 2605.14200 v1 | intuitive mechanisms use $u=(W_0^4)^\top\neq0$ (9a.3) | intu:399 `u := (W_0^4)^\top`; :410 `\|u\|_2^2 = \Theta(1/N)` | inconsistency (same as 9a-1) | no | X | Same readout-init inconsistency. |
| moe_mss-9a-4 | 2605.14200 v1 | aggregation multiplier in three forms (9a.4) | main:588 `K^{-\alpha_{\mathrm{agg}}}\sum_{i\in\text{top-K}}`; :603 `n^{-\alpha_{\mathrm{agg}}}\sum_{i=1}^{M}`; :897 `\frac{1}{M}\sum`; :734 `$K^{-1}$` | notation inconsistency | no | X | Notation. |
| moe_mss-9a-5 | 2605.14200 v1 | Jiang et al. comparison caveat differs (9a.5) | main:536 `up to $\epsilon$ scaling and a larger router initialization`; app:465 `up to a larger router initialization` | minor inconsistency | no | X | Minor. |
| moe_mss-9a-6 | 2605.14200 v1 | Result 1 claims uniqueness for Adam, derived heuristically (9a.6) | main:828 `For Adam, the scalings are heuristically derived`; :832-834 `there exists a unique $bcd\alpha$-parameterization` | ambiguity (overclaim of scope) | no | X | Uniqueness for Adam rests on a heuristic derivation. |
| moe_mss-ref-MSSP_ROUTER_gate_adam_eps | 2605.14200 v1 | `references.py` KNOWN_DISAGREEMENTS (MSSP_ROUTER_REGIME_I/III, gate, adam_eps) | main:816 `The input to the update function $\Psi_t$ is $\Theta(1)$ at some $t>0$`; :821 `scales as the layerwise gradient RMS norm` | differing assumption (eps sized at trained vs smallest gradient) | n/a | X | Not a paper error. |
| lora_plus-9a-1 | 2402.12354 v2 | caption optimum has $\eta_A\gg\eta_B$, text says $\eta_B\gg\eta_A$ (9a, bullet 1) | toy_model.tex:71 `$(\eta_A^*, \eta_B^*) = (2.78, 1.29\mathrm{e}{-4})$`; :85 `achieved by a combination of learning rates where $\eta_b \gg \eta_a$` | inconsistency (most likely swapped pair in caption) | no | X | A toy-model caption lists the optimal pair in the opposite order to the text's conclusion. |
| lora_plus-9a-2 | 2402.12354 v2 | toy init has $BA\neq0$ (bullet 2) | additional_exps.tex:15 `A \sim \normal(0, 1/n), B \sim \normal(0, 1.)`; toy_model.tex:16 `the results should in-principle hold for other schemes` | differing assumption (paper hedges) | n/a | X | Not an error. |
| lora_plus-9a-3 | 2402.12354 v2 | $i\in\{1,2\}$ vs "all $i$"; missing symbols (bullet 3) | toy_model.tex:46 `$i \in \{1,2\}$`; app_proofs.tex:23 `for all $i$`; :54 `$\in \{1,2,3\}$`; general_theory.tex:71 `$i \{1,2\}$` | typo | no | X | Typos. |
| lora_plus-9a-4 | 2402.12354 v2 | test loss vs test accuracy (bullet 4) | experiments.tex:57 `selected using the test loss`; :68 `top $4$ runs in terms of test accuracy` | minor inconsistency | no | X | Minor. |
| lora_plus-9a-5 | 2402.12354 v2 | assumption fails at $t=0$ under Init[1] (bullet 5) | app_proofs.tex:85 `at training step $t$, we have $g_A^{t}\underbar{Z}=\Theta(n)$`; :158 `because $A_1 = A_0$` | ambiguity (holds from $t\ge1$) | no | X | Scope of an assumption. |
| lora_plus-9a-6 | 2402.12354 v2 | "~2x speedup" not quantified (bullet 6) | main.tex:153 `finetuning speed (up to $\sim2$X SpeedUp)` | ambiguity (not in TeX text; may be in figures) | no | X | Not checkable from TeX. |
| lora_plus-9a-7 | 2402.12354 v2 | typos (bullet 7) | toy_model.tex:31 `Sine the training`; app_proofs.tex:122 `satisifed` | typo | no | X | Typos. |
| dit_mup-9a-1 | 2505.15270 v3 | abstract omits transfer minimums (9a.1) | arxiv_seed.tex:307 `when some minimum width (e.g. 144), batch size (e.g., 256), and training steps (e.g., 150K) are satisfied` | not an error (stated in body) | n/a | X | Not an error. |
| dit_mup-9a-2 | 2505.15270 v3 | 2.9x vs reported, not reproduced, 7M baseline (9a.2) | :345 `2.9$\times$ faster convergence (2.4M steps) compared to the original DiT (7M steps)`; :1315 `9.62*` | not an error (comparison to published number, marked *) | n/a | X | Not an error. |
| dit_mup-9a-3 | 2505.15270 v3 | "rigorously prove" covers simplified programs (9a.3) | :124 `we rigorously prove that $\mu$P of mainstream diffusion Transformers`; :689 `dimension of attention head ... are 1`; :774 `\psi(...) = k_\alpha q_\alpha v_\alpha` | ambiguity (proof under simplifying Assumption; extension argued by citation) | no | X | The proof covers simplified programs with unit head dimension. |
| dit_mup-9a-4 | 2505.15270 v3 | MMDiT $n_{\rm base}$ ≠ proxy width (9a.4) | :271 `its learning rate is $\eta n_{\mathrm{base}} / n$` | not a paper error (our note) | n/a | X | Not an error. |
| dit_mup-9a-5 | 2505.15270 v3 | base HP $\sigma_W$ vs $\sigma_W^2$ (9a.5) | :212 `($\phi_W$, $\sigma_W$, $\eta_W$)`; :271 `base HPs $\phi_W,\sigma^2_W,\eta$` | notation | no | X | Notation. |
| fslr-9a-1 | 2502.17405 v2 | "monotonically" then "start increasing" (9a.1) | icml2025.tex:423 `fall monotonically for all parameters, except the input embedding layer`; :424 `the hidden layers and input layer eventually start increasing again` | inconsistency (wording) | no | X | Wording. |
| fslr-9a-2 | 2502.17405 v2 | $h_{ni}$ should be $h_{nj}$ (9a.2) | :826 `Z_{ij}^{(\mathbf W^L)} = \Delta W_{ij}^L \frac{1}{\sqrt{NK}} \sum_n \omega_{ni} h^{L-1}_{ni}` | typo | no | X | Index typo. |
| fslr-9a-3 | 2502.17405 v2 | "Module" for Modula (9a.3) | :642 `\textmu{}P ... and Module \citep{large2024...}` | typo | no | X | Typo. |
| fslr-9a-4 | 2502.17405 v2 | garbled "for $=2^4$" (9a.4) | :488 `for example for $=2^4$ and $r=2^5$` | typo | no | X | Typo. |
| fslr-9a-5 | 2502.17405 v2 | bias sums over $n$ vs $K$ (9a.5) | :843 `\sum_{i=1}^n \sigma^2_i = \sum_{i=1}^K` | typo | no | X | Typo. |
| fslr-9a-6 | 2502.17405 v2 | unbalanced parentheses (9a.6) | :540 `$x + f(\text{Norm}(x)$` | typo | no | X | Typo. |
| fslr-9a-7 | 2502.17405 v2 | EMA "decay rate" vs formula (9a.7) | :229 `(1{-}\beta)\mathtt{EMA\_Z2}[\ell] {+} \beta \sum Z^2`; :420 `EMA decay rate of $\beta=0.9$` | ambiguity | no | X | Convention ambiguity. |
| fslr-9a-8 | 2502.17405 v2 | EMAs mix different updates (9a.8) | Alg. 1 :228-231 | ambiguity (methodological) | n/a | X | Not an error. |
| fslr-9a-9 | 2502.17405 v2 | LR-1 update with decoupled WD / ε (9a.9) | :226 `\Delta \mathbf{W}^\ell \leftarrow \tfrac{1}{\eta^\ell}(\mathbf{W}^\ell - \mathbf{W}^\ell_\text{buffer})` | ambiguity | n/a | X | Not an error. |
| precond_transfer-9a-1 | 2512.05620 v2 | Muon embedding/readout $\alpha$ signs inverted (9a.1) | main.tex:434 & :1711 `\eta_\ell(D) = \eta_\mathrm{base} (D/D_\mathrm{base})^{-\alpha_\ell}` ... `when using Muon, $\alpha_\ell = 0$ for hidden layers, $1/2$ for embedding, and $-1/2$ for readout`; :305 Muon `\sqrt{\frac{\dout}{\din}}`; :357 `W\in\R^{\dout\times\din}` (vocab 96 fixed) | genuine error (prose sign slip; Table 1 is right) | no | M | With $\eta\propto D^{-\alpha}$ and Muon's $\sqrt{d_{\rm out}/d_{\rm in}}$ rule, the embedding has $\alpha=-1/2$ and the readout $+1/2$, the reverse of the values printed in the experiment description. |
| precond_transfer-9a-2 | 2512.05620 v2 | $n_{\rm blk}$ never defined (9a.2) | :297 caption `block size $(\bin,\bout)$ and number of blocks $n_\text{blk}$ if using blocking` | our misreading (defined in caption) | n/a | X | Not an error. |
| precond_transfer-9a-3 | 2512.05620 v2 | exponent outside $\Theta$ (9a.3) | :1050 `\eta = \Theta\qty(\tfrac{\dout}{\din})^{1-e_L-e_R}` | typo | no | X | Cosmetic. |
| precond_transfer-9a-4 | 2512.05620 v2 | App. A rules: one ε for Shampoo, no bias correction in SOAP (9a.4) | :712 `(\hat{L}_t + \epsilon I)^{-e_L} M_t (\hat{R}_t+\epsilon I)^{-e_R}`; :724 SOAP `V_t` uncorrected | inconsistency (presentation) | no | X | Presentation. |
| precond_transfer-ref-MOONLIGHT_MUON | 2512.05620 v2 | KNOWN_DISAGREEMENTS (MOONLIGHT_MUON) cites Qiu et al. | :1797-1799 `Muon-Kimi ... both led to poor transfer` | n/a (cites this paper as evidence; no claim it is wrong) | n/a | X | Not a claim about this paper. |
| second_order_mup-9a-1 | 2312.12226 v2 | input-layer derivation prints $d_{A_l}=-1$, $d_{B_L}$ (9a.1) | main.tex:1026-1027 `$(h_0^\top h_0+\rho_A I)^{-e_A} h_0^\top = \Theta(1)$. Therefore, we have $d_{A_{l}}=-1$, $d_{B_L}=2(a_L+b_L)-1$`; Prop :329 `0 & l=1` | typo (should be $d_{A_1}=0$, $d_{B_1}$) | no | X | The input-layer derivation misprints the damping exponents that Proposition 4.1 states correctly. |
| second_order_mup-9a-2 | 2312.12226 v2 | damping set equal to an exponent (9a.2) | :1107 `By setting $\rho_{R_{l-1}} = (a_L+b_L)-1$` | typo | no | X | Typo. |
| second_order_mup-9a-3 | 2312.12226 v2 | input-layer heuristic damping should be $M^{a+b}$, not $M^{(a+b)-1/2}$ (9a.3) | :425 `\rho_{A_{l-1}} := \sqrt{\frac{\mathrm{tr}(A_{l-1})}{M}\frac{M}{\mathrm{tr}(B_l)}\rho'}`; :1238 `\sqrt{\frac{M}{\mathrm{tr}(B_l)}\rho} = \Theta(M^{(a_L+b_L)-1/2})` | our misreading (value follows from :425 with $\mathrm{tr}(A_0)/M=\Theta(1/M)$; only the :1238 display drops that factor, a typo) | no | X | Not an error in the value; the appendix display omits the $\mathrm{tr}(A_0)/M$ factor. |
| second_order_mup-9a-4 | 2312.12226 v2 | index labelling (9a.4) | :240, :329; :1128 `$L_0$ for $l=0$` | notation | no | X | Notation. |
| second_order_mup-9a-5 | 2312.12226 v2 | `\label` for `\ref`; CIFAR10/100 caption; undefined τ (9a.5) | :1173 `Section \label{sec:A-2-1}`; :1730-1731 `ResNet18 on CIFAR10 ... trained ResNet18 on CIFAR100` | typo | no | X | Typos. |
| second_order_mup-9a-6 | 2312.12226 v2 | Shampoo $e$ convention (9a.6) | :251 `(\boldsymbol{L}_l + \rho I)^{-e/2}`; :339 `setting $e_A=e_B=e$ corresponds to Shampoo` | ambiguity (convention) | no | X | Convention. |
| width_depth_commute-9a-1 | 2302.00453 v2 | appendix restatement $\exp(t)$ vs $\exp(t/2)$ (9a.1) | main.tex:903 `v(t,a) = d^{-1}\|a\|^2\exp(t)`; :304, :940 `\exp(t/2)` | typo | no | X | The appendix restatement of Theorem 1 has $\exp(t)$ for $\exp(t/2)$. |
| width_depth_commute-9a-2 | 2302.00453 v2 | $\sup_{1\le t\le1}$ (9a.2) | :828, :921 `\sup_{ 1 \leq t \leq 1}` | typo | no | X | Typo. |
| width_depth_commute-9a-3 | 2302.00453 v2 | identical terms in Lipschitz check (9a.3) | :599 `\frac{1}{\sqrt{n}} \|\phi(x)\| - \frac{1}{\sqrt{n}} \|\phi(x)\|` | typo | no | X | Typo. |
| width_depth_commute-9a-4 | 2302.00453 v2 | asymptotic independence not proved (9a.4) | :311 `the neurons ... become independent in the limit` | proof gap | no | X | Independence is asserted but only marginal convergence is proved. |
| width_depth_commute-9a-5 | 2302.00453 v2 | "identity covariance" for α>1/2 (9a.5) | :292 footnote `yields trivial limiting covariance (identity covariance)` | ambiguity (plausibly "the identity map's covariance", i.e. the input kernel) | no | X | Wording. |
| width_depth_commute-9a-6 | 2302.00453 v2 | $\bar X^k_n$; $K$ vs $\bar K$ (9a.6) | :551 `\leq \bar{K} \|x - x'\|^2`; :564 `\mu^i(t_k, \bar{X}^k_{n})` | typo | no | X | Typo. |
| width_depth_commute-9a-7 | 2302.00453 v2 | $d$ for width $n$; $1\le i\le L$ (9a.7) | :670-674 `$\reals^d$-valued`, `\frac{1}{d} \sum_{i=1}^d`; :388 `$1 \leq i \leq L$` | typo | no | X | Typo. |
| width_depth_commute-9a-8 | 2302.00453 v2 | single-input theorem applied to a pair (9a.8) | :848 `prop:convergence_law_width_uniform_multiple` (two inputs, joint law of $B(a),B(b)$ unspecified); :604 `We omit the proof` | proof gap (milder than our note: a two-input proposition exists) | no | X | The two-input coupling's joint noise law is unspecified. |
| width_depth_commute-9a-9 | 2302.00453 v2 | joint limit only at init (9a.9) | n/a | not an error (note) | n/a | X | Not an error. |
| commutative_width_depth-9a-1 | 2310.01683 v1 | Thm 1's $\sup_{t\in(0,1]}$ against a $t$-free limit is false (9a.1) | main.tex:387-390 `for all $t\in[0,1]$ ... \sup_{t\in(0,1]}\|q_{\lfloor tL\rfloor,n}(a,b)-q^{\zeta}_\infty(a,b)\|_{L_{2}}\le C(n^{-1/2}+\sum\|\alpha^2-\zeta^2\|+\sum_{l\geq L}\zeta_{l}^{2})`; lemma :1162-1165 bounds only index $L$ | genuine error (false for every nonzero ζ; fix: $t=1$, or sup over $t\ge t_0$ with tail from $\lfloor t_0L\rfloor$) | no (single version) | H | Theorem 1 bounds the kernel gap uniformly over $t\in(0,1]$, but its proof, and its truth, cover only the final layer $t=1$ (or $t\ge t_0$ with a $t_0$-dependent tail). |
| commutative_width_depth-9a-2 | 2310.01683 v1 | examples state $n^{-1}$; correct $L_2$ rate is $n^{-1/2}$ (9a.2) | :409 `convergence rate is given by $\bigO(n^{-1}+\sum_{l\geq L}\zeta_l^2)$`; :411 `$\bigO(n^{-1}+L^{-(2\gamma-1)})$`; theorem :390 `n^{-1/2}`; :1028 `\E\|...\|^{2}\leq Cn^{-1}` | genuine error (example rates; $\langle W_{in}a,W_{in}b\rangle/n$ alone has $L_2$ error $\Theta(n^{-1/2})$) | no | M | The examples quote an $n^{-1}$ width rate; Theorem 1 and the proofs give $n^{-1/2}$ in $L_2$ (i.e. $n^{-1}$ for the squared error), and $n^{-1/2}$ is tight already at initialisation. |
| commutative_width_depth-9a-3 | 2310.01683 v1 | product index typos (9a.3) | :675 `\prod_{k=1}^{l}` (should be $l-1$); :611 `\sum_{i=1}^{l}\alpha_{l,L}^{2}`; :364 `\phi(Y_{l}^{i}(a))` | typo | no | X | Index typos. |
| commutative_width_depth-9a-4 | 2310.01683 v1 | Gronwall constant $1+2\alpha^2$ then $1+\alpha^2$ (9a.4) | :750 `(1+2\alpha_{l,L}^{2})`; :755 `\prod(1+\alpha_{k,L}^{2}) \leq 2C_{1}\|\alpha\|_{S}^{2}e^{\|\alpha\|_{S}^{2}}` | genuine (constant only) | no | X | Constant slip; conclusion unaffected. |
| commutative_width_depth-9a-5 | 2310.01683 v1 | Lipschitz constant $L$ missing (9a.5) | :1219 `There exists a constant $L > 0$ such that $\|F(t,z)-F(t,z')\| \leq \|z-z'\|$` | typo | no | X | Typo. |
| commutative_width_depth-9a-6 | 2310.01683 v1 | $q^\zeta$ vs $q$ in recursion (9a.6) | :395 `q_L^\zeta = q_{L-1}^\zeta + \frac12\zeta_L^2 \frac{f(c_{L-1})}{c_{L-1}}q_{L-1}` | typo | no | X | Typo. |
| commutative_width_depth-9a-7 | 2310.01683 v1 | "Commutativity" defined as "universality" (9a.7) | :191-192 `\begin{definition}[Commutativity] ... satisfies universality` | typo | no | X | Cosmetic. |
| commutative_width_depth-9a-8 | 2310.01683 v1 | optimal-scaling lemma has no proof; $\lambda$ free (9a.8) | :477-479 `\begin{lemma}\label{lem:optimal_depth_scaling} The normalized uniform scaling ... is a solution` | ambiguity (unproved) | no | X | Unproved lemma. |
| commutative_width_depth-9a-9 | 2310.01683 v1 | "any polynomially bounded activation" unsupported (9a.9) | :339 footnote `ReLU can be replaced with any polynomialy bounded activation function` | ambiguity | no | X | Not an error. |
| hyper_connections-9a-1 | 2409.19606 v3 | SHC "HC Params(B)" 10x too large (9a.1) | app.tex:25 `$P_{\texttt{extra}}=4\times (4+2) \times 2 \times 16=768$`; :52 `OLMo-1B-SHC$\times$4 & 0.0000077 & 1.17676518` | genuine (table decimal slip; totals and Δ% correct) | no | X | Table arithmetic nit. |
| hyper_connections-9a-2 | 2409.19606 v3 | ablation tables disagree on same models (9a.2) | iclr2025_conference.tex:419 `2.781 & 17.509`; :481 `2.781 & \textbf{17.835}` (bolded though above 17.493, :477) | inconsistency (table) | no | X | Table nit. |
| hyper_connections-9a-3 | 2409.19606 v3 | 0.029 vs 0.030 (9a.3) | :439 `V3 Eval Loss by \textbf{0.029}`; :411 `2.544`, :415 `2.514` | our misreading (within rounding) | n/a | X | Not an error. |
| hyper_connections-9a-4 | 2409.19606 v3 | √n output-std scaling unexplained (9a.4) | :431 `we scale the \texttt{std} of the weights of the output module ... by a factor of $\sqrt{n}$`; init :295-296 `\mathbf{1}_{1 \times n}`, `\mathbf{e}_{n\times n}` (identical rows) | ambiguity (unexplained heuristic) | no | X | Unexplained. |
| hyper_connections-9a-5 | 2409.19606 v3 | Post-Norm "non-trainable HC" is data-dependent (9a.5) | :306 `can be viewed as non-trainable hyper-connections`; :333 `For Post-Norm, the weights depend on the variances and covariance` | not an error (paper states the data dependence) | n/a | X | Not an error. |
| hyper_connections-9a-6 | 2409.19606 v3 | "<15%" vs measured +15.7% (9a.6) | app.tex:93 `For $n=2$, this contributes less than $15\%$`; :104 `+15.7\%` | not an error (formula estimate vs measured total) | n/a | X | Not an error. |
| hyper_connections-9a-7 | 2409.19606 v3 | $\mathbf e_{k \bmod n}$ base; init 0.01 only in code (9a.7) | :296 `\mathbf{e}_{k \bmod n}` | notation | no | X | Notation. |
| mhc-9a-1 | 2512.24880 v2 | finite Sinkhorn iterate called doubly stochastic (9a.1) | main.tex:363 `This process converges to a doubly stochastic matrix ... as $t_{\text{max}} \to \infty$. We choose $t_{\text{max}}=20$`; :542 concedes finite-iteration deviation | not an error (approximation acknowledged) | n/a | X | Not an error. |
| mhc-9a-2 | 2512.24880 v2 | projection operator never defined (9a.2) | :324 `\mathcal{P}_{\mathcal{M}^\mathrm{res}}(\hres{l}) \coloneq \{ \hres{l} \in \mathbb{R}^{n \times n} \mid ...\}` | notation slip (operator defined as a set) | no | X | Notation. |
| mhc-9a-3 | 2512.24880 v2 | "monotonically increase the mixing" unproved (9a.3) | :333 `the repeated application of such matrices tends to increase the mixing of information across streams monotonically` | our overstatement (true in the majorization order: $Px\prec x$ for doubly stochastic $P$) | n/a | X | Not an error. |
| mhc-9a-4 | 2512.24880 v2 | row/column and post-map notation (9a.4) | :173, :234, :188, :194 | notation | no | X | Notation. |
| mhc-9a-5 | 2512.24880 v2 | weight decay on gates unstated (9a.5) | :625 `Weight Decay & 0.1` | ambiguity | n/a | X | Not an error. |

## Corrections to our files

- `docs/papers/hybrid_ssm_transfer.md` 9a.5: the +7.7% cells are consistent with 3-decimal rounding of the losses
  (3.7625/3.4945 = +7.67%); not a verified error.
- `docs/papers/hybrid_ssm_transfer.md` 9a.8: drop "'0.9:1' for 3.21/3.39 = 0.947" (0.947 rounds to 0.9).
- `docs/papers/hybrid_ssm_transfer.md` 9a.12: the "within 0.5% in every cell" sentence is scoped to ε ∈ {1e-10, 1e-8,
  1e-6} (E:376 opens "varying ε over {10^-10, 10^-8, 10^-6}"), where all six cells are ≤ 0.48%; only the "+0.10 / +0.30"
  baseline nit stands.
- `docs/papers/hybrid_ssm_transfer.md` 9a.9(d): fixed in v2 (A:205 reads 3.191); note sources.txt still cites v1.
- `docs/papers/precond_transfer.md` 9a.2: `n_blk` is defined in words in the `tab:mup` caption [L:297] ("number of
  blocks n_blk if using blocking"); say "defined only in the caption", not "never defined".
- `docs/papers/second_order_mup.md` 9a.3: the printed $M^{(a_L+b_L)-1/2}$ follows from the main-text heuristic [L:425]
  with $\mathrm{tr}(A_0)/M=\Theta(1/M)$ (constant input dimension, $M$ = width); only the [L:1238] display drops the
  $\mathrm{tr}(A_{l-1})/M$ factor. "$\rho_A,\rho_B$ both larger" [L:1242] is then consistent. Reclassify as a display
  typo, not an exponent error.
- `docs/papers/lora_plus.md` 9a bullet 6: the "~2X" claim is in the abstract only [M:153]; the conclusion [M:170] does
  not quantify it.
- `docs/papers/moe_mss.md` 9a.1: "a nonzero $W_0^4\sim N^{-1}$ would change the t=0 gradients" is true but the
  $(W_0^4)^\top$ term would be $\Theta(1/N)$, the same order as $(\Delta W^4)^\top$ at $t\ge1$ [heur:1364]; do not imply
  the table's init changes the scalings, only that it is not what was derived/tested.
- `docs/papers/mhc.md` 9a.1: the paper does not call the finite iterate exactly doubly stochastic; it says the iteration
  "converges ... as $t_{\max}\to\infty$" [363] and discusses the finite-iteration deviation [542]. Not an error.
- `docs/papers/mhc.md` 9a.3: monotone mixing holds in the majorization order (Hardy-Littlewood-Pólya: $Px\prec x$);
  "stated without proof" is fair, but it is a standard true fact.
- `docs/papers/hyper_connections.md` 9a.3: 0.029 vs 0.030 is within rounding of 3-decimal losses. 9a.6: the "<15%"
  follows from the quoted activation formula ($2n/34$); the measured +15.7% is a different quantity, not a contradiction.
- `docs/papers/width_depth_commute.md` 9a.8: a two-input result exists (`prop:convergence_law_width_uniform_multiple`
  [848], and the unproved general theorem [604-607]); the gap is the unspecified joint law of $B(a),B(b)$, not a
  single-input theorem applied to two inputs.
- `docs/papers/weight_sharing.md` 9a.8 and 9a.11 can be upgraded from SUSPECTED: $l$ is unbound outside the sum at
  [2244]; with $f=\frac1{n^L}\mathbf 1^\top x^L$ each layer's NTK term is $\frac{n^l}{(n^L)^2}\cdot\Theta(1)$, so the NTK is
  $O(1/n^L)$ and the printed limit is that of $n^L\cdot\mathrm{NTK}$.

## Top 3 most mentionable

**1. commutative_width_depth-9a-1 (Hayou & Yang 2023, Theorem 1).** The theorem [main.tex:387-390] states
$\sup_{t\in(0,1]}\|q_{\lfloor tL\rfloor,n}(a,b)-q^\zeta_\infty(a,b)\|_{L_2}\le C(n^{-1/2}+\sum_{l\le L}|\alpha_{l,L}^2-\zeta_l^2|+\sum_{l\ge L}\zeta_l^2)$,
with $q^\zeta_\infty$ independent of $t$ (the paper stresses this, [:401]). Take $\alpha_{l,L}=\zeta_l$ (the paper's own
"decreasing" example [:409]) with $\zeta_1=\zeta_2=1$, $\zeta_l=0$ for $l\ge3$. For $L\ge3$ the right side is $Cn^{-1/2}\to0$.
By `lem:variance` [:651] $\mathbb E[(Y^1_l)^2]=\frac{\|a\|^2}d\prod_{k\le l}(1+\alpha_{k,L}^2/2)$, so at $t=1/L$ (index 1)
$\mathbb E\,q_{1,n}(a,a)=1.5\|a\|^2/d$, while the recursion [:393-397] with $f(1)=1$ gives $q^\zeta_\infty(a,a)=2.25\|a\|^2/d$.
Since $\|X-c\|_{L_2}\ge|\mathbb EX-c|$, the left side is $\ge0.75\|a\|^2/d$ for all $n$. Any $\zeta$ with $\zeta_1\ne0$
breaks it the same way. The proof's Lemma `lemma:infinite_depth_conv_series` [:1162-1165] bounds $|Q_L-Q_\infty|$ only
at index $L$, i.e. $t=1$. Corrected statement: $t=1$, or $\sup_{t\in[t_0,1]}$ with tail $\sum_{l\ge\lfloor t_0L\rfloor}\zeta_l^2$.

**2. precond_transfer-9a-1 (Qiu et al. 2025, Muon width exponents in the experiment description).** The paper sets
$\eta_\ell(D)=\eta_{\rm base}(D/D_{\rm base})^{-\alpha_\ell}$ and writes "when using Muon, $\alpha_\ell=0$ for hidden layers,
$1/2$ for embedding, and $-1/2$ for readout" [main.tex:434, repeated :1711]. Its Table 1 gives Muon
$\eta\propto\sqrt{d_{\rm out}/d_{\rm in}}$ [:305] with $W\in\mathbb R^{d_{\rm out}\times d_{\rm in}}$ [:357], vocabulary fixed at 96
[:434], and treats embedding vectors as $d_{\rm in}=1$, $d_{\rm out}=d_{\rm embd}$ [:1760]. Hence embedding
$\eta\propto D^{1/2}$ ($\alpha=-1/2$) and readout $\eta\propto D^{-1/2}$ ($\alpha=+1/2$). The prose has the signs swapped;
the table (the rule) is right. Whether the experiments followed the table or the prose cannot be told from the TeX, so
present it as a statement slip.

**3. hybrid_ssm_transfer-9a-2 (Seo et al. 2026, Condition 1).** The paper defines $\rho(W)=\|\Delta W\|_F/\|W\|_F$
[05_analysis.tex:18] and states SP gives $\rho=O(\eta\sqrt d)$ while naive μP gives $\rho=O(\eta)$ "width-independent"
[:20] (unchanged in v2). With Adam-like steps (entries of size about the LR, the model behind the SP figure) and hidden
init std $d^{-1/2}$ ($\|W\|_F\approx\sqrt d$): SP with LR $\eta$ gives $\|\Delta W\|_F\approx\eta d$, $\rho\approx\eta\sqrt d$
(matches); μP with LR $\eta/d$ gives $\|\Delta W\|_F\approx\eta$, $\rho\approx\eta/\sqrt d$, which decays with width. μP
keeps the spectral ratio Θ(1) (Yang et al.'s spectral condition), not the Frobenius one. Runner-up for slot 3:
commutative_width_depth-9a-2 (example rates $n^{-1}$ vs the proven, and tight, $n^{-1/2}$ in $L_2$).
