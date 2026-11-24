# Paper-error audit: cluster tp_c

Papers: tp5 (2203.03466), tp6 (2310.02244), spectral (2310.17813), depthwise (2309.16620), dmft (2205.09653),
multihead_limits (2405.15712), infinite_depth_dynamics (2512.21075), products_random_matrices (2003.05437).
For every paper the cited version (`docs/papers/sources.txt`) is the latest on arXiv (checked 2026-11-24: v2, v5, v2, v2,
v3, v2, v3, v1). So "cited = latest" for every row, and no item is fixed in a later version or erratum. TeX fetched to
`references/arxiv/<id>vN/x/` (all tar.gz sources, none PDF-only). Every line number below was re-read in that TeX, and
all our anchors matched except tp5-9a-11.

Sources covered: §9a of the eight `docs/papers/*.md`; `tests/references.py` (only `KNOWN_DISAGREEMENTS` entries naming
these papers: the three `DEPTH_COHERENCE_CLAIMS` multiplier entries); `docs/findings.md` / `findings_log.md` (no entry says
one of these papers is wrong; the multihead finding of 2026-10-12 is already §9a-9); Lean claims (no claim or Proofs
docstring names one of these papers as wrong). PRs #408 #411 #413 #414 #415 #417 #419 #428: every paper error they list
concerns TP1-TP4/TP4b. None concerns tp5 or tp6, so there are no PR rows.

File abbreviations: TP5 = `TP5.tex`; TP6 = `main.tex`; spectral `nd`=apps/nondimensionalization, `warm`=sections/
warmup_and_extensions, `prel`=sections/preliminaries, `impl`=sections/implementation, `comp`=sections/comparisons,
`aexp`=apps/experiment, `tp`=apps/tp_proofs, `conv`=table/conversion; depthwise `L`=arxiv_version.tex; dmft
`D`=neurips_2022.tex; multihead `N`=neurips_2024.tex; IDD = infinite_depth_dynamics (`train`=4_training, `proofs`=6_proofs,
`prelim`=2_preliminaries, `init`=3_initialization, `exp`=7_add_experiments); PRM = products_of_random_matrices.tex.

## Table

| ID | Paper (versions) | Our claim (where) | Source quote (file:line) | Class | Fixed? | Safety | Footnote sentence |
|---|---|---|---|---|---|---|---|
| tp5-9a-1 | TP5 2203.03466 v2 | partial-reparam optimum should be α*−(c²+…+cᵏ)√n (tp5.md:264) | TP5:1284 "$(\alpha^1)^* = \alpha^* - (c^1 + \ldots + c^k) \sqrt n$" | typo (index slip; conclusion unchanged) | no | medium | In App. B.1's toy example the shift of the partially reparametrized optimum should run over c², …, cᵏ only; the blow-up conclusion is unaffected. |
| tp5-9a-2 | TP5 v2 | text says B=1/fan_in after θ=1/√fan_in; should be 1/√fan_in (tp5.md:265) | TP5:2487 "Taking $\theta = 1/\sqrt{\fanin}$ … $B = 1/\fanin$" | typo/slip (B/θ = 1/√fan_in; Table 9 itself right) | no | medium | Applying Lemma J.1 with θ = 1/√fan_in to the output weights gives init std 1/√fan_in (variance 1/fan_in, as Table 9 lists); the worked text prints 1/fan_in. |
| tp5-9a-3 | TP5 v2 | N₁=117 should be N₂ (tp5.md:266) | TP5:1623 "$t_2= 16$ Billion … $N_1 = 117$" | typo | no | do not mention | Trivial subscript slip; the 0.07 cost figure checks out (0.065). |
| tp5-9a-4 | TP5 v2 | MLP walkthrough reuses σ_q, η_q, σ_k, η_k (tp5.md:267) | TP5:1183-1184 "$W^1 \sim \Gaus(0, \sigma_q^2/d_{model})$ … $\eta_{q}$" | notation slip | no | do not mention | n/a |
| tp5-9a-5 | TP5 v2 | ε∝1/fan_in "for all parameters" mis-sizes ε for input weights and biases (tp5.md:268) | TP5:1256 "scaled, for all parameters, like $1/\fanin^2$ … or like $1/\fanin$"; TP5:2513 "the gradient of $W$ has $\Theta(1/n)$-coordinates" | genuine error (input weights/biases); output part overstated by us | no | medium | TP5's ε rule gives a width-independent ε for input weights and biases, whose gradients are Θ(1/n), so a non-negligible ε would dominate their Adam update at large width; ε should scale like 1/n there (TP5 itself scopes its derivations to negligible ε). |
| tp5-9a-6 | TP5 v2 | Frobenius-normalised LR: output-weight parenthetical unsupported (tp5.md:269) | TP5:1233 "(for \cref{tab:MUP}, the output weight learning rate should be likewise scaled)" | genuine error by the paper's own heuristic (aside; arguable) | no | do not mention | n/a |
| tp5-9a-7 | TP5 v2 | input weights: "Adam learning rate Θ(n)" should be Θ(1) (tp5.md:270) | TP5:2512 "initialization variance of $\Theta(1)$ … and Adam learning rate $\Theta(n)$"; TP5:453 Adam LR 1 | genuine error (text slip; Table 3 right) | no | medium | App. J's derivation for input weights states an Adam LR of Θ(n); Adam's Θ(1)-per-unit-LR update gives Θ(1), as Table 3 lists. |
| tp5-9a-8 | TP5 v2 | fan_in×fan_out (main) vs fan_out×fan_in (App. B) (tp5.md:271) | TP5:411 "$W^1\in\mathbb{R}^{d_{in}\times n}$"; TP5:1161 "shapes are $\R^{\fanout \times \fanin}$" | convention, not error | no | do not mention | n/a |
| tp5-9a-9 | TP5 v2 | WD "not μTransferable" vs ImageNet transfer of γ (tp5.md:272) | TP5:257 "regularization (dropout, weight decay, etc)"; TP5:2140 grid for γ | ambiguity (caption defers to caveats) | no | do not mention | n/a |
| tp5-9a-10 | TP5 v2 | "μP Adam" undefined (tp5.md:273) | TP5:1227 "(but is incompatible with $\mu$P Adam)" | ambiguity | no | do not mention | n/a |
| tp5-9a-11 | TP5 v2 | proxy width=124 typo (tp5.md:274) | TP5:2233 (not 2237) "a proxy model with e.g.\ $width = 124$" | our misreading (arbitrary example, nothing contradicts it) | n/a | do not mention | n/a |
| tp5-9a-12 | TP5 v2 | best η at grid edge (tp5.md:275) | TP5:2139 "$z\in \{-5, -4, -3, ..., 4\}$"; TP5:2158 "32.768" | observation, not an error | n/a | do not mention | n/a |
| tp6-9a-1 | TP6 2310.02244 v5 | Adam first-order term should be Θ(η²L), not Θ(η²L⁻¹) (tp6.md:222) | TP6:261 "$\E A_l^2 = … \Theta(L^2)$"; TP6:265 "$= \Theta(\eta^2 L^{-1})$" | typo/slip (contradicts next line's η=Θ(L^{-1/2})) | no | medium | In TP6's linear warm-up, E[(η/√L·A)²] with E A² = Θ(L²) is Θ(η²L), which is what yields the stated η = Θ(L^{-1/2}). |
| tp6-9a-2 | TP6 v5 | log expansion: third term −(1/2L)ΣW², not +(1/L)ΣW² (tp6.md:223) | TP6:279 "$+ \frac{\sum_{l=1}^L (W^l_0)^2}{L}$"; TP6:282 "converge … to … $1$" | genuine error (heuristic section; conclusion unchanged) | no | medium | In the one-neuron log-expansion of x^L_1, the second-order Taylor term is −(1/2L)Σ(W^l_0)² → −1/2 (consistent with the log-normal limit), not +1. |
| tp6-9a-3 | TP6 v5 | SP labelled three ways (tp6.md:224) | TP6:941 "for standard parametrization, we have $\alpha=0,\gamma=1$"; TP6:923 Middle = "$\gamma=0$"; TP6:1995 Middle = "Standard Parametrization with $\gamma = 1$" | inconsistency (figure labels) | no | do not mention | n/a |
| tp6-9a-4 | TP6 v5 | sum over s starts at 1, should be 0 (tp6.md:225) | TP6:376/1301 "$\sum_{s=1}^{t-1}$" vs TP6:333 "$\sum_{s=0}^{t-1}$" | typo | no | do not mention | n/a |
| tp6-9a-5 | TP6 v5 | several index typos (tp6.md:226) | TP6:1657 "$h^l=W^l x^l$"; :1700 "$\sum_{m=1}^l (b^l+c^l)$"; :1832 "$x^{1} =U\xi$"; :1340 vs :1370 | typo | no | do not mention | n/a |
| tp6-9a-6 | TP6 v5 | Def. 7.5 mixes "exist" and "any" (tp6.md:227) | TP6:643 "there exist a training routine, and $t\ge1$, and any $\lambda > 0$" | ambiguity | no | do not mention | n/a |
| tp6-9a-7 | TP6 v5 | Table 1 SGD LR vs footnote (tp6.md:228) | TP6:131 "$\eta$"; TP6:170 "$L^{\alpha-\gamma}$ for SGD" | our misreading (they agree at α=γ=½; no error) | n/a | do not mention | n/a |
| tp6-9a-8 | TP6 v5 | depth range k∈{3..10} vs caption {1..10} (tp6.md:229) | TP6:943 "$k\in \{3,4\dots,10\}$"; TP6:923 "$k\in \{1,2,\dots,10\}$" | inconsistency (minor) | no | do not mention | n/a |
| tp6-9a-9 | TP6 v5 | Claims not proved for nonlinear nets (tp6.md:230) | TP6:596 "we state the results as ``claims'' … ``heuristic'' proofs" | acknowledged by the paper; not an error | n/a | do not mention | n/a |
| tp6-9a-10 | TP6 v5 | "unique" relative to the (α,γ) space (tp6.md:231) | TP6:692 "$\alpha = \gamma = 1/2$ is the unique parametrization that …" | ambiguity/scope | n/a | do not mention | n/a |
| tp6-9a-11 | TP6 v5 | Claim 7.3 first bullet redundant (tp6.md:232) | TP6:663-667 "Consider a stable and nontrivial … faithful at initialization iff $\alpha \geq 1/2$" | ambiguity (redundant, not false) | n/a | do not mention | n/a |
| tp6-ref-DEPTH_MUP | TP6 v5 | `KNOWN_DISAGREEMENTS[("DEPTH_COHERENCE_CLAIMS","DEPTH_MUP","multiplier")]` (references.py:453-462) | TP6:692 (α=γ=½ by feature diversity); TP6:709 layerwise linearisation for α∈[½,1) | differing assumption (desideratum) | n/a | do not mention | n/a |
| spectral-9a-1 | 2310.17813 v2 | natural spectral norm factor inverted: should be √(n/m) (spectral.md:154) | nd:130 "$\nnorm{\mA}_{\tilde{*}} \defeq \frac{\sqrt{m}}{\sqrt{n}} \norm{\mA}_*$"; nd:113 "$\frac{1}{\sqrt{m}} \norm{\vv}_2$" | genuine error | no | high | For A ∈ ℝ^{m×n} between RMS-normed spaces the induced norm is √(n/m)‖A‖_*, the reciprocal of App. E's printed factor; only √(n/m) makes Condition 1′ equivalent to Condition 1. |
| spectral-9a-2 | v2 | wrong claim ref (claim:update for claim:init) (spectral.md:155) | warm:155 "passing forward features … of the correct size (\cref{claim:update})" | typo (cross-ref) | no | do not mention | n/a |
| spectral-9a-3 | v2 | ‖Av‖_*; "large d"; conv caption; column count (spectral.md:156) | prel:39 "$\norm{\mA \vv}_* \le$"; prel:13 "for all sufficiently large $d$"; conv:20 "$n\times \width$" | typo; conv:20 part is our misreading (`\width`=n, macros.sty:189) | no | do not mention | n/a |
| spectral-9a-4 | v2 | "blow up if exceeded" not proved in the cited appendix (spectral.md:157) | warm:273-274 "if any … exceeds … training will blow up … See \cref{sec:formal_theory} for a proof" | ambiguity (proof pointer overstates) | no | do not mention | n/a |
| spectral-9a-5 | v2 | Thm 1 omits "faithful" (spectral.md:158) | tp:76 "unique stable abc-parametrization"; tp:256 "unique stable and faithful abcd"; tp:269 SGD reconciliation | ambiguity | no | do not mention | n/a |
| spectral-9a-6 | v2 | Adam LR scaling not stated (spectral.md:159) | warm:266 "all the above discussion holds for $\Delta \mW_\ell$ calculated from these optimizers"; impl:6 "(SGD) learning rate" | ambiguity (scope) | no | do not mention | n/a |
| spectral-9a-7 | v2 | Claim 1 not covering layer L (spectral.md:160) | warm:78 "which we will assume is the case for all but the final layer" | acknowledged; not an error | n/a | do not mention | n/a |
| spectral-9a-8 | v2 | experiment's μP first layer violates Param. 1 for d<n₀ (spectral.md:161) | aexp:41-45 "To implement \muP{} … $\sigma_1 = \sqrt{\frac{2}{\width_0}}$" | our misreading (experiment is TP5-style μP, labelled μP, not Parametrization 1) | n/a | do not mention | n/a |
| spectral-9a-9 | v2 | NTP η=1 "for middle layers" only for square (spectral.md:162) | comp:59 "which prescribes a learning rate of $\eta_\ell = 1$"; comp:22 (μP subsection) sets equal hidden widths | ambiguity (equal hidden widths implicit in the NTP paragraph) | n/a | do not mention | n/a |
| spectral-9a-10 | v2 | "intialization"; `\width` in labels (spectral.md:163) | warm:90 "Gaussian intialization"; aexp:31 `fig:forwar\width_backwar\width_sranks` | typo (labels are never rendered) | no | do not mention | n/a |
| depthwise-9a-1 | 2309.16620 v2 | (1+e⁻¹) should be (1−e⁻¹) in H₁(τ); y² dropped (depthwise.md:165) | L:1622 ODE with "$[e^{-\tau} + 1 - e^{-1}]$"; L:1626 "$(1+e^{-1})( \tau^2 e^{\tau} - …)$"; L:707 same | genuine error (integration slip, given the printed G₀) | no | medium | Integrating App. D's printed ODE gives the coefficient (1−e⁻¹), not (1+e⁻¹); with the G₀ that solves its own ODE (next row) the one-step kernel is e^τH(0)+2η₀²γ₀²y²e^{1+τ}(τ³/3+τ²/2). |
| depthwise-9a-2 | v2 | G₀ printed does not solve ∂τG₀=−G₀ (depthwise.md:166) | L:1591 "$\partial_\tau G_0(\tau) = - G_0(\tau)$"; L:1593 "$G_0(\tau) = e^{-\tau} + 1 - e^{-1}$"; L:1541 lazy ODE | genuine error | no | medium | In the deep-linear one-step example the backward kernel solving ∂τG₀ = −G₀, G₀(1) = 1 is e^{1−τ}; the printed e^{−τ}+1−e^{−1} does not, and the closed-form H₁ (eq. at L:707) inherits it. |
| depthwise-9a-3 | v2 | ∫₀^τ should be ∫_τ^1 in final g equation; g=g; C_h for C_g (depthwise.md:167) | L:1410 "$\eta_0 \gamma_0 \int_0^\tau d\tau'$"; L:1408 "$g(1,\x,t) +  \int_\tau^1$"; L:1314; L:1252 | typo | no | do not mention | n/a |
| depthwise-9a-4 | v2 | caption epoch 5 vs 9 (depthwise.md:168) | L:877 "(epoch $3$ and $5$)"; L:876 "Epoch 9" | typo | no | do not mention | n/a |
| depthwise-9a-5 | v2 | truncated sentence (depthwise.md:169) | L:843 "For ViTs, we use a patch size" | typo | no | do not mention | n/a |
| depthwise-9a-6 | v2 | cosmetic (depthwise.md:170) | L:1085 "$d\hat{\chi}^\ell … d\hat{\chi}^\ell$" ×4 | typo | no | do not mention | n/a |
| depthwise-9a-7 | v2 | W^{ℓ,K} vs W^{ℓ,0} indexing (depthwise.md:171) | L:1811 "$\W^{\ell,0} \phi(\h^\ell)$"; L:1819 "$\frac{d}{dt} \W^{\ell,K}$" | notation slip | no | do not mention | n/a |
| depthwise-9a-8 | v2 | Fig. 1 constant β=3 unstated (depthwise.md:172) | L:254 "we use $\beta_\ell = 3/\sqrt{L}$ here"; L:122 `..._beta_3.pdf` | ambiguity | no | do not mention | n/a |
| depthwise-9a-9 | v2 | A normalisation switch (depthwise.md:173) | L:1228 "$A^\ell … \leftarrow \frac{\sqrt L}{\eta_0 \gamma_0} \  A^\ell$" | ambiguity (the rescaling is stated) | no | do not mention | n/a |
| depthwise-9a-10 | v2 | α for momentum and depth (depthwise.md:174) | L:1897 "momentum parameter $\alpha$"; L:1948 "$L^{-\alpha}$" | notation | no | do not mention | n/a |
| depthwise-ref-BORDELON | v2 | `KNOWN_DISAGREEMENTS[("DEPTH_COHERENCE_CLAIMS","BORDELON","multiplier")]` (references.py:453-462) | L:453 $1/\sqrt{L}$ branches | differing assumption (desideratum) | n/a | do not mention | n/a |
| dmft-9a-1 | 2205.09653 v3 | discrete-time A,B with u↔r swapped (dmft.md:190) | D:1708 "$\frac{\partial \phi(h^\ell_\mu(t))}{\partial u^\ell_{\alpha}(s)}$"; D:1085 "$\frac{\delta \phi(h^\ell_\mu(t))}{\delta r^\ell_\alpha(s)}$" | typo | no | do not mention | n/a |
| dmft-9a-2 | v3 | "c=2a_ℓ−1" should be c=1−2a_ℓ (dmft.md:191) | D:1738 "$N^{1-c - 2 a_\ell} = \mathcal{O}_N(1)$"; D:1742 "$c = 2a_\ell-1$"; D:1779 "$c + 2a_\ell = 1$" | typo (sign) | no | do not mention | n/a |
| dmft-9a-3 | v3 | NTK "∼ L H⁰" vs (L+1) (dmft.md:192) | D:1842 "$\K^{NTK} \sim L \H^0$"; D:448 "$(L+1) K_{\mu\nu}^x$" | not an error (asymptotic ∼) | n/a | do not mention | n/a |
| dmft-9a-4 | v3 | G^ℓ perturbation indices (dmft.md:193) | D:1857 "$K^x_{\mu\alpha} [\int … \Delta_\alpha(t')][\int … \Delta_\alpha(s')]$" | typo | no | do not mention | n/a |
| dmft-9a-5 | v3 | CNN code applies one fewer hidden conv (dmft.md:194) | D:737 "for l in range(L-1)"; D:748 "for i in range(1,L-1):" | genuine error in the code listing (off by one) | no | do not mention | n/a |
| dmft-9a-6 | v3 | cosmetic (dmft.md:195) | D:1696 "$\frac{\phi(h^L_{\mu}(t))}{\partial r^L_\alpha(s)}$"; D:1650 stray $dt''$ | typo; D:1161/1163 part not an error (explicit redefinition) | no | do not mention | n/a |
| idd-9a-1 | 2512.21075 v3 | main-text NFD boundary uses Σ₀=E[φφ]; should be ⟨x,x′⟩/d (infinite_depth_dynamics.md:137) | train:261-262 "$\mathring\chi^{(i)} \Sigma_0^{(i,k)} G_0^{(i)}$"; prelim:14-15 "$\vh_0 = \frac{1}{\sqrt{d}} \, \mU \vx$"; proofs:2732 "$\frac{\langle x^{(i)},x^{(k)}\rangle}{d}$" | genuine error (main text; appendix right) | no | high | Because h₀ = Ux/√d is not passed through φ, the input-layer kernel in the NFD boundary condition for H₀ is ⟨x⁽ⁱ⁾,x⁽ᵏ⁾⟩/d (as in the appendix), not E[φ(H₀⁽ⁱ⁾)φ(H₀⁽ᵏ⁾)] as in the main-text definition. |
| idd-9a-2 | v3 | c₂√L vs c₂√(TL) (…md:138) | prelim:45 "$c_2\sqrt{L}$"; proofs:71 "$c_2 \sqrt{TL}$" | typo | no | do not mention | n/a |
| idd-9a-3 | v3 | ‖g‖²/N, indices, "\ ell", arepsilon (…md:139) | proofs:151 "$\frac{\|g_{\ell}\|^2}{N}$"; abs:2 "$t_\ell = \ ell/L$"; proofs:3197 "$arepsilon>0$" | typo | no | do not mention | n/a |
| idd-9a-4 | v3 | GIA prop assumes φ′ Lipschitz, proof uses φ′,φ″ bounded (…md:140) | init:118 "Suppose $\phi'$ is Lipschitz continuous"; proofs:755 "Assume $\phi'$ and $\phi''$ are bounded" | gap (hypothesis mismatch; statement not shown false) | no | do not mention | n/a |
| idd-9a-5 | v3 | assumption excludes ReLU used in experiments (…md:141) | train:319 "$\phi'$ … Lipschitz continuous"; exp:25 "width-128 ReLU ResNets" | ambiguity; we overstate (ReLU only in the pre/post-act appendix experiment) | no | do not mention | n/a |
| idd-9a-6 | v3 | caption claims commutativity (…md:142) | init:23 "supporting the commutativity of the width and depth limits" | ambiguity (empirical wording) | no | do not mention | n/a |
| idd-9a-7 | v3 | coupling-rate corollary lacks standalone proof (…md:143) | train:385-390 "$\le C_K L^{-2}$" | gap | no | do not mention | n/a |
| idd-9a-8 | v3 | O(L⁻¹) is squared W₂ (…md:144) | train:374-377 "$W_2(…)^2 + … \le C L^{-1}$" | not an error (note) | n/a | do not mention | n/a |
| idd-9a-9 | v3 | χ̊ defined only in appendix (…md:145) | train:234 "$\mathring\chi^{(i)}$" | not an error (note) | n/a | do not mention | n/a |
| idd-ref-YAO_NFD | v3 | `KNOWN_DISAGREEMENTS[("DEPTH_COHERENCE_CLAIMS","YAO_NFD","multiplier")]` (references.py:453-462) | prelim:11 "$\frac{1}{\sqrt{L n}} \, \mW_{\ell}$" | differing assumption (desideratum) | n/a | do not mention | n/a |
| mhl-9a-1 | 2405.15712 v2 | two SGD first-layer factors disagree; labels swapped (multihead_limits.md:187) | N:247 "$L^{ \frac{1}{2} - \alpha_L}$"; N:1037 "$L^{- \frac{1}{2} - \alpha}$"; N:929 `(L/self.beta)**(-0.5 * (1.0-self.adam_scale))` | genuine error (appendix table; main table and code agree) | no | medium | The appendix SGD first-layer factor L^{−1/2−α} disagrees with the main-text L^{1/2−α_L}; the latter (L^{−1/2} at α_L = 1, as in the released code) is the one consistent with the bulk rate L^{2α_L−1}. |
| mhl-9a-2 | v2 | Adam δA should be Θ(L^{−1+α_L}) (…md:188) | N:1074 "$= \Theta(L^{-1+\alpha_L})$"; N:1094 "$\delta \mA^\ell_{\mh} = \Theta(L^{1-\alpha_L})$" | typo (sign of exponent) | no | do not mention | n/a |
| mhl-9a-3 | v2 | δq ∝ k not q (…md:189) | N:1068 "$\delta \bm q_{\mh}^\ell = … \bm q^{\ell}_{\mh} H^{\ell}$" | typo | no | do not mention | n/a |
| mhl-9a-4 | v2 | query prefactor lacks N^{1−α_A} (…md:190) | N:1703 "$\frac{\beta_0  \eta_0 \gamma_0}{L^{1-\alpha_L} }$" vs N:1699 | typo | no | do not mention | n/a |
| mhl-9a-5 | v2 | W_K,W_Q init retracted in appendix; code keeps stipulation (…md:191) | N:215 "have entries of size $\Theta(N^{1-\alpha_{\mA}})$"; N:1380 "as we originally stipulated" | acknowledged inconsistency (paper self-corrects; coincide at α_A=1) | no | do not mention | n/a |
| mhl-9a-6 | v2 | α_N undefined (…md:192) | N:1097 "$\alpha_{N} \in [\frac{1}{2},1]$" | typo | no | do not mention | n/a |
| mhl-9a-7 | v2 | cosmetic indexing (…md:193) | N:1728 "$g^{\ell}_{\ms}(\x,t) = g^{\ell}_{\ms}(\x,t) +$" | typo | no | do not mention | n/a |
| mhl-9a-8 | v2 | caption attributes to α_A=1, text to α_L=1 (…md:194) | N:405 "for $\alpha_{\mA} = 1$ due to suppression of Brownian motion"; N:381 "for $\alpha_L = 1$ this term disappears" | typo (caption) | no | do not mention | n/a |
| mhl-9a-9 | v2 | α_A=½ table vs gradient-stability (…md:196) | N:1113 "The choice $\alpha_{\mA}= \frac{1}{2}$ … enabling learning"; N:274 "any well defined $N \to \infty$ limit of SGD requires $\alpha_{\mA} = 1$" | acknowledged by the paper (heuristic table vs App. analysis); not an error | n/a | do not mention | n/a |
| prm-9a-1 | 2003.05437 v1 | ‖Z_i‖ should be ‖Z_{i−1}‖ (products_random_matrices.md:59) | PRM:1059 "$\triplenorm{ \mtx{Z}_i }_{p,q}$" | typo | no | do not mention | n/a |
| prm-9a-2 | v1 | σ_i² should be σ_k² in the sum (…md:61) | PRM:1155 "$\sum_{k=1}^{i-1} \cnst{C}_p  \sigma_i^2$" | typo | no | do not mention | n/a |
| prm-9a-3 | v1 | missing square on ‖Z_{i−1}‖ (…md:63) | PRM:1927 "$m_i^2 \triplenorm{ \mtx{Z}_{i-1} }_{p,q}$" | typo | no | do not mention | n/a |

Counts (73 rows):
- Genuine error, 10: tp5-9a-5, -6, -7; tp6-9a-2; spectral-9a-1; depthwise-9a-1, -2; dmft-9a-5; idd-9a-1; mhl-9a-1.
- Typo or notation slip, 33.
- Differing assumption or convention, 4: tp5-9a-8 and the three `DEPTH_COHERENCE_CLAIMS` refs.
- Ambiguity, gap or acknowledged by the paper, 19.
- Our misreading, 3: tp5-9a-11, tp6-9a-7, spectral-9a-8. The conv:20 clause of spectral-9a-3 is a fourth, partial one.
- Not an error (note), 4.

Safety:
- High, 2: spectral-9a-1, idd-9a-1.
- Medium, 9: tp5-9a-1, -2, -5, -7; tp6-9a-1, -2; depthwise-9a-1, -2; mhl-9a-1.
- Do not mention, 62.

No item is fixed in a later version, because every cited version is the latest.

## Corrections to our files

- `docs/papers/tp5.md:268` (9a-5): drop "output weights … ε = 1/n (too small by n)" as a fault. An ε smaller than the
  gradient is the negligible-ε regime TP5 assumes, so it is harmless. The error is only input weights and biases (Θ(1) ε
  against Θ(1/n) gradients), in every table. Also add that TP5 scopes this paragraph ("All of our derivations here assume ε
  is negligible", TP5:1255).
- `docs/papers/tp5.md:274` (9a-11): the line is TP5:2233, not 2237, and "width = 124" is an arbitrary example with nothing
  contradicting it. Delete the item.
- `docs/papers/tp5.md:269` (9a-6): keep it as SUSPECTED but mark it an aside. The paper's parenthetical may intend Table 3's
  separate output LR; by its own heuristic no output scaling is needed in any of Tables 3, 8 or 9.
- `docs/papers/tp6.md:228` (9a-7): there is no inconsistency. Table 1 (SGD η, Adam η/√L) equals the footnote's L^{α−γ} /
  L^{−γ} at α = γ = ½. Delete it or mark it "checked, consistent".
- `docs/papers/tp6.md:230` (9a-9): say that the paper itself calls Claims 7.1-7.6 heuristic (TP6:596 "we state the results
  as ``claims'' … ``heuristic'' proofs"). It is an acknowledged scope, not a gap we found. Only the abstract's "identify a
  unique optimal parametrization" is unhedged.
- `docs/papers/spectral.md:156` (9a-3): "[conv:20] writes n×\width where it means n×n" is a misreading. `\width` is defined
  as `n` (macros.sty:189), so it renders as n × n. Remove that clause. The `\width` in labels (9a-10) is never rendered, so
  it is not a reader-visible typo.
- `docs/papers/spectral.md:161` (9a-8): the experiment is labelled μP, not "Parametrization 1". Its σ₁ = √(2/n₀) is TP5
  Table 3 μP with the input dimension treated as fixed. This is not a violation; at most the text could note that it
  differs from Parametrization 1 for d < n₀.
- `docs/papers/spectral.md:162` (9a-9): the μP comparison just above sets n₁ = … = n_{L−1} (comp:22). Under that setting
  η_ℓ = 1 for middle layers is right, so this is an implicit assumption, not an error. Downgrade it to an imprecision.
- `docs/papers/infinite_depth_dynamics.md:141` (9a-5): ReLU appears only in the appendix pre/post-activation experiment
  (exp:25) and in Prop. `prop:post-act`, which does not use `assmp:eigenvalue`. "the activation named for experiments"
  overstates it. Keep only "the activation in Figs. 1-3 is not stated".
- `docs/papers/multihead_limits.md:191,196` (9a-5, 9a-9): the paper flags both itself (N:1380 "as we originally
  stipulated"; N:274 and N:1380 "not visible from a simple heuristic analysis"). Reclassify both as acknowledged
  inconsistencies, not paper errors. 9a-5's "VERIFIED" should not read as "paper error".
- `docs/papers/dmft.md:195` (9a-6): D:1161 → D:1163 is an explicit, announced redefinition ("We redefine
  $\B^\ell \to …$"), not a slip. Drop that clause.
- `docs/papers/depthwise.md:165-166` (9a-1/2): state the fully corrected result. With the G₀ = e^{1−τ} that solves its own
  ODE, H₁(τ) = e^τH₁(0) + 2η₀²γ₀²y²e^{1+τ}(τ³/3 + τ²/2). The (1−e⁻¹) correction of item 1 is only conditional on the
  wrong G₀. Note that whether Fig. `fig:theory_verify` plots the printed formula cannot be checked from the TeX.

## Top 3 most mentionable

**1. spectral-9a-1: natural spectral norm inverted** (high). App. E defines the dense natural ℓ²-norm as
‖v‖~₂ = ‖v‖₂/√m for v ∈ ℝ^m (nd:111-113), and the natural spectral norm as "the induced spectral norm" (nd:123-125). It then
prints, for A ∈ ℝ^{m×n} with dense input and output, ‖A‖~* = (√m/√n)‖A‖* (nd:128-130). The induced norm is
sup_v (‖Av‖₂/√m)/(‖v‖₂/√n) = √(n/m)·‖A‖*. Counterexample: m = 1, A = e₁ᵀ ∈ ℝ^{1×n}, v = e₁. Then ‖A‖* = 1, the induced
ratio is 1/(1/√n) = √n = √(n/m)‖A‖*, and the printed formula gives 1/√n. The paper's own simplification needs the corrected
factor. Condition 1′ (nd:150-159) asks ‖W_ℓ‖~* = Θ(1), which is meant to equal Condition 1, ‖W_ℓ‖* = Θ(√(n_ℓ/n_{ℓ−1}))
(intro:41). With m = n_ℓ and n = n_{ℓ−1}, √(n/m)·√(n_ℓ/n_{ℓ−1}) = 1, while the printed factor gives n_ℓ/n_{ℓ−1} ≠ Θ(1)
for rectangular layers. This is an isolated typo-level inversion in an appendix. The main-text Condition 1 and
Parametrization 1 are correct.

**2. idd-9a-1: wrong first-layer kernel in the main-text NFD boundary condition** (high). The model is
h₀ = Ux/√d, h_ℓ = h_{ℓ−1} + (Ln)^{−1/2}W_ℓφ(h_{ℓ−1}), f = vᵀh_L/n, with η = η_c n (prelim:8-15, 26). One SGD step on U gives
ΔU = −η χ ∂f/∂h₀ · xᵀ/√d. With ∂f/∂h₀ = g₀/n this is −η_c χ g₀xᵀ/√d, so Δh₀⁽ᵏ⁾ = ΔU x⁽ᵏ⁾/√d = −η_c χ g₀ ⟨x,x⁽ᵏ⁾⟩/d. The
coefficient is the input inner product, because h₀ involves no φ. The main-text Definition `def:nfd` boundary
(train:254-263) uses Σ₀^{(i,k)} := E[φ(H₀⁽ⁱ⁾)φ(H₀⁽ᵏ⁾)] (train:276-279). The appendix uses ⟨x⁽ⁱ⁾,x⁽ᵏ⁾⟩/d in the same place
(proofs:2442, 2501, 2732, 2910, 2963). So the appendix is right and the main-text definition, which a reader would
implement, is wrong. These are the same sizes of objects, so nothing fails to typecheck. The difference is material
whenever E[φ(H)φ(H′)] ≠ ⟨x,x′⟩/d, which holds for tanh as well as ReLU.

**3. tp5-9a-5: ε rule wrong for input weights and biases** (medium). TP5 (TP5:1255-1256): "All of our derivations here
assume ε is negligible … If it is set to a non-negligible number, then it needs to be scaled, for all parameters, like
1/fan_in² if it is added before the square root, or like 1/fan_in if it is added after." For input weights fan_in is
Θ(1) in width (TP5:2512, "since fan_in = Θ(1) here"), and so is it for biases (fan_in = 1, TP5:434). So the rule gives a
width-independent ε. The paper's own derivation gives these parameters gradients with Θ(1/n) coordinates (TP5:2513: "the
gradient of W has Θ(1/n)-coordinates"; biases "follow the same reasoning", TP5:2517). With ε ≫ |g|, Adam's update
g/(√v+ε) ≈ g/ε is Θ(1/n) per unit LR rather than Θ(1), so a non-negligible ε of fixed size makes the input layer stop
learning as n grows. A width-consistent ε must track the gradient size, Θ(1/n). The hidden-weight entry (ε ∝ 1/n) is
right. For output weights the rule gives 1/n against Θ(1) gradients under Table 3, which is harmless (negligible), and is
exactly right under Table 8's 1/fan_in multiplier. The mismatch for input weights and biases holds in Tables 3, 8 and 9
(in Table 9 the input gradient is n^{−1/2}). The rule is outside TP5's derivations by its own statement, and
Complete(d)P already reports a related embedding-ε correction. A footnote should present this as a refinement of an
explicitly heuristic rule. Runner-up: depthwise-9a-2 (G₀ = e^{−τ}+1−e^{−1} does not solve ∂τG₀ = −G₀, L:1591-1593).
