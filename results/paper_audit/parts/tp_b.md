# Paper-error audit, cluster `tp_b` (TP3, TP4, TP4b)

Sources fetched (gzip tar, TeX, read only): TP3 arXiv 2009.10685v3, TP4 2011.14522v3, TP4b 2308.01814v2, under
`references/arxiv/<id>vN/x/`. The cited version is the latest for all three (abs pages list v1-v3, v1-v3, v1-v2), so
"Fixed in latest?" is "no" throughout. No published erratum found. File codes: TP3 `N` NetsorT2, `A` advancedNetsorT,
`G` Generalized_GP4A_NTK4A, `FP` FIPProof, `F` FreeIndependence, `MP3` MarchenkoPastur, `J` NNjacobian, `P` proofs,
`S` semicircleLaw, `R` RMTBackground, `X` extraTheorems; TP4 `T4` TP4.tex, `MP` mainproofs.tex; TP4b `T4b` TP4b.tex.
Record locations: master `docs/papers/{tp3,tp4,tp4b}.md` §9a; PR branches `tp3b-cor-rmt` (#411), `tp3b-cls-exp` (#408),
`tp3b-cls-an` (#419), `tp3b-dich-pr` (#417), `tp3b-dich-exec` (#428), `tp3b-g10ng` (#413), `tp3b-mu` (#414).
`tests/references.py` has no TP3/TP4/TP4b entry; `docs/findings*.md` has one (NoRS, = tp3-9a-15); no master Lean
claim names one of these papers as wrong. #415 concerns TP1/TP2/TP2b only (out of cluster). #419 claims no TP4 error
(it withdrew its §9a-20 boundary "correction"); nothing to audit there.

Classes: GE genuine error, TY typo/notation slip, DA differing assumption/convention, AM ambiguity, MR our misreading.

## Table

| ID | Paper (versions) | Our claim (where) | Source quote (file:line) | Class | Fixed? | Safety | Footnote sentence |
|---|---|---|---|---|---|---|---|
| tp3-9a-1 | TP3 (v3) | input-layer variance printed /d, /n, /m (tp3.md 9a-1) | N:60 `\Gaus(0, \|\xi\|^2/d)`; N:71 `\Gaus(0, \|\xi\|^2/n)`; N:63 `\xi_i^\trsp \xi_j / m` | TY | no | do not mention | Example 2 writes the first-layer variance as ‖ξ‖²/n and ‖ξ‖²/m where ‖ξ‖²/d is meant. |
| tp3-9a-2 | TP3 (v3) | `W(x+y)` for `W(y+z)` | N:218 `\partial Z^x/\partial \Zhat^{W(x+y)} = 0` | TY | no | do not mention | A remark writes W(x+y) for W(y+z). |
| tp3-9a-3 | TP3 (v3) | NETSOR⊤⁺ theorems say "Fix a NETSOR⊤ program"; φ^x for φ^c | A:145, A:367, A:384 `Fix a \netsort{} program`; A:142 `\varphi^{x}(...;\bigtheta^{c})` | TY | no | do not mention | Three NETSOR⊤⁺ theorem statements say NETSOR⊤. |
| tp3-9a-4 | TP3 (v3) | GIA example: "=1" vs "=2" | G:50 `\EV dx_{\alpha}^{1}=2\EV x_{\alpha}^{1}=1`; G:41 `x^{1}=W^{1}\xi+1`, ξ=0; G:56 mean 2 | TY | no | do not mention | With x¹ = 1 the stated expectation is 2, as the paper's own computation finds. |
| tp3-9a-5 | TP3 (v3) | `g^2=W^T g^2` | FP:230-231 `g^{2} =W^{\trsp}g^{2}`, `g^{3} =W^{\trsp}g^{3}` | TY | no | do not mention | Indices should be g²=Wᵀg¹, g³=Wᵀg². |
| tp3-9a-6 | TP3 (v3) | spurious middle term; "by something?"; missing 1/n | FP:277 `\EV Z^{v^{i}}R =\EV Z^{v^{i-1}}=\EV ...`; FP:267 `by something?`; FP:257 `v^{\trsp}v^{t}\asto` | TY | no | do not mention | Draft remnants in the FIP proof. |
| tp3-9a-7 (+PR411) | TP3 (v3) | MP moments divided by n, must be m | MP3:27 `\frac{1}{n}\tr\left(AA^{\trsp}\right)^{k}\to\EV_{\lambda\sim\mump}\lambda^{k}`; MP3:13 A∈R^{m×n}, N(0,1/n); MP3:62 first moment `=1` | TY | no | medium | The moment method for the m×m Wishart matrix AAᵀ needs (1/m)tr; with the printed (1/n) the first moment is m/n, not 1. |
| tp3-9a-8 | TP3 (v3) | α undefined, = ρ | MP3:153 `\alpha^{k}(1+\alpha)^{r-1-2k}` after MP3:149 `(1+\rho+\lambda\sqrt{\rho})^{r-1}` | TY | no | do not mention | Expanding MP3:149 gives α = ρ. |
| tp3-9a-9 (+PR411) | TP3 (v3) | Jacobian theorem drops a square | J:79 `\mu_{\phi'(Z^{h^{1}})}\boxtimes\cdots`; J:81 `the distribution of the random variable $\phi'(Z^{h^{l}})$`; J:52 `\Spec{(D^{1})^{2}}` | GE | no | high | Since JᵀJ contains each gate D^l twice, the limit spectrum involves the law of φ′(Z)², not φ′(Z); the two coincide for ReLU but not, e.g., for tanh or φ(z)=2z. |
| tp3-9a-10 | TP3 (v3) | undefined Y; duplicate label | P:245 `P^{+\trsp} P^\trsp YQ^+`; P:572, P:772 same `\label{lemma:projectionCorrelation}` | TY | no | do not mention | Y should be the conditioning value Z. |
| tp3-9a-11 | TP3 (v3) | small typos | S:144 `Z^{Z^t}`; R:36 `\int x^n`; R:22 `\tr A^{r}\to`; J:86 `h^L-1`; X:40 `\phi(...) \le C(...)` | TY | no | do not mention | Minor typos. |
| tp3-9a-12 | TP3 (v3) | NoRS case 2: rescales h⁰ not ĥ⁰ | P:3932 `h^{1}\defeq h^{0}/\frac{\|\hat{h}^{0}\|^{2}}{n}` and `g=...=A(\frac{\|\hat{h}^{0}\|^{2}}{n}h^{1}+\Pi h^{0}+\Delta h)` | TY | no | do not mention | The identity requires h¹ ∝ ĥ⁰; as printed it double-counts Πh⁰. |
| tp3-9a-13 | TP3 (v3) | norm should use √c | same line; IH `Orthogonal` needs ‖v‖=√n (P:3926) | TY (suspected, correct) | no | do not mention | Keeping the √n normalisation needs ĥ⁰/(‖ĥ⁰‖/√n). |
| tp3-9a-14 | TP3 (v3) | quantifier ambiguity | FP:66 `If $\EV Z^{v}Z^{x}=\EV Z^{v}\hat{Z}^{y}=0$ for every $x,y\in\pi_{1}$ with $y=Wx$ or ...` | AM | no | do not mention | Presentation only. |
| tp3-9a-12b | TP3 (v3) | VarDim ZMatMul /n vs setup /m | A:328 `W_{\alpha\beta}\sim\Gaus(0,\sigma_{W}^{2}/n)`; A:314 `\Gaus(0,\sigma_{W}^{2}/m)` | TY | no | do not mention | Variance normaliser inconsistent between setup and rule. |
| tp3-9a-15 = tp3-find-1 | TP3 (v3) | NoRS proof gap: lemma asserted, not proved (tp3.md 9a-15; findings_log 2026-10-31) | P:3949 `$A\Delta h$ has vanishing moments.`; proof P:3952-3959: coefficient `\sigma_{A}^{2}\EV\partial Z^{\Delta h}/\partial Z^{\bar{v}^{j}}<\infty` | AM (proof gap) | no | do not mention | The lemma has a four-line proof sketch whose conditioning on the vanishing set is not justified; the theorem is believed true. |
| tp3-9a-16 | TP3 (v3) | PC / PL NETSOR⊤⁺ Master Thm part (1) false with discontinuous bounded ψ | A:76-81 `any polynomially-bounded $\psi$ ... \asto\EV\psi(Z^{h^{1}},...)`; A:150-153 ψ parameter-controlled | GE | no | medium | With scalars, a G-var can differ from another by a vanishing factor (1+θ), so a bounded discontinuous test such as 1{x≠y} averages to 1 while its limit is 0; the theorem needs continuous (e.g. pseudo-Lipschitz) tests, as TP4 Thm 7.4 states. |
| tp3-PR411-17 | TP3 (v3) | independent diagonal groups are not asymptotically free | J:67-69 `for any mutually independent partition ... the random diagonal matrix collections ... are asymptotically free.` | GE | no | high | Diagonal matrices commute, so independent non-constant diagonal groups are classically independent (joint moments factor), never free; only the weights' freeness from the diagonals holds. |
| tp3-PR411-18 | TP3 (v3) | gate at a zero-variance atom | J:75-76 `$\phi'$ is a function that agrees with this derivative almost everywhere` | AM | no | do not mention | When a preactivation is exactly 0 (e.g. ξ=0) the theorem depends on the chosen representative φ′(0). |
| tp3-PR411-19 | TP3 (v3) | identity φ recovers MP only at L=2 | J:85 `When $\phi$ is identity, \cref{thm:JacSVMLP} just recovers the Marchenko-Pastur Law.` | AM (imprecision) | no | do not mention | For L≥3 the identity case gives MP^{⊠(L−1)}, a free-product law, not a single MP law. |
| tp4-9a-1 (+PR408) | TP4 (v3) | single-layer reading of `stmt:SGDsymmetry` false | T4:664 `$f_t(\xi)$ stays fixed ... if we set $a_{l}\gets a_{l}+\theta,\ b_{l}\gets b_{l}-\theta,\ c\gets c-2\theta$.` | AM | no | do not mention | With one global c, the shift is an identity only when applied to every layer at once, which is how the paper uses it (T4:500). |
| tp4-9a-2 | TP4 (v3) | output bias b=0 vs "b_W always 1/2" | T4:1927 `$a_{b^{L+1}} = b_{b^{L+1}} = 0$`; T4:1932 `$b_W$ is always $1/2$`; T4:1935 `output bias, then $a_W$ should be 0` | TY (internal inconsistency) | no | do not mention | The two descriptions of the output bias differ only in its initial scale (Θ(1) vs Θ(n^-1/2)). |
| tp4-9a-3 | TP4 (v3) | σ-gelu limits "converge to 0" false for three of five | MP:978-981 `\EV(\phi^{2})''(Z),\EV(\phi^{2})''(Z)\phi'(Z)^{2},...,\EV\phi''(Z)^{2}>0, and they converge to $0$ as $\sigma\to0$` | GE (lemma; theorem conclusion survives) | no | medium | As σ→0, E(φ²)″ and E(φ²)″φ′² tend to 1 and Eφ″² diverges like 1/σ (re-derived analytically and by quadrature); the signs used later are right. |
| tp4-9a-4 | TP4 (v3) | missing factor 3 | MP:1019 `\partial_{\eta}^{3}\mathring{f}_{1}(\xi_{0})=-\left(...\right)` | TY | no | do not mention | ∂³_η[ηg(η)] at 0 is 3g″(0); the sign argument is unaffected. |
| tp4-9a-5 | TP4 (v3) | sign typo in dx | T4:1196 `\widetilde{W}d\bar{h}_{1}-\Delta W_1^\trsp d\bar{h}_{1}`; T4:1133 `(\widetilde{W}+\Delta W_t^{\trsp})` | TY | no | do not mention | Intermediate minus should be plus; final expression correct. |
| tp4-9a-6 | TP4 (v3) | Word2Vec loss cases swapped vs update | T4:1760-1761 `\log(1-\sigma(...)) & \tau=i`; T4:2214 update `+\frac{\eta}{\|J\|}\Phi^{\hat{\tau}}(1-\sigma(...)) & \tau=i` | TY | no | do not mention | The printed update is ascent on log σ for the positive target, the standard Word2Vec objective. |
| tp4-9a-7 | TP4 (v3) | test set D vs D′ | T4:1659 `accuracy of $\theta'$ on the test set $\mathcal D$` | TY | no | do not mention | Typo. |
| tp4-9a-8 | TP4 (v3) | "<0" for "→0" | MP:723 `n^{-r}\cdot n\theta_{L+1}<0$ since $r>0$` | TY | no | do not mention | Typo. |
| tp4-9a-9 | TP4 (v3) | h for dh | MP:357 `\frac{1}{n}h_{t-1}^{l}x_{t-1}^{l-1\trsp}`; MP:361 | TY | no | do not mention | Typo. |
| tp4-9a-10 | TP4 (v3) | Z^{V_0} vs Z^{nV_0} | T4:1361, 1365 `Z^{V_0}`; T4:1089, 1261 `Z^{nV_0}` | TY | no | do not mention | Notation slip. |
| tp4-9a-11 | TP4 (v3) | undefined m | MP:661 `\phi'(Z^{h_{0}^{m+1}(\xi)})` in Σ^{0l} | TY | no | do not mention | m should be 0. |
| tp4-9a-12 | TP4 (v3) | `f̊_t → 0` contradicts δf̊_t≠0 | MP:781 `$\mathring f_t(\xi) \asto 0$ and $\del\mathring{f}_{t}(\xi)=-\eta\mathring{\chi}_{t-1}\Sigma^{LL}$` | TY | no | do not mention | Presumably f₀ → 0 is meant. |
| tp4-9a-13 | TP4 (v3) | γ^l for γ^{l−1} | MP:884-885 matrix entry `\partial_{\eta}\gamma^{l}(\eta)` | TY | no | do not mention | Typo. |
| tp4-9a-14 | TP4 (v3) | proofs under extra simplifying assumptions | MP:296 `For clarity of the proof, we will assume $a_{L+1}+b_{L+1}\le2a_{L+1}+c$ ... can be dealt with similarly`; MP:408 `assume $a_{L+1}+b_{L+1}>1/2$`; MP:305 `d=1` | AM (proof by "similarly") | no | do not mention | Stated proof simplifications; #419's Lean proof finds Thm 3.3 true as printed. |
| tp4-9a-15 | TP4 (v3) | SP c=0 in intro vs c=1 in Table | T4:296 `$c=0$. However, we shall see that $c$ is too small`; Table T4:642 `SP (w/ LR $\f 1 n$)` | DA | no | do not mention | The intro gives default SP; the table gives SP at its largest stable rate. Not an error. |
| tp4-9a-16 | TP4 (v3) | UP_r b_l range unstated | T4:2536 `a_{L+1}=1/2;\quad b_{l}=1/2-r;\quad c=0` | AM | no | do not mention | Clearly all l∈[L+1]; trivial. |
| tp4-PR408-17 | TP4 (v3) | "unique" omits "modulo symmetry" | T4:1012 `$\mu$P is the unique stable abc-parametrization with this property.`; cf. T4:2524, 2532 `unique (modulo \cref{stmt:SGDsymmetry})` | TY (omitted qualifier) | no | do not mention | The sibling theorems state the modulo explicitly; it is implied here. |
| tp4-PR408-18 | TP4 (v3) | SP Table at L=1: r=3/2, not 1/2 | T4:646 SP `$r$ & ... & $\nicefrac 1 2$`; T4:681 `\min_{l=1}^{L}\left[2a_{l}+\ind(l=1)\right]` | AM (table valid for L≥2) | no | do not mention | The table's SP r = 1/2 holds for L≥2; at L=1 def:rMain gives 3/2. |
| tp4-PR408-19 | TP4 (v3) | nontrivial set lies on L+1 facets, not two | T4:2510 `the nontrivial parametrizations reside in two facets of the stable polyhedron.` | AM (loose, "Rough Sketch" section) | no | do not mention | The tight set a+b+r=1 is a union of L facets (one per hidden layer attaining the min in r) plus the update facet; two only at L=1 or on the uniform slice. |
| tp4b-9a-1 (+PR414,PR417) | TP4b (v2) | Lemma 3.1.5 false | T4b:3281-3291 `If $F,G$ preserve positivity and are nonnegative, then $\EV F(X)G(Y)>0$ for any nonzero random variables $X,Y$ with $\EV XY\ge0$.`; proof T4b:3296 `Obviously, $\EV XY\ge0$ implies there is nonzero probability that both $X$ and $Y$ ... are positive` | GE | no | high | The lemma fails already for X = Y = −1 (or centred examples), since EXY ≥ 0 does not force joint positivity; it holds for centred jointly Gaussian pairs, but the proof of Thm 3.1.3 applies it to non-Gaussian pairs, leaving a gap. |
| tp4b-9a-2 | TP4b (v2) | gelu violates Assumption 2.8.2 | T4b:1403 `$\phi$ and $\phi'$ are nonnegative`; T4b:1419 `satisfied by typical smooth versions of relu like gelu and its powers` | GE | no | high | GELU takes negative values (and has negative slope below ≈ −0.75), so the dichotomy theorems' assumption excludes it; softplus-type smooth ReLUs satisfy it. |
| tp4b-9a-3 | TP4b (v2) | SP+Adam at c=1 not stable by the paper's Thm 2.8.12 | T4b:627 `SP's largest stable learning rate is $\Theta(1/n)$, so ... ($c_l = 1$ for every $l$), SP is actually in the feature learning regime`; T4b:1540 `a_{L+1} + b_{L+1} + r \ge 1` | GE (internal inconsistency) | no | medium | With SP's b_{L+1}=1/2 and c=1, r=0 and a+b+r=1/2<1, so the paper's own stability theorem rejects it (W₀^{L+1}Δx^L grows like √n); stability needs c ≥ 3/2, which gives r>0. |
| tp4b-9a-4 (+PR417) | TP4b (v2) | UP_s "r_{L+1}=1" should be 0 | T4b:1748 `$r_l = s$ for all $l =1,\ldots,L$ and $r_{L+1}=1$` | TY | no | do not mention | Under Defn 2.8.5 μP and NTP both have r_{L+1}=0. |
| tp4b-9a-5 | TP4b (v2) | typos in Thm 3.1.3 proof (h̃ from x; dh^l; W^l; e_l reused) | T4b:3201 `\ket{\tilde{h}_{1}^{l}}\defeq\lim\ket{x_{1}^{l}}/\eta^{e_{l}}`; T4b:3207 `\Qketdbra{dh_{0}^{l}}{}{x_{0}^{l}}`, `\ket{W_{0}^{l}\tilde{x}_{1}^{l}}` | TY | no | do not mention | Index and symbol slips in a proof. |
| tp4b-9a-6 | TP4b (v2) | n^{a_L+b_L} for n^{a_{L+1}+b_{L+1}} | T4b:646 `n^{a_{L}+b_{L}}\nabla_{\hh_{t}^{l}}\ff_{t}` | TY | no | do not mention | Typo. |
| tp4b-9a-7 / -18 | TP4b (v2) | undefined l in ψ arity | T4b:1034 `\psi: \R^{\|\xx\|(r+1)+l} \to \R` | TY | no | do not mention | l is \|c\|. (Items 7 and 18 duplicate.) |
| tp4b-9a-8 | TP4b (v2) | xxᵀ vs xᵀx | T4b:1631 `\xx_{t}^{l}\xx_{t}^{l\trsp}/n-\xx_{0}^{l\trsp}\xx_{0}^{l}/n` | TY | no | do not mention | Typo. |
| tp4b-9a-9 | TP4b (v2) | proofs omitted | e.g. Remark 2.8.6, Thms 2.9.19/2.9.25 | AM (gap, not error) | no | do not mention | Not an error. |
| tp4b-9a-10 | TP4b (v2) | unbalanced bra-ket | T4b:832 | TY | no | do not mention | Presentation. |
| tp4b-9a-12 | TP4b (v2) | L−1 for l−1 | T4b:3397 `\braket{d\hh^{L-1}}{\del\hh_{t}^{L-1}}` | TY | no | do not mention | Typo. |
| tp4b-9a-13 | TP4b (v2) | `min r_l` for `min r_m` | T4b:1437 `r_{\le l} \defeq \min_{m=1}^l r_l` | TY | no | do not mention | Typo. |
| tp4b-9a-14 | TP4b (v2) | n^{-b_l} for n^{1-b_l} | T4b:2565 `(in fact, $\nu / n^{-b_l} \to 1$)` | TY | no | do not mention | Typo. |
| tp4b-9a-15 | TP4b (v2) | `∈R` for `∈R^d` | T4b:986 `\xxi^{\trsp}}\in\R` vs T4b:964 `\in\R^d` | TY | no | do not mention | Typo. |
| tp4b-9a-16 | TP4b (v2) | y_α ψ₀ for d^x y_α ψ₀ | T4b:1962 `d^{x\|y} \xx_\alpha := y_\alpha \ppsi_0(\xx_\alpha; \cc)` vs T4b:1928 | TY | no | do not mention | Typo. |
| tp4b-9a-17 | TP4b (v2) | faithfulness over l∈[L] vs L+1 used | T4b:1500 `for every $l \in [L]$`; T4b:1525 `d_{L+1}=a_{L+1}` | TY | no | do not mention | Range slip. |
| tp4b-PR417-19 | TP4b (v2) | faithfulness quantifier over routines implicit | T4b:1499-1500 `the input to $Q_{_{t}}^{l}$ is $\Theta(1)$` | AM | no | do not mention | A zero-loss routine gives zero gradients; the definition needs "for some routine". |
| tp4b-PR417-20 | TP4b (v2) | f₀ = O(1) a.s. fails for NTP | T4b:1484 `\ff_{0}=O(1)`; T4b:417-420 Θ/O hold `almost surely ... for sufficiently large $n$` | AM (definition vs coupling) | no | do not mention | A nondegenerate Gaussian f₀ is tight but not a.s. eventually bounded under independent (and, by the LIL, nested) width couplings; tightness is the intended notion. |
| tp4b-PR417-21 (+PR428) | TP4b (v2) | operator cannot depend on f_t alone across routines | T4b:1593 `there exists a function $\calK: \R^{\NN} \to \R^\NN$ ... such that for all training routines` | AM | no | do not mention | Read literally, one logit-only K must serve all losses, which even NTP fails; K must also see the error signal. |
| tp4b-PR417-22 (+PR428) | TP4b (v2) | resonant slopes can agree | T4b:3259-3262 `one can calculate \braket{\widehat{W}_{0}^{L+1}}{\tilde{x}_{1}^{L}} \ne \partial_\eta \braket{...}\|_{\eta=0}` | GE (proof step; theorem not refuted) | no | do not mention | The asserted slope inequality can fail (shifted softplus); the dichotomy still holds in that example, but the resonant case is unproved. |
| tp4b-PR417-23 | TP4b (v2) | NT-with-decay formula omits decay of f₀ | T4b:2387 `\mathring{\ff}_{t+1} - \mathring{\ff}_{0}&= -\eta \sum_{s=0}^t ...` | GE | no | medium | Decoupled weight decay shrinks the initial function too, so the left side should be measured against the decayed initial function, not f̊₀. |
| tp4b-PR417-24 | TP4b (v2) | update clipping uses min, never clips | T4b:2414 `$\nu \gets \min(\nu, \theta^l)$`; T4b:2411 update `\nu^{-1} Q`; T4b:2536, 2541 `\XX / \min(\theta_0, \|\XX\|)` | GE | no | high | Dividing the update by min(‖Q‖, θ) normalises small updates to unit norm and amplifies large ones to ‖Q‖/θ; clipping needs division by max(1, ‖Q‖/θ). |
| tp4b-PR417-25 | TP4b (v2) | decay missing at input layer; Q_t for Q_s | T4b:2369-2372 `\xxi^{\trsp}\xxi$ when $l=1` vs `(1-\lambda)^{s+t}` at T4b:2373; T4b:2389 `interpret the bar as $Q_t^l$` | TY | no | do not mention | Inconsistent decay factors and summand index. |
| tp4b-PR428-26 | TP4b (v2) | large-rate power ignores δ at inactive layers | T4b:3195-3197 `Let $e_{l}=s_{\sigma},$ where $\sigma=\sum_{\ell=1}^{l}\ind(r_{\ell}=0)$`; T4b:3214 `\relu^{\delta}(...) & \text{otherwise}` | GE (proof step) | no | do not mention | The proof's own recursion multiplies the power by δ at every layer above the first active one, so the exponent is Σ_{r_l=0} δ^{L−l+1}; this matters only for δ≠1 and leaves the non-resonant conclusion intact. |
| tp4b-PR413-27 | TP4b (v2) | Lemma 4.9.3 scope ambiguity | T4b:5486 `and any scalar $c$ of the program,`; T4b:5490 `\EV \left\|\partial^\PP c \right\|^p = O(n^{-p})` | AM | no | do not mention | Whether partials are taken with initial scalars fixed is unstated. |
| tp4b-PR414-28 | TP4b (v2) | scalar μ-update omits error contraction | T4b:2232 `\mathring c_{t+1} &= \mathring c_t - \eta \overline{\db \mathring c_t}` vs T4b:2229 `\overline{\ket{\db v_{t}} \cdot \mathring{\cchi}_{t}}` | TY (omitted factor) | no | do not mention | The scalar update should contract d c with the errors χ̊_t, as the vector update does. |
| tp4b-PR414-29 | TP4b (v2) | √v+ε does satisfy the smoothness assumption | T4b:480-481 `\cref{eqn:Qexample} is differentiable at $v = 0$, satisfying our smoothness assumption ... while the alternative is not.`; T4b:678 `$Q^l_t$ ... are pseudo-Lipschitz` | GE (minor) | no | medium | Assumption 2.3.2 asks only pseudo-Lipschitzness, which m/(√v+ε) with ε>0 has, so PyTorch-style Adam is covered too. |

Notes on quotes: tp3-9a-16's counterexample (re-derived): h¹=1, g¹=A1, θ=avg(g¹)→0, h²=(1+θ)1, g²=Ah²=(1+θ)g¹.
Rank stability holds (rank 1 = rank 1), Z^{g²}=Z^{g¹}, but g²_α≠g¹_α for all α a.s. since θ≠0 a.s.

## Corrections to our files

- `docs/papers/tp4.md:420` (master) and the #408/#419 version of 9a-1: "VERIFIED (ambiguous/false as written)" /
  "VERIFIED (single-layer reading is false)" overstates. The paper derives the shift for one layer (T4:660-662), then
  applies it with the single global c to all layers (T4:500), and uses the c-free single-layer shift explicitly as an
  LR change (T4:283 footnote, T4:2507-2508). Should read: "AMBIGUITY: free index l; with a global c the identity holds
  only for the all-layer shift, which is how the paper uses it. Lean refutes only the literal single-layer reading."
- `tp4.md` 9a-17 (#408): fine as a record, but it is an omitted qualifier (T4:2524, 2532 state the modulo), not an
  error; do not cite as one.
- `tp4.md` 9a-18 (#408): add "the SP column is correct for L ≥ 2; it fails only at L = 1".
- `tp4.md` 9a-19 (#408): add that §G is titled "A Rough Sketch of the Geometry" (T4:2500), so "two facets" is loose
  wording, correct at L = 1 and on the uniform slice.
- `docs/papers/tp3.md:249` 9a-15 ("`lemma:ADeltah` is asserted, not proved"): it has a proof sketch at P:3952-3959.
  Should say "its four-line proof does not justify the coefficient limits when conditioning on the vanishing set".
- `tp4b.md` 9a-1: the counterexample is right but more involved than needed; X = Y = −1 (constants) already refutes the
  lemma. The repair holds for centred jointly Gaussian pairs (P(X>0,Y>0) = 1/4 + arcsin ρ/(2π)).
- `tp4b.md` 9a-20 (#417): "under the product coupling" understates it. By the law of the iterated logarithm the nested
  coupling (adding neurons) also gives limsup |f₀| = ∞ a.s. for NTP. The paper's a.s.-eventual O(1) is incompatible
  with a nondegenerate GP limit under both natural couplings, so tightness is the right reading.
- Anchor drift in `tp4b.md`: item 14 is T4b:2565 (not 2569), item 15 is T4b:986/988 (not 989-990), item 16 is
  T4b:1961-1962 (not 1957-1960), item 1's lemma statement is T4b:3280-3291.
- `tp3.md` (#411 branch) lists 9a-16 under a "NOTE:" heading without "VERIFIED". That is wrong the other way: the
  counterexample is valid (re-derived), so it is a genuine error in the theorem's ψ class, not just a note.
- PR #411 body calls 9a-7 a "normalisation typo" (right). #408's body says "9a-18 ... `def:rMain` gives 3/2 and 2"
  without the L = 1 caveat in its headline. The PR table states it.

## Top 3 most mentionable

**1. TP3, Jacobian singular values (`thm:JacSVMLP`, J:79-81).** The derivation (J:48-56) writes Spec(JᵀJ) =
Spec((D¹)² W²ᵀ⋯W²) and peels off lim Spec((D¹)²) by freeness. Each gate D^l = Diag(φ′(h^l)) therefore enters squared.
The theorem then states the limit as μ_{φ′(Z^{h^1})} ⊠ ⋯ ⊠ MP^{⊠(L−1)}, and J:81 defines μ_{φ′(Z)} as "the
distribution of the random variable φ′(Z^{h^l})". Check at L = 2 with φ(z) = 2z: J = W²D¹ = 2W², so JᵀJ = 4W²ᵀW², whose
ESD tends to MP(1) dilated by 4. The printed formula gives δ₂ ⊠ MP(1), which is MP(1) dilated by 2. The two agree when
φ′ ∈ {0,1} a.s. (ReLU, the paper's example) and fail for tanh. Fix: replace μ_{φ′(Z)} by the law of φ′(Z)².

**2. TP4b, update clipping (§2.10, T4b:2411-2417, 2445, 2536-2542).** The update is −ηn^{−c}·ν^{−1}Q, with ν = ‖Q‖
for normalisation and "ν ← min(ν, θ^l)" for clipping. If ‖Q‖ ≤ θ, then ν = ‖Q‖ and the update has norm 1. If ‖Q‖ > θ,
then ν = θ and the norm is ‖Q‖/θ > 1. So large updates are enlarged rather than clipped, and small ones are normalised.
The same min appears in the prose after eqn:gradclipscale (T4b:2445) and in both tilde rules of the limit theorems
(`\XX/\min(\theta_0,|\XX|)`, T4b:2536, 2541). Clipping to norm θ needs ν = max(1, ‖Q‖/θ), i.e. output norm
min(‖Q‖, θ). The paper's width scaling θ^l = θ₀n^{e_l} is unaffected.

**3. TP4b, Lemma 3.1.5 (`lem:preserve_positivity`, T4b:3280-3299).** Claim: if F, G ≥ 0 preserve positivity, then
E F(X)G(Y) > 0 for any nonzero X, Y with E XY ≥ 0. Proof: "E XY ≥ 0 implies there is nonzero probability that both X and
Y ... are positive." Counterexample: X = Y = −1 and F = G = ReLU, so E XY = 1 but F(X)G(Y) ≡ 0. A centred
counterexample is three equiprobable atoms (4,−1), (−3,−3), (−1,4): E XY = 1/3 while ReLU(X)ReLU(Y) ≡ 0. The lemma is
true for centred jointly Gaussian (X, Y) with ρ ≥ 0, since P(X>0, Y>0) = 1/4 + arcsin ρ/(2π) > 0. Its two uses in the
proof of Thm 3.1.3 (T4b:3242, 3251) pair a Gaussian X with a Y built from updated (non-Gaussian) kets, so the
feature-learning half of the dynamical dichotomy has a gap as written. Runner-up, equally clean: TP3's free
independence corollary (J:67-69) says independent diagonal groups are "asymptotically free". Commuting diagonal
matrices with independent non-constant centred entries give (1/n)tr(D₁D₂D₁D₂) → E d₁² E d₂² > 0, where freeness
needs 0.
