# Cluster tp_a: TP1, TP2, TP2b

Sources fetched to `references/arxiv/<id>vN/x/` (all gzip tarballs with TeX). The latest arXiv versions are the cited
ones, so "Fixed in latest?" is "no" throughout (no erratum found):
- tp1 = 1910.12478v3 (latest v3): `GP4A.tex` (= [L:]).
- tp2 = 2006.14548v4 (latest v4): `maintext.tex` [M:], `netsortFormal.tex` [F:], `examples.tex` [E:].
- tp2b = 2105.03703v1 (only version): `ICML_draft.tex` [T:].

Coverage: §9a of `docs/papers/tp1.md`, `tp2.md`, `tp2b.md` (master and PR #415 head `tp3b-cor-gp`, which adds tp2 #23,
tp2b #13 and rewrites tp1 #13, tp2b #7). `tests/references.py`: no entry for these papers. `docs/findings*.md`: no
entry calls them wrong (findings_log 4255 cites TP2 [F:395-402] only as a rank-condition remark). Lean claims on master
naming them wrong: none; PR #415 adds `quadratic_gate_covariance_index` (tp2 #23), `no_deterministic_ntk` (tp2b #13),
`independent_widths_no_output_limit` (tp2b #7). PRs #408 #411 #413 #414 #417 #419 #428 hold no errors about these papers.
`docs/formalization.md:1049-1107` repeats tp1 #12/#13, tp2 #22 (same verdicts as below).

Safety key: H = high, M = medium, X = do not mention.

| ID | Paper | Our claim | Source quote | Class | Fixed? | Safety | Footnote sentence |
|---|---|---|---|---|---|---|---|
| tp1-9a-1 | tp1 1910.12478 v3 | MLP kernel box omits σ_b² at layer 1 | GP4A:1159 `h^{1i} := W^1 x^{i} + b^1`; :1302 `\KK_{ij} \gets \sigma_w^2 x^i{}^\trsp x^j /m` | genuine error (minor; box only) | no | M | The MLP kernel recipe initialises K = σ_w² xᵀx'/m, but the program it summarises has a first-layer bias, so the first step should read K = σ_w² xᵀx'/m + σ_b². |
| tp1-9a-2 | tp1 | LinComb sums to n not k | :290 `\sum_{i=1}^n a_i x^i` for `x^1,\ldots,x^k` | typo | no | X | — |
| tp1-9a-3 | tp1 | transformer list says W^{l2}, equations use W^{l1} | :3229 `base $W^{l2} h^l_i$`; :3212 `+ W^{l1} h^l_i` | typo | no | X | — |
| tp1-9a-4 | tp1 | `W^2: \Gtype(n)` used as matrix; `\G` undefined | :2793 `\Require $W^2: \Gtype(n)$`; :2794 `$v: \G(n)$` | typo | no | X | — |
| tp1-9a-5 | tp1 | missing mean in Gaussian | :3766 `\Gaus(\sigma_W^2/m)` | typo | no | X | — |
| tp1-9a-6 | tp1 | σ̊ for σ̊² | :4723 `= \mathring \sigma$` vs :4287 `\mathring \sigma^2 \defeq` | typo | no | X | — |
| tp1-9a-7 | tp1 | moment bound n^{2k-1} gives only n^{-1}, not summable | :4805 `\f {D n^{2k-1}} {n^{2k}} \cdot` … `\defeq \f D n U`; :3829 `\le c n^{-1-\rho}` | genuine error (proof step; theorem unaffected) | no | M | In the proof of the NETSOR Master Theorem, the 2k-th moment bound is stated as O(n⁻¹) for every k, which does not meet the summability the Borel–Cantelli lemma needs; counting only index tuples whose indices each appear at least twice gives O(n⁻ᵏ), which closes the argument for k ≥ 2. |
| tp1-9a-8 | tp1 | cites ∘⁺ theorem for a ⁺ corollary (our note: not an error) | :2756 | not an error (agree) | n/a | X | — |
| tp1-9a-9 | tp1 | "polynomially bounded" where "controlled" assumed | :4296 `Because $\phi$ is polynomially-bounded` | typo/loose wording | no | X | — |
| tp1-9a-10 | tp1 | b ∈ ℝⁿ for ℝᵐ; `Eh`; α clash; conditioning mean sign; Qᵀ vs Q⁺ | :3954 `b \in \R^n`; :3860 `\mu_1 - K_{12} K_{22}^+ (x_2 - \mu_2)`; :4015 `Q^\trsp]` vs :4019 `Q^+]` | typos | no | X | — |
| tp1-9a-11 | tp1 | var-dim A-term proof not redone | :3811 `Essentially the same proof … goes through` | ambiguity (unproved extension) | no | X | — |
| tp1-9a-12 | tp1 | NETSOR⁺ and self-param. Master Theorems false under rank stability (test 𝟏{x≠y}) | :2457-2461 `assm:asRankStab`; :2471-2474 "for any ψ … parameter-controlled"; :2448 step example | genuine error | no | **H** | The NETSOR⁺ Master Theorem allows discontinuous (parameter-controlled) test functions, and rank stability does not exclude programs such as g² = (1+m)g¹ with m → 0, where 𝟏{g¹ ≠ g²} averages to 1 but its limit is 0; restricting the tests to pseudo-Lipschitz functions gives a correct statement. |
| tp1-9a-13 | tp1 | var-dim a.s. claim "only requires the minimum dimension → ∞" false | :3772-3774 "as all dimensions … tend to infinity" + footnote "we do not require … convergent … ratio"; :3811; :4104 product space | genuine error under the product coupling (var-dim coupling never stated) | no | M | With independent draws along a schedule whose smallest width grows like log m, deviations at small widths recur infinitely often, so the variable-dimension NETSOR theorem holds almost surely only under a summability condition on the schedule (or a shared coupling), and in probability in general. |
| tp2-9a-1 | tp2 2006.14548 v4 | "covariance ‖dhᵀdh̄‖²/n" | M:241 `covariance $\|dh^{l+1\trsp} d \bar h^{l+1}\|^2/n^{l+1}$` | typo | no | X | — |
| tp2-9a-2 | tp2 | Σin(g,g′) with undefined g′ | F:185 `\Sigmain(g,g')`; F:327, F:603 condition `$g, g'$ are inputs` | typo | no | X | — |
| tp2-9a-3 | tp2 | missing mean | F:514 `\Gaus(\sigma_W^2/m)` | typo | no | X | — |
| tp2-9a-4 | tp2 | "input G-var W̄" for A-var | F:335 `for some input G-var $\bar W$` | typo | no | X | — |
| tp2-9a-5 | tp2 | Eφ(ζ) for Eφ(ζ)²; σ_{W²} for σ²_{W²} | E:475 `\phi(\zeta) = \f{\|x\|^2}{4m} + \f 3 4`; E:441 `\sigma_{W^2}\EV` | typo | no | X | — |
| tp2-9a-6 | tp2 | GRU backprop applies σ′ twice | E:112 `W_{r}^{\trsp}\left(\sigma'(\rho^{t})\odot d\rho^{t}\right)`; E:117 `d\rho^{t} =dr^{t}\odot\sigma'(\rho^{t})` | typo | no | X | — |
| tp2-9a-7 | tp2 | RNN D-recursion drops σ_W² | E:647 `D^{s^{t},\bar{s}^{r}} =D^{s^{t+1},\bar{s}^{r+1}}\EV\phi'\phi'`; E:648 `=\sigma_{W}^{-2}D^{s^{t-1},\bar{s}^{r-1}}` | genuine error (minor; σ_W = 1 case right) | no | M | In the general-variance RNN recursion, combining dg = φ′ ⊙ ds with ds = Wᵀdg gives D^{s^t} = σ_W² Eφ′φ′ D^{s^{t+1}}; the printed recursion omits σ_W², which matters only when σ_W ≠ 1. |
| tp2-9a-8 | tp2 | AvgPool RNN NTK: v-term and D source wrong | E:672 `D^{s^{T},\bar{s}^{r}}=D^{s^{t},\bar{s}^{\bar{T}}}=\sigma_{v}^{2},\quad\forall r,t`; E:685 `+C^{s^{T},\bar{s}^{T}}` | genuine error | no | M | For the average-pooled RNN output f = (1/T)Σ_t vᵀsᵗ/√n, the readout contributes (1/TT̄)Σ_{t,r} C^{sᵗ,s̄ʳ} to the NTK and every Dˢᵗ˒ˢ̄ʳ receives a direct σ_v²/(TT̄) term, rather than the last-state term and boundary values σ_v² printed. |
| tp2-9a-9 | tp2 | variance convention implicit | M:341, M:659 | not an error (convention) | n/a | X | — |
| tp2-9a-10 | tp2 | Σ′_ij = EZ^{x¹}Z^{x^B} | E:847 | typo | no | X | — |
| tp2-9a-11 | tp2 | missing parentheses; dz^L; aibi | E:1013, E:1098, E:1119 | typo | no | X | — |
| tp2-9a-12 | tp2 | missing 𝒩(0,·); repeated quantity | E:725, E:749, E:765 | typo | no | X | — |
| tp2-9a-13 | tp2 | σ ≥ 0 vs σ² > 0 | M:659 `\sigma_\omega, \sigma_b \ge 0`; F:195 `\sigma_W^2 > 0` | ambiguity (zero weights trivial) | no | X | — |
| tp2-9a-14 | tp2 | layernorm ε = 0 not justified | E:997 `Assume Layernorm $\epsilon=0$`; E:75 batchnorm footnote | our misreading (no error) | n/a | X | — |
| tp2-9a-15 | tp2 | l ∈ [2,L] vs sum from 1; C⁰ undefined | M:262, M:267, M:271 | notation nit | no | X | — |
| tp2-9a-16 | tp2 | NETSOR⊤ title on ⁺ theorem | F:451 | typo | no | X | — |
| tp2-9a-17 | tp2 | std(Z^z) for std(Z^y) | E:1083 `/std(Z^{y_{i}^{l}})` vs E:1098 `/std(Z^{z_{i}^{l}})` | typo | no | X | — |
| tp2-9a-18 | tp2 | missing bars | M:503 `Z^{du^{r+1}}`; M:199 `dh^{l\trsp}dh^{l}` | typo | no | X | — |
| tp2-9a-19 | tp2 | stray index i | E:1139-1140 `Corr(C^{y_{i}^{l}})` | typo | no | X | — |
| tp2-9a-20 | tp2 | attention 1/n scaling (note) | E:176 `q^{i\trsp}k^{j}/n` | not an error | n/a | X | — |
| tp2-9a-21 | tp2 | `defn:BPlike` wrong as written | F:160 "fixing all other G-vars"; F:162 "$z$ cannot depend on any of $v^1, \ldots, v^k$" | ambiguity | no | M | The BP-like conditions must be read with each vector viewed as a function of the program's input vectors: read literally at the level of named G-vars, condition 1 excludes ordinary backpropagation and condition 2 admits v, Wᵀv, W(Wᵀv), whose limit differs from the Master Theorem's formula. |
| tp2-9a-22 | tp2 | BP-like NETSOR⊤⁺ part 1 false for polynomially bounded ψ; remark calls parallel vectors independent | F:279 "for any polynomially bounded $\psi$"; F:397 "$\Ss = \{1, 1+1/n\}$ … which are linearly independent for any finite $n$" | genuine error | no | **H** | As in TP1, the NETSOR⊤⁺ Master Theorem fails for discontinuous polynomially bounded tests under rank stability (the remark's example {𝟏, (1+1/n)𝟏} consists of parallel vectors and satisfies the assumption); pseudo-Lipschitz tests give the correct statement. |
| tp2-PR415-1 (= 9a-23) | tp2 | warm-up gate covariance uses C^l, should be C^{l−1}+1 | M:254-257 `C^{l}(\xi,\xi) & C^{l}(\xi,\bar{\xi})` … `+1`; M:213-218 C^l from C^{l−1}+1 | typo (index) | no | X | — |
| tp2b-9a-1 | tp2b 2105.03703 v1 | "L_t continuous" but L_t′ used | T:596 `Suppose $\loss_t$ is continuous for all $t$.`; T:1082 "loss function whose derivative is continuous" | typo (hypothesis on wrong object) | no | M | The main theorem's hypothesis should be that each loss derivative ℒ_t′ is continuous (as the appendix says), since the dynamics are stated in terms of ℒ_t′. |
| tp2b-9a-2 | tp2b | sign flip in eqn:Zdeltatildeg | T:1329 `- \chi_t\sum`; T:1434 `+\chi_t\sum` | typo | no | X | — |
| tp2b-9a-3 | tp2b | extra −χ_t | T:1569 `&=-\chi_t\EV\big[Z^vZ^{\delta\tilde{x}_{t+1}}\big]` vs T:1502 `= \EV Z^v Z^{\delta\tilde{x}_{t+1}}` | typo | no | X | — |
| tp2b-9a-4 | tp2b | q≅q; backtick; duplicate; W(x+y) | T:1502, T:1528, T:1389, T:893, T:1309/1312, T:1039 | typo | no | X | — |
| tp2b-9a-5 | tp2b | Taylor sign | T:213 `f(\xi,w_0 - \delta w) - f(\xi;w_0) \approx \langle\nabla_wf(\xi,w_0),\delta w\rangle` | typo (w₀−δw should be w₀+δw) | no | X | — |
| tp2b-9a-5b | tp2b | doubled prefactor in 2-layer example; φ′(Z^{h_t}) for φ′(Z^{h̃_t}) | T:419; T:446; T:918 `- \EV\big[\phi'(Z^{h_t})Z^{W\delta \tilde{z}_{t+1}}Z^v\big]` | typo (informal section) | no | X | — |
| tp2b-9a-6 | tp2b | μ uses v not v̄; X⁺ shape | T:1170 `\mu = \frac{X^\top v}{n}`; T:1168 `X^+ = \frac{1}{n}X(\frac{X^\top X}{n})^{+}` | typo | no | X | — |
| tp2b-9a-7 (PR415) | tp2b | a.s. convergence of f_t false on independent widths | T:597 "$f_t(\xi)$ converges almost surely to a random variable"; T:1160 f "converges non-trivially to a GP" | ambiguity (coupling unstated) | no | X | — |
| tp2b-9a-8 | tp2b | γ/fanin multiplier | T:610 `the multipliers $\gamma/fanin$` | typo | no | X | — |
| tp2b-9a-9 | tp2b | trained biases not discussed | T:1132 "as well as biases are not trained" | ambiguity | no | X | — |
| tp2b-9a-10 | tp2b | normalisation of ⟨·,·⟩ unstated | T:691, T:704 | notation nit | no | X | — |
| tp2b-9a-11 | tp2b | index / stacking nits | T:1237, T:1280, T:1161, T:1355 | typo | no | X | — |
| tp2b-9a-12 | tp2b | cited TP2 theorem vs setup | T:577-579 | ambiguity | no | X | — |
| tp2b-PR415-13 | tp2b | NTK-at-init limit fails for a Lipschitz gate reading a Moment | T:578 "has a well-defined infinite-width limit"; T:582 "polynomially bounded derivatives"; T:583 footnote "any pseudo-Lipschitz function" | genuine error under the footnote / first-derivative reading (ambiguous hypothesis) | no | M | With scalar moments in the program, bounds on a nonlinearity's first derivative do not suffice for a deterministic infinite-width NTK, because the derivative used in backpropagation may oscillate in the moment; continuity of that derivative in its parameters is needed. |

## Corrections to our files

- `docs/papers/tp2.md` 9a-14: the suspicion is unfounded. Layernorm's variance is an n-average with a positive limit,
  so 1/√θ is parameter-controlled at θ̊ > 0; the batchnorm footnote [E:74-76] concerns a fixed-B Jacobian singularity.
  It should say "not an error".
- `docs/papers/tp2.md` 9a-21: "VERIFIED (error) … wrong as written" overstates it. This is an ambiguity: the semantic
  reading (functions of the input G-vars) works, and the G-var reading fails both ways. Keep the witness, change the
  label.
- `docs/papers/tp2.md` 9a-2: at [F:327] and [F:603] the entry is already `\Sigmain(g, \bar g)`; only the condition says
  g′. Only [F:185] has `\Sigmain(g,g')`.
- `docs/papers/tp2.md` 9a-17: the anchor [E:1093] should be [E:1083]. 9a-19: [E:1141-1142] should be [E:1139-1140].
- `docs/papers/tp2b.md` 9a-5: this is one slip, not two cancelling ones. The argument should be w₀+δw, and [T:219]
  follows from [T:213] as printed.
- `docs/papers/tp2b.md` 9a-5b: the note misses two further slips. (i) The first term at [T:415-416] carries a spurious
  ξ_tᵀξ̃: the w-gradient has no ξ factor, and the appendix [T:918] has none. (ii) The second term at [T:918] has the
  wrong sign. δh̃ = Wδz̃ − …, so it should be +E[φ′(Z^{h̃_t})Z^{Wδz̃}Z^v]. With [T:925-927], the printed chain gives the
  u-contribution with a + sign.
- `docs/papers/tp2b.md` 9a-7 (PR #415 text "VERIFIED"): TP2b never names a cross-width space. The failure is on TP1's
  product space, which TP2b does not adopt, and the footnote [T:337-341] already flags conditioning on f₀. Label it
  ambiguity / unstated coupling, not a paper error.
- `docs/papers/tp1.md` 9a-13: the master text's "A_m ∼ 𝒩(0,1/⌊log m⌋)" leaves A_m undefined. Both versions should say
  the failure is under the product coupling over the schedule index. TP1 defines that space only for equal dimensions
  [L:4104] and leaves the variable-dimension coupling unstated.
- `docs/papers/tp1.md` 9a-12: should add that TP2 [F:397] shows the intended violating example {𝟏, (1+1/n)𝟏}. That
  example in fact satisfies the assumption, which strengthens the claim.
- `docs/papers/tp1.md` 9a-4: "`\G` … defined neither in the preamble nor in mymacros.sty" is accurate, but a loaded
  package may define it, since arXiv compiled the file. It is not worth citing.
- `docs/formalization.md:1095` says "P70's refutation for the test 𝟏{x ≠ y} is not formalised". It is now checked by
  hand here (top-3 #1), but it is still not formalised.

## Top 3 most mentionable

**1. tp1-9a-12 / tp2-9a-22: Master Theorems with parameters fail for discontinuous tests under rank stability.**
TP1 `thm:Netsor+MasterTheorem` [L:2464-2476] and `thm:selfParamNetsorplusMasterTheorem` [L:2650-2660] assume rank
stability [L:2457-2461] and allow any parameter-controlled test ψ. A parameter-free bounded measurable ψ qualifies, and
[L:2445] even gives a step function as an example. TP2's BP-like NETSOR⊤⁺ theorem [F:270-294] allows "any polynomially
bounded ψ".

The program is: an input G-var, h¹ = 𝟏 (a constant Nonlin), g¹ = Ah¹, the moment m = (1/n)Σ_α g¹_α, h² = (1+m)𝟏
(Nonlin⁺ with φ(·;θ) = 1+θ, Lipschitz), and g² = Ah². For TP2, add an unused zero-mean readout v, so the BP-like
conditions hold vacuously.
- m ∼ 𝒩(0,σ_A²/n), so m → 0 a.s., and g² = (1+m)g¹ exactly.
- Rank stability holds: every subfamily of {h¹,h²} has rank 1 (unless m = −1, a null event), as does the limit Gram
  [[1,1],[1,1]].
- The formula gives Σ(g¹,g¹) = Σ(g²,g²) = Σ(g¹,g²) = σ_A², so Z^{g¹} = Z^{g²} and E𝟏{Z^{g¹} ≠ Z^{g²}} = 0.
- Empirically m ≠ 0 and every g¹_α ≠ 0 a.s., so (1/n)Σ𝟏{g¹_α ≠ g²_α} = 1 for every n.
- A deterministic θ = 1/n gives the same failure.

TP2 [F:397] offers {1, 1+1/n} as the rank-stability violator and calls the two vectors "linearly independent for any
finite n". They are parallel, so the assumption as written does not exclude the intended example. The fix is to
restrict tests to pseudo-Lipschitz ψ (Lean `netsor_moment_master_*`) or to require continuity on the limit's support.
The engine does not depend on this. Mention it with care: the gap needs a test that is discontinuous exactly on a
degenerate limit.

**2. tp1-9a-7: the A-term moment bound in the NETSOR Master Theorem proof.** At [L:4790-4811], E[𝖠^{2k}|ℬ] is bounded
by D n^{2k-1}/n^{2k} · U with U an average, which is D U/n for every k. Lemma `momentBoundASConvergence` [L:3827-3829]
needs E X_n^{2p} ≤ c n^{-1-ρ}. With n^{-1}, the Markov–Borel–Cantelli step sums a harmonic series, and "for large enough
q" [L:4890] cannot help, because the n-exponent is free of k.

The surviving terms are index tuples (α₁..α_{2k}) in which each index appears at least twice [L:4798-4801]. They have at
most k distinct indices, so there are O(n^k) of them. AM-GM bounds each by averages of 2k-th moments, so the sum is at
most C n^{k-1}Σ_α E X_α^{2k} = C n^k U, and E𝖠^{2k} ≤ C U n^{-k}, which is summable for k ≥ 2. The theorem stands and
the proof is repaired by one line. This is a proof slip, not a false theorem, so the safety is medium.

**3. tp2-9a-8: AvgPool RNN NTK [E:619-688].** The setup is f = (1/T)Σ_t vᵀsᵗ/√n [E:638-639] with
s^{t+1} = φ(Wsᵗ + Uξ^{t+1} + b).
- The scaled gradient is dsᵗ = √n ∂f/∂sᵗ = v/T + Wᵀdg^{t+1}. By gradient independence, cross terms between v and Wᵀdg
  vanish, so D^{sᵗ,s̄ʳ} = σ_v²/(TT̄) + (the recursion through dg) for every (t,r).
- The paper instead sets boundary values D^{s^T,s̄^r} = D^{s^t,s̄^{T̄}} = σ_v² "∀ r,t" [E:672] and uses the source-free
  recursion [E:647] elsewhere. This has the wrong scale (σ_v² instead of σ_v²/(TT̄)), and interior entries miss the
  direct term.
- ∇_v f = (1/T)Σ_t sᵗ/√n, so the readout's NTK contribution is (1/(TT̄))Σ_{t,r}C^{sᵗ,s̄ʳ}. [E:685] prints
  C^{s^T,s̄^T}, the last-state term.

This is a direct-differentiation check, not run numerically. It is a self-contained worked-example error in an
appendix, so the safety is medium.
