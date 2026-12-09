# Universality of Tensor Program limits: non-Gaussian and Haar-orthogonal initialization

What each paper proves about replacing iid Gaussian weights, under which hypotheses, and by which technique. One note
for several papers, an exception to "one file per paper" (`index.md`).

Anchors are relative to `references/papers/<slug>/`. `[tex: F:N]` is line N of the arXiv TeX file F. Two sources have
no TeX: `nongauss_tp` (NeurIPS 2022 only, not on arXiv) and `chatterjee_lindeberg` (arXiv's e-print for math/0508519
answers "Not public", retried 2026-10-31); their anchors `[pdf: F:N]` are lines of `pdftotext -layout` output:
`nongauss_tp/paper.txt` from `Paper-Conference.pdf`, `nongauss_tp/appendix.txt` from
`supp/neurips_supplementary/appendix.pdf` (inside `Supplemental-Conference.zip`); both from proceedings.neurips.cc,
hash 8707924df5e207fa496f729f49069446. `chatterjee_lindeberg/paper.txt` is from `arxiv.org/pdf/math/0508519v3`.

## TP III (`tp3`, 2009.10685v3): universality is open there

The Master Theorem is limited to Gaussian matrices; the paper expects universality "through some version of the
Lindeberg Replacement Trick" and leaves it to future work [tex: semicircleLaw.tex:225-228].

## Golikov & Yang, "Non-Gaussian Tensor Programs" (`nongauss_tp`, NeurIPS 2022)

- Program class: Def. 3.1, g^i = W^i x^i, c^i = (1/n) Σ x^i, x^i = φ^i(g^1..g^{i-1}; c^1..c^{i-1}), each W^i a
  matrix A^j or its transpose, reuse allowed; stated equivalent to NETSOR⊤+ [pdf: paper.txt:199-218].
- Setup 3.3 (Gaussian): Gaussian initial vectors, initial scalars with a.s. limits, iid N(0, 1/n) matrices,
  pseudo-Lipschitz φ [pdf: paper.txt:256-259]. Setup 3.6 is Setup 3.3 with 3), 4) replaced by 3*) independent (not
  necessarily identical) entries, mean 0, variance 1/n, k-th moment ≤ ν_k n^{-k/2}, and 4*) polynomially smooth φ
  (C^∞, every partial derivative polynomially bounded, Def. 3.5), plus 5) all moments of initial scalars exist
  [pdf: paper.txt:285-288, 309-312]; initial vectors stay Gaussian [pdf: paper.txt:331-332].
- Theorem 3.7: every scalar converges to the SAME limit as in the Gaussian Master Theorem, a.s. and in L^p for
  every p [pdf: paper.txt:323-327].
- Theorem D.2 (Lipschitz): Setup 3.6 with 3*), 4*) replaced by independent sub-Gaussian entries, mean 0, variance
  1/n, and Lipschitz φ; same limit a.s. and in L^1 [pdf: appendix.txt:476-485]. Proof: mollify φ to a Lipschitz
  polynomially smooth φ^δ, ‖x − x^δ‖₂ ≤ √n δ P(‖A^1‖, …, ‖A^L‖) for a polynomial P of operator norms (Lemma D.4),
  whose moments are bounded for sub-Gaussian entries [pdf: appendix.txt:510-533, 612-624]. Corollary D.3: pre-activations
  of hidden layers after the first converge to a GP at initialization, for programs without transposes, Lipschitz
  activations, input / output weights Gaussian images, hidden biases standard Gaussian [pdf: appendix.txt:491-499].
- Not universal: vector-like parameters (input / output weights, biases) must be sampled the same way; in the tied
  one-hidden-layer net f(ξ) = (1/n) Uᵀ φ(Uξ) with φ(x) = x·1[|x| ≤ 1/2], U = ±1 gives f(1) = 0 while U ~ N(0, 1)
  gives f(1) → E[zφ(z)] > 0 [pdf: paper.txt:118-131]. Biases by "easily generalize" [pdf: paper.txt:138-141];
  classification by scalar- / vector- / matrix-like size, Principles 2 and 3 [pdf: paper.txt:145-161, 182-185,
  276-282]. The applications take scalar- / vector-like parameters as Gaussian images [pdf: paper.txt:352-360, 368-372].
- Proof technique: interpolation A(t) = Ã cos(πt/2) + A sin(πt/2) (Ã Gaussian) [pdf: paper.txt:498-506], chosen
  so that E ȧ = E aȧ = 0 (Lemma 5.3) [pdf: paper.txt:566-568]; Theorem 5.2: sup_t E|ċ(t)|^p = O(n^{-p/2})
  [pdf: paper.txt:519-523]. The core is an a-priori bound (Lemma J.3): under Setup J.2 (Setup 3.6 with entry
  variances different from 1/n but bounded above by ν₂ n^{-1}; motivated by programs with entries shrunken to 0),
  for every polynomially smooth ψ and every multiset P of matrix entries, sup_α E|∂^P ψ(g_α, …)|^p = O(1), with
  constants depending on the program only through moment and smoothness bounds ("oblivious") [pdf:
  appendix.txt:1269-1277, 1289-1291]. Proved by induction over the program (section J.4): with k the number of
  multiplicity-1 elements of the multiset N of row-α entries, Taylor-expand in the |uniq N| entries of row α to order
  k − 1, so that independence and mean zero kill all lower terms and E[w^N R_{k+1}] is the first surviving term, then
  the Small Moment Condition lemma (I.4: E X_P ≤ C n^{-|uniq P|} for all multisets P ⇒ E|Σ_β x_β|^p = O(1)) [pdf:
  appendix.txt:1165-1180, 1574-1706]. Lemma K.6 (via the backpropagation program, Prop. K.5): E|∂^P c|^p = O(n^{-p})
  for nonempty P [pdf: appendix.txt:1856-1889].
- Definition J.1 (oblivious constants; TP4b cites it as "Defn I.1" of tp3b [tex: TP4b.tex:5457]): C does not
  depend on n, depends on each multiset P only through |P|, and for some K depends (3a) on the entry laws only
  through ν₂, …, ν_K (E|a|^k ≤ ν_k n^{-k/2}), (3b) on the nonlinearities only through a profile (C₀, p₀), …,
  (C_K, p_K), (3c) on the initial scalars only through moment bounds R₁, …, R_K, and (3d) obliviously on these
  [pdf: appendix.txt:1230-1253].
- Limitations stated: smooth nonlinearities only for the main theorem; ReLU backward passes are not covered
  [pdf: paper.txt:602-608].

## Chen & Lam, AMP universality (`chen_lam_amp`, 2003.10431v2)

- X̂ = A/√n + Z/n (Z a perturbation); generalized AMP u^{[k+1]} = F_k(X̂ u^{[k]}, u^{[k-1]}, …, u^{[0]}), F_k
  Lipschitz, one symmetric matrix [tex: AMPNonGaussianMay30.tex:205-215]. A symmetric, independent upper-triangular
  entries, mean 0, variance 1, σ-sub-Gaussian; E exp(‖u⁰‖²/(σn)), max_i E exp(|u⁰_i|/σ) and max E exp(|z_{ii'}|/σ)
  are bounded by C(σ) uniformly in n; A is independent of (u⁰, Z), which may depend on each other [tex: 218-224].
- `thm0`: for Lipschitz φ, (1/n)Σφ(u_i^{[k]}, …) under A minus the same under G (Gaussian) → 0 in probability
  [tex: 227-238].
- Technique: interpolation √t A + √(1−t) G; match E Φ and E Φ²; moment control
  sup_i E|∂_P u^{[k]}_i|^p ≤ C^p n^{-mp/2} obtained by a Taylor expansion that extracts the i-th row
  [tex: 336-345].

## Han, entrywise universality of general first-order methods (`han_entrywise`, 2406.19061v2)

- GFOM z^{(t)} = A F_t(z^{(0..t-1)}) + G_t(…) with A symmetric (or rectangular, A and Aᵀ alternating), F, G
  row-separate, allowed to depend on the row index, z^{(0)} independent of A [tex: arxiv_v2.tex:341-351, 492-499].
- `thm:universality`: A, B symmetric with independent mean-0 upper-triangular entries, matching entry variances, ψ₂
  norm of √n·entries ≤ K; F, G ∈ C³, Lipschitz, derivatives up to order 3 polynomially bounded; for Ψ ∈ C³ with
  polynomially bounded derivatives, |E[Ψ(z_S(A)) | z^{(0)}] − E[Ψ(z_S(B)) | z^{(0)}]| ≤ |S|³ Λ_Ψ (KΛ log n (1 +
  ‖z^{(0)}‖_∞))^{c t³} n^{-1/2} [tex: 374-398]. `thm:universality_avg`: only Lipschitz F, G; pseudo-Lipschitz
  averages, E|…|^q ≤ (…)^{C t³} n^{-1/(C t³)} [tex: 401-413]; asymmetric versions `thm:universality_asym`,
  `thm:universality_asym_avg` [tex: 535-573].
- Technique: Chatterjee's Lindeberg principle plus "almost" delocalization of the iterates and of their first
  and second entry derivatives, by a recursive leave-k-out method [tex: 272-286].

## Wang, Zhong & Fan, AMP universality and tensor networks (`wzf_amp`, 2206.13037v5)

- Generalized Wigner matrices: symmetric, independent entries on and above the diagonal, variance profile S/n with
  bounded entries and row sums → 1, n·max E|W_ij|^p → 0 for p ≥ 3 [tex: universalityAMP.tex:481-521].
  `thm:Wigner`: for AMP with u_{t+1} continuous, polynomially growing, Lipschitz in the iterates, initialization and
  side information independent of W with Assumption `assump:ufconvergence`, ‖W‖_op < C a.s. eventually, the profile
  unaligned with them (`eq:Wignerunaligned`, a.s., for every polynomial q), and non-singular Σ_t, the empirical joint
  law of the iterates converges a.s. in W₂ to the GOE state evolution [tex: 523-556].
- Symmetric generalized invariant matrices ΠMΠᵀ (Π a random signed permutation, M with a limit diagonal
  distribution), `thm:syminvariant`: same, with the state evolution of the orthogonally invariant matrix of equal
  limit diagonal distribution, assuming Var[D] > 0, ‖W‖_op < C a.s. and the off-diagonal bound max_{i≠j}|p(M)[i,j]| <
  n^{-1/2+ε} for every fixed polynomial p (Def. `def:syminvariant`(b)) [tex: 605-640, 691-716].
- Technique: moment method on tensor networks plus polynomial approximation [tex: 254-262].

## Bayati, Lelarge & Montanari (`blm_amp`, 1207.7321v2)

- AMP instance: symmetric A with zero diagonal, x^{t+1} = A f(x^t; t) − Onsager term, f^k locally Lipschitz
  [tex: aap1010.tex:601-640]. A (C, d)-regular polynomial sequence: independent centered sub-Gaussian entries of
  scale C/N, f polynomials of degree ≤ d with coefficients ≤ C, x⁰ independent of A with Σ_i exp(‖x⁰_i‖²/C) ≤ NC
  w.p. → 1 [tex: 697-722].
- `thm:Universality`: for two such sequences with equal entry variances and polynomials p_{N,i} of degree ≤ d with
  coefficients ≤ B, lim_N (1/N) Σ_i [E p_{N,i}(x^t_i) − E p_{N,i}(x̃^t_i)] = 0 (asymptotic, no rate) [tex: 723-757].
  Technique: method of moments [tex: 942-960, 1086-1092].

## Hanin, random networks as Gaussian processes (`hanin_gp`, 2107.01562v1)

- Fully connected forward pass at initialization, iid weights from μ with mean 0, variance 1, all moments finite,
  iid Gaussian biases (non-Gaussian biases break it), σ absolutely continuous with polynomially bounded derivative
  [tex: NN_GP.tex:124-144]; `T:NNGP`: n₁..n_L → ∞ jointly with input and output dimension fixed, weak convergence to
  the GP in C⁰ of a compact input set; the first-layer law is not universal [tex: 145-165, 183-186].
- Technique: conditional on layer ℓ, layer ℓ+1 coordinates are independent sums (CLT); collective observables
  satisfy an LLN; non-Gaussian weights by a Lindeberg swap one layer at a time from the top, induction on L
  (`L:Lindeberg`) [tex: 167-178, 404-460].

## Giovagnini, Kotitsas & Romito (`giovagnini_universality`, 2605.02771v1)

- Fully connected, forward pass at initialization, fixed input x; weights of layers ≥ 2 independent, √(C_W/n_{ℓ-1})
  times μ with mean 0, variance 1, finite third moment; first-layer weights Gaussian; biases Gaussian or zero
  [tex: Draft.tex:176-193, 243].
- `thm:main-weak-bound` (Lindeberg for DNNs): replacing the weights by Gaussians with matching first two moments
  changes E F(z) by ≤ C Σ_k n_k^{-1/2}, for σ ∈ C_b^{3·2^{L-1}} and F ∈ C_b^{3·2^{L-1}} with zero biases, or
  σ ∈ C_b³ and bounded F with Gaussian biases [tex: 247-258]. W₂ bound to the NNGP limit
  C(n_L^{-1/2} + (Σ_{k<L} n_k^{-1/2})^{1/4}) (`thm:W_2_bound`, `thm:Improved_W_2_bound`), invertible kernels
  [tex: 219-243]; the Gaussian case is then covered by Favaro et al., "Quantitative CLTs in deep neural networks" [tex: 245].
- Technique: switch the layers to Gaussian from the top one at a time, per layer a Lindeberg step on an averaged test
  function F_{L,K}(x) = E F_{L,K-1}(G σ(x)) [tex: 313-345, 453-470].

## Celli, wide networks with general weights (`celli_wide`, 2601.21539v1)

- Fully connected, forward pass at initialization; iid weights of ALL layers from one law W with mean 0, variance 1
  (not Gaussian), Lipschitz σ, iid Gaussian biases with C_b > 0, input one point (d_K, W₁, rate O((Σ_j 1/n_j)^{1/2}),
  needs E W^{5·2^{L+1}} < ∞) or finitely many distinct points (convex distance, same rate, needs the stronger
  E W^{5·2^{L+2}} < ∞, plus non-degeneracy of the limit covariance and of E σ') [tex: _ReadMe_Stima_distanza_5.tex:228-252, 419-435, 550-583]. The limit is the GP
  of Hanin's theorem, whose K^{(2)} uses the actual first-layer law [tex: 264-290].
- Technique: Stein's method for functionals of independent random elements (Chatterjee 2008, Kasprzak–Peccati,
  Lachièze-Rey–Peccati), not Lindeberg [tex: 96-101].

## Agazzi, Mosig García & Trevisan (`agazzi_quant_tp`, 2607.06290v1)

- NETSOR programs with Lipschitz nonlinearities; W_p ≤ C Σ_n n^{-1/2} between the finite-width and infinite-width
  executions [tex: introduction.tex:318-340]. The finite-width execution draws W_ij ~ N(0, 1/m) [tex: 235], so
  Gaussian weights only; the non-Gaussian quantitative works are cited as `celli_wide` and
  `giovagnini_universality` [tex: 27, 468].

## Chatterjee, generalized Lindeberg principle (`chatterjee_lindeberg`, math/0508519v3)

- Theorem 1.1: X, Y random vectors in Rⁿ, Y with independent components; A_i = E|E(X_i | X_1..X_{i-1}) − E Y_i|,
  B_i = E|E(X_i² | X_1..X_{i-1}) − E Y_i²|, M₃ ≥ max_i (E|X_i|³ + E|Y_i|³), f ∈ C³ with |∂_i^r f| ≤ L_r everywhere:
  |E f(X) − E f(Y)| ≤ Σ_i (A_i L₁ + ½ B_i L₂) + (1/6) n L₃ M₃ [pdf: paper.txt:62-74].

## Fan, AMP for rotationally invariant matrices (`fan_rotinv_amp`, 2008.11892v5): the Haar case

- Rectangular bi-rotationally invariant W = Oᵀ Λ Q, O, Q independent Haar, Λ independent with a limit law
  [tex: AMP_orthog.tex:1395-1402, 1629-1645]; the state evolution depends on the rectangular free cumulants of Λ
  [tex: 1428-1431]; iid Gaussian has κ₂ = 1, κ_{2j} = 0 for j ≥ 2 [tex: 1593]. `thm:rect` assumes Var[Λ] > 0
  (`assump:rect`(f)) [tex: 1657]; `cor:degeneraterect` drops it for C¹ Lipschitz functions with ‖λ‖_∞ bounded
  [tex: 1718-1733]. Our inference: m = n and Λ ≡ 1 gives W = OᵀQ, a Haar orthogonal matrix, so the corollary covers
  the alternating W / Wᵀ AMP on it, and nothing else (no general programs).
- Haar conditioning (`prop:orthogconditioning`): for X = QY, Q orthogonal, X, Y of rank k, O has, given X = OY, the
  law of X(XᵀX)^{-1}Yᵀ + Π_{X⊥} Õ Π_{Y⊥}ᵀ with Õ an independent Haar matrix of size n − k [tex: 6519-6531];
  used for Bolthausen-style conditioning [tex: 1751-1770].

## Huang, Du & Xu, NTK with orthogonal initialization (`orth_ntk`, 2004.05867v4)

- Claims that the Gaussian and orthogonal NTKs coincide at infinite width [tex: arxiv.tex:175]. The aim is a
  simultaneous limit [tex: 463, 549], but `prop:output_limit` is stated for widths taken to infinity sequentially
  [tex: 561-563], using a CLT for Tr(BW) with Haar W [tex: 460-463], and the variance step treats
  h_j^{l-1}, h_k^{l-1} as independent at finite width by the inductive hypothesis [tex: 604]. Our reading: not a
  simultaneous-limit proof.

## Out of scope

- Dudeja, Lu & Sen (`dls_semirandom`, 2204.04281v2): memory-free AMP on semi-random S Ψ S matrices
  [tex: main.tex:117, 178].
- Gorini, Jones, Kunisky & Pesenti (`gjkp_universality`, 2604.11729v1): GFOM on one symmetric matrix through its
  traffic distribution; Haar enters only via the Weingarten calculus for the traffic distribution of orthogonally
  invariant matrices, and no Tensor-Programs master theorem is stated [tex: main.tex:101-115, intro.tex:19,
  traffic-dist.tex:63, appendix-weingarten-calculus.tex:6-22].
