# Universality of Tensor Program limits: non-Gaussian and Haar-orthogonal initialization

One note for several papers (task 41): what each proves about replacing iid Gaussian weights, under which
hypotheses, and how. Not yet checked by a second reviewer.

Anchors are relative to `references/papers/<slug>/`. `[tex: F:N]` is line N of the arXiv TeX file F. Two
sources have no TeX: `nongauss_tp` (NeurIPS 2022 only, not on arXiv) and `chatterjee_lindeberg` (arXiv
source not public); their anchors `[pdf: F:N]` are lines of `pdftotext -layout` output:
`nongauss_tp/paper.txt` from `Paper-Conference.pdf` and `nongauss_tp/appendix.txt` from
`supp/neurips_supplementary/appendix.pdf` (proceedings.neurips.cc, hash 8707924df5e207fa496f729f49069446,
files `-Paper-Conference.pdf` and `-Supplemental-Conference.zip`); `chatterjee_lindeberg/paper.txt` from
`arxiv.org/pdf/math/0508519v3`.

## TP III (`tp3`, 2009.10685v3): universality is open there

The Master Theorem is limited to Gaussian matrices; the paper expects universality "through some version of the
Lindeberg Replacement Trick" and leaves it to future work [tex: semicircleLaw.tex:225-228].

## Golikov & Yang, "Non-Gaussian Tensor Programs" (`nongauss_tp`, NeurIPS 2022)

- Program class: Def. 3.1, g^i = W^i x^i, c^i = (1/n) Σ x^i, x^i = φ^i(g^1..g^{i-1}; c^1..c^{i-1}), each W^i a
  matrix A^j or its transpose, reuse allowed; stated equivalent to NETSOR⊤+ [pdf: paper.txt:199-216].
- Setup 3.6: matrices with independent (not necessarily identically distributed) entries, mean 0, variance 1/n,
  k-th moment ≤ ν_k n^{-k/2}; φ^i polynomially smooth (C^∞, every partial derivative polynomially bounded,
  Def. 3.5); initial vectors standard Gaussian; initial scalars with all moments [pdf: paper.txt:285-317].
- Theorem 3.7: every scalar converges to the SAME limit as in the Gaussian Master Theorem, a.s. and in L^p for
  every p [pdf: paper.txt:323-327].
- Theorem D.2 (Lipschitz): matrices with independent sub-Gaussian entries, mean 0, variance 1/n; φ Lipschitz;
  same limit a.s. and in L^1 [pdf: appendix.txt:476-485]. Proof: mollify φ to a Lipschitz polynomially smooth
  φ^δ, ‖x − x^δ‖₂ ≤ √n δ P(‖A^1‖, …, ‖A^L‖) for a polynomial P of operator norms (Lemma D.4), whose moments are
  bounded for sub-Gaussian entries [pdf: appendix.txt:510-533, 615-622]. Corollary D.3: GP limit at
  initialization for programs without transposes, Lipschitz activations [pdf: appendix.txt:491-499].
- Not universal: initial vectors (vector-like parameters: input / output weights, biases) must keep their law;
  ±1 versus N(0, 1) input weights give different limits (Principle 2, example) [pdf: paper.txt:122-131,
  182-185, 276-282].
- Proof technique: interpolation A(t) = Ã cos(πt/2) + A sin(πt/2) (Ã Gaussian) [pdf: paper.txt:498-506], chosen
  so that E ȧ = E aȧ = 0 (Lemma 5.3) [pdf: paper.txt:566-568]; Theorem 5.2: sup_t E|ċ(t)|^p = O(n^{-p/2})
  [pdf: paper.txt:519-523]. The core is an a-priori bound (Lemma J.3): under Setup J.2 (variances allowed BELOW
  1/n, so programs with some entries scaled down stay in the class), for every polynomially smooth ψ and every
  multiset P of matrix entries, sup_α E|∂^P ψ(g_α, …)|^p = O(1), with constants depending on the program only
  through moment and smoothness bounds ("oblivious") [pdf: appendix.txt:1269-1277]. It is proved by induction over
  the program: Taylor-expand in the entries of row α around 0 to the order of the number of singly-occurring
  indices, so that independence and mean zero kill the leading terms, then the Small Moment Condition lemma
  (I.4: E X_P ≤ C n^{-|uniq P|} for all multisets P ⇒ E|Σ_β x_β|^p = O(1)) [pdf: appendix.txt:1165-1180,
  1574-1706]. Lemma K.6 (via the backpropagation program, Prop. K.5): E|∂^P c|^p = O(n^{-p}) for nonempty P
  [pdf: appendix.txt:1856-1889].
- Limitations stated: smooth nonlinearities only for the main theorem; ReLU backward passes are not covered
  [pdf: paper.txt:603-608].

## Chen & Lam, AMP universality (`chen_lam_amp`, 2003.10431v2)

- Symmetric A, independent upper-triangular entries, mean 0, variance 1, σ-sub-Gaussian
  [tex: AMPNonGaussianMay30.tex:222]; generalized AMP u^{[k+1]} = F_k(Â u^{[k]}, u^{[k-1]}, …), F_k Lipschitz,
  one matrix reused, no other matrices [tex: AMPNonGaussianMay30.tex:210-215].
- `thm0`: for Lipschitz φ, (1/n)Σφ(u_i^{[k]}, …) under A minus the same under G → 0 in probability
  [tex: AMPNonGaussianMay30.tex:227-238].
- Technique: interpolation √t A + √(1−t) G; match E Φ and E Φ²; moment control
  sup_i E|∂_P u^{[k]}_i|^p ≤ C^p n^{-mp/2} obtained by a Taylor expansion that extracts the i-th row
  [tex: AMPNonGaussianMay30.tex:336-345].

## Han, entrywise universality of general first-order methods (`han_entrywise`, 2406.19061v2)

- GFOM z^{(t)} = A F_t(z^{(0..t-1)}) + G_t(…) with A symmetric (or rectangular, A and Aᵀ alternating), F, G
  row-separate, allowed to depend on the row index [tex: arxiv_v2.tex:341-351, 492-499].
- `thm:universality`: independent mean-0 entries, matching variances (a variance profile, zeros allowed), ψ₂ norm ≤ K;
  F, G ∈ C³ with polynomially bounded derivatives up to order 3 and Lipschitz; bound
  |E Ψ(z_S(A)) − E Ψ(z_S(B))| ≤ |S|³ Λ_Ψ (KΛ log n (1 + ‖z^{(0)}‖_∞))^{c t³} n^{-1/2} [tex: arxiv_v2.tex:374-398].
  `thm:universality_avg`: only Lipschitz F, G; pseudo-Lipschitz averages, E|…|^q ≤ (…)^{C t³} n^{-1/(C t³)}
  [tex: arxiv_v2.tex:401-416]; asymmetric versions `thm:universality_asym`, `thm:universality_asym_avg` [tex: arxiv_v2.tex:535-570].
- Technique: Chatterjee's Lindeberg principle plus "almost" delocalization of the iterates and of their first
  and second entry derivatives, by a recursive leave-k-out method [tex: arxiv_v2.tex:272-286].

## Wang, Zhong & Fan, AMP universality and tensor networks (`wzf_amp`, 2206.13037v5)

- Generalized Wigner matrices: independent entries, variance profile S/n with row sums → 1, n·max E|W_ij|^p → 0
  for p ≥ 3 [tex: universalityAMP.tex:481-521]; `thm:Wigner`: the GOE state evolution holds for AMP with
  continuous, polynomially growing, Lipschitz-in-iterates u_t, given ‖W‖_op < C a.s. eventually
  [tex: universalityAMP.tex:523-556]. Also generalized invariant (permutation-and-sign invariant) ensembles.
- Technique: moment method on tensor networks plus polynomial approximation [tex: universalityAMP.tex:254-262].

## Bayati, Lelarge & Montanari (`blm_amp`, 1207.7321v2)

- Symmetric A, independent sub-Gaussian entries with scale C/N, polynomial f of bounded degree; `thm:Universality`:
  averages of polynomials of the iterates have the same expectation for two such ensembles with equal variances
  [tex: aap1010.tex:699-760]. Technique: moment method (sketch [tex: aap1010.tex:942-960]; WZF's description
  [tex: universalityAMP.tex:254-262]).

## Hanin, random networks as Gaussian processes (`hanin_gp`, 2107.01562v1)

- Fully connected networks, iid weights from μ with mean 0, variance 1 and all moments finite, Gaussian biases,
  σ absolutely continuous with polynomially bounded derivative [tex: NN_GP.tex:124-139]; `T:NNGP`: weak
  convergence to the GP in C⁰ of a compact input set; the first-layer law is not universal
  [tex: NN_GP.tex:145-165]. Forward pass at initialization only.
- Technique: conditional on layer ℓ, layer ℓ+1 coordinates are independent sums (CLT); collective observables
  satisfy an LLN; non-Gaussian weights by a Lindeberg swap one layer at a time from the top
  [tex: NN_GP.tex:167-178, 404-450].

## Chatterjee, generalized Lindeberg principle (`chatterjee_lindeberg`, math/0508519v3)

- Theorem 1.1: |E f(X) − E f(Y)| ≤ Σ_i (A_i L₁ + ½ B_i L₂) + (1/6) n L₃ M₃ with L_r ≥ sup |∂_i^r f| (sup over
  all x) and A_i, B_i the conditional first / second moment mismatches [pdf: paper.txt:62-74].

## Fan, AMP for rotationally invariant matrices (`fan_rotinv_amp`, 2008.11892v5): the Haar case

- Rectangular bi-rotationally invariant W = Oᵀ Λ Q, O, Q independent Haar, Λ independent with a limit law
  [tex: AMP_orthog.tex:1395-1402, 1629-1645]; the state evolution depends on the rectangular free cumulants of Λ
  [tex: AMP_orthog.tex:1428-1431]; iid Gaussian has κ₂ = 1, κ_{2j} = 0 for j ≥ 2 [tex: AMP_orthog.tex:1593].
  `thm:rect` assumes Var[Λ] > 0 in its nondegeneracy condition `assump:rect`(f) [tex: AMP_orthog.tex:1657]; `cor:degeneraterect` drops
  that condition for C¹ Lipschitz functions with ‖λ‖_∞ bounded [tex: AMP_orthog.tex:1711-1733], so it covers a
  Haar orthogonal matrix (all singular values 1).
- Haar conditioning (`prop:orthogconditioning`): given X = OY (rank k), O has the law of
  X(XᵀX)^{-1}Yᵀ + Π_{X⊥} Õ Π_{Y⊥}ᵀ with Õ an independent Haar matrix of size n − k
  [tex: AMP_orthog.tex:6519-6531]; used for Bolthausen-style conditioning [tex: AMP_orthog.tex:1751-1770].

## Huang, Du & Xu, NTK with orthogonal initialization (`orth_ntk`, 2004.05867v4)

- Claims that the Gaussian and orthogonal NTKs coincide at infinite width. The NNGP step (`prop:output_limit`) takes the
  layer widths to infinity sequentially [tex: arxiv.tex:561-563], using a CLT for Tr(BW) with Haar W
  [tex: arxiv.tex:460-463]; the variance step treats h_j^{l-1}, h_k^{l-1} as independent at finite width
  [tex: arxiv.tex:604]. Not a simultaneous-limit proof.

## Not relevant here

Dudeja, Lu & Sen (`dls_semirandom`, 2204.04281v2): memory-free AMP on semi-random S Ψ S matrices
[tex: main.tex:117, 178]. Gorini, Jones, Kunisky & Pesenti (`gjkp_universality`, 2604.11729v1): GFOM via traffic
distributions, including Weingarten calculus for Haar matrices [tex: main.tex:101-115,
appendix-weingarten-calculus.tex:6-22]. Agazzi, Mosig García & Trevisan (2607.06290v1): quantitative GP limits of
Tensor Programs with Gaussian weights only [tex: introduction.tex:235].
