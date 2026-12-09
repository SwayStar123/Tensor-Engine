# P450 round 2, task B — the trained-program CLT with √n-centring, and its consequences

> **Status note.** Some verdicts here are superseded by later P450 parts; `../../P450.md` (§1 verdicts, §9 cross-check) is authoritative.

Scripts: `results/pro_answers/P450/scripts/round2/b/` (numbers below were computed with them; seeds fixed in the
files); numbers marked "referee" come from `scripts/round2/ref_b/`. Givens cited by file and number (`P450/T1b.md` Thm 2.1 etc.). "TP limit" = the deterministic limit of the
given Master Theorems (population-regression recursion, §3.1(a); T1a Thm C).

## 0. Verdicts

| # | Item | Verdict |
|---|---|---|
| R | **Lemma R** (exact iid-row representation): every NETSOR⊤⁺ program — any reuse of each matrix as W and Wᵀ, scalar feedback, Borel nonlinearities — has, at every width n, the law of a *row-wise* system on an iid array: rows are functions of (ω_i; finitely many scalars), scalars are empirical means of such functions or maps of earlier scalars | **PROVED** (§1). The law part, feedback included, is already in Lean: `TensorEngine.Programs.GenX.resampleGen_law` (`General/X/LawG.lean`), whose input map is a measurable map of the whole answer array |
| Z | **Lemma Z** (sequential plug-in CLT on iid rows) | **PROVED** (§2), elementary |
| 1 | **Thm 1** (trained-program CLT, smooth maps): joint CLT of all scalars of a program after k steps at fixed batch, matrices trained by SGD ± momentum ± weight decay or Muon (H-Mu), vectors / scalars by any C¹ update, W used as W and Wᵀ | **PROVED** under (S) C¹ with polynomially bounded derivatives, (RS) rank stability and Gaussian matrices. **Centring = the TP limit Θ̊** (in law) (no n^{−½} bias; the Ż / transpose terms enter the covariance, not the mean). Covariance = Var of an explicit influence function. Polynomial programs with Gaussian initial vectors: E Θ_n − Θ̊ = O(1/n) exactly (Prop 2.2). n-dependent constants c_n: centring Θ̊(c_n) (Prop 2.3). (RS) fails at an SGD step with a vanishing loss factor; restored by a rewrite for C² maps (Remark 1.1), not for relu / sign |
| 1′ | Models A (vector through a square W used as W, Wᵀ, W) and B (two-hidden-layer MLP), one SGD step | **PROVED** (instances of Thm 1), explicit covariance; Monte Carlo agrees (§3; referee reproduced). Dropping the transpose / projection fluctuations is wrong by 13% in B. Bias O(1/n), n·bias ≈ −0.25 in A (referee) |
| 3 | **Thm 3** (discontinuous row-wise maps) | **PROVED** under (BL) boundary-layer bound + (D) differentiability of the population map. Structural coverage (Prop 4.2): single-kink rows (relu at one layer, sign / Lion of one gradient row, Adam with two independent innovations); several nested kinks: sketch. Still √n-Gaussian and **still centred at Θ̊**; the derivative carries an extra *flip-surface* term E[jump·δ(κ)·∂κ]. The fluctuation of the number of rows crossing a discontinuity is O(n^{−¾}): negligible (§4) |
| 3′ | Goal 3 classification ((1/n)Σ sign(a_i + n^{−½}b_i)) | **PROVED**: bounded density at the discontinuity ⇒ √n-Gaussian, shift 2p_a(0)E[b \| a = 0] (Prop 4.3). (D) cannot be dropped: in three program examples where it fails the centred √n-Gaussian conclusion fails: log-singular density (a = Z₁Z₂) ⇒ Gaussian at rate √n/log n; a = Z³ ⇒ rate n^{−1/6}, limit 2p(0)ξ^{1/3}, non-Gaussian; atom ⇒ O(1), in law (Prop 4.4). "(D) fails ⇒ CLT fails" in general: **withdrawn** (false: a kinked map read at a scalar with zero CLT variance) |
| 3″ | Entrywise-trained *matrices* (Adam / sign / Lion on hidden W: Outer instructions) | **OPEN** except factorising cases (B = 1 first step; histories proportional to one rank-one pattern), which are row-wise and covered. Obstruction stated in §4.5 |
| 2 | **Thm 2** (in-law theorem, T1b item 2 as phrased) in the row-wise class | (i) **PROVED**: AEC is not needed in the row-wise class (a ULLN on iid rows replaces it); (Θ_n(ζ_n), ζ_n) ⇒ (F(ζ), ζ) with ζ the centred Gaussian limit of the blown-up degenerate scalars and NA required only at the graph points, ζ-a.e. (ii) Second-generation degeneracies: **REFUTED as stated** (referee's counterexample: P(b′ > 0) → 0.714, not ½; the √n-scale drift of blown-up rows was dropped); corrected statement with drift **OPEN** |
| ½ | **Cor 5.2 (½-law)**: one degenerate scalar read by a positively 0-homogeneous map, fixed constants, pre-read program in Thm 1/3's class, nonzero CLT variance ⇒ regime law ½/½; several ⇒ centred-Gaussian orthant probabilities | **PROVED for first-generation degenerate scalars** (b_n a scalar of a program satisfying (D); second-generation scalars violate (D), as in M1's example). Needs fixed constants (necessary: Prop 1.4(b) of T1b, Lion window of Prop 6.4) |
| 2(a) | T1b later steps: in-law limits when a degenerate scalar appears at a trained step | **PROVED for first-generation degeneracies** in the row-wise class under (RS) ((N1) = Thm 1/3, (N2) = Thm 2(i)). Second-generation: **OPEN**. Under SGD-trained matrices with a vanishing loss factor: covered for C² maps via Remark 1.1, otherwise excluded. Outer-trained matrices: **OPEN** (needs 3″) |
| 2(b) | Attention score change at k ≥ 3 under sign / Adam / Lion | **ΔS₃ has an atom of mass ½ at 0 (PROVED**, Prop 6.2: P = 2, frozen W_K, trained W_Q and readout; the step-1 and step-2 W_Q updates cancel exactly, so the trained factor Δq is dead w.p. → ½). This is **not** an (LA) failure: ρ₃ is 0/0 there, and on {Δq ≠ 0} ρ₃ = ±ρ̄ ≠ 0 deterministically, for every optimizer (Adam included, on or off β₂ = β₁(2+β₁)). Refutation of (LA) for ρ₃ at k = 3 in attention: **OPEN** (weight decay does not repair it, §6(b)). W_Q and W_K both trained: **OPEN** |
| 2(c) | Mixed Adam case | **PROVED** in the row-wise class (Prop 6.3): rows with any training-scale history entry forget the CLT-scale ones (deterministic); rows with all entries at CLT scale read the row germ Q₀((∇_ϑG_l(ω)·ζ)_l), ζ the centred Gaussian of Thm 1/3, in law by Thm 2(i) (first generation). Matrices: **OPEN** |
| 2(c′) | Lion's trained-step Ex 6.2 cancellation | **PROVED** (Prop 6.4): at η* the step-2 update is ±η sign(x) with probability ½ each; in the window η* + λn^{−½}, P(+) → Φ(λ(1−β₁)E\|x\|/s) with s explicit; Monte Carlo agrees (referee: 0.497 / 0.734 at n = 10⁵) |
| MB | By-product: Master Theorem for row-wise programs with polynomial growth and a.e.-continuous maps, with feedback, **without (MB)** | **PROVED** under (RS), convergence in probability (Cor 5.3). Covers gates / GLU, polynomial φ, SGD-trained norm gains when no matrix is trained entrywise. With entrywise-trained matrices (Outer) (MB) stays OPEN |

**What the trained CLT does not settle.** Second-generation degeneracies (Thm 2(ii)); Outer instructions (entrywise
optimizers on matrices) beyond one factorising step; an (LA) failure for the attention ρ₃; the necessity of (RS); the
d = ½ seed of T3.4 (not attempted).

---

## 1. Lemma R: exact iid-row representation

**Program class 𝒫.** Width n; matrices W^{(1)}, …, W^{(M)} (n×n, iid N(0, σ_m²/n)); initial vectors with iid rows
z_i ~ ν₀ (all moments; Gaussian init, the input layer Uξ_u with U ∈ ℝ^{n×d}, readouts, biases); fixed constants.
Instructions, in order:
- MatMul g = W x or g = Wᵀ x (any number of uses of each W in either orientation);
- Nonlin x = φ(g¹, …, g^m; θ) row-wise, φ Borel;
- Moment θ = (1/n)Σ_i ψ(g_i; θ′);
- Scalar θ = s(θ′).

Training at fixed batch for k steps by **SGD ± momentum ± weight decay** is in 𝒫: ΔW x = Σ_u c_u r_u (s_uᵀx/n) with
Moment coefficients, and W_k = (1−ηλ)^k W₀ + (finite rank) for weight decay. So is **Muon under (H-Mu)** (P448's exact
reduction: ΔW x = −λA Q′(Bᵀx/n) with Q′ a smooth function of Gram moments where the Frobenius limit is > 0), and every
**entrywise update of a vector or scalar parameter** (SGD, Adam, sign, Lion: a Nonlin of rows). Not in 𝒫: entrywise
maps of *matrix* gradients (Adam / sign / Lion on hidden W), which are Outer instructions.

**Lemma R.** Fix a matrix W of a program in 𝒫 and a MatMul g = W x. Let X (resp. U) be the matrix of the earlier inputs
of forward (resp. transposed) uses of W, Y = WX and V = WᵀU their answers, and 𝔉 the σ-field of every vector and
scalar computed before g. On {X, U have full column rank}, the conditional law of W given 𝔉 is that of
E + Π_U^⊥ W̃ Π_X^⊥, E := Y X⁺ + (U⁺)ᵀ Vᵀ Π_X^⊥, X⁺ = (XᵀX)^{−1}Xᵀ, W̃ an independent copy of W. Hence, given 𝔉,

  g =_d Y c + U d + s (e − U β),  c = (XᵀX/n)^{−1}(Xᵀx/n),  d = (UᵀU/n)^{−1}(Vᵀ(x − Xc)/n),
  s² = σ²‖x − Xc‖²/n,  β = (UᵀU/n)^{−1}(Uᵀe/n),  e ~ N(0, I_n) independent of 𝔉,

and the transposed case swaps the roles. Consequently, writing ω_i = (z_i, e_{1,i}, …, e_{N,i}) (one fresh coordinate
per MatMul), the joint law of all vectors and scalars of the program equals that of the **row system**: every vector
is x_i = X(ω_i; ϑ_n) and every scalar is ϑ_{n,k} = (1/n)Σ_i h_k(ω_i; ϑ_{n,<k}) or ϑ_{n,k} = S_k(ϑ_{n,<k}), where ϑ_n
collects the program's moments and Scalars and the *conditioning moments* (entries of XᵀX/n, Xᵀx/n, UᵀU/n, Vᵀ(·)/n,
Uᵀe/n, s²). The ω_i are iid.

*Proof.* Induction over the uses of W, carrying the invariant "(answers so far, Π_U^⊥ W Π_X^⊥) has the law of
(answers, Π_U^⊥ W̃ Π_X^⊥) with W̃ independent of the answers". It holds before the first use. Consistency of E:
EX = Y, and EᵀU = (X⁺)ᵀYᵀU + Π_X^⊥V = Π_X V + Π_X^⊥V = V, using YᵀU = XᵀWᵀU = XᵀV. Step (forward use; transposed is
symmetric): the query x is 𝔉-measurable. If Π_X^⊥x = 0, then g = Yc exactly. Otherwise put p = Π_X^⊥x/‖Π_X^⊥x‖. Then
W x = E x + Π_U^⊥ W̃ Π_X^⊥ x = Ex + ‖Π_X^⊥x‖ Π_U^⊥ W̃p. Given the answers, p is fixed and W̃ is Gaussian, so W̃p ~
N(0, σ²/n·I) is independent of W̃(I − ppᵀ). The new answer is (answers-measurable) + ‖Π_X^⊥x‖Π_U^⊥(W̃p), and the new
unrevealed part Π_U^⊥ W̃ (I − ppᵀ) Π_X^⊥ = Π_U^⊥ W̃ Π_{[X,x]}^⊥ is independent of W̃p and of the answers, which is the
invariant at the next use. Ex = Y c + U(UᵀU)^{−1}VᵀΠ_X^⊥x = Yc + Ud, and ‖Π_X^⊥x‖W̃p =_d s e with e standard. Other
matrices and initial vectors are independent and untouched. Nonlin / Moment / Scalar instructions are deterministic
functions of what precedes. Row form: every term above is a row-wise linear combination with scalar coefficients that
are moments of earlier rows (β is the moment (1/n)Σ_i U_i e_i times an inverse Gram), so induction over instructions
gives x_i = X(ω_i; ϑ_n). ∎

*Rank.* Full column rank is replaced, as in the Lean proof, by retained Gram–Schmidt sets. For the CLT I use:

**(RS) rank stability.** For each W and each orientation, every MatMul input is either *retained* — the limit Gram of
the retained inputs, it included, is nonsingular — or an exact (a.s., every n) linear combination, with scalar
coefficients, of earlier retained inputs (then rewrite W(Σc_j x_j) = Σc_j Wx_j). Under (RS) the conditioning moments
are C^∞ functions of moments near their limits (inverse Grams, s = √s² at s̊² > 0).

**Remark 1.1 ((RS) under a vanishing loss factor) — PROVED for C² maps.** If an SGD step has χ̊ = 0, a later MatMul
input is x′ = x + O_P(n^{−½}) of an earlier one, so s̊² = 0 and (RS) as stated fails (referee S4). Rewrite each such
input in integral Taylor form: x′ = φ(h + χδh) = φ(h) + χD(χ), D(χ) := ∫₀¹φ′(h + sχδh)ds·δh, and linear updates
(u₁ = u − ηχa) as they stand; query W on x and on D (resp. a) separately, W x′ = Wx + χ WD(χ). The rewritten program
has the same vectors (an exact identity), hence the same law. D is a Nonlin that is C¹ in the scalar χ when φ is C²
with polynomially bounded φ″, and (RS) for the rewritten program is a condition on the limit Gram of (x, D̊), checkable
from the TP limit. For relu / sign, D(χ) is not C¹ in χ and the exclusion stands.

*Lean.* The law part with feedback is already formalised: `TensorEngine.Programs.GenX.resampleGen_law`
(`Proofs/Programs/General/X/LawG.lean`) takes an input map that is a measurable map of the whole answer array, and
`X/MDefs.lean` instantiates it for NETSOR⊤⁺ moments (`fibreG` is the rank-one step above). What is not in Lean: the
algebraic identification of its Gram–Schmidt resampled form with the c, d, β regression form used here, and initial
vectors.

**Limit.** The population version of the row system (P_n → P, frozen scalars) is the population-regression recursion of
§3.1(a) (Lean `Measurable/Limit.lean`: μ_{k+1} = law of (u, c_*ᵀY(u) + d_*ᵀU(u) + √q_* N)), with β̊ = P[U e] = 0. So its
limit ϑ̊ is the TP limit Θ̊ together with the limits of the conditioning moments. The projection term sβU is invisible
in the LLN and enters the CLT.

---

## 2. The CLT for smooth programs

### Lemma Z (sequential plug-in CLT) — PROVED

Let ω₁, ω₂, … be iid with law P on ℝ^D, P_n their empirical measure and 𝔾_n = √n(P_n − P). Scalars ϑ_{n,1..m} are
defined sequentially by ϑ_{n,k} = P_n h_k(·; ϑ_{n,<k}) (moment) or ϑ_{n,k} = S_k(ϑ_{n,<k}) (scalar). The limits ϑ̊ are
defined by the same recursion with P. Assume:
- (Z1) for each moment k: on a convex neighbourhood B_k of ϑ̊_{<k}, ϑ ↦ h_k(ω; ϑ) is C¹ for every ω, and
  |h_k| + |∇_ϑ h_k| ≤ M_k(ω) with E M_k² < ∞;
- (Z2) each S_k is C¹ near ϑ̊_{<k}.

Then ϑ_n → ϑ̊ a.s., and √n(ϑ_n − ϑ̊) = 𝔾_n IF + o_P(1) ⇒ N(0, Var_P IF), where the influence function is

  IF_k(ω) = h_k(ω; ϑ̊) − ϑ̊_k + Σ_{l<k} J_{kl} IF_l(ω)  (moment),  IF_k = Σ_{l<k} J_{kl} IF_l  (scalar),

with J_{kl} = E ∂_{ϑ_l} h_k(ω; ϑ̊) resp. ∂_l S_k(ϑ̊). Equivalently √n(ϑ_n − ϑ̊) ⇒ N(0, (I−J)^{−1}Σ_H(I−J)^{−T}),
Σ_H = Cov_P(h_k(·; ϑ̊))_k; J is strictly lower triangular.

*Proof.* Induction on k. Suppose ϑ_{n,<k} → ϑ̊_{<k} a.s. and √n(ϑ_{n,<k} − ϑ̊_{<k}) = 𝔾_n IF_{<k} + o_P(1).
Scalar k: the delta method. Moment k: on the a.s. event that ϑ_{n,<k} ∈ B_k eventually, with Θ_k(ϑ) := P h_k(·; ϑ),
  ϑ_{n,k} − ϑ̊_k = (P_n − P)h_k(·; ϑ̊) + [Θ_k(ϑ_n) − Θ_k(ϑ̊)] + (P_n − P)[h_k(·; ϑ_n) − h_k(·; ϑ̊)].
1. *Consistency.* The last two terms are ≤ (P_n + P)M_k·|ϑ_n − ϑ̊| → 0 a.s. (mean value theorem), and the first → 0
   by the SLLN.
2. *Middle term.* ∇h_k is continuous in ϑ and dominated by M_k, so Θ_k is C¹ with ∇Θ_k = P∇h_k (dominated
   convergence). Hence the middle term is J_{k,<k}(ϑ_n − ϑ̊) + o(|ϑ_n − ϑ̊|).
3. *Last term.* Write h_k(ϑ) − h_k(ϑ̊) = ∇h_k(ϑ̊)(ϑ − ϑ̊) + r(·; ϑ) with |r(ω; ϑ)| ≤ m_δ(ω)|ϑ − ϑ̊| for |ϑ − ϑ̊| ≤ δ,
   where m_δ(ω) := sup_{|ϑ′−ϑ̊|≤δ}|∇h_k(ω; ϑ′) − ∇h_k(ω; ϑ̊)| ≤ 2M_k and m_δ → 0 pointwise. Then
   (P_n − P)[∇h_k(ϑ̊)](ϑ_n − ϑ̊) = O_P(n^{−½})·O_P(n^{−½}), and |(P_n − P)r(·; ϑ_n)| ≤ (P_n m_δ + P m_δ)|ϑ_n − ϑ̊|
   on {|ϑ_n − ϑ̊| ≤ δ}, with P_n m_δ → P m_δ a.s. and P m_δ → 0 as δ → 0. So √n·(last term) = o_P(1).

Thus √n(ϑ_{n,k} − ϑ̊_k) = 𝔾_n h_k(·; ϑ̊) + J_{k,<k}√n(ϑ_{n,<k} − ϑ̊_{<k}) + o_P(1), which is the recursion. The
multivariate CLT for 𝔾_n of the L² vector (h_k(·; ϑ̊))_k finishes the proof. ∎

"a.s." here (and in Lemma Z′, Thm 2, Cor 5.3) refers to the row coupling. The executed program equals the row system
only in law at each n, so for it the convergence is in probability.

### Theorem 1 (trained-program CLT, smooth maps) — PROVED

**Hypotheses.** A program in 𝒫 (in particular k steps at fixed batch B of SGD ± momentum ± weight decay, or Muon
under (H-Mu), on matrices; any C¹ update on vectors and scalars; any smooth loss) with n-independent constants, and:
- **(S)** every Nonlin φ and Moment ψ is C¹ in (g, θ), with value and gradient ≤ C(1 + |g|)^p uniformly for θ near θ̊;
  every Scalar map is C¹ near θ̊ (ℓ′, 1/√· at positive energy for RMSNorm / LayerNorm, softmax over fixed positions,
  Muon's core at τ̊ > 0);
- **(RS)** as in §1.

**Conclusion.** Let Θ_n be the vector of all the program's scalars (moments, Scalars, loss factors χ_u, test averages
(1/n)Σ τ(x_i) for C¹ polynomially bounded τ) and Θ̊ its TP limit. Then

  √n(Θ_n − Θ̊) ⇒ N(0, Σ),  Σ = Var_P(IF_Θ),

with IF computed by Lemma Z on the row system of Lemma R. The limit is **centred**: the right centring is the TP limit
Θ̊ itself. The Ż (transpose) terms enter through the fluctuations of d (regression on transposed uses) and of the
projection coefficient β (whose limit is 0); they change Σ, not the centring.

*Proof.* By Lemma R, Θ_n has at every n the law of the corresponding scalars of the row system. Under (S) and (RS),
each row function h_k(ω; ϑ) is a composition of C¹ maps with polynomially bounded derivatives (φ, ψ, linear
combinations with scalar coefficients, the C^∞ conditioning maps near their limits). So h_k and ∇_ϑ h_k are ≤
C(1 + |ω|)^{p′} uniformly on a neighbourhood of ϑ̊, which is (Z1) since ω has all moments. Lemma Z gives the CLT for the
row system, centred at its population limit, which is Θ̊ (§1, "Limit"). Equality in law transfers the statement. ∎

**Hypothesis status.**
- (S): C¹ is *for convenience*; Thm 3 replaces it by (BL) + (D). Some differentiability of the population map is
  *necessary* for a centred √n-Gaussian limit (Prop 4.4: log-singular and cube-root cases).
- (RS): used by the proof (inverse Grams and √s² must be differentiable at the limit). Its necessity is **OPEN**.
- Gaussian matrices: *needed by the proof* (Lemma R is exact only for Gaussian W). I do not claim they are necessary for
  the conclusion (the referee calls them necessary; that is true of the method, and no non-Gaussian counterexample to
  the conclusion is known to me). Gaussian initial vectors: *for convenience* in Thm 1 (E M_k² < ∞ is what is used);
  used by Prop 2.2.
- (RS): excludes SGD steps with χ̊ = 0 unless Remark 1.1's rewrite applies (C² maps).
- n-independent constants: *necessary* for centring at Θ̊ (Prop 2.3; T1b Prop 1.4(b); Prop 6.4's window).
- No Outer instruction: needed by the proof (§4.5).
- No (MB), no ND beyond (RS), no PL hypothesis.

### Prop 2.2 (polynomial programs: bias O(1/n) exactly) — PROVED

If every φ, ψ, Scalar map is a polynomial (SGD ± momentum, polynomial φ, MSE; no normalisers) and the initial vectors
are Gaussian, then for every scalar, E Θ_n = Θ̊ + Σ_{j=1}^{J} a_j n^{−j}. (General initial laws ν₀: unproved.)

*Proof.* Θ_n is a polynomial in the entries G_{ab} of √n·W (iid standard), in the initial rows, and in n^{−1}. A monomial
in the G's has expectation 0 unless its degree is even, and then it carries n^{−deg/2}, an integer power. Index sums
contribute integer powers of n. So E Θ_n is a Laurent polynomial in n. It converges to Θ̊: X_n := Θ_n − Θ̊ is a
polynomial of degree ≤ d (fixed by the program) in independent Gaussians, so hypercontractivity gives
‖X_n‖₄ ≤ 3^{d/2}‖X_n‖₂ and Paley–Zygmund gives P(|X_n| ≥ ½‖X_n‖₂) ≥ (9/16)3^{−2d}. Since X_n → 0 in probability
(Master Theorem), ‖X_n‖₂ is bounded, hence ‖X_n‖₄ is bounded, X_n is UI and E X_n → 0. So E Θ_n has no positive powers
of n, and its constant term is Θ̊. ∎

So for polynomial programs no half-integer power of n appears in the mean at any order. For smooth programs Thm 1 gives
the centring in law; a full Edgeworth expansion is not attempted.

### Prop 2.3 (n-dependent constants) — PROVED

Let the constants c_n → c̊ (learning-rate schedules, ε_n, targets y_n) enter the row functions, and let (Z1) hold
jointly in (ϑ, c) near (ϑ̊, c̊). Then √n(Θ_n − Θ̊(c_n)) ⇒ N(0, Σ(c̊)), where Θ̊(c) is the TP limit at constants c.

*Proof.* Lemma Z with the population recursion recentred at ϑ̊_n := Θ̊(c_n). Steps 1–3 hold uniformly in c near c̊,
because the envelope and the modulus m_δ can be taken uniform in c. ∎

So the deterministic part of a √n-scale perturbation of the constants is a centring shift
√n(Θ̊(c_n) − Θ̊(c̊)) ≈ ∇_cΘ̊·√n(c_n − c̊). T1b Prop 1.4(b) (y_n = n^{−½}y₀) is the instance with ∇_c ≠ 0.

---

## 3. Explicit instances: W used as W and Wᵀ after one SGD step

tanh, η = 0.7, target y = 1, σ_W = 1, B = 1. `models.py`, `clt_AB.py`, `quad.py`, `check_rep.py`.

**Model A (one hidden square layer, W used as W, Wᵀ, W).** u, v ∈ ℝⁿ iid N(0,1), f = (1/n)⟨v, φ(Wu)⟩, loss ½(f − y)²,
SGD in μP form: u₁ = u − ηχ₀Wᵀdh, W₁ = W − ηχ₀ dh uᵀ/n, v₁ = v − ηχ₀φ(h), with h = Wu, dh = v⊙φ′(h), χ₀ = f₀ − y.
Then f₁ = (1/n)⟨v₁, φ(W₁u₁)⟩ and W₁u₁ = Wu − ηχ₀W(Wᵀdh) − ηχ₀dh(uᵀu₁/n).

Row system (Lemma R), ω = (u, v, e₁, e₂, e₃) iid N(0, I₅). Scalars in order:
q = P_n u²; f₀ = P_n vφ(h); A = P_n h·dh; D = P_n dh²; B = P_n u e₂; C_ua = P_n u a; C_aa = P_n a²; E₃ = P_n dh·e₃;
C_uu₁ = P_n u u₁; f₁ = P_n v₁φ(g). Rows:
- h = √q e₁, dh = vφ′(h);
- a = (A/q)u + √D(e₂ − (B/q)u) (= Wᵀdh; A/q is the Ż coefficient, B the projection);
- u₁ = u − ηχa;
- Wa = (C_ua/q)h + (s₃²/D)dh + s₃(e₃ − (E₃/D)dh), s₃² = C_aa − C_ua²/q;
- g = h − ηχWa − ηχ C_uu₁ dh, v₁ = v − ηχφ(h).

Limits: q̊ = 1, f̊₀ = 0, Å = B̊ = C̊_ua = E̊₃ = 0, D̊ = C̊_aa = κ₂ := Eφ′(Z)² = 0.4644029, C̊_uu₁ = 1, and
f̊₁ = E[(v + ηyφ(e₁)) φ(e₁ + ηy(2vφ′(e₁) + √κ₂ e₃))] = 0.6318725 (Gauss–Hermite, 80³ nodes). The Ż term of WWᵀdh is
dh (coefficient C̊_aa/D̊ = 1): together with the ΔW term it gives the factor 2 in g̊. The explicit covariance is
Var(IF_{f₁}) with IF from Lemma Z. The first entries are closed-form: IF_{f₀} = vφ(e₁),
IF_A = e₁vφ′(e₁), IF_B = u e₂. So Var √n f₀ → Eφ(Z)² = 0.3942, the Ż-coefficient fluctuation √n A/q ⇒
N(0, E[Z²φ′(Z)²]), and Cov(√n f₀, √n A) → E[Zφ(Z)φ′(Z)].

**Model B (two-hidden-layer MLP).** h₁ = U (input ξ = 1, U ∈ ℝⁿ iid N(0,1)), x₁ = φ(h₁), h₂ = Wx₁,
f = (1/n)⟨v, φ(h₂)⟩. One SGD step on U, W, v: the backward uses Wᵀ, and the step-1 forward uses W on x₁′ = φ(U₁). The
row system has the same shape, with the transposed reveal dx₁ = Wᵀdh₂ = (A/q₁)x₁ + √D(e₂ − (B/q₁)x₁), and
Wx₁′ = (C/q₁)h₂ + (D_r/D)dh₂ + s₃(e₃ − (E₃/D)dh₂), where D_r = P_n dx₁·(x₁′ − (C/q₁)x₁).

**Numbers.**
- *Lemma R at n = 30* (20 000 executed networks vs 20 000 row systems): KS p-values 0.32 / 0.58 (A: f₀, f₁) and
  0.76 / 0.46 (B); the means and sds agree to 3 digits.
- *Theory (Lemma Z; J by central differences on 4·10⁶ rows):*

| | Var √n f₀ | Var √n(f₁ − f̊₁) | Cov | Var f₁ with A, B, E₃(, D_r) fluctuations dropped |
|---|---|---|---|---|
| A | 0.3943 | 0.3642 | 0.2136 | 0.3612 |
| B | 0.2364 | 0.2562 | 0.1487 | 0.2219 |

- *Executed networks* (explicit n×n W, centred at the quadrature limit f̊₁; `clt_AB.py`):

| | n | reps | mean √n(f₁ − f̊₁) (se) | Var √n f₀ | Var √n(f₁ − f̊₁) | Cov |
|---|---|---|---|---|---|---|
| A | 250 | 8000 | −0.0129 (0.0067) | 0.3911 | 0.3614 | 0.2097 |
| A | 1000 | 4000 | −0.0096 (0.0097) | 0.4063 | 0.3728 | 0.2229 |
| B | 250 | 8000 | −0.0017 (0.0056) | 0.2355 | 0.2537 | 0.1466 |
| B | 1000 | 4000 | −0.0044 (0.0081) | 0.2415 | 0.2619 | 0.1519 |

All within 1.5 sampling se of theory (se of a variance ≈ Var·√(2/reps): 0.006 / 0.008 for A, 0.004 / 0.006 for B).
The means are consistent with zero centring. The n = 250 mean of A (−1.9 se) is the O(1/n) bias: the referee's row
system (10⁵–4·10⁵ reps) gives n·mean(f₁ − f̊₁) = −0.259 / −0.244 / −0.224 / −0.37 (se 0.12) at n = 60 / 250 / 1000 /
4000, i.e. √n·bias ≈ −0.25/√n = −0.016 at n = 250, and no n^{−½} term. (Model A is tanh, so this supports Thm 1's
centring, not Prop 2.2.) In B the variance that drops the transpose / projection fluctuations (0.2219) is 8 se below
the n = 250 run: those fluctuations contribute +0.034 (13%) to Var f₁ in B and +0.003 in A. They are part of the CLT,
and dropping them gives the wrong covariance. (Runs at n = 4000 were stopped at the 5-minute script budget.)

---

## 4. Discontinuous row maps: sign / Adam / Lion on vectors and scalars, relu

### Lemma Z′ — PROVED

Lemma Z holds with (Z1) replaced by:
- (Z1′) |h_k(ω; ϑ)| ≤ M_k(ω), E M_k² < ∞, for ϑ ∈ B_k;
- **(BL)** for some C, α, r₀ > 0 and all ϑ′ ∈ B_k, r ≤ r₀:
  P[sup_{|ϑ−ϑ′|≤r} |h_k(·; ϑ) − h_k(·; ϑ′)|²] ≤ C r^α;
- **(D)** Θ_k(ϑ) = P h_k(·; ϑ) is differentiable at ϑ̊_{<k}.

The conclusion holds with J_{kl} = ∂_lΘ_k(ϑ̊), which is in general **not** P ∂_l h_k.

*Proof.*
1. Cover B_k by a grid of mesh r. The pairs (inf, sup over a cell) are brackets of L²-size ≤ 2√C r^{α/2}, and there
   are O(r^{−dim}) of them, so ∫₀¹ √(log N_[](ε)) dε < ∞. The class {h_k(·; ϑ) : ϑ ∈ B_k} is therefore P-Donsker (van
   der Vaart, *Asymptotic Statistics*, Thm 19.5), hence Glivenko–Cantelli.
2. (BL) makes Θ_k continuous. Consistency follows by induction.
3. P(h_k(ϑ_n) − h_k(ϑ̊))² ≤ C|ϑ_n − ϑ̊|^α → 0 in probability, so 𝔾_n[h_k(ϑ_n) − h_k(ϑ̊)] = o_P(1) (vdV Lemma 19.24).
4. Hence ϑ_{n,k} − ϑ̊_k = (P_n − P)h_k(ϑ̊) + Θ_k(ϑ_n) − Θ_k(ϑ̊) + o_P(n^{−½}), and (D) linearises the middle term. ∎

### Theorem 3 (CLT with discontinuous row maps) — PROVED

Theorem 1 holds for programs in 𝒫 whose row functions (after Lemma R) satisfy (Z1′), (BL) and (D) instead of (S).
Which programs satisfy (BL) and (D) structurally is Prop 4.2: rows with a single kink (relu at one layer, sign / Lion of
one gradient row, 0-homogeneous reads of one argument), and Adam rows under its two-innovation condition. Nested kinks
(a kink argument that itself contains an upstream kink) are a sketch (Prop 4.2, last paragraph).

The limit is again N(0, Var IF) **centred at Θ̊**. Each discontinuity adds to J the **flip-surface term**. For
h = h₊1{κ > 0} + h₋1{κ < 0} with smooth pieces and kink argument κ(ω; ϑ):

  ∂_ϑ P h = P[∂_ϑh] + E[(h₊ − h₋)(ω) δ(κ(ω; ϑ)) ∂_ϑκ(ω; ϑ)],

the second term being the surface integral over {κ = 0}.

### Prop 4.2 (sufficient condition for (BL) and (D) in programs) — PROVED

By Lemma R every pre-activation has the form κ = B(ω′; ϑ) + s(ϑ)·z, where z is the fresh N(0,1) innovation of its MatMul,
independent of ω′ (the other coordinates), and s(ϑ) is a C¹ conditioning scalar with s̊ ≠ 0. This also covers
χ·(Wᵀdh)_i under sign, via the scalar multiple s = χ√D with χ̊ ≠ 0. Suppose every kink argument has this form with B
and s C¹ and polynomially bounded, and the pieces h_± are C¹ and polynomially bounded. Then:
- (BL) holds with any α < 1;
- (D) holds, with the flip-surface formula. Integrate z innermost (Fubini); Leibniz gives the boundary term
  (h₊ − h₋)|_{z=−B/s} φ(B/s) ∂_ϑ(−B/s).

Proof of (BL): |Δh| ≤ (|h₊| + |h₋|)·1{|κ| ≤ C r(1+|ω|)^p} + (smooth part). The density of z is bounded, so
P(|B + s z| ≤ ε | ω′) ≤ ε/(|s|√(2π))·2. Hölder gives the bound r^α for every α < 1.

Several kinks — **sketch, not claimed**: integrate first over the innovation of the *last* MatMul in each kink's
argument. When B itself contains an upstream kink, B is not C¹, and the argument needs Gaussian smoothing over the
downstream innovation before differentiating; I have not written this out.

Adam with β₂ > 0 (row map Q(g₀..g_k) = Σa_l g_l/√(Σb_l g_l²), continuous off 0 with |∇Q| ≤ C/|g|) satisfies (D)/(BL)
when the gradient rows satisfy E[|∂_ϑ g|/|g|] < ∞ and P(|g| ≤ ε) = O(ε^α). Both hold when two of the g_l carry
independent innovations, or one does at k = 0 (that is sign).

### Prop 4.3 (the boundary layer) — PROVED

Let (a_i, b_i) be iid. Assume a has a density p_a, bounded and continuous at 0; the conditional law of b given a = t is
weakly continuous at t = 0; and sup_{|t|≤t₀} E[b² | a = t] < ∞, E b² < ∞. Let T_n = (1/n)Σ_i sign(a_i + n^{−½}b_i).
Then

  √n(T_n − E sign a) = 𝔾_n sign(a) + 2p_a(0)E[b | a = 0] + o_P(1)  (= 2E[bδ(a)]).

- The rows that flip contribute a **deterministic** shift of order n^{−½}.
- The random number of flips contributes O_P(n^{−¾}), which is **negligible**.
- If n^{−½}b_i is replaced by n^{−½}ξ_n m_i, with ξ_n = 𝔾_n ψ + o_P(1) a CLT scalar of the same rows, the shift is
  2ξ_n p_a(0)E[m | a = 0]. This is the flip-surface Jacobian term of Thm 3, and enters the Gaussian limit linearly.

*Proof.* Write ε = n^{−½}.
- *Mean.* Substituting a = εs: E[sign(a + εb) − sign a] = 2ε∫p_a(εs)[1{s<0}P(b > −s | a = εs) − 1{s>0}P(b < −s | a = εs)]ds.
  The bracket is dominated by P(|b| ≥ |s| | a = εs) ≤ C/(1 + s²) for |εs| ≤ t₀ (the |a| > t₀ part is O(ε²)), and
  converges by weak continuity, so the integral → 2p_a(0)(E[b⁺|a=0] − E[b⁻|a=0]) = 2p_a(0)E[b | a = 0].
- *Fluctuation.* Each term of (1/n)Σ[sign(a_i + εb_i) − sign a_i] lies in {0, ±2} and is nonzero only if |a| ≤ ε|b|, an
  event of probability O(ε) by the same bound. Its variance is therefore O(ε/n) = O(n^{−3/2}).
- *Random ε = ξ_n/√n.* Lemma Z′ with ϑ = ξ.

Numbers (`boundary.py`, 2000 reps per n):

| Case | Measured | Theory |
|---|---|---|
| (i) a = Z, b = 1 + a², mean of √n(T_n − 0) | 0.790 / 0.812 / 0.783 | 2p(0)E[1 + a² \| a = 0] = 0.7979 |
| (i) variance | 0.987 / 0.998 / 0.974 | 1 |
| (i′) b = √n·mean(a) (ξ a CLT scalar of the same rows), variance | 2.966 / 3.014 / 2.877 | 1 + c² + 2cE\|Z\| = 2.9099 (c = 2p(0); the flip-surface term included). Without it: 1 |

The three measured values are n = 10³ / 10⁴ / 10⁵.

### Prop 4.4 (what happens when (D) fails) — PROVED

Take the same T_n with b = 1.
- **(a) Log-singular density.** a = Z₁Z₂, independent standard normals (density K₀(|a|)/π). The shift is
  (2/π)ε(log(2/ε) + 1 − γ) + o(ε). With ε = n^{−½}, √n(T_n − E sign a) − (2/π)(½log n + log 2 + 1 − γ) ⇒ N(0, 1): a
  diverging centring. With ε = ξ/√n, ξ a CLT scalar, (√n/log n)(T_n − E sign a) ⇒ ξ/π. That is Gaussian, but at rate
  √n/log n, and √n(T_n − E sign a) is not tight.
- **(b) Power singularity.** a = Z³ (density ~ |a|^{−⅔}/3). The shift is 2p_Z(0)ε^{1/3}, so with ε = ξ/√n,
  n^{1/6}(T_n − E sign a) → 2p_Z(0)·ξ^{1/3}: **non-Gaussian**, at rate n^{1/6}.
- **(c) Atom.** P(a = 0) > 0 gives an O(1) in-law limit: the T1b regime case.

All three are programs in 𝒫. For (a): a Nonlin product gate g¹g² of two independent pre-activations, read by
sign(g¹g² + θ_n) with θ_n a Moment of zero limit (e.g. a row-wise sign step whose gradient row has a CLT-scale scalar
shift). For (b): φ(g) = g³.

*Proof.* (a) ∫₀^ε K₀ = ε(log(2/ε) + 1 − γ) + O(ε³ log ε), from K₀(x) = −log(x/2) − γ + O(x² log x). Fluctuation as in
4.3. (b) P(0 < Z³ < ε) = P(0 < Z < ε^{1/3}). Continuous mapping in ξ. ∎

Numbers (`boundary.py`, 2000 reps; n = 10³ / 10⁴ / 10⁵ / 10⁶):
- (a), ε = n^{−½}: mean of √n T_n = 2.82 / 3.60 / 4.39 / 5.13, against theory 2.91 / 3.64 / 4.38 / 5.11; variances
  0.97 to 1.07.
- (a), ε = ξ/√n: slope of T_n·√n/log n on ξ = 0.389 / 0.372 / 0.362 / 0.351. This approaches 1/π = 0.318 at the
  predicted logarithmic speed (1/π)(1 + O(1/log n)).
- (b): n^{1/6}·mean T_n = 0.785 / 0.787 / 0.794 / 0.796, against 0.798; √n·mean T_n = 7.8 / 17.0 / 36.8 / 79.6
  (diverges).

**Answer to goal 3.**
- When the discontinuity surface is crossed with a bounded, continuous density, which is generic in programs by
  Prop 4.2, the trained program is still √n-Gaussian.
- It is centred at the TP limit, and its covariance has the extra flip-surface terms (Thm 3).
- The boundary layer contributes only through the population derivative; its own randomness is O(n^{−¾}).
- (D) cannot be dropped: in three program examples where it fails (log-singular crossing density, rate √n/log n; power
  singularity, non-Gaussian at a slower rate; atom, O(1) in law) the centred √n-Gaussian conclusion fails. I do **not**
  claim that failure of (D) always breaks the CLT: a kinked population map read at a scalar with zero CLT variance
  (ϑ_n ≡ ϑ̊) leaves the read √n-Gaussian (referee M2).

**Monte Carlo of Thm 3 on a trained program** (`clt_Asign.py`): Model A with u trained by sign descent
(u₁ = u − η sign(χ₀Wᵀdh)) and W, v by SGD.
- Lemma R check at n = 30: KS p = 0.862.
- Theory Var √n(f₁ − f̊₁) = 0.3704, against 0.3563 if the flip-surface entries of J are dropped. Those entries are
  nonzero, e.g. J[C_us, D] = −1.157, J[f₁, f₀] = −0.555.
- Executed networks at n = 250 (6000 reps): Var 0.3765 (se ≈ 0.007), mean −0.019 (se 0.008), centred at the sample
  limit 0.6202. The closed-form limit is f̊₁ = 0.6199571 (referee, `ref_b/sign_limit.py`); recentred, the means are
  consistent with an O(1/n) bias (referee: −0.0072, −0.004, −0.0013, −0.0014 at n = 250, 10³, 5·10³, 2·10⁴).
- Referee's row system: Var = 0.3712 (se 0.0008, n = 10³), 0.3738 (5000), 0.3720 / 0.3646 (2·10⁴). The flip-surface
  value 0.3704 fits to 1–2 se; the pathwise 0.3563 is rejected by > 10 se.

### 4.5 Entrywise-trained matrices (Outer) — OPEN

Adam / sign / Lion on a hidden W apply Q entrywise to ΔW_{ij} = Σ_u c_u r_{u,i}s_{u,j}/n. The read
(ΔW x)_i = (1/n)Σ_j Q((c_u r_{u,i} s_{u,j})_u) x_j is a V-statistic kernel indexed by the row r_i.

- **One Outer level with a smooth continuation** reduces to a Hoeffding projection. For fixed r the class
  {s ↦ Q(c·(r⊗s))} is generated by finitely many half-spaces, hence VC. This step is standard but not written here.
- **Obstruction.** After one Outer step the row function of ω_i is ω_i ↦ F_n(ω_i) = (1/n)Σ_j Q(·)x_j: an
  *n-dependent random function*, not h(ω_i; finite ϑ). The next Outer level, or a discontinuous read of it, needs a
  functional Lemma Z′. That means a Z-estimation CLT with an infinite-dimensional nuisance F_n, with (BL)/(D) for
  discontinuous Q composed with F_n (a Hadamard derivative through indicator classes indexed by F_n), and (MB) for the
  nested U-statistics.
- **Covered.** The factorising cases are row-wise, because 0-homogeneity pulls the pattern out:
  Q(c_l r_i s_j)_l = sign(r_i s_j)·Q(c) for odd Q. These are B = 1 at the first step, and histories proportional to one
  rank-one pattern r sᵀ, which includes the attention example of §6.

---

## 5. Theorem 2 (in-law theorem) and consequences

### Theorem 2 — (i) PROVED in the row-wise class; (ii) REFUTED as stated

**Setup.** A program in 𝒫 under Thm 1 or Thm 3 up to some instruction, with a block of scalars b_n of limit 0, read by a
continuation that is discontinuous at b = 0 (sign / Adam / Lion / gates). Set ζ_n := √n b_n. By Thm 1/3,
(ζ_n, √n(ϑ_n − ϑ̊)) ⇒ jointly Gaussian, with ζ ~ N(0, Σ_ζ). For u ∈ G (open, ⊆ ℝ^r) let Θ_n(u) be the continuation's
scalars computed by the row system of Lemma R with ζ_n replaced by u. Row functions h_n(ω; ϑ, u) may depend on n,
e.g. Q₀(√n G(ω; ϑ̊ + u/√n)) in Prop 6.3.

**Hypotheses.**
- Polynomial envelopes, locally uniform in (ϑ, u) and n.
- Write T = {0} ∪ {1/m : m ≥ 1} and h_0 := h. The map (ω, τ, ϑ, u) ↦ h_τ(ω; ϑ, u) is Borel.
- **NA at the graph:** for ζ-a.e. u, it is jointly continuous at (ω, 0, F(u), u) for P-a.e. ω, where F(u) is the
  continuation's limit recursion; this includes nonsingular continuation Grams at F(u). Only along the graph, not
  uniformly.

**Conclusion (i).** (Θ_n(ζ_n), ζ_n) ⇒ (F(ζ), ζ).

T1b's AEC concerns the family Θ_n(u) on the executed coupling (same W for every u). Thm 2 proves uniform convergence of
the row-system family, whose coupling across u differs; that suffices for the in-law conclusion because Lemma R applies
to the whole program with ζ_n fed back. So **AEC is not needed** in the row-wise class; AEC itself is not established.

*Proof (Lemma UP).*
1. Fix u₀ with NA at (F(u₀), u₀), and r > 0. Let f*, f_* be the u.s.c. and l.s.c. envelopes of
   (ω, τ, ϑ, u) ↦ h_τ(ω; ϑ, u) (as in T1b Lemma UP). Let U_r(ω) = max f*(ω, ·) and L_r(ω) = min f_*(ω, ·) over the
   compact set τ ≤ r, |ϑ − F(u₀)| ≤ r, |u − u₀| ≤ r. U_r is u.s.c. and L_r l.s.c. in ω, hence Borel; both are
   dominated by the envelope, and L_r ≤ h_τ ≤ U_r on that set.
2. By the SLLN, P_nU_r → PU_r and P_nL_r → PL_r a.s. (on the row coupling).
3. At a joint-continuity point, U_r − L_r → 0 as r ↓ 0 (semicontinuity and compactness). By NA and dominated
   convergence, PU_r ↓ P h(·; F(u₀), u₀) and PL_r ↑ the same.
4. Induction along the continuation therefore gives: for every ε there is r(u₀) with
   limsup_n sup_{|u−u₀|<r} |Θ_n(u) − F(u₀)| ≤ ε a.s. Also |F(u) − F(u₀)| ≤ ε on the same ball, since F is continuous
   at u₀ by 3.
5. Let 𝒩 be the ζ-null set where NA fails. Given ε, inner regularity gives a compact K ⊂ G ∖ 𝒩 with
   P(ζ ∈ K) ≥ 1 − ε. Finitely many balls B_j from step 4 cover K; let O be their union, which is open. Then a.s.
   eventually sup_O |Θ_n(u) − F(u)| ≤ 2ε, and liminf P(ζ_n ∈ O) ≥ P(ζ ∈ O) ≥ 1 − ε (portmanteau).
6. So P(|Θ_n(ζ_n) − F(ζ_n)| > 2ε) ≤ ε + o(1), and (F(ζ_n), ζ_n) ⇒ (F(ζ), ζ) by continuous mapping (F is continuous
   off 𝒩). ∎

The theorem only uses the coupling of all Θ_n(u), u ∈ G, on one row sequence, which Lemma R provides at each n in law.

**(ii) Second-generation degeneracies — REFUTED as stated; corrected form OPEN.** The first version claimed: if the
continuation has a block b′_n with F_{b′} ≡ 0 on an open U₀ and (BL), (D) hold uniformly in u, then
√n(Θ_n(u) − F(u)) = 𝔾_n IF(·; u) + o_P(1) uniformly, so √n b′_n ⇒ 𝔾IF_{b′}(·; ζ), conditionally Gaussian with mean
linear in ζ. This drops the deterministic term √n(F_n(u) − F(u)), F_n the population recursion of the blown-up rows
h_n, which is O(1) because rows within O(n^{−½}) of the germ's discontinuity flip (Prop 4.3's mechanism).

*Counterexample (referee, `ref_b/secondgen.py`).* b_n = P_n v (ζ_n ⇒ N(0, 1)); continuation
b′_n = P_n sign(b_n m + b_n²), m iid N(0, 1), so h_n(ω; u) = sign(um + u²/√n), h = sign(um), F_{b′} ≡ 0. By Prop 4.3,
√n b′_n = sign(ζ_n)𝔾_n sign(m) + 2p(0)|ζ_n| + o_P(1), so P(b′_n > 0) → ½ + arctan(2p(0))/π = 0.7144, not ½, and the
conditional mean 2p(0)|ζ| is not linear in ζ. Measured: 0.7097 (n = 10⁴), 0.7170 (n = 10⁵).

*Candidate correction (OPEN, not proved):* centre at F_n(u); assume √n(F_n − F) → δ(u) locally uniformly with δ
continuous; then given ζ the limit is Gaussian with mean (linear in ζ) + δ(ζ). This needs the uniform-in-u Lemma Z′
(Donsker in C(K) of {IF(·; u)}) written out, which I have not done.

### Cor 5.2 (½-law) — PROVED

Suppose:
- the pre-read program is in Thm 1/3's class with **n-independent constants**;
- a single scalar b_n with b̊ = 0 has CLT variance σ² > 0;
- b_n is read by a positively 0-homogeneous map Q (only sign b_n matters), whose continuation satisfies Thm 2.

Then P(sign b_n = +1) → ½, and the continuation's limit law is the ½/½ mixture of its two regime limits (T1b Thm 2.1).
With r degenerate scalars the regime law is the orthant law of N(0, Σ_ζ).

Scope: **first-generation** degenerate scalars only. A scalar computed after a degenerate read has a non-differentiable
population map (in (ii)'s counterexample Θ(ϑ) ≈ 2p(0)|ϑ|), so (D) fails and the corollary does not apply; there p can
differ from ½ (0.714 in that example).

*Proof.* Centring at Θ̊ (Thm 1/3) makes ζ a **centred** Gaussian. ∎

The hypotheses are needed as follows.
- n-independent constants: **necessary**. With y_n = y + n^{−½}y₀ (T1b Prop 1.4(b)), or with η in Lion's window
  (Prop 6.4), p ≠ ½ (Prop 2.3).
- σ² > 0: **necessary**. If σ² = 0 the sign is decided at a higher order (e.g. by an O(1/n) bias, Prop 2.2).

### Cor 5.3 (Master Theorem without (MB) in the row-wise class) — PROVED

Every program in 𝒫 under (RS) satisfies the following. Nonlin and Moment maps are polynomially bounded and a.e.
continuous; Scalar maps are continuous at the limit. Scalar feedback is allowed. NA holds at the limit, meaning row
maps are jointly continuous at (ω, ϑ̊) for P-a.e. ω. Then every scalar converges in probability to Θ̊ (a.s. on the
row coupling), and a.e.-continuous polynomially bounded tests converge.

*Proof.* Lemma R, then Lemma UP of Thm 2 with no u. No moment bound beyond integrability of the polynomial envelope of
Gaussian rows is used, hence no (MB). ∎

- Covered: gates / GLU, polynomial φ, SGD-trained gains: T1a's Tier 2, now without (MB), at the price of (RS).
- Not covered: Outer instructions (§4.5).

---

## 6. Consequences

### (a) T1b later steps — PROVED for first-generation degeneracies in the row-wise class

T1b §4 needs (N1), the trained CLT with centring, and (N2), AEC or a split.
- (N1) is Thm 1/3: centring is Θ̊, so the step-k fluctuations ζ^{(k)} are centred Gaussian jointly with all earlier
  ones.
- (N2) is Thm 2(i). Second-generation degeneracies (a degenerate scalar computed after an earlier degenerate read):
  **OPEN** (Thm 2(ii) refuted as stated).

So every first-generation degenerate scalar read at a trained step has an in-law limit F(ζ). Its law is computable from Var IF (Lemma Z
/ Z′) and the continuation recursion. The hypotheses are (S) or (BL)+(D), (RS), and NA at the graph. Fixed-constant
degeneracies have p = ½ (Cor 5.2).
- SGD-trained matrices with a vanishing loss factor (the typical T1b setting): covered for C² maps by Remark 1.1;
  with relu / sign upstream of the rewritten inputs, excluded.
- Matrices trained entrywise beyond the factorising cases: **OPEN** (§4.5).
- Vector-level degeneracies (T1a classes iii/iv): not addressed.

### (b) Attention score change at k = 3 — a dead-trained-factor atom ½ (PROVED); (LA) refutation OPEN

**Prop 6.2 (Prop A3).** Setup:
- Positions P = 2, query position t₀ = 2, values = inputs x_s ∈ ℝⁿ with iid N(0, γ_s) entries, γ₁ > γ₂.
- W_K frozen. W_Q is trained with lr η/n, under H_ind / H_unif (score S_s = κ_s·q/n, κ_s = W_Kx_s, q = W_Qx_{t₀}).
- Readout R ~ N(0, 1) (H_sym), trained with lr t; f = R·O/n, O = Σ_s P_s x_s; target y = 1; B = 1.

Let Δq = q₂ − q₀ (the trained factor read at step 3) and ΔS_s = κ_s·Δq/n. Then, for sign descent and for Lion (any
β₁, β₂ ∈ [0, 1)), whenever 0 < t < √(γ₁+γ₂)/(√(2/π)γ₁):

  P(Δq = 0 exactly, hence ΔS ≡ 0) → ½,  and on the complement |ΔS| converges to a nonzero limit.

For **every** optimizer in the example, whenever Δq ≠ 0 the alignment is exact at finite n:
ρ₃(S_s) = ⟨κ_s, sign(κ₁−κ₂)⟩/(‖κ_s‖√n)·sign(coefficient) → ±√(2/π)√γ_s/√(γ₁+γ₂) ≠ 0 (0.714 for s = 1 at the
numbers below). So the cancel event is a **dead trained factor** (ρ₃ = 0/0), not an (LA) failure; T1c Prop 3.1(iii)
excluded exactly this event, and I withdraw the first version's "(LA) refuted". Adam (ε = 0, bias-corrected): Δq ≠ 0
a.s.; the coefficient tends to s₀ − c₂ with s₀ = ±1 equally likely and c₂ = √(1+β₂)/(1+β₁). On the curve
β₂ = β₁(2+β₁) (c₂ = 1, which needs β₁ < √2 − 1) ΔS = O_P(n^{−½}) w.p. ½, but ρ₃ = ±ρ̄ ≠ 0: **(LA) holds at k = 3 for
Adam on and off the curve** in this example (the first version's on-curve failure claim was wrong for ρ₃).

*Proof.*
1. **Exact rank one.** dS₁ = −dS₂ = d := χP₁P₂(u₁ − u₂), with u_s = R·x_s/n. The W_Q gradient is
   (d/n)(κ₁ − κ₂)x_{t₀}ᵀ at every n and step. Entrywise sign or Lion therefore gives
   W_Q^{(2)} = W_Q − (η/n)(σ₀ + σ₁)M, with M = sign(κ₁ − κ₂)sign(x_{t₀})ᵀ:
   - sign: σ_l = sign d_l;
   - Lion: σ₀ = sign d₀ and σ₁ = sign(β₁(1−β₂)d₀ + (1−β₁)d₁).

   W_K is frozen, so S depends on W_Q only through q, and **ΔS = 0 exactly iff σ₀ + σ₁ = 0**.
2. **Step 0.** f₀ = O_P(n^{−½}), so χ₀ → −1. Under H_sym, sign(u₁ − u₂) = sign(R·(x₁ − x₂)) is ±1 with probability
   exactly ½ given x (R ↦ −R). So σ₀ = −sign(u₁ − u₂) is a fair coin in the limit.
   - d₀ = O_P(n^{−½}). For Lion, σ₁ = sign d₁ + o_P(1).
   - The q-step is O(1): (Mx_{t₀}/n)_i = sign(κ₁−κ₂)_i·P_n|x_{t₀}|. So P after step 1 is (P₁, P₂) with
     P₁P₂ ∈ (0, ¼].
3. **Step 1.** R₁ = R + t sign(O₀) + o_P(1), O₀ = (x₁ + x₂)/2. By the LLN:
   - u₁ − u₂ → tδ, δ = √(2/π)(γ₁ − γ₂)/√(γ₁+γ₂) > 0;
   - f₁ → t a_s, a_s = √(2/π)(P₁γ₁ + P₂γ₂)/√(γ₁+γ₂) ≤ √(2/π)γ₁/√(γ₁+γ₂).

   So d₁ → (t a_s − 1)P₁P₂tδ < 0 under the stated bound on t, and σ₁ = −1 w.p. → 1. Hence ΔS = 0 iff σ₀ = +1,
   probability → ½. In general (sign / Lion) ΔS_s = −η(σ₀+σ₁)·P_n|x_{t₀}|·P_n[κ_s sign(κ₁−κ₂)] → −η(σ₀+σ₁)E|x_{t₀}|·(±1)√(2/π)γ_s/√(γ₁+γ₂) (+ for s = 1), which is ≠ 0 on σ₀ = −1.
4. **Adam.** The step-1 coefficient is (a₀d₀ + a₁d₁)/√(b₀d₀² + b₁d₁²) → (a₁/√b₁)sign d₁ = −c₂. Bias correction gives
   a₁ = 1/(1+β₁) and b₁ = 1/(1+β₂). So σ₀ + σ₁ → s₀ − c₂.
5. **Alignment.** Every W_Q update is a scalar multiple of M, so Δq = (scalar)·sign(κ₁−κ₂)P_n|x_{t₀}| and ρ₃ is the
   stated deterministic quantity whenever the scalar is nonzero (LLN, κ₁, κ₂ asymptotically independent). ∎

*Why the example does not repair to an (LA) failure.* Every gradient of q lies in span{κ₁ − κ₂}, and the W_Q updates
factorise (§4.5), so Δq is always a multiple of the one pattern sign(κ₁−κ₂). Decoupled weight decay λ on W_Q does not
help: q₂ = (1−λ)²q₀ − η((1−λ)σ₀ + σ₁)P_n|x_{t₀}|·sign(κ₁−κ₂), so the cancel event leaves the aligned residual ηλ·pattern
and ρ₃ stays bounded away from 0. A refutation of (LA) for ρ₃ in attention needs P ≥ 3 keys or a non-factorising
(Outer) update: **OPEN**.

The scalars that matter are degenerate only at step 0 (u₁ − u₂ under H_sym), so this is within T1b Thm 2.1 (finite
regimes); the proof uses only refereed givens plus the LLN. For the engine: at an attention cell under sign / Lion the
trained factor can be dead with an atom of mass ½ at k = 3, which it should report (as the synthesis says).

Numbers. Mine (`attention3.py`, 40 seeds) only showed the mechanism; the factored execution matches the explicit n×n
W_Q at n = 600 (max diff ~1e-17). The referee's exact-law factored execution (`ref_b/attn_ref.py`; γ = (2, 0.5),
t = 0.3 < 0.991, η = 1, β = (0.9, 0.999)):

| Optimizer | n = 10³ (1000 seeds) | n = 4·10³ (1000) | n = 1.6·10⁴ (400) |
|---|---|---|---|
| sign, P(ΔS ≡ 0) | 0.482 | 0.497 | 0.472 |
| Lion, P(ΔS ≡ 0) | 0.501 | 0.517 | 0.495 |
| Adam, median \|ΔS\| ratio (cancel / other branch) | 0.240 | 0.184 | 0.162 |

In every seed ΔS ≡ 0 occurs exactly when σ₀ = +1, and σ₁ = −1 always. The Adam ratio tends to (1−c₂)/(1+c₂) = 0.147.

- Existence of the in-law limit at every k in T1b Thm 4.2's class is given.
- In the row-wise class (first generation) it is now Thm 2(i).
- **OPEN:** W_Q and W_K both trained by entrywise optimizers (the score gradient is then not rank-one-factorising: §4.5).

### (c) The mixed Adam case — PROVED in the row-wise class

**Prop 6.3.** Take a vector (or row-wise) parameter trained by Adam with β₂ > 0, with history gradient rows
G_l(ω; ϑ_n), l ≤ k, C¹ in ϑ with polynomially bounded derivatives, and ζ_n := √n(ϑ_n − ϑ̊) as in Thm 1/3. Write
R₀ = {ω : G_l(ω; ϑ̊) = 0 ∀l} (assume P(R₀) > 0) and R₊ its complement. Then, jointly with ζ_n, every moment read
P_n[ψ Q₀(G(·; ϑ_n))] converges in law to

  P[ψ 1_{R₊} Q₀(G(·; ϑ̊))] + P[ψ 1_{R₀} Q₀((∇_ϑG_l(·; ϑ̊)·ζ)_l)],

under NA: for a.e. u, P(ω ∈ R₀ : ∇G(ω)u = 0) = 0.
- On a row with any training-scale entry, the CLT-scale entries are **forgotten**: Q₀ is continuous at a nonzero
  argument. This is T1b Prop 5.2 row by row.
- On a row with all entries at CLT scale, the row reads its germ.

*Proof.* On R₀, by 0-homogeneity Q₀(G(ω; ϑ̊ + u/√n)) = Q₀(√nG(ω; ϑ̊ + u/√n)), and √nG(ω; ϑ̊ + u/√n) → ∇G(ω)u
locally uniformly in u (C¹). On R₊ the map is continuous at u-independent limits. Apply Thm 2 with these n-dependent
row functions and u = ζ_n (first generation: G is a row function of pre-read scalars). ∎

Natural instance: B = 2, a relu layer whose bias is trained by sign / Adam, with the target of sample 1 equal to its
limit output (χ̊₁ = 0, χ̊₀ ≠ 0). The rows dead for sample 0 and live for sample 1 have probability ¼. They read
sign(√nχ₁)·sign(v_i) at step 1 and the joint germ later, while all other rows are deterministic.

### (c′) Lion's trained-step cancellation (Ex 6.2 type) — PROVED

**Prop 6.4.** Setup:
- Frozen features x = tanh(U), U ∈ ℝⁿ iid N(0,1); readout R ~ N(0,1) trained by Lion (β₁, β₂);
  f = ⟨R, x⟩/n, target y > 0, B = 1.
- Step 1 is sign: R₁ = R + η sign(x), since χ₀ → −y < 0.
- Step 2's Lion argument is c_n x_i with
  c_n = β₁(1−β₂)χ₀ + (1−β₁)χ₁ = (1−β₁β₂)χ₀ + (1−β₁)η m_n, m_n = P_n|x|.
- Its limit vanishes exactly at η* = y(1−β₁β₂)/((1−β₁)E|x|).

At η = η* + λ/√n:

  √n c_n ⇒ N(λ(1−β₁)E|x|, s²),  s² = (1−β₁β₂)²E x² + (1−β₁)²η*²Var|x|,

so P(step 2 = −η sign x) → Φ(λ(1−β₁)E|x|/s), and f₂ ⇒ the two-point law on {0, 2y(1−β₁β₂)/(1−β₁)}. At λ = 0 this is
the ½-law (Cor 5.2). The window is the n-dependent-constant centring of Prop 2.3.

*Proof.* The row maps sign(χx) are evaluated at χ̊ ≠ 0 except at step 2, so Thm 3 applies. √n f₀ = 𝔾_n(Rx) and
√n(m_n − E|x|) = 𝔾_n|x| are uncorrelated, since E R = 0. The η-shift enters through Prop 2.3. f₂ = f₁ − η sign(c_n)m_n,
with f̊₁ = η*E|x|. ∎

Numbers (β = (0.9, 0.99), y = 1). Exact constants (adaptive quadrature): E|x| = 0.555979, E x² = 0.394294,
η* = 1.960505, s = 0.089211, Φ(λ(1−β₁)E|x|/s) = Φ(0.6232λ).

| λ | n = 10³ / 10⁴ / 10⁵ | Theory |
|---|---|---|
| 0, mine (`lion62.py`) | P(c > 0) = 0.489 / 0.500 / 0.525; sd √n c = 0.089 / 0.088 / 0.089 | ½; 0.0892 |
| 1, mine | P(c > 0) = 0.727 / 0.735 / 0.762 | 0.7334 |
| 0, referee (`ref_b/lion_ref.py`) | 0.4965 / 0.5031 / 0.4967 | ½ |
| 1, referee | 0.7294 / 0.7334 / 0.7343 | 0.7334 |

My script set η* from a 2·10⁷-sample estimate, 1.960876, which is 3.7·10⁻⁴ above the exact value. That is an effective
window shift of 3.7·10⁻⁴·√n, predicting P = 0.529 / 0.757 at n = 10⁵ (λ = 0 / 1), which is what I measured (0.525 /
0.762). So my n = 10⁵ offset is a bias of the estimated η* (itself an illustration of the window), not noise; with the
exact η* the referee's runs match theory. f₂ concentrates on {≈0, 2.18}.

T1b §5 left open "an Ex 6.2-type cancellation of the limit combined argument at a trained step (lies on Lion's
discontinuity set) needs (N1)". It is now settled in the row-wise class.

---

## 7. For the engine and Lean; next

**Engine.**
- A degenerate read of a step-k scalar can now be reported as an in-law limit with law computed from theory (Var IF by
  the influence recursion, plus the regime continuation). No fitted constant enters.
- p = ½ at fixed constants (Cor 5.2) holds for any first-generation degenerate scalar in Thm 1/3's class, not only for
  H_sym symmetries. Second-generation degeneracies: report "in-law limit assumed"; p ≠ ½ is possible (0.714 in §5).
- Attention under sign / Lion: report the atom of mass ½ of a dead trained factor at k = 3 (Prop 6.2).
- What the engine must state as an assumption: (RS); NA at the graph points; for discontinuous maps, (D) (a bounded
  crossing density). Prop 4.2 derives this from structure when each kink argument carries a fresh innovation with a
  nonzero conditioning coefficient.
- Entrywise-trained matrices beyond rank-one-factorising histories remain "in-law limit assumed".

**Lean.**
- Lemma R with feedback: the law is `GenX.resampleGen_law` (already proved). Missing: the identification of its
  resampled form with the c, d, β regression rows, and initial vectors.
- Lemma Z (smooth): elementary. It needs the multivariate CLT, which Mathlib lacks: the repository's `Proofs/CLT/`
  carries its own Lindeberg-type results for fresh readouts and could be reused for 𝔾_n of a fixed L² vector.
- Lemma Z′ needs bracketing Donsker: not in Mathlib, hard.

**Next.**
1. Second-generation degeneracies with the √n drift δ(u) (Thm 2(ii) candidate).
2. The functional Lemma Z′ for Outer kernels (§4.5); an (LA) refutation for attention ρ₃ needs it or P ≥ 3.
3. Necessity of (RS): does a rank-deficient retained Gram change the rate?
4. An Edgeworth term for the O(1/n) bias of smooth non-polynomial programs. This would settle the sign of b_n when
   σ² = 0.

---

## Changes after referee

Referee report: `P450/referee/B_CLT_referee.md`; its scripts are in `scripts/round2/ref_b/`.
- **M1 (accepted).** Thm 2(ii) is REFUTED as stated: it dropped the O(1) drift √n(F_n − F) of blown-up rows. I
  checked the counterexample's value 0.7144 = ½ + arctan(2p(0))/π analytically. The corrected form with drift is stated as a candidate and marked
  OPEN. Cor 5.2, 6(a) and Prop 6.3 are restricted to first-generation degeneracies.
- **M2 (accepted).** "(D) fails ⇒ CLT fails / exactly when" is withdrawn. Prop 4.4 is kept as three examples.
- **M3 (accepted).** Prop 6.2 now claims the dead-trained-factor atom ½ (PROVED). The (LA) refutation for ρ₃ is
  withdrawn (OPEN). I give the exact finite-n alignment ρ₃ = ±⟨κ_s, sign(κ₁−κ₂)⟩/(‖κ_s‖√n) on {Δq ≠ 0}. The Adam
  on-curve claim is corrected: (LA) holds. I checked one candidate repair, decoupled weight decay, and showed it fails:
  it leaves an aligned residual ηλ·pattern.
- **S1 (accepted).** Now cites `GenX.resampleGen_law` (`General/X/LawG.lean`), which covers feedback.
- **S2 (partly disputed).** Gaussian matrices are now listed as needed by the proof (Lemma R). I do not claim they are
  necessary for the conclusion, and no counterexample is known.
- **S3 (accepted).** Prop 2.2 gets the hypercontractivity + Paley–Zygmund UI step. It is restricted to Gaussian initial
  vectors.
- **S4 (accepted, with a partial repair).** (RS) excludes SGD steps with χ̊ = 0. The new Remark 1.1 restores (RS) for
  C² maps by an exact integral-Taylor rewrite of the inputs; for relu / sign the exclusion stands.
- **S5 (accepted).** Thm 3's coverage is restricted to Prop 4.2's conditions. The multi-kink case is marked as a sketch.
- **S6 (accepted).** Prop 4.3 is restated with p_a(0)E[b | a = 0] and weak continuity of the conditional law.
- **S7 (accepted).** a.s. on the row coupling; in probability for executed programs.
- **S8 (accepted).** "AEC is not needed" replaces "AEC holds automatically".
- **S9 (accepted).** Lemma UP now uses the u.s.c. / l.s.c. envelopes. NA is stated as joint continuity, with
  nonsingular continuation Grams.
- **S10.** Exact Lion constants added, plus the referee's runs. One point disputed: my n = 10⁵ offset (0.525 / 0.762)
  was not noise. It is the predicted effect of my sampled η* (+3.7·10⁻⁴), which gives 0.529 / 0.757. The sign-model
  closed-form centring 0.6199571 and the referee's runs were added. The 40-seed attention rates were replaced by the
  referee's 1000-seed numbers. The O(1/n) bias of Model A (n·bias ≈ −0.25) now explains the n = 250 mean.

## Summary of verdicts

1. Lemma R (exact iid-row law, with W/Wᵀ reuse and feedback): PROVED. The law part is already in Lean as `GenX.resampleGen_law`.
2. Thm 1, trained-program CLT: PROVED under (S), (RS) and Gaussian matrices, centred at Θ̊ in law. The bias is O(1/n), with n·bias ≈ −0.25 in Model A. (RS) fails when χ̊ = 0, and is restored for C² maps by Remark 1.1.
3. Models A and B: explicit covariance via the influence function, reproduced by Monte Carlo and by the referee. Ż / projection terms account for 13% of Var f₁ in Model B.
4. Prop 2.2: polynomial programs with Gaussian initial vectors have bias O(1/n) exactly, PROVED with the UI fix. Prop 2.3 (n-dependent constants c_n, centring Θ̊(c_n)): PROVED.
5. Thm 3, discontinuous row maps: PROVED under (BL)+(D). The limit is centred √n-Gaussian with a flip-surface Jacobian (variance 0.372 measured vs 0.3704 predicted). Structural coverage: single kinks; nested kinks are a sketch.
6. Props 4.3 and 4.4: boundary-layer shift 2p_a(0)E[b | a = 0] with O(n^{−¾}) noise. The three failure examples (√n/log n, n^{1/6} non-Gaussian, atom) are PROVED. The general claim "(D) fails ⇒ CLT fails" is withdrawn.
7. Thm 2(i), in-law theorem in the row-wise class: PROVED (AEC not needed). Thm 2(ii), second generation: REFUTED as stated (P → 0.714, not ½); the corrected form with drift is OPEN.
8. ½-law and 6(a), T1b later steps: PROVED for first-generation degeneracies only. Mixed Adam: PROVED (first generation). Master Theorem without (MB) under (RS): PROVED, in probability.
9. Attention at k = 3: the atom ½ of a dead trained factor (ΔS ≡ 0) is PROVED for sign/Lion. The (LA) refutation for ρ₃ is OPEN. Adam satisfies (LA), on and off the curve.
10. Lion trained-step cancellation: PROVED, P → Φ(0.6232λ), confirmed by Monte Carlo. Entrywise-trained matrices (Outer): OPEN.
