# FRAMEWORK — part of every worker brief (read all of it)

## 0. Ground rules (binding)

- Repo: `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine`. Its CLAUDE.md is binding; the relevant parts:
  theory only (no fitted constants), assumptions explicit, never lower the bar.
- This PC is fragile. **Run no code at all**: no python, pytest, lean, lake, builds, scripts. Pure reading, thinking,
  writing. Never check out a branch (read other refs with `git show <ref>:<path>`). Never kill a process you did not
  start. Commit nothing.
- Write only your own file under `results/research/generic_dichotomy/` (gitignored), named in your brief.
- Every claim ends as **PROVED** (full proof, every step: every inequality, every interchange of limit / integral /
  derivative justified, every null-set claim proved), **REFUTED** (explicit counterexample, checked by hand), or **OPEN**
  (precise obstruction plus the strongest true partial result). A wrong proof is worse than an honest OPEN. Mark each
  hypothesis *necessary* (with an example) or *for convenience*. Statements must be Lean-formalisable: every hypothesis
  explicit, every quantifier and mode of convergence stated.
- Cite outside results only with their exact statement and hypotheses; say when a citation is from memory.
- Do not work on these (another worker / an outside prompt P452 owns them): Euler p = 1 for vocabulary cross-entropy;
  the onset LP for sums of monomials; fresh vs fixed batches; the trained CLT for AdamW; ε at the CLT scale.
- Your final message: a short summary (verdicts, file path). The file holds everything.

## 1. Setting (from the refereed answer P450; `git show origin/pro-answers:results/pro_answers/P450.md` and its
`P450/` parts if you need more)

Width n → ∞. Square matrices W with iid N(0, σ_W²/n) entries, mutually independent, each used any number of times as W
or Wᵀ; initial vectors with iid rows (Gaussian init: readouts, biases, input-layer columns Uξ with U ∈ ℝ^{n×d}, d fixed,
embeddings). Training: k steps on a fixed batch of B inputs, fixed numbers of positions P and vocabulary V (all
finite). Loss factor χ_u = ℓ′(f(ξ_u), y_u) (a scalar). Optimizers: SGD ± heavy ball ± weight decay; Adam (bias-corrected,
Q_ε(g) = Σ_l a_l g_l/(√(Σ_l b_l g_l²) + ε), Q₀ its ε = 0 form with 0/0 := 0, β₂ > 0 unless β₁ = 0, so
|Q₀| ≤ (Σ_l a_l²/b_l)^{½}); relative-ε regime: Q_ε̃ with ε̃ ∈ (0, ∞) relative to the tensor's gradient scale (a continuous
kernel); sign descent (β₁ = β₂ = 0); Lion sign(β₁m + (1−β₁)g); Muon (momentum, K quintic Newton–Schulz steps on
M/‖M‖_F). Learning rates η_p = t·η̂_p. Constants c ∈ U ⊂ ℝ^p, U open connected: lr multipliers, init standard deviations
σ (not variances), residual multipliers, relative ε̃, weight decay; β's, data and targets fixed unless stated.

**TP limit (P450, refereed).** Every vector x has a limit random variable Z^x on one probability space; every scalar a
deterministic limit θ(c).
- *Gaussian families.* For each matrix W, the Ẑ^{Wx} over all vectors x that W multiplies form a centred Gaussian family
  with Cov(Ẑ^{Wx}, Ẑ^{Wx′}) = σ_W² E[Z^x Z^{x′}]; Wᵀ gives a separate family; families of different matrices /
  orientations and the initial vectors are mutually independent.
- *Transpose correction.* Z^{Wx} = Ẑ^{Wx} + Ż^{Wx}, Ż^{Wx} = Σ_y γ_{x,y} Z^y over the vectors y that Wᵀ multiplied
  before, γ scalars (population-regression coefficients, moments of the program by P450's Borel Master Theorem; equal to
  σ_W² E[∂Z^x/∂Ẑ^{Wᵀy}] for smooth maps).
- *Nonlin* Z^x = φ(Z^{g¹}, …, Z^{g^r}; θ); *Moment* θ = E[ψ(Z…)]; *Outer* (Adam / sign / Lion entrywise on an n×n
  matrix, applied to a vector x): Z^{ΔWx}(r) = −η E_s[Q(G(r, s)) Z^x(s)], r = the row variables of one copy of the
  program's random variables, s = the column variables of an independent copy, G(r, s) = (Σ_u χ_u^{(l)} r_u^{(l)}
  s_u^{(l)})_{l ≤ t} the gradient history (backward rows r, forward columns s).
- SGD / momentum / wd updates and Muon (P450's exact reduction X = AQBᵀ/n ↦ AQ′Bᵀ/n, under H-Mu: the momentum's Frobenius
  limit > 0) are moments × vectors.
- *Identification with the width limit* (P450 T1a Thm C): in Tier 1 (Nonlin / Outer kernels of linear growth, Moment
  kernels of growth ≤ 2) under NA (every discontinuous map's argument has no atom on its discontinuity set under the
  limit law, exact structural zeros read identically), beyond Tier 1 under (RS_lim) (limit Grams of each two-sided
  matrix's query families nonsingular after structural zeros). Statements below are about the limit recursion's values;
  where P450's Master Theorem applies they are the width limits.
- *Alignment.* ρ̄_k(S) = E[Z^aZ^b]/(‖Z^a‖‖Z^b‖) for a scalar sum; for an Adam-type A_ij = n⁻¹ψ(r_i, s_j),
  ρ̄ = ‖E_s[ψ(r, s)Z^b(s)]‖_{L²(r)}/(‖ψ‖_{L²(r⊗s)}‖Z^b‖). "N(c)" below = any limit scalar, inner product, moment or ρ̄
  numerator.

## 2. Refereed givens (quote; do not re-derive)

- **Thm 3.1 (P448, polynomial dichotomy).** SGD ± heavy ball ± wd, polynomial φ, polynomial ℓ′: every limit scalar is a
  polynomial in the constants. **Thm 3.3 (P448)**: Muon analytic on each component of {momentum Frobenius limits > 0}.
  **P2**: SGD with softmaxes, normalisers, CE: analytic in the lrs where normaliser energies are positive.
- **T3 Thm 1.1.** Smooth φ with polynomially bounded derivatives, SGD: every limit scalar is C^∞ in c (including at
  η = 0) with jets = formal derivatives (Price's rule). **T3 Prop 1.3**: F(a) = E[Vφ(U + aVφ′(U))] (U, V iid N(0,1),
  φ = tanh) is C^∞ but **not real-analytic at a = 0** (|c_j| ≥ C j^{−b} j! 0.6829^j); it is real-analytic on a ≠ 0.
- **T3 Lemma 1.4 (sector domination).** Complex symmetric Σ = R + iI, R ≻ 0, −tR ⪯ I ⪯ tR: the Gaussian density
  N(x; b, Σ) (principal branch) is holomorphic in Σ and |N(x; b, Σ)| ≤ (1+t²)^{d/2} N(x; b, (1+t²)R). For covariances
  A ⪯ C ⪯ κA: N(x; b, C) ≤ κ^{d/2} N(x; b, κA).
- **T3 Thm 1.5 (variance form).** s(c) = E[Σ_r p_r(c)T_r(X)], X_k | X_{<k} ~ N(b_k(X_{<k}), Σ_k(c, X_{<k})),
  Σ_k = Σ_j λ_kj(c)Q_kj(X_{<k}), b_k, Q_kj ⪰ 0, T_r c-free measurable polynomially bounded, Σ_jQ_kj ≻ 0 a.s., λ_kj, p_r
  real-analytic with λ_kj(c₀) > 0: s is real-analytic near c₀. **Cor 1.6 obstruction**: at B > 1 or step ≥ 2 one fresh
  Gaussian enters several arguments with different c-dependent slopes; complexifying a mean shift by a non-Gaussian
  quantity Y costs E e^{δY²}, finite only for linear growth.
- **R2-D Thm D1 (class 𝒟).** s(c) = Σ_l p_l(c)E[H_l(Y, Σ_kλ_k(c)g_k(Y)V_k, V)], V_k iid N(0,1) independent of Y,
  directions g_k c-free, λ_k, p_l analytic: s is real-analytic on {λ_k ≠ 0 ∀k}. Instance: every scalar of a two-layer
  net after one SGD step, any B, relu included, along every lr ray; not jointly in (η_u, η_b) (moving direction).
  **Obstruction (R2-D §1.3)**: step ≥ 2 (direction g₁ + tg₂ moves with t); hidden matrices read at θ₁.
- **T1c Lemma G / shear corollary.** (m, Σ) ↦ E[F(m + Σ^{½}N)] is real-analytic on ℝ^d × S^d_{++} for Borel F of
  polynomial growth. If X = pζ + R(c, Y), ζ ~ N(0,1) independent of Y, p analytic ≠ 0, |R(c,Y) − R(c₀,Y)| ≤ δ(1 + |Y|)
  on the complexification, then E[G(X, Y)] is analytic for polynomially bounded Borel G.
- **T1c Thm 3.3 (PA class, under GNA).** Piecewise-affine programs (kink arguments affine in the standardised base
  Gaussians on each cell; SGD / Muon; sign at B = 1; Adam / Lion at k = 2, B = 1): an open Ω with closed null complement
  on which every scalar and ρ̄_k is analytic; on each component ≡ 0 or zero set closed null. GNA (hypothesis): every
  sign / step argument whose limit vanishes identically on a component is an exact structural zero read identically
  (necessary: Ex 2.4).
- **R2-D Thm D4 / Cor D4.1** (semialgebraic class SA: Adam / Lion / sign of any history and B on vector parameters,
  ReGLU, norms): dichotomy **conditional** on o-minimal integration / preparation theorems quoted from memory
  (Lion–Rolin 1998, Cluckers–Miller 2011). Nested outer integrals (hidden matrices, relu columns, B > 1): OPEN.
- **Counterexamples the result must survive.**
  - *CE-3a*: h = uξ, u frozen iid N(0,1); a = relu(h + b₁), a′ = relu(−h + b₂), scalar biases with init β₀ > 0, lowered
    by training; S = Σa_ia′_i is exactly 0 at every n past a threshold t > β₀/(k−1) (sign descent), > 0 before;
    E[relu(Z+β)relu(β−Z)] is C² and not analytic at β = 0. A training-created disjoint support: structural per region.
  - *CE-3b*: θ(c) = P(Z₁ > cZ₂²) is C^∞, not analytic at c = 0 (degeneracy at infinity), analytic for c ≠ 0.
  - *Ex 2.4*: a zero-init scalar trained by sign descent whose gradient limit is 0 steps ±η w.p. ½: limits in law.
  - *Program G*: an in-law scalar gate under sign / Lion; at k = 3, ρ̄ = 0 with probability ½ on open t-sets (a regime
    that is ≡ 0), w.p. 1 on (0.766, 0.940).
  - *D2 Stein zero*: frozen two-layer, no normaliser, S = ⟨Wh, Wφ(h) − (Wh)⊙φ′(h)⟩: ρ̄ ≡ 0 for every φ ≠ cx with no
    symmetry explaining it (an exact Gaussian identity).
  - *Richardson*: deciding N ≡ 0 is undecidable for programs with a Richardson-complete function class (P450 T2 Thm 4.4);
    for the engine's primitives decidability is OPEN.

## 3. The carrier framework (lead's definitions; your target uses them)

**Base.** Independent standard Gaussian blocks N_1, …, N_J (N_j ∈ ℝ^{K_j}): the standardised coordinates of the Gaussian
families and initial vectors after a Cholesky step in program order (each new Ẑ^{Wx} = Σ (Cholesky coefficients, analytic
in earlier scalars) × earlier coordinates + pivot(c)·N_new; pivot² = σ_W² × the squared L²-residual of Z^x on the
earlier inputs of W).

**Carrier chain at c₀.** An ordering of the blocks and, for each j, X_j = D_j(c)N_j + m_j(c, X_{<j}) with
- (C1) D_j a real-analytic K_j × K_j matrix function near c₀, invertible at c₀;
- (C2) m_j(c, y) Borel in y; for each y holomorphic in c on a complex polydisc Δ(c₀, R), R independent of y; and
  |m_j(c, y)| ≤ C(1 + |y|) for all c ∈ Δ and all y (uniform linear growth).
For real c near c₀, N ↦ X is a bijection, and X has the chain density ρ_c(x) = Π_j N(x_j; m_j(c, x_{<j}), D_jD_jᵀ(c)).

**Lemma A (conjectured; W1 proves or refutes).** If H(c, x) is Borel in x, holomorphic in c ∈ Δ(c₀, R) for each x,
with |H(c, x)| ≤ C(1 + |x|)^q on Δ, then I(c) := ∫ H(c, x)ρ_c(x)dx is holomorphic on a smaller polydisc, so real-analytic
near c₀. Outer closure: F(c, y) := ∫ H(c, y, x)ρ_c(x)dx with |H(c, y, x)| ≤ C(1 + |y|)^{q₁}(1 + |x|)^{q₂} is holomorphic
in c on a smaller polydisc for each y, with |F(c, y)| ≤ C′(1 + |y|)^{q₁} there.

**Typing (per scalar integral).** Each program random variable is an expression in the N's. Under a chosen carrier chain
a variable is
- **CF** (c-free) if it equals a c-free Borel function of X;
- **CH_lin** if it equals a function holomorphic in c on Δ for each x, bounded by C(1 + |x|) uniformly on Δ;
- **CH_poly** the same with polynomial growth.
Rules: carriers and Borel maps of CF variables are CF (relu, sign, tanh, SiLU, step, Q₀, Lion, products, any Borel map);
N_j = D_j⁻¹(X_j − m_j) is CH_lin; analytic-coefficient linear combinations of CH_lin are CH_lin; polynomials in CH
variables with analytic coefficients are CH_poly; an outer function E_s[Q(r, s)w(s)] with Q a bounded c-free Borel map
of CF row / column variables and w CH_poly is CH and bounded (outer closure); a moment of a CH_poly variable, or of a
c-free Borel map of CF variables times a CH_poly factor, is an analytic scalar. **Every argument of a non-polynomial map
(Nonlin, Moment test, optimizer kernel, kink) must be CF.** *Absorption*: if a vector V = D(c)N_j + m(c, X_{<j}) with
D invertible and m CH_lin in earlier carriers, and N_j enters CF-required positions only through V, set X_j := V; then V
is CF. A c-free Borel slope M(X_{<j}) in front of a carrier is allowed (M·X_j is CF).

**Admissible at c₀**: every scalar integral of the program (moments, Ż coefficients, outer functions, ρ̄ numerators and
energies) has a carrier chain (possibly a different one per integral) under which all non-polynomial arguments are CF;
the scalars computed so far enter as analytic coefficients.

**Good set Ω** (constructed in program order): remove from U the zero sets of every pivot, every carrier scale det D_j,
every normaliser energy, every scalar read by a sign-type map (χ_u inside sign(χ)…, scalar gradients), every Muon
Frobenius limit — each an analytic function on the previous stage's good set, removed where ≢ 0 on the component; a
function ≡ 0 on a component changes the carrier pattern (structural).

**Lead's conjectured Theorem B.** If the program is admissible at every c ∈ Ω (carrier pattern constant on components),
every limit scalar and every ρ̄_k is real-analytic on Ω; on each component of Ω each such N is ≡ 0 or vanishes only on a
closed null set (a real-analytic subvariety of positive codimension); NA holds on a whole component or fails on all of it
(in X-coordinates a discontinuity set is c-free and X has an everywhere-positive density).

**Expected obstructions to admissibility.** (O1) *moving direction*: a coordinate read in non-polynomial positions at
two non-proportional c-scales with no absorbing carrier (two-layer nets at k ≥ 3: the readout v₀ enters the input-layer
argument with slope Σ_l η χ^{(l)} φ′(h^{(l)}); Adam on an input layer feeding φ; CE-3a: one coordinate with two c-shifts).
(O2) *superlinear shifts*: a carrier's shift with product growth (gates / SwiGLU: Ż terms ∝ b ⊙ SiLU′(a) ⊙ dx; SGD-trained
norm gains); (C2)'s linear growth fails and E exp(ε²|shift|²) = ∞. (O3) structural degeneracy (a scale ≡ 0 on a
component). (O4) in-law regimes (NA fails on a whole component).

## 4. Output format of your file

1. Verdict table (claim, verdict, one line).
2. Statements (Lean-formalisable; hypotheses marked necessary / for convenience).
3. Proofs (every step), counterexamples (checked by hand), obstructions.
4. What you could not do and why; the most valuable next step.
Keep it under ~600 lines.
