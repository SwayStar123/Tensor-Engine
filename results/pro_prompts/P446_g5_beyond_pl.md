# P446: Tensor Programs beyond pseudo-Lipschitz nonlinearities with moment feedback (G5)

You are a research mathematician. Give complete, rigorous proofs (or explicit counterexamples with every number
checked) intended for formalisation in Lean 4 + Mathlib. Mark every result **proved**, **refuted** (with the
counterexample) or **open**; never call a sketch a proof. State every hypothesis precisely. Do not edit any file in
the repository; write your whole answer as your reply.

The complete end goal is TP3's (Yang, "Tensor Programs III", arXiv 2009.10685) master theorem, its modes and its
rank stability for NETSOR⊤⁺ programs (moment feedback) whose nonlinearities are Borel and polynomially bounded, not
pseudo-Lipschitz, at square widths and at variable dimensions, in the strongest *true* form, with a counterexample
for every hypothesis you keep. Go as far towards that as you can; after the prioritised targets, say what the next
most valuable true generalisation is and prove it if you can.

## Setting

Width n (square) or a width profile n = (n_c)_c over finitely many classes c (VarDim). Matrices A = W/√n with W
iid N(0, 1) entries (VarDim: an n_c × n_d matrix has iid N(0, 1/n_d) entries), mutually independent, each usable any
number of times in either orientation A or Aᵀ (transposes in any order). Vectors have one coordinate per row
i ∈ [n]. Instructions, in a fixed finite order:

- G-var: g = A x for an earlier vector x (or Aᵀ x).
- H-var (Nonlin⁺): h_i = φ(g_i; θ) with g_i the row of all earlier G-vars and θ the vector of earlier scalars.
- Moment: θ_new = (1/n) Σ_i ψ(g_i; θ) (scalars may also be continuous functions of earlier scalars).
- Initial data: the constant vector 1 (so Gaussian initial vectors are G-vars of fresh matrices on 1), constant
  initial scalars.

Every executed vector is a function of its row's G-vars and the scalars, so "the row" means the G-row
u_i = (g¹_i, …, g^k_i) ∈ ℝ^k. φ, ψ: ℝ^k × ℝ^l → ℝ jointly Borel. "Polynomially bounded" means
|f(u; θ)| ≤ A(1 + ‖u‖)^p locally uniformly in θ. "Moment-free" means no H-var or G-var reads a moment.

The limit: scalars θ* (deterministic) and the row law μ_k, by the population regression recursion. At a G-var
g = A x with input x = x(u; θ): let X be the retained earlier inputs of A (population basis, scanned in order), Y
their outputs, U the retained earlier inputs of Aᵀ, V = Aᵀ U their outputs; c* = C*⁻¹ E[X x], d* the Stein
correction D*⁻¹ E[V R] with R = x − c*ᵀX, q* = E R² (all under μ at θ*). Then
Z_new = c*ᵀY + d*ᵀU + √q* N, N ~ N(0, 1) independent. For PL φ this is TP3's Z; for Borel φ it is TP3's Z with Ż
read as the expected-partial form eq:ExpectationPartialDer (proved in Lean: `netsor_measurable_zdot_identification`).

## Givens (proved; quote, do not re-derive)

G1 (P76 Thm A, in Lean as `netsor_measurable_master_rate`). Moment-free square NETSOR⊤, φ Borel polynomially
bounded, any transposes, no nondegeneracy: for every Borel polynomially bounded test f, every ε > 0 and every s,
P(|(1/n) Σ_i f(u_i) − E_μ f| ≥ ε) ≤ C(f, ε, s) n⁻ˢ; a.s. under every coupling of widths. The proof is an induction
over instructions carrying (P76 §5.1):
  (5.1) prefix events Ω_{m,n} with P(Ω_{m,n}ᶜ) = O(n⁻ˢ) for every s;
  (5.2) restricted absolute continuity: μ_m(B) = 0 ⇒ P(Ω_{m,n} ∩ {u_i ∈ B}) = 0 for each Borel B and row i;
  (5.3) the rate for every admissible test.
Zero-innovation branch (q* = 0): the residual x − c*ᵀX is a Borel function of the prefix vanishing μ-a.s., so by
(5.2) x = Xc*, g = Yc* exactly on Ω (up to a null set). Positive branch (q* > 0): seed tests (the Gram blocks
X X, U U, X x, x², V x, V X) concentrate; on the structural event (λ_min of the Gram blocks ≥ 1/(2H), coefficient
errors ≤ 1, leverages (P_U)_ii ≤ 1/2, (1/n)Σ‖U_i‖⁴ bounded) the conditional law of g_i given the prefix is Gaussian
with variance ≥ q*/4, which propagates (5.2); the rate uses measurable Gaussian row concentration (P76 Lemma 4.1)
and polynomial Gaussian smoothing in the new coordinate (P76 Lemma 4.3), with explicit perturbation bounds for the
regression coefficients (P76 Lemma 3.1) and an all-row leverage bound (Lemma 3.2).

G2 (P76 Thm B, `netsor_controlled_master_rate`). One orientation per matrix: the same for Borel φ and tests of the
G-vars with |f(u)| ≤ A exp(B‖u‖^β), β < 2. With transposes, controlled tests are refuted: P76 Prop 7.1 and P69
Thm D (a controlled test or nonlinearity of growth exp(|x|^β) loses the finite scalar limit once a transpose is
used); P76 Prop 8.1 (a uniform L⁴ row envelope) is the true replacement. Stay with polynomial bounds whenever
transposes occur.

G3 (`netsor_measurable_modes`). For moment-free square NETSOR⊤ with Borel polynomially bounded φ and tests: rows
exchangeable; averages → E_μ f in every finite Lʳ; single-row means converge uniformly in the row index (setwise
convergence of each row's law); conditional averages given any sequence of sub-σ-algebras B_n converge in L¹ and
a.s. under any coupling; any fixed number of distinct rows converges jointly in law to iid μ rows. Proof: G1 at
every rate plus Gaussian operator-norm tails (P(‖A‖_op > r) ≤ C e^{−c r n}) for the row moment envelope.

G4 (P70 §1, refutation). One matrix, no transposes: h¹ = 1, g¹ = A1, m_n = (1/n)Σ g¹_i, h² = (1 + m_n)1,
g² = A h². Every φ is PL and parameter-controlled, Yang's rank stability holds, m_n → 0 completely, but
(1/n)Σ 𝟏{g¹_i ≠ g²_i} = 1 a.s. while the limit E 𝟏{Z¹ ≠ Z²} = 0. So TP3 [A:73-86] (PL ⁺ with polynomially bounded
tests) and the parameter-controlled theorem [A:144-159] are false as printed. The obstruction: at a zero-pivot
step the finite-width linear relation has a width-dependent coefficient (here g² = (1 + m_n) g¹), which a
discontinuous test detects.

G5 (P70 Lemma 1). If |ψ(x; θ) − ψ(x; θ*)| ≤ f(θ) ψ̄(x) with f continuous at θ*, f(θ*) = 0, then pathwise
|(1/n)Σψ(Y_i; Θ_n) − (1/n)Σψ(Y_i; θ*)| ≤ f(Θ_n)(1/n)Σψ̄(Y_i), for arbitrary rows Y_i.

G6 (P70 Thm 2, iid row oscillation). For iid e_{n,i} ~ ν, random a_n (any dependence) and T_n = (1/n)Σ H(a_n, e_{n,i})
off an event R_n: if E|H(a*, ·)|⁴ < ∞ and there are radii r_j ↓ 0 and Borel D_j ≥ 0 with
‖a − a*‖ ≤ r_j ⇒ |H(a, e) − H(a*, e)| ≤ D_j(e) (ν-a.e.), E D_j → 0, E D_j⁴ < ∞, then
P(|T_n − E H(a*, ·)| > ε) ≤ P(R_n) + P(‖a_n − a*‖ > r_j) + 3888 ε⁻⁴ n⁻² (E|H*|⁴ + E D_j⁴) for E D_j ≤ ε/3.
(P70 §7 builds a "corrected parameter-controlled theorem" (18) from this under rank stability and *frozen input
continuity* of every φ(·; θ*) at μ-a.e. input; that theorem is an unrefereed sketch. Do not rely on it; you may
use and improve its ideas.)

G7 (Lean, PL feedback, rank-free). For pseudo-Lipschitz φ with jointly PL dependence on the moments (`JointPL`),
every moment and every PL test converges without any rank hypothesis (`netsor_moment_master_joint_pl`,
`netsor_plus_modes`); VarDim with PL feedback on balanced boxes: tails of every order to the moving centre,
a.s. on summable and ratio schedules (`vardim_feedback_*`). Moment-free Borel VarDim with transposes: tails of every
order on balanced boxes around the moving centre `realLimit` at the profile's ratios, uniform near each ratio ρ
(compactness), a.s. if Σ (min n)⁻ˢ < ∞ (`vardim_borel_local_rate`, `vardim_borel_balanced_rate`). A balanced box
is a set of profiles with max_c n_c ≤ K min_c n_c. With transposes and unbalanced widths the statement is false in
probability under every coupling (at widths (N, N²) the average is exactly N(0,1)).

G8 (TP3's rank stability, `thm:rankstabilitymain`, [PS:129-130]). For vectors y, y¹, …, y^k of a NETSOR⊤
program: if Z^y = Σ b_j Z^{y^j} then a.s. for large n, y = Σ b_j y^j exactly. TP3 states it for polynomially
bounded φ; Lean proves it for PL φ (`netsor_rank_stability_general`, exact at every n for continuous functions of
the G-row since every executed row is a limit row). TP3 uses it inside the induction to treat q* = 0 steps
(`lemma:rankStability`: K_n = (1/n)Σ ψ_iψ_j(u_α) → K* implies ker K_n = ker K* eventually), and its ⁺ theorems
*assume* the analogue (`assm:asRankStab`: rank{h ∈ ℋ} = rank{Z^h} a.s. for large n, for each matrix's inputs ℋ).

## Targets, in priority order

### Target 1: master theorem and modes for Borel φ with moment feedback (square, then VarDim)

Find and prove the strongest true master theorem (every-order tail n⁻ˢ for each test, hence a.s. under every
coupling, plus G3's modes: Lʳ, uniform single-row means, conditional L¹ and a.s., exchangeability, iid limits of
distinct rows) for NETSOR⊤⁺ programs with any transposes whose φ, ψ are Borel and polynomially bounded in u, and
give a counterexample for each hypothesis you keep. A candidate (yours to confirm, sharpen or refute):

(H1) *L¹ parameter control at the limit*: for every nonlinearity, moment integrand and test F(u; θ) of the program
there are Borel D_r ≥ 0, polynomially bounded uniformly in r ≤ 1, with sup_{‖θ − θ*‖ ≤ r} |F(u; θ) − F(u; θ*)| ≤
D_r(u) and E_μ D_r → 0 as r → 0. No continuity in u. (This contains TP3's `eqn:linearParameterControl`
|φ(x; Θ) − φ(x; Θ*)| ≤ f(Θ − Θ*) φ̄(x) with Borel φ̄, and threshold maps 𝟏{u > θ} when μ has no atom at the
threshold.)

(H2) *Zero-pivot exactness or continuity*: G4 shows something is needed at steps with q* = 0. Candidates: (a) at
every step with q* = 0 the population relation x(u; θ) = c*ᵀ X(u; θ) holds μ-a.s. for every θ near θ* with c*
independent of θ (then g = Yc* exactly on Ω); or (b) every later φ, ψ, test that reads a zero-pivot G-var is
continuous in that coordinate at μ-a.e. point (an oscillation envelope as in G6 in the zero-pivot coordinates
only), with positive-pivot coordinates left Borel. Determine which is right, whether (b) can be stated on the
composed row observable, and whether anything is needed at positive-pivot steps at all.

My heuristic for why positive-pivot steps need no input regularity (check it; it may be wrong): with feedback the
input x_i = φ(u_i; θ_n) is still measurable with respect to the past, so the Gaussian conditioning identity for
g = A x is unchanged and the conditional law of g_i given the past is Gaussian with variance ≥ q*/4 on the
structural event; (5.2) propagates as in G1. θ_n enters only through (i) the seed statistics (handled if their
averages converge, by (H1) and G5) and (ii) the test, again (H1). At q* = 0 the residual x(·; θ_n) − c*ᵀX(·; θ_n)
no longer vanishes, so g = Yc* + A r_n with (1/n)‖r_n‖² → 0: the tiny fresh Gaussian component is what G4's test
detects.

Required pieces: (1.a) the square theorem with proof, organised as an induction invariant extending G1's
(5.1)–(5.3) with the moments (say what the invariant is at each step, including the moment events); (1.b) the
modes, from (1.a) by G3's argument or a replacement (say exactly what in G3's proof changes: exchangeability with
feedback, the row moment envelope with random scalars); (1.c) counterexamples showing each kept hypothesis cannot be
dropped (G4 may serve for one; check that each counterexample satisfies every other hypothesis); (1.d) the
identification of the limit with TP3's Z (eq:ExpectationPartialDer) when the moments are frozen at θ*; (1.e) VarDim:
the same on balanced boxes (G7's moving centre at the profile's ratios, tails uniform near each ratio, a.s. if
Σ (min n)⁻ˢ < ∞), or a counterexample.

### Target 2: rank stability beyond PL φ

(2.a) Prove or refute TP3's `thm:rankstabilitymain` (G8) for moment-free NETSOR⊤ with Borel polynomially bounded
φ, with Borel polynomially bounded y, y^j, in the strong form: the event that y = Σ b_j y^j fails at some row has
probability O(n⁻ˢ) for every s (hence a.s. eventually under every coupling), and also the matrix form
ker K_n = ker K*, rank K_n = rank K* for K_n = (1/n)Σ y(u_i) y(u_i)ᵀ. (Hint to check: (5.2) transfers every
μ-null linear relation to all rows on Ω; lower semicontinuity of rank plus G1 for the Gram entries gives the other
inclusion.) Also the zero stability form: f ≥ 0 Borel with E_μ f = 0 ⇒ f(u_i) = 0 for all i on an event of
probability 1 − O(n⁻ˢ).
(2.b) The same for VarDim with transposes on balanced boxes.
(2.c) Answer precisely: where does TP3 need rank stability, and do the rank-free routes (G1's population bases,
G7) remove each need? For ⁺ programs: given G4, which rank-type property (if any) is the right hypothesis, can it
be derived from (H1)/(H2), and does a Borel-φ ⁺ version of (2.a) hold (exact relations at finite width with
θ-dependent coefficients)? Is TP3's `assm:asRankStab` implied by your Target 1 hypotheses, irrelevant, or
insufficient?

### Target 3: VarDim with feedback on balanced boxes

If (1.e) does not already cover it: non-PL VarDim with moment feedback on balanced boxes (tails of every order,
a.s. on summable schedules, convergence along ratio schedules n_c/w → ρ_c > 0), or the counterexample showing what
fails. Note the moving centre: with feedback the limit scalars θ*(ρ) depend on the ratios; you need their
continuity in ρ and tails uniform near each ρ.

## Answer format

For each theorem: precise statement (quantifiers, which constants depend on what), status, complete proof. For
each counterexample: the program, all hypotheses checked, the computation. End with: (i) a table target → status;
(ii) the formalisation plan: the lemma list in dependency order, which givens each uses, and which steps of G1's
Lean induction (prefix events, restricted AC, seed tests, structural event, zero-innovation branch) change.
