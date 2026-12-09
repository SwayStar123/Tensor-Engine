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

---

# RETRY: your first answer, and the referees' objections

You answered this prompt before. Your full first answer and two independent referee reports are below. Many results
were accepted; fix exactly what was rejected or marked as a sketch. Do not restate accepted results: cite them by
number ("Thm 1.1B (accepted, with fixes 1-4 applied)") and give only the new or corrected material, complete.

Required, in priority order:
1. Thm 1.1B: apply referee B's fixes 1-4 explicitly (corrected leverage display; G_r with the missing cross terms;
   the explicit hypothesis recursion; the corrected relation to (H2)(b)). Write the corrected Step/Case where each
   fix lands in full.
2. Thm 1.2: it is false as stated (referee B's counterexample). Give the repaired statement (exact inputs must not
   read dead coordinates, else they are dead; hypothesis 3 as an envelope in (u_dead, θ) on the composed space) and
   a complete proof, including the positive-step propagation with dead coordinates (polynomial envelope including
   ‖u_dead‖, empirical L^m bounds, seed, fourth-moment and Stein-mismatch terms). Verify that the referee's
   counterexample is excluded and that C3 is still consistent. Drop the "iff" or prove it.
3. VarDim with feedback (Target 1e / Target 3): complete proofs of Thms 3.1 and 3.2 (window-average Lemma 1.2 along
   ratioFilter, the cross-scale seeds, uniformity over the box; fix 3.2(4)'s hypothesis scope). Thm 3.3 part 2 after
   §3.
4. §3.3 corrections: asRankStab "implied" only in prefix and terminal forms (referee A's any-collection
   counterexample); "sufficient", not "exactly sufficient"; TP3's rank-stability uses (A) pseudoinverse continuity,
   (B) σ̊ = 0 with σ > 0, zero stability; rank stability is proved inside TP3's NETSOR⊤ induction.
5. Missing counterexamples: (H1) failing on a nonlinearity; a scalar map discontinuous at θ*.
6. If time remains: Thm 4.1 and Thm 4.2 (VarDim) complete proofs; the characterisation question (is
   (H2)(a'-red) + (H1-comp) necessary?).

## Your first answer

Below is a complete mathematical treatment of Targets 1–3 and two further true generalisations, written for direct formalisation in Lean 4 + Mathlib. Every theorem is marked **proved**, **refuted**, or **open**, with explicit quantifiers, complete proofs, and checked counterexamples.

---

## 0. Precise Setting, Notation, and Hypotheses

### 0.1 Programs (Square and VarDim)

Let $M \ge 1$ be a finite number of mutually independent random matrices $A_1, \dots, A_M$.

- **Square width $n \in \mathbb{N}_{>0}$**: each $A_m \in \mathbb{R}^{n \times n}$ has i.i.d. $\mathcal{N}(0, 1/n)$ entries.
- **VarDim**: let $C$ be a finite nonempty set of width classes, and let $n = (n_c)_{c \in C} \in \mathbb{N}_{>0}^C$ be a width profile, with $\min n := \min_{c \in C} n_c$, $N := \max_{c \in C} n_c$, and minimum-normalised ratios $r(n) := (n_c / \min n)_{c \in C}$. Each matrix $A_m$ has fixed source class $d(m) \in C$ and target class $c(m) \in C$, and is an $n_{c(m)} \times n_{d(m)}$ matrix with i.i.d. $\mathcal{N}(0, 1/n_{d(m)})$ entries. For a ratio bound $R \ge 1$, the **balanced box** is
  $$\mathcal{B}_R := \bigl\{n \in \mathbb{N}_{>0}^C : \forall c \in C,\; n_c \le R \min n\bigr\}, \qquad B_R := \bigl\{r \in [1, R]^C : \min_{c \in C} r_c = 1\bigr\}.$$
  Note that $B_R$ is compact and path-connected (star-shaped around $\mathbf{1} = (1,\dots,1)$: for $r \in B_R$ and $t \in [0, 1]$, $(1-t)r + t\mathbf{1} \in B_R$).

A **NETSOR⊤⁺ program** of G-length $K \ge 1$ consists of:
1. $K$ G-var instructions indexed by $k = 1, \dots, K$, each specifying a matrix $m_k \in \{1,\dots,M\}$, an orientation $\tau_k \in \{1, \top\}$ (setting class $\mathrm{cls}(k) := (m_k, \tau_k)$ and opposite class $\mathrm{opp}(k) := (m_k, \tau_k^\top)$, with input class $c_{\mathrm{in}}(k)$ and output class $c_{\mathrm{out}}(k)$ in VarDim), and a jointly Borel nonlinearity $\varphi_k : \mathbb{R}^{k-1} \times \mathbb{R}^{l_k} \to \mathbb{R}$ (in VarDim, depending only on the coordinates $j < k$ with $c_{\mathrm{out}}(j) = c_{\mathrm{in}}(k)$).
2. Finitely many interleaved scalar instructions before each G-var $k$ and after G-var $K$, producing scalar prefixes $\theta_{n, 1} \in \mathbb{R}^{l_1}, \dots, \theta_{n, K} \in \mathbb{R}^{l_K}, \theta_{n, K+1} =: \theta_n \in \mathbb{R}^L$ ($0 \le l_1 \le \dots \le l_{K+1} = L$, with coordinate projections $\pi_j : \mathbb{R}^{l_k} \to \mathbb{R}^{l_j}$ for $j \le k$). Each scalar instruction is either:
   - a **constant** initial scalar,
   - a **moment** $\theta_{n, \ell} = \frac{1}{n} \sum_{i=1}^n \psi_\ell(u_i^{(k_\ell)}; \theta_{n, <\ell})$ (in VarDim, $\frac{1}{n_{c_\ell}} \sum_{i=1}^{n_{c_\ell}} \psi_\ell(u_{c_\ell, i}^{(k_\ell)}; \theta_{n, <\ell})$ for a specified class $c_\ell \in C$), with $\psi_\ell$ jointly Borel, or
   - a **scalar map** $\theta_{n, \ell} = \Phi_\ell(\theta_{n, <\ell})$, with $\Phi_\ell : \mathbb{R}^{\ell - 1} \to \mathbb{R}$ Borel and continuous at the limit $\theta^*_{<\ell}$ (or continuous everywhere).

Here $u_i^{(k)} := (g^1_i, \dots, g^k_i) \in \mathbb{R}^k$ is the $i$-th G-row after step $k$ (in VarDim, $u_{c, i}^{(k)}$ collects the coordinates with $c_{\mathrm{out}}(j) = c$, padded by $0$ elsewhere), and $x_{k, i} := \varphi_k(u_i^{(k-1)}; \theta_{n, k})$, $g^k := A_{m_k}^{\tau_k} x_k$. Initial constant vectors $\mathbf{1}$ are simply $\varphi_k \equiv 1$.

Write $\|x\| := \max_j |x_j|$ (or Euclidean norm; all norms on finite-dimensional $\mathbb{R}^d$ are equivalent) and $\bar B(\theta^*, r) := \{\theta : \|\theta - \theta^*\| \le r\}$.

- **Locally uniformly polynomially bounded** at $\theta^*$: there exist $r_0 > 0$, $A \ge 0$, $p \in \mathbb{N}$ such that $|F(u; \theta)| \le A(1 + \|u\|)^p$ for all $u$ and all $\theta \in \bar B(\theta^*, r_0)$.
- **Globally polynomially bounded in $(u, \theta)$**: there exist $A \ge 0$, $p \in \mathbb{N}$ such that $|F(u; \theta)| \le A(1 + \|u\| + \|\theta\|)^p$ for all $(u, \theta)$ (and $|\Phi_\ell(\theta)| \le A(1 + \|\theta\|)^p$ for scalar maps).

### 0.2 Population Recursion for $(\theta^*, \mu_k)$

For square width (and for VarDim at a ratio vector $\rho \in (0, \infty)^C$, using the padded representation of `VardimRate/BorelLimit.lean` with class scales $\sigma_{\mathrm{cls}(k)}(\rho) = \sqrt{\rho_{c_{\mathrm{in}}(k)} / \rho_{d(m_k)}}$ and cross scales $\gamma_k(\rho) = \sqrt{\rho_{c_{\mathrm{in}}(k)} / \rho_{c_{\mathrm{out}}(k)}}$; square has $\sigma \equiv \gamma \equiv 1$):

Define $(\mu_k, \theta^*_{k+1})$ recursively for $k = 0, 1, \dots, K$, starting from $\mu_0 = \delta_{\emptyset}$ on $\mathbb{R}^0$ and deterministic initial scalars $\theta^*_1$:
- Given $(\mu_{k-1}, \theta^*_k)$, set $x_j^*(u) := \sigma_{\mathrm{cls}(j)}(\rho) \varphi_j(u^{(j-1)}; \pi_j(\theta^*_k))$ for $1 \le j \le k$.
- Let $S_{X, k} := \{j < k : \mathrm{cls}(j) = \mathrm{cls}(k),\; q^*_j > 0\}$ and $S_{U, k} := \{t < k : \mathrm{cls}(t) = \mathrm{opp}(k),\; q^*_t > 0\}$ be the population retained bases.
- Set $C^*_k := \bigl(E_{\mu_{k-1}}[x_a^* x_b^*]\bigr)_{a,b \in S_{X,k}}$ and $D^*_k := \bigl(E_{\mu_{k-1}}[x_t^* x_{t'}^*]\bigr)_{t,t' \in S_{U,k}}$ (both strictly positive definite by construction).
- Set $c^*_k := (C^*_k)^{-1} \bigl(E_{\mu_{k-1}}[x_a^* x_k^*]\bigr)_{a \in S_{X,k}}$, $R^*_k(u) := x_k^*(u) - \sum_{a \in S_{X,k}} c^*_{k,a} x_a^*(u)$, and $q^*_k := E_{\mu_{k-1}}[(R^*_k)^2] \ge 0$.
- Set $d^*_k := \gamma_k(\rho) (D^*_k)^{-1} \bigl(E_{\mu_{k-1}}[u_t R^*_k(u)]\bigr)_{t \in S_{U,k}}$ (with $d^*_k = 0$ if $q^*_k = 0$), and
  $$a^*_k(u) := \sum_{a \in S_{X,k}} c^*_{k,a} u_a + \sum_{t \in S_{U,k}} d^*_{k,t} x_t^*(u).$$
- Define $\mu_k$ as the law of $(U, a^*_k(U) + \sqrt{q^*_k} N)$ where $U \sim \mu_{k-1}$ and $N \sim \mathcal{N}(0, 1)$ are independent.
- For each scalar instruction between G-vars $k$ and $k+1$: $\theta^*_\ell := E_{\mu_k}[\psi_\ell(\cdot; \theta^*_{<\ell})]$ (moment) or $\theta^*_\ell := \Phi_\ell(\theta^*_{<\ell})$ (scalar map).

By induction on $k$, if every $\varphi_j(\cdot; \theta^*_j)$ is polynomially bounded, then $E_{\mu_k}[(1 + \|u\|)^m] < \infty$ for all $m \in \mathbb{N}$ (hence all expectations above are finite). Let
$$P_k := \{j \le k : q^*_j > 0\}, \qquad Z_{0, k} := \{j \le k : q^*_j = 0\}, \qquad P := P_K,\; Z_0 := Z_{0, K}.$$
Let $\mu_{P_k}$ be the marginal of $\mu_k$ on the positive-pivot coordinates $u_{P_k} \in \mathbb{R}^{|P_k|}$. By induction on $k$, $\mu_{P_k}$ is **mutually absolutely continuous with Lebesgue measure** on $\mathbb{R}^{|P_k|}$, and $\mu_k = (\iota_k^*)_* \mu_{P_k}$ for the unique deterministic linear embedding $\iota_k^* : \mathbb{R}^{|P_k|} \to \mathbb{R}^k$ satisfying $(\iota_k^* u_P)_j = u_j$ for $j \in P_k$ and $(\iota_k^* u_P)_m = \sum_{a \in S_{X,m}} c^*_{m,a} (\iota_k^* u_P)_a$ for $m \in Z_{0, k}$.

### 0.3 Precision on the Candidate Hypotheses

Fix a limit $(\theta^*, \mu_k)$ (at $\rho$ in VarDim). Write $x_j(u; \theta) := \sigma_{\mathrm{cls}(j)} \varphi_j(u^{(j-1)}; \pi_j(\theta))$ for $j \le k$, $\theta \in \mathbb{R}^{l_k}$.

- **(H1) ($L^1$ parameter control at $\theta^*$)**: A jointly Borel map $F : \mathbb{R}^k \times \mathbb{R}^l \to \mathbb{R}$ satisfies **(H1)** at $(\mu_k, \theta^*)$ if $F$ is locally uniformly polynomially bounded at $\theta^*$ and there exist $r_0 > 0$, $A \ge 0$, $p \in \mathbb{N}$, a $\mu_k$-null Borel set $N_F \subset \mathbb{R}^k$, and Borel functions $D_r : \mathbb{R}^k \to [0, \infty)$ ($0 < r \le r_0$) such that:
  1. $D_r(u) \le A(1 + \|u\|)^p$ for all $u \in \mathbb{R}^k$ and all $r \in (0, r_0]$;
  2. for all $u \in \mathbb{R}^k \setminus N_F$ and all $\theta \in \bar B(\theta^*, r)$, $|F(u; \theta) - F(u; \theta^*)| \le D_r(u)$;
  3. $\lim_{r \downarrow 0} E_{\mu_k}[D_r] = 0$.

- **(H2)(a)-uniform (constant-coefficient uniform zero-pivot exactness)**: At every G-var step $k \in Z_0$, there exist $r_k > 0$ and a $\mu_{k-1}$-null Borel set $N_k \subset \mathbb{R}^{k-1}$ such that
  $$\forall u \in \mathbb{R}^{k-1} \setminus N_k, \quad \forall \theta \in \bar B(\theta^*_k, r_k), \qquad x_k(u; \theta) = \sum_{a \in S_{X,k}} c^*_{k,a} x_a(u; \theta).$$

- **(H2)(a'-red) ($\theta$-dependent uniform zero-pivot exactness on the reduced space)**: Recursively alongside the linear embedding $\iota_{k-1}(\theta) : \mathbb{R}^{|P_{k-1}|} \to \mathbb{R}^{k-1}$ (defined for $\theta$ near $\theta^*_k$, with $\iota_{k-1}(\theta^*_k) = \iota_{k-1}^*$, and setting $\widehat{F}(u_P; \theta) := F(\iota_{k-1}(\theta) u_P; \theta)$): at every $k \in Z_0$, there exist $r_k > 0$, a $\mu_{P_{k-1}}$-null Borel set $N_k \subset \mathbb{R}^{|P_{k-1}|}$, and a Borel function $c_k : \bar B(\theta^*_k, r_k) \to \mathbb{R}^{|S_{X,k}|}$ such that
  $$\forall u_P \in \mathbb{R}^{|P_{k-1}|} \setminus N_k, \quad \forall \theta \in \bar B(\theta^*_k, r_k), \qquad \widehat{x}_k(u_P; \theta) = \sum_{a \in S_{X,k}} c_{k,a}(\theta) \widehat{x}_a(u_P; \theta).$$
  The embedding then extends by $(\iota_k(\theta) u_P)_k := \sum_{a \in S_{X,k}} c_{k,a}(\theta) (\iota_{k-1}(\theta) u_P)_a$. (Notice: **(H2)(a)-uniform** is the special case where $c_k(\theta) \equiv c^*_k$ is constant, hence $\iota_k(\theta) \equiv \iota_k^*$.)

- **(H1-comp) ($L^1$ parameter control on the composed row observable)**: Given **(H2)(a'-red)**, an observable $F(u; \theta)$ satisfies **(H1-comp)** if the composed function $\widehat{F}(u_P; \theta) := F(\iota_k(\theta) u_P; \theta)$ satisfies **(H1)** at $(\mu_{P_k}, \theta^*)$.

- **(H2)(b) (oscillation envelope in zero-pivot coordinates only)**: Writing $u = (u_P, u_Z) \in \mathbb{R}^{|P_k|} \times \mathbb{R}^{|Z_{0,k}|}$ with limit surrogate $u_Z^* = A^*_k u_P$ (so $\iota_k^* u_P = (u_P, A^*_k u_P)$), an observable $F(u_P, u_Z; \theta)$ satisfies **(H2)(b)** at $(\mu_k, \theta^*)$ if $F$ is locally uniformly polynomially bounded at $\theta^*$ and there exist $r_0 > 0$, $A \ge 0$, $p \in \mathbb{N}$, a $\mu_{P_k}$-null Borel set $N_F \subset \mathbb{R}^{|P_k|}$, and Borel functions $\omega_r : \mathbb{R}^{|P_k|} \to [0, \infty)$ ($0 < r \le r_0$) such that:
  1. $\omega_r(u_P) \le A(1 + \|u_P\|)^p$ for all $u_P$ and all $r \in (0, r_0]$;
  2. for all $u_P \notin N_F$, all $v_Z$ with $\|v_Z - A^*_k u_P\| \le r$, and all $\theta \in \bar B(\theta^*, r)$,
     $$|F(u_P, v_Z; \theta) - F(u_P, A^*_k u_P; \theta^*)| \le \omega_r(u_P);$$
  3. $\lim_{r \downarrow 0} E_{\mu_{P_k}}[\omega_r] = 0$.

---

## 1. Core Analytic Lemmas

### Lemma 1.1 ($L^q$-interpolation and algebra closure of (H1)) — **proved**

Let $\nu$ be a probability measure on $\mathbb{R}^d$ with all polynomial moments finite ($E_\nu[(1 + \|u\|)^m] < \infty$ for all $m \in \mathbb{N}$).
1. *(Interpolation)* If $D_r : \mathbb{R}^d \to [0, \infty)$ ($0 < r \le r_0$) are Borel with $D_r(u) \le A(1 + \|u\|)^p$ uniformly in $r \le r_0$ and $E_\nu[D_r] \to 0$ as $r \downarrow 0$, then for every $q \ge 1$,
   $$\lim_{r \downarrow 0} E_\nu[D_r^q] = 0.$$
2. *(Algebra)* The family of jointly Borel maps $F : \mathbb{R}^d \times \mathbb{R}^l \to \mathbb{R}$ satisfying **(H1)** at $(\nu, \theta^*)$ is an $\mathbb{R}$-algebra (closed under linear combinations and pointwise products). In particular, if $F_1, \dots, F_m$ satisfy **(H1)**, then every polynomial $Q(F_1, \dots, F_m)$ (including $x_a x_b$, $u_t x_a$, and $(\sum_{t \in S_U} x_t^2)^2$) satisfies **(H1)**. The same holds for **(H2)(b)**.

**Proof.**
1. Write $D_r^q = D_r^{1/2} \cdot D_r^{q - 1/2}$. By Cauchy–Schwarz,
   $$E_\nu[D_r^q] \le \bigl(E_\nu[D_r]\bigr)^{1/2} \bigl(E_\nu[D_r^{2q - 1}]\bigr)^{1/2} \le \bigl(E_\nu[D_r]\bigr)^{1/2} \Bigl(A^{2q-1} E_\nu\bigl[(1 + \|u\|)^{p(2q-1)}\bigr]\Bigr)^{1/2}.$$
   Since $E_\nu[(1 + \|u\|)^{p(2q-1)}] < \infty$ is independent of $r$ and $E_\nu[D_r] \to 0$, we get $E_\nu[D_r^q] \to 0$.
2. Linearity is immediate (take $N_{aF + bG} = N_F \cup N_G$ and $D_r = |a| D_{F,r} + |b| D_{G,r}$). For a product $FG$, on $u \notin N_F \cup N_G$ and $\theta \in \bar B(\theta^*, r)$ ($r \le \min(r_{0,F}, r_{0,G})$):
   $$|F(u; \theta) G(u; \theta) - F(u; \theta^*) G(u; \theta^*)| \le D_{F,r}(u)|G(u; \theta^*)| + |F(u; \theta^*)| D_{G,r}(u) + D_{F,r}(u) D_{G,r}(u) =: D_{FG,r}(u).$$
   Then $D_{FG,r}$ is Borel and uniformly polynomially bounded. By Cauchy–Schwarz and part (1),
   $$E_\nu[D_{F,r} |G(\cdot; \theta^*)|] \le (E_\nu[D_{F,r}^2])^{1/2} (E_\nu[|G(\cdot; \theta^*)|^2])^{1/2} \to 0,$$
   and similarly for the other two terms; hence $E_\nu[D_{FG,r}] \to 0$. The proof for **(H2)(b)** is identical. $\square$

---

### Lemma 1.2 (Parameter-to-frozen rate transfer) — **proved**

Let $F : \mathbb{R}^d \times \mathbb{R}^l \to \mathbb{R}$ satisfy **(H1)** at $(\nu, \theta^*)$, where $\nu$ has all polynomial moments finite. Let $(m_z)_{z \in \iota}$ be positive integers along a filter $\mathcal{F}$, and for each $z$ let $v_1, \dots, v_{r_z} \in \mathbb{R}^d$ ($r_z \ge m_z$) and $\Theta_z \in \mathbb{R}^l$ be random elements on a probability space $(\mathcal{X}_z, \mathbb{P}_z)$, with a measurable event $R_z$ and a measurable sub-event $\Omega_z \subseteq R_z$. Suppose:
- *(a)* $\mathbb{P}_z(R_z \setminus \Omega_z) = O(m_z^{-s})$ eventually along $\mathcal{F}$ for every $s \in \mathbb{N}$;
- *(b)* Restricted AC on $\Omega_z$: $\nu(B) = 0 \implies \mathbb{P}_z(\Omega_z \cap \{v_i \in B\}) = 0$ for every Borel $B \subset \mathbb{R}^d$ and $1 \le i \le r_z$;
- *(c)* Parameter-free rate on $R_z$: for every Borel polynomially bounded $g : \mathbb{R}^d \to \mathbb{R}$, every $\eta > 0$, and every $s \in \mathbb{N}$, $\mathbb{P}_z\bigl(R_z \cap \{|\frac{1}{r_z}\sum_{i=1}^{r_z} g(v_i) - E_\nu g| \ge \eta\}\bigr) = O(m_z^{-s})$ eventually along $\mathcal{F}$;
- *(d)* Scalar rate on $R_z$: for every $\delta > 0$ and $s \in \mathbb{N}$, $\mathbb{P}_z(R_z \cap \{\|\Theta_z - \theta^*\| > \delta\}) = O(m_z^{-s})$ eventually along $\mathcal{F}$.

Then for every $\varepsilon > 0$ and every $s \in \mathbb{N}$,
$$\mathbb{P}_z\left(R_z \cap \left\{\left|\frac{1}{r_z} \sum_{i=1}^{r_z} F(v_i; \Theta_z) - E_\nu[F(\cdot; \theta^*)]\right| \ge \varepsilon\right\}\right) = O(m_z^{-s}) \quad \text{eventually along } \mathcal{F}.$$

**Proof.** Fix $\varepsilon > 0$ and $s \in \mathbb{N}$. Choose $r \in (0, r_0]$ such that $E_\nu[D_r] < \varepsilon / 3$. Define the four bad subsets of $R_z$:
- $B_1 := R_z \setminus \Omega_z$;
- $B_2 := \Omega_z \cap \{\exists i \le r_z,\; v_i \in N_F\}$;
- $B_3 := R_z \cap \{\|\Theta_z - \theta^*\| > r\}$;
- $B_4 := R_z \cap \bigl\{\bigl|\frac{1}{r_z}\sum_{i=1}^{r_z} D_r(v_i) - E_\nu D_r\bigr| \ge \frac{\varepsilon}{3}\bigr\} \cup R_z \cap \bigl\{\bigl|\frac{1}{r_z}\sum_{i=1}^{r_z} F(v_i; \theta^*) - E_\nu F(\cdot; \theta^*)\bigr| \ge \frac{\varepsilon}{3}\bigr\}$.

On $R_z \setminus (B_1 \cup B_2 \cup B_3 \cup B_4)$, every $i \le r_z$ satisfies $v_i \notin N_F$ and $\|\Theta_z - \theta^*\| \le r$, so $|F(v_i; \Theta_z) - F(v_i; \theta^*)| \le D_r(v_i)$, whence
$$\left|\frac{1}{r_z}\sum_{i=1}^{r_z} F(v_i; \Theta_z) - E_\nu F(\cdot; \theta^*)\right| \le \frac{1}{r_z}\sum_{i=1}^{r_z} D_r(v_i) + \left|\frac{1}{r_z}\sum_{i=1}^{r_z} F(v_i; \theta^*) - E_\nu F(\cdot; \theta^*)\right| < \Bigl(E_\nu D_r + \frac{\varepsilon}{3}\Bigr) + \frac{\varepsilon}{3} < \varepsilon.$$
Now $\mathbb{P}_z(B_2) \le \sum_{i=1}^{r_z} \mathbb{P}_z(\Omega_z \cap \{v_i \in N_F\}) = 0$ by (b), while $\mathbb{P}_z(B_1), \mathbb{P}_z(B_3), \mathbb{P}_z(B_4)$ are all $O(m_z^{-s})$ eventually along $\mathcal{F}$ by (a), (d), and (c) applied to the fixed parameter-free Borel polynomially bounded functions $D_r$ and $F(\cdot; \theta^*)$. Summing gives the bound. $\square$

---

### Lemma 1.3 (Cutoff lemma: from **(H2)(b)** to **(H1-comp)** and random linear embeddings) — **proved**

Let $\nu$ be a probability measure on $\mathbb{R}^{d_1}$ with all polynomial moments finite, $A^* \in \mathbb{R}^{d_2 \times d_1}$, and let $F : \mathbb{R}^{d_1} \times \mathbb{R}^{d_2} \times \mathbb{R}^l \to \mathbb{R}$ satisfy **(H2)(b)** at $((\mathrm{id}, A^*)_* \nu, \theta^*)$ with polynomial bound $|F(u_P, v_Z; \theta)| \le C_0 (1 + \|u_P\| + \|v_Z\|)^{p_0}$ for $\|\theta - \theta^*\| \le r_0$ and oscillation envelopes $\omega_r(u_P)$.

1. *(Random embedding form)* For every $\delta \in (0, \min(r_0, 1)]$, let $M(\delta) := \delta^{-1/2} \ge 1$ and $r(\delta) := \min(r_0, \delta^{1/2})$. Define the Borel function
   $$\widetilde{D}_\delta(u_P) := \omega_{r(\delta)}(u_P) + C_1 (1 + \|u_P\|)^{p_0} \mathbf{1}\{\|u_P\| > M(\delta)\},$$
   where $C_1 := 2 C_0 (2 + \|A^*\|_{\mathrm{op}})^{p_0}$. Then $\widetilde{D}_\delta$ is uniformly polynomially bounded for $\delta \in (0, \min(r_0, 1)]$, $\lim_{\delta \downarrow 0} E_\nu[\widetilde{D}_\delta] = 0$, and for every $u_P \notin N_F$, every matrix $A \in \mathbb{R}^{d_2 \times d_1}$ with $\|A - A^*\|_{\mathrm{op}} \le \delta$, and every $\theta \in \bar B(\theta^*, \delta)$:
   $$|F(u_P, A u_P; \theta) - F(u_P, A^* u_P; \theta^*)| \le \widetilde{D}_\delta(u_P).$$
2. *(Composed observable form)* Consequently, if $\theta \mapsto A(\theta) \in \mathbb{R}^{d_2 \times d_1}$ is continuous at $\theta^*$ with $A(\theta^*) = A^*$, then the composed observable $\widehat{F}(u_P; \theta) := F(u_P, A(\theta) u_P; \theta)$ satisfies **(H1)** at $(\nu, \theta^*)$ (i.e., $F$ satisfies **(H1-comp)**).

**Proof.**
1. For $u_P \notin N_F$, $\|A - A^*\|_{\mathrm{op}} \le \delta \le \min(r_0, 1)$, and $\|\theta - \theta^*\| \le \delta$:
   - If $\|u_P\| \le M(\delta) = \delta^{-1/2}$, then $\|A u_P - A^* u_P\| \le \delta \cdot \delta^{-1/2} = \delta^{1/2}$ (Wait: to ensure $\|A u_P - A^* u_P\| \le r(\delta) = \min(r_0, \delta^{1/2})$, restrict to $\delta \le \min(r_0^2, 1)$ so $r(\delta) = \delta^{1/2} \le r_0$ and $\delta \le \delta^{1/2} = r(\delta)$!). Then $\|A u_P - A^* u_P\| \le r(\delta)$ and $\|\theta - \theta^*\| \le \delta \le r(\delta)$, so by **(H2)(b)**, $|F(u_P, A u_P; \theta) - F(u_P, A^* u_P; \theta^*)| \le \omega_{r(\delta)}(u_P) \le \widetilde{D}_\delta(u_P)$.
   - If $\|u_P\| > M(\delta)$, then $\|A u_P\| \le (\|A^*\|_{\mathrm{op}} + 1)\|u_P\|$ and $\|A^* u_P\| \le \|A^*\|_{\mathrm{op}}\|u_P\|$, so $1 + \|u_P\| + \|A u_P\| \le (2 + \|A^*\|_{\mathrm{op}})(1 + \|u_P\|)$, giving $|F(u_P, A u_P; \theta) - F(u_P, A^* u_P; \theta^*)| \le 2 C_0 (2 + \|A^*\|_{\mathrm{op}})^{p_0} (1 + \|u_P\|)^{p_0} = C_1 (1 + \|u_P\|)^{p_0} \le \widetilde{D}_\delta(u_P)$.
   Finally, $\widetilde{D}_\delta(u_P) \le A(1 + \|u_P\|)^p + C_1(1 + \|u_P\|)^{p_0}$ uniformly in $\delta \le \min(r_0^2, 1)$, $E_\nu[\omega_{r(\delta)}] \to 0$, and $E_\nu[(1 + \|u_P\|)^{p_0} \mathbf{1}\{\|u_P\| > \delta^{-1/2}\}] \to 0$ by Dominated Convergence.
2. Given continuity of $A(\cdot)$ at $\theta^*$, set $\eta(r) := \max\bigl(r, \sup_{\|\theta - \theta^*\| \le r} \|A(\theta) - A^*\|_{\mathrm{op}}\bigr)$. Choose $r_1 \in (0, r_0]$ with $\eta(r_1) \le \min(r_0^2, 1)$. Then $\eta(r) \downarrow 0$ as $r \downarrow 0$, and $D_r(u_P) := \widetilde{D}_{\eta(r)}(u_P)$ witnesses **(H1)** for $\widehat{F}$. $\square$

---

### Lemma 1.4 (Global polynomial Gaussian smoothing inequality) — **proved**

Let $f : \mathbb{R}^d \times \mathbb{R} \to \mathbb{R}$ be Borel with $|f(u, y)| \le A(1 + \|u\| + |y|)^p$ ($A \ge 0$, $p \in \mathbb{N}$). Define $K_f(u; a, \sigma) := \int_{\mathbb{R}} f(u, a + \sigma z) \, \gamma(dz)$, where $\gamma = \mathcal{N}(0, 1)$. For all $0 < \sigma_{\min} \le \sigma, \sigma_* \le \sigma_{\max}$ and all $u \in \mathbb{R}^d$, $a, a_* \in \mathbb{R}$ (with no smallness restriction on $|a - a_*|$):
$$|K_f(u; a, \sigma) - K_f(u; a_*, \sigma_*)| \le C_{A, p, \sigma_{\min}, \sigma_{\max}} \bigl(|a - a_*| + |\sigma - \sigma_*|\bigr) \Bigl((1 + \|u\|)^p + |a_*|^p + |a - a_*|^p + 1\Bigr),$$
where $C_{A, p, \sigma_{\min}, \sigma_{\max}} := \frac{4^p A (1 + \sigma_{\max}^p)}{\sigma_{\min}} E_\gamma\bigl[(1 + |Z|^p)(|Z| + |Z^2 - 1|)\bigr] < \infty$.

**Proof.** Fix $u, a, a_*, \sigma, \sigma_*$. For $t \in [0, 1]$, set $a_t := a_* + t(a - a_*)$ and $\sigma_t := \sigma_* + t(\sigma - \sigma_*) \in [\sigma_{\min}, \sigma_{\max}]$. Write $K_f(u; a_t, \sigma_t) = \int_{\mathbb{R}} f(u, y) p_{a_t, \sigma_t}(y) \, dy$ where $p_{a,\sigma}(y) = (2\pi\sigma^2)^{-1/2} \exp\bigl(-(y-a)^2/(2\sigma^2)\bigr)$. Direct differentiation gives
$$\frac{\partial}{\partial t} p_{a_t, \sigma_t}(y) = \left[\frac{a - a_*}{\sigma_t} \frac{y - a_t}{\sigma_t} + \frac{\sigma - \sigma_*}{\sigma_t} \left(\left(\frac{y - a_t}{\sigma_t}\right)^2 - 1\right)\right] p_{a_t, \sigma_t}(y).$$
Since $|a_t| \le |a_*| + |a - a_*|$ and $\sigma_t \in [\sigma_{\min}, \sigma_{\max}]$, the integrand $|f(u, y) \partial_t p_{a_t, \sigma_t}(y)|$ is uniformly dominated in $t \in [0, 1]$ by $C(u, a, a_*, \sigma_{\min}, \sigma_{\max}) (1 + |y|)^{p+2} \exp\bigl(-y^2 / (4\sigma_{\max}^2)\bigr) \in L^1(\mathbb{R})$. By Dominated Convergence we differentiate under the integral sign, apply the fundamental theorem of calculus on $[0, 1]$, and substitute $y = a_t + \sigma_t z$:
$$|K_f(u; a, \sigma) - K_f(u; a_*, \sigma_*)| \le \frac{1}{\sigma_{\min}} \int_0^1 \Bigl(|a - a_*| E_\gamma[|f(u, a_t + \sigma_t Z)| |Z|] + |\sigma - \sigma_*| E_\gamma[|f(u, a_t + \sigma_t Z)| |Z^2 - 1|]\Bigr) dt.$$
Since $|a_t| \le |a_*| + |a - a_*|$ and $\sigma_t \le \sigma_{\max}$, using $(x_1 + x_2 + x_3 + x_4)^p \le 4^p (x_1^p + x_2^p + x_3^p + x_4^p)$ yields
$$|f(u, a_t + \sigma_t Z)| \le 4^p A \bigl((1 + \|u\|)^p + |a_*|^p + |a - a_*|^p + \sigma_{\max}^p |Z|^p\bigr) \le 4^p A (1 + \sigma_{\max}^p) (1 + |Z|^p) \bigl((1 + \|u\|)^p + |a_*|^p + |a - a_*|^p + 1\bigr).$$
Substituting into the integral over $t \in [0, 1]$ yields the stated bound. $\square$

---

### Lemma 1.5 (Elementary $\mathbb{Q}$-linearly independent Borel map and Baire selector) — **proved**

Define $\sigma(u) := \frac{1}{2} + \frac{1}{\pi}\arctan(u) \in (0, 1)$ ($u \in \mathbb{R}$), and for $k \ge 1$ and $v \in \{0, 1, \dots, 2^k - 1\}$, set $m(k, v) := 2^k + v \ge 2$. Notice $(k, v) \mapsto m(k, v)$ is a bijection onto $\mathbb{N}_{\ge 2}$. Define
$$f_0(x) := \sum_{k=1}^\infty 2^{-m(k, \lfloor 2^k x \rfloor)!} \in [0, 1] \quad (x \in (0, 1)), \qquad \psi_{\mathrm{indep}}(u) := f_0(\sigma(u)) \in [0, 1] \quad (u \in \mathbb{R}).$$
Then:
1. *(Borel and $\mu$-a.e. continuous with explicit oscillation envelope)* $\psi_{\mathrm{indep}}$ is Borel, bounded by $1$, continuous at every $u \notin \sigma^{-1}(\mathbb{D})$ (where $\mathbb{D} = \{j 2^{-k} : k \ge 1, 0 < j < 2^k\}$ is countable), and satisfies **(H2)(b)** w.r.t. $\mathcal{N}(0, 1)$: for $r \in (0, 1]$, setting $k(r) := \max(1, \lfloor \frac{1}{2}\log_2(1/r) \rfloor)$ and $U_r := \{u : \mathrm{dist}(\sigma(u), 2^{-k(r)}\mathbb{Z}) > r/\pi\}$,
   $$D^{\mathrm{osc}}_r(u) := 2 \cdot 2^{-m(k(r)+1, 0)!} \mathbf{1}_{U_r}(u) + \mathbf{1}_{U_r^c}(u) \in [0, 1]$$
   is Borel, satisfies $\sup_{|v - u| \le r} |\psi_{\mathrm{indep}}(v) - \psi_{\mathrm{indep}}(u)| \le D^{\mathrm{osc}}_r(u)$ for all $u \in \mathbb{R}$, and $E_{Z \sim \mathcal{N}(0,1)}[(D^{\mathrm{osc}}_r(Z))^q] \le 2^q \cdot 2^{-q \cdot m(k(r)+1, 0)!} + \frac{4}{\pi}(r^{1/2} + r) \to 0$ for every $q \ge 1$.
2. *($\mathbb{Q}$-linear independence)* The family $\{f_0(x) : x \in (0, 1)\}$ is linearly independent over $\mathbb{Q}$.
3. *(Explicit Borel multiset decoding)* For each $n \ge 1$, let $\Delta_n := \{(x_1, \dots, x_n) \in (0, 1)^n : x_1 < \dots < x_n\}$ and $T_n(x_1, \dots, x_n) := \frac{1}{n}\sum_{j=1}^n f_0(x_j)$. Then each $T_n$ is injective, the images $R_n := T_n(\Delta_n)$ are pairwise disjoint Borel sets, and $T_n^{-1} : R_n \to \Delta_n$ is Borel.
4. *(Explicit Borel Baire-category selector into a dense $G_\delta$ null set)* Let $\mathbb{Q} = \{q_1, q_2, \dots\}$, $U_m := \bigcup_{r=1}^\infty (q_r - 2^{-m-r-1}, q_r + 2^{-m-r-1})$, and $B := \bigcap_{m=1}^\infty U_m$. Then $B$ is a Borel set of Lebesgue measure $0$. Moreover, for each $L \ge 1$ there exists a Borel map $s_L : (\mathbb{R} \setminus \{0\})^L \times (0, \infty) \to \mathbb{R}$ such that for every $(\xi_1, \dots, \xi_L) \in (\mathbb{R} \setminus \{0\})^L$ and $\delta > 0$:
   $$|s_L(\xi_1, \dots, \xi_L; \delta)| < \min(\delta, 1/2) \quad \text{and} \quad \forall \ell \in \{1, \dots, L\},\; \bigl(1 + s_L(\xi_1, \dots, \xi_L; \delta)\bigr) \xi_\ell \in B.$$

**Proof.**
1. Each $x \mapsto \lfloor 2^k x \rfloor$ is Borel, and $0 \le f_0(x) \le \sum_{m=2}^\infty 2^{-m!} < \sum_{j=2}^\infty 2^{-j} = 1/2 < 1$. Since $0 < \sigma'(u) = \frac{1}{\pi(1+u^2)} \le \frac{1}{\pi}$, if $u \in U_r$ and $|v - u| \le r$, then $|\sigma(v) - \sigma(u)| \le r/\pi$, so $\sigma(v)$ and $\sigma(u)$ lie in the same open dyadic interval $(j 2^{-k(r)}, (j+1) 2^{-k(r)})$. Hence $\lfloor 2^j \sigma(v) \rfloor = \lfloor 2^j \sigma(u) \rfloor$ for all $1 \le j \le k(r)$, giving $|\psi_{\mathrm{indep}}(v) - \psi_{\mathrm{indep}}(u)| \le \sum_{m = m(k(r)+1, 0)}^\infty 2^{-m!} \le 2 \cdot 2^{-m(k(r)+1, 0)!}$. For $Z \sim \mathcal{N}(0,1)$, the density of $Y = \sigma(Z)$ at $y = \sigma(u) \in (0, 1)$ is
   $$p_Y(y) = \frac{\frac{1}{\sqrt{2\pi}} e^{-u^2/2}}{\frac{1}{\pi(1 + u^2)}} = \sqrt{\frac{\pi}{2}} (1 + u^2) e^{-u^2/2} \le \sqrt{\frac{\pi}{2}} \cdot 2 e^{-1/2} = \sqrt{\frac{2\pi}{e}} < 2$$
   (since $t \mapsto (1 + t)e^{-t/2}$ attains its maximum $2e^{-1/2}$ on $[0, \infty)$ at $t = 1$). Since $U_r^c$ corresponds to $Y$ lying within $r/\pi$ of the $2^{k(r)} + 1$ grid points $j 2^{-k(r)}$, we get $P(Z \notin U_r) \le (2^{k(r)} + 1) \cdot 2 \cdot \frac{2r}{\pi} \le \frac{4}{\pi}(r^{-1/2} + 1)r = \frac{4}{\pi}(r^{1/2} + r)$.
2. Suppose $\sum_{j=1}^n c_j f_0(x_j) = 0$ with $n \ge 1$, distinct $x_1, \dots, x_n \in (0, 1)$, and $c_j \in \mathbb{Z} \setminus \{0\}$. Let $C := \sum_{j=1}^n |c_j| \ge 1$. Choose $k_0 \ge 1$ large enough that $2^{-k_0} < \min_{i \neq j} |x_i - x_j|$ (so $v_j := \lfloor 2^{k_0} x_j \rfloor$ are pairwise distinct), and $2^{(2^{k_0} - 1)(2^{k_0} - 1)!} > 4C$. Let $m_* := \min_{1 \le j \le n} m(k_0, v_j) \ge 2^{k_0}$; since $v_j$ are distinct and $v \mapsto 2^{k_0} + v$ is injective, $m_*$ is achieved at a unique index $j^*$. Multiply $\sum_{j=1}^n c_j f_0(x_j) = 0$ by $2^{m_*!}$:
   $$0 = \underbrace{\sum_{j=1}^n c_j \sum_{k=1}^{k_0 - 1} 2^{m_*! - m(k, \lfloor 2^k x_j \rfloor)!}}_{S_1} + c_{j^*} + \underbrace{\sum_{\substack{1 \le j \le n,\, k \ge k_0 \\ (j, k) \neq (j^*, k_0)}} c_j 2^{m_*! - m(k, \lfloor 2^k x_j \rfloor)!}}_{S_3}.$$
   - Every term in $S_1$ has $k \le k_0 - 1$, hence $m(k, \lfloor 2^k x_j \rfloor) \le 2^{k_0} - 1 \le m_* - 1$, so $m_*! - m! \ge (m_* - 1)(m_* - 1)!$. Thus $S_1 \in D \mathbb{Z}$ where $D := 2^{(m_* - 1)(m_* - 1)!} > 4C$.
   - Since $1 \le |c_{j^*}| \le C < D/2$, we have $\mathrm{dist}(S_1 + c_{j^*}, D\mathbb{Z}) = |c_{j^*}| \ge 1$.
   - Every term in $S_3$ has $m(k, \lfloor 2^k x_j \rfloor) \ge m_* + 1$, and for each $j$ these exponents are strictly increasing in $k$, so
     $$|S_3| \le \sum_{j=1}^n |c_j| \sum_{m = m_* + 1}^\infty 2^{m_*! - m!} \le 2 C \cdot 2^{m_*! - (m_*+1)!} = 2 C \cdot 2^{-m_* \cdot m_*!} < \frac{1}{2}.$$
   Hence $|S_1 + c_{j^*} + S_3| \ge 1 - \frac{1}{2} = \frac{1}{2} > 0$, a contradiction.
3. Injectivity of $T_n$ and disjointness of $R_n = T_n(\Delta_n)$ across $n \ge 1$ follow immediately from (2): if $\frac{1}{n}\sum_{j=1}^n f_0(x_j) = \frac{1}{m}\sum_{i=1}^m f_0(y_i)$, multiplying by $nm$ gives $\sum m f_0(x_j) - \sum n f_0(y_i) = 0$, forcing $\{x_1, \dots, x_n\} = \{y_1, \dots, y_m\}$, $n = m$, and $x = y$. Borel measurability of $R_n$ and $T_n^{-1}$ follows either from the Luzin–Suslin theorem (since $\Delta_n$ is a standard Borel space and $T_n$ is Borel injective) or elementarily by reading off the exact bin count $c_{k, v}(n, y) := |\{j : \lfloor 2^k x_j \rfloor = v\}|$ for $k \ge k_0(n)$ (with $2^{(2^k - 1)(2^k - 1)!} > 4n$) as the unique integer in $\{0, \dots, n\}$ congruent modulo $2^{(m(k,v)-1)(m(k,v)-1)!}$ to the nearest integer of $2^{m(k,v)!} n y$: $y \in R_n$ iff these counts sum to $n$ at every $k \ge k_0(n)$, satisfy binary consistency $c_{k,v} = c_{k+1, 2v} + c_{k+1, 2v+1}$, are eventually in $\{0, 1\}$, have limits $x_j = \lim_{k\to\infty} v_{k,j} 2^{-k} \in (0, 1)$, and satisfy $T_n(x_1, \dots, x_n) = y$ (all countable arithmetic Borel operations).
4. Clearly $\lambda(U_m) \le \sum_{r=1}^\infty 2^{-m-r} = 2^{-m}$, so $\lambda(B) = 0$. Enumerate all bounded open rational intervals $I_a = (p_a, q_a)$ ($a \ge 1$). Set $(\alpha_0, \beta_0) := (-\min(\delta, 1/2), \min(\delta, 1/2))$. Recursively for $m \ge 1$, let $a_m$ be the least $a \ge 1$ such that $[p_a, q_a] \subset (\alpha_{m-1}, \beta_{m-1})$, $q_a - p_a \le 2^{-m}$, and $(1 + [p_a, q_a])\xi_\ell \subset U_m$ for all $\ell \le L$, and set $(\alpha_m, \beta_m) := (p_{a_m}, q_{a_m})$. Because each $\xi_\ell \neq 0$, the set $\{t : (1+t)\xi_\ell \in U_m\}$ is open and dense, so the finite intersection over $\ell \le L$ is open and dense in $(\alpha_{m-1}, \beta_{m-1})$ and always contains such a closed rational interval $[p_a, q_a]$. By compactness of $[p_a, q_a]$, $(1 + [p_a, q_a])\xi_\ell \subset U_m$ holds iff it holds for some finite partial union $\bigcup_{r=1}^R (q_r - 2^{-m-r-1}, q_r + 2^{-m-r-1})$, which is an open condition in $\xi_\ell$; hence $a_m$ and $\alpha_m$ are Borel in $(\xi_1, \dots, \xi_L, \delta)$. Setting $s_L := \lim_{m\to\infty} \alpha_m$ gives a Borel map with $s_L \in \bigcap_{m \ge 1} [p_{a_m}, q_{a_m}] \subset (-\min(\delta, 1/2), \min(\delta, 1/2))$ and $(1 + s_L)\xi_\ell \in \bigcap_{m \ge 1} U_m = B$ for every $\ell \le L$. $\square$

---

## 2. Target 1: Master Theorem and Modes for Borel $\varphi$ with Moment Feedback (Square)

### 2.1 Main Square Master Theorems (Target 1a)

First, we settle the exact dichotomy between **(H2)(a)** and **(H2)(b)** and positive-pivot steps:

- **Positive-pivot steps ($q^*_k > 0$)** require **no continuity in $u$ whatsoever** (confirming the heuristic, with two new analytic ingredients beyond G1: the algebra/$L^q$-interpolation of **(H1)** for seed statistics, and the Stein-input parameter-mismatch term $\sum_{t \in S_U} d^*_t(x_t(u_i; \theta_n) - x_t(u_i; \theta^*))$ in $a_{n,i} - a^*(u_i)$ handled by Lemma 1.4 + Lemma 1.1).
- **Candidate (H2)(a)-uniform** is **right** for arbitrary Borel tests (zero continuity in $u$ anywhere). Weakening its uniform null set $N_k$ to a $\theta$-dependent null set $N_k(\theta)$ is **refuted** (Counterexample C2b).
- **Candidate (H2)(b) as stated is refuted** by **Program Z*** (Counterexample C3): when an inexact zero-pivot step ($q^*_k = 0$, failing exact linear dependence) occurs on a matrix $A$ that is later reused at a positive-pivot step, the tiny $O(n^{-1/2})$ perturbation in the zero-pivot output leaks the future Gaussian direction of $A$ to the past $\sigma$-algebra, allowing a $\mu$-a.e.-continuous moment to steer a later *positive-pivot* coordinate into a Lebesgue-null Borel set $B$, breaking a bounded parameter-free Borel test that does not even read the zero-pivot coordinate.
- **What IS true for (H2)(b) and composed row observables**:
  1. Under **(H2)(a'-red) + (H1-comp)** (exact $\theta$-dependent zero-pivot relations on the reduced space $u_P$, with **(H1)** on the composed observables $\widehat{F}(u_P; \theta) = F(\iota(\theta) u_P; \theta)$ — strictly containing both **(H2)(a)-uniform** and **(H2)(b)** on $\theta$-varying zero-pivots such as G4!), the full master rate theorem holds at every order $O(n^{-s})$ even when matrices are reused arbitrarily (Theorem 1.1B).
  2. More generally, on the **prefix rank-stability event** $R_n := \bigcap_{k \in Z_0} \{x_k \in \mathrm{span}\{x_j : j \in S_{X,k}\}\}$, **(H1) + (H2)(b)** gives an unconditional $O(n^{-s})$ rate on $R_n$ (Theorem 1.3), yielding a.s. convergence under qualitative prefix `assm:asRankStab` and every-order tails under quantitative prefix `assm:asRankStab`.
  3. Without rank stability, **(H2)(b)** succeeds iff every inexact zero-pivot step uses a matrix that is **never reused** at any later G-var step (Hybrid Theorem 1.2).

We state and prove the unified master theorem (**Theorem 1.1B**, with **Theorem 1.1A** as immediate corollary), followed by **Theorem 1.3** (event-restricted under **(H2)(b)**) and **Theorem 1.2** (hybrid dead-matrix zero-pivots).

---

#### Theorem 1.1B (Unified Square NETSOR⊤⁺ Master Rate Theorem) — **proved**

Let $\mathcal{P}$ be a square NETSOR⊤⁺ program of G-length $K$ with arbitrary transposes, jointly Borel nonlinearities $\varphi_k$ and moment integrands $\psi_\ell$, and Borel scalar maps $\Phi_\ell$ continuous at $\theta^*_{<\ell}$. Assume:
1. **(H2)(a'-red)** holds at every zero-pivot step $k \in Z_0$;
2. **(H1-comp)** holds for every G-var input $\varphi_k$ ($1 \le k \le K$) and every moment integrand $\psi_\ell$ ($1 \le \ell \le L$).

Then for every jointly Borel test $f : \mathbb{R}^K \times \mathbb{R}^L \to \mathbb{R}$ satisfying **(H1-comp)** at $(\mu_K, \theta^*)$, every $\varepsilon > 0$, and every $s \in \mathbb{N}$, there exists $C = C(\mathcal{P}, f, \varepsilon, s) < \infty$ such that for all $n \ge 1$:
$$\mathbb{P}\left(\left|\frac{1}{n} \sum_{i=1}^n f(u_i; \theta_n) - E_{\mu_K}\bigl[f(\cdot; \theta^*)\bigr]\right| \ge \varepsilon\right) \le C n^{-s},$$
and for every scalar $\theta_{n, \ell}$ ($1 \le \ell \le L$), $\mathbb{P}(|\theta_{n, \ell} - \theta^*_\ell| \ge \varepsilon) \le C(\mathcal{P}, \ell, \varepsilon, s) n^{-s}$. Consequently, under every coupling of widths $n = 1, 2, \dots$, $\frac{1}{n}\sum_{i=1}^n f(u_i; \theta_n) \to E_{\mu_K}[f(\cdot; \theta^*)]$ and $\theta_n \to \theta^*$ almost surely.

#### Corollary 1.1A (All-Borel Square NETSOR⊤⁺ Master Rate Theorem under (H1) + (H2)(a)-uniform) — **proved**

If a square NETSOR⊤⁺ program satisfies **(H1)** for all $\varphi_k, \psi_\ell$ and **(H2)(a)-uniform** at every $k \in Z_0$, then Theorem 1.1B holds for **every** jointly Borel test $f : \mathbb{R}^K \times \mathbb{R}^L \to \mathbb{R}$ satisfying **(H1)** (in particular, every parameter-free Borel polynomially bounded test $f : \mathbb{R}^K \to \mathbb{R}$), with **no continuity in $u$ anywhere**.

**Proof of Corollary 1.1A from Theorem 1.1B.** Under **(H2)(a)-uniform**, $c_k(\theta) \equiv c^*_k$ is constant, so $\iota_k(\theta) \equiv \iota_k^*$. Since $\mu_k = (\iota_k^*)_* \mu_{P_k}$, a set $N \subset \mathbb{R}^k$ is $\mu_k$-null iff $(\iota_k^*)^{-1}(N)$ is $\mu_{P_k}$-null, and $\widehat{F}(u_P; \theta) = F(\iota_k^* u_P; \theta)$ satisfies **(H1)** at $(\mu_{P_k}, \theta^*)$ whenever $F$ satisfies **(H1)** at $(\mu_k, \theta^*)$. Thus **(H2)(a'-red)** and **(H1-comp)** hold. $\square$

**Proof of Theorem 1.1B.**

*Step 0 (Automatic continuity of $c_k(\theta)$ and $\iota_k(\theta)$ at $\theta^*$).* We verify by induction on $k \in \{0, \dots, K\}$ that whenever **(H2)(a'-red)** and **(H1-comp)** hold up to step $k$, each $c_m(\theta)$ ($m \in Z_{0, k}$) is continuous at $\theta^*_m$ with $c_m(\theta^*_m) = c^*_m$, and hence $\iota_k(\theta)$ is continuous at $\theta^*_{k+1}$ with $\iota_k(\theta^*_{k+1}) = \iota_k^*$. Indeed, at $k \in Z_0$, on $u_P \notin N_k$ and $\theta \in \bar B(\theta^*_k, r_k)$:
$$\widehat{x}_k(u_P; \theta) - \sum_{a \in S_{X,k}} c^*_{k,a} \widehat{x}_a(u_P; \theta) = \sum_{a \in S_{X,k}} \bigl(c_{k,a}(\theta) - c^*_{k,a}\bigr) \widehat{x}_a(u_P; \theta).$$
Taking $L^2(\mu_{P_{k-1}})$ inner products with $\widehat{x}_b(\cdot; \theta)$ ($b \in S_{X,k}$): let $G(\theta) := \bigl(E_{\mu_{P_{k-1}}}[\widehat{x}_a(\cdot; \theta) \widehat{x}_b(\cdot; \theta)]\bigr)_{a,b \in S_{X,k}}$. By **(H1-comp)** and Lemma 1.1, $G(\theta) \to C^*_k$ (invertible!) as $\theta \to \theta^*_k$, and $\|\widehat{x}_k(\cdot; \theta) - \sum_a c^*_{k,a} \widehat{x}_a(\cdot; \theta)\|_{L^2(\mu_{P_{k-1}})} \to \|R^*_k\|_{L^2} = \sqrt{q^*_k} = 0$. Therefore
$$\|c_k(\theta) - c^*_k\|_2 \le \|G(\theta)^{-1}\|_{\mathrm{op}} \|\widehat{X}(\cdot; \theta)\|_{L^2} \bigl\|\widehat{x}_k(\cdot; \theta) - \textstyle\sum_a c^*_{k,a} \widehat{x}_a(\cdot; \theta)\bigr\|_{L^2} \to 0 \quad (\theta \to \theta^*_k).$$
Hence $\iota_k(\theta)$ extends continuously at $\theta^*_k$.

*Step 1 (Resampling equivalence).* Since each executed input vector $x_k = \bigl(\varphi_k(u_i^{(k-1)}; \theta_{n, k}(G_{<k}))\bigr)_{i=1}^n$ is a deterministic Borel map of the prefix G-array $G_{<k} \in \mathbb{R}^{n \times (k-1)}$, the exact sequential orthogonal-conditioning representation (`GenX.resampleGen_law`) holds without change: for every $k \le K$, the law of $G_{\le k} = (g^1, \dots, g^k)$ under $(A_1, \dots, A_M)$ equals the law of `resGen`$(E_{\le k})$ under an i.i.d. $\mathcal{N}(0, 1)$ array $E_{\le k} \in \mathbb{R}^{n \times k}$. All probability bounds below are proved on the resampled space $(\mathbb{R}^{n \times k}, \gamma^{\otimes nk})$ and transfer verbatim to the executed program because every event in the theorem statement is a Borel function of $G_{\le K}$.

*Step 2 (Induction invariant at step $k \in \{0, 1, \dots, K\}$).* We prove the following five properties jointly by induction on $k$:
- **(I1) (Prefix events)** There exist Borel events $\Omega_{k, n} \subseteq \mathbb{R}^{n \times k}$ ($n \ge 1$) such that $\mathbb{P}(\Omega_{k, n}^c) = O(n^{-s})$ for every $s \in \mathbb{N}$.
- **(I2) (Exact zero-pivot reduction)** On $\Omega_{k, n}$:
  - for every $m \in Z_{0, k}$, $\|\theta_{n, m} - \theta^*_m\| \le r_m$, $x_m = \sum_{a \in S_{X,m}} c_{m, a}(\theta_{n, m}) x_a$ holds identically in $\mathbb{R}^n$, and $g^m = \sum_{a \in S_{X,m}} c_{m, a}(\theta_{n, m}) g^a$ holds identically in $\mathbb{R}^n$;
  - consequently, $u_i^{(k)} = \iota_k(\theta_{n, k}) u_{P_k, i}$ for every row $i \in [n]$ (where $u_{P_k, i}$ denotes the restriction of $u_i^{(k)}$ to $P_k$, and $\theta_{n, k}$ is evaluated at the prefix scalars up to G-var $k$, which is determined by $\theta_{n, k+1}$).
- **(I3) (Restricted AC on positive-pivot coordinates)** For every Borel set $B \subset \mathbb{R}^{|P_k|}$ with $\mu_{P_k}(B) = 0$ and every row $i \in [n]$, $\mathbb{P}(\Omega_{k, n} \cap \{u_{P_k, i} \in B\}) = 0$.
- **(I4) (Parameter-free Borel rate on $u_{P_k}$)** For every Borel polynomially bounded $g : \mathbb{R}^{|P_k|} \to \mathbb{R}$, every $\varepsilon > 0$, and every $s \in \mathbb{N}$,
  $$\mathbb{P}\left(\left|\frac{1}{n} \sum_{i=1}^n g(u_{P_k, i}) - E_{\mu_{P_k}}[g]\right| \ge \varepsilon\right) = O(n^{-s}).$$
- **(I5) (Scalar rate)** For every scalar $\theta_{n, \ell}$ computed before G-var $k + 1$ ($1 \le \ell \le l_{k+1}$), every $\varepsilon > 0$, and every $s \in \mathbb{N}$, $\mathbb{P}(|\theta_{n, \ell} - \theta^*_\ell| \ge \varepsilon) = O(n^{-s})$.

*Step 3 (Scalar propagation helper).* Suppose **(I1)–(I4)** hold at step $k$, and **(I5)** holds for scalars $\theta_{n, <\ell}$ computed so far at step $k$.
- If $\theta_{n, \ell} = \frac{1}{n} \sum_{i=1}^n \psi_\ell(u_i^{(k)}; \theta_{n, <\ell})$ is a moment: on $\Omega_{k, n}$, by **(I2)**, $\psi_\ell(u_i^{(k)}; \theta_{n, <\ell}) = \widehat{\psi}_\ell(u_{P_k, i}; \theta_{n, <\ell})$ for every $i \in [n]$. Since $\widehat{\psi}_\ell$ satisfies **(H1)** at $(\mu_{P_k}, \theta^*_{<\ell})$ by **(H1-comp)**, Lemma 1.2 (with $R_n = \text{univ}$, $\Omega_n = \Omega_{k, n}$, $v_i = u_{P_k, i}$) immediately yields $\mathbb{P}(|\theta_{n, \ell} - \theta^*_\ell| \ge \varepsilon) = O(n^{-s})$ for all $\varepsilon > 0$, $s \in \mathbb{N}$.
- If $\theta_{n, \ell} = \Phi_\ell(\theta_{n, <\ell})$ is a scalar map continuous at $\theta^*_{<\ell}$: given $\varepsilon > 0$, pick $\delta > 0$ such that $\|\theta - \theta^*_{<\ell}\| \le \delta \implies |\Phi_\ell(\theta) - \Phi_\ell(\theta^*_{<\ell})| < \varepsilon$. Then $\mathbb{P}(|\theta_{n, \ell} - \theta^*_\ell| \ge \varepsilon) \le \mathbb{P}(\|\theta_{n, <\ell} - \theta^*_{<\ell}\| > \delta) = O(n^{-s})$.

Applying this helper sequentially across the finitely many scalar instructions after G-var $k$ propagates **(I5)** from $l_k$ to $l_{k+1}$ as soon as **(I1)–(I4)** are proved at step $k$.

*Base case $k = 0$.* Set $\Omega_{0, n} := \mathbb{R}^{n \times 0}$ (full space), $P_0 = Z_{0, 0} = \emptyset$, $\mu_{P_0} = \delta_{\emptyset}$; **(I1)–(I4)** are trivial, and Step 3 establishes **(I5)** for $\theta_{n, 1}$.

*Inductive step $(k-1) \to k$ ($1 \le k \le K$).* Assume **(I1)–(I5)** hold at $k - 1$ (so **(I5)** holds for $\theta_{n, k} \in \mathbb{R}^{l_k}$). We split on $q^*_k = 0$ vs $q^*_k > 0$.

---

**Case 1: Zero-innovation step ($q^*_k = 0$).**
Here $k \in Z_{0, k}$ and $P_k = P_{k-1}$. Let $r_k > 0$, $N_k \subset \mathbb{R}^{|P_{k-1}|}$ ($\mu_{P_{k-1}}(N_k) = 0$), and $c_k : \bar B(\theta^*_k, r_k) \to \mathbb{R}^{|S_{X,k}|}$ be given by **(H2)(a'-red)**. Define the prefix event (pulled back to $\mathbb{R}^{n \times k}$ via dropping column $k$)
$$\Omega_{k, n} := \bigl\{E \in \mathbb{R}^{n \times k} : E_{<k} \in \Omega_{k-1, n},\; \|\theta_{n, k} - \theta^*_k\| \le r_k,\; \forall i \in [n],\; u_{P_{k-1}, i} \notin N_k\bigr\}.$$
- **(I1)**: $\mathbb{P}(\Omega_{k, n}^c) \le \mathbb{P}(\Omega_{k-1, n}^c) + \mathbb{P}(\|\theta_{n, k} - \theta^*_k\| > r_k) + \sum_{i=1}^n \mathbb{P}(\Omega_{k-1, n} \cap \{u_{P_{k-1}, i} \in N_k\}) = O(n^{-s}) + O(n^{-s}) + 0 = O(n^{-s})$ by **(I1)**, **(I5)**, and **(I3)** at $k - 1$.
- **(I2)**: On $\Omega_{k, n}$, by **(I2)** at $k - 1$ we have $u_i^{(k-1)} = \iota_{k-1}(\theta_{n, k}) u_{P_{k-1}, i}$ for every $i$, and since $u_{P_{k-1}, i} \notin N_k$ and $\|\theta_{n, k} - \theta^*_k\| \le r_k$, **(H2)(a'-red)** gives
  $$x_{k, i} = \widehat{x}_k(u_{P_{k-1}, i}; \theta_{n, k}) = \sum_{a \in S_{X,k}} c_{k, a}(\theta_{n, k}) \widehat{x}_a(u_{P_{k-1}, i}; \theta_{n, k}) = \sum_{a \in S_{X,k}} c_{k, a}(\theta_{n, k}) x_{a, i} \quad (\forall i \in [n]).$$
  Thus $x_k = \sum_{a \in S_{X,k}} c_{k, a}(\theta_{n, k}) x_a$ identically in $\mathbb{R}^n$. By `resGen_zero_innovation` (exact linearity of $A_{m_k}^{\tau_k}$), $g^k = \sum_{a \in S_{X,k}} c_{k, a}(\theta_{n, k}) g^a$ identically in $\mathbb{R}^n$ on $\Omega_{k, n}$, extending $u_i^{(k)} = \iota_k(\theta_{n, k}) u_{P_k, i}$ to step $k$.
- **(I3)–(I4)**: Since $P_k = P_{k-1}$, $u_{P_k} = u_{P_{k-1}}$, and $\Omega_{k, n} \subseteq \Omega_{k-1, n} \times \mathbb{R}^n$, both **(I3)** (by monotonicity `RestrictedAC.mono`) and **(I4)** are inherited unchanged from $k - 1$.
- **(I5)**: Propagates to $\theta_{n, k+1}$ by Step 3.

---

**Case 2: Positive-innovation step ($q^*_k > 0$).**
Here $P_k = P_{k-1} \cup \{k\}$ and $Z_{0, k} = Z_{0, k-1}$. Let $X_n := [x_a : a \in S_{X,k}] \in \mathbb{R}^{n \times |S_{X,k}|}$, $Y_n := [g^a : a \in S_{X,k}]$, $U_n := [x_t : t \in S_{U,k}] \in \mathbb{R}^{n \times |S_{U,k}|}$, and $V_n := [g^t : t \in S_{U,k}]$.

*2a. Seed statistics and structural event.*
Set $H := \max\bigl(1, \|(C^*_k)^{-1}\|_{\mathrm{op}}, \|(D^*_k)^{-1}\|_{\mathrm{op}}\bigr) < \infty$ (with $H = \max(1, \|(C^*_k)^{-1}\|_{\mathrm{op}})$ if $S_{U,k} = \emptyset$). Look at the empirical seed blocks:
$$\widehat{C}_n := \frac{1}{n} X_n^\top X_n, \quad \widehat{b}_n := \frac{1}{n} X_n^\top x_k, \quad \widehat{q}_{x,n} := \frac{1}{n}\|x_k\|_2^2, \quad \widehat{D}_n := \frac{1}{n} U_n^\top U_n, \quad \widehat{v}_{x,n} := \frac{1}{n} V_n^\top x_k, \quad \widehat{v}_{X,n} := \frac{1}{n} V_n^\top X_n,$$
and the fourth-moment statistic $M_{4, n} := \frac{1}{n} \sum_{i=1}^n \bigl(\sum_{t \in S_{U,k}} x_{t, i}^2\bigr)^2$. On $\Omega_{k-1, n}$, by **(I2)** at $k - 1$, each $x_{a, i} = \widehat{x}_a(u_{P_{k-1}, i}; \theta_{n, k})$ and $g^t_i = (\iota_{k-1}(\theta_{n, k}) u_{P_{k-1}, i})_t$. Since $\iota_{k-1}(\theta)$ is continuous at $\theta^*_k$, every coordinate $(\iota_{k-1}(\theta) u_P)_t$ satisfies **(H1)** at $(\mu_{P_{k-1}}, \theta^*_k)$. By **(H1-comp)** and Lemma 1.1 (algebra closure), every seed integrand ($x_a x_b$, $x_a x_k$, $x_k^2$, $x_t x_{t'}$, $u_t x_k$, $u_t x_a$, and $(\sum_{t \in S_{U,k}} x_t^2)^2$) satisfies **(H1-comp)** at $(\mu_{P_{k-1}}, \theta^*_k)$. Hence by Lemma 1.2, every seed statistic concentrates around its population limit at rate $O(n^{-s})$ for every $\delta > 0$ and every $s \in \mathbb{N}$.

By local continuity of matrix inversion and algebraic operations around $(C^*_k, D^*_k)$, choose $\delta_{\mathrm{str}} > 0$ so small that whenever all seed statistics are within $\delta_{\mathrm{str}}$ of their population values:
- $\lambda_{\min}(\widehat{C}_n) \ge \frac{1}{2H}$ and $\lambda_{\min}(\widehat{D}_n) \ge \frac{1}{2H}$ (so $\widehat{C}_n, \widehat{D}_n$ are invertible);
- $\hat c_n := \widehat{C}_n^{-1} \widehat{b}_n$, $\hat d_n := \widehat{D}_n^{-1}(\widehat{v}_{x,n} - \widehat{v}_{X,n} \hat c_n)$, and $s_n^2 := \widehat{q}_{x,n} - \widehat{b}_n^\top \hat c_n$ satisfy $\|\hat c_n - c^*_k\| \le 1$, $\|\hat d_n - d^*_k\| \le 1$, and $s_n^2 \in [q^*_k / 2, 2 q^*_k]$.

Let $M_4^* := E_{\mu_{k-1}}\bigl[(\sum_{t \in S_{U,k}} (x_t^*)^2)^2\bigr] + 1$, $J_0 := 2 H \sqrt{M_4^*}$, and $N_{\mathrm{str}} := \max(1, \lceil 4 J_0^2 \rceil)$. Let $r_{\mathrm{loc}} > 0$ be a common radius on which all $\widehat{x}_j$ ($j \le k$) and $\iota_{k-1}$ obey their local uniform polynomial bounds. Define the **structural prefix event** $S_{\mathrm{str}, n} \subseteq \mathbb{R}^{n \times (k-1)}$ by:
$$S_{\mathrm{str}, n} := \Omega_{k-1, n} \cap \{\|\theta_{n, k} - \theta^*_k\| \le r_{\mathrm{loc}}\} \cap \{\text{all seeds within } \delta_{\mathrm{str}}\} \cap \{M_{4, n} \le M_4^*\} \cap \{n \ge N_{\mathrm{str}}\}.$$
Then $\mathbb{P}(S_{\mathrm{str}, n}^c) = O(n^{-s})$ for every $s \in \mathbb{N}$ (the $\{n \ge N_{\mathrm{str}}\}$ indicator fails only for $n < N_{\mathrm{str}}$, absorbed into the constant $C(s)$!). On $S_{\mathrm{str}, n}$:
1. By **(I2)** at $k - 1$, every earlier dropped input $x_m$ ($m \in Z_{0, k-1}$) already lies in $\mathrm{span}\{x_j : j \in S_{X, m}\}$, and $\widehat{C}_n, \widehat{D}_n$ are invertible, so the finite-width Gram–Schmidt retained bases of $A_{m_k}^{\tau_k}$ and $(A_{m_k}^{\tau_k})^\top$ coincide **identically** with $S_{X,k}$ and $S_{U,k}$.
2. For every $i \in [n]$, the leverage $(P_{U_n})_{ii} = \frac{1}{n} U_{n, i}^\top \widehat{D}_n^{-1} U_{n, i}$ satisfies
   $$(P_{U_n})_{ii} \le \frac{2H}{n}\|U_{n,i}\|_2^2 \le \frac{2H}{n} \sqrt{n \sum_{j=1}^n \|U_{n,j}\|_2^4} = \frac{2H \sqrt{M_{4,n}}}{\sqrt{n}} \le \frac{J_0}{\sqrt{n}} \le \frac{1}{2}.$$
3. Consequently, in `resGen`, conditionally on $E_{<k} \in S_{\mathrm{str}, n}$, the $k$-th column is
   $$g^k = a_n + s_n (I - P_{U_n}) E_{:, k}, \qquad a_{n, i} := \sum_{a \in S_{X,k}} \hat c_{n, a} g^a_i + \sum_{t \in S_{U,k}} \hat d_{n, t} x_{t, i},$$
   with $E_{:, k} \sim \mathcal{N}(0, I_n)$ independent of $E_{<k}$. In particular, each coordinate $g^k_i$ given $E_{<k}$ has conditional law $\mathcal{N}(a_{n,i}, \sigma_{n,i}^2)$ with $\sigma_{n,i}^2 := s_n^2 (1 - (P_{U_n})_{ii}) \in [q^*_k / 4, 2 q^*_k]$.

*2b. Propagating (I1)–(I3) to $k$.*
Set $\Omega_{k, n} := \{E \in \mathbb{R}^{n \times k} : E_{<k} \in S_{\mathrm{str}, n}\}$.
- **(I1)**: $\mathbb{P}(\Omega_{k, n}^c) = \mathbb{P}(S_{\mathrm{str}, n}^c) = O(n^{-s})$ for every $s$.
- **(I2)**: Since $Z_{0, k} = Z_{0, k-1}$ and $k \in P_k$, **(I2)** holds on $\Omega_{k, n}$ directly from **(I2)** on $\Omega_{k-1, n} \supseteq S_{\mathrm{str}, n}$ (with $(\iota_k(\theta) u_{P_k})_k = u_k$).
- **(I3) (Restricted AC on $u_{P_k}$)**: Let $B \subset \mathbb{R}^{|P_{k-1}| + 1}$ be Borel with $\mu_{P_k}(B) = 0$. Since $\mu_{P_k}$ is the law of $(U_P, a^*_k(\iota_{k-1}^* U_P) + \sqrt{q^*_k} N)$ with $q^*_k > 0$, for every $u_P$ the kernel $\mathcal{N}(a^*_k(\iota_{k-1}^* u_P), q^*_k)$ is mutually absolutely continuous with Lebesgue measure $\lambda$. By Tonelli's theorem, the Borel set $N_B := \{u_P \in \mathbb{R}^{|P_{k-1}|} : \lambda(B_{u_P}) > 0\}$ (where $B_{u_P} = \{y : (u_P, y) \in B\}$) satisfies $\mu_{P_{k-1}}(N_B) = 0$. By **(I3)** at $k - 1$, $\mathbb{P}(S_{\mathrm{str}, n} \cap \{u_{P_{k-1}, i} \in N_B\}) = 0$. On $S_{\mathrm{str}, n} \cap \{u_{P_{k-1}, i} \notin N_B\}$, conditionally on $E_{<k}$, $g^k_i \sim \mathcal{N}(a_{n,i}, \sigma_{n,i}^2)$ with $\sigma_{n,i}^2 \ge q^*_k / 4 > 0$, hence $\mathbb{P}(g^k_i \in B_{u_{P_{k-1}, i}} \mid E_{<k}) = 0$ because $\lambda(B_{u_{P_{k-1}, i}}) = 0$. Integrating over $E_{<k} \in S_{\mathrm{str}, n} \setminus \{u_{P_{k-1}, i} \in N_B\}$ yields $\mathbb{P}(\Omega_{k, n} \cap \{(u_{P_{k-1}, i}, g^k_i) \in B\}) = 0$.

*2c. Propagating (I4) to $k$.*
Fix a parameter-free Borel polynomially bounded test $f : \mathbb{R}^{|P_{k-1}|} \times \mathbb{R} \to \mathbb{R}$ with $|f(u_P, y)| \le A_f (1 + \|u_P\| + |y|)^p$, and fix $\varepsilon > 0$, $s \in \mathbb{N}$. Set $\eta := \varepsilon / 3$ and
$$F_*(u_P) := K_f\bigl(u_P;\; a^*_k(\iota_{k-1}^* u_P),\; \sqrt{q^*_k}\bigr).$$
Then $F_*$ is parameter-free, Borel, polynomially bounded (since $a^*_k \circ \iota_{k-1}^*$ is polynomially bounded), and $E_{\mu_{P_{k-1}}}[F_*] = E_{\mu_{P_k}}[f]$ by Fubini.

We construct a test-specific good prefix event $S_{f, n} \subseteq S_{\mathrm{str}, n}$ with $\mathbb{P}(S_{f, n}^c) = O(n^{-s})$ on which:
1. *(Conditional moment envelope)* $\frac{1}{n} \sum_{i=1}^n E\bigl[|f(u_{P_{k-1}, i}, g^k_i)|^{2s} \mid E_{<k}\bigr] \le \bar H$, and
2. *(Smoothing approximation error)* $\frac{1}{n} \sum_{i=1}^n \bigl|K_f(u_{P_{k-1}, i}; a_{n,i}, \sigma_{n,i}) - F_*(u_{P_{k-1}, i})\bigr| \le \eta$.

Let us verify both bounds explicitly!
- *For (1)*: On $S_{\mathrm{str}, n}$, $\sigma_{n,i} \le \sigma_{\max} := \sqrt{2 q^*_k}$, $\|\hat c_n\| \le \|c^*_k\| + 1$, $\|\hat d_n\| \le \|d^*_k\| + 1$, and $\|\theta_{n, k} - \theta^*_k\| \le r_{\mathrm{loc}}$, so by the local uniform polynomial bounds of $\iota_{k-1}$ and $\widehat{x}_t$, there exist deterministic $C_a \ge 1, p_a \in \mathbb{N}$ such that $|a_{n,i}| \le C_a (1 + \|u_{P_{k-1}, i}\|)^{p_a}$ for all $i \in [n]$. Hence
  $$E\bigl[|f(u_{P_{k-1}, i}, a_{n,i} + \sigma_{n,i} Z)|^{2s} \mid E_{<k}\bigr] \le C_{1} (1 + \|u_{P_{k-1}, i}\|)^{2 s p p_a} =: H_0(u_{P_{k-1}, i}).$$
  Set $\bar H := E_{\mu_{P_{k-1}}}[H_0] + 1$. By **(I4)** at $k - 1$, $\mathbb{P}(\frac{1}{n}\sum_i H_0(u_{P_{k-1}, i}) > \bar H) = O(n^{-s})$.
- *For (2)*: On $S_{\mathrm{str}, n}$, $\sigma_{\min} := \sqrt{q^*_k}/2 \le \sigma_{n,i}, \sqrt{q^*_k} \le \sigma_{\max} = \sqrt{2 q^*_k}$. By Lemma 1.4, with $C_K := C_{A_f, p, \sigma_{\min}, \sigma_{\max}}$ and $W(u_P) := (1 + \|u_P\|)^p + |a^*_k(\iota_{k-1}^* u_P)|^p + 1$,
  $$\bigl|K_f(u_{P_{k-1}, i}; a_{n,i}, \sigma_{n,i}) - F_*(u_{P_{k-1}, i})\bigr| \le C_K \bigl(\Delta_{n, i} + \tau_{n, i}\bigr) \bigl(W(u_{P_{k-1}, i}) + \Delta_{n, i}^p\bigr),$$
  where $\Delta_{n,i} := |a_{n,i} - a^*_k(\iota_{k-1}^* u_{P_{k-1}, i})|$ and $\tau_{n,i} := |\sigma_{n,i} - \sqrt{q^*_k}|$.
  Now decompose $\Delta_{n,i}$ on $S_{\mathrm{str}, n} \cap \{\|\theta_{n, k} - \theta^*_k\| \le r\} \cap \{\forall i, u_{P_{k-1}, i} \notin N_{\mathrm{step}}\}$ (where $N_{\mathrm{step}} := \bigcup_{t \in S_{U,k}} N_{\widehat{x}_t}$ is $\mu_{P_{k-1}}$-null):
  $$a_{n, i} - a^*_k(\iota_{k-1}^* u_{P_{k-1}, i}) = \sum_{a \in S_{X,k}} (\hat c_{n,a} - c^*_{k,a}) (\iota_{k-1}(\theta_{n,k}) u_{P_{k-1}, i})_a + \sum_{a \in S_{X,k}} c^*_{k,a} \bigl((\iota_{k-1}(\theta_{n,k}) - \iota_{k-1}^*) u_{P_{k-1}, i}\bigr)_a$$
  $$\qquad + \sum_{t \in S_{U,k}} (\hat d_{n,t} - d^*_{k,t}) \widehat{x}_t(u_{P_{k-1}, i}; \theta_{n,k}) + \sum_{t \in S_{U,k}} d^*_{k,t} \bigl(\widehat{x}_t(u_{P_{k-1}, i}; \theta_{n,k}) - \widehat{x}_t(u_{P_{k-1}, i}; \theta^*_k)\bigr).$$
  Let $\delta' \in (0, 1]$ be a seed tolerance to be chosen small, and let $\rho(r) := \sup_{\|\theta - \theta^*_k\| \le r} \|\iota_{k-1}(\theta) - \iota_{k-1}^*\|_{\mathrm{op}} \to 0$ as $r \downarrow 0$. When $\|\hat c_n - c^*_k\| \le \delta'$, $\|\hat d_n - d^*_k\| \le \delta'$, $|s_n^2 - q^*_k| \le \delta'$, and $\|\theta_{n,k} - \theta^*_k\| \le r \le r_{\mathrm{loc}}$:
  - $\Delta_{n, i} \le C_2 (\delta' + \rho(r)) \Psi_0(u_{P_{k-1}, i}) + C_2 \bar D_r(u_{P_{k-1}, i})$, where $\Psi_0(u_P) := (1 + \|u_P\|)^{p_a}$ and $\bar D_r(u_P) := \sum_{t \in S_{U,k}} D_{\widehat{x}_t, r}(u_P)$ is Borel, uniformly polynomially bounded, and satisfies $E_{\mu_{P_{k-1}}}[\bar D_r^m] \to 0$ for every $m \ge 1$ by Lemma 1.1(1);
  - $\tau_{n, i} = |\sqrt{s_n^2 (1 - (P_{U_n})_{ii})} - \sqrt{q^*_k}| \le \frac{|s_n^2 - q^*_k| + s_n^2 (P_{U_n})_{ii}}{\sqrt{q^*_k}} \le C_3 (\delta' + n^{-1/2})$ uniformly in $i \in [n]$!
  Substituting into $(\Delta_{n, i} + \tau_{n, i})(W(u_{P_{k-1}, i}) + \Delta_{n, i}^p)$ and using $(x + y)^m \le 2^m(x^m + y^m)$, we obtain a deterministic constant $C_4$ (independent of $\delta', r, n$) such that for every $i \in [n]$:
  $$\bigl|K_f(u_{P_{k-1}, i}; a_{n,i}, \sigma_{n,i}) - F_*(u_{P_{k-1}, i})\bigr| \le C_4 (\delta' + \rho(r) + n^{-1/2}) G_0(u_{P_{k-1}, i}) + C_4 G_r(u_{P_{k-1}, i}),$$
  where $G_0(u_P) := (1 + \Psi_0(u_P)^{p+1})(1 + W(u_P))$ and $G_r(u_P) := \bar D_r(u_P) W(u_P) + \bar D_r(u_P)^{p+1} + \bar D_r(u_P)^p$ are **fixed parameter-free Borel polynomially bounded functions of $u_P$**, with $\lim_{r \downarrow 0} E_{\mu_{P_{k-1}}}[G_r] = 0$ by Lemma 1.1(1) and Cauchy–Schwarz!
  Now choose:
  - $r \in (0, r_{\mathrm{loc}}]$ so small that $C_4 E_{\mu_{P_{k-1}}}[G_r] < \eta / 4$ AND $C_4 \rho(r) (E_{\mu_{P_{k-1}}}[G_0] + 1) < \eta / 8$;
  - $\delta' \in (0, 1]$ and $N_f \ge N_{\mathrm{str}}$ so that $C_4 (\delta' + N_f^{-1/2}) (E_{\mu_{P_{k-1}}}[G_0] + 1) < \eta / 8$;
  - seed tolerance $\delta_f \in (0, \delta_{\mathrm{str}}]$ ensuring $\|\hat c_n - c^*_k\|, \|\hat d_n - d^*_k\|, |s_n^2 - q^*_k| \le \delta'$.
  Define $S_{f, n}$ to be the intersection of $S_{\mathrm{str}, n}$, $\{n \ge N_f\}$, $\{\|\theta_{n, k} - \theta^*_k\| \le r\}$, $\{\forall i, u_{P_{k-1}, i} \notin N_{\mathrm{step}}\}$, $\{\text{all seeds within } \delta_f\}$, $\{\frac{1}{n}\sum_i H_0(u_{P_{k-1}, i}) \le \bar H\}$, $\{\frac{1}{n}\sum_i G_0(u_{P_{k-1}, i}) \le E_{\mu_{P_{k-1}}}[G_0] + 1\}$, and $\{C_4 \frac{1}{n}\sum_i G_r(u_{P_{k-1}, i}) \le \eta / 2\}$.
  By **(I1)**, **(I3)**, **(I4)**, **(I5)** at $k - 1$ and Lemma 1.2 for the seeds, $\mathbb{P}(S_{f, n}^c) = O(n^{-s})$, and on $S_{f, n}$ both (1) and (2) hold (since $\frac{\eta}{8} + \frac{\eta}{8} + \frac{\eta}{2} < \eta$).

Now split the deviation event $\mathrm{Dev}_n := \bigl\{\bigl|\frac{1}{n}\sum_{i=1}^n f(u_{P_k, i}) - E_{\mu_{P_k}}[f]\bigr| \ge \varepsilon\bigr\}$ via the triangle inequality (since $\varepsilon = 3\eta$):
$$\mathrm{Dev}_n \subseteq \{E_{<k} \notin S_{f, n}\} \;\cup\; \Bigl\{E_{<k} \in S_{f, n},\; \Bigl|\frac{1}{n}\sum_{i=1}^n \bigl(f(u_{P_k, i}) - K_f(u_{P_{k-1}, i}; a_{n,i}, \sigma_{n,i})\bigr)\Bigr| \ge \eta\Bigr\} \;\cup\; \Bigl\{\Bigl|\frac{1}{n}\sum_{i=1}^n F_*(u_{P_{k-1}, i}) - E_{\mu_{P_{k-1}}}[F_*]\Bigr| \ge \eta\Bigr\}.$$
- First term: $\mathbb{P}(S_{f, n}^c) = O(n^{-s})$.
- Second term: conditionally on $E_{<k} \in S_{f, n}$, $g^k = a_n + s_n (I - P_{U_n}) E_{:, k}$ has rank-$|S_{U,k}|$ projection $P_{U_n}$ with $\max_i (P_{U_n})_{ii} \le \min(1/2, J_0/\sqrt{n})$ and conditional $2s$-th moment average $\le \bar H$. By **G1's measurable Gaussian row concentration** (P76 Lemma 4.1 / `cond_fluct_le`), the conditional probability is $\le \mathcal{G}(s, \bar H, \eta, |S_{U,k}|, J_0) n^{-s}$; integrating over $S_{f, n}$ gives $O(n^{-s})$.
- Third term: $O(n^{-s})$ by **(I4)** at $k - 1$ applied to $F_*$.

Hence **(I4)** holds at step $k$, and Step 3 propagates **(I5)** to $\theta_{n, k+1}$.

*Step 4 (Terminal test).* At $k = K$, **(I1)–(I5)** hold. For any test $f : \mathbb{R}^K \times \mathbb{R}^L \to \mathbb{R}$ satisfying **(H1-comp)**, on $\Omega_{K, n}$ we have $f(u_i; \theta_n) = \widehat{f}(u_{P_K, i}; \theta_n)$ for all $i \in [n]$, so Lemma 1.2 gives $\mathbb{P}\bigl(\bigl|\frac{1}{n}\sum_i f(u_i; \theta_n) - E_{\mu_K}[f(\cdot; \theta^*)]\bigr| \ge \varepsilon\bigr) = O(n^{-s})$ for every $\varepsilon > 0$ and $s \in \mathbb{N}$. Taking $s = 2$ and applying Borel–Cantelli along $\varepsilon = 1/m$ ($m \in \mathbb{N}_{>0}$) gives almost sure convergence under every coupling of widths. $\square$

---

#### Theorem 1.3 (Event-Restricted Master Theorem under **(H1) + (H2)(b)** and Prefix `assm:asRankStab`) — **proved**

Let $\mathcal{P}$ be a square NETSOR⊤⁺ program with arbitrary transposes, jointly Borel nonlinearities $\varphi_k$ and moment integrands $\psi_\ell$, and Borel scalar maps $\Phi_\ell$ continuous at $\theta^*_{<\ell}$. Assume every $\varphi_k$ and $\psi_\ell$ satisfies **(H2)(b)** (oscillation envelope in zero-pivot coordinates and $\theta$ only; purely Borel in positive-pivot coordinates). Define the **prefix rank-stability event**
$$R_n := \bigcap_{m \in Z_0} \bigl\{x_m \in \mathrm{span}\{x_a : a \in S_{X, m}\}\bigr\}.$$
Then for every jointly Borel test $f : \mathbb{R}^K \times \mathbb{R}^L \to \mathbb{R}$ satisfying **(H2)(b)**, every $\varepsilon > 0$, and every $s \in \mathbb{N}$, there exists $C = C(\mathcal{P}, f, \varepsilon, s) < \infty$ such that for all $n \ge 1$:
$$\mathbb{P}\left(R_n \cap \left\{\left|\frac{1}{n} \sum_{i=1}^n f(u_i; \theta_n) - E_{\mu_K}\bigl[f(\cdot; \theta^*)\bigr]\right| \ge \varepsilon\right\}\right) \le C n^{-s}.$$
In particular:
1. *(Quantitative prefix rank stability)* If $\mathbb{P}(R_n^c) = O(n^{-s})$ for every $s$, then $\mathbb{P}\bigl(|\frac{1}{n}\sum_i f(u_i; \theta_n) - E_{\mu_K}[f(\cdot; \theta^*)]| \ge \varepsilon\bigr) = O(n^{-s})$ for every $s$, hence a.s. under every coupling.
2. *(Qualitative prefix `assm:asRankStab` — proving and sharpening P70 §7 (18))* Under any coupling of widths on which $\mathbf{1}_{R_n^c} \to 0$ almost surely (resp. $\mathbb{P}(R_n^c) \to 0$), we have $\frac{1}{n}\sum_i f(u_i; \theta_n) \to E_{\mu_K}[f(\cdot; \theta^*)]$ almost surely (resp. in probability) — with **no continuity required in any positive-pivot coordinate**.

**Proof.** Define $R_{k, n} := \bigcap_{m \in Z_{0, k}} \{x_m \in \mathrm{span}\{x_a : a \in S_{X, m}\}\}$ (Borel in $G_{<k}$; note $R_{k, n} \subseteq R_{k-1, n}$ and $R_{K, n} = R_n$). We run the exact induction of Theorem 1.1B, replacing **(I1)–(I5)** by their $R_{k, n}$-restricted counterparts:
- **(I1')** $\Omega_{k, n} \subseteq R_{k, n}$ is Borel with $\mathbb{P}(R_{k, n} \setminus \Omega_{k, n}) = O(n^{-s})$ for all $s$;
- **(I2')** There exists a Borel random matrix $\widehat{A}_k \in \mathbb{R}^{|Z_{0, k}| \times |P_k|}$ (measurable w.r.t. $G_{<k}$) such that on $\Omega_{k, n}$, $u_{Z, i}^{(k)} = \widehat{A}_k u_{P_k, i}$ for all $i \in [n]$ and $x_m \in \mathrm{span}\{x_a : a \in S_{X,m}\}$ for all $m \in Z_{0,k}$;
- **(I3')** `RestrictedAC` on $\Omega_{k, n}$ for $u_{P_k}$ w.r.t. $\mu_{P_k}$;
- **(I4')** $\mathbb{P}\bigl(R_{k, n} \cap \{|\frac{1}{n}\sum_i g(u_{P_k, i}) - E_{\mu_{P_k}} g| \ge \varepsilon\}\bigr) = O(n^{-s})$ for every parameter-free Borel polynomially bounded $g$;
- **(I5')** $\mathbb{P}(R_{k, n} \cap \{\|\theta_{n, k+1} - \theta^*_{k+1}\| \ge \varepsilon\}) = O(n^{-s})$ and $\mathbb{P}(R_{k, n} \cap \{\|\widehat{A}_k - A^*_k\|_{\mathrm{op}} \ge \varepsilon\}) = O(n^{-s})$.

By Lemma 1.3(1), for any observable $F(u_P, u_Z; \theta)$ satisfying **(H2)(b)**, on $\Omega_{k, n} \cap \{\|\widehat{A}_k - A^*_k\|_{\mathrm{op}} \le \delta\} \cap \{\|\theta_{n, k+1} - \theta^*_{k+1}\| \le \delta\} \cap \{\forall i, u_{P_k, i} \notin N_F\}$ we have $|F(u_i; \theta_n) - F(\iota_k^* u_{P_k, i}; \theta^*)| \le \widetilde{D}_\delta(u_{P_k, i})$, so Lemma 1.2 (treating $(\widehat{A}_k, \theta_{n, k+1})$ as the augmented parameter vector $\Theta_n$!) transfers rates to every **(H2)(b)** observable on $R_{k, n}$!

Check the inductive step $(k-1) \to k$:
- *If $q^*_k = 0$*: Here $R_{k, n} = R_{k-1, n} \cap \{x_k \in \mathrm{span}(X_n)\}$. Define $\Omega_{k, n} := \Omega_{k-1, n} \cap R_{k, n} \cap \{\lambda_{\min}(\widehat{C}_n) \ge \lambda_{\min}(C^*_k) / 2\}$. Then $R_{k, n} \setminus \Omega_{k, n} \subseteq (R_{k-1, n} \setminus \Omega_{k-1, n}) \cup (R_{k-1, n} \cap \{\lambda_{\min}(\widehat{C}_n) < \lambda_{\min}(C^*_k)/2\})$, whose probability is $O(n^{-s})$ by **(I1')** and Lemma 1.2 on $\widehat{C}_n$. On $\Omega_{k, n}$, $x_k = X_n \hat c_{n, k}$ holds identically with $\hat c_{n, k} := \widehat{C}_n^{-1} \widehat{b}_n$, so `resGen_zero_innovation` gives $g^k = Y_n \hat c_{n, k}$ identically. Substituting $u_{Z, i}^{(k-1)} = \widehat{A}_{k-1} u_{P_{k-1}, i}$ extends $\widehat{A}_{k-1}$ to $\widehat{A}_k$, with $\mathbb{P}(R_{k, n} \cap \{\|\widehat{A}_k - A^*_k\|_{\mathrm{op}} \ge \varepsilon\}) = O(n^{-s})$ since $\hat c_{n, k} \to c^*_k$ on $R_{k-1, n}$ at rate $O(n^{-s})$. **(I3')** holds by `RestrictedAC.mono` since $\Omega_{k, n} \subseteq \Omega_{k-1, n}$ (and $R_{k, n}$ depends only on $G_{<k}$, not $E_{:, k}$). **(I4')** is unchanged since $P_k = P_{k-1}$ and $R_{k, n} \subseteq R_{k-1, n}$.
- *If $q^*_k > 0$*: Here $R_{k, n} = R_{k-1, n}$. Every step of Case 2 of Theorem 1.1B carries over identically on $R_{k, n}$: $S_{\mathrm{str}, n} \subseteq \Omega_{k-1, n} \subseteq R_{k, n}$ satisfies $\mathbb{P}(R_{k, n} \setminus S_{\mathrm{str}, n}) = O(n^{-s})$, $S_{f, n} \subseteq S_{\mathrm{str}, n}$ satisfies $\mathbb{P}(R_{k, n} \setminus S_{f, n}) = O(n^{-s})$, and `cond_fluct_le` only integrates over $S_{f, n}$ (never touching $R_{k, n}^c$), giving $\mathbb{P}(S_{f, n} \cap \{|\text{fluct}| \ge \eta\}) = O(n^{-s})$.

Finally, at $k = K$, Lemma 1.2 with Lemma 1.3(1) gives $\mathbb{P}(R_n \cap \{\mathrm{Dev}_n(f) \ge \varepsilon\}) = O(n^{-s})$. For Corollary (2), under any coupling with $\mathbf{1}_{R_n^c} \to 0$ a.s., $R_n^c$ occurs only finitely often a.s., and $\sum_{n=1}^\infty \mathbb{P}(R_n \cap \{\mathrm{Dev}_n(f) \ge 1/m\}) < \infty$ (taking $s = 2$) implies $R_n \cap \{\mathrm{Dev}_n(f) \ge 1/m\}$ occurs only finitely often a.s. by Borel–Cantelli. $\square$

---

#### Theorem 1.2 (Hybrid Theorem: Inexact Zero-Pivots on Non-Reused Matrices) — **proved**

Let $\mathcal{P}$ be a square NETSOR⊤⁺ program with arbitrary transposes. Partition the zero-pivot steps $Z_0 = Z_{\mathrm{ex}} \sqcup Z_{\mathrm{dead}}$ such that:
1. Every $k \in Z_{\mathrm{ex}}$ satisfies **(H2)(a'-red)** (with $c_k(\theta) \equiv c^*_k$ constant if we want to keep $g^k$ purely Borel);
2. Every $k \in Z_{\mathrm{dead}}$ uses a matrix $A_{m_k}$ that has **no later G-var instruction $j > k$** (in either orientation $A_{m_k}$ or $A_{m_k}^\top$) and no earlier instruction in $Z_{\mathrm{dead}}$;
3. Every G-var input $\varphi_j$, moment integrand $\psi_\ell$, and test $f$ satisfies the **joint $(u_{Z_{\mathrm{dead}}}, \theta)$-oscillation envelope** (composed with $\iota_{\mathrm{ex}}(\theta)$ on $Z_{\mathrm{ex}}$; no continuity in positive-pivot coordinates $P$ or constant-$c^*$ exact zero-pivot coordinates!).

Then for every $\varepsilon > 0$ and every $s \in \mathbb{N}$, $\mathbb{P}\bigl(|\frac{1}{n}\sum_i f(u_i; \theta_n) - E_{\mu_K}[f(\cdot; \theta^*)]| \ge \varepsilon\bigr) = O(n^{-s})$.

**Proof.** We carry the invariant of Theorem 1.1B for the exact coordinates $E_k := P_k \cup Z_{\mathrm{ex}, k}$, plus the additional inductive property for every $m \in Z_{\mathrm{dead}, k}$:
- **(I6) (Empirical $L^{2q}$ vanishing of dead zero-pivot residuals)** For every $q \in \mathbb{N}_{>0}$, $\varepsilon > 0$, and $s \in \mathbb{N}$,
  $$\mathbb{P}\left(\frac{1}{n} \sum_{i=1}^n \bigl|g^m_i - \widehat{g}^m_i\bigr|^{2q} \ge \varepsilon\right) = O(n^{-s}),$$
  where $\widehat{g}^m := \sum_{a \in S_{X,m}} c^*_{m, a} g^a$ is the deterministic linear surrogate.

*Proof of transfer from **(I6)** + $(u_{Z_{\mathrm{dead}}}, \theta)$-oscillation envelope to empirical averages:* Given any $F(u_E, u_{\mathrm{dead}}; \theta)$ with oscillation envelope $\omega_r(u_E)$ and polynomial bound $|F| \le C(1 + \|u_E\| + \|u_{\mathrm{dead}}\|)^{p_0}$, split rows into $G_r = \{i : \|u_{\mathrm{dead}, i} - \widehat{u}_{\mathrm{dead}, i}\| \le r\}$ and $B_r = [n] \setminus G_r$. On $\{\|\theta_n - \theta^*\| \le r\}$:
- On $G_r$: $|F(u_i; \theta_n) - F(u_{E,i}, \widehat{u}_{\mathrm{dead}, i}; \theta^*)| \le \omega_r(u_{E, i})$.
- On $B_r$: $|F(u_i; \theta_n) - F(u_{E,i}, \widehat{u}_{\mathrm{dead}, i}; \theta^*)| \le C'\bigl((1 + \|u_{E,i}\|)^{p_0} + \|u_{\mathrm{dead}, i} - \widehat{u}_{\mathrm{dead}, i}\|^{p_0}\bigr)$.
By Markov on rows, $|B_r| / n \le r^{-2} \cdot \frac{1}{n}\sum_i \|u_{\mathrm{dead}, i} - \widehat{u}_{\mathrm{dead}, i}\|^2 \to 0$ at rate $O(n^{-s})$ by **(I6)** ($q = 1$). By Cauchy–Schwarz,
$$\frac{1}{n} \sum_{i \in B_r} (1 + \|u_{E,i}\|)^{p_0} \le \left(\frac{|B_r|}{n}\right)^{1/2} \left(\frac{1}{n}\sum_{i=1}^n (1 + \|u_{E,i}\|)^{2 p_0}\right)^{1/2},$$
and $\frac{1}{n}\sum_{i=1}^n \|u_{\mathrm{dead}, i} - \widehat{u}_{\mathrm{dead}, i}\|^{2 p_0} \to 0$ at rate $O(n^{-s})$ by **(I6)** ($q = p_0$). Thus for every $m \ge 1$ and $\varepsilon > 0$, $\mathbb{P}\bigl(\frac{1}{n}\sum_i |F(u_i; \theta_n) - F(u_{E,i}, \widehat{u}_{\mathrm{dead}, i}; \theta^*)|^m \ge \varepsilon\bigr) = O(n^{-s})$.

*Propagation of **(I6)** at a step $k \in Z_{\mathrm{dead}}$:* Because no earlier instruction in $Z_{\mathrm{dead}}$ used $A_{m_k}$, the finite-width Gram–Schmidt bases of $A_{m_k}^{\tau_k}$ and $(A_{m_k}^{\tau_k})^\top$ on the structural event (built identically to Case 2a, with $\lambda_{\min}(\widehat{C}_n), \lambda_{\min}(\widehat{D}_n) \ge 1/(2H)$ and $M_{4, n} \le M_4^*$) equal $S_{X,k}$ and $S_{U,k}$ identically! Write $r_n := x_k - X_n c^*_k$ and $R_n := (I - P_{X_n}) x_k = (I - P_{X_n}) r_n$. Since $q^*_k = 0$, we have $\frac{1}{n}\|r_n\|_2^2 \to 0$ at rate $O(n^{-s})$ for every $s$, hence $\frac{1}{n}\|R_n\|_2^2 \le \frac{1}{n}\|r_n\|_2^2 \to 0$, $\hat c_n - c^*_k = \widehat{C}_n^{-1} (X_n^\top r_n / n) \to 0$, and $\hat d_n = \widehat{D}_n^{-1} (V_n^\top R_n / n) \to 0$ (by Cauchy–Schwarz $\|V_n^\top R_n / n\| \le \|V_n/\sqrt{n}\| \|R_n/\sqrt{n}\| \to 0$), all at rate $O(n^{-s})$! Conditioned on $E_{<k}$ in the structural event,
$$g^k - \widehat{g}^k = Y_n (\hat c_n - c^*_k) + U_n \hat d_n + \sqrt{\frac{\|R_n\|_2^2}{n}} (z - P_{U_n} z), \qquad z = E_{:, k} \sim \mathcal{N}(0, I_n) \text{ independent of } E_{<k}.$$
Bound the $2q$-th empirical moment of each of the four pieces:
1. $\frac{1}{n}\sum_i |(Y_n(\hat c_n - c^*_k))_i|^{2q} \le C \|\hat c_n - c^*_k\|^{2q} \frac{1}{n}\sum_i \|Y_{n,i}\|^{2q} \to 0$ at rate $O(n^{-s})$;
2. $\frac{1}{n}\sum_i |(U_n \hat d_n)_i|^{2q} \le C \|\hat d_n\|^{2q} \frac{1}{n}\sum_i \|U_{n,i}\|^{2q} \to 0$ at rate $O(n^{-s})$;
3. $\bigl(\frac{\|R_n\|_2^2}{n}\bigr)^q \cdot \frac{1}{n}\sum_{i=1}^n |z_i|^{2q}$: for i.i.d. $z_i \sim \mathcal{N}(0, 1)$, Markov's inequality on the $2s$-th centered moment gives $\mathbb{P}\bigl(\frac{1}{n}\sum_i |z_i|^{2q} > E|Z|^{2q} + 1\bigr) \le C_{q,s} n^{-s}$, while $\frac{\|R_n\|_2^2}{n} \to 0$ at rate $O(n^{-s})$, so the product $\to 0$ at rate $O(n^{-s})$;
4. $\bigl(\frac{\|R_n\|_2^2}{n}\bigr)^q \cdot \frac{1}{n}\sum_{i=1}^n |(P_{U_n} z)_i|^{2q}$: write $(P_{U_n} z)_i = \frac{1}{\sqrt{n}} U_{n, i}^\top \widehat{D}_n^{-1/2} \xi$ where $\xi := (U_n^\top U_n)^{-1/2} U_n^\top z \sim \mathcal{N}(0, I_{|S_{U,k}|})$ is independent of $E_{<k}$. On $\lambda_{\min}(\widehat{D}_n) \ge 1/(2H)$ and $\|\xi\|_2 \le n^{1/4}$ (failure prob $\le C e^{-c\sqrt{n}} = O(n^{-s})$):
   $$\frac{1}{n}\sum_{i=1}^n |(P_{U_n} z)_i|^{2q} \le (2H)^q \frac{\|\xi\|_2^{2q}}{n^q} \cdot \frac{1}{n}\sum_{i=1}^n \|U_{n,i}\|_2^{2q} \le (2H)^q n^{-q/2} \cdot \frac{1}{n}\sum_{i=1}^n \|U_{n,i}\|_2^{2q} \to 0$$
   at rate $O(n^{-s})$!

Combining (1)–(4) establishes **(I6)** at step $k$. At every later positive-pivot step $j > k$, because $A_{m_k}$ is never reused, $A_{m_j}$ has no dead zero-pivot inputs, so its Gram–Schmidt basis is still exact, and all seed statistics and Stein-input mismatch terms involving $u_{Z_{\mathrm{dead}}}$ vanish at rate $O(n^{-s})$ by the transfer bound above. $\square$

---

### 2.2 Modes with Moment Feedback (Target 1b)

What changes in **G3**'s proof (`ProgramsModes/Measurable.lean`, `MeasurablePoly.lean`) once moment feedback is present?

1. **Exchangeability with feedback**: **Unchanged in conclusion; one new verification step.** For any permutation $\pi \in S_n$ with permutation matrix $P_\pi$, the conjugated matrices $\widetilde{A}_m := P_\pi A_m P_\pi^\top$ have the same joint law as $(A_1, \dots, A_M)$. By induction on instructions, if $\widetilde{u}_i = u_{\pi^{-1}(i)}$ and $\widetilde{\theta} = \theta$, then every H-var satisfies $\widetilde{h}_i = \varphi(\widetilde{u}_i; \widetilde{\theta}) = (P_\pi h)_i$, every G-var satisfies $\widetilde{g} = \widetilde{A}_m^{\tau} \widetilde{x} = P_\pi (A_m^\tau x) = P_\pi g$, every **moment** satisfies
   $$\widetilde{\theta}_{\mathrm{new}} = \frac{1}{n} \sum_{i=1}^n \psi(\widetilde{u}_i; \widetilde{\theta}) = \frac{1}{n}\sum_{i=1}^n \psi(u_{\pi^{-1}(i)}; \theta) = \frac{1}{n}\sum_{j=1}^n \psi(u_j; \theta) = \theta_{\mathrm{new}},$$
   and every scalar map satisfies $\Phi(\widetilde{\theta}) = \Phi(\theta)$. Thus every scalar $\theta_{n, \ell}$ is **permutation-invariant**, and the augmented row array $\bigl((u_1, \theta_n), \dots, (u_n, \theta_n)\bigr)$ is **exactly exchangeable** at every width $n$.
2. **Row moment envelope (`PolyRowMoments`) with random scalars**: **Sharp split between local and global polynomial boundedness in $\theta$!**
   - Under **local-only** polynomial boundedness in $\theta$, the **bounded-test modes** (exchangeability, setwise convergence of each single row's law to $\mu_K$, joint convergence in law of any fixed $r$ distinct rows to $\mu_K^{\otimes r}$, plus $L^r$, uniform single-row means, and conditional $L^1$/a.s. for **bounded** tests) STILL HOLD. However, **$L^r$ convergence, single-row means, and conditional $L^1$ for unbounded polynomially bounded tests are REFUTED** (Counterexample C4: $E[|g^2_i|] = +\infty$ for every $n \ge 1$).
   - Under **global polynomial boundedness in $(u, \theta)$** of all $\varphi_k, \psi_\ell, \Phi_\ell$ and the test $f$, `MeasurablePoly.lean`'s operator-norm polynomial growth lemma (`sumSq_le_poly`) extends to a joint polynomial bound on $\sum_i \|u_i^{(k)}\|^2 + \|\theta_{n, k+1}\|$, restoring `PolyRowMoments` and **every mode of G3**!

---

#### Theorem 1.4 (Modes for Square NETSOR⊤⁺ with Borel $\varphi$) — **proved**

Assume the hypotheses of Theorem 1.1B (or Corollary 1.1A, or Theorem 1.2), and let $\mathcal{T}$ be the class of jointly Borel tests $f : \mathbb{R}^K \times \mathbb{R}^L \to \mathbb{R}$ admitted by that theorem.
1. *(No global $\theta$-growth needed)* At every width $n \ge 1$, the augmented rows $((u_1, \theta_n), \dots, (u_n, \theta_n))$ are **exchangeable**. For every bounded $f \in \mathcal{T}$:
   - $\frac{1}{n}\sum_{i=1}^n f(u_i; \theta_n) \to E_{\mu_K}[f(\cdot; \theta^*)]$ in $L^r$ for every finite $r \in [1, \infty)$ and a.s. under every coupling;
   - single-row means converge uniformly in $i$: $\sup_{i \in [n]} \bigl|E[f(u_i; \theta_n)] - E_{\mu_K}[f(\cdot; \theta^*)]\bigr| \to 0$; in particular, **under Corollary 1.1A, each single row's law converges setwise to $\mu_K$** ($\sup_{i \in [n]} |\mathbb{P}(u_i \in B) - \mu_K(B)| \to 0$ for every Borel $B \subset \mathbb{R}^K$);
   - for any sequence of sub-$\sigma$-algebras $\mathcal{B}_n$, $E\bigl[\frac{1}{n}\sum_{i=1}^n f(u_i; \theta_n) \mid \mathcal{B}_n\bigr] \to E_{\mu_K}[f(\cdot; \theta^*)]$ in $L^1$ and a.s. under every coupling;
   - for every fixed $r \ge 1$ and any choice of distinct indices $i_1(n), \dots, i_r(n) \in [n]$, $(u_{i_1(n)}, \dots, u_{i_r(n)}) \xrightarrow{d} \mu_K^{\otimes r}$ (and $(u_{i_1(n)}, \dots, u_{i_r(n)}, \theta_n) \xrightarrow{d} \mu_K^{\otimes r} \otimes \delta_{\theta^*}$).
2. *(Global polynomial boundedness in $(u, \theta)$)* Suppose in addition that every $\varphi_k, \psi_\ell, \Phi_\ell$ is **globally polynomially bounded in $(u, \theta)$**. Then for every $p \in \mathbb{N}$, the augmented envelope $Y_{n, p} := \frac{1}{n}\sum_{i=1}^n (1 + \|u_i\| + \|\theta_n\|)^p$ satisfies $\sup_{n \ge 1} E[Y_{n, p}^q] < \infty$ for every $q \in \mathbb{N}$ (`PolyRowMoments`). Consequently, for **every globally polynomially bounded test $f \in \mathcal{T}$**:
   - $\bar f_n := \frac{1}{n}\sum_{i=1}^n f(u_i; \theta_n) \to L := E_{\mu_K}[f(\cdot; \theta^*)]$ in $L^r$ for every $r \in [1, \infty)$;
   - $\sup_{i \in [n]} |E[f(u_i; \theta_n)] - L| \to 0$ (and $f(u_i; \theta_n) \in L^1$ at every $n, i$);
   - for every sequence of sub-$\sigma$-algebras $\mathcal{B}_n$, $E[\bar f_n \mid \mathcal{B}_n] \to L$ in $L^1$ and (under every coupling) almost surely.

**Proof.**
*Exchangeability* was proved above.

*Part (2), step A (Joint polynomial growth on operator-norm balls).* Suppose $\max_{1 \le m \le M} \|A_m\|_{\mathrm{op}} \le t$ with $t \ge 1$. Define $S_k := n + \sum_{i=1}^n \|u_i^{(k)}\|_2^2$ and $T_k := 1 + \|\theta_{n, k}\|$. We show by induction on instructions that there exist constants $C_k \ge 1$ and $a_k, b_k \in \mathbb{N}$ (independent of $n, t$) such that $S_k + T_{k+1} \le C_k t^{a_k} n^{b_k}$ for all $n \ge 1$:
- Base $k = 0$: $S_0 = n$ and $T_1 = 1 + \|\theta_{n, 1}\|$ is constant.
- G-var $k$: $|\varphi_k(u_i^{(k-1)}; \theta_{n, k})| \le A_k (1 + \|u_i^{(k-1)}\| + \|\theta_{n, k}\|)^{p_k} \le A_k (S_{k-1} + T_k)^{p_k}$ (since $1 + \|u_i^{(k-1)}\| \le n + \sum_j \|u_j^{(k-1)}\|_2^2 = S_{k-1}$ for $n \ge 1$). Thus $\|x_k\|_2^2 \le n A_k^2 (S_{k-1} + T_k)^{2 p_k}$, so $\|g^k\|_2^2 = \|A_{m_k}^{\tau_k} x_k\|_2^2 \le t^2 \|x_k\|_2^2 \le n A_k^2 t^2 (S_{k-1} + T_k)^{2 p_k}$, yielding $S_k = S_{k-1} + \|g^k\|_2^2 \le C' t^{a'} n^{b'}$.
- Moment $\theta_{n, \ell}$: $|\psi_\ell(u_i^{(k)}; \theta_{n, <\ell})| \le A_\ell (S_k + T_{<\ell})^{p_\ell}$, so $|\theta_{n, \ell}| \le A_\ell (S_k + T_{<\ell})^{p_\ell} \le C'' t^{a''} n^{b''}$.
- Scalar map $\Phi_\ell$: $|\Phi_\ell(\theta_{n, <\ell})| \le A_\ell T_{<\ell}^{p_\ell} \le C''' t^{a'''} n^{b'''}$.

Therefore, on $\max_m \|A_m\|_{\mathrm{op}} \le t$ ($t \ge 1$), for every $p, q \in \mathbb{N}$, $Y_{n, p}^{2q} \le (C_K t^{a_K} n^{b_K})^{2pq} = C_0 t^{a_0} n^{b_0}$. By the Gaussian operator-norm tail $\mathbb{P}(\|A_m\|_{\mathrm{op}} > 8 + j) \le C e^{-c n j^2}$ (for all $n \ge 1, j \ge 0$), all polynomial moments of $\max(8, \max_m \|A_m\|_{\mathrm{op}})$ are bounded uniformly in $n \ge 1$, giving
$$E\bigl[Y_{n, p}^{2q}\bigr] \le H_2 n^{b_0} \qquad (\forall n \ge 1)$$
for some $H_2 = H_2(\mathcal{P}, p, q) < \infty$.

*Part (2), step B (Uniform `PolyRowMoments` via `MeasurablePoly` truncation).* Notice that the envelope test $e_p(u; \theta) := (1 + \|u\| + \|\theta\|)^p$ is smooth in $(u, \theta)$ and globally polynomially bounded, hence satisfies **(H1-comp)** and **(H2)(b)**! By Theorem 1.1B (or 1.2), letting $c := E_{\mu_K}[e_p(\cdot; \theta^*)]$ and $\mathrm{dev}_n := \{|Y_{n, p} - c| \ge 1\}$, we have $\mathbb{P}(\mathrm{dev}_n) \le C_1 n^{-b_0}$ for all $n \ge 1$. Set $L_n := n^{b_0} \ge 1$. Pointwise:
- On $\mathrm{dev}_n^c$: $Y_{n, p}^q \le (|c| + 1)^q$;
- On $\mathrm{dev}_n$: if $Y_{n, p}^q \le L_n$ then $Y_{n, p}^q \le L_n$, while if $Y_{n, p}^q > L_n$ then $Y_{n, p}^q \le L_n^{-1} Y_{n, p}^{2q}$.
Hence everywhere: $Y_{n, p}^q \le (|c| + 1)^q + L_n \mathbf{1}_{\mathrm{dev}_n} + L_n^{-1} Y_{n, p}^{2q}$. Taking expectations:
$$E\bigl[Y_{n, p}^q\bigr] \le (|c| + 1)^q + n^{b_0} \cdot C_1 n^{-b_0} + n^{-b_0} \cdot H_2 n^{b_0} = (|c| + 1)^q + C_1 + H_2 < \infty \qquad (\forall n \ge 1).$$
Moreover, for every $i \in [n]$, $(1 + \|u_i\| + \|\theta_n\|)^p \le n Y_{n, p} \in L^1$.

*Part (2), step C (All modes).* Let $f \in \mathcal{T}$ satisfy $|f(u; \theta)| \le B(1 + \|u\| + \|\theta\|)^p$ ($p = 0$ covers Part (1) for bounded tests!). Then $|\bar f_n| \le B Y_{n, p}$, so $\sup_{n \ge 1} E[|\bar f_n - L|^q] \le H(q) < \infty$ for every $q \in \mathbb{N}$ (and $|f(u_i; \theta_n)| \le B n Y_{n, p} \in L^1$).
- **$L^r$ convergence ($1 \le r < \infty$)**: For any $\varepsilon > 0$, choose integer $q > r$:
  $$E[|\bar f_n - L|^r] \le \varepsilon^r + E\bigl[|\bar f_n - L|^r \mathbf{1}\{|\bar f_n - L| \ge \varepsilon\}\bigr] \le \varepsilon^r + \bigl(E[|\bar f_n - L|^{2r}]\bigr)^{1/2} \mathbb{P}(|\bar f_n - L| \ge \varepsilon)^{1/2} \to \varepsilon^r.$$
  Letting $\varepsilon \downarrow 0$ gives $E[|\bar f_n - L|^r] \to 0$.
- **Uniform single-row means**: By exchangeability, $E[f(u_i; \theta_n)] = E[\bar f_n]$ is independent of $i \in [n]$, so $\sup_{i \in [n]} |E[f(u_i; \theta_n)] - L| = |E[\bar f_n] - L| \le E[|\bar f_n - L|] \to 0$. Taking $f = \mathbf{1}_B(u)$ under Corollary 1.1A yields setwise convergence $\sup_{i \in [n]} |\mathbb{P}(u_i \in B) - \mu_K(B)| \to 0$.
- **Conditional $L^1$ and a.s.**: By conditional Jensen, $E\bigl[|E[\bar f_n \mid \mathcal{B}_n] - L|\bigr] \le E[|\bar f_n - L|] \to 0$. For a.s. convergence under any coupling and any $\varepsilon > 0$, observe that $|E[\bar f_n - L \mid \mathcal{B}_n]| \le \frac{\varepsilon}{2} + E\bigl[|\bar f_n - L| \mathbf{1}\{|\bar f_n - L| \ge \varepsilon/2\} \mid \mathcal{B}_n\bigr]$, so Markov + Cauchy–Schwarz gives
  $$\mathbb{P}\bigl(|E[\bar f_n \mid \mathcal{B}_n] - L| \ge \varepsilon\bigr) \le \frac{2}{\varepsilon} E\bigl[|\bar f_n - L| \mathbf{1}\{|\bar f_n - L| \ge \varepsilon/2\}\bigr] \le \frac{2}{\varepsilon} \sqrt{H(2)} \, \mathbb{P}(|\bar f_n - L| \ge \varepsilon/2)^{1/2} = O(n^{-2})$$
  (using tail order $s = 4$). Borel–Cantelli gives $E[\bar f_n \mid \mathcal{B}_n] \to L$ a.s.
- **Joint convergence in law of $r$ distinct rows**: Fix $r \ge 1$ and bounded continuous $h_1, \dots, h_r : \mathbb{R}^K \to \mathbb{C}$ with $|h_a| \le M$ (e.g., $h_a(u) = e^{i t_a \cdot u}$, whose real and imaginary parts are smooth and bounded, hence in $\mathcal{T}$!) and a bounded continuous $h_0 : \mathbb{R}^L \to \mathbb{C}$ ($|h_0| \le M$). By exchangeability of $((u_1, \theta_n), \dots, (u_n, \theta_n))$, for any pairwise distinct $i_1, \dots, i_r \in [n]$ ($n \ge r$):
  $$E\Bigl[h_0(\theta_n) \prod_{a=1}^r h_a(u_{i_a})\Bigr] = E\left[h_0(\theta_n) \frac{(n-r)!}{n!} \sum_{\substack{j_1,\dots,j_r \in [n] \\ \text{distinct}}} \prod_{a=1}^r h_a(u_{j_a})\right].$$
  Comparing the U-statistic with $\prod_{a=1}^r \bigl(\frac{1}{n}\sum_{j=1}^n h_a(u_j)\bigr)$: the difference has at most $n^r - \frac{n!}{(n-r)!} \le \binom{r}{2} n^{r-1}$ non-distinct terms and weight difference $\frac{(n-r)!}{n!} - n^{-r} = \frac{n^r - n!/(n-r)!}{n^r \cdot n!/(n-r)!}$, giving deterministic error $\le \frac{2 \binom{r}{2} M^{r+1}}{n} \to 0$. Since $h_0(\theta_n) \to h_0(\theta^*)$ and $\frac{1}{n}\sum_j h_a(u_j) \to E_{\mu_K}[h_a]$ in probability and all factors are bounded by $M$, Dominated Convergence gives
  $$E\Bigl[h_0(\theta_n) \prod_{a=1}^r h_a(u_{i_a})\Bigr] \to h_0(\theta^*) \prod_{a=1}^r E_{\mu_K}[h_a].$$
  Taking $h_a(u) = e^{i t_a \cdot u}$ and $h_0(\theta) = e^{i s \cdot \theta}$, Lévy's continuity theorem gives $(u_{i_1(n)}, \dots, u_{i_r(n)}, \theta_n) \xrightarrow{d} \mu_K^{\otimes r} \otimes \delta_{\theta^*}$. $\square$

---

### 2.3 Counterexamples for Every Kept Hypothesis (Target 1c)

Every counterexample below is a valid NETSOR⊤⁺ program checking all remaining hypotheses explicitly.

#### Counterexample C1 (Dropping **(H1)** continuity at $\theta^*$ — all $q^* > 0$) — **refuted**
- **Program**: One matrix $A$, no transposes. $h^1 = \mathbf{1}$, $g^1 = A\mathbf{1}$ ($q^*_1 = 1 > 0$, $Z^1 \sim \mathcal{N}(0, 1)$). Moment $m_n = \frac{1}{n}\sum_{i=1}^n g^1_i$ ($\theta^* = 0$). Test (or second moment integrand): $f(u_1; \theta) := \mathbf{1}\{\theta \neq 0\}$.
- **Hypotheses checked**: Jointly Borel, globally bounded by $1$ (hence globally polynomially bounded), independent of $u_1$ (smooth in $u$), all $q^* > 0$ (so **(H2)(a)-uniform** holds vacuously). Only **(H1)** fails at $\theta^* = 0$.
- **Computation**: $m_n \sim \mathcal{N}(0, 1/n)$, so $m_n \neq 0$ a.s. Hence $\frac{1}{n}\sum_{i=1}^n f(g^1_i; m_n) = 1$ a.s. for every $n \ge 1$, while $E_{\mu_1}[f(Z^1; 0)] = 0$.

#### Counterexample C1'' (Dropping local uniformity in $\theta$ of the polynomial bound in **(H1)**, even when $F(\cdot; \theta)$ is bounded for every fixed $\theta$ AND $F(u; \cdot)$ is locally constant at $\theta^*$ for every fixed $u$) — **refuted**
- **Program**: Same $h^1 = \mathbf{1}$, $g^1 = A\mathbf{1}$ ($Z^1 \sim \mathcal{N}(0, 1)$, $q^*_1 = 1 > 0$), $m_n = \frac{1}{n}\sum_{i=1}^n g^1_i \sim \mathcal{N}(0, 1/n)$ ($\theta^* = 0$). Define the jointly Borel test
  $$F(u; \theta) := \mathbf{1}\{0 < |\theta| < 1\} \cdot e^{1/|\theta|} \cdot \mathbf{1}\bigl\{u > \sqrt{\log(1/\theta^2)}\bigr\}.$$
- **Hypotheses checked**: All $q^* > 0$ (**H2(a)** vacuous); for every fixed $\theta \in \mathbb{R}$, $u \mapsto F(u; \theta)$ is bounded by $e^{1/|\theta|}$ (or $0$); for every fixed $u \in \mathbb{R}$, $F(u; \theta) = 0$ whenever $|\theta| < e^{-u^2/2}$, so $\theta \mapsto F(u; \theta)$ is locally constant (hence $C^\infty$) at $\theta^* = 0$! Only the uniform-in-$r$ polynomial domination of $D_r(u)$ fails.
- **Computation**: Let $E_1 := \bigl\{\frac{1}{2\sqrt{n}} \le |m_n| \le \frac{2}{\sqrt{n}}\bigr\}$ and $E_2 := \bigl\{\max_{1 \le i \le n} g^1_i > \sqrt{\log(4n)}\bigr\}$.
  - Since $\sqrt{n} m_n \sim \mathcal{N}(0, 1)$, $\mathbb{P}(E_1) = 2(\Phi(2) - \Phi(1/2)) > 2(0.977 - 0.692) = 0.57$ for all $n \ge 1$.
  - For $n \ge 5$, set $t_n := \sqrt{\log(4n)} > \sqrt{\log 20} > 1.73$. By the standard Gaussian tail bound $\bar\Phi(t) \ge \frac{t}{t^2 + 1} \frac{1}{\sqrt{2\pi}} e^{-t^2/2}$ and $t_n^2 + 1 < 2 t_n^2$, we have $\bar\Phi(t_n) \ge \frac{1}{4\sqrt{2\pi n \log(4n)}}$, so by independence of $g^1_1, \dots, g^1_n$ and $1 - x \le e^{-x}$:
    $$\mathbb{P}(E_2^c) = (1 - \bar\Phi(t_n))^n \le \exp\!\left(-\frac{\sqrt{n}}{4\sqrt{2\pi \log(4n)}}\right) \to 0 \quad (n \to \infty).$$
  - For all large $n$, $\mathbb{P}(E_1 \cap E_2) \ge \mathbb{P}(E_1) - \mathbb{P}(E_2^c) > \frac{1}{2}$. On $E_1 \cap E_2$ ($n \ge 5$), $|m_n| \le 2/\sqrt{n} < 1$, $\sqrt{\log(1/m_n^2)} \le \sqrt{\log(4n)}$, and some $i^*$ has $g^1_{i^*} > \sqrt{\log(4n)} \ge \sqrt{\log(1/m_n^2)}$, so
    $$\frac{1}{n} \sum_{i=1}^n F(g^1_i; m_n) \ge \frac{1}{n} e^{1/|m_n|} \ge \frac{1}{n} e^{\sqrt{n}/2} \to +\infty \quad \text{with probability } > \frac{1}{2},$$
    whereas $E_{\mu_1}[F(Z^1; 0)] = 0$.

#### Counterexample C2a (= G4: Dropping constant $c^*$ in **(H2)(a)** for arbitrary Borel tests, even under `assm:asRankStab` and smooth PL $\varphi$) — **refuted**
- **Program**: $h^1 = \mathbf{1}$, $g^1 = A\mathbf{1}$, $m_n = \frac{1}{n}\sum_i g^1_i$ ($\theta^* = 0$), $h^2 = (1 + m_n)\mathbf{1}$, $g^2 = A h^2 = (1 + m_n) g^1$. Test: $f(u_1, u_2) = \mathbf{1}\{u_1 \neq u_2\}$.
- **Hypotheses checked**: Every $\varphi, \psi$ is smooth, globally PL, satisfies **(H1)**; **(H2)(a'-red)** and both prefix and terminal `assm:asRankStab` hold identically at every $n \ge 1$ ($\operatorname{rank}\{h^1, h^2\} = 1 = \operatorname{rank}\{1, 1\}$). Only constant $c^*$ in **(H2)(a)** (and **(H1-comp)** / **(H2)(b)** on the test $f$) fails.
- **Computation**: Since $m_n \neq 0$ and $g^1_i \neq 0$ a.s., $\frac{1}{n}\sum_i \mathbf{1}\{g^1_i \neq g^2_i\} = 1$ a.s., while $E_{\mu_2}[\mathbf{1}\{Z^1 \neq Z^2\}] = 0$.

#### Counterexample C2b (Weakening **(H2)(a)-uniform** to pointwise-in-$\theta$ $\mu_k$-a.e. exactness) — **refuted**
- **Program**: One matrix $A$, no transposes.
  1. $h^1 = \mathbf{1}$, $g^1 = A\mathbf{1}$ ($q^*_1 = 1 > 0$, $Z^1 \sim \mathcal{N}(0, 1)$).
  2. Moment $\theta_n = \frac{1}{n}\sum_{i=1}^n \psi_{\mathrm{indep}}(g^1_i)$, where $\psi_{\mathrm{indep}}$ is from Lemma 1.5 ($\theta^* = E[\psi_{\mathrm{indep}}(Z^1)]$).
  3. Define the Borel set $E := \{(u, \theta) \in \mathbb{R}^2 : \exists n \ge 1,\; \theta \in R_n \text{ and } \sigma(u) \in T_n^{-1}(\theta)\}$ (countable disjoint union of Borel sets by Lemma 1.5(3)). Set $\varphi_2(u_1; \theta) := 1 + |\theta - \theta^*| \mathbf{1}_E(u_1, \theta)$, $h^2_i = \varphi_2(g^1_i; \theta_n)$, $g^2 = A h^2$.
  4. Test: $f(u_1, u_2) := \mathbf{1}\{u_1 \neq u_2\}$.
- **Hypotheses checked**: Jointly Borel, globally polynomially bounded in $(u, \theta)$ ($|\varphi_2| \le 1 + |\theta - \theta^*|$); **(H1)** holds globally with $D_r(u_1) \equiv r \to 0$ (even TP3's `linearParameterControl`!); at $k = 2$, $q^*_2 = 0$, $c^*_2 = 1$, and for **every fixed** $\theta \in \mathbb{R}$, the section $\{u_1 : (u_1, \theta) \in E\}$ is finite (size $\le n$ if $\theta \in R_n$, else empty), so $\varphi_2(u_1; \theta) = 1 = \varphi_1(u_1)$ for $\mu_1$-a.e. $u_1$ with constant $c^*_2 = 1$! Only the uniformity of the null set $N_2$ across $\theta$ fails.
- **Computation**: For every $n \ge 1$, a.s. $g^1_1, \dots, g^1_n$ are pairwise distinct and nonzero, so $\theta_n \in R_n$ and $\sigma(g^1_i) \in T_n^{-1}(\theta_n)$ for ALL $i \in [n]$. Moreover, since $T_n$ is injective on $\Delta_n$, $\{g^1 \in \mathbb{R}^n : \theta_n = \theta^*\}$ contains at most $n!$ distinct-coordinate tuples and hence has $\mathcal{N}(0, I_n)$-measure $0$; thus $|\theta_n - \theta^*| > 0$ a.s. Consequently $h^2 = (1 + |\theta_n - \theta^*|)\mathbf{1}$ a.s., $g^2 = (1 + |\theta_n - \theta^*|) g^1$ a.s., and $\frac{1}{n}\sum_{i=1}^n \mathbf{1}\{g^1_i \neq g^2_i\} = 1$ a.s., whereas $E_{\mu_2}[\mathbf{1}\{Z^1 \neq Z^2\}] = 0$.

#### Counterexample C3 (= Program Z*: Refutation of Candidate **(H2)(b)** AND of **(H1) + (H2)(b) + terminal `assm:asRankStab`**) — **refuted**
- **Program**: One matrix $A \in \mathbb{R}^{n \times n}$ with i.i.d. $\mathcal{N}(0, 1/n)$ entries, **no transposes**. Let $\psi_{\mathrm{indep}}, R_n, T_n, B, s_L$ be as in Lemma 1.5.
  1. $h^1 = \mathbf{1}$, $g^1 = A\mathbf{1}$ ($q^*_1 = 1 > 0$, $Z^1 \sim \mathcal{N}(0, 1)$).
  2. Moment $m_n = \frac{1}{n}\sum_{i=1}^n g^1_i$ ($\theta^*_1 = 0$).
  3. $h^2_i = 1 + m_n g^1_i$, $g^2 = A h^2 = g^1 + m_n w$ where $w := A g^1$ ($q^*_2 = 0$, $Z^2 = Z^1$).
  4. Parameter-free moments $\theta_{n, 2} = \frac{1}{n}\sum_{i=1}^n \psi_{\mathrm{indep}}(g^1_i)$ and $\theta_{n, 3} = \frac{1}{n}\sum_{i=1}^n \psi_{\mathrm{indep}}(g^2_i)$ ($\theta^*_2 = \theta^*_3 = E[\psi_{\mathrm{indep}}(Z^1)]$).
  5. Define the Borel map $\Phi : \mathbb{R}^3 \to [-1/2, 1/2]$ as follows: if $\theta_1 \neq 0$ and there exists $n \ge 1$ with $\theta_2, \theta_3 \in R_n$, decode $x = T_n^{-1}(\theta_2) \in \Delta_n$ and $y = T_n^{-1}(\theta_3) \in \Delta_n$, form the nonempty ordered list $W$ of all nonzero numbers in $\bigl\{\frac{\sigma^{-1}(y_a) - \sigma^{-1}(x_b)}{\theta_1} : 1 \le a, b \le n\bigr\}$ (length $L \le n^2$), and set $\Phi(\theta_1, \theta_2, \theta_3) := s_L(W; |\theta_1|)$; otherwise set $\Phi(\theta_1, \theta_2, \theta_3) := 0$. Compute the moment $\theta_{n, 4} = \frac{1}{n}\sum_{i=1}^n \Phi(m_n, \theta_{n, 2}, \theta_{n, 3}) = \Phi(m_n, \theta_{n, 2}, \theta_{n, 3})$ ($\theta^*_4 = 0$).
  6. $h^3_i = (1 + \theta_{n, 4}) g^1_i$, $g^3 = A h^3$ (**positive-pivot step**: $q^*_3 = \mathrm{Var}(Z^1) = 1 > 0$, $Z^3 \sim \mathcal{N}(0, 1) \perp Z^1$).
  7. **Test**: $f(u_1, u_2, u_3) := \mathbf{1}_B(u_3)$ (bounded by $1$, Borel, parameter-free, **does not even read the zero-pivot coordinate $u_2$**!).
- **Hypotheses checked**:
  - Every $\varphi_k, \psi_\ell, f$ is jointly Borel and **globally polynomially bounded in $(u, \theta)$** (in fact $|\psi_{\mathrm{indep}}| \le 1$, $|\Phi| \le \min(|\theta_1|, 1/2) \le 1/2$, $|f| \le 1$, and $\varphi_1, \varphi_2, \varphi_3$ are polynomials!).
  - **(H1)** holds everywhere (for $\Phi$: $|\Phi(\theta) - \Phi(\theta^*)| = |\Phi(\theta)| \le |\theta_1 - \theta^*_1| \le \|\theta - \theta^*\|$, satisfying TP3's `linearParameterControl`!).
  - **(H2)(b)** holds everywhere: the **only** instruction reading the zero-pivot coordinate $g^2$ is $\psi_3(u_2) = \psi_{\mathrm{indep}}(u_2)$, which is continuous at $\mu_2$-a.e. $u_2$ and satisfies G6's oscillation envelope $D^{\mathrm{osc}}_r(u_2) \le 1$ with $E_{\mu_2}[(D^{\mathrm{osc}}_r)^q] \to 0$ for all $q \ge 1$ by Lemma 1.5(1)!
  - **Terminal `assm:asRankStab` holds identically at every $n \ge 2$**: since $|\theta_{n, 4}| \le 1/2$, we have $1 + \theta_{n, 4} \ge 1/2 > 0$ always, so $h^2 = h^1 + \frac{m_n}{1 + \theta_{n, 4}} h^3$, whence $\mathrm{span}\{h^1, h^2, h^3\} = \mathrm{span}\{\mathbf{1}, g^1\}$ has rank $2$ a.s. for every $n \ge 2$, matching $\operatorname{rank}\{Z^{h^1}, Z^{h^2}, Z^{h^3}\} = \operatorname{rank}\{1, 1, Z^1\} = 2$! (Only **prefix** rank stability fails at $k = 2$, where $\operatorname{rank}\{h^1, h^2\} = 2 \neq 1 = \operatorname{rank}\{1, 1\}$.)
- **Computation**: Fix any $n \ge 1$. Almost surely $m_n \neq 0$ and $g^1_1, \dots, g^1_n$ are pairwise distinct. For $n = 1$, $w_1 = (g^1_1)^2 \neq 0$ a.s. and $g^2_1 = g^1_1 + (g^1_1)^3$; for $n \ge 2$, conditioned on $g^1 \notin \mathrm{span}(\mathbf{1})$, $w = A g^1 = m_n g^1 + \tilde A(g^1 - m_n \mathbf{1})$ where $\tilde A(g^1 - m_n \mathbf{1}) \sim \mathcal{N}\bigl(0, \frac{\|g^1 - m_n \mathbf{1}\|_2^2}{n} I_n\bigr)$ has strictly positive variance, so a.s. $w_i \neq 0$ for all $i$ and $g^2_1, \dots, g^2_n$ are pairwise distinct. Hence a.s. $\theta_{n, 2}, \theta_{n, 3} \in R_n$, every $w_i = (g^2_i - g^1_i)/m_n$ belongs to $W$, and by Lemma 1.5(4):
  $$g^3_i = \bigl(1 + \theta_{n, 4}\bigr) (A g^1)_i = \bigl(1 + s_L(W; |m_n|)\bigr) w_i \in B \qquad \forall i \in [n] \text{ a.s.!}$$
  Therefore, for **every** $n \ge 1$:
  $$\frac{1}{n} \sum_{i=1}^n f(g^1_i, g^2_i, g^3_i) = \frac{1}{n} \sum_{i=1}^n \mathbf{1}_B(g^3_i) = 1 \quad \text{a.s.}, \qquad \text{while } E_{\mu_3}[f] = \mathbb{P}(Z^3 \in B) = \gamma(B) = 0.$$

#### Counterexample C4 (Dropping global polynomial boundedness in $\theta$ for $L^r$ and unbounded single-row mean modes — Target 1b) — **refuted**
- **Program**: Two independent matrices $A, B$, no transposes. $h^1 = \mathbf{1}$, $g^1 = A\mathbf{1}$ ($q^*_1 = 1$), $m_n = \frac{1}{n}\sum_{i=1}^n g^1_i \sim \mathcal{N}(0, 1/n)$ ($\theta^* = 0$), $h^2_i = \exp(m_n^4)$, $g^2 = B h^2$ ($q^*_2 = 1 > 0$, $Z^2 \sim \mathcal{N}(0, 1)$). Test: $f(u_1, u_2) = |u_2|$ (Lipschitz, parameter-free!).
- **Hypotheses checked**: Smooth in $(u, \theta)$, locally uniformly polynomially bounded in $\theta$ (on $|\theta| \le R$, $|h^2| \le e^{R^4}$), **(H1)** holds, all $q^* > 0$ (**H2(a)** vacuous), and Theorem 1.1A (tails of every order and a.s. convergence) holds. Only global polynomial boundedness in $\theta$ fails.
- **Computation**: Conditioned on $m_n$, $g^2_i \sim \mathcal{N}(0, e^{2 m_n^4})$, so $E[|g^2_i| \mid m_n] = \sqrt{2/\pi} \, e^{m_n^4}$. Taking expectations over $m_n \sim \mathcal{N}(0, 1/n)$:
  $$E\bigl[|g^2_i|\bigr] = E\left[\frac{1}{n}\sum_{j=1}^n |g^2_j|\right] = \sqrt{\frac{2}{\pi}} \int_{-\infty}^\infty e^{x^4} \sqrt{\frac{n}{2\pi}} e^{-n x^2 / 2} \, dx = +\infty \qquad (\forall n \ge 1).$$
  Thus $L^r$ convergence ($r \ge 1$) and finite single-row means fail at every width $n \ge 1$. (More generally, taking $m_n = \frac{1}{n}\sum_i (g^1_i)^{2d}$ and $h^2_i = \exp(m_n^\alpha)$ for any $\alpha > 0$ and $d > 1/\alpha$ gives $E[|g^2_i|] = +\infty$ for every $n \ge 1$, showing global polynomial growth in $\theta$ is sharp across all polynomial-degree moments.)

*(VarDim counterexamples C5, C6, C7 are given in Section 4.)*

---

### 2.4 Identification with TP3's $Z$ (`eq:ExpectationPartialDer`) (Target 1d)

#### Proposition 1.5 (Identification of the Frozen-$\theta^*$ Limit with TP3's $Z$) — **proved**

Let $\mathcal{P}$ be a square (resp. VarDim at ratios $\rho \in (0, \infty)^C$) NETSOR⊤⁺ program whose frozen nonlinearities $\tilde\varphi_k(u) := \varphi_k(u; \theta^*_k)$ ($1 \le k \le K$) are Borel and polynomially bounded. Let $\mathcal{P}_{\theta^*}$ be the moment-free NETSOR⊤ program obtained from $\mathcal{P}$ by replacing each $\varphi_k(u; \theta)$ with $\tilde\varphi_k(u)$. Then:
1. For every $k \in \{0, \dots, K\}$, the limit row law $\mu_k$ of $\mathcal{P}$ defined in §0.2 is **identically equal** to the limit row law $\mu_k^{\text{frozen}}$ of the moment-free program $\mathcal{P}_{\theta^*}$.
2. By the given `netsor_measurable_zdot_identification` (square) and `VardimRate/BorelLimit.lean`'s `integral_limLaw_eq_realLimit` (VarDim at ratios $\rho$), $\mu_K$ is the law of TP3's random vector $Z = \hat Z + \dot Z$ for $\mathcal{P}_{\theta^*}$, where $\hat Z$ is centered Gaussian with covariance $\mathrm{Cov}(\hat Z^a, \hat Z^b) = \mathbf{1}\{\mathrm{cls}(a) = \mathrm{cls}(b)\} \sigma_{\mathrm{cls}(a)}(\rho)^2 E[\tilde\varphi_a(Z) \tilde\varphi_b(Z)]$ and $\dot Z^k = \gamma_k(\rho) \sum_{t \in \mathrm{opp}(k)} \alpha_{k, t} \tilde\varphi_t(Z)$ solves the normal equations (matching TP3's expected-partial form `eq:ExpectationPartialDer`, and coinciding with the weak-derivative form when $\tilde\varphi_k$ is PL).
3. Every limit scalar satisfies $\theta^*_\ell = E[\psi_\ell(Z; \theta^*_{<\ell})]$ (for moments) and $\theta^*_\ell = \Phi_\ell(\theta^*_{<\ell})$ (for scalar maps), which is identically TP3's scalar recursion for NETSOR⊤⁺.

**Proof.** Immediate by induction on $k$: at step $k$, $\mathcal{P}$'s population regression uses $x_j^*(u) = \sigma_{\mathrm{cls}(j)}(\rho) \varphi_j(u^{(j-1)}; \theta^*_j) = \sigma_{\mathrm{cls}(j)}(\rho) \tilde\varphi_j(u^{(j-1)})$, which is syntactically identical to the input of $\mathcal{P}_{\theta^*}$. Hence $(C^*_k, D^*_k, c^*_k, d^*_k, q^*_k, a^*_k)$ and $\mu_k$ coincide identically with those of $\mathcal{P}_{\theta^*}$, and the Lean givens identify $\mu_K$ with TP3's $Z = \hat Z + \dot Z$. $\square$

---

## 3. Target 2: Rank Stability Beyond Pseudo-Lipschitz $\varphi$

### 3.1 Moment-Free Square NETSOR⊤ Rank Stability (Target 2a)

#### Theorem 2.1 (Strong Borel Rank Stability and Zero Stability — Square Moment-Free) — **proved**

Let $\mathcal{P}$ be a moment-free square NETSOR⊤ program of G-length $K$ with arbitrary transposes and Borel polynomially bounded nonlinearities $\varphi_k$. Let $\mu_K$ be its limit row law.
1. *(Uniform zero stability)* There exist constants $C_0(\mathcal{P}, s) < \infty$ ($s \in \mathbb{N}$), **independent of $f$**, such that for **every** Borel function $f : \mathbb{R}^K \to [0, \infty)$ (no polynomial bound or integrability required!) with $E_{\mu_K}[f] = 0$,
   $$\mathbb{P}\bigl(\exists i \in [n],\; f(u_i) \neq 0\bigr) \le C_0(\mathcal{P}, s) n^{-s} \qquad (\forall n \ge 1,\; \forall s \in \mathbb{N}).$$
2. *(TP3 `thm:rankstabilitymain`, strong form)* For **every** finite collection of Borel functions $y, y^1, \dots, y^d : \mathbb{R}^K \to \mathbb{R}$ (no polynomial bound required!) and scalars $b_1, \dots, b_d \in \mathbb{R}$ such that $y(Z) = \sum_{j=1}^d b_j y^j(Z)$ $\mu_K$-a.s.:
   $$\mathbb{P}\Bigl(\exists i \in [n],\; y(u_i) \neq \sum_{j=1}^d b_j y^j(u_i)\Bigr) \le C_0(\mathcal{P}, s) n^{-s} \qquad (\forall n \ge 1,\; \forall s \in \mathbb{N}).$$
   Hence under every coupling of widths, almost surely there exists $N(\omega)$ such that $y(u_i) = \sum_{j=1}^d b_j y^j(u_i)$ for all $i \in [n]$ and all $n \ge N(\omega)$.
3. *(Matrix / Gram kernel and rank stability)* Let $y = (y^1, \dots, y^d) : \mathbb{R}^K \to \mathbb{R}^d$ be **any Borel map** (in particular, any Borel polynomially bounded map). Let $K_n := \frac{1}{n}\sum_{i=1}^n y(u_i) y(u_i)^\top \in \mathbb{R}^{d \times d}$ and $\mathcal{N}(y) := \{v \in \mathbb{R}^d : v^\top y(u) = 0 \;\mu_K\text{-a.s.}\}$ (which equals $\ker K^*$ with $K^* := E_{\mu_K}[y(Z) y(Z)^\top]$ whenever $y \in L^2(\mu_K)$, in particular whenever $y$ is polynomially bounded). Then for every $s \in \mathbb{N}$ there exists $C(\mathcal{P}, y, s) < \infty$ such that for all $n \ge 1$:
   $$\mathbb{P}\Bigl(\ker K_n \neq \mathcal{N}(y) \;\text{ or }\; \operatorname{rank} K_n \neq d - \dim \mathcal{N}(y)\Bigr) \le C(\mathcal{P}, y, s) n^{-s}.$$
   In particular, when $y$ is Borel polynomially bounded (or $y \in L^2(\mu_K)$), $\mathbb{P}(\ker K_n \neq \ker K^* \text{ or } \operatorname{rank} K_n \neq \operatorname{rank} K^*) = O(n^{-s})$ for every $s$, hence $\ker K_n = \ker K^*$ and $\operatorname{rank} K_n = \operatorname{rank} K^*$ eventually a.s. under every coupling.

**Proof.**
1. Let $B := \{u \in \mathbb{R}^K : f(u) \neq 0\}$ (Borel). Since $f \ge 0$ and $\int f \, d\mu_K = 0$, we have $\mu_K(B) = 0$. By **G1** (5.1)–(5.2) on the resampled space (`GenX.resampleGen_law`) and equality in law of executed rows $G = (u_1, \dots, u_n)$ with `resGen`$(E)$:
   $$\mathbb{P}\bigl(\exists i \in [n],\; u_i \in B\bigr) = \mathbb{P}\bigl(\exists i \in [n],\; \mathrm{resGen}(E)_i \in B\bigr) \le \mathbb{P}(\Omega_{K, n}^c) + \sum_{i=1}^n \mathbb{P}\bigl(\Omega_{K, n} \cap \{\mathrm{resGen}(E)_i \in B\}\bigr) = \mathbb{P}(\Omega_{K, n}^c) \le C_0(\mathcal{P}, s) n^{-s},$$
   with $C_0(\mathcal{P}, s)$ independent of $f$!
2. Apply (1) to the nonnegative Borel function $f(u) := \bigl|y(u) - \sum_{j=1}^d b_j y^j(u)\bigr|$, which satisfies $E_{\mu_K}[f] = 0$. Borel–Cantelli with $s = 2$ gives a.s. eventual exactness under every coupling.
3. First prove $\mathcal{N}(y) \subseteq \ker K_n$: let $v_1, \dots, v_r$ be a basis of $\mathcal{N}(y)$ ($r = \dim \mathcal{N}(y)$). Set $f(u) := \sum_{a=1}^r (v_a^\top y(u))^2 \ge 0$ (Borel, $E_{\mu_K}[f] = 0$). By (1), $E_1 := \{\forall i \in [n], f(u_i) = 0\}$ satisfies $\mathbb{P}(E_1^c) \le C_0(\mathcal{P}, s) n^{-s}$, and on $E_1$ every $v \in \mathcal{N}(y)$ satisfies $v^\top y(u_i) = 0$ for all $i \in [n]$, hence $K_n v = 0$, i.e. $\mathcal{N}(y) \subseteq \ker K_n$.

   Next prove $\operatorname{rank} K_n \ge p := d - r$: if $p = 0$ there is nothing to prove. If $p \ge 1$, truncate $y_M(u) := y(u) \mathbf{1}\{\|y(u)\| \le M\}$ ($M \in \mathbb{N}$). Notice that $\mathcal{N}(y_M) \supseteq \mathcal{N}(y_{M+1}) \supseteq \dots$ is a descending chain of finite-dimensional subspaces of $\mathbb{R}^d$ with intersection $\bigcap_{M \ge 1} \mathcal{N}(y_M) = \mathcal{N}(y)$! Hence there exists $M_0 \in \mathbb{N}$ such that $\mathcal{N}(y_{M_0}) = \mathcal{N}(y)$ (if $y$ is already polynomially bounded, we need no truncation and simply use $y$ directly!). Let $W \in \mathbb{R}^{d \times p}$ have columns forming an orthonormal basis of $\mathcal{N}(y)^\perp$. Then $K^*_{M_0} := E_{\mu_K}[y_{M_0} y_{M_0}^\top]$ has $\ker K^*_{M_0} = \mathcal{N}(y)$, so $W^\top K^*_{M_0} W \in \mathbb{R}^{p \times p}$ is symmetric positive definite with $\lambda_* := \lambda_{\min}(W^\top K^*_{M_0} W) > 0$. Set $K_{n, M_0} := \frac{1}{n}\sum_{i=1}^n y_{M_0}(u_i) y_{M_0}(u_i)^\top$. Note that $K_n \succeq K_{n, M_0}$ in the Loewner (PSD) order, because $y(u_i) y(u_i)^\top - y_{M_0}(u_i) y_{M_0}(u_i)^\top = \mathbf{1}\{\|y(u_i)\| > M_0\} y(u_i) y(u_i)^\top \succeq 0$. Since every entry $y_{M_0}^a y_{M_0}^b$ is bounded Borel (hence polynomially bounded), by **G1** the event $E_2 := \bigl\{\forall a, b \in [d],\; |(K_{n, M_0})_{ab} - (K^*_{M_0})_{ab}| < \frac{\lambda_*}{2d}\bigr\}$ satisfies $\mathbb{P}(E_2^c) = O(n^{-s})$ for every $s$. On $E_2$, $\|K_{n, M_0} - K^*_{M_0}\|_F < \lambda_* / 2$, so by Weyl's inequality and $W^\top K_n W \succeq W^\top K_{n, M_0} W$:
   $$\lambda_{\min}(W^\top K_n W) \ge \lambda_{\min}(W^\top K_{n, M_0} W) \ge \lambda_* - \|W^\top(K_{n, M_0} - K^*_{M_0})W\|_F \ge \lambda_* - \|K_{n, M_0} - K^*_{M_0}\|_F > \frac{\lambda_*}{2} > 0.$$
   Thus $W^\top K_n W$ is invertible, so $\operatorname{rank} K_n \ge p = d - \dim \mathcal{N}(y)$. Combining with $\mathcal{N}(y) \subseteq \ker K_n$ on $E_1 \cap E_2$ forces $\ker K_n = \mathcal{N}(y)$ and $\operatorname{rank} K_n = d - \dim \mathcal{N}(y)$. $\square$

---

### 3.2 Moment-Free VarDim Rank Stability on Balanced Boxes (Target 2b)

The key structural phenomenon making balanced-box rank stability hold cleanly in VarDim is that **the null sets of $\mu_K^\rho$ are completely independent of the ratio vector $\rho \in (0, \infty)^C$**!

#### Lemma 2.2 (Ratio-Invariance of Null Sets in Moment-Free VarDim NETSOR⊤) — **proved**

Let $\mathcal{P}$ be a moment-free VarDim NETSOR⊤ program of G-length $K$ with arbitrary transposes and Borel polynomially bounded nonlinearities $\varphi_k$. For every $k \in \{0, \dots, K\}$ and every pair of strictly positive ratio vectors $\rho_1, \rho_2 \in (0, \infty)^C$, the padded limit row laws $\mu_k^{\rho_1}$ and $\mu_k^{\rho_2}$ are **mutually absolutely continuous** ($\mu_k^{\rho_1} \sim \mu_k^{\rho_2}$). Moreover, for every step $k \in \{1, \dots, K\}$:
1. the population retained bases $S_{X, k}$ and $S_{U, k}$ and the truth value of "$q^*_k(\rho) = 0$" are **independent of $\rho \in (0, \infty)^C$**;
2. whenever $q^*_k(\rho) = 0$, the population regression vector $c^*_k$ is **independent of $\rho \in (0, \infty)^C$**.

**Proof.** Induction on $k$. Base $k = 0$: $\mu_0^\rho = \delta_{\emptyset}$ is independent of $\rho$. Assume $\mu_{k-1}^{\rho_1} \sim \mu_{k-1}^{\rho_2}$ for all $\rho_1, \rho_2 \in (0, \infty)^C$. At step $k$, every input in class $\mathrm{cls}(k)$ has the form $x_j^\rho(u) = \sigma_{\mathrm{cls}(k)}(\rho) \tilde\varphi_j(u)$ with the **same** strictly positive scalar $\sigma_{\mathrm{cls}(k)}(\rho) > 0$ and a fixed (ratio-free) Borel gate $\tilde\varphi_j$. Therefore, for any vector $c \in \mathbb{R}^{|S_{X,k}|}$,
$$x_k^\rho(u) = \sum_{a \in S_{X,k}} c_a x_a^\rho(u) \iff \tilde\varphi_k(u) = \sum_{a \in S_{X,k}} c_a \tilde\varphi_a(u).$$
Because $\mu_{k-1}^{\rho_1} \sim \mu_{k-1}^{\rho_2}$, this equality holds $\mu_{k-1}^{\rho_1}$-a.e. iff it holds $\mu_{k-1}^{\rho_2}$-a.e.! Consequently, $q^*_k(\rho) = 0$ holds at $\rho_1$ iff it holds at $\rho_2$, the retained basis $S_{X, k}$ is independent of $\rho$, and when $q^*_k(\rho) = 0$ the unique $c^*_k$ satisfying $\tilde\varphi_k = \sum_{a \in S_{X,k}} c^*_{k,a} \tilde\varphi_a$ a.e. is independent of $\rho$.
- If $q^*_k \equiv 0$: $\mu_k^\rho = (T_k)_* \mu_{k-1}^\rho$ for the ratio-independent linear map $T_k(u) = (u, \sum_{a \in S_{X,k}} c^*_{k,a} u_a)$, so $\mu_{k-1}^{\rho_1} \sim \mu_{k-1}^{\rho_2} \implies \mu_k^{\rho_1} \sim \mu_k^{\rho_2}$.
- If $q^*_k(\rho) > 0$ for all $\rho$: for every Borel $B \subset \mathbb{R}^k$, since $\mathcal{N}(a^*_{k,\rho}(u), q^*_k(\rho)) \sim \lambda$ for every $u$ and $\rho$, Tonelli gives $\mu_k^\rho(B) = 0 \iff \lambda(B_u) = 0$ for $\mu_{k-1}^\rho$-a.e. $u$. Since $\mu_{k-1}^{\rho_1} \sim \mu_{k-1}^{\rho_2}$, the condition is identical for $\rho_1$ and $\rho_2$, so $\mu_k^{\rho_1} \sim \mu_k^{\rho_2}$. $\square$

---

#### Theorem 2.3 (VarDim Borel Rank Stability and Zero Stability on Balanced Boxes) — **proved**

Let $\mathcal{P}$ be a moment-free VarDim NETSOR⊤ program of G-length $K$ with arbitrary transposes and Borel polynomially bounded nonlinearities $\varphi_k$. Fix a class $c \in C$ and a ratio bound $R \ge 1$. Write $\mu_{K, c}^\rho$ for the class-$c$ limit row law at $\rho \in (0, \infty)^C$; by Lemma 2.2, the null sets of $\mu_{K, c}^\rho$ are independent of $\rho$.
1. *(Uniform zero stability on $\mathcal{B}_R$)* For every $s \in \mathbb{N}$ there exists $C_0(\mathcal{P}, R, s) < \infty$, **independent of $f$**, such that for every Borel $f : \mathbb{R}^K \to [0, \infty)$ with $E_{\mu_{K, c}^\mathbf{1}}[f] = 0$ (equivalently $E_{\mu_{K, c}^\rho}[f] = 0$ for any/all $\rho > 0$) and every profile $n \in \mathcal{B}_R$:
   $$\mathbb{P}_n\bigl(\exists i \in [n_c],\; f(u_{c, i}) \neq 0\bigr) \le C_0(\mathcal{P}, R, s) (\min n)^{-s}.$$
2. *(Linear relation stability on $\mathcal{B}_R$)* For every Borel $y, y^1, \dots, y^d : \mathbb{R}^K \to \mathbb{R}$ and $b_1, \dots, b_d \in \mathbb{R}$ with $y = \sum_{j=1}^d b_j y^j$ $\mu_{K, c}^\mathbf{1}$-a.s., $\mathbb{P}_n(\exists i \in [n_c], y(u_{c, i}) \neq \sum_j b_j y^j(u_{c, i})) \le C_0(\mathcal{P}, R, s) (\min n)^{-s}$ for all $n \in \mathcal{B}_R$.
3. *(Matrix / Gram rank stability on $\mathcal{B}_R$)* For **every** Borel $y : \mathbb{R}^K \to \mathbb{R}^d$, the null space $\mathcal{N}(y) := \{v \in \mathbb{R}^d : v^\top y = 0 \;\mu_{K, c}^\rho\text{-a.s.}\}$ is **constant in $\rho \in (0, \infty)^C$** (and equals $\ker K^*(\rho)$ whenever $y \in L^2(\mu_{K, c}^\rho)$). Setting $K_n := \frac{1}{n_c}\sum_{i=1}^{n_c} y(u_{c, i}) y(u_{c, i})^\top$, for every $s \in \mathbb{N}$ there exists $C(\mathcal{P}, c, y, R, s) < \infty$ such that for all $n \in \mathcal{B}_R$:
   $$\mathbb{P}_n\Bigl(\ker K_n \neq \mathcal{N}(y) \;\text{ or }\; \operatorname{rank} K_n \neq d - \dim \mathcal{N}(y)\Bigr) \le C(\mathcal{P}, c, y, R, s) (\min n)^{-s}.$$
   Hence on any balanced schedule $(n_m) \subset \mathcal{B}_R$ with $\sum_m (\min n_m)^{-s} < \infty$ for some $s$, under every coupling, $\ker K_{n_m} = \mathcal{N}(y)$ and $\operatorname{rank} K_{n_m} = d - \dim \mathcal{N}(y)$ eventually almost surely.

**Proof.**
1. Fix $s \in \mathbb{N}$. For each $r \in B_R$, the local VarDim design `vardimDesign` at $r$ (`VardimRate/BorelLocal.lean`) satisfies `PrefixInvariant` along `ratioFilter C r`: hence there exist an open neighbourhood $O_r \ni r$, a constant $C_r < \infty$, and measurable events $\Omega_n^{(r)}$ on the resampled space such that for every positive profile $n$ with $r(n) \in O_r$, $\mathbb{P}_n((\Omega_n^{(r)})^c) \le C_r (\min n)^{-s}$ and `RestrictedAC` w.r.t. $\mu_K^r$ holds on $\Omega_n^{(r)}$ for all rows $i \in [n_c]$. By compactness of $B_R$, cover $B_R \subseteq \bigcup_{j=1}^m O_{r_j}$ and set $C_0 := \sum_{j=1}^m C_{r_j}$. Now let $f \ge 0$ be Borel with $E_{\mu_{K, c}^\mathbf{1}}[f] = 0$, and $B := \{u : f(u) \neq 0\}$. By Lemma 2.2, $\mu_{K, c}^{r_j}(B) = 0$ for every $j = 1, \dots, m$. For any $n \in \mathcal{B}_R$, pick $j$ with $r(n) \in O_{r_j}$; transferring from `resGen` to the executed class-$c$ rows gives $\mathbb{P}_n(\exists i \in [n_c], u_{c, i} \in B) \le \mathbb{P}_n((\Omega_n^{(r_j)})^c) + 0 \le C_{r_j} (\min n)^{-s} \le C_0 (\min n)^{-s}$.
2. Immediate from (1) applied to $f = |y - \sum_j b_j y^j|$.
3. By (1), $\mathcal{N}(y) \subseteq \ker K_n$ holds outside probability $C_0 (\min n)^{-s}$ uniformly on $\mathcal{B}_R$. For $\operatorname{rank} K_n \ge p := d - \dim \mathcal{N}(y)$ ($p \ge 1$): pick $M_0 \in \mathbb{N}$ such that $y_{M_0} := y \mathbf{1}\{\|y\| \le M_0\}$ satisfies $\mathcal{N}(y_{M_0}) = \mathcal{N}(y)$ under $\mu_{K, c}^\mathbf{1}$ — hence under $\mu_{K, c}^\rho$ for **all** $\rho \in (0, \infty)^C$ by Lemma 2.2! Let $W \in \mathbb{R}^{d \times p}$ be an orthonormal basis of $\mathcal{N}(y)^\perp$. By **G7** (`continuousOn_realLimit` in `VardimRate/BorelBox.lean`), every entry of $K^*_{M_0}(\rho) := E_{\mu_{K, c}^\rho}[y_{M_0} y_{M_0}^\top]$ is continuous in $\rho \in (0, \infty)^C$. Therefore $\rho \mapsto \lambda_{\min}(W^\top K^*_{M_0}(\rho) W)$ is continuous and strictly positive on the compact set $B_R$, so it attains a strictly positive minimum
   $$\lambda_{\min}^* := \min_{\rho \in B_R} \lambda_{\min}\bigl(W^\top K^*_{M_0}(\rho) W\bigr) > 0.$$
   By **G7** (`vardim_borel_balanced_rate`), $\mathbb{P}_n\bigl(\exists a, b \in [d],\; |(K_{n, M_0})_{ab} - K^*_{M_0}(r(n))_{ab}| \ge \frac{\lambda_{\min}^*}{2d}\bigr) \le C' (\min n)^{-s}$ uniformly for all $n \in \mathcal{B}_R$. On the complement, $W^\top K_n W \succeq W^\top K_{n, M_0} W$ has $\lambda_{\min}(W^\top K_n W) > \lambda_{\min}^* / 2 > 0$, forcing $\operatorname{rank} K_n \ge p$ and hence $\ker K_n = \mathcal{N}(y)$ and $\operatorname{rank} K_n = p$. $\square$

---

### 3.3 Role of Rank Stability in TP3, Rank-Free Routes, and NETSOR⊤⁺ Rank Stability (Target 2c)

1. **Where TP3 needs rank stability, and what the rank-free routes remove**:
   - *Place 1 (Moment-free NETSOR⊤)*: TP3 conditions $A$ on ALL earlier inputs $X, U$ via the Moore–Penrose pseudoinverses $(X^\top X)^+, (U^\top U)^+$, which are discontinuous if $\operatorname{rank}(X^\top X) > \operatorname{rank}(C^*)$. TP3 uses `lemma:rankStability` inside the induction to ensure $\ker(X^\top X) = \ker(C^*)$ eventually a.s.
     - **G1's population-basis route** removes rank stability as an external assumption: it selects the invertible population bases $S_X, S_U$ (ordinary continuous inverse!) and *proves* exact zero-pivot relations internally via **(5.2) Restricted AC**, yielding Theorem 2.1 / 2.3 as a *consequence* at every rate $O(n^{-s})$.
     - **G7's PL route** (`NoRank`) avoids matrix conditioning altogether in the feedback comparison (via `ClipMom` + frozen-program coupling).
   - *Place 2 (NETSOR⊤⁺ with moment feedback)*: TP3 assumes `assm:asRankStab` ($\operatorname{rank}\{h \in \mathcal{H}\} = \operatorname{rank}\{Z^h\}$ eventually a.s. for each matrix's input set $\mathcal{H}$) to prevent $(X^\top X)^+$ from blowing up at zero-pivot steps.
     - **For PL $\varphi, \psi$ and PL tests**: **G7 removes this need completely** (rank-free theorem `netsor_moment_master_joint_pl`, `vardim_feedback_*`).
     - **For linear-growth $\varphi$ + (H-cont) tests**: **Theorem 4.2 below removes this need completely** (even beyond PL!).
     - **For Borel tests (no continuity in positive-pivot coordinates)**: **No rank-free route can remove the zero-pivot obstruction!** G4 and Program Z* (C3) prove that genuinely stronger hypotheses at zero-pivot steps are mathematically necessary.

2. **Exact verdict on TP3's `assm:asRankStab`**:
   - **Implied by Target 1 hypotheses**: **YES** (at every rate $O(n^{-s})$, in both prefix and terminal forms — see Theorem 2.4(1) below).
   - **Sufficient for arbitrary Borel tests (with (H1))**: **NO — INSUFFICIENT**, even in the strongest prefix form at every $n \ge 1$ (**G4 / C2a**).
   - **Sufficient for (H1) + (H2)(b) tests**:
     - The **terminal** form (on the full final input set $\mathcal{H}$ of each matrix) is **STILL INSUFFICIENT** — refuted by **Program Z* (C3)**, which satisfies terminal `assm:asRankStab` identically at every $n \ge 2$!
     - The **prefix** form ($R_n = \bigcap_{k \in Z_0} \{x_k \in \mathrm{span}\{x_a : a \in S_{X,k}\}\}$, equivalently $\operatorname{rank}(\mathcal{H}_{\le k}) = \operatorname{rank}(Z^{\mathcal{H}_{\le k}})$ for every prefix $k$) is **EXACTLY SUFFICIENT** together with **(H1) + (H2)(b)** (**Theorem 1.3**)!

3. **Borel-$\varphi$ NETSOR⊤⁺ rank stability (with $\theta$-dependent coefficients)**:

#### Theorem 2.4 (NETSOR⊤⁺ Rank Stability — Constant and $\theta$-Dependent Coefficients) — **proved**

Let $\mathcal{P}$ be a square NETSOR⊤⁺ program satisfying the hypotheses of Theorem 1.1B (**H2(a'-red) + H1-comp**).
1. *(Derivation of prefix and terminal `assm:asRankStab` at rate $O(n^{-s})$)* For every matrix-orientation class $c$ and every prefix $k \le K$, letting $\mathcal{H}_{c, \le k} := \{x_a : a \le k, \mathrm{cls}(a) = c\}$ and $Z^{\mathcal{H}_{c, \le k}} := \{x_a^* : a \le k, \mathrm{cls}(a) = c\}$,
   $$\mathbb{P}\Bigl(\operatorname{rank}(\mathcal{H}_{c, \le k}) \neq \operatorname{rank}(Z^{\mathcal{H}_{c, \le k}})\Bigr) = O(n^{-s}) \qquad (\forall s \in \mathbb{N}).$$
   In particular, $\mathbb{P}(R_n^c) = O(n^{-s})$ for every $s$, and both prefix and terminal `assm:asRankStab` hold eventually a.s. under every coupling.
2. *(Exact finite-width $\theta$-dependent relations)* Let $y, y^1, \dots, y^d : \mathbb{R}^K \times \mathbb{R}^L \to \mathbb{R}$ be jointly Borel, and suppose there exist $r_0 > 0$, a $\mu_{P_K}$-null Borel set $N \subset \mathbb{R}^{|P_K|}$, and Borel functions $b_1, \dots, b_d : \bar B(\theta^*, r_0) \to \mathbb{R}$ such that
   $$\forall u_P \notin N, \quad \forall \theta \in \bar B(\theta^*, r_0), \qquad \widehat{y}(u_P; \theta) = \sum_{j=1}^d b_j(\theta) \widehat{y}^j(u_P; \theta).$$
   Then for every $s \in \mathbb{N}$,
   $$\mathbb{P}\Bigl(\exists i \in [n],\; y(u_i; \theta_n) \neq \sum_{j=1}^d b_j(\theta_n) y^j(u_i; \theta_n)\Bigr) = O(n^{-s}).$$
3. *(Gram matrix rank stability vs kernel drift)* Let $y = (y^1, \dots, y^d) : \mathbb{R}^K \times \mathbb{R}^L \to \mathbb{R}^d$ satisfy **(H1-comp)**, with $K_n := \frac{1}{n}\sum_{i=1}^n y(u_i; \theta_n) y(u_i; \theta_n)^\top$ and $K^* := E_{\mu_K}[y(\cdot; \theta^*) y(\cdot; \theta^*)^\top]$. Suppose every basis vector $v_a$ ($1 \le a \le r = \dim \ker K^*$) of $\ker K^*$ admits a Borel lift $v_a : \bar B(\theta^*, r_0) \to \mathbb{R}^d$ continuous at $\theta^*$ with $v_a(\theta^*) = v_a$ such that $v_a(\theta)^\top \widehat{y}(u_P; \theta) = 0$ for all $u_P \notin N$ ($\mu_{P_K}$-null) and all $\theta \in \bar B(\theta^*, r_0)$. Then for every $s \in \mathbb{N}$:
   $$\mathbb{P}\Bigl(\operatorname{rank} K_n \neq \operatorname{rank} K^* \;\text{ or }\; \ker K_n \neq \mathrm{span}\{v_1(\theta_n), \dots, v_r(\theta_n)\}\Bigr) = O(n^{-s}).$$
   *(In particular, under Corollary 1.1A (**H1 + H2(a)-uniform**), for any **parameter-free** Borel $y(u)$ we have constant $v_a(\theta) \equiv v_a$ and $\mathbb{P}(\ker K_n \neq \ker K^* \text{ or } \operatorname{rank} K_n \neq \operatorname{rank} K^*) = O(n^{-s})$! Whereas for G4 with $y = (g^1, g^2)$, $v_1(m) = (1 + m, -1)^\top$ gives $\operatorname{rank} K_n = 1 = \operatorname{rank} K^*$ identically while $\ker K_n = \mathrm{span}\{(1 + m_n, -1)^\top\} \neq \ker K^* = \mathrm{span}\{(1, -1)^\top\}$ a.s.!)*

**Proof.**
1. On $\Omega_{K, n}$ (from Theorem 1.1B, $\mathbb{P}(\Omega_{K, n}^c) = O(n^{-s})$), **(I2)** gives $x_m \in \mathrm{span}\{x_a : a \in S_{X, m}\}$ for every $m \in Z_{0, k}$ of class $c$, so $\operatorname{rank}(\mathcal{H}_{c, \le k}) \le |S_{c, \le k}| = \operatorname{rank}(Z^{\mathcal{H}_{c, \le k}})$ where $S_{c, \le k} := \{a \le k : \mathrm{cls}(a) = c, q^*_a > 0\}$. Conversely, the Gram matrix $\widehat{C}_{c, \le k}$ of $\{x_a : a \in S_{c, \le k}\}$ converges at rate $O(n^{-s})$ to the invertible population Gram matrix $C^*_{c, \le k}$ (by Lemma 1.1 + Lemma 1.2), so $\operatorname{rank}(\mathcal{H}_{c, \le k}) \ge |S_{c, \le k}|$ outside probability $O(n^{-s})$.
2. On $\Omega_{K, n} \cap \{\|\theta_n - \theta^*\| \le r_0\} \cap \{\forall i \in [n], u_{P_K, i} \notin N\}$ — whose complement has probability $\le \mathbb{P}(\Omega_{K, n}^c) + \mathbb{P}(\|\theta_n - \theta^*\| > r_0) + 0 = O(n^{-s})$ by **(I1)**, **(I3)**, **(I5)** — we have $u_i = \iota_K(\theta_n) u_{P_K, i}$ and hence $y(u_i; \theta_n) = \widehat{y}(u_{P_K, i}; \theta_n) = \sum_j b_j(\theta_n) \widehat{y}^j(u_{P_K, i}; \theta_n) = \sum_j b_j(\theta_n) y^j(u_i; \theta_n)$ for all $i \in [n]$.
3. By continuity of $v_a$ at $\theta^*$, choose $r_1 \in (0, r_0]$ such that $\{v_1(\theta), \dots, v_r(\theta)\}$ remains linearly independent (dimension $r$) for all $\theta \in \bar B(\theta^*, r_1)$. By (2), on $\Omega_{K, n} \cap \{\|\theta_n - \theta^*\| \le r_1\} \cap \{\forall i, u_{P_K, i} \notin N\}$, we have $\mathrm{span}\{v_1(\theta_n), \dots, v_r(\theta_n)\} \subseteq \ker K_n$. Conversely, since $y$ satisfies **(H1-comp)**, Lemma 1.1 + Lemma 1.2 give $K_n \to K^*$ at rate $O(n^{-s})$, so by Weyl's inequality on $W^\top K_n W$ ($W$ an orthonormal basis of $(\ker K^*)^\perp$), $\operatorname{rank} K_n \ge d - r$ outside probability $O(n^{-s})$. Combining the two gives $\dim \ker K_n = r$, hence $\ker K_n = \mathrm{span}\{v_1(\theta_n), \dots, v_r(\theta_n)\}$ and $\operatorname{rank} K_n = d - r = \operatorname{rank} K^*$. $\square$

---

## 4. Target 1(e) & Target 3: VarDim with Moment Feedback on Balanced Boxes

For a VarDim NETSOR⊤⁺ program $\mathcal{P}$ and a strictly positive ratio vector $\rho \in (0, \infty)^C$, let $\mu_K^\rho$, $\theta^*(\rho) \in \mathbb{R}^L$, and $\mathrm{realLimit}(\rho, c, f) := E_{\mu_{K, c}^\rho}[f(\cdot; \theta^*(\rho))]$ be defined by the population recursion of §0.2 at $\rho$. Note that all three are positively homogeneous of degree $0$ in $\rho$: replacing $\rho$ by $\rho / \min \rho$ leaves $\sigma_{\mathrm{cls}(k)}(\rho)$ and $\gamma_k(\rho)$ unchanged. Write **(H1)$_\rho$**, **(H2)(a)$_\rho$**, **(H2)(a'-red)$_\rho$**, and **(H1-comp)$_\rho$** for the corresponding hypotheses evaluated at $(\mu^\rho, \theta^*(\rho))$.

### Theorem 3.1 (Local VarDim Borel Feedback Theorem and Ratio-Convergent Schedules) — **proved**

Fix a single ratio vector $\rho \in (0, \infty)^C$, and assume $\mathcal{P}$ satisfies **(H2)(a'-red)$_\rho$** at every $k \in Z_0(\rho)$ and **(H1-comp)$_\rho$** for every $\varphi_k, \psi_\ell$ (in particular, this holds under **(H1)$_\rho$ + (H2)(a)$_\rho$**), with scalar maps $\Phi_\ell$ continuous at $\theta^*_{<\ell}(\rho)$.
1. *(Local uniform tail around $\rho / \min \rho$)* For every class $c \in C$, every test $f : \mathbb{R}^K \times \mathbb{R}^L \to \mathbb{R}$ satisfying **(H1-comp)$_\rho$** (reading only class-$c$ coordinates of $u$), every $\varepsilon > 0$, and every $s \in \mathbb{N}$, there exist an open neighbourhood $U \ni \rho / \min \rho$ and a constant $K_0 < \infty$ such that for **every** positive profile $n \in \mathbb{N}_{>0}^C$ with $r(n) \in U$:
   $$\mathbb{P}_n\left(\left|\frac{1}{n_c} \sum_{i=1}^{n_c} f(u_{c, i}; \theta_n) - \mathrm{realLimit}(\rho, c, f)\right| \ge \varepsilon\right) \le K_0 (\min n)^{-s},$$
   and similarly $\mathbb{P}_n\bigl(|\theta_{n, \ell} - \theta^*_\ell(\rho)| \ge \varepsilon\bigr) \le K_0 (\min n)^{-s}$ for every $\ell \in \{1, \dots, L\}$.
2. *(Ratio-convergent schedules)* Let $(n_m)_{m \ge 1} \subset \mathbb{N}_{>0}^C$ and $w_m > 0$ satisfy $n_m(b) / w_m \to \rho_b$ for all $b \in C$ (requiring the hypotheses **only at the single limit ratio $\rho$**!). Then for every $\varepsilon > 0$ and every $s \in \mathbb{N}$, there exists $K_1 < \infty$ such that eventually in $m$,
   $$\mathbb{P}_{n_m}\left(\left|\frac{1}{n_m(c)} \sum_{i=1}^{n_m(c)} f(u_{c, i}; \theta_{n_m}) - \mathrm{realLimit}(\rho, c, f)\right| \ge \varepsilon\right) \le K_1 w_m^{-s}, \qquad \mathbb{P}_{n_m}\bigl(|\theta_{n_m} - \theta^*(\rho)| \ge \varepsilon\bigr) \le K_1 w_m^{-s}.$$
   Hence convergence holds in probability whenever $w_m \to \infty$, and almost surely under every coupling whenever $\sum_{m=1}^\infty w_m^{-s} < \infty$ for some $s \in \mathbb{N}$.

**Proof.**
1. Embed the VarDim execution at profile $n$ into the square padded array of outer width $N = \max_b n_b$ with window $r(b) = n_b$ for class $b \in C$, scales $\sigma_a(\rho) = \sqrt{\rho_{c_{\mathrm{in}}(a)} / \rho_{d(m_a)}}$, and weights $\omega_n(a) := \sigma_a(\rho)^{-1} \sqrt{N / n_{d(m_a)}}$ (identical to `vardimDesign` in `VardimRate/BorelLocal.lean`). For each moment instruction $\theta_{n, \ell}$ of class $c_\ell$, define its padded version via $\mathrm{winAvg}_{n_{c_\ell}}(\psi_\ell(\mathrm{mask}_{c_\ell}(u_i); \theta_{n, <\ell}))$. Because every G-var input $X_k(i)$ is masked to $0$ for $i \ge n_{c_{\mathrm{in}}(k)}$ and every moment averages only over $i < n_{c_\ell}$, the padded rows on $i < n_c$ and padded scalars $\widetilde{\theta}_n$ coincide entry-by-entry with the executed VarDim rows $u_{c, i}$ and scalars $\theta_n$, and `GenX.resampleGen_law` applies verbatim.

   Run the induction of Theorem 1.1B along the filter $\mathcal{F} := \mathrm{ratioFilter}(C, \rho / \min \rho)$ (preimage of $\mathcal{N}(\rho / \min \rho)$ under $n \mapsto r(n)$), replacing the full average $\frac{1}{n}\sum_{i=1}^n$ by window averages $\mathrm{winAvg}_{n_o}$ over each class window $o \in C$ (`Design.Adm o g`), and replacing $n^{-s}$ by $(\min n)^{-s}$.
   - Along $\mathcal{F}$, `localLimits` (`BorelLocal.lean`) gives $\kappa_a(n) = \omega_n(\mathrm{cls}(a))^2 n_{c_{\mathrm{in}}(a)} / N \to 1$, cross scale $\omega_n(\mathrm{cls}(k)) \omega_n(\mathrm{opp}(k)) n_{c_{\mathrm{in}}(k)} / N \to \gamma_k(\rho)$, and $N \le K_{\mathrm{w}} n_{c_{\mathrm{out}}(k)}$ eventually.
   - At $q^*_k(\rho) = 0$: on $\Omega_{k, n} := \Omega_{k-1, n} \cap \{\|\theta_{n, k} - \theta^*_k(\rho)\| \le r_k\} \cap \{\forall i < N, u_{P_{k-1}, i} \notin N_k\}$, for $i < n_{c_{\mathrm{in}}(k)}$ we have $\tilde x_k(u_i; \theta_{n, k}) = \sum_{a \in S_{X,k}} c_{k,a}(\theta_{n, k}) \tilde x_a(u_i; \theta_{n, k})$, and multiplying by the common window-and-weight factor $\mathbf{1}\{i < n_{c_{\mathrm{in}}(k)}\} \omega_n(\mathrm{cls}(k))$ (identical for all $a \in S_{X,k}$ since $\mathrm{cls}(a) = \mathrm{cls}(k)$!) gives $X_k = \sum_{a \in S_{X,k}} c_{k,a}(\theta_{n, k}) X_a$ on **all $N$ coordinates**! Hence `resGen_zero_innovation` yields $G_k = \sum_{a \in S_{X,k}} c_{k,a}(\theta_{n, k}) G_a$ on all $N$ coordinates.
   - At $q^*_k(\rho) > 0$: as in `EventSucc.lean`, every same-class inner product $\frac{1}{N} X_a^\top X_b$ equals $\kappa_a(n) \cdot \mathrm{winAvg}_{n_{c_{\mathrm{in}}(a)}}(x_a x_b)$, the opposite-class fourth moment $\frac{1}{N}\sum_{i=1}^N \|U_{n,i}\|_2^4$ equals $\kappa_U(n)^2 \frac{N}{n_{c_{\mathrm{out}}(k)}} \mathrm{winAvg}_{n_{c_{\mathrm{out}}(k)}}(P_4)$, and every cross inner product scales to $\gamma_k(\rho)$. Lemma 1.2 (along $\mathcal{F}$ with $r_z = n_o \ge \min n$) yields $O((\min n)^{-s})$ concentration for all seeds; the structural event gives $(P_{U_n})_{ii} \le \min(1/2, J_0 / \sqrt{N})$ for all $i \in [N]$ (for $i \ge n_{c_{\mathrm{out}}(k)}$, $(P_{U_n})_{ii} = 0$); `RestrictedAC` propagates for all $i \in [N]$; for a window-$o$ admissible test $f$:
     - if $o \neq c_{\mathrm{out}}(k)$, $f$ ignores coordinate $k$ so the deviation reduces directly to $k - 1$ (`rate_succ_off`);
     - if $o = c_{\mathrm{out}}(k)$, `smoothStar` $F_*$ is admissible for $o$, Lemma 1.4 + Lemma 1.1 handle the smoothing drift (including the Stein-input parameter-mismatch term!), and `cond_fluct_le` gives $O(n_o^{-s}) = O((\min n)^{-s})$.
   - Scalar propagation (Step 3) applies Lemma 1.2 on each moment's class window $n_{c_\ell} \ge \min n$.
   Unpacking "eventually along $\mathrm{ratioFilter}(C, \rho / \min \rho)$" yields an open neighbourhood $U \ni \rho / \min \rho$ and constant $K_0 < \infty$ as stated.
2. Since $n_m(b) / w_m \to \rho_b > 0$, eventually $r(n_m) \in U$ and $\min n_m \ge \frac{1}{2}(\min_b \rho_b) w_m$, so (1) gives $K_0 (\min n_m)^{-s} \le K_1 w_m^{-s}$ eventually; taking $s = 1$ gives convergence in probability as $w_m \to \infty$, and Borel–Cantelli gives a.s. convergence under every coupling when $\sum w_m^{-s} < \infty$. $\square$

---

### Theorem 3.2 (Uniform Balanced-Box VarDim Feedback Theorem, Continuity of $\theta^*(\rho)$, and Modes) — **proved**

Fix a ratio bound $R \ge 1$. Assume that at **every** ratio $r \in B_R$, the VarDim NETSOR⊤⁺ program $\mathcal{P}$ satisfies **(H2)(a'-red)$_r$** and **(H1-comp)$_r$** for every $\varphi_k, \psi_\ell$ (e.g., **(H1)$_r$ + (H2)(a)$_r$** at every $r \in B_R$), and $\Phi_\ell$ is continuous at $\theta^*_{<\ell}(r)$. Let $c \in C$, and let $f : \mathbb{R}^K \times \mathbb{R}^L \to \mathbb{R}$ be a class-$c$ test satisfying **(H1-comp)$_r$** for every $r \in B_R$. Then:
1. *(Automatic continuity of limit scalars and limits)* Both $r \mapsto \theta^*(r)$ and $r \mapsto \mathrm{realLimit}(r, c, f)$ are **continuous on $B_R$** (hence $\rho \mapsto \theta^*(\rho)$ and $\rho \mapsto \mathrm{realLimit}(\rho, c, f)$ are continuous on the cone $\{\rho \in (0, \infty)^C : \rho / \min \rho \in B_R\}$).
2. *(Uniform moving-centre tails on the balanced box $\mathcal{B}_R$)* For every $\varepsilon > 0$ and every $s \in \mathbb{N}$, there exists $K = K(\mathcal{P}, c, f, R, \varepsilon, s) < \infty$ such that for **every** $n \in \mathcal{B}_R$:
   $$\mathbb{P}_n\left(\left|\frac{1}{n_c} \sum_{i=1}^{n_c} f(u_{c, i}; \theta_n) - \mathrm{realLimit}\bigl(r(n), c, f\bigr)\right| \ge \varepsilon\right) \le K (\min n)^{-s},$$
   $$\mathbb{P}_n\Bigl(\bigl\|\theta_n - \theta^*(r(n))\bigr\| \ge \varepsilon\Bigr) \le K (\min n)^{-s}.$$
3. *(Almost sure tracking on summable schedules)* For every schedule $(n_m)_{m \ge 1} \subset \mathcal{B}_R$ with $\sum_{m=1}^\infty (\min n_m)^{-s} < \infty$ for some $s \in \mathbb{N}$ and every coupling of widths, almost surely $\frac{1}{n_m(c)} \sum_{i=1}^{n_m(c)} f(u_{c, i}; \theta_{n_m}) - \mathrm{realLimit}(r(n_m), c, f) \to 0$ and $\theta_{n_m} - \theta^*(r(n_m)) \to 0$.
4. *(VarDim feedback modes along ratio-convergent schedules)* Let $n_m(b) / w_m \to \rho_b > 0$ with $w_m \to \infty$ (only requiring hypotheses at $\rho$!). At every profile $n$, the class rows are jointly invariant under $\prod_{b \in C} S_{n_b}$ (hence exchangeable within each class $c$, with $\theta_n$ invariant). For bounded admitted tests (requiring only local poly boundedness in $\theta$), all modes hold (including setwise convergence of each class-$c$ row's law to $\mu_{K, c}^\rho$ under **(H1)$_\rho$ + (H2)(a)$_\rho$**, and joint convergence in law of any fixed $r_b$ distinct rows per class $b$ to $\bigotimes_{b \in C} (\mu_{K, b}^\rho)^{\otimes r_b}$). Under **global polynomial boundedness in $(u, \theta)$** of all $\varphi_k, \psi_\ell, \Phi_\ell, f$, the empirical envelope moments $\sup_{n \in \mathcal{B}_R} E_n[Y_{n, c, p}^q] < \infty$ are uniformly bounded on $\mathcal{B}_R$, yielding $L^r$ convergence (every finite $r \ge 1$), uniform single-row mean convergence, conditional $L^1$ convergence, and (when $\sum w_m^{-s} < \infty$ for some $s$) conditional a.s. convergence under every coupling.

**Proof.**
1. Apply the two-tail comparison argument of `VardimRate/BorelBox.lean` (`abs_sub_lt_of_tails`, `exists_profile_near`) directly to the $\rho$-independent finite-width random variables $X_n := \frac{1}{n_c}\sum_{i=1}^{n_c} f(u_{c,i}; \theta_n)$ (with centre $L(r) := \mathrm{realLimit}(r, c, f)$) and $X_n := \theta_{n, \ell}$ (with centre $L(r) := \theta^*_\ell(r)$). Fix $r \in B_R$ and $\varepsilon > 0$. By Theorem 3.1(1) at $r$ with tolerance $\varepsilon / 2$ and order $s = 1$, there exist an open neighbourhood $U \ni r$ and $K \ge 0$ with $\mathbb{P}_n(|X_n - L(r)| \ge \varepsilon/2) \le K (\min n)^{-1}$ for all $n$ with $r(n) \in U$. For any $r' \in U \cap B_R$, Theorem 3.1(1) at $r'$ with $(\varepsilon/2, s = 1)$ gives an open neighbourhood $U' \ni r'$ and $K' \ge 0$ with $\mathbb{P}_n(|X_n - L(r')| \ge \varepsilon/2) \le K' (\min n)^{-1}$ for $r(n) \in U'$. Consider the profiles $n_j(b) := \lceil j r'_b \rceil$ ($j \ge 1$): since $r'_b \ge 1$ for all $b$ and $r'_{b_0} = 1$ for some $b_0$, we have $\min n_j = j$ and $r(n_j) \to r'$ as $j \to \infty$. Pick $j > K + K'$ large enough that $r(n_j) \in U \cap U'$. Then
   $$\mathbb{P}_{n_j}(|X_{n_j} - L(r)| \ge \varepsilon/2) + \mathbb{P}_{n_j}(|X_{n_j} - L(r')| \ge \varepsilon/2) \le \frac{K + K'}{j} < 1,$$
   so there exists an outcome where both deviations are $< \varepsilon/2$, forcing $|L(r') - L(r)| < \varepsilon$. Thus $L$ is continuous on $B_R$.
2. Fix $\varepsilon > 0$, $s \in \mathbb{N}$. For each $r \in B_R$: by (1) pick an open $V_r \ni r$ with $|L(r') - L(r)| < \varepsilon/2$ for all $r' \in V_r \cap B_R$, and by Theorem 3.1(1) pick an open $U_r \ni r$ and $K_r \ge 0$ with $\mathbb{P}_n(|X_n - L(r)| \ge \varepsilon/2) \le K_r (\min n)^{-s}$ for all $n$ with $r(n) \in U_r$. On the open neighbourhood $O_r := V_r \cap U_r$ of $r$, whenever $n \in \mathcal{B}_R$ has $r(n) \in O_r$, the triangle inequality yields $\mathbb{P}_n(|X_n - L(r(n))| \ge \varepsilon) \le \mathbb{P}_n(|X_n - L(r)| \ge \varepsilon/2) \le K_r (\min n)^{-s}$. By compactness of $B_R$, extract a finite subcover $B_R \subseteq \bigcup_{j=1}^m O_{r_j}$ and set $K := \sum_{j=1}^m K_{r_j}$.
3. Immediate from (2) and Borel–Cantelli.
4. For any tuple of permutations $\pi = (\pi_b)_{b \in C} \in \prod_{b \in C} S_{n_b}$, conjugating $A_m \mapsto P_{\pi_{c(m)}} A_m P_{\pi_{d(m)}}^\top$ preserves the i.i.d. Gaussian law of $(A_1, \dots, A_M)$, permutes every class-$b$ vector by $P_{\pi_b}$, and leaves every class-$b$ moment $\theta_{n, \ell}$ invariant. Under global polynomial boundedness in $(u, \theta)$, on $\mathcal{B}_R$ each $n_{c(m)} \times n_{d(m)}$ matrix $A_m$ (entries $\mathcal{N}(0, 1/n_{d(m)})$) satisfies $\mathbb{P}(\|A_m\|_{\mathrm{op}} > C_R + t) \le C' e^{-c (\min n) t^2}$ (since $n_{c(m)} / n_{d(m)} \le R$), so the operator-norm polynomial growth induction + `MeasurablePoly` truncation of Theorem 1.4 (using the uniform balanced-box rate of (2) for the smooth envelope $e_{c, p}(u; \theta) = (1 + \|u_c\| + \|\theta\|)^p$, with $L_n = (\min n)^{b_0}$) yields $\sup_{n \in \mathcal{B}_R} E_n[Y_{n, c, p}^q] < \infty$ for every $p, q \in \mathbb{N}$! The exact arguments of Theorem 1.4 then yield every listed mode (with multi-class U-statistic error $O(1/\min n_m)$ for joint convergence in law across classes, and Cauchy–Schwarz with tail order $2s$ for conditional a.s. convergence when $\sum w_m^{-s} < \infty$). $\square$

---

### Theorem 3.3 (Zero-Pivot Rigidity and VarDim Feedback Rank Stability on $B_R$) — **proved**

Assume **(H1)$_r$ + (H2)(a)$_r$** holds at every $r \in B_R$ (and $\Phi_\ell$ is continuous at $\theta^*_{<\ell}(r)$). Then:
1. For all $r_1, r_2 \in B_R$ and every $k \in \{0, \dots, K\}$, $\mu_k^{r_1} \sim \mu_k^{r_2}$ (mutually absolutely continuous). Moreover, for each step $k \in \{1, \dots, K\}$, either $q^*_k(r) > 0$ for **all** $r \in B_R$, or $q^*_k(r) = 0$ for **all** $r \in B_R$ with a single constant vector $c^*_k$ independent of $r \in B_R$.
2. Consequently, **zero stability** and **Gram rank stability** (Theorem 2.3) extend verbatim to the VarDim feedback program on $\mathcal{B}_R$ (for parameter-free Borel $f, y$, and for $\theta$-dependent relations as in Theorem 2.4).

**Proof.** Induction on $k$. Base $k = 0$: $\mu_0^r = \delta_\emptyset$. Assume $\mu_{k-1}^{r_1} \sim \mu_{k-1}^{r_2}$ for all $r_1, r_2 \in B_R$, and the retained bases $S_{X, k}, S_{U, k}$ are constant on $B_R$. By Theorem 3.2(1) applied to the prefix program of length $k - 1$, $r \mapsto \theta^*_k(r)$ and every entry of the population Gram matrix $G_k(r)$ of $\{x_a^*(\cdot; \theta^*_k(r)) : a \in S_{X,k} \cup \{k\}\}$ are continuous on $B_R$. Set $Z_k := \{r \in B_R : q^*_k(r) = 0\} = \{r \in B_R : \det G_k(r) = 0\}$.
- Since $r \mapsto \det G_k(r)$ is continuous on $B_R$, $Z_k$ is **closed** in $B_R$.
- Take any $r_0 \in Z_k$. By **(H2)(a)$_{r_0}$**, there exist $r_k > 0$ and a $\mu_{k-1}^{r_0}$-null Borel set $N_k$ such that for all $u \notin N_k$ and all $\theta \in \bar B(\theta^*_k(r_0), r_k)$, $\tilde\varphi_k(u; \theta) = \sum_{a \in S_{X,k}} c^*_{k,a}(r_0) \tilde\varphi_a(u; \theta)$. By continuity of $\theta^*_k(\cdot)$ at $r_0$, there is an open neighbourhood $V \ni r_0$ in $B_R$ such that $\theta^*_k(r) \in \bar B(\theta^*_k(r_0), r_k)$ for all $r \in V$. Since $\mu_{k-1}^r \sim \mu_{k-1}^{r_0}$, we have $\mu_{k-1}^r(N_k) = 0$, so $\tilde\varphi_k(u; \theta^*_k(r)) = \sum_{a \in S_{X,k}} c^*_{k,a}(r_0) \tilde\varphi_a(u; \theta^*_k(r))$ $\mu_{k-1}^r$-a.e., hence $q^*_k(r) = 0$ and $c^*_k(r) = c^*_k(r_0)$ for all $r \in V$. Thus $Z_k$ is also **open** in $B_R$ (and $c^*_k$ is locally constant on $Z_k$).
Because $B_R$ is path-connected, either $Z_k = \emptyset$ (so $q^*_k(r) > 0$ for all $r \in B_R$) or $Z_k = B_R$ (with $c^*_k$ constant on $B_R$). In both cases $\mu_k^{r_1} \sim \mu_k^{r_2}$ for all $r_1, r_2 \in B_R$ by the exact argument of Lemma 2.2. Part (2) then follows verbatim from the proof of Theorem 2.3 using Theorem 3.1–3.2. $\square$

---

### Counterexamples for VarDim Hypotheses (Target 1e / Target 3)

#### Counterexample C5 (Dropping balanced boxes when transposes occur — G7) — **refuted**
- **Program**: $C = \{0, 1\}$, profile $(n_0, n_1) = (N, N^2)$, $A$ is $N^2 \times N$ with i.i.d. $\mathcal{N}(0, 1/N)$ entries, moment-free. Instruction: $g^1 = A^\top \mathbf{1}_{N^2} \in \mathbb{R}^N$. Test: $f(u_1) = u_1$.
- **Computation**: $\frac{1}{N} \sum_{i=1}^N g^1_i = \frac{1}{N}\sum_{i=1}^N \sum_{j=1}^{N^2} A_{ji} \sim \mathcal{N}\bigl(0, \frac{1}{N^2} \cdot N \cdot N^2 \cdot \frac{1}{N}\bigr) = \mathcal{N}(0, 1)$ identically for every $N \ge 1$; it fails to converge to any deterministic limit in probability under every coupling.

#### Counterexample C6 (= Example V: Failure of **(H2)(a)$_r$** at a single critical ratio $r_0 \in B_R$ breaks continuity of $\mathrm{realLimit}$ and the balanced-box theorem) — **refuted**
- **Program**: $C = \{0, 1\}$, balanced box $R = 2$ (so $1 \le n_1 / n_0 \le 2$, ratio $\rho = n_1 / n_0 \in [1, 2]$). One matrix $A$ of shape $n_1 \times n_0$ with i.i.d. $\mathcal{N}(0, 1/n_0)$ entries.
  1. $h^1 = \mathbf{1}_{n_0}$ (class $0$), $g^1 = A \mathbf{1}_{n_0}$ (class $1$, $Z^1(\rho) \sim \mathcal{N}(0, 1)$, $q^*_1(\rho) = 1$).
  2. $h^2 = g^1$ (class $1$), $g^2 = A^\top g^1$ (class $0$, $Z^2(\rho) = \rho + \sqrt{\rho} N_2$, $q^*_2(\rho) = \rho > 0$).
  3. Moment (class $0$): $m_n = \frac{1}{n_0}\sum_{i=1}^{n_0} g^2_i = \frac{1}{n_0}\|A \mathbf{1}_{n_0}\|_2^2$ ($\theta^*(\rho) = E[Z^2(\rho)] = \rho$).
  4. $h^3_i = (m_n - \frac{3}{2}) g^2_i$ (class $0$), $g^3 = A h^3$ (class $1$).
  5. Test (class $1$): $f(u_1, u_3) := \mathbf{1}\{u_3 \neq 0\}$ (bounded, parameter-free, Borel).
- **Hypotheses checked**: Every $\varphi_k, \psi_\ell$ is smooth, globally PL, and satisfies **(H1)$_\rho$** at **every** $\rho \in [1, 2]$. At step $3$, $R^*_3(\rho) = (\rho - \frac{3}{2}) \sqrt{\rho} N_2$, so $q^*_3(\rho) = (\rho - \frac{3}{2})^2 \rho > 0$ for every $\rho \neq \frac{3}{2}$: hence **(H2)(a)$_\rho$** holds vacuously at **every** $\rho \in [1, 2] \setminus \{\frac{3}{2}\}$, failing **only** at the single point $\rho_0 = \frac{3}{2}$!
- **Computation**:
  - For $\rho \neq \frac{3}{2}$: $q^*_3(\rho) > 0$, so $Z^3(\rho)$ has a continuous Gaussian component and $\mathrm{realLimit}(\rho, 1, f) = \mathbb{P}(Z^3(\rho) \neq 0) = 1$.
  - At $\rho_0 = \frac{3}{2}$: $Z^{h^3} = 0$, $q^*_3(\frac{3}{2}) = 0$, $Z^3(\frac{3}{2}) = 0$, so $\mathrm{realLimit}(\frac{3}{2}, 1, f) = \mathbb{P}(0 \neq 0) = 0$.
  - Thus $\rho \mapsto \mathrm{realLimit}(\rho, 1, f)$ is **discontinuous** at $\rho_0 = \frac{3}{2}$!
  - Moreover, along the balanced profiles $(n_0, n_1) = (2k, 3k) \in \mathcal{B}_2$ (where $r(n) = (1, \frac{3}{2})$): $m_n = \frac{1}{2k}\sum_{j=1}^{3k} (g^1_j)^2 \sim \frac{1}{2k} \chi^2_{3k} \neq \frac{3}{2}$ a.s., and $g^2 = A^\top A \mathbf{1}_{2k} \notin \mathrm{span}(\mathbf{1}_{2k})$ a.s. (for $k \ge 1$), so $g^3 = (m_n - \frac{3}{2}) A g^2$ has all coordinates nonzero a.s.! Hence $\frac{1}{3k}\sum_{i=1}^{3k} f(g^1_i, g^3_i) = 1$ a.s., while $\mathrm{realLimit}(r(n), 1, f) = 0$!

#### Counterexample C7 (= Example V': Failure of **(H1)$_r$** at a single critical ratio $r_0 \in B_R$, with all $q^* > 0$ everywhere) — **refuted**
- **Program**: Same Steps 1–3 as C6 ($g^1 = A \mathbf{1}_{n_0}$, $g^2 = A^\top g^1$, $m_n = \frac{1}{n_0}\sum_{i=1}^{n_0} g^2_i \to \theta^*(\rho) = \rho$). No Step 4, so $q^*_1(\rho) = 1 > 0$ and $q^*_2(\rho) = \rho > 0$ for **all** $\rho \in [1, 2]$! Test: $f(u; \theta) := \mathbf{1}\{\theta > \frac{3}{2}\}$.
- **Hypotheses checked**: **(H2)(a)$_\rho$** holds vacuously everywhere on $[1, 2]$; **(H1)$_\rho$** holds at every $\rho \in [1, 2] \setminus \{\frac{3}{2}\}$, failing only at $\rho_0 = \frac{3}{2}$.
- **Computation**: At $(n_0, n_1) = (2k, 3k) \in \mathcal{B}_2$, $m_n \sim \frac{1}{2k}\chi^2_{3k}$, so $\sqrt{k}(m_n - \frac{3}{2}) \xrightarrow{d} \mathcal{N}(0, \frac{3}{2})$ by CLT; thus $\frac{1}{n_1}\sum_i f(g^1_i; m_n) = \mathbf{1}\{m_n > \frac{3}{2}\} \xrightarrow{d} \mathrm{Bernoulli}(1/2)$, failing to converge in probability to $\mathrm{realLimit}(\frac{3}{2}, 1, f) = 0$.

---

## 5. Next Most Valuable True Generalisations

Beyond Targets 1–3, the two most valuable true generalisations complete both remaining axes of the master theorem: **(A)** extending **G2** (controlled growth $\exp(B\|u\|^\beta)$, $\beta < 2$, and **unbalanced** forward VarDim!) to moment feedback; and **(B)** removing **all** rank-stability and **(H2)(a)** hypotheses for **non-PL** (even discontinuous-at-null-sets!) nonlinearities of linear growth with arbitrary transposes. We state and prove both in full.

### Generalisation A — Theorem 4.1 (Controlled Class $\mathcal{C}$ NETSOR⊤⁺ with Moment Feedback, Square and Unbalanced Forward VarDim) — **proved**

Call $F : \mathbb{R}^d \times \mathbb{R}^l \to \mathbb{R}$ **locally uniformly controlled at $\theta^*$** if there exist $r_0 > 0, A, B \ge 0, \beta \in [0, 2)$ such that $|F(u; \theta)| \le A \exp(B \|u\|^\beta)$ for all $u \in \mathbb{R}^d$ and $\theta \in \bar B(\theta^*, r_0)$. Say $F$ satisfies **(H1-ctrl)** at $(\nu, \theta^*)$ if $F$ is locally uniformly controlled at $\theta^*$ and there exist $r_0 > 0, A, B \ge 0, \beta \in [0, 2)$, a $\nu$-null Borel set $N_F$, and Borel $D_r : \mathbb{R}^d \to [0, \infty)$ ($0 < r \le r_0$) with $D_r(u) \le A \exp(B \|u\|^\beta)$ uniformly in $r \le r_0$, $|F(u; \theta) - F(u; \theta^*)| \le D_r(u)$ for $u \notin N_F$ and $\theta \in \bar B(\theta^*, r)$, and $E_\nu[D_r] \to 0$ as $r \downarrow 0$.

Let $\mathcal{P}$ be a square or VarDim NETSOR⊤⁺ program in which **each matrix $A_m$ is used in one orientation only** (`OneOrientation`, so $S_{U, k} = \emptyset$ at every step $k$). Then the limit $(\theta^*, \mu_K)$ is **ratio-free** (independent of $\rho \in (0, \infty)^C$) and $\mu_K$ is centered multivariate Gaussian. Assume:
1. **(H2)(a'-red)** holds at every $k \in Z_0$;
2. every $\varphi_k$ and $\psi_\ell$ satisfies **(H1-ctrl-comp)** (i.e., $\widehat{F}(u_P; \theta) := F(\iota(\theta) u_P; \theta)$ satisfies **(H1-ctrl)** at $(\mu_P, \theta^*)$), and every $\Phi_\ell$ is continuous at $\theta^*_{<\ell}$.

Then for every class $c \in C$, every test $f$ satisfying **(H1-ctrl-comp)**, every $\varepsilon > 0$, and every $s \in \mathbb{N}$, there exists $K = K(\mathcal{P}, c, f, \varepsilon, s) < \infty$ such that for **every positive width profile $n \in \mathbb{N}_{>0}^C$ (no balanced box needed!)**:
$$\mathbb{P}_n\left(\left|\frac{1}{n_c} \sum_{i=1}^{n_c} f(u_{c, i}; \theta_n) - E_{\mu_{K, c}}\bigl[f(\cdot; \theta^*)\bigr]\right| \ge \varepsilon\right) \le K (\min n)^{-s}, \qquad \mathbb{P}_n\bigl(\|\theta_n - \theta^*\| \ge \varepsilon\bigr) \le K (\min n)^{-s}.$$
Consequently:
- for square widths, almost sure convergence holds under every coupling;
- for VarDim, almost sure convergence holds under every coupling of any schedule $(n_m)$ with $\sum_m (\min n_m)^{-s} < \infty$, and uniform almost sure convergence holds on every polynomial-ratio sub-lattice $\{n \in \mathbb{N}_{>0}^C : \max_b n_b \le (\min n)^D\}$ (extending `vardim_controlled_as_poly_profiles` to moment feedback!).

*(With transposes, controlled tests are already refuted even moment-free by **G2** / P76 Prop 7.1.)*

**Proof.**
1. *Gaussian limit and controlled interpolation/algebra*: Since $S_{U, k} = \emptyset$ at every step $k$, there is no Stein correction ($d^*_k = 0$), every conditional mean $a^*_k(u) = \sum_{a \in S_{X,k}} c^*_{k,a} u_a$ is **linear** in $u$ and ratio-free (in VarDim with one orientation per matrix, $c_{\mathrm{in}}(k) = d(m_k)$, so $\sigma_{\mathrm{cls}(k)} \equiv 1$ for all $\rho$!). By induction on $k$, $\mu_k$ is centered Gaussian and ratio-free, so $E_{\mu_k}[\exp(C \|u\|^\beta)] < \infty$ for all $C > 0$ and $\beta < 2$. Hence Lemma 1.1 extends verbatim to **(H1-ctrl)**: $E_{\mu_k}[D_r^q] \le (E_{\mu_k}[D_r])^{1/2} (E_{\mu_k}[A^{2q-1} e^{(2q-1)B\|u\|^\beta}])^{1/2} \to 0$, and **(H1-ctrl)** is an $\mathbb{R}$-algebra (with $\beta = \max(\beta_1, \beta_2) < 2$).
2. *Unbalanced forward design*: As in `VardimRate/Borel.lean` (`vardim_controlled_forward_rate`), for one orientation per matrix we pad to $N = \max_b n_b$ with weights $\omega_n(\mathrm{cls}(k)) = \sqrt{N / n_{c_{\mathrm{in}}(k)}}$, giving $\kappa_a(n) = \omega_n(\mathrm{cls}(a))^2 n_{c_{\mathrm{in}}(a)} / N \equiv 1$ **identically** at every positive profile $n \in \mathbb{N}_{>0}^C$ (no filter $\mathcal{F}$ and no width bound $N \le K n_{c_{\mathrm{out}}}$ needed because $S_{U,k} = \emptyset$!).
3. *Induction step with $S_{U,k} = \emptyset$*:
   - Lemma 1.2 holds identically for **(H1-ctrl)** using `CtrlClass` tests.
   - At $q^*_k = 0$: identical to Theorem 1.1B.
   - At $q^*_k > 0$: because $S_{U,k} = \emptyset$, there is **no $U_n$, no $P_{U_n}$, no $P_4$, and no Stein-input parameter-mismatch term**! The conditional mean is purely $a_{n,i} = \sum_{a \in S_{X,k}} \hat c_{n,a} (\iota_{k-1}(\theta_{n,k}) u_{P_{k-1}, i})_a$ (linear in $u_{P_{k-1}, i}$!), and the conditional variance is $\sigma_{n,i}^2 \equiv s_n^2 \in [q^*_k/2, 2 q^*_k]$ (constant across $i$!).
     - Since $a^*_k(\iota_{k-1}^* u_P)$ is linear in $u_P$, for $|f(u_P, y)| \le A \exp(B(\|u_P\| + |y|)^\beta)$ ($\beta < 2$), `smoothStar` $F_*(u_P) = K_f(u_P; a^*_k(\iota_{k-1}^* u_P), \sqrt{q^*_k})$ stays in class $\mathcal{C}$ with the same $\beta < 2$.
     - By the exact differentiation-under-integral calculation of Lemma 1.4, on the structural event (where $|a_{n,i}|, |a^*_k(\iota_{k-1}^* u_{P_{k-1}, i})| \le C(1 + \|u_{P_{k-1}, i}\|)$),
       $$|K_f(u_{P_{k-1}, i}; a_{n,i}, s_n) - F_*(u_{P_{k-1}, i})| \le C'(\delta' + \rho(r)) (1 + \|u_{P_{k-1}, i}\|) \exp\bigl(B'(1 + \|u_{P_{k-1}, i}\|)^\beta\bigr),$$
       whose factor $(1 + \|u_P\|) \exp(B'(1 + \|u_P\|)^\beta)$ lies in class $\mathcal{C}$!
     - Conditional fluctuation uses `CtrlClass`'s `cond_fluct_le` (in fact standard i.i.d. Markov/Marcinkiewicz–Zygmund on $n_o \ge \min n$ independent rows since $P_{U_n} = 0$!).
   - Uniform a.s. convergence on $\{n : \max_b n_b \le (\min n)^D\}$ follows by taking $s = (D + 1)(|C| - 1) + 2$, since the number of profiles with $\min n = m$ and $\max n \le m^D$ is $\le |C| m^{D(|C|-1)}$ (exact counting lemma of `vardim_controlled_as_poly_profiles`). $\square$

---

### Generalisation B — Theorem 4.2 (Rank-Free Non-PL Master Theorem for Linear-Growth $\varphi$ under Joint $L^1$ Continuity) — **proved**

Say a jointly Borel map $F : \mathbb{R}^d \times \mathbb{R}^l \to \mathbb{R}$ satisfies **(H-cont)** of degree $p$ at $(\nu, \theta^*)$ if there exist $r_0 > 0, A \ge 0$, a $\nu$-null Borel set $N_F \subset \mathbb{R}^d$, and Borel $D_r : \mathbb{R}^d \to [0, \infty)$ ($0 < r \le r_0$) such that:
1. $|F(u; \theta)| \le A(1 + \|u\|)^p$ for all $u \in \mathbb{R}^d$ and $\theta \in \bar B(\theta^*, r_0)$;
2. $D_r(u) \le A(1 + \|u\|)^p$ for all $u$ and $r \in (0, r_0]$;
3. for all $u \notin N_F$, all $u'$ with $\|u' - u\| \le r$, and all $\theta \in \bar B(\theta^*, r)$, $|F(u'; \theta) - F(u; \theta^*)| \le D_r(u)$;
4. $\lim_{r \downarrow 0} E_\nu[D_r] = 0$.

*(Examples NOT covered by PL/G7: threshold activations $\mathbf{1}\{u > \theta\}$ and $\mathrm{sign}(u - \theta)$ when $\mu$ has no atom at $\theta^*$, piecewise-continuous bounded gates, and non-Lipschitz continuous functions such as $|u|^\alpha$ for $\alpha \in (0, 1)$!)*

Let $\mathcal{P}$ be a square (resp. VarDim on a balanced box $\mathcal{B}_R$) NETSOR⊤⁺ program with **arbitrary transposes** and **NO rank stability and NO (H2)(a) hypothesis**. Assume that at $\mu$ (resp. at every $r \in B_R$):
- every G-var nonlinearity $\varphi_k$ satisfies **(H-cont)** of **linear degree $p \le 1$**;
- every moment integrand $\psi_\ell$ satisfies **(H-cont)** of **quadratic degree $p \le 2$**;
- every scalar map $\Phi_\ell$ is continuous at $\theta^*_{<\ell}$.

Then for every test $f$ satisfying **(H-cont)** of quadratic degree $p \le 2$, every $\varepsilon > 0$, and every $s \in \mathbb{N}$:
- *(Square)* $\mathbb{P}\bigl(|\frac{1}{n}\sum_{i=1}^n f(u_i; \theta_n) - E_{\mu_K}[f(\cdot; \theta^*)]| \ge \varepsilon\bigr) \le C n^{-s}$ and $\mathbb{P}(\|\theta_n - \theta^*\| \ge \varepsilon) \le C n^{-s}$;
- *(VarDim on $\mathcal{B}_R$)* $r \mapsto \theta^*(r)$ and $r \mapsto \mathrm{realLimit}(r, c, f)$ are continuous on $B_R$, and uniformly for all $n \in \mathcal{B}_R$, $\mathbb{P}_n\bigl(|\frac{1}{n_c}\sum_{i=1}^{n_c} f(u_{c,i}; \theta_n) - \mathrm{realLimit}(r(n), c, f)| \ge \varepsilon\bigr) \le K (\min n)^{-s}$ and $\mathbb{P}_n(\|\theta_n - \theta^*(r(n))\| \ge \varepsilon) \le K (\min n)^{-s}$.

**Proof (Square; VarDim follows by replacing G1 with `vardim_borel_local_rate` at each $r \in B_R$ and applying `BorelBox.lean`'s two-tail continuity + compactness).**
Couple the feedback program $(u_i^{(k)}, \theta_{n, k})$ and the moment-free frozen-$\theta^*$ program $(\tilde u_i^{(k)}, \theta^*_k)$ on the **exact same** Gaussian matrices $A_1, \dots, A_M$. We prove by induction on $k \in \{0, \dots, K\}$:
- **(a)** $\forall \varepsilon > 0, \forall s \in \mathbb{N}$: $\mathbb{P}\bigl(\frac{1}{n}\sum_{i=1}^n \|u_i^{(k)} - \tilde u_i^{(k)}\|_2^2 \ge \varepsilon\bigr) = O(n^{-s})$;
- **(b)** $\forall \varepsilon > 0, \forall s \in \mathbb{N}$: $\mathbb{P}(\|\theta_{n, k+1} - \theta^*_{k+1}\| \ge \varepsilon) = O(n^{-s})$.

*Transfer Lemma (at step $k$ assuming (a)–(b)):* Let $G(u', u; \theta)$ be either $|F(u'; \theta) - F(u; \theta^*)|$ for $F$ satisfying **(H-cont)** of degree $p \le 2$, or $|x(u'; \theta) - x(u; \theta^*)|^2$ for $x$ satisfying **(H-cont)** of degree $p \le 1$. In both cases, there exist $C > 0$, $r_0 > 0$, a $\mu_k$-null Borel set $N$, and uniformly quadratically bounded Borel $E_r \ge 0$ ($E_{\mu_k}[E_r] \to 0$, using Lemma 1.1(1) for $D_r^2$ in the $p \le 1$ case) such that for all $u \notin N$ and $\theta \in \bar B(\theta^*, r_0)$:
- if $\|u' - u\| \le r$ and $\|\theta - \theta^*\| \le r$: $G(u', u; \theta) \le E_r(u)$;
- always: $G(u', u; \theta) \le C\bigl((1 + \|u\|)^2 + \|u' - u\|^2\bigr)$ (using $(1 + \|u'\|)^2 \le 2(1 + \|u\|)^2 + 2\|u' - u\|^2$).

Fix $\varepsilon > 0, s \in \mathbb{N}$. Choose $r \in (0, r_0]$ with $E_{\mu_k}[E_r] < \varepsilon / 4$. Let $M_4 := E_{\mu_k}[(1 + \|u\|)^4] + 1 < \infty$, and choose $\delta > 0$ such that $C \frac{\sqrt{\delta}}{r} \sqrt{M_4} + C \delta < \frac{\varepsilon}{4}$. Define the good event $\mathcal{E}_n$:
$$\|\theta_{n, k+1} - \theta^*_{k+1}\| \le r, \quad \frac{1}{n}\sum_{i=1}^n \|u_i^{(k)} - \tilde u_i^{(k)}\|_2^2 \le \delta, \quad \forall i \in [n],\; \tilde u_i^{(k)} \notin N,$$
$$\frac{1}{n}\sum_{i=1}^n E_r(\tilde u_i^{(k)}) \le E_{\mu_k}[E_r] + \frac{\varepsilon}{4} < \frac{\varepsilon}{2}, \qquad \frac{1}{n}\sum_{i=1}^n (1 + \|\tilde u_i^{(k)}\|)^4 \le M_4.$$
By IH (a)–(b), **Theorem 2.1(1)** (zero stability on the moment-free program $\tilde u$), and **G1** on $\tilde u$, we have $\mathbb{P}(\mathcal{E}_n^c) = O(n^{-s})$. On $\mathcal{E}_n$, splitting $G_r := \{i : \|u_i^{(k)} - \tilde u_i^{(k)}\| \le r\}$ and $B_r := [n] \setminus G_r$, Markov on rows gives $|B_r| / n \le \delta / r^2$, so Cauchy–Schwarz gives
$$\frac{1}{n}\sum_{i=1}^n G(u_i^{(k)}, \tilde u_i^{(k)}; \theta_{n, k+1}) \le \frac{1}{n}\sum_{i=1}^n E_r(\tilde u_i^{(k)}) + C \left(\frac{|B_r|}{n}\right)^{1/2} \left(\frac{1}{n}\sum_{i=1}^n (1 + \|\tilde u_i^{(k)}\|)^4\right)^{1/2} + C \frac{1}{n}\sum_{i=1}^n \|u_i^{(k)} - \tilde u_i^{(k)}\|_2^2$$
$$< \frac{\varepsilon}{2} + C \frac{\sqrt{\delta}}{r}\sqrt{M_4} + C \delta < \frac{3\varepsilon}{4} < \varepsilon.$$
Thus $\mathbb{P}\bigl(\frac{1}{n}\sum_i G(u_i^{(k)}, \tilde u_i^{(k)}; \theta_{n, k+1}) \ge \varepsilon\bigr) = O(n^{-s})$.

*Inductive step*:
- **G-var $k$**: On $\{\|A_{m_k}\|_{\mathrm{op}} \le 3\}$ (failure prob $\le C e^{-cn} = O(n^{-s})$), $\frac{1}{n}\|g^k - \tilde g^k\|_2^2 = \frac{1}{n}\|A_{m_k}^{\tau_k}(x_k - \tilde x_k)\|_2^2 \le 9 \cdot \frac{1}{n}\|x_k - \tilde x_k\|_2^2$. Applying the Transfer Lemma to $|x_k(u'; \theta) - x_k(u; \theta^*)|^2$ with tolerance $\varepsilon / 9$ propagates (a) to $k$.
- **Moments and tests**: For any $F$ of degree $p \le 2$ satisfying **(H-cont)**, the triangle inequality bounds $\bigl|\frac{1}{n}\sum_i F(u_i; \theta_n) - E_{\mu_k}[F(\cdot; \theta^*)]\bigr|$ by $\frac{1}{n}\sum_i |F(u_i; \theta_n) - F(\tilde u_i; \theta^*)|$ ($O(n^{-s})$ by the Transfer Lemma) plus $\bigl|\frac{1}{n}\sum_i F(\tilde u_i; \theta^*) - E_{\mu_k}[F(\cdot; \theta^*)]\bigr|$ ($O(n^{-s})$ by **G1** on $\tilde u$). Scalar maps propagate by continuity at $\theta^*$.

For VarDim on $\mathcal{B}_R$, at each $r \in B_R$ couple to the frozen-$\theta^*(r)$ program using `vardim_borel_local_rate` and Theorem 2.3(1) on a neighbourhood of $r$, with operator-norm event $\{\|A_{m_k}\|_{\mathrm{op}} \le C_R\}$ (failure prob $\le C e^{-c \min n}$); then `abs_sub_lt_of_tails` + compactness of $B_R$ (identical to Theorem 3.2(1)–(2)) yield continuity of $\theta^*(r), \mathrm{realLimit}(r, c, f)$ and uniform moving-centre tails on $\mathcal{B}_R$. $\square$

### What Remains **Open**
- **Rank-free non-PL **(H-cont)** with arbitrary polynomial degree $p > 1$ and transposes**: The proof of Theorem 4.2 extends immediately to arbitrary polynomial degree $p \in \mathbb{N}$ *provided* the executed feedback rows satisfy a uniform high-probability empirical $L^{2q}$ moment bound $\mathbb{P}(\frac{1}{n}\sum_i \|u_i\|^{2q} > M_q) = O(n^{-s})$ (analogous to `NoRank.master_of_momBdd` in G7). Establishing such a uniform empirical $L^{2q}$ moment bound without Lipschitz constants (`ClipMom`) and without rank stability remains **open**.

---

## 6. Summary Table and Lean 4 + Mathlib Formalisation Plan

### (i) Target → Status Summary

| Target / Claim | Precise Result | Status |
| :--- | :--- | :--- |
| **1.a** Square NETSOR⊤⁺ master rate under **(H1) + (H2)(a)-uniform** | Every-order tail $O(n^{-s})$ for all Borel poly-bounded tests satisfying **(H1)**, zero continuity in $u$ (Cor. 1.1A) | **proved** |
| **1.a** Unified composed theorem under **(H2)(a'-red) + (H1-comp)** | Every-order tail $O(n^{-s})$, subsuming Cor. 1.1A and $\theta$-varying zero-pivots like G4 even with matrix reuse (Thm 1.1B) | **proved** |
| **1.a** Candidate **(H2)(b)** as stated (and with terminal `assm:asRankStab`) | Fails on bounded parameter-free Borel test of a positive-pivot coordinate alone (Program Z* / C3) | **refuted** |
| **1.a** Event-restricted **(H1) + (H2)(b)** on prefix rank stability $R_n$ | Unconditional $O(n^{-s})$ on $R_n$; implies qualitative/quantitative prefix `assm:asRankStab` master theorem, sharpening P70 §7 (Thm 1.3) | **proved** |
| **1.a** Hybrid **(H2)(b)** without rank stability on non-reused matrices | Every-order tail $O(n^{-s})$ when inexact zero-pivot matrices are never reused (Thm 1.2) | **proved** |
| **1.b** Square modes (bounded tests / exchangeability / setwise / $r$-row iid law) | Holds under local polynomial boundedness in $\theta$ (Thm 1.4(1)) | **proved** |
| **1.b** Square modes ($L^r$, unbounded single-row means, conditional $L^1$/a.s.) | Refuted under local-only $\theta$-growth (C4: $E|g^2_i| = \infty$); **proved** under global polynomial boundedness in $(u, \theta)$ (Thm 1.4(2)) | **proved** (global) / **refuted** (local) |
| **1.c** Counterexamples for every kept hypothesis | C1, C1'', C2a (= G4), C2b, C3 (= Program Z*), C4, C5, C6, C7 (plus G2 for controlled+transposes) | **proved** (refutations) |
| **1.d** Limit identification with TP3's $Z$ (`eq:ExpectationPartialDer`) | Coincides identically with frozen-$\theta^*$ limit via `netsor_measurable_zdot_identification` / `integral_limLaw_eq_realLimit` (Prop. 1.5) | **proved** |
| **1.e & 3** VarDim Borel feedback: local, ratio schedules, continuity of $\theta^*(\rho)$, uniform balanced-box tails & modes | Local + ratio schedules need hypotheses only at $\rho$ (Thm 3.1); balanced box + automatic continuity of $\theta^*(\rho), \mathrm{realLimit}(\rho)$ + modes (Thm 3.2); zero-pivot rigidity on $B_R$ (Thm 3.3); refuted without balance (C5) or with single-point failure of (H2)(a)/(H1) on $B_R$ (C6, C7) | **proved** / **refuted** (dropping hypotheses) |
| **2.a** Moment-free square Borel rank & zero stability (`thm:rankstabilitymain`) | Zero stability & linear relations for arbitrary Borel $y$ (constant independent of $f, y$); Gram $\ker K_n = \ker K^*$, $\operatorname{rank} K_n = \operatorname{rank} K^*$ at rate $O(n^{-s})$ (Thm 2.1) | **proved** |
| **2.b** Moment-free VarDim Borel rank & zero stability on balanced boxes | Ratio-invariance $\mu_K^{\rho_1} \sim \mu_K^{\rho_2}$ (Lem. 2.2) + uniform $O((\min n)^{-s})$ zero/relation/Gram rank stability on $\mathcal{B}_R$ (Thm 2.3) | **proved** |
| **2.c** TP3's `assm:asRankStab` and Borel-$\varphi$ ⁺ rank stability | Implied at rate $O(n^{-s})$ by Thm 1.1B; insufficient for Borel tests (G4); terminal form insufficient with (H2)(b) (C3); prefix form exact & sufficient with (H1)+(H2)(b) (Thm 1.3); $\theta$-dependent exact relations & Gram stability (Thm 2.4) | **proved** |
| **Gen. A** Controlled ($\exp(B\|u\|^\beta), \beta < 2$) one-orientation NETSOR⊤⁺ | Every-order tail $O((\min n)^{-s})$, square AND **unbalanced** forward VarDim + poly-lattice a.s. (Thm 4.1) | **proved** |
| **Gen. B** Rank-free non-PL **(H-cont)** (linear $\varphi$, quadratic $\psi, f$) | Every-order tail $O((\min n)^{-s})$ with arbitrary transposes, NO rank/zero-pivot hypothesis, square & VarDim $\mathcal{B}_R$ (Thm 4.2) | **proved** |
| **Gen. B ($p > 1$)** Rank-free non-PL **(H-cont)** for degree $p > 1$ with transposes | Reduces to uniform empirical $L^{2q}$ moment bound without Lipschitz constants | **open** |

---

### (ii) Lean 4 + Mathlib Formalisation Plan

#### 1. Exact Changes to G1's Existing Lean Induction (`formal/TensorEngine/Proofs/Programs/Measurable/`)

| Existing Module / Step in G1 | What Changes for NETSOR⊤⁺ (Targets 1 & 3) |
| :--- | :--- |
| **`Design.lean`** | Extend `Design` with scalar counts `l : ℕ → ℕ`, measurable scalar maps `Θ z k : (Fin (D.N z) → Fin k → ℝ) → Fin (l k) → ℝ` (built from `winAvg` moments + scalar maps $\Phi_\ell$), limit scalars `θStar k : Fin (l k) → ℝ`, and `weighted` reading `inp σ φ k a (G i) (Θ z k G)`. `D.ip_xin` and `fourth_opp` stay algebraically unchanged. |
| **`Invariant.lean`** (`PrefixInvariant`) | Replace the bare `(Ω, RestrictedAC on u, devEvent rate on u)` by the 5-tuple **(I1)–(I5)**: prefix events `Ω_z`, exact zero-pivot reduction `u_i = ι_k(Θ_z) u_{P,i}` and `x_m ∈ span(S_X)` on `Ω_z`, `RestrictedAC` on `u_P` w.r.t. `μ_P`, window-average rate for parameter-free Borel tests of `u_P`, and scalar rate `D.Rate (fun z => P (‖Θ z k - θStar k‖ ≥ ε))` (or $R_z$-restricted for Thm 1.3). |
| **`ZeroInnovation.lean`** | Replace the fixed `relRes` zero-residual relation with the uniform-in-$\theta$ **(H2)(a)-uniform** / **(H2)(a'-red)** relation on `Ω_z ∩ {‖Θ_z - θStar‖ ≤ r_k} ∩ {∀ i, u_{P,i} ∉ N_k}`. The core algebraic lemma `resGen_zero_innovation` is **reused unchanged**! |
| **`EventSucc.lean`** (seed tests & structural event) | (1) **Drop `Nrel`** at positive-pivot steps — exact zero-pivot inclusion `x_m ∈ span(S_X)` is already carried by **(I2)** on `Ω_z`. (2) Route same-class Gram seeds `x_a x_b`, cross seeds `u_t x_a`, and fourth-moment seed `P₄ = (Σ x_t²)²` through `rate_of_paramControl` (Lemma 1.2) + algebra closure of **(H1-comp)** (Lemma 1.1). `exists_seed_tol`, `ip_xin_close`, `fourth_opp`, and `goodPrefix_of_seeds` are **reused unchanged**. |
| **`ACStep.lean`** (`restrictedAC_succ`) | **Unchanged** on `u_P`: conditional variance $\sigma_{n,i}^2 \ge q^*_k / 4 > 0$ does not depend on the drift $a_{n,i}$, so `resGen_restricted_ac_limLaw` applies verbatim. |
| **`Smoothing.lean`, `ParamError.lean`, `ParamEvent.lean`** | Upgrade `Smoothing.lean` to the global bound of **Lemma 1.4** (retaining the $|a - a_*|^p$ factor, dropping any smallness restriction on $|a - a_*|$). In `ParamError.lean` / `ParamEvent.lean`, add the Stein-input parameter-mismatch term $\sum_{t \in S_U} d^*_t (\widehat{x}_t(u_{P,i}; \theta_n) - \widehat{x}_t(u_{P,i}; \theta^*))$ and zero-pivot drift $\sum_{a \in S_X} c^*_a ((\iota(\theta_n) - \iota^*) u_{P,i})_a$, bounded by fixed parameter-free prefix tests $G_0, G_r$ via Lemma 1.1. `CondFluct.lean` (`cond_fluct_le`) is **completely unchanged**. |
| **`RateSucc.lean`** | Keep `rate_succ_off`, `rate_succ_pos`, `rate_succ_zero` structurally identical on `u_P`; add `scalar_rate_succ` (Step 3) after `prefixInvariant_succ` to propagate **(I5)** across moments (via Lemma 1.2) and scalar maps $\Phi_\ell$ (via continuity at $\theta^*$). |

#### 2. Dependency-Ordered Lemma List (New & Extended Modules)

1. **`Programs/Measurable/RankStability.lean`** *(uses only G1 `PrefixInvariant`, `GenX.resampleGen_law`, Weyl's inequality)*
   - `zero_stability_of_prefixInvariant` (Thm 2.1(1), uniform constant $C_0(\mathcal{P}, s)$).
   - `linear_relation_stability` (Thm 2.1(2), TP3 `thm:rankstabilitymain`).
   - `trunc_nullSpace_stabilizes` + `gram_rank_stability_borel` (Thm 2.1(3), arbitrary Borel $y$).
2. **`VardimRate/BorelRankStability.lean`** *(uses G7 `vardim_borel_local_rate`, `vardim_borel_balanced_rate`, `continuousOn_realLimit`, compactness of $B_R$)*
   - `limLaw_equiv_of_pos_ratios` (Lemma 2.2: $\mu_k^{\rho_1} \sim \mu_k^{\rho_2}$).
   - `vardim_zero_stability_balanced` and `vardim_gram_rank_stability_balanced` (Thm 2.3).
3. **`Programs/Measurable/ParamControl.lean`** *(uses Mathlib Cauchy–Schwarz, Dominated Convergence, `RestrictedAC`)*
   - `ParamControl` (**H1**), `ZeroOscControl` (**H2(b)**), `ReducedExact` (**H2(a'-red)**), `CompParamControl` (**H1-comp**).
   - `tendsto_integral_pow_of_paramControl` (Lemma 1.1(1), $L^q$-interpolation).
   - `ParamControl.add`, `ParamControl.mul`, `ParamControl.poly` (Lemma 1.1(2), algebra closure).
   - `rate_of_paramControl` (Lemma 1.2, event-restricted parameter-to-frozen transfer).
   - `cutoff_of_zeroOsc` (Lemma 1.3, from **(H2)(b)** to **(H1-comp)** / random embeddings).
4. **`Programs/Measurable/GlobalSmoothing.lean`** *(uses Mathlib `hasDerivAt_integral_of_dominated_loc_of_deriv_le`)*
   - `global_poly_gaussian_smoothing` (Lemma 1.4, global bound with $|a - a_*|^p$).
5. **`Programs/Measurable/FeedbackDesign.lean` & `FeedbackInvariant.lean`** *(uses `GenX.resampleGen_law`, `ParamControl.lean`, `GlobalSmoothing.lean`, `CondFluct.lean`, `ACStep.lean`, `ZeroInnovation.lean`)*
   - `continuousAt_cZero_of_compParamControl` (Step 0: automatic continuity of $c_k(\theta)$ and $\iota_k(\theta)$ at $\theta^*$).
   - `feedbackInvariant_zero`, `feedback_scalar_succ`, `feedback_step_zero`, `feedback_step_pos`, `feedbackInvariant_all`.
   - `netsor_plus_borel_master_rate` (Thm 1.1B & Cor. 1.1A).
   - `netsor_plus_event_restricted_rate` (Thm 1.3, $R_n$-restricted induction).
   - `netsor_plus_hybrid_rate` (Thm 1.2, adding `dead_residual_empMoment_tendsto` for $L^{2q}$ vanishing of $g^m - \widehat{g}^m$).
   - `netsor_plus_zdot_identification` (Prop. 1.5, bridging directly to `netsor_measurable_zdot_identification`).
   - `netsor_plus_rank_stability` (Thm 2.4, deriving prefix/terminal `assm:asRankStab` and $\theta$-dependent exact relations).
6. **`ProgramsModes/FeedbackBorel.lean`** *(uses `FeedbackInvariant.lean`, G3 `ProgramsModes/Measurable.lean` & `MeasurablePoly.lean`)*
   - `feedback_gvarsT_exchangeable` (permutation invariance of moments + rows).
   - `feedback_sumSq_theta_le_poly` (joint $(S_k, T_{k+1})$ polynomial bound under global $(u, \theta)$ polynomial growth).
   - `feedback_polyRowMoments` (truncation with $L_n = n^{b_0}$).
   - `netsor_plus_borel_modes` (Thm 1.4: Part 1 bounded/setwise/$r$-row law; Part 2 full $L^r$, uniform single-row means, conditional $L^1$/a.s.).
7. **`VardimRate/BorelFeedbackLocal.lean` & `BorelFeedbackBox.lean`** *(uses `FeedbackInvariant.lean`, `VardimRate/BorelLocal.lean` `localLimits`, `VardimRate/BorelLimit.lean` `integral_limLaw_eq_realLimit`, `VardimRate/BorelBox.lean` `abs_sub_lt_of_tails`, `exists_profile_near`)*
   - `vardim_borel_feedback_local_rate` and `vardim_borel_feedback_ratio_tendsto` (Thm 3.1).
   - `continuousOn_thetaStar_and_realLimit`, `vardim_borel_feedback_balanced_rate`, `vardim_borel_feedback_balanced_as`, `vardim_borel_feedback_modes` (Thm 3.2).
   - `vardim_feedback_zero_rigidity` and `vardim_feedback_rank_stability` (Thm 3.3).
8. **`Programs/Measurable/CtrlFeedback.lean` & `VardimRate/CtrlFeedbackForward.lean`** *(uses `CtrlClass.lean`, `ControlledSmoothing.lean`, `VardimRate/Borel.lean` `vardim_controlled_as_poly_profiles`)*
   - `CtrlParamControl` (**H1-ctrl**), `ctrl_interpolation_algebra`, `netsor_plus_controlled_master_rate`, `vardim_controlled_feedback_forward_rate`, `vardim_controlled_feedback_as_poly_profiles` (Thm 4.1).
9. **`Programs/Measurable/FrozenCoupling.lean`** *(uses G1 `netsor_measurable_master_rate`, Thm 2.1(1) zero stability, G3 operator-norm tail, `VardimRate/BorelBox.lean`)*
   - `JointL1Cont` (**H-cont**), `frozen_coupling_transfer`, `netsor_plus_linear_rank_free_rate`, `vardim_linear_rank_free_balanced_rate` (Thm 4.2).
10. **`Programs/Measurable/FeedbackCounterexamples.lean`** *(uses Lemma 1.5 elementary constructions)*
    - `qLinearIndep_f0`, `borel_decoding_Tn`, `baire_borel_selector` (Lemma 1.5).
    - Formalised counterexamples C1, C1'', C2a (G4), C2b, C3 (Program Z*), C4, C5, C6, C7.


## Referee reports

# P446 referee reports (two native Opus referees, 2026-12-09)

## Referee A: Target 2 (§3) and the §0/§1 pieces it uses

| Item | Verdict |
|---|---|
| §0.2 recursion, μ_P ~ Lebesgue, μ_k = (ι*)_* μ_P | ACCEPT |
| Lemma 1.1, Lemma 1.2 | ACCEPT |
| Thm 2.1 (1) uniform zero stability, (2) rank stability, (3) Gram kernel/rank | ACCEPT |
| Lemma 2.2 (VarDim null-set ratio invariance) | ACCEPT WITH FIXES (state for Lean's object: per-class scales σc, σc' ≠ 0 and any θ, θ': limLaw equivalent, same retained sets, zero/positive pattern, zero-step c*; class law = mask pushforward of the joint law) |
| Thm 2.3 (VarDim balanced box) | ACCEPT WITH FIXES (the local PrefixEvent extraction is a new one-line lemma: `(prefixInvariant_all (vardimDesign …) …).event` + `mem_comap`) |
| Thm 2.4 (⁺ rank stability) | ACCEPT WITH FIXES, conditional on Thm 1.1B: ι_K's argument is the prefix-projected θ; define v_a(θ) outside the ball or intersect the event; the "parameter-free y" remark needs y polynomially bounded or truncation; (2) only transfers an assumed relation |
| §3.3 "asRankStab implied: YES" | REJECT for TP3's literal any-collection form. Counterexample: h¹ = 1, g¹ = A1, θ_n = mean g¹, h² = θ_n 1, g² = A h²: (H2)(a'-red), (H1-comp) hold; ℋ = {h²} has rank 1 a.s., Z^{h²} = 0 has rank 0. Only prefix and terminal forms are implied. |
| §3.3 "prefix form EXACTLY sufficient" | Overclaim: sufficient (Thm 1.3), no necessity; "Place 1" omits TP3's problem (B) (σ̊ = 0 with σ > 0) and `lemma:zerofunStability`; TP3 proves rank stability inside its NETSOR⊤ induction, never assumes it. |

Lean facts checked: RestrictedAC per row on the full row; Ω independent of the test; `prefixInvariant_all` for every Design; `GenX.resampleGen_law` is a whole-array law equality; `continuousOn_realLimit`, `vardim_borel_balanced_rate` exist as cited.

Safe to formalise: square ZeroStab (C independent of f, f Borel, no growth), relation corollary, GramStab; VarDim NullInvariance, local PrefixEvent extraction, box ZeroStab / GramStab; Lemmas 1.1, 1.2.

## Referee B: Sections 0, 1, 2, 4, 5

Main question: feedback does not break Gaussian conditioning (θ_{n,k} is a Borel function of G_{<k}; no circularity). P76's induction extends when every zero-pivot step is exact.

- Lemma 1.1, 1.2, 1.4, 1.5: ACCEPT (1.5(3): use Lusin–Souslin; bin-count alternative is a sketch).
- Lemma 1.3: ACCEPT WITH FIXES (δ ≤ min(r₀², 1) in the statement; delete inline "Wait:"; norm constant).
- Thm 1.1B: ACCEPT WITH FIXES: (1) leverage display √(nΣ‖U_j‖⁴) → √(Σ‖U_j‖⁴); (2) G_r omits cross terms Ψ₀ D̄_r^p, Ψ₀^p D̄_r, D̄_r W Ψ₀: redefine G_r as a fixed polynomially bounded function times (D̄_r + D̄_r^{p+1}); (3) state the hypothesis recursion ((H1-comp) for φ_k at (μ_{P_{k−1}}, θ*_k) with ι_{k−1}; c_k(θ*) = c*_k derived); (4) "strictly containing (H2)(b)" is wrong (C3 satisfies (H2)(b) not (H2)(a'-red)); true: given (H2)(a'-red), every (H2)(b) observable is (H1-comp). G4 correctly covered (1{u₁ ≠ u₂} composes to 1{θu₁ ≠ 0}, fails (H1-comp)).
- Cor 1.1A: ACCEPT (add Φ_ℓ continuous at θ*).
- Thm 1.3: ACCEPT WITH MINOR FIXES (write the seed and (I5') rates on R_{k−1}; R_n often null, then vacuous; drop "sharpening P70 (18)" unless checked).
- **Thm 1.2: REJECT.** Counterexample (A, B independent, no transposes): g¹ = A1, m = mean g¹, h² = 1 + m g¹, g² = A h² (inexact zero pivot, A never reused: dead); g³ = B1; h⁴ = 1 + (g² − g¹), g⁴ = B h⁴ (zero pivot, c* = 1); test 1{u₄ ≠ u₃}. g⁴ − g³ = m B(A g¹) ≠ 0 in every coordinate a.s.: average 1, limit 0. Root cause: (I2) needs Z_ex inputs exact at finite width; fails when they read u_dead. Repair: Z_ex inputs must not depend on dead coordinates (else they are dead), hypothesis 3 as an envelope in (u_dead, θ), full positive-step proof with dead coordinates.
- §2.1 "(H2)(b) succeeds iff no inexact zero pivot's matrix is reused": REJECT (only "if", after the repair).
- Thm 1.4 (modes): ACCEPT WITH FIXES (1 + ‖u_i‖ ≤ 2S; drop the Thm 1.2 branch).
- C1, C1'', C2a, C2b, C3, C4, C5, C6, C7: ACCEPT (numbers checked). Missing: (H1) failing on a nonlinearity (e.g. h² = 1{m ≠ 0}1, g² = Bh²), a scalar map discontinuous at θ*, cite G2 for super-polynomial growth.
- Prop 1.5: ACCEPT (tautological).
- Thm 3.1: ACCEPT WITH FIXES (proof is a sketch: write the window-average Lemma 1.2 along ratioFilter and the cross-scale seeds).
- Thm 3.2: ACCEPT WITH FIX ((4) says "hypotheses only at ρ" but uses the box sup; use Thm 3.1 along the schedule; operator-norm tail P(‖A‖ > 1 + √R + t) ≤ e^{−n_d t²/2}).
- Thm 3.3: part 1 ACCEPT; part 2 depends on §3.
- Thm 4.1: ACCEPT WITH FIXES (sketch: controlled Lemma 1.2, smoothing bound, profile-uniform constants).
- Thm 4.2: square ACCEPT (frozen-program coupling, ‖A‖_op ≤ 3, degree ≤ 1 φ, ≤ 2 ψ; consistent with the open NoRS gap); VarDim sketch.
- Open list incomplete: necessity of (H2)(a'-red)+(H1-comp); repaired Thm 1.2; feedback with transposes on unbalanced widths; Thm 4.2 for p > 1.

Safe to formalise: Lemmas 1.1–1.5 (1.3 fixed), Thm 1.1B with fixes, Cor 1.1A, Thm 1.3 (restricted to R_n), Thm 1.4 (1.1B / 1.1A branches), Prop 1.5, C1–C7, Thm 3.3 part 1, Thm 4.2 square.
Not safe: Thm 1.2, the "iff", Thms 3.1/3.2/4.1 and 4.2 VarDim (sketches), Thm 3.3 part 2 until §3, Thm 2.4 and §3.3 wording.
