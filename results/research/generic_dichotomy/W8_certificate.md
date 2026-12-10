# W8 — certificate (C), structure of (D1), decidability, in-law form

Standing assumptions (given, not re-proved): Lemma A, Theorem B (FRAMEWORK §3): on each connected component of the
good set Ω every limit scalar N and ρ̄ is real-analytic and NA holds on the whole component or fails on all of it.
Outside citations are from memory unless said; every one is flagged.

Notation. Stage scalars s_1, …, s_M = the quantities whose vanishing defines Ω, in program order (pivots, carrier
scales det D_j, normaliser energies, sign-read scalars, Muon Frobenius limits). Ω_i = good set after stage i (Ω_0 = U),
s_i analytic on Ω_{i−1}. **Ω^gen** := {c ∈ U : c ∈ Ω_{i−1} and s_i(c) ≠ 0 for all i}, with the program run in its
generic pattern (no stage scalar replaced by an exact 0). Ω^gen is open and ⊂ Ω. A component of Ω is *generic* if no
s_i is ≡ 0 on it; the generic components of Ω are exactly the components of Ω^gen (a component of Ω has constant
carrier pattern by Thm B; a generic one lies in Ω^gen because Ω only removes zeros of s_i ≢ 0, and it is maximal
connected in Ω^gen ⊂ Ω). Non-generic components run a different program (the zero scalar replaced by an exact 0), and a
certificate for them needs a D1 certificate for that scalar first (§3).

## 1. Verdict table

| Claim | Verdict | One line |
|---|---|---|
| C2: evaluation certificate (c* rational, enclosures of all s_i(c*) and N(c*) excluding 0) proves D2 on the component of Ω containing c* | **PROVED** (given Thm B) | c* ∈ Ω^gen by construction; identity theorem |
| C1: TP limit values of programs over the §1 primitives are computable reals with certified enclosures, at every c* where NA holds (nested form) | **PROVED** for the class 𝔓 of §2.1 (all listed primitives) | Darboux–Gaussian enclosures + Gaussian tail bound; halting by a.e. convergence (DCT), no a priori rate |
| Quadrature bounds that suffice | **PROVED** | tail T ≤ explicit; gap ≤ ∫ω_m dμ; rates O(h) for Lipschitz + affine kink arguments, h^{1/d} for polynomial kinks (Carbery–Wright, from memory) |
| C3: D2 is semi-decidable (r.e.) per generic component; N ≢ 0 on C ⇒ rational witness exists | **PROVED** relative to C1 | needs component identification by a chain of certified boxes: also r.e. |
| C(c): jet certificate at η = 0 (T3), nonzero jet of N, plus nonzero jets of the leading Gram determinants of every Cholesky stage ⇒ small-t ray in one generic component, D2 there | **PROVED** | pivots O(t): checkable condition = jets of Δ_j(t) = det Gram_j nonzero |
| Zero jet decides nothing | **PROVED one-way**; "flat nonzero N exists in engine class" **OPEN** | N = P(Z > 1/t) is flat and ≢ 0 (outside the class) |
| relu / sign: P450 levels 0/1/2 | cited, not re-proved | certify N ≢ 0 on the component of Ω meeting (0, t₀)η̂; one-way |
| One certificate buys D2 on one component only | **PROVED**; transfer across a wall **REFUTED** | N = E[relu(β+Z)relu(β−Z)]: ≡ 0 on β < 0, > 0 on β > 0 |
| "One component per sign pattern" | **REFUTED** in general (even along a line); **PROVED** when walls are hyperplanes in an analytic chart, and codim ≥ 2 sets do not disconnect | |
| D1 is co-r.e. (Π⁰₁); D2 is Σ⁰₁; dichotomy ⇒ D1 decidable iff r.e. | **PROVED** (relative to Thm B, C1, C3) | |
| Sound D1 certificate system (symmetry, Stokes / Gaussian IBP, rewrite, support, L²-dependence) | **PROVED sound**; complete **OPEN** | |
| D1 decidable for polynomial class (P448 Thm 3.1) | **PROVED** | symbolic Wick computation |
| D1 decidable for the engine's primitives | **OPEN**; for Richardson-complete classes undecidable (given, P450 T2 Thm 4.4) ⇒ no complete finite certificate there | engine must report "undetermined" |
| N ≡ 0 on C ⇔ N = 0 on a set of positive measure ⇔ N = 0 on a nonempty open set ⇔ all jets vanish at one point | **PROVED** | identity theorem |
| In-law dichotomy: P_c(ρ̄ = 0) = Σ_{e: ρ̄^e ≡ 0} p_e(c) off a closed null set; p_e analytic, > 0 | **PROVED** under (L1)–(L3) | Program G consistent (atom ½) |
| (L1) Γ ≻ 0 and (L2) c-free regime sets | **necessary** (examples) | arcsin ρ; moving boundary CE-3b type |

## 2. Statements

### 2.1 The computable class 𝔓 and Theorem C1

An **integrand** is a function F(θ; x), x ∈ ℝ^k the standard-Gaussian coordinates of one (nested) integral (all copies
of the program's random variables, Outer's second copy included, are extra independent Gaussian blocks, so k is finite
for a finite program), θ ∈ ℝ^r the scalars already computed (including constants c). A **primitive p** has
- an *inclusion function* [p]: rational boxes → intervals with p(Q) ⊂ [p](Q);
- *growth* |[p](Q)| ≤ α_p (1 + sup_Q |·|) (linear) or polynomial, with α_p computable;
- either (continuous type) a local interval-Lipschitz bound w([p](Q)) ≤ ℓ_K · diam(Q) for Q ⊂ K compact, ℓ_K locally
  bounded; or (discontinuous type) a closed discontinuity set Disc(p), p continuous with the same Lipschitz bound on
  every box disjoint from Disc(p), and [p](Q) = the convex hull of the (bounded) range when Q meets Disc(p).

Members of 𝔓: relu, leaky relu, abs, tanh, sigmoid, softplus, SiLU, GELU (interval exp, log, erf), polynomials
(Muon's quintic maps, products), softmax / ℓ′ of cross-entropy (finite P, V: smooth, bounded), x ↦ 1/√(energy) with a
scalar energy certified > 0 (norms are scalars in the limit), step (relu′; Disc = {0}), sign (Disc = {0}), Lion
sign(β₁m + (1−β₁)g), Adam Q₀(g) = Σ a g/(Σ b g²)^{1/2} with 0/0 := 0 (Disc = {g = 0}, |Q₀| ≤ (Σ a²/b)^{1/2}), Adam in
the relative-ε̃ regime (continuous).

**NA at c\*** (nested form): for every discontinuous primitive occurring in an integrand at c*, its argument vector g(θ*; x)
satisfies μ{x : g(θ*; x) ∈ Disc(p)} = 0, μ the standard Gaussian on the integration variable (all blocks, outer copies
included). This is the FRAMEWORK §1 NA read on the program's own Gaussian space. By Thm B it holds on all of Ω.

**Theorem C1.** Let c* ∈ U be rational (or any computable point) with NA at c*, and all pivots / Gram determinants of the
Cholesky steps nonzero (c* ∈ Ω). There is an algorithm that on (N, n) halts with a rational interval of length ≤ 2^{−n}
containing the limit scalar N(c*), for every limit scalar of the program (moments, γ coefficients, ρ̄ numerators,
energies, Outer-function values as functions of r with enclosures over boxes). *Soundness* (the interval contains N(c*)
whenever the algorithm halts) holds without NA; *halting* needs NA at c*. Every rate is explicit once an anti-
concentration bound is supplied (Thm C1′).

**Theorem C1′ (rates).** If every discontinuous argument g satisfies a boundary-layer bound μ{|g| ≤ δ·(1+|x|)} ≤ ω(δ)
(a *margin hypothesis* (M), for convenience, not necessary for C1), the Darboux gap of a level-m grid is ≤
ℓ_R√k 2^{−m} + 2A(1+R)^q ω(K√k 2^{−m}) + 2T(R). For g affine in x with ‖a‖ ≥ a_0 > 0: ω(δ) ≤ δ √(2/π)/a_0 (+ a tail
term), so the gap is O(2^{−m}). For g a polynomial of degree d: ω(δ) ≤ C d (δ/‖g‖_{L²})^{1/d} (Carbery–Wright, from
memory: sup_t P(|g| ≤ δ) ≤ C d δ^{1/d} (E g²)^{−1/(2d)} for polynomials of degree d in Gaussians). Products rs of two
independent Gaussians: ω(δ) = O(δ log(1/δ)).

### 2.2 Certificates

**Theorem C2 (evaluation certificate for D2).** Assume Thm B. Let c* ∈ U and intervals I_i ∋ s_i(c*), J ∋ N(c*)
computed by C1 in program order with 0 ∉ I_i, 0 ∉ J. Then c* ∈ Ω^gen, the component C* of Ω containing c* is generic,
N is analytic on C*, N ≢ 0 there, and {c ∈ C* : N(c) = 0} is a closed Lebesgue-null analytic subset of dimension ≤ p−1.
**Box version:** if for a rational box B ∋ c* the enclosures over c ∈ B (interval-valued parameters) of s_i and N
exclude 0, the conclusion holds with B ⊂ C*, and N ≠ 0 on all of B.

**Theorem C3 (semi-decidability).** Fix a program in 𝔓 with Thm B. (i) For rational c*, c₀: "c* and c₀ lie in the same
generic component of Ω" is r.e. (a polygonal chain of rational boxes B_1, …, B_J, c₀ ∈ B_1, c* ∈ B_J, B_i ∩ B_{i+1} ≠ ∅,
each B_i certified as in the box version of C2). (ii) The set D2(N; c₀) := {N ≢ 0 on the component of c₀} is r.e.:
N ≢ 0 on C ⇔ ∃ rational c* ∈ C with a certified 0 ∉ enclosure of N(c*) (and a chain to c₀). (iii) Equivalently D1(N; c₀) :=
{N ≡ 0 on C(c₀)} is co-r.e. (Π⁰₁). Because of Thm B (exactly one of D1, D2 holds on a generic component), D1 and D2 are
decidable iff D1 is r.e.

**Proposition J (jet certificate at η = 0).** Hypotheses: (J0, T3 Thm 1.1) smooth φ with polynomially bounded
derivatives, SGD (± heavy ball ± wd), c = tη̂ with η̂ in the lr-multiplier cone and constants otherwise fixed; every
limit scalar is C^∞ on [0, t₁) with jets given by the formal derivatives (Price's rule). (J1) Let Δ_j(t) be the
leading principal Gram determinants (Gram of the first j inputs of each matrix W in program order; a pivot satisfies
pivot_j² = σ_W² Δ_j/Δ_{j−1}), and let every other s_i (energies, carrier scales built from lr factors, sign-read
scalars, Muon Frobenius limits, δ_j(t) = det D_j) be given; assume every Δ_j and every s_i has a **nonzero formal jet**
(its Taylor series at 0 is not the zero series). (J2) N has a nonzero jet. Then there is t₀ > 0 with
{tη̂ : 0 < t < t₀} ⊂ Ω^gen, this segment lies in a single generic component C, N ≢ 0 on C, so D2 holds on C.
*Checkable form of the pivot condition:* Δ_j(t) = b t^{m} + o(t^{m}) with b ≠ 0 (b > 0 automatically since Gram ⪰ 0).
Hypothesis (J1) is **necessary** for the conclusion "the segment lies in Ω" (a vanishing Δ_j means a pivot ≡ 0 and a
different pattern). Hypothesis smoothness is for convenience (it is what T3 provides).
*Zero jets decide nothing* (§3.4).

**Cited, not re-proved (P450, quoted from its summary):** for relu / sign / Lion / Adam, T1c.4 gives level 0 (ρ̄_* =
lim_{t↓0} ρ̄, the init-limit expectation of sign G₀), level 1 (c₁ = coefficient of t, with flip-surface terms on FGR₁
cells), level 2 (c₂ on FGR₂ cells; Adam adds t log(1/t)). What each certifies: if the leading coefficient is ≠ 0 and
NA_t holds for small t, then N(t) ≠ 0 on (0, t₀), the segment lies in Ω (PA class: T1c Thm 3.3 gives Ω with the segment
in one component), so D2 on that one component (the same chain as Prop J). One-way: a vanishing coefficient certifies
nothing (m₂ ≠ 0 with c₁ ≡ 0 in MM).

### 2.3 What one certificate buys (answer to item 2)

**Proposition W (component only).** A C2 / J certificate gives D2 on the generic component C of Ω containing the
witness and nothing on any other component. (i) The verdict can differ between components: N(β) = E[relu(β+Z)relu(β−Z)],
Z ~ N(0,1): for β ≤ 0 the two supports {Z > −β}, {Z < β} are disjoint so N ≡ 0 (D1 on (−∞,0), exact structural
zero), for β > 0 the intersection (−β, β) has positive Gaussian mass and the integrand > 0 there, N > 0: D2 on (0, ∞)
(CE-3a's mechanism, checked by hand). (ii) *Component count along a line.* Let γ: I → U be an analytic curve and
suppose each s_i∘γ is real-analytic on I_{i−1} := {s ∈ I: γ(s) ∈ Ω_{i−1}} and ≢ 0 on each component of I_{i−1}; then
I∖Ω_γ is a closed countable set, each component of Ω_γ is an open interval, and the zeros of one s_i∘γ are discrete
in I_{i−1}. If the s_i∘γ extend analytically across earlier removed points (e.g. analytic on a neighbourhood of
γ(I)), the removed set is locally finite. *Sign pattern ≠ component:* f(t) = (t−1)² (an energy-type nonnegative
scalar) has the same sign pattern on (0,1) and (1,∞), two components; a non-adjacent repeat (+,−,+) of a sign-read
scalar likewise. So "one component per sign pattern" is **REFUTED** along a single lr variable in general.
(iii) *Joint constants (p ≥ 2).* **Proposition H.** (a) If there is an analytic chart Φ: U → ℝ^p (diffeo onto its
image, image convex) in which every s_i is quasi-concave-or-convex-sign-region (precisely: every set {s_i > 0},
{s_i < 0} ∩ stage-domain is Φ-convex — e.g. each s_i is affine in the chart), then each sign pattern is Φ-convex, hence
connected: one component per sign pattern. (b) The zero set of the s_i that is ≢ 0 and has codimension ≥ 2 (covering
dimension ≤ p−2; cited from memory: Hurewicz–Wallman, Thm IV 4, a closed subset of dimension ≤ n−2 does not
separate a connected open set of ℝ^n) does not disconnect; hypersurface zeros disconnect (even for nonnegative s_i
such as x₁²). Without (a) or a topological computation, components are only those the engine can enumerate by chains.

**What the engine should report** (answer): per target N (alignment ρ̄, moment, …): (1) the wall list (every s_i as an
analytic expression with its sign at the user's c₀ and its walls); (2) a status per (N, component(c₀)): *D2-certified*
(witness c*, enclosure, chain of certified boxes to c₀) / *D1-certified* (certificate type, §3) / *undetermined*; (3) the
scope sentence "for every c in this connected region (bounded by the listed walls), N(c) ≠ 0 outside a closed null
analytic set; no claim across a wall"; (4) the cheaper and strictly stronger fact available at the tuned c₀ itself:
a C1 enclosure of N(c₀) excluding 0 certifies N(c₀) ≠ 0 with no dichotomy, and a certified ball around it (the box
version of C2) the neighbourhood. The dichotomy buys exactly "tuning will not land on a zero except on a null set" and
"nonzero a.e." for hyperparameters not yet chosen.

### 2.4 D1: structural zeros

**Proposition D1-cert (soundness).** Let H(c, x) be the integrand of N in some coordinates for which N(c) = ∫ H(c,x) ρ_c(x) dx
with ρ_c the Gaussian chain density and |H| polynomially bounded. N(c) = 0 for all c in a set 𝒞 if any of:
- **(S) symmetry:** an orthogonal T (or any ρ_c-preserving measurable bijection) with H(c, Tx) = −H(c, x) a.e. for c ∈ 𝒞;
  P450's C1–C8 (involutions on the Gaussian families: W ↦ −W, readout reflection, row permutations, regime signs) are
  instances (cited);
- **(R) rewrite:** H ≡ 0 a.e. after applying finitely many pointwise identities valid a.e. for the primitives
  (homogeneity x·∇φ = pφ, relu(x) − relu(−x) = x, sign² = 1 a.e., tanh′ = 1 − tanh², …): includes Euler p = 0 at the
  integrand level;
- **(I) Stokes / Gaussian IBP:** Hρ_c = div(V ρ_c) with V locally Lipschitz, polynomially bounded (Stein's lemma
  E[xᵀ∇f] … is the case V = f e_i; the D2 Stein zero is an instance, not re-derived here);
- **(Z) support:** H = F·1_A·1_B with μ(A ∩ B) = 0 (exact finite-n zeros, disjoint supports, the §2.3 example);
- **(L) L² dependence:** Z^x = Σ a_j Z^{y_j} μ-a.s. makes a pivot ≡ 0 (structural carrier-pattern zero).
**Proposition D1-coalg.** On a generic component, D1 ⇔ all Taylor coefficients of N at one point vanish ⇔ N = 0 on a
set of positive measure ⇔ N = 0 on a nonempty open set.

**Theorem D1-dec.** (a) For SGD ± heavy ball ± wd with polynomial φ and polynomial ℓ′ (P448 Thm 3.1), D1 is decidable:
N is a polynomial in c with coefficients computed by Wick's formula in ℚ[σ] (exact rational arithmetic). (b) For a class
𝔓′ ⊂ 𝔓 in which D1 is undecidable (the Richardson-complete classes of P450 T2 Thm 4.4, if they satisfy Thm B and C1),
no sound and complete finite certificate system exists, because C3(iii) makes D1 co-r.e. and a r.e. D1 would make it
decidable. (c) For the engine's primitives (relu, sign, tanh, SiLU, GELU, softmax, CE, Adam Q₀, Lion, Muon polynomials)
decidability of D1 is **OPEN**; frozen polyhedral sums reduce to constant zero-tests (P450 Thm Q3.1, Prop Q3.2, cited)
whose own decidability is open beyond low dimension. The engine must report **undetermined** when no certificate of
Prop D1-cert applies.

### 2.5 In-law form (item 4)

(LA) in law means: ρ_n ⇒ ρ̄ in distribution with ρ̄ a random variable (P450 T1b Thm 2.x, as quoted); the nonzero-alignment
property is **P(ρ̄ ≠ 0) = 1**, not a statement about the value of one realisation.

Hypotheses on an open connected C ⊂ U:
- (L1) m ≥ 1, ξ ~ N(0, Γ(c)) centred Gaussian in ℝ^m (the CLT-scale limits of the degenerate scalars, from the influence
  recursion) with Γ real-analytic on C and Γ(c) ≻ 0 for all c ∈ C. **Necessary**, example below.
- (L2) a finite family {O_e}_{e ∈ E} of pairwise disjoint open sets of ℝ^m, **c-free**, with Leb(ℝ^m ∖ ∪ O_e) = 0 (e.g.
  the 2^m open orthants = sign patterns of ξ). **Necessary**, example below.
- (L3) For each e ∈ E a deterministic program P^e (the regime e's discrete data fixed as constants, which are analytic
  in c), C ⊂ Ω^e (the good set of P^e) and ρ̄^e its alignment, analytic on C by Thm B; and the in-law limit is the
  mixture law(ρ̄) = Σ_e p_e(c) δ_{ρ̄^e(c)}, p_e(c) := P(ξ ∈ O_e).

**Theorem L.** Under (L1)–(L3): (i) each p_e is real-analytic on C with 0 < p_e(c) and Σ_e p_e = 1. (ii) Let E_0 := {e :
ρ̄^e ≡ 0 on C}. There is a closed Lebesgue-null set Z ⊂ C (a finite union of zero sets of the ρ̄^e, e ∉ E_0, each an
analytic subset of positive codimension) with P_c(ρ̄ = 0) = π_0(c) := Σ_{e∈E_0} p_e(c) for every c ∈ C∖Z, and
P_c(ρ̄ = 0) ≥ π_0(c) for c ∈ Z. (iii) π_0 is analytic on C, and π_0 ≡ 0 iff E_0 = ∅, π_0 ≡ 1 iff E_0 = E, otherwise
0 < π_0 < 1 on all of C: an atom at 0 of positive probability on the *whole open component*, robust to tuning.
(iv) *Trichotomy for the law:* a.e. c has P(ρ̄ = 0) ∈ {0, π_0(c) ∈ (0,1), 1}, with the middle value never a
measure-zero exception. (v) *Partial certificates:* if D1 is certified for e ∈ E_1 ⊂ E_0 and D2 for e ∈ E_2 ⊂ E∖E_0, then
Σ_{E_1} p_e ≤ π_0 ≤ 1 − Σ_{E_2} p_e on C∖Z, and the p_e are computable reals by C1 (the enclosure of a Gaussian cone
mass with Γ(c) from the program).

**What the engine reports for (LA) in law:** the regime table (e, p_e(c) enclosure, verdict D1 / D2 / undetermined of
ρ̄^e, certificate), the atom bounds [π_lo, π_hi], and (LA)-a.s. := "π_0 = 0 certified", which holds on C iff every
regime has a D2 certificate (generic holds a.e. c); otherwise (LA) fails with probability ≥ π_lo on the whole component.

## 3. Proofs

### 3.1 Theorem C1 and C1′

*Step 0 — reduction to finite Gaussian integrals.* The FRAMEWORK §1 recursion expresses every Z^x as a Borel function
of finitely many independent standard Gaussian coordinates N (Cholesky: each new Ẑ^{Wx} = Σ (coefficients analytic in
earlier scalars) × earlier coordinates + pivot·N_new; Z^{Wx} = Ẑ + Σ_y γ_{xy} Z^y). Outer: Z^{ΔWx}(r) =
−η E_s[Q(G(r,s)) Z^x(s)] is a function of the row block r defined by one integral over an independent copy s (new
blocks). Scalars: moments E[ψ(Z…)]; γ_{xy}: population-regression coefficients = Gram-inverse × moments of the form
E[Z^x N_k] (FRAMEWORK §1, from P450); ρ̄ numerators and energies: moments / outer integrals. So every scalar is built
from finitely many nested integrals ∫F(θ; x) dμ(x) of functions F that are compositions of 𝔓-primitives with the
Gaussian coordinates and earlier scalars θ. The number of nesting levels is the program's syntactic depth.

*Step 1 — enclosure lemma.* Let F(y, x) (y a parameter, x ∈ ℝ^k) have an inclusion function [F](Y, Q) ⊇ F(y, x) for y ∈ Y,
x ∈ Q (Y, Q rational boxes), and |F| ≤ A(1+|x|_∞)^q, |[F](Y,Q)| ≤ A(1 + sup_Q|x|_∞ + 1)^q. For R, m ∈ ℕ let 𝒬_m be the
dyadic cubes of side 2^{−m} in [−R, R]^k. For every y ∈ Y,
Σ_Q inf[F](Y,Q) μ(Q) − T ≤ ∫ F(y,x) dμ ≤ Σ_Q sup[F](Y,Q) μ(Q) + T, T := A E[(1+|X|_∞)^q 1{|X|_∞ > R}] ≤
A (E(1+|X|_∞)^{2q})^{1/2} (2kΦ̄(R))^{1/2}, Φ̄(R) ≤ e^{−R²/2}/(R√(2π)), and E(1+|X|_∞)^{2q} ≤ 2^{2q}(1 + k(2q−1)!!)
(q integer, E|X_i|^{2q} = (2q−1)!!, |X|_∞^{2q} ≤ Σ|X_i|^{2q}). *Proof.* On each Q the integrand lies in [inf, sup] of
the inclusion; sum; split the domain at [−R,R]^k; the tail term is Cauchy–Schwarz and P(|X|_∞ > R) ≤ 2kΦ̄(R). The cube
masses μ(Q) = Π_i (Φ(b_i) − Φ(a_i)) are computable reals (interval erf). ∎

*Step 2 — class 𝒞.* Say F is in 𝒞 if it has an inclusion function with the growth bound above and is **a.e.
convergent**: for μ-a.e. x (and the fixed point y* of the parameter), ω_m(x) := w([F](Y_m, Q_m(x))) → 0, where Q_m(x)
is the dyadic cube of level m containing x and Y_m the level-m box around y* (parameters shrink with m). Closure:
(a) coordinates, computable constants, sums, products (interval product: width ≤ sum of cross terms, → 0 at points where
both factors converge, bounded on compacts); (b) composition p∘g with p continuous type: w([p∘g]) ≤ ℓ_K w([g]);
(c) composition with p discontinuous type: at x with g(y*, x) ∉ Disc(p) — a set of full measure **by NA at c\*** — and
w([g]) → 0 the boxes [g](Y_m, Q_m(x)) eventually lie in a neighbourhood of g(y*, x) disjoint from the closed set
Disc(p) (their widths → 0 and they contain g(y*, x)), where [p∘g] has width ≤ ℓ·w([g]) → 0; (d) integration: Φ(y) :=
∫F(y,s)dμ(s), with [Φ](Y_m) := the level-m Step-1 enclosure (R = m) over the cubes S in s with the parameter box Y_m ×
(the x-cube of the outer variable): then w([Φ](Y_m, Q_m(x))) ≤ ∫ ω^F_m(x, s) 1{|s|_∞ ≤ m} dμ(s) + 2T(m), where ω^F_m(x,s)
is the width of [F] over the product cube of level m. For μ-a.e. x, ω^F_m(x,s) → 0 for μ-a.e. s (Fubini applied to the
full-measure set where F's a.e. convergence holds), and ω^F_m ≤ 2A(1 + |x|_∞ + |s|_∞ + 2)^q, an integrable envelope in
s; DCT gives → 0, and T(m) → 0. Hence Φ ∈ 𝒞 with the growth bound inherited with constants A(1+…)^q·E(…). (e) A scalar
θ = ∫F dμ computed with precision 2^{−n_j} enters later integrals as a parameter box of side 2^{−n_j}; choose n_j = m
(the algorithm refines in lock step): the point-parameter argument above applies verbatim, so the dependence on earlier
scalars is covered by "Y_m shrinks".
*Nested decreasing sets.* In (c), {x: |g(y*,x)| ≤ K 2^{−m}(1+|x|)} decreases to {g(y*, ·) = 0} (intersection over m),
so even the flagged mass converges to the mass of the zero set, which is 0 under NA; this is the only place NA is used.
*Conclusion.* Every scalar of the program is obtained by (a)–(e), hence in 𝒞 with a.e. convergent inclusion functions;
at level m the width of the enclosure is the Darboux gap ≤ ∫ω_m dμ + 2T → 0. Given a tolerance 2^{−n} the algorithm
raises m until the width < 2^{−n}; halting is guaranteed by the above, soundness by Step 1. The Cholesky coefficients
need interval square roots, defined as pivots > 0 (certified by the enclosures of Δ_j/Δ_{j−1}); γ needs the interval
inverse of a Gram matrix whose determinant enclosure excludes 0 (all in Ω). ∎

*C1′.* The gap is ≤ ℓ_R w(Q) over continuous cubes (w = √k 2^{−m}) plus the flagged cubes: cubes where [g]∋Disc have
total Gaussian mass ≤ μ{|g| ≤ K√k 2^{−m}(1+|x|)} ≤ ω(K√k2^{−m}) + tail, each bounded in width by 2A(1+R)^q. Affine g
= aᵀx + b: |g| ≤ δ is a slab of Gaussian mass ≤ δ√(2/π)/‖a‖. ∎

*Remarks (quadrature that suffices; from memory, not used in proofs).* Grid cost ~ 2^{mk}, exponential in the number k of
nested Gaussian coordinates; this is a theorem about computability, not a practical algorithm. Practical routes: exact
conditioning of a kink argument on a fresh Gaussian coordinate with a nonzero coefficient (R2-B's (D)) turns
indicators into Φ(·) and makes the remaining integrand smooth; Gauss–Hermite tensor rules on smooth integrands
(geometric convergence for functions analytic in a strip, error bounds in terms of strip width and growth).

### 3.2 Theorem C2

*c\* ∈ Ω^gen.* Induct on i. c* ∈ Ω_0 = U. If c* ∈ Ω_{i−1}, then s_i is analytic near c* and the certified 0 ∉ I_i ∋ s_i(c*)
gives s_i(c*) ≠ 0, so c* ∈ Ω_i. Hence c* ∈ Ω^gen ⊂ Ω. The component C* of Ω containing c* has s_i ≢ 0 on it (s_i(c*) ≠ 0),
so is generic. N analytic on C* with N(c*) ∈ J ∌ 0 gives N ≢ 0, hence by Thm B (second clause) {N = 0} ∩ C* is closed and
null. The analytic-subvariety statement: the zero set of a nonzero real-analytic function on a connected open set is
Lebesgue-null (Mityagin 2015, "The zero set of a real analytic function"; also by induction on p with Fubini and the
one-dimensional isolated zeros) and an analytic subset of dimension ≤ p−1 (Łojasiewicz). *Box version:* the interval-valued
run over c ∈ B excluding 0 for each s_i and N means s_i ≠ 0 on B for each i in order, B ⊂ Ω_i ∀ i. ∎

### 3.3 Theorem C3

(i) ⇐: certified boxes lie in Ω^gen and are connected; a chain connects c₀ to c* inside Ω^gen, so same component.
⇒: Ω^gen open, components open and polygonally connected; a polygonal path P from c₀ to c* is compact, every s_i is
continuous and nonzero on P (P ⊂ Ω^gen; s_i analytic on Ω_{i−1} ⊃ P). Take ε with ε < min dist-to-boundary controls so
that the box-enclosure of every s_i over each B_ε(p) excludes 0: possible because by C1 (with c as parameter box of side
2^{−m}, §3.1(e)) the enclosure widths → 0 at every p ∈ P (NA holds on Ω); finite subcover of P; chain exists.
(ii) If N ≢ 0 on C then {c ∈ C : N(c) ≠ 0} is open and dense in C (Thm B: zero set closed null), so contains a rational
point c*; at c*, N(c*) ≠ 0 is a real number computable by C1, hence an enclosure excluding 0 is found after finitely
many refinements. Dovetail over (c*, chain, m). Conversely any certificate is sound by C2. (iii) Π⁰₁: N ≡ 0 on C(c₀) ⇔ ∀
rational c [c ∈ C(c₀) → N(c) = 0] (⇒ trivial; ⇐ by density of rationals in the open set C and continuity). The
antecedent is Σ⁰₁ (i), and N(c) = 0 is Π⁰₁ (the complement of a Σ⁰₁ statement by C1), so the implication is Π⁰₁. D1 ⇔ ¬D2
(Thm B: N ≡ 0 or N ≢ 0), so D1 = complement of an r.e. set. If D1 were also r.e. it would be decidable. ∎

### 3.4 Proposition J

*Step 1 (jets):* by T3 Thm 1.1 each scalar is C^∞ on [0,t₁) and Taylor's theorem with Peano remainder at the
endpoint gives f(t) = Σ_{j ≤ J} a_j t^j + o(t^J) for each J, with a_j the formal jets. *Step 2:* if f ≥ 0 (a Gram
determinant, an energy) has a nonzero jet, let m be the least index with a_m ≠ 0; f(t)/t^m → a_m and f ≥ 0 forces a_m > 0
(t^m > 0 for t > 0); hence f > 0 on (0, t₀). If f is sign-read with a nonzero jet then f has the sign of a_m on
(0, t₀) and in particular f ≠ 0. *Step 3 (pivots, Gram–Schmidt):* by Gram–Schmidt in L², Δ_j = Π_{i ≤ j} ρ_i² with ρ_i
the L² residual of the i-th input on the previous ones, so pivot_i² = σ_W² ρ_i² = σ_W² Δ_i/Δ_{i−1}; if Δ_1, …, Δ_j > 0
on (0, t₀) then every pivot_i > 0 there. (Why O(t): the step-1 input differs from the step-0 input by tδ + O(t²), so ρ² is
a Schur complement vanishing to order 2 unless δ ∈ span of earlier jets; the condition is exactly that the jet of the
determinant is nonzero.) The stage scalars that are lr-factors of carrier scales D_j (monomials in t and constants) have
nonzero jets by the Δ's and the factors t^{a}. *Step 4 (induction on stages):* by induction on i the segment L_{t₀} =
{tη̂ : 0 < t < t₀} (t₀ the minimum over stages) lies in Ω_i, since s_i(tη̂) ≠ 0 on it and L_{t₀} ⊂ Ω_{i−1}. So L_{t₀} ⊂ Ω^gen,
connected, so in one generic component C. N has a nonzero jet, hence N(tη̂) ≠ 0 for 0 < t < t₀ (Step 2, any sign), so
N ≢ 0 on C, so D2. ∎ (Necessity of J1: if some Δ_j ≡ 0 the program's pattern is not generic and the certificate says
nothing.)

*Zero jet is one-way:* the function N(t) = P(Z > 1/t) is C^∞ on [0, ∞) with every derivative 0 at 0 and N > 0 on t > 0,
so a zero jet can coexist with N ≢ 0. This is not an engine program (the argument 1/t is not produced by lr factors
t·η̂), so whether a flat nonzero N occurs in the engine class is **OPEN** — no zero jet may be read as D1 unless a
certificate of §2.4 applies. T3 Prop 1.3 shows C^∞ without analyticity at t = 0; harmless here because t = 0 is removed from Ω
(carrier scales ∝ t vanish there).

### 3.5 Proposition W, Proposition H

(i) hand-checked: for β ≤ 0 the supports are disjoint, the product relu(Z+β)relu(β−Z) = 0 a.s. (it needs Z > −β and
Z < β, i.e. −β < Z < β, empty for β ≤ 0); for β > 0 it equals (β+Z)(β−Z) = β² − Z² on (−β, β), positive. N(β) = E[(β² − Z²)_+]
> 0. The two sides are two components (the point β = 0 removed: carrier scale degenerates), with different verdicts, and
N is not analytic at β = 0 (zero on the left, positive on the right, C² per FRAMEWORK CE-3a). (ii) Zeros of an analytic
function ≢ 0 on an interval are discrete; countable union of countable sets. (iii)(a) intersections of convex sets are
convex and convex sets are connected; (b) from the cited Hurewicz–Wallman; the Lebesgue-null analytic subset of dimension
≤ p−2 is covered. The ≥2 case in the engine: a sign-read scalar vanishing only where two independent analytic conditions hold. ∎

### 3.6 Proposition D1-cert and D1-coalg

(S): μ_c-preserving T gives ∫Hρ_c = ∫(H∘T)ρ_c = −∫Hρ_c, integrability by polynomial growth, so ∫ = 0. (R): H = 0 a.e. ⇒
∫ = 0. (I): let χ_R be a smooth cutoff, 1 on |x| ≤ R, 0 on |x| ≥ 2R, |∇χ_R| ≤ 2/R; ∫ div(χ_R Vρ_c) = 0 by compact
support; = ∫ χ_R div(Vρ_c) + ∫ ∇χ_R · Vρ_c; the second term ≤ (2/R)∫|V|ρ_c → 0 (polynomial growth against Gaussian
decay), the first → ∫ div(Vρ_c) = ∫Hρ_c by DCT; so ∫Hρ_c = 0. (Z): H = 0 a.e. (L): a.s. dependence gives the Gram
determinant 0 by definition. D1-coalg: identity theorem for real-analytic functions on a connected open set (zero on an open set
⇒ zero everywhere; positive-measure zero set ⇒ not null ⇒ N ≡ 0 by Thm B; all derivatives zero at a point ⇒ N ≡ 0 near
it by analyticity ⇒ on C by connectedness). ∎

### 3.7 Theorem D1-dec

(a) By P448 Thm 3.1, N ∈ ℝ[c]; the coefficient of each monomial is a Gaussian moment of polynomials with rational
inputs computed by the exact recursion (the Cholesky pivots are square roots of positive rational functions; N is
polynomial in c because only even powers or analytic combinations appear, per P448) so equals 0 or not by exact
algebra in a real-closed field. (b) logic as in C3(iii) combined with P450 T2 Thm 4.4 (undecidable on the Richardson
class), conditional on that class satisfying Thm B and C1, which is **not** verified here. (c) no proof either way; stated
OPEN with the exact obstruction: D1 for the primitives of 𝔓 is the zero-identity problem for Gaussian integrals of
compositions of relu / tanh / SiLU / GELU / softmax / sign etc. (Pfaffian-type, not definable in ℝ_exp since the
Gaussian integral over ℝ of such functions is not exp-definable in general; Richardson 1968 for the undecidability
of the zero-equivalence problem for expressions with sin, exp, |·|; Macintyre–Wilkie 1996: decidability of ℝ_exp
under Schanuel; all from memory, none used for a conclusion).

### 3.8 Theorem L

(i) F_e(Σ) := P(Σ^{1/2}N ∈ O_e) is E of the bounded Borel indicator 1_{O_e}(Σ^{1/2}N), so by T1c Lemma G (given:
(m, Σ) ↦ E F(m + Σ^{1/2}N) real-analytic on ℝ^d × S^d_{++} for Borel F of polynomial growth) F_e is real-analytic on
S^m_{++}; composing with the analytic map c ↦ Γ(c) ∈ S^m_{++} (L1) gives p_e analytic on C. Positivity: Γ(c) ≻ 0 gives a
strictly positive Gaussian density on ℝ^m, so every nonempty open O_e has p_e > 0 (nonempty: else drop e). Σ p_e = 1 by
(L2) (the complement is null).
(ii) By (L3) the law of ρ̄ is Σ_e p_e δ_{ρ̄^e(c)}, so P_c(ρ̄ = 0) = Σ_e p_e(c) 1{ρ̄^e(c) = 0}. For e ∉ E_0, ρ̄^e ≢ 0 on C
(C connected, so the dichotomy of Thm B on the component of Ω^e containing C applies; C ⊂ Ω^e connected lies in one component
Ω^e_C, ρ̄^e ≢ 0 on C ⇒ ≢ 0 on Ω^e_C by identity theorem since C is open and non-empty — more precisely, ρ̄^e analytic on
Ω^e_C ⊃ C, vanishing on C iff vanishing on Ω^e_C), so Z_e := {ρ̄^e = 0} ∩ C is a closed null set of positive codimension. Z := ∪_{e ∉ E_0} Z_e is
closed and null (finite union). For c ∈ C∖Z the e ∉ E_0 terms vanish and e ∈ E_0 terms are p_e(c); for c ∈ Z more terms may
survive, so ≥. (iii) π_0 is a finite sum of analytic functions; π_0 ≡ 0 iff E_0 = ∅ since each p_e > 0; = 1 iff E_0 = E
since Σp_e = 1 and p_e > 0 for each e; otherwise 0 < π_0 < 1 pointwise. (iv) is a restatement. (v) the sandwich is arithmetic.
p_e computable: cone mass with Σ = Γ(c) computable by C1 with the cone indicators as discontinuous primitives having
NA because Γ ≻ 0 makes the boundary Gaussian-null. ∎

*Necessity of (L1):* m = 2, O = {ξ₁ > 0, ξ₂ > 0}, Γ = [[1, ρ], [ρ, 1]]: p(ρ) = ¼ + arcsin ρ/(2π) (Sheppard's formula, a
standard orthant-probability identity). Analytic on (−1, 1); at ρ → 1⁻, arcsin ρ = π/2 − √(2(1−ρ)) + O((1−ρ)^{3/2}),
a square-root singularity, so p is not analytic at the singular Γ ≻ 0 boundary. If a c-family of Γ reaches ρ = 1 (e.g.
a gate whose two degenerate scalars become identical), the regime probability is not analytic there and π_0 is only
continuous. **Necessity of (L2):** with O(c) = {ξ₁ > c ξ₂²}, p(c) = P(Z₁ > cZ₂²) is C^∞ but not analytic at c = 0 (CE-3b, given).
**Program G check** (FRAMEWORK §2 quote: at k = 3, ρ̄ = 0 with probability ½ on open t-sets, w.p. 1 on (0.766, 0.940)):
m = 1, ξ the in-law scalar gate's centred Gaussian, Γ(t) = Var > 0, regimes e = ± with O_± the half-lines and
p_± = ½ by symmetry (a one-dimensional centred Gaussian, for every Γ > 0, so p_e is analytic, constant). The quoted
facts are consistent with Thm L: on each open t-set (component of the good set between the walls, e.g. the walls at 0.7663
and 0.9396) E_0 is either one regime (π_0 = ½) or empty (π_0 = 0, the (0.766, 0.940) window), and the dichotomy holds per
component; the atom ½ is stable on open t-sets, exactly (iii). The check uses the quoted P450 values and the quoted
regime split; I did not re-derive which regime is ≡ 0 (given). Ex 2.4: the zero-init scalar stepped ±η by sign descent of
a centred-Gaussian gradient limit: two regimes with p = ½, each D2 or D1 per its own limit.

*(B) General F(ξ; c) is not covered:* if ρ̄ = F(ξ; c) is a continuous (non-pure-sign) function of ξ on a regime, with F
jointly analytic on an open connected D ⊂ ℝ^m × C, then F ≡ 0 on the component of D that contains a point where F(·, c₀)
vanishes on an open x-set, and P_c(F = 0) = P_c(ξ ∈ D_0(c)) with D_0(c) the slice of the zero components. That slice
moves with c (the boundary may be a moving hypersurface), so analyticity of the atom is NOT claimed (CE-3b is the
moving-boundary example). The theorem therefore needs (L2): regime sets c-free.

## 4. What I could not do and why; most valuable next step

1. **Rates beyond affine / polynomial kinks.** C1 gives computability without an a priori rate (the halting argument
   is a DCT). A rate needs the margin hypothesis (M) for compositions, e.g. kink arguments that are limits of
   outer integrals; for sign inside Outer (G = Σ_u χ_u r_u s_u with several positions u) the boundary layer is a polynomial
   anti-concentration (Carbery–Wright, from memory); verified only for single products and affine arguments. A
   lean-formalisable (M) for nested composition is OPEN.
2. **Cost.** The grid is exponential in the number of Gaussian coordinates k of the nested integral; the engine needs the
   conditioning (smoothing) reductions of §3.1's remark to make C2 certificates practical. Not proved here.
3. **Component identification** (C3 i) is r.e. but may need many boxes; no bound on the chain length; no topological
   computation of Ω's components beyond hyperplane / codim ≥ 2 sufficient conditions (Prop H).
4. **D1 completeness / decidability** for the engine's primitives is OPEN; the soundness list (S), (R), (I), (Z), (L) is
   not claimed complete (D2 Stein zero needed (I), not a symmetry). Any further D1 mechanism must be added as a
   certificate rule with its own soundness proof. A candidate completeness statement for a restricted family:
   two-layer frozen nets with φ in the Gaussian-IBP closure of {polynomials}: unproved.
5. **Flat nonzero N in the engine class**: OPEN (needs an exponential-small contribution; none identified).
6. **Theorem B hypotheses are used as given**: NA on all of Ω and generic-pattern analyticity. If Thm B fails for a
   primitive combination (O1, O2), C2's conclusion D2 on the component does not follow; C1 and the certificates
   themselves (evaluation, enclosure, the witness chain) remain sound facts about N(c*) and about the box B only.
7. **Most valuable next step:** a single worked certificate run of C2 on the smallest nontrivial program (two-layer relu
   net, one SGD step, B = 1: all kinks affine, k ≤ 4), reporting the enclosure widths per level m, to confirm the
   cost model; then (M) for two nested levels (Adam Outer) to extend C1′; and a Lean statement of Theorem L (only needs
   Lemma G and Thm B).
