# W6 — counterexamples and stress tests (Lemma A, Theorem B, the full target)

Notation as FRAMEWORK. Everything below was checked by hand (closed forms, explicit integrals, one-sided asymptotic
expansions); no code was run. Outside citations are flagged "(memory)".

## 1. Verdict table

| # | Claim | Verdict | One line |
|---|-------|---------|----------|
| A | Lemma A + outer closure | **PROVED** | density bound \|ρ_c\| ≤ C e^{−κ\|x\|²} on a complex polydisc; Morera. No hypothesis on x-regularity of H. |
| A+ | Lemma A with growth \|H\| ≤ C e^{ε\|x\|²}, ε < ε₀(chain) | PROVED | same proof; polynomial growth is for convenience. |
| A-nec | (C1) invertibility, (C2) linear growth, (C2) uniform radius, "D_j x-free" | each **necessary** | counterexamples E1–E4 below. |
| B′ | Local admissibility at every point of a component C ⇒ every scalar analytic on C, ≡ 0 or zero set closed null; NA constant on C | **PROVED** | Lemma A + identity theorem + Prop Z. "Carrier pattern constant on components" is NOT needed. |
| B-2 | admissible program, N ≡ 0 on an open subset of a component but not on it; or NA at some c and not at others in one component | **REFUTED (impossible)** | contradicts B′; each attempt hits a named hypothesis (§4). |
| S | Good sets Ω_s stay open with closed null complement through all stages | PROVED | countably many components; closedness uses local finiteness of components. |
| K | 1-D kink principle: Gaussian N, finitely many analytic kink locations e_i(c), jointly analytic pieces ⇒ N(c) analytic wherever the e_i are pairwise distinct and finite | PROVED (hypotheses §3.5) | the transition set is the union of the loci e_i = e_j and e_i = ±∞. |
| Σ | E[w(Y)Φ(γ g(Y))], E[w(Y)Ψ(γ g(Y))] are real-analytic on γ ≠ 0 for ARBITRARY measurable g | PROVED | superlinear shift with a nonzero coefficient is harmless for step / relu. CE-3b's only singularity is γ = 0. |
| T-gap | The strict typing "every argument of a non-polynomial map is CF" is conservative (Lemma A is wider) | shown | relu(tanh h − b) and tanh(c·p(h)) are analytic but strictly inadmissible. |
| X1 | tanh / SiLU thresholds: N ≡ 0 on an open set, positive on the other side, C^∞-flat at the transition | **counterexample to "Ω = remove pivots, det D, energies, sign-read scalars"** | Ω must also remove critical and asymptotic critical values and kink coincidences. Not a refutation of the target. Realisable. |
| X2 | Lipschitz activation g: non-analytic set of N is a fat Cantor set K (positive measure, empty interior) | **REFUTES the unrestricted target** | N(c) = E[g(h) relu(h − c)]. Needs a non-tame activation; not an engine primitive. |
| X3 | C^∞ activation: zero set of N ≥ 0 is a fat Cantor set | **REFUTES the unrestricted target** | N = φ·u with Whitney's u (memory). |
| X4 | Variance form × linear mean shift, variance not bounded below: non-analytic at coefficient 0 | counterexample to naively merging T3 Thm 1.5 with Lemma A | correctly rejected by the slope rule; singular only at c = 0. |
| X5 | sign(relu(h) − θ(c)): NA fails exactly on {θ = 0}, N jumps | scope example | Ω must remove scalars θ(c) placed inside an argument with an atom. |
| X6 | Moving-direction sweeps, Lion/sign thresholds coinciding on a fat set | **no counterexample found** | analytic data give hypersurfaces; mixing over Y gives translation structure. §6. |
| X7 | Zeros on an open set with no structural reason, from §1 primitives | none found | on a cell N is analytic; remaining "reasons" are cell-wide identities (Stein, exchange symmetry). |

Overall verdict on the target "N ≡ 0 on a component of an explicit open full-measure set, or zero set closed null":
true for admissible programs (B′); **false for arbitrary Borel / C^∞ activations (X2, X3)**; for the engine's primitives
OPEN in general, with the explicit good set forced to be larger than FRAMEWORK §3's Ω (list in §7).

## 2. Statements

**Lemma A.** Let c₀ ∈ ℝ^p. Carrier chain: blocks N_1..N_J iid standard Gaussian, N_j ∈ ℝ^{K_j}, X_j = D_j(c)N_j +
m_j(c, X_{<j}). (C1) D_j real-analytic near c₀, D_j(c₀) invertible, real for real c. (C2) m_j(c, y) Borel in y, real for
real c, holomorphic in c on Δ = Δ(c₀, R) for each y, |m_j(c, y)| ≤ C(1 + |y|) for all c ∈ Δ, y (R, C independent of y).
Let H(c, x) be Borel in x, holomorphic in c ∈ Δ for each x, |H| ≤ C(1 + |x|)^q on Δ. Then I(c) = ∫ H(c,x)ρ_c(x)dx is
real-analytic near c₀ (holomorphic on a polydisc Δ′ ⊂ Δ). Outer closure: for H(c,y,x) with |H| ≤ C(1+|y|)^{q₁}(1+|x|)^{q₂},
F(c,y) = ∫H(c,y,x)ρ_c(x)dx is Borel in y, holomorphic in c on Δ′ for each y, and |F| ≤ C′(1+|y|)^{q₁} on Δ′ (Δ′, C′ independent of y).

**Prop Z.** f real-analytic on a connected open D ⊂ ℝ^p, f ≢ 0 ⇒ |{f = 0}| = 0.

**Theorem B′.** Let C ⊂ U be a connected open set such that the program is admissible at every c ∈ C (each scalar
integral has, near each c₀ ∈ C, a carrier chain meeting (C1)–(C2) under which every argument of a non-polynomial
non-analytic-in-c map is CF; scalars so far analytic on C). Then every limit scalar N is real-analytic on C; either N ≡ 0
on C or {N = 0} ∩ C is closed in C and null; NA (as defined) holds at every c ∈ C or at none.

**Prop S.** Let Ω_0 = U. Given Ω_s open with Σ_s = U∖Ω_s closed null, and for each component C of Ω_s a function f_C
real-analytic on C, set Ω_{s+1} = ⋃_C (C ∖ Z_C) with Z_C = {f_C = 0} if f_C ≢ 0 and Z_C = ∅ otherwise. Then Ω_{s+1} is
open and U∖Ω_{s+1} is closed and null.

**Prop K (1-D kink principle).** N ~ N(0,1); e_1..e_m : U → [−∞, ∞] real-analytic where finite; on a connected open V ⊂ U
with e_i(c) ∈ ℝ and e_i(c) ≠ e_j(c) (i ≠ j) for all c ∈ V; pieces F_0..F_m jointly real-analytic on a neighbourhood of
V × ℝ with, for each c₀ ∈ V, a complex neighbourhood of c₀ in which F_i(·, x) extends holomorphically with
|F_i(c, x)| ≤ C(1+|x|)^q. Then c ↦ E[F_i(c, N) 1{e_{(i)}(c) < N < e_{(i+1)}(c)}] summed over the ordered pieces is real-analytic on V.

**Prop Σ.** Let Y be a random vector, g measurable real, w ∈ L¹ with E|w|(1+|g|) < ∞. Φ the standard normal cdf,
Ψ(t) = tΦ(t) + φ(t) = E relu(N + t). Then γ ↦ E[w(Y)Φ(γ g(Y))] and γ ↦ E[w(Y)Ψ(γ g(Y))] are real-analytic on ℝ∖{0}
(holomorphic on the double sector {|arg(±γ)| < π/4 − δ} ∀δ > 0).

## 3. Proofs

### 3.1 Lemma A (PROVED)

Complexify c ∈ Δ′ = Δ(c₀, r), r ≤ R/2 chosen below; c_R = Re c ∈ Δ (real), c − c_R purely imaginary of size ≤ r.
Write S_j = (D_jD_jᵀ)⁻¹ = D_j⁻ᵀD_j⁻¹ (holomorphic near c₀) and, for real c, s_j = sign det D_j(c₀) = sign det D_j(c) near
c₀. Define the holomorphic density
ρ_c(x) = Π_j (2π)^{−K_j/2} s_j det D_j(c)⁻¹ exp(−½ (x_j − m_j(c,x_{<j}))ᵀ S_j(c) (x_j − m_j(c,x_{<j}))).
For real c this is the chain density (|det D_j| = s_j det D_j).

*Step 1 (modulus bound).* Constants: shrink so that (a) S_j(c_R) ⪰ λ I and ‖S_j(c_R)‖ ≤ Λ for all real c_R near c₀,
(b) ‖S_j(c) − S_j(c_R)‖ ≤ ε for c ∈ Δ′ (holomorphy + Cauchy), (c) |det D_j(c)|⁻¹ ≤ C_D.
Put r_j = x_j − m_j(c_R, x_{<j}) ∈ ℝ^{K_j}, e_j = m_j(c, x_{<j}) − m_j(c_R, x_{<j}) ∈ ℂ^{K_j}. For fixed y, c ↦ m_j(c,y)
is holomorphic with |m_j| ≤ C(1+|y|) on Δ, so by Cauchy on the segment from c_R to c (complex line through both, disc
of radius R/2 around c_R inside Δ): |e_j| ≤ (4C/R)|c − c_R|(1 + |y|) ≤ ε(1 + |x_{<j}|) once r ≤ εR/(4C).
Then with S′ = S_j(c_R), S = S_j(c):
Re[(r_j − e_j)ᵀ S (r_j − e_j)] ≥ rᵀS′r − 2Λ|r||e| − Λ|e|² − ε(|r| + |e|)²
(expand (r−e)ᵀS′(r−e); the real part is rᵀS′r − 2rᵀS′Re e + Re(eᵀS′e); the S − S′ term is ≤ ε(|r|+|e|)²). Using
2Λ|r||e| ≤ (λ/4)|r|² + (4Λ²/λ)|e|² and ε ≤ λ/16:
Re[…] ≥ (λ/8)|r_j|² − C₃|e_j|² ≥ (λ/8)|r_j|² − 2C₃ε²(1 + |x_{<j}|²).
Hence −Re Σ_j ½(…) ≤ −(λ/16)|r|² + C₄ε²(1 + |x|²), r = (r_j)_j.

*Step 2 (triangular lower bound for |r|).* By (C2) at real c_R: |x_j| ≤ |r_j| + C(1 + |x_{<j}|). Induction gives
|x| ≤ A(1 + |r|) with A = A(J, C, K_j). So |r|² ≥ (|x|/A − 1)² ≥ |x|²/(2A²) − 1.

*Step 3.* Combining, |ρ_c(x)| ≤ C₅ exp(−(λ/(32A²) − C₄ε²)|x|² + C₆) ≤ C₇ e^{−κ|x|²} with κ > 0 once ε is small
enough. This holds for every c ∈ Δ′ and every x ∈ ℝ^D, with C₇, κ independent of c.

*Step 4 (holomorphy).* G(x) := C(1+|x|)^q C₇ e^{−κ|x|²} ∈ L¹ dominates |H(c,x)ρ_c(x)| for all c ∈ Δ′. The integrand
is Borel in x and holomorphic (hence continuous) in c: jointly measurable (Carathéodory). Dominated convergence gives
continuity of I. For each coordinate line and each closed triangle T ⊂ line ∩ Δ′, ∮_{∂T} I dc = ∫(∮_{∂T} Hρ dc)dx = 0
(Fubini, justified by G ∈ L¹; the inner integral is 0 by Cauchy–Goursat). Morera: I is holomorphic in each variable.
Continuous + separately holomorphic ⇒ holomorphic (Osgood's lemma; standard, from memory: "a continuous function on an
open set of ℂ^p holomorphic in each variable separately is holomorphic"). Real-analytic on real c ∈ Δ′. ∎

*Outer closure.* F(c,y): the same bound (G with (1+|y|)^{q₁}) with constants independent of y; Borel in y by Tonelli /
Fubini measurability; holomorphic in c by Step 4 for each y. ∎

*A+ (convenience).* Step 3 gives e^{−κ|x|²}; any |H| ≤ C e^{ε₁|x|²} with ε₁ < κ works. (κ depends on the chain.)

*Remark (what the proof does not use).* No regularity of H or of m_j in y (only Borel); no condition on how many entries of
c enter D_j; D_j is an arbitrary analytic matrix function; nested outer integrals pass through the closure statement.
Failed break attempts and the hypothesis each hit are in §4.

### 3.2 Prop Z (PROVED)

Induction on p. p = 1: zeros of a non-identically-zero analytic function on an interval are isolated (identity theorem),
hence countable, hence null. p ≥ 2: if f vanishes on a ball then f ≡ 0 on D (identity theorem on connected D); so f ≢ 0 on
every ball. Cover D by countably many product boxes B′ × I (B′ ⊂ ℝ^{p−1} ball, I interval) on which f is analytic. Fix t₀ ∈ I and
put g_k(x′) = ∂_t^k f(x′, t₀), analytic on B′. If all g_k ≡ 0 then f(x′, ·) ≡ 0 near t₀ for all x′, so f ≡ 0 on the box:
contradiction. So some g_k ≢ 0, and A = {x′ : f(x′,·) ≡ 0 on I} ⊂ {g_k = 0} is null (induction). For x′ ∉ A the slice
{t : f(x′,t) = 0} is countable, hence null; by Fubini |Z ∩ box| = 0. Countable cover ⇒ |Z| = 0. ∎

### 3.3 Theorem B′ (PROVED)

*Analyticity.* Let c₀ ∈ C. By admissibility each scalar integral of the program is, near c₀, of the form ∫ H ρ_c dx (or
Σ of such, or an outer closure) where, in the chosen chain, H = (c-free Borel function of CF arguments) × (finite sum of
products of analytic coefficients and CH_poly factors): H(c,x) is Borel in x, holomorphic in c with a uniform polydisc
(CH_poly = holomorphic for each x with polynomial bound, uniform on Δ; analytic-coefficient scalars computed earlier are
holomorphic near c₀ by induction on program order). Lemma A applies; N is analytic near c₀. Programs are finite, so
induction over the integrals in program order gives analyticity of every N near every c₀ ∈ C, hence on C.
*Dichotomy.* Identity theorem on the connected set C: N ≡ 0 or N ≢ 0 on every ball of C; in the latter case the zero set is
closed in C (continuity) and null (Prop Z).
*NA.* Fix c₀ and its chain (valid for all c ∈ Δ′(c₀) by (C1)–(C2)). In X-coordinates every non-polynomial argument is
f(X) with f c-free, the discontinuity set E of its map is c-free, and X has the strictly positive continuous density ρ_c.
Thus P_c(f(X) ∈ E′) = 0 ⇔ Leb(f⁻¹(E′)) = 0, independent of c ∈ Δ′. Hence "some argument has an atom on its discontinuity
set" is a locally constant function of c on Δ′; locally constant on connected C ⇒ constant. ∎

*Hypotheses.* "Carrier pattern constant on components" is **not needed** (only a chain at each point; local analyticity is
all the identity theorem uses). Admissibility at every point of C is **necessary in spirit**: §5 (X1: at the transition
points the program is inadmissible and N is not analytic).

### 3.4 Prop S (PROVED)

Ω_s open ⇒ at most countably many components C. Ω_{s+1} is a union of open sets (C minus a relatively closed set), open.
Σ_{s+1} = Σ_s ∪ ⋃_C Z_C. Null: countable union of null sets (Prop Z for f_C ≢ 0). Closed: let x_n → x ∈ U with x_n ∈ Σ_{s+1}.
If x ∈ Σ_s done. Otherwise x lies in a component C (open), so x_n ∈ C eventually; x_n ∉ Σ_s hence x_n ∈ Z_{C′} for the
component C′ ∋ x_n, i.e. C′ = C; Z_C closed in C ⇒ x ∈ Z_C. ∎ (Consequence: finitely many stages, however many components, keep
"open, closed null complement". No fat set can arise from analytic scalars on components: the only way to a fat bad set is a
non-analytic building block, §5 X2–X3.)

### 3.5 Prop K (PROVED)

On V the ordering e_{(1)}(c) < … < e_{(m)}(c) is constant on each component of {all e_i distinct} (continuity, intermediate
value theorem), so fix it. For each piece define A_i(c, e) = ∫_0^e F_i(c,x)φ(x)dx for e ∈ ℝ (±∞ allowed as base point only
for the two unbounded pieces: use ∫_e^∞). F_i is jointly real-analytic and, for c in a complex neighbourhood of c₀ and x in
a compact interval, holomorphic in c with a uniform bound; so A_i(·, e) extends holomorphically in c, and ∂_eA_i = F_iφ is
analytic in e: A_i is real-analytic in (c, e) (an analytic function of c with values analytic in e, jointly: Cauchy estimates
on the compact set uniform in e ∈ compact; tails handled by the polynomial bound). Then N(c) = Σ_i[A_i(c, e_{(i+1)}(c)) −
A_i(c, e_{(i)}(c))] is a composition of real-analytic maps. ∎ The only places analyticity can fail are {e_i = e_j} and
{e_i = ±∞}, i.e. a locus {analytic function = 0} (null, closed, or ≡ 0 which is a structural pattern change) — see X1.

### 3.6 Prop Σ (PROVED)

*Sector bounds.* For z with |arg z| ≤ π/4 − δ: Re z² ≥ |z|² sin 2δ ≥ 0. Φ(z) = 1 − (2π)^{−1/2}∫_z^{z+∞e^{iθ}} e^{−s²/2}ds,
θ = arg z, along s = (|z| + τ)e^{iθ}, |e^{−s²/2}| = e^{−(|z|+τ)² cos 2θ/2}, cos 2θ ≥ sin 2δ > 0; the integral is ≤
(2π)^{−1/2}∫_0^∞ e^{−τ² sin 2δ/2}dτ = C_δ. So |Φ(z)| ≤ 1 + C_δ, and |Ψ(z)| ≤ |z|(1 + C_δ) + (2π)^{−1/2} on the sector;
by Φ(−z) = 1 − Φ(z) the same on the opposite sector. For z = γu with u ∈ ℝ, γ in the double sector, z lies in the
double sector (u = 0: Φ(0) = ½, Ψ(0) = φ(0)). *Holomorphy.* γ ↦ w(y)Φ(γ g(y)) is entire; dominated by (1+C_δ)|w(y)|
(resp. C(1 + |g||γ|)|w|) on compact subsets of the double sector; Morera + Fubini as in Lemma A. ∎

*Consequence.* X = N + γ g(Y) with a fresh Gaussian N, g any measurable function (superlinear, discontinuous), outermost
function step or relu: analytic for γ ≠ 0. This reproduces the "analytic for c ≠ 0" half of CE-3b without any growth
assumption on g, and shows (O2) is a degeneracy at γ = 0, not at every superlinear point, for these maps. For a general
Borel outermost H it is OPEN: the crude bound |E H(N + z)| ≤ e^{(Im z)²/2}·poly fails for superlinear g and
complex γ; I verified H = 1-periodic Borel with g = N₁² (E H(N₂ + γN₁²) = Σ_k ĥ_k e^{−k²/2}(1 − 2ikγ)^{−1/2}, |ĥ_k| ≤ ‖H‖_∞,
|1 − 2ikγ| ≥ 2k Re γ: holomorphic on Re γ > 0, hence analytic on γ > 0 and by symmetry on γ ≠ 0), but have no general proof.

## 4. Stress test of Lemma A and Theorem B — attempts, each with the hypothesis that stopped it

1. **Borel H with wild discontinuities** (H = 1_K, K a fat Cantor set, or sign(sin x²)): no break. The proof only uses
   measurability in x and holomorphy in c. (I(c) = ∫_K ρ_c > 0 iff |K| > 0, analytic.) Stopped by: nothing.
2. **D_j depending on c through several entries, rank-deficient only at c₀**: (C1) invertible at c₀ ⇒ invertible near c₀; no
   break. If D_j(c₀) is singular, break: X = cN, E|X| = |c|√(2/π). (C1) is **necessary** (and Ω removes det D_j = 0).
3. **m_j with c-free polynomial part p(y) plus c-linear part L(c)y.** Literal (C2) fails at the c-free part. Absorption
   X_j′ = X_j − p(X_{<j}) restores (C2) only if no later c-dependent shift reads X_j: **E2** below shows that if a later
   shift reads X_j with a c-dependent coefficient, the shift in the new coordinates is superlinear and Lemma A fails.
   Hit: (C2) uniform linear growth, including the c-free parts.
4. **Nested outer integrals.** F(c,y) constants uniform in y (Step 1–3 do not involve y). The next integral treats F as
   a CH_poly (even bounded) factor. No break. In particular, an Adam/Lion/sign step on a hidden matrix feeding a kink
   gives a carrier X′ = Ẑ − ηF(c,r) with a *bounded* shift: (C2) ✓. This is exactly the outer closure statement; fails
   only if F's c-dependence enters through a non-holomorphic kernel (X5, X8 below).
5. **Non-compact issues at infinity (CE-3b).** Break only when m_j has superlinear c-dependent growth: E[Φ(cW)] with
   W = N₂ + N₁² etc. (given CE-3b; E2 re-derives it). Hit: (C2).
6. **Non-uniform radius**: E1 below. Hit: "R independent of y" in (C2).
7. **Different chains per integral, scalars as analytic coefficients.** No break: each integral is analytic by Lemma A
   with its own chain; the earlier scalars are analytic near c₀ by induction; sums/products/compositions with analytic
   functions are analytic.
8. **Theorem B, "N ≡ 0 on an open subset of a component without ≡ 0 on it"**: needs N analytic on a connected set; B′ proves
   it impossible. The only way to a "≡ 0 on one region, > 0 on another" is a *non-admissible* program (X1) or a component
   boundary (e.g. N = step(χ(c)): χ read by a step map, so {χ = 0} ⊂ U∖Ω; N ≡ 0 on {χ < 0}, 1 on {χ > 0} — consistent
   with B′).
9. **Theorem B, NA at some c and not at others in a component**: NA is locally constant in an admissible chart (B′). It
   varies only through a scalar inside an atom-bearing argument (X5), which is inadmissible.
10. **Carrier pattern changing inside a component**: irrelevant for analyticity (local), as noted in B′.
11. **Adam/Lion kernel with a two-step history, B = 1 (check, not a break).** F(κ,r) = E_s[sign(r₁s₁ + κ r₂s₂) relu(s₁)] with
    κ = λ₂χ₂/(λ₁χ₁): E_{s₂} sign(u + κr₂s₂) = 2Φ(u/|κr₂|) − 1; E_{s₁}[relu(s₁)(2Φ(as₁) − 1)] = 2a∫_0^∞φ(s)φ(as)ds =
    a/√(2π(1+a²)) (integration by parts, sφ = −φ′). So F = r₁/√(2π(r₁² + κ²r₂²)): non-uniform radius in r (poles at
    κ = ±i r₁/r₂), yet the next scalar N(κ) = E[r₁F] = (1/(4π))·4∫_0^{π/2}cos²θ/√(cos²θ + κ² sin²θ)dθ is analytic on
    κ ≠ 0 (complete elliptic integral in κ²; positive real part of the radicand near κ₀² > 0) and has a κ²ln|κ| term at 0.
    Singular exactly at κ = 0 (χ₂ = 0, a scalar read by sign-type map: removed by Ω; D₂ = κ is a carrier scale, absorption
    s₂′ = κs₂ works since the test function w = relu(s₁) does not read s₂). Consistent with B′; also shows the strict
    typing ("Q c-free") fails literally here while the scale-absorption form of admissibility holds.

### Counterexamples that certify necessity (hand-checked)

**E1 (uniform radius in (C2) is necessary).** X₁ = N₁, X₂ = N₂ + m(c, X₁), m(c,y) = 1/(1 + c²y²) (bounded, real-analytic in c for
each y, radius of holomorphy 1/|y| → 0), H = x₂. I(c) = E[1/(1 + c²N²)]. For t ≥ 0, 1/(1+t) = Σ_{k<K}(−t)^k + (−t)^K/(1+t) with
last term ≤ t^K, so I(c) = Σ_{k<K}(−1)^k(2k−1)!!c^{2k} + O(c^{2K}(2K−1)!!): a valid asymptotic expansion with factorially growing
coefficients. An analytic I would have its Taylor series equal to this expansion (uniqueness of asymptotic expansions), radius > 0:
contradiction. I is C^∞, not analytic at 0, analytic for c ≠ 0 (Stieltjes in c²). Violates only "R independent of y". Not a
program (m is a non-polynomial function of c·y); it certifies the hypothesis, not a realisable failure.

**E2 (linear growth of the c-free part is necessary).** X₁ = N₁, X₂ = N₂ + N₁² (c-free, quadratic), X₃ = N₃ + cX₂, H = 1{x₃ > 0}.
(C2) holds for j = 3 (linear in x₂) and fails for j = 2. I(c) = E Φ(cW), W = N₂ + N₁². Φ(t) − ½ is odd with
bounded derivatives so E[Φ(cW) − ½] = Σ_{k≤K}a_k c^{2k+1}E W^{2k+1} + O(c^{2K+3}), a_k = (−1)^k/(√(2π)2^k k!(2k+1)).
E W^{2k+1} ≥ E N₁^{2(2k+1)} = (4k+1)!! (all binomial terms nonnegative, odd powers of N₂ vanish). |a_k|(4k+1)!! grows like
(2k)!·2^{k}/… ≫ geometric (compare (4k+2)!/((2k+1)!2^{2k+1}) with 2^{k+1}k!), so the expansion has radius 0; as in E1, I is
not analytic at 0. Absorbing p = x₁² into the carrier does not help (it moves the superlinearity into the c-dependent shift).
Realisable (Ż = γ Z^y with Z^y = h² a product variable, then read by a c-dependent weight): this is (O2).

**E3 (D_j must not depend on x_{<j}).** The variance form of T3 Thm 1.5 and the shift form of Lemma A do not merge.
X₁ = N₁, q = 1/(1+X₁²) ∈ (0,1], X₂ = qN₂ + cX₁, H = relu(x₂). Conditionally on X₁, relu(X₂) = q·relu(N₂ + cX₁/q), so
I(c) = E[qΨ(t)], t = cX₁(1+X₁²) (Ψ(t) = tΦ(t)+φ(t)). Ψ″ = φ, so the t^k coefficient of Ψ is φ^{(k−2)}(0)/k!, zero for odd k ≥ 3,
for k = 2m+2: (−1)^m(2m−1)!!/(√(2π)(2m+2)!). E[qt^k] = c^kE[X^k(1+X²)^{k−1}] ≥ c^k(3k−3)!! for even k (≥ E X^{3k−2}), 0 for odd k
(odd integrand). Ψ has bounded derivatives, so the expansion in c is asymptotic. |coeff of c^k| ~ (3k−3)!!/(2^{k/2}(k/2)!k²): ratio
to a geometric sequence ~ Γ(3k/2)/Γ(k/2) ≈ (k/2)^k: radius 0. Not analytic at c = 0 (C^∞); analytic for c ≠ 0 by Prop Σ
(w = q, g = X₁(1+X₁²)). The slope rule of §3 ("c-free slope M in front of a carrier is allowed") is correct as stated — the
slope multiplies the *whole* carrier incl. its shift (X₂ = M·X_j′ with X_j′ = N₂ + cX₁): here the shift is not multiplied by q, so
the argument is not CF. Realisable? Backprop through a gate: δ = φ′(h) ⊙ Z^{Wᵀδ′} + (c-weighted h term) read by sign/relu.
Plausible, not constructed in full.

## 5. Outside the admissible class: support zeros, flat transitions, fat sets

### X1 — bounded activations (generalises CE-3a); N ≡ 0 on an open set, positive on the other side, C^∞-flat at one boundary

h ~ N(0, s²) (s fixed), a = relu(tanh h − b), a′ = relu(−tanh h − b′), b, b′ scalars (affine in the lr constant after one
SGD/sign step). *(i) Disjoint support.* Supports {tanh h > b} ∩ {tanh h < −b′}: empty iff b + b′ ≥ 0 (or b ≥ 1 or b′ ≥ 1).
S = E[aa′] = 0 exactly (vector-wise, at every n): S ≡ 0 on the open set {b + b′ > 0}. For |b|,|b′| < 1, w = −(b+b′) > 0:
S = ∫_b^{−b′}(t − b)(−b′ − t)ρ(t)dt, ρ(t) = p_s(atanh t)/(1−t²) real-analytic and positive on (−1,1); S is analytic in (b,b′) on
{w > 0}, S = ρ(b)w³/6 + O(w⁴): C² (not C³) across {w = 0}, the CE-3a gluing with a bounded activation. *(ii) Saturation, C^∞-flat.*
M(b) = E relu(tanh h − b): M′(b) = −P(h > atanh b) for |b| < 1, M ≡ 0 for b ≥ 1. All derivatives for b < 1 are polynomials in
b, (1−b²)⁻¹, atanh b times p_s(atanh b); atanh b ≥ ½ln(1/(1−b)) so p_s(atanh b) ≤ C(1−b)^{ln(1/(1−b))/(8s²)} = o((1−b)^M) ∀M.
All derivatives → 0 as b ↑ 1: M is C^∞ on ℝ, ≡ 0 on [1,∞), > 0 on (−∞,1): not analytic at b = 1, flat (no finite jet distinguishes the
regimes; T3's C^∞ conclusion is blind to it). Likewise b = −1 (M = −b for b ≤ −1, M(b) + b flat from the right).
*(iii) Interior critical value.* relu(SiLU(h) − b): SiLU′ = 0 ⇔ e^h + h + 1 = 0 (root h* ≈ −1.28, memory for the value), m = h*/(1 + e^{−h*}).
M′(b) = −P(SiLU(h) > b) is ≡ −1 for b ≤ m and = −1 + P(h ∈ [h₁(b), h₂(b)]) for b > m with h₂ − h₁ ≍ √(b − m): a √ branch, not
analytic at b = m (an analytic function ≡ −1 on b < m would be ≡ −1). b = 0 (asymptotic critical value, h → −∞) is flat as in (ii).
*Realisable?* Yes, same premise as CE-3a: scalar thresholds trained by sign descent / SGD from a scalar parameter; S enters any
Moment (e.g. the energy E[a²] of an RMS normaliser: then E[a²] is itself the C^∞-flat function in (ii) with zero set {b ≥ 1}).
*What it refutes.* It refutes the definition of Ω in FRAMEWORK §3 (pivots, det D, energies, sign-read scalars, Muon
Frobenius): none of these removes {b + b′ = 0}, {b = ±1}, {b = m}. The target survives with a larger Ω′. *Is the transition set
closed, null, computable?* Closed (non-analytic set of any function is closed) and null for thresholded primitives (Prop K: it is a union of loci
{e_i = e_j}, {e_i = ±∞}, i.e. {g_i(g_j⁻¹(θ_j(c))) = θ_i(c)} and {θ_i(c) ∈ critical or asymptotic critical values of g_i}); the equations are explicit
given the analytic scalars θ_i(c) (zero testing of those is Richardson-hard in general; only an over-approximating removal is needed).
It is closed and null in all examples; X2/X3 show this is a property of tame primitives, not of thresholds.

### X2 — a fat Cantor non-analytic set (REFUTES the unrestricted target)

Let K ⊂ [0,1] be the Smith–Volterra–Cantor set (closed, nowhere dense, |K| = ½; every nonempty relatively open subset of K has
positive measure: in the stage-n interval J_n, |K ∩ J_n| ≥ 2^{−n−1} − 2^{−2n−1} > 0). g(t) = ∫_0^t 1_K, 1-Lipschitz, g′ = 1_K a.e.
Program: a = g(h), a′ = relu(h − c) with h ~ N(0,1) and the scalar threshold c ∈ U = ℝ. N(c) = E[g(h)(h − c)₊] = ∫_c^∞(h − c)g φ dh.
N′ = −∫_c^∞gφ, N″ = g(c)φ(c) (g continuous): N ∈ C². If N were analytic near c₀ then g = N″/φ and g′ would be analytic near c₀,
with g′ = 1_K a.e.: a continuous {0,1}-valued a.e. function on an interval is constant, so K ∩ I or I∖K is null for an
interval I ∋ c₀, contradicting |K ∩ I| > 0 for c₀ ∈ K and I∖K open nonempty. So N is non-analytic at **every point of K**:
the non-analytic set is closed, nowhere dense and of **positive measure**. *Realisable* in P450's setting (any Borel Lipschitz
activation g, a trained scalar threshold); not with the engine's primitives (finitely many kinks, Pfaffian). *Refutes* "closed
null complement of an explicit open good set" for general Lipschitz activations; **tameness (finitely many pieces/critical values) is
necessary**.

### X3 — a fat Cantor zero set (REFUTES the unrestricted target, C^∞ version)

K as above. Whitney (1934; memory): ∀ closed F ⊂ ℝ ∃ v ∈ C^∞(ℝ), v ≥ 0, v⁻¹(0) = F. Let θ ∈ C_c^∞ with θ = 1 on [−1,2] and
u = θv + (1−θ): u ∈ C^∞, u ≥ 0, u = 1 outside [−2,3] (bounded derivatives), u⁻¹(0) = K. G = φu, g = G″/φ = u″ − 2cu′ + (c²−1)u (C^∞, polynomial
growth). N(c) = E[g(h)(h−c)₊] = ∫_c^∞(h − c)G″ dh = G(c) = φ(c)u(c) (G, G′ → 0 at ∞): N ∈ C^∞, N ≥ 0, **zero set exactly K**, positive
measure, empty interior. Not a dichotomy-type set. Same realisability and conclusion as X2.

### X4–X5 — scalars inside arguments

**X5 (NA / scope).** sign(relu(h) − θ), h ~ N(0,1), θ a scalar: E = 1 (θ < 0), 1 − 2Φ(θ) (θ > 0), ½ (θ = 0): jump 1 → 0 at θ = 0, analytic
on each side, N(θ = 0) = ½. The atom {relu(h) = 0} (mass ½) coincides with the sign discontinuity exactly when θ = 0: NA fails
on the hypersurface {θ(c) = 0}, not on an open set. Inadmissible at every c (argument relu(h) − θ not CF); the transition locus is
**not** in Ω's list (θ is not read by a sign-type map alone). Realisable: sign descent on a vector whose gradient limit is
relu(h) − θ (a centred activation, θ a trained scalar). Refutes completeness of Ω, not the target.

**X8 (non-polynomial kernel, scalar inside).** Relative-ε Adam Q_ε̃(g) = ag/(√(b)|g| + ε̃): holomorphic in ε̃ on Re ε̃ > 0 uniformly in g
(|√b|g| + ε̃| ≥ Re ε̃), so (Lemma A) analytic; the strict typing rejects it (scalar inside a non-polynomial map) and a "Param rule" is needed:
**φ(z; θ(c)) is CH_poly whenever φ(z; ·) is holomorphic on a uniform polydisc with polynomial bound.** Likewise tanh(c·p(h)) for any polynomial p, c₀ ≠ 0:
poles at c = iπ(k+½)/p(h) lie on the imaginary axis, so the disc |c − c₀| < |c₀|/2 is pole-free with |tanh| ≤ C uniformly — analytic at c₀ ≠ 0,
but not CF-typable except through the scale carrier when p is homogeneous. These show the strict typing is conservative, not wrong.

## 6. Moving-direction models, Lion/sign thresholds, "unreasonable zeros" (no counterexample)

**Moving direction s(c) = E_Y[β(Y, a(Y,c))], β non-analytic at a = 0.** For a Gaussian (analytic-density) Y and a(y,c)
analytic, I tried: (i) a(y,c) = y − c (nondegenerate zero sweeping ℝ): s = convolution of β̃ with a Gaussian, entire. (ii) degenerate
persistent zero a = (y − c)^k: change y → y + c: s(c) = ∫β̃(y^k)φ(y + c)dy entire (the translation is a carrier shift). (iii) persistent
zero with a c-dependent order or a coincidence of two persistent zeros y = 0 and y = c (a = y²(y−c)²): collision at c = 0, a
hypersurface. (iv) Y = relu(Z) (atom at 0, boundary at 0): F(c) = ∫_0^∞|c − y|φ(y)dy has F″ = 2φ(c)1_{c>0}: kink of |c−y| at y = c meets the support
boundary y = 0 exactly at c = 0 (hypersurface: Prop K). The c-values where a(·,c) has a degenerate zero form the projection of
{a = ∂_ya = 0}; this has positive measure only if the degenerate zero persists along a p-dimensional family y*(c) (then it
is a carrier shift: harmless) — otherwise it is a null analytic subset. For atomic Y (finite batch) the singular set is ⋃_u{a_u(c) = 0},
hypersurfaces. **No positive-measure non-analytic set found for analytic ingredients and finitely many pieces; positive measure requires
a non-analytic building block (X2, X3).** I could not prove the general statement (needs o-minimal integration; Thm D4 territory).

**Lion/sign thresholds coincident on a fat set.** Thresholds θ_i(c) are analytic on the components of the previous good set: a coincidence
θ_i = θ_j is a zero set of an analytic function per component, null; by Prop S the union over (countably many) components and
stages remains closed null. A fat coincidence set would need θ_i − θ_j to be non-analytic (C^∞, e.g. flat as in X1(ii)) with
zero set of positive measure — possible only when an earlier stage already sat on a flat transition: zero sets of the flat M(b) of X1(ii)
are the interval {b ≥ 1} (open interior), not a fat Cantor set. So still: transitions = hypersurfaces, regions = open.

**Zeros on an open set with no structural reason (from §1 primitives).** On any open cell where N is analytic (Prop K / B′), N ≡ 0
on an open subset ⇒ ≡ 0 on the cell. So a zero on an open set is either a vector support zero (X1) or a cell-wide identity. Cell-wide
identities seen: Stein (D2), and an **exchange-symmetry zero** with no vector-wise zero: N(β) = E[h·g(h+β)g(−h+β)] ≡ 0 for every β, g
(h → −h exchanges the two factors, h is odd): realisable as ⟨h, a ⊙ a′⟩/n for a = g(h+β), a′ = g(−h+β); not detected by "a ≡ 0" tests and
not a Stein identity. It is consistent with the dichotomy (zero on the whole component, any c). I found no region-only
non-structural zero; deciding N ≡ 0 on a cell is Richardson-hard in general (given), but **Schwartz–Zippel-type**: on a cell,
N(c) ≠ 0 at one point proves N ≢ 0, and random c ∉ zero set a.s.

## 7. What the "explicit good set" must remove beyond FRAMEWORK §3 (for tame primitives)

Ω′ = Ω minus the union of the following analytic loci (each a hypersurface or all of U):
(a) coincidence of two kink locations of the same Gaussian direction (CE-3a: b + b′ = 0; X1 (i)); equivalently two CF-required arguments reading one
carrier with different shifts;
(b) θ(c) ∈ {critical values and asymptotic critical values of the thresholded activation} (X1 (ii),(iii));
(c) zeros of the coefficient γ(c) of any superlinear shift inside a non-polynomial argument (E2, E3: non-analytic exactly at γ = 0, analytic for γ ≠ 0 at
least for step/relu outermost, Prop Σ);
(d) scalars placed inside an argument with an atom, at the value that moves the atom onto a discontinuity (X5);
(e) onsets of structurally empty supports (the vector a vanishes identically): contained in (b) for thresholds.
Statement to prove (OPEN): for programs built from the §1 primitives, N is analytic on every component of U ∖ Ω′. Proven pieces: B′ (admissible
points), Prop K (1-D), Prop Σ (superlinear shifts, step/relu). Missing: several Gaussian directions with curved kink sets (tangency loci),
general Borel outermost functions with superlinear shifts.

## 8. Not done, and the most valuable next step

*Not done:* (1) multi-direction kinks with curved boundaries (tangency loci); I expect the same hypersurface structure from o-minimality
but cannot prove it without the conditional integration theorems. (2) General Borel outermost H in Prop Σ (only step, relu, periodic H with g = N²). (3) A fully
constructed realisable program for E3 (variance × shift). (4) Whether Lemma A's strict typing can be replaced by "H holomorphic in c with uniform polynomial
bound" systematically (the Param rule of X8 is the first step; it would make relu(tanh h − b) and tanh(c·p(h)) admissible by typing).

*Most valuable next step:* state and prove Theorem B″ = B′ + the Param rule + the 1-D kink principle (Prop K) + sector lemma (Prop Σ) with
Ω′ of §7 as a theorem for the single-Gaussian-direction fragment (this already covers CE-3a, CE-3b, X1, X5 and all
threshold-with-scalar programs); then add a tameness hypothesis on activations (finitely many pieces and (asymptotic) critical values) and cite
X2/X3 as the proof that it cannot be dropped.
