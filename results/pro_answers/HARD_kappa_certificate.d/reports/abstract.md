# abstract: certifiable statements about the width limit of a mean from finitely many widths

Piece `abstract` of HARD_kappa_certificate (target 2, abstract part). Check scripts and logs:
`results/pro_answers/HARD_kappa_certificate.d/abstract/{check_algebra.py,check_numerics.py}` (+ `.log`).
Labels: **proved** (full proof here or a classical theorem named), **numerical** (evaluation of a proved formula, or
an LP check), **heuristic**. No constant of any certificate below is fitted.

## 0. Setting, notation, engine facts

One population mean X(w) (one of A_g, B_g, A_h, B_h), F(t) = X(1/t), limit L = F(0+). h = 1/V.
Nodes t_0 = 2h (w = V/2), t_1 = h (V), t_2 = h/2 (2V); values x_{-1}, x_0, x_1 (x_j = X(2^j V)).

- d0 = x_{-1} - x_0, d1 = x_0 - x_1, **D0 = d0 - 2 d1**.
- Q1 = 2 x_1 - x_0 (two finest widths, linear in t), **T = x_{-1}/3 - 2 x_0 + (8/3) x_1 = Q1 + D0/3** (quadratic
  interpolant at 0), sum |weights| = 5.
- D0 = (3/2) h^2 [t_2,t_1,t_0]F = h^2 ∫ β(s/h) F''(s) ds/h with the hat β (0 at 1/2 and 2, peak 1 at 1, mass 3/4):
  D0 = (3/4) h^2 × (β-weighted mean of F''), mean point 7h/6.
- Engine: `tensor_engine/tp/kappa.py:667-676` (`_particle`: reports the 2V value x_1, "bias" = x_1 - T
  = d1 - D0/3, extra allowance |D0|/6, each plus a t-quantile se); widths loop `kappa.py:745`; premise
  `tensor_engine/assumptions.py:691-701` (`KAPPA_PARTICLE_BIAS`: |r(2V)| <= |c2|/(4V^2), "Not derived"); sampling
  premise `assumptions.py:718-722`; `TAIL` `kappa.py:71`; the doubling screen `kappa.py:689`.
- Budget (P411): quarter octave on a 4-mean ratio, all four relative errors e: e = tanh(ln 2 / 16) = 0.043295.
  If sampling takes relative share e_s per mean, width gets e_w = e - e_s (errors add; both are half-widths of the
  same interval).

Every "identified set" below is for exact node values; §A.7 gives the noisy version once for all.

---

## A. Minimax intervals (exact identified sets)

### A.1 Order = number of nodes (k nodes, bound on F^(k))  — **proved, sharp**

**Theorem A1.** Let 0 < τ_1 < ... < τ_k, F ∈ C^k[0, τ_k] (F^(k-1) Lipschitz suffices), p the interpolant of F at the
τ_i, T_k = p(0) = Σ a_i F(τ_i), a_i = Π_{j≠i} τ_j/(τ_j - τ_i), Π = Π τ_i. Then

    T_k - F(0) = (-1)^{k+1} Π ∫_0^{τ_k} b(s) F^(k)(s) ds / k!,

with b >= 0 the B-spline density of the nodes (0, τ_1, ..., τ_k) (∫ b = 1). Hence
(i) if l <= F^(k) <= u on [0, τ_k], then (-1)^{k+1}(T_k - F(0)) ∈ [l, u] Π / k!;
(ii) the identified set of F(0) given the k node values and l <= F^(k) <= u is exactly that closed interval;
in particular under |F^(k)| <= M it is [T_k - MΠ/k!, T_k + MΠ/k!].

*Proof.* F(0) - p(0) = [0, τ_1..τ_k]F · Π(0 - τ_i) and the divided difference of order k is ∫ b F^(k) / k! with the
B-spline b >= 0 (Hermite–Genocchi / Peano). Sharpness: F = p + c Π_i (t - τ_i) has the same node values, F^(k) = k! c,
F(0) = p(0) + c (-1)^k Π; c runs over [l, u]/k!. ∎

Three nodes: **T - L = F'''(ξ) h^3 / 6** (P411), identified set [T - u h^3/6, T - l h^3/6]; signed (one-sided)
bounds on F''' give one-sided certificates: F''' >= 0 ⇒ L <= T, F''' <= 0 ⇒ L >= T.
Geometric grid τ_i = t_min 2^{i-1}: Π/k! = t_min^k 2^{k(k-1)/2}/k!. Values (check_algebra.log):

| nodes (widths) | rule | bias bound | Σ|a_i| |
|---|---|---|---|
| 2V | x_1 | M_1 /(2V) | 1 |
| V, 2V | Q1 | M_2 /(4V^2) | 3 |
| V/2, V, 2V | T, weights (1/3, -2, 8/3) | M_3 /(6V^3) | 5 |
| V/4, V/2, V, 2V | (-1/21, 2/3, -8/3, 64/21) | M_4 /(6V^4) | 45/7 |
| V/2, V, 2V, 4V | same weights | M_4 /(96V^4) | 45/7 |
| V, 2V, 4V | (1/3, -2, 8/3) | M_3 /(48V^3) | 5 |
| V/4 .. 4V | (1/315, -2/21, 8/9, -64/21, 1024/315) | M_5 /(120V^5) | 51/7 |

M_j = sup_{[0, t_max]} |F^(j)|. The M_X form (|r(w)| <= M_X/w^3 at the three nodes only) gives 5 M_X/V^3 (P411);
the least such M_X is <= M_3/6, at which value 5 M_X/V^3 is 5x looser than A1 (three separate magnitude bounds
lose the sign structure of the kernel); in exchange it needs no extension of F between widths.

### A.2 Order below the number of nodes; order above — **proved** (duality), LP values **numerical**

**Proposition A2 (order above).** With k nodes and only a bound on F^(j), j > k, the identified set is R: add
c Π(t - τ_i), whose j-th derivative vanishes. So three widths need a constant of order <= 3; a 4th width is required
before M_4 is usable. **proved.**

**Theorem A3 (order below; all sound linear rules, and exactness).** Let j <= k and |F^(j)| <= M on [0, τ_k].
For a ∈ R^k with Σ a_i τ_i^m = δ_{m0} (m < j) let K_a(s) = Σ a_i (τ_i - s)_+^{j-1}/(j-1)!. Then
Σ a_i F(τ_i) - F(0) = ∫ K_a F^(j), so F(0) ∈ I_a = [a·y - M ||K_a||_1, a·y + M ||K_a||_1], and the identified set is
exactly ∩_a I_a (closure).

*Proof.* The identity is Taylor's formula with integral remainder (the polynomial part cancels by the moment
conditions). Exactness: sup F(0) is the sup of a linear functional of g = F^(j) over {|g| <= M} ∩ {k - j linear
constraints fixing the order-j divided differences}; the image of the weak-* compact convex ball under finitely many
integral functionals is compact convex, and a supporting hyperplane at the top of the fibre over the data gives
multipliers, i.e. another admissible a; when the data sit on the relative boundary of the image the infimum is
approached, not attained. (Krein's L-problem of moments.) ∎

**Corollary A4 (three nodes, bound on F'' only) — proved, exact closed form** (LP-verified to 5 digits,
check_numerics.log). With δ = D0/(M_2 h^2) (|δ| <= 3/4 is necessary: a larger |D0| refutes M_2),

    identified set = [ Q1 - M_2 h^2 (1/8 + ψ(-δ)),  Q1 + M_2 h^2 (1/8 + ψ(δ)) ],
    ψ(δ) = 1/8 for δ >= -1/4;   ψ(δ) = u - u^2 - 1/8, u = sqrt((δ + 3/4)/2), for -3/4 <= δ <= -1/4.

*Proof.* L - Q1 = ∫_0^h w F'', w(s) = s on [0, h/2], h - s on [h/2, h]; the only constraint is ∫ β F'' = D0/h^2
(units of h). On [0, h/2] F'' is unconstrained (contributes ± M h^2/8). On [h/2, 2h] the maximiser is bang-bang in
the likelihood ratio w/β, which decreases on [h/2, h] and is 0 on [h, 2h]: g = +M on [h/2, h/2 + u h], -M after;
the constraint gives u, the value is M h^2 (u - u^2 - 1/8); for δ >= -1/4 the part on [h, 2h] absorbs the
constraint. ∎

Consequences. (a) For |D0| <= M_2 h^2/4 the set is Q1 ± M_2 h^2/4: **the coarsest node is worthless under an F''
bound** unless the observed curvature is at least a third of its maximum; the worst-case radius is M_2/(4V^2).
(b) **numerical** (LP, zero data, check_numerics.log): worst-case radius / (M h^j) for other designs —

| nodes/h | j=1 | j=2 | j=3 | j=4 | j=5 |
|---|---|---|---|---|---|
| 1/2, 1, 2 | 0.5 | 0.25 | 1/6 | – | – |
| 1/2, 1, 2, 4 | 0.5 | 0.25 | 0.165865 (finest-3 rule: 0.166667) | 1/6 | – |
| 1/4, 1/2, 1, 2 | 0.25 | 0.0625 | 0.020733 (0.020833) | 1/96 | – |
| 1/4 .. 4 | 0.25 | 0.0625 | 0.020730 | 0.010121 (0.010417) | 1/120 |

So **the Lagrange rule on the j finest nodes is minimax-optimal to within 3%** on dyadic grids; extra coarser nodes
buy at most 0.5% (j = 3) of worst-case radius. Their value is elsewhere (§B: they make the constant *relative*, and
they refute false constants).

**Crossover (which order is cheapest) — proved.** On the j finest nodes the bound is M_j Π_j/j!, and
Π_{j+1}/Π_j is the (j+1)-th finest node τ_(j+1). Order j+1 beats order j iff

    M_{j+1} / M_j < (j+1) / τ_(j+1).

At V/2, V, 2V: M_2 (2 nodes) beats M_1 iff M_2/M_1 < 2V (128); **M_3 (3 nodes) beats a derived M_2 iff
M_3/M_2 < 3V/2 (96 at V = 64)**; with V/4 added, M_4 beats M_3 iff M_4/M_3 < V. So yes: a derived F'' bound with
the two-node rule Q1 beats a loose F''' bound exactly when M_3 > 96 M_2 at V = 64. If derivatives grow like
M_j ≈ K j!/τ^j (F with a natural t-scale τ, e.g. 1/(1 - t/τ)), order j+1 helps iff τ > τ_(j+1): **raising the order
helps iff the function's own scale in t exceeds the coarsest node used**; below that scale every extra order makes
things worse, and the first-order statement |x_1 - L| <= M_1/(2V) is the best available.

### A.3 Analytic and bounded on a region — **proved**

**Theorem A5 (majorant class, sharp).** Suppose F(t) = Σ_{m>=0} c_m t^m on |t| < R, R > τ_k, with |c_m| <= C R^{-m}
for all m >= k (for example: F analytic with |F| <= C on the complex disc |t| < R, by Cauchy). Then

    |T_k - F(0)| <= C Π_i τ_i/(R - τ_i),

with equality for F = C/(1 - t/R). Three nodes, x = h/R < 1/2:  C x^3/((1 - 2x)(1 - x)(1 - x/2)).

*Proof.* T_k - F(0) = Σ_{m>=k} c_m e_m, e_m = Σ a_i τ_i^m = (-1)^{k+1} Π · h_{m-k}(τ) >= 0 in absolute value with one
sign (complete homogeneous symmetric polynomials of positive nodes are positive), so the sup over the class is
attained at c_m = ± C R^{-m}, i.e. at C/(1 - t/R), whose divided difference at (0, τ) is C / Π(R - τ_i). ∎
(check_algebra.py verifies e_m ∈ (0, 2^m/3) for the three nodes and the closed form.)

**Theorem A6 (bounded analytic on a region, minimax radius, sharp).** Let Ω be a simply connected region symmetric
about the real axis with 0, τ_i ∈ Ω, φ: Ω → unit disc conformal, φ(0) = 0. If |F| <= K on Ω and g is any function
analytic on Ω with g(τ_i) = F(τ_i), |g| <= K_g (e.g. the Lagrange polynomial with K_g = sup_Ω |p|), then

    |F(0) - g(0)| <= (K + K_g) Π_i |φ(τ_i)|,

and sup{ |F(0)| : |F| <= K on Ω, F(τ_i) = 0 } = K Π |φ(τ_i)| exactly (Blaschke product). For the disc |t| < R:
Π |φ(τ_i)| = Π τ_i / R (= (h/R)^3 for the three nodes).

*Proof.* B = Π (φ - φ(τ_i))/(1 - φ(τ_i) φ) has modulus 1 on ∂Ω, zeros exactly at the nodes; (F - g)/B is analytic and
bounded by K + K_g (maximum principle), and |B(0)| = Π |φ(τ_i)|. K·B itself attains the second statement. ∎

**The region must contain a full neighbourhood of t = 0 — proved negative.** If Ω has 0 on its boundary (e.g. the
disc |t - c| < c, i.e. X analytic and bounded on the half-plane Re w > 1/(2c), a far more natural-looking premise),
nothing is identified: b(w) = Π_i (w - w_i)/(w + w_i - 2w_*) is real, bounded by 1 on Re w > w_*, zero at the three
widths, and → 1 as w → ∞. F = x_0 + (L - x_0) b has node values x_0 and any limit L. (For w_* = 0 its t-series has
radius 1/(2V) < t_max, consistent with A5.)

**What the quarter-octave budget needs** (**numerical** evaluation of A5, check_numerics.log; "|w| >" is the complex
width radius V x outside which the 1/w series must converge with the Cauchy bound C):

| design | C/centre = 1 | 2 | 10 | 100 |
|---|---|---|---|---|
| V/2, V, 2V | R >= 4.09/V (|w| > 15.7) | 4.81/V (13.3) | 7.34/V (8.7) | 14.4/V (4.4) |
| + V/4 | 5.33/V (12.0) | 5.85/V (10.9) | 7.57/V (8.5) | 11.8/V (5.4) |
| + 4V | 2.66/V (24.0) | 2.93/V (21.9) | 3.79/V (16.9) | 5.89/V (10.9) |
| V/4 .. 4V | 4.22/V (15.2) | 4.37/V (14.7) | 4.95/V (12.9) | 6.50/V (9.9) |

So a single pair (C, R): "the 1/w expansion converges and is bounded by C ≈ centre for complex |w| > V/4 ≈ 16"
certifies V = 64. The bound is sharp, so the requirement is real: sol's inverse-Gram toy 1/(1 - 24.25 t) (pole at
w = 24.25, x = 0.379) has exact extrapolation error 0.44618 = A5's formula. A finer 4th width relaxes the radius
by 1.5x; a coarser one tightens it (it must contain 4/V). Caveats: (1) K, C are bounds on the *complex*
continuation, not on the real observable; a bound on the reals gives nothing (§E). (2) Finite-width expansions are
in general asymptotic, not convergent; the premise is false whenever the mean has a singularity at a real or complex
width beyond V x (rank transitions of the conditioning: w ≈ (q+1)/4). `assumptions.py:697` records the same finding
from P112 ("local analyticity cannot certify the remainder").

### A.4 Sign-regularity: constant-free brackets — **proved**

**Theorem A7.** From A1, T_j - L = (-1)^{j+1} F^(j)(ξ_j) Π_j / j! for the rule on the j finest nodes
(T_1 = x_1, T_2 = Q1, T_3 = T). If F^(i) and F^(j) have constant known signs σ_i, σ_j on [0, t_max], then L lies on
the side of T_i given by (-1)^i σ_i and of T_j given by (-1)^j σ_j. A two-sided bracket results iff
(-1)^{i+j} σ_i σ_j = -1:

| premise (signs on [0, 2/V]) | certified set for L | width |
|---|---|---|
| F' F'' >= 0 (monotone and convex/concave the same way) | between Q1 and x_1 | |d1| |
| F'' F''' >= 0 | between Q1 and T | |D0|/3 |
| F' F''' <= 0 | between T and x_1 | |d1 - D0/3| |

The first two are the exact identified sets (closure) under their sign premises when the data are consistent with
them; the third is sound but not exact (F''' <= 0 with F' >= 0 excludes a neighbourhood of x_1).
*Proof of exactness for the second:* T is attained by the quadratic interpolant; Q1 is approached by F'' = 0 on
[0, h], F'' = c (t - h)_+ after (C^{2,1}, F''' >= 0, one free constant to match x_{-1}); convexity of the class gives
the interval. The first row is the same argument one order down (flat, resp. linear, on [0, h/2]). ∎

Remarks. (1) The third row is the engine's own reported number: `_particle`'s "bias" is x_1 - T
(`kappa.py:672`). So **"|x_1 - L| <= |bias|" is a theorem under the two sign premises F'·F''' <= 0** — and no finite
multiple of it is a theorem without them (§E). (2) Absolutely monotone F (all derivatives >= 0, e.g. series in t
with nonnegative coefficients such as inverse-moment means 1/(1 - ct)) gives the tightest bracket [Q1, T].
Completely monotone F in t (alternating signs) gives **no** bracket: every rule errs to the same side; the identified
set is [max(x_1, Q1, T), ∞) (a + b e^{-st} with s → ∞). (3) What is free: if X(w) = E f(mean of n = m w exchangeable
terms) with f convex, then E f(mean_n) is nonincreasing in n and >= f(μ) (Jensen; classical for sample means and
U-statistics), so **L <= x_1 holds with no constant** (>= for concave). No higher sign is free: f(x) = x^4 gives
F(t) = 3σ^4 t^2 + κ_4 t^3 (in t = 1/n), whose F''' has the sign of the excess kurtosis of the summands. **proved.**
So the natural classes give one free one-sided bound for convex/concave continuations; a second sign must be derived.

### A.5 Optimised grids under cost(w) ∝ w^γ — formula **proved**, optima **numerical**

Model (stated): independent replicas per width, R_i at width w_i, equal per-replica sd σ, cost C = Σ R_i w_i^γ,
bias bound M Π/k! (A1), sampling half-width z·sd. For fixed nodes the optimal allocation is
R_i ∝ |a_i| w_i^{-γ/2} (Cauchy–Schwarz), giving sampling half-width z σ W^{γ/2} N / sqrt(C), W the finest width,
N = Σ |a_i| (t_min/τ_i)^{γ/2}. Minimising bias + sampling over W:

    error* = c_{k,γ} · (M P/k!)^{(γ/2)/(k+γ/2)} · (z σ N / sqrt C)^{k/(k+γ/2)},   P = Π τ_i/t_min,

so **error* ∝ C^{-k/(2k+γ)}** (k = 3: C^{-0.43}, C^{-0.40}, C^{-0.375} for γ = 1, 1.5, 2) and the grid enters only
through J = (P^{γ/2} N^k)^{1/(k+γ/2)}:

| k, γ | J at ratio 2 | best geometric ratio (J) | best free ratios (J) |
|---|---|---|---|
| 2, 1 | 2.548 | 6.85 (1.741) | same |
| 2, 2 | 2.321 | 3.73 (2.000) | same |
| 3, 1 | 4.650 | 5.00 (2.731) | 7.85, 2.09 (2.564) |
| 3, 1.5 | 4.571 | 3.74 (3.309) | 5.43, 1.90 (3.114) |
| 3, 2 | 4.532 | 3.09 (3.751) | 4.26, 1.77 (3.542) |
| 4, 1 | 6.971 | 4.10 (4.014) | — |
| 4, 2 | 7.725 | 2.72 (6.547) | — |

(free ratios listed as τ_2/τ_1, τ_3/τ_2 from the finest node.) Reading: at equal cost **the dyadic grid is 1.3x
(γ = 2) to 1.8x (γ = 1) worse than the optimum**; the optimum spreads the two finest nodes by 4–8x and keeps most
replicas at the cheap coarse widths. Caveats: M must then hold on the longer interval [0, t_max]; the engine pairs
replicas across widths (`kappa.py:745`), which replaces N by sqrt(a^T Corr a) and favours closer nodes; rank
refusals bound the coarsest width from below (P411: 2BP < 4 w_min). The table is a planning statement, not a
certificate input.

### A.6 Summary of A in one sentence

With three exact means, the certified set for L is: R under smoothness alone; T ± M_3/(6V^3) under a third-derivative
bound (exact); Q1 ± M_2/(4V^2) under a second-derivative bound (exact up to the D0-dependent trimming of A4);
T ± C x^3/((1-2x)(1-x)(1-x/2)) under a Cauchy majorant (exact); and a constant-free bracket under two derived signs.

### A.7 Noisy node values (the certified interval formula) — **proved**

Let the simultaneous region be |ȳ_i - F(τ_i)| <= ε_i for all nodes with probability >= 1 - α (or directly on a
contrast: |Σ a_i ȳ_i - Σ a_i F(τ_i)| <= ε_a, which paired replicas give with one interval per contrast). For any
linear rule a and deterministic bias interval [β_-, β_+] ∋ (Σ a_i F(τ_i) - L):

    L ∈ [ a·ȳ - ε_a - β_+ ,  a·ȳ + ε_a - β_- ],   ε_a <= Σ |a_i| ε_i,   coverage >= 1 - α.

For the data-dependent certificates (A4, A7, §B) the endpoints are monotone or bilinear in (T, Q1, D0, Δ_3); take
the worst case over the confidence box of those contrasts (corner evaluation; for products m·D0 with m ∈ [m_-, m_+]
and D0 ∈ [D̂0 ± ε_D]: the four corners). A consistency test of the premise that fails anywhere in the box
(e.g. |D0| <= 3 M_2 h^2/4, 6|Δ_3| <= M_3) only *weakens* a refutation; a sound engine refuses when the whole box
violates it and otherwise reports the worst case.

---

## B. One-constant observable bounds

### B.0 What "one constant" can mean — **proved**

Write L = Q1 + S·D0 (S = (L - Q1)/D0 is the "tail ratio"; S = 1/3 for an exact quadratic). Then T - L =
(1/3 - S) D0 identically. Any certificate of the form "T - L ∈ [m_-, m_+]·D0" **is** the premise S ∈ [1/3 - m_+,
1/3 - m_-]; by non-identification (P411; §E) S is unconstrained by the data, so the constant must speak about
t ∈ [0, 1/(2V)) (unobserved widths). The question is therefore which *derivable* quantity bounds S most cheaply.
Three answers, in decreasing strength of the bound and of the premise; all are scale-free in the amplitude of F.

### B.1 Three widths, relative variation of F'' — **proved, sharp**

**Theorem B1.** Suppose F'' does not change sign on [0, 2/V] and sup|F''| <= κ inf|F''| (κ >= 1). Then

    L - Q1 ∈ (D0/3)·[l(κ), u(κ)] ⊂ (D0/3)·[1/κ, κ],     T - L ∈ (D0/3)·[1 - u(κ), 1 - l(κ)],
    u(κ) = max_{a ∈ [1/2,1]} (1 + (κ-1)(1 - 2(1-a)^2)) / (1 + (κ-1)(4/3)(a - 1/2)^2),
    l(κ) = min_{a ∈ [1/2,1]} (1 + (κ-1)·2(1-a)^2) / (1 + (κ-1)(1 - (4/3)(a - 1/2)^2)),

and [l, u] is sharp (approached within the class). In particular **|T - L| <= (κ - 1)|D0|/3**, and
u(κ) - 1 ≈ 0.8(κ - 1) for κ near 1. Values (check_numerics.log): κ = 1.25: [0.836, 1.195]; 1.5: [0.721, 1.380];
2: [0.569, 1.732]; 3: [0.404, 2.386]; 5: [0.259, 3.590].

*Proof.* L - Q1 = (h^2/4) ∫ ŵ F'' and D0/3 = (h^2/4) ∫ β̂ F'' with probability densities ŵ (on [0, h]: 4s, 4(1-s) in
units of h) and β̂ = (4/3)β (on [h/2, 2h]). The ratio of two means of a function with values in [m, κm] lies in
[1/κ, κ]. Sharp: a ratio of linear functionals over {1 <= g <= κ} is extremised at g = 1 + (κ-1) 1_A with A a
super-level set of ŵ/β̂ (Dinkelbach / Neyman–Pearson); ŵ/β̂ is +∞ on [0, 1/2), decreasing on [1/2, 1], 0 after, so
A = [0, a]; ŵ[0,a] = 1 - 2(1-a)^2, β̂[0,a] = (4/3)(a-1/2)^2. ∎

Comparison with sol's geometric-tail interval: Theorem B1's premise implies D_{j+1}/D_j ∈ [1/(4κ), κ/4] for every
dyadic level (each D_j is (3/4) h_j^2 times a mean of F''), which is sol's premise with ℓ = 1/(4κ), q = κ/4 and gives
|T - L| <= 4(κ-1)|D0|/(3(4-κ)), finite only for κ < 4. B1 is tighter at every κ (0.026 vs 0.046 |D0| at κ = 1.1;
0.244 vs 0.667 at κ = 2) and has no threshold. **proved.**

### B.2 Three widths, third derivative relative to the limiting curvature — **proved, sharp**

**Theorem B2.** Let Λ_0 = sup_{[0,2/V]} |F'''| / |F''(0)| (F''(0) = 2 c_2, the 1/w^2 coefficient). If
7Λ_0/(6V) < 1, then

    |T - L| <= (2Λ_0/(9V)) / (1 - 7Λ_0/(6V)) · |D0|,

with equality for cubics (F''' constant of sign opposite to F''(0)).

*Proof.* T - L = (h^3/6) × (K-mean of F''') (A1); D0 = (3/4)h^2 × (β̂-mean of F''), and the β̂-mean is at least
|F''(0)| - sup|F'''| · E_β̂[s] = |F''(0)|(1 - 7hΛ_0/6) in absolute value. Equality: check_algebra.py. ∎

This strictly improves astra's η-interval when η is obtained the only way currently on the table (from a
third-derivative bound, η = (2/(3V)) Λ_0): astra's multiplier 8η/(3 - 15η) = (16Λ_0/(9V))/(1 - 10Λ_0/(3V))
against (2Λ_0/(9V))/(1 - 7Λ_0/(6V)): **8x smaller leading constant and threshold Λ_0 < 6V/7 instead of 3V/10**
(the nodewise η-premise is weaker than a derivative bound, hence its looser sharp constants). Λ_0 has the dimension
of a width: it is the width scale at which the cubic term overtakes the quadratic one.

### B.3 Four and five widths — **proved** (multipliers' sharp values **numerical**)

Let Δ_3 be the third divided difference of the four node values, T_4 the 4-node extrapolant. For either choice of
the 4th width, **T - T_4 = h^3 Δ_3** (Newton), and T_4 - L = -F''''(ξ) Π_4/24.

**Theorem B3.** Suppose F''' does not change sign on [0, t_max] and sup|F'''| <= κ_3 inf|F'''|. Then
T - L ∈ h^3 Δ_3 · [l_3, u_3] ⊂ h^3 Δ_3 [1/κ_3, κ_3], i.e. **|T_4 - L| <= max(u_3 - 1, 1 - l_3) · |T - T_4|**, with
sharp [l_3, u_3] (same proof as B1 with the two B-spline densities):

| κ_3 | 4th = V/4 (t_max = 4/V) | 4th = 4V (t_max = 2/V) |
|---|---|---|
| 1.25 | [0.853, 1.171] | [0.982, 1.021] |
| 2 | [0.607, 1.629] | [0.951, 1.079] |
| 3 | [0.450, 2.162] | [0.931, 1.145] |
| 5 | [0.305, 3.084] | [0.913, 1.261] |

What a 4th width buys, precisely:
1. **It does not lower the order of an absolute constant.** Under M_2 alone the worst-case radius stays M_2 t_min^2
   (t_min the finest node; A4 and the LP table); under M_3 it improves by <= 0.5% (coarse 4th) or by the trivial 8x of a finer grid (4V).
   An M_4 becomes usable (A2) and helps iff M_4/M_3 < V (coarse 4th) — iff the t-scale of F exceeds 4/V.
2. **It makes the third-order constant observable up to a dimensionless factor.** Δ_3 = F'''(ζ)/6 is measured;
   the premise shrinks from a number M_3 with units (width^3 × amplitude) to "F''' keeps its sign and varies by at
   most κ_3 on [0, t_max]". With the *finer* 4th width the two averaging kernels nearly coincide and the result is
   strikingly tight: κ_3 <= 2 gives |T_4 - L| <= 0.079 |T - T_4|, κ_3 <= 5 gives 0.26 |T - T_4|.
3. **It refutes false constants**: 6|Δ_3| <= M_3 and (5 widths) the ratio of the two available Δ_3's (or Δ_2's)
   must lie in the sharp range of B3/B1; the cubic control has Δ_3 = ε V^3 ≠ 0 at any 4th width (§E).
5 widths repeat the pattern one order up (Δ_4 observed, premise κ_4, rule T_5, M_5/(120 V^5)); with noise the
amplification Σ|a| grows only to 51/7, but Δ_4 is a fourth difference of noisy means and is rarely resolvable.

Honest limit: κ_2, κ_3, Λ_0 all require a **lower** bound on a derivative on [0, 1/(2V)) (no sign change). Deriving
them is not easier than deriving M_3 when the coefficient c_2 (resp. c_3) is not known to be bounded away from 0; as
*Stated* premises they are far milder than an unanchored number, partly testable (item 3), and they yield intervals
proportional to observed contrasts instead of to a worst-case amplitude.

**Which single constant is weakest?** Implications (all **proved** above): Λ_0 < 6V/7 ⇒ κ_2 <= (1 + 2Λ_0/V)/(1 -
2Λ_0/V) when 2Λ_0/V < 1 (F'' varies by at most 2h·sup|F'''| around F''(0)) ⇒ sol's (ℓ, q) = (1/(4κ_2), κ_2/4) ⇒ the
tautological tail-ratio bound of B.0. Astra's η is implied by Λ_0 (η = 2Λ_0/(3V)) and is not comparable with κ_2.
The weakest *pointwise smoothness* premise with a sharp finite multiplier at 3 widths is κ_2 (order 2, dimensionless);
at 4 widths it is κ_3.

---

## C. Debiasing instead of extrapolating

### C.1 Randomised multilevel (single-term) estimators — **proved**

Levels ℓ = 0, 1, ..., widths w_ℓ = w_0 2^ℓ. Δ_0 = X̂_0, Δ_ℓ = X̂_ℓ - X̂_{ℓ-1}^{coarse} for ℓ >= 1, where the
coarse term has the *marginal law* of a width-w_{ℓ-1} replica (antithetic: the average of two such). N independent
with P(N = ℓ) = p_ℓ > 0, Z = Δ_N/p_N. v_ℓ = E Δ_ℓ^2, μ4_ℓ = E Δ_ℓ^4, cost c_ℓ ≍ 2^{γℓ}.

**Theorem C1.**
(a) Z is integrable iff Σ E|Δ_ℓ| < ∞ (independently of p); then E Z = lim F(1/w_ℓ) = L. No rate constant enters.
(b) E Z^2 = Σ v_ℓ/p_ℓ, E Z^4 = Σ μ4_ℓ/p_ℓ^3, E cost = Σ p_ℓ c_ℓ.
(c) A law with finite variance and finite expected cost exists iff **Σ sqrt(v_ℓ c_ℓ) < ∞** (optimal p ∝ sqrt(v/c)).
(d) A law with finite fourth moment and finite expected cost exists iff **Σ μ4_ℓ^{1/4} c_ℓ^{3/4} < ∞**
    (optimal p ∝ (μ4/c)^{1/4}).
(e) With v_ℓ ≍ 2^{-βℓ} and μ4_ℓ ≍ v_ℓ^2: (c) ⇔ β > γ; (d) ⇔ β > 3γ/2.

*Proof.* (a) E|Z| = Σ p_ℓ E|Δ_ℓ|/p_ℓ; E Z telescopes. (b) direct. (c) (Σ sqrt(v c))^2 <= (Σ v/p)(Σ p c) with equality
at p ∝ sqrt(v/c). (d) Hölder with exponents 4, 4/3: Σ μ4^{1/4} c^{3/4} = Σ (μ4/p^3)^{1/4} (p c)^{3/4} <=
(Σ μ4/p^3)^{1/4} (Σ p c)^{3/4}, equality at p^4 ∝ μ4/c. (e) geometric sums; μ4 >= v^2 always, so (d) fails whenever
Σ v^{1/2} c^{3/4} = ∞. ∎

| coupling | L2 rate of Δ | β | finite variance + cost | finite 4th moment + cost |
|---|---|---|---|---|
| plain (nested or independent) | w^{-1/2} | 1 | **never** for γ >= 1 (needs γ < 1) | needs γ < 2/3 |
| antithetic (2w = two halves of w) | w^{-1} | 2 | **iff γ < 2** | **iff γ < 4/3** |

So: with plain coupling there is no admissible level law at all on γ ∈ [1, 2]; with antithetic coupling there is one
for γ < 2, but for γ ∈ [4/3, 2) *every* finite-cost law has infinite fourth moment, so a kurtosis premise (the
P410 Fieller certificate assumes kurtosis <= 9) cannot hold; only for γ < 4/3 is the present sampling certificate
even compatible with debiasing. For γ = 1, geometric p_ℓ ∝ 2^{-rℓ}, r ∈ (1, 4/3): E Z^4/(E Z^2)^2 = k_Δ ×
(1 - 2^{r-2})^2/((1 - 2^{-r})(1 - 2^{3r-4})) = 1.05 k_Δ (r = 1.1), 1.33 k_Δ (r = 1.2), 3.7 k_Δ (r = 1.3)
(k_Δ = sup μ4_ℓ/v_ℓ^2; **numerical** evaluation of (b)); expected cost factor Σ p_ℓ 2^ℓ = (1 - 2^{-r})/(1 - 2^{1-r}).

**What quantitative premise remains — proved.**

**Proposition C2 (the kurtosis premise is a remainder premise in disguise).** For any ℓ*, with π = P(N > ℓ*):

    |L - F(1/w_{ℓ*})| = |E[Z; N > ℓ*]| <= (E Z^4)^{1/4} π^{3/4}   (Hölder).

Conversely, without a moment premise no confidence procedure can work: two mean curves that agree up to level ℓ* and
differ by δ beyond it give identical data laws on the event that none of R replicas draws N > ℓ*, of probability
(1 - π)^R; an interval procedure with coverage 1 - α for both has length >= δ with probability >= (1 - π)^R - 2α. ∎

So unbiasedness is free, but the *certificate* needs a bound on E Z^2 (Chebyshev) or E Z^4 (Fieller): bounds on
v_ℓ, μ4_ℓ **for all ℓ**, i.e. again about unobserved widths. The difference from M_X is the order of smoothness:
for an antithetic block (a, b the two half means, f the continuation),

    |f((a+b)/2) - (f(a) + f(b))/2| <= L_2 |a - b|^2 / 8      (sharp; second-order Taylor at the midpoint),
    E|a - b|^4 <= (12 m_2^2 + (2 m_4 + 6 m_2^2)/n)/n^2       (n terms per half, m_j centred moments of the summand norm),

so v_ℓ <= (L_2^2/64)(12 m_2^2 + ...)/n_ℓ^2 needs **L_2 and m_2, m_4** (and μ4_ℓ needs m_8), against **L_4, L_5, L_6
and m_2..m_6** for sol's M_X. *Strength comparison:* the debiasing premise is two orders of differentiability
instead of six, and a *strong* (L2) rate instead of a third-order *weak* expansion; it does not need the 1/w
expansion to exist at all (fractional terms like the Adam w^{-3/2} of P411 are harmless: only Σ E|Δ_ℓ| < ∞ and the
moment bounds matter). What it needs that M_X does not: a coupling of widths w and 2w whose halves are exact
width-w replicas. **heuristic** for the engine: in a multi-layer particle program the halves of a 2w system are not
width-w systems (they interact through 2w-particle averages); the halves must be separate width-w programs driven by
the same draws, and the w^{-1} antithetic rate through Gaussian conditioning, normalisers and the step is then a
smoothness statement about the tape (proved in the literature for single nested expectations and McKean–Vlasov
systems, not for this tape). The deterministic alternative (MLMC truncated at a top level) needs a weak-bias bound at
the top level, i.e. M_X again.

### C.2 Limit-direct evaluation — **proved**

Applies if the limit is a finite composition of expectations over laws that can be sampled directly with N draws
(no tape): θ_0 given, θ_l = G_l(θ_{l-1}) := E g_l(ζ; θ_{l-1}) ∈ R^{d_l} (l = 1..k), X_∞ = Ψ(θ_k).
Plug-in with fresh independent draws per layer: θ̂_l = N_l^{-1} Σ_i g_l(ζ_i^{(l)}; θ̂_{l-1}), X̂ = Ψ(θ̂_k).
Continuations H_l = Ψ∘G_k∘...∘G_{l+1} (H_k = Ψ, H_0(θ_0) = X_∞).

**Theorem C3 (first-order certificate; only second derivatives of the continuations and variances).** Let U_l be
convex sets with θ̂_l ∈ U_l a.s. and G_l(U_{l-1}) ⊂ U_l; H_l ∈ C^2(U_l) with λ_l^- |v|^2 <= D^2 H_l[v, v] <=
λ_l^+ |v|^2 (so L_2^{(l)} = max|λ_l^±|); s_l^2 >= sup_{θ ∈ U_{l-1}} tr Cov g_l(ζ; θ) (and s_l^-2 the inf). Then

    Σ_l min(λ_l^- s_l^2, λ_l^- s_l^{-2}) / (2 N_l)  <=  E X̂ - X_∞  <=  Σ_l max(λ_l^+ s_l^2, λ_l^+ s_l^{-2}) / (2 N_l),
    in particular   |E X̂ - X_∞| <= Σ_{l=1}^k L_2^{(l)} s_l^2 / (2 N_l).

No first-derivative (Lipschitz) constant and no higher derivative enters, and there is no further remainder: the
bound is exact, sharp for quadratic H_l.

*Proof.* θ̂_l = G_l(θ̂_{l-1}) + ε_l with E[ε_l | F_{l-1}] = 0 and E[|ε_l|^2 | F_{l-1}] = tr Cov g_l(·; θ̂_{l-1})/N_l
(fresh draws: the layer map is conditionally unbiased). Telescoping, E X̂ - X_∞ = Σ_l E[H_l(θ̂_l) -
H_l(G_l(θ̂_{l-1}))] since H_{l-1} = H_l∘G_l. Taylor with integral remainder on the segment (inside convex U_l):
H_l(G + ε) - H_l(G) = DH_l(G) ε + ∫_0^1 (1-s) D^2H_l(G + sε)[ε, ε] ds; the linear term has conditional mean 0 and the
quadratic one lies in [λ^-, λ^+]|ε|^2/2. ∎

Second-order (bias-corrected) form, one layer, Φ = H: E Φ(Ȳ_N) = Φ(μ) + D^2Φ(μ):Σ/(2N) + R,
|R| <= |D^3Φ(μ)| m_3/(6N^2) + L_4 (3 m_2^2 + m_4/N)/(24 N^2) (third-order Taylor; E|Ȳ-μ|^4 <= (3 m_2^2 + m_4/N)/N^2).

Certificate: R iid replicas of X̂ give a sampling interval for E X̂ (their kernel is new: the moment premise must be
stated for it), widened by the bias interval above. Budget: with equal N, L_2 s^2 k/(2N) <= e_w · centre, e.g.
N = 10^6, k = 10: L_2 s^2/centre <= 8659 at e_w = e — a requirement on second derivatives only, and it scales with
N (cheap) instead of V^3 (expensive).

**What must be derived for C3:** (1) that the limit *is* such a finite composition with finite-dimensional θ_l
(kernels / sufficient statistics) and directly samplable ζ — a structural fact about the program, not a number;
(2) L_2^{(l)}: sup of the Hessian of each continuation over U_l; (3) s_l^2 (a variance of the declared law: closed
form, quadrature, or the trivial bound from boundedness); (4) the sets U_l: if a continuation is singular somewhere
(division by a normaliser, matrix square root at a rank-deficient kernel) U_l must stay away from it with
probability one or a tail term must be added. Remarks: (i) an outer ratio (κ = E b/E a) should not be put inside Ψ:
means enter Fieller linearly and need no L_2. (ii) **heuristic** (classical identity, not checked against the
engine): for Gaussian layers with covariance θ, ∂_θ E f(z) = (1/2) E ∂^2 f, so one layer's contribution to L_2 costs
four derivatives of the layer's integrand in Gaussian mean (not pointwise): bounded for SiLU, and kinks are
integrated.

**Theorem C4 (nested antithetic MLMC, unbiased with no derivative constant).** One layer: Y_i iid with mean μ,
finite variance; n_ℓ = n_0 2^ℓ; Δ_0 = Φ(Ȳ_{n_0}), Δ_ℓ = Φ((a+b)/2) - (Φ(a) + Φ(b))/2 with a, b the means of two
independent halves of n_{ℓ-1} draws; Z = Δ_N/p_N.
(a) If Φ is Lipschitz with *some* (unknown) constant, Z is unbiased for Φ(μ): E|Δ_ℓ| <= Lip · sqrt(tr Σ/(2 n_{ℓ-1}))
    is summable and E Φ(Ȳ_n) → Φ(μ). No constant is used.
(b) Cost is linear in n (γ = 1). With Lipschitz only, β = 1 = γ: no finite-variance finite-cost law (C1c).
    If D^2Φ is bounded (by some L_2) and m_4 < ∞, β = 2 and any p_ℓ ∝ 2^{-rℓ}, r ∈ (1, 2) gives finite variance
    and cost; r ∈ (1, 4/3) and m_8 < ∞ give a finite fourth moment. The *value* of L_2 is needed only for a derived
    (rather than Stated) variance bound: Var Z <= E Z^2 <= Σ_ℓ (L_2^2/64)(12 m_2^2 + (2m_4 + 6m_2^2)/n_{ℓ-1})
    /(n_{ℓ-1}^2 p_ℓ) + E Δ_0^2/p_0.
*Proof.* (a), (b) from C1 with the midpoint inequality and the moment bound of C.1. ∎

Multi-layer: the construction composes, because an antithetic estimator of Φ(E Y) needs only iid *unbiased
estimators* of E Y: apply C4 to θ ↦ g_l(ζ; θ) with the layer-(l-1) randomised estimator as the inner sampler.
A q-th moment at layer l needs a 2q-th moment at layer l - 1 and a level law with r < q/(q-1), so a fourth moment
at the output of k layers needs moments of order 2^{k+2} of the innermost integrands and level laws ever closer to
r = 1: **proved in outline** (Marcinkiewicz–Zygmund for the 2q-th moment of a - b; constants not tracked), and
impractical beyond k ≈ 2–3. For deep compositions C3 (biased, exactly bounded) is the usable form.

---

## D. Decision table

Per mean; e = 0.043295; "max constant" = largest value meeting the budget with all of it on width at V = 64; with a
sampling share replace e by e - e_s. c = centre (|T| or the relevant extrapolant).

| certificate | derived input | observed | interval for L | sharp? | max constant at V = 64 | effect of V, 4th width |
|---|---|---|---|---|---|---|
| M_X remainder (P411) | |r(w)| <= M_X/w^3 at 3 widths | T | T ± 5 M_X/V^3 | sharp for nodewise premise | M_X/c <= e V^3/5 = 2270 | ∝ V^3 |
| A1, order 3 | l <= F''' <= u on [0, 2/V] | T | [T - u/(6V^3), T - l/(6V^3)] | exact identified set | M_3/c <= 6 e V^3 = 6.81e4 | ∝ V^3; +4V: 48 e V^3 = 5.45e5 |
| A1/A4, order 2 | |F''| <= M_2 on [0, 1/V] | Q1 (D0 trims, A4) | Q1 ± M_2/(4V^2) | exact (A4) | M_2/c <= 4 e V^2 = 709 | ∝ V^2; coarser nodes: nothing |
| order 1 | |F'| <= M_1 on [0, 1/(2V)] | x_1 | x_1 ± M_1/(2V) | exact | M_1/c <= 2 e V = 5.54 | ∝ V |
| order 4 | |F''''| <= M_4 | T_4 | T_4 ± M_4/(6V^4) (+V/4), /(96V^4) (+4V) | exact | 4.36e6; 6.97e7 | needs 4 widths |
| A5 analytic majorant | (C, R): |c_m| <= C R^{-m}, R > 2/V | T | T ± C x^3/((1-2x)(1-x)(1-x/2)), x = 1/(VR) | sharp | C/c = 1: R >= 4.09/V; 10: 7.34/V | x ∝ 1/V; +4V: R >= 2.66/V |
| A7 signs | two signs (F''F''' >= 0; or F'F''' <= 0; or F'F'' >= 0) | Q1, T, x_1 | between the two rules | exact | none (width |D0|/3, |x_1 - T|, |d1|) | observed width must be <= 2 e c |
| B1 κ_2 | sup F''/inf F'' <= κ_2, one sign | T, D0 | T - (D0/3)[1 - l, 1 - u] | sharp | κ_2 <= 1 + 3 e c/|D0| (crude form) | D0 ∝ V^-2 if quadratic-dominated |
| B2 Λ_0 | sup|F'''|/|F''(0)| | T, D0 | T ± (2Λ_0/9V)/(1 - 7Λ_0/6V)|D0| | sharp | Λ_0 <= V/(2|D0|/(9 e c) + 7/6) | threshold Λ_0 < 6V/7 |
| B3 κ_3 | sup F'''/inf F''' <= κ_3, one sign | T_4, T - T_4 | T_4 + (T - T_4)[1 - u_3, 1 - l_3] | sharp | (u_3 - 1)|T - T_4| <= e c; κ_3 = 2, +4V: 0.079 |T - T_4| | needs 4 widths; finer 4th far better |
| sol tail (P411) | |D_{j+1}| <= q|D_j| all j | T, D0 | T - L ∈ D0/3 ± q|D0|/(1 - q) (P411) | sharp for its premise | dominated by B1 when q comes from κ_2 | — |
| C1 randomised antithetic MLMC | coupling with β = 2; bounds on v_ℓ, μ4_ℓ ∀ℓ (L_2, m_4 / m_8) | iid Z | sampling interval of Z only | unbiased | γ < 2 (variance), γ < 4/3 (4th moment) | independent of V |
| C3 limit-direct plug-in | structure + L_2^{(l)}, s_l^2 | replicas of X̂ | sampling ± Σ L_2 s^2/(2N) | exact bound | Σ_l L_2^{(l)} s_l^2/c <= 2 N e | ∝ N, no V |
| C4 limit antithetic MLMC | structure; (L_2, moments only for a derived variance) | iid Z | sampling interval | unbiased | — | — |

With a sampling share: each "max constant" is multiplied by (e - e_s)/e (for A5: solve with e - e_s). With noisy
contrasts replace T, D0, T - T_4 by their box-worst cases (A.7).
Raising V helps the absolute-constant rows polynomially (V^j) but costs w^γ per replica; the relative rows (B) and
the debiasing rows do not improve with V except through smaller observed contrasts.

---

## E. Negative results and negative controls — **proved**

**Principle E0.** Let ω(t) = (t - 2h)(t - h)(t - h/2). If F satisfies a premise P and F + c ω ψ satisfies P for some
function ψ with ψ(0) ≠ 0 and a set of c containing an interval, the identified set contains an interval of length
h^3 |ψ(0)| × (range of c): no data-only certificate exists, and any sound certificate's width is at least that.
Every "observed" property (decay ratio d1/d0, D0 small, the doubling screen `kappa.py:689`) is a function of the
three node values and is unchanged along such a family.

| free premise | identified set from three exact means | explicit family (node values fixed) |
|---|---|---|
| C^∞ / polynomial / entire in t | R | p + c ω(t) |
| real-analytic and bounded on the real line | whole allowed range | x_0 + (L - x_0) p_3(t)^2 e^{-(t/τ)^2}, p_3 = Π(1 - t/t_i), τ → 0 (sup → 1); sol's H(t) |
| analytic and bounded on a half-plane Re w > w_* (region with t = 0 on its boundary) | whole allowed range | x_0 + (L - x_0) Π (w - w_i)/(w + w_i - 2 w_*) |
| positivity of the mean | (0, ∞) | astra's F_s = s Q^2 + (1 - Q)^2 |
| monotone in w (F increasing in t) | (-∞, x_1] (one-sided) | G - c e^{-t/τ} Π(1 - t/t_i)^2, G increasing interpolant, c > 0, τ → 0 |
| convex in t | [Q1, ∞) (one-sided) | steep convex piece on [0, h/2) |
| monotone + convex the same way | [Q1, x_1] (A7, two-sided, width |d1|) | — (identified) |
| observed geometric decay (d1/d0 = 1/2, 1/4, anything) | R | p + c ω(t) |
| bounded variance / kurtosis of replicas at the three widths | R (it constrains sampling, not the mean curve) | same |

*Proof of the monotone row.* On [0, t_2] both factors of ψ = e^{-t/τ} Π(1 - t/t_i)^2 are positive and decreasing,
so (G - cψ)' >= G' > 0; on [t_2, t_0], |ψ'| <= e^{-t_2/τ}(1/τ + C) → 0, so (G - cψ)' >= min G' - c·o(1) > 0 for τ
small. ψ(t_i) = 0, ψ(0) = 1: F(0) = G(0) - c for every c > 0. Upper end: F(0) <= F(t_2). ∎
*Convex row:* slopes must increase: (x_1 - F(0))/(h/2) <= (x_0 - x_1)/(h/2) ⇔ F(0) >= Q1, and any larger F(0) is
attained by a convex piecewise-linear (then smoothed) function. ∎

**The cubic control** F_ε(x) = 1 + ε(x - 2)(x - 1)(x - 1/2), x = V/w: node values (1, 1, 1), d0 = d1 = D0 = 0,
T = Q1 = x_1 = 1, L = 1 - ε, F''' = 6εV^3 (in t), F'' = εV^2(6x - 7) (zero at x = 7/6), F''(0) = -7εV^2,
r(w) = εV^3/w^3 exactly, F(V/4) = 1 + 21ε, F(4V) = 1 - 21ε/64, Δ_3 = εV^3 (check_algebra.log).
A certificate given only the three node values must return "undetermined" (any finite interval is wrong for some ε).
Once a constant is supplied:

| certificate | on the cubic |
|---|---|
| present premise / `_particle` | bias 0, allowance 0: reports L = 1 ± se. **Wrong by ε.** (the P410 counterexample) |
| M_X | true M_X = |ε|V^3; supplied M >= that ⇒ 1 ± 5M/V^3 ∋ 1 - ε (5x slack). Supplied M < |ε|V^3 is a false premise: not detectable from 3 widths |
| A1 (M_3) | true M_3 = 6|ε|V^3 ⇒ interval 1 ± |ε|, **L at its endpoint** (the cubic is the extremal function) |
| A4 (M_2) | sup_{[0,1/V]}|F''| = 7|ε|V^2 ⇒ Q1 ± 7|ε|/4 ∋ L |
| A5 | c_3 = εV^3 forces C x^3 >= |ε|; bound >= |ε|: contains L |
| A7 signs | F'' changes sign at x = 7/6 ∈ [0, 2]; F' = εV(3x^2 - 7x + 3.5) changes sign at x = 0.72, 1.61: every sign premise is false; with D0 = 0 = d1 a bracket would have width 0 — the engine must refuse zero-width brackets unless the signs are derived |
| B1 (κ_2) | F'' changes sign: no finite κ_2 exists ⇒ **rejected** (premise unsatisfiable); note D0 = 0 would make any κ-interval {T} |
| B2 (Λ_0) | Λ_0 = 6V/7: exactly the threshold 7Λ_0/(6V) = 1, multiplier infinite ⇒ **rejected** at the boundary |
| sol's q | D0 = 0 but D_1 = -(21/32)ε ≠ 0 (the next dyadic level): |D_1| <= q|D0| false for every q |
| 4 widths | Δ_3 = εV^3 measured: M_3 >= 6|Δ_3| forced; B3 with κ_3 = 1 (F''' constant) returns T_4 = 1 - ε **exactly** |
| C1 / C4 | unbiased: E Z = 1 - ε; the levels >= 1 (widths >= 2·top) carry the deficit; interval valid under the moment premise (C2) |

Engine test consequence: the control "three node values (1,1,1), no derived constant ⇒ undetermined" and "same
values with derived M_3 ⇒ [1 - M_3/(6V^3), 1 + M_3/(6V^3)]" are both required; a certificate that returns a width
proportional to |D0| or |d1| alone (as `_particle` does) fails the first.

---

## What failed / open

- No *free* two-sided certificate exists (E); the minimum is two derived signs (A7) or one derived constant.
- I found no natural structural class that delivers the higher-order signs or κ's for expectations of smooth
  functions of sample means: convexity of the continuation gives exactly one free one-sided bound (L <= x_1).
- The sharp identified set for H^∞ with *nonzero* data (Nevanlinna–Pick disc) is not written out; A6 gives the
  minimax radius and a sound interval around any bounded interpolant; A5 is sharp for the Lagrange rule on the
  majorant class.
- "Extra coarser nodes do not reduce the worst-case radius" is proved for (j = 2, three nodes) and numerical (LP,
  <= 3%) otherwise.
- C1's antithetic rate β = 2 and C3's structure premise for the actual tape are not derived here (other pieces);
  multi-layer C4 is proved in outline only.
- The grid optimisation (A.5) assumes independent replicas and width-independent variance; the engine's pairing
  changes the optimum.
