# MAP.md — the closed loop c → ĉ (L J(c))^-1/2 as a property of the trained map (round 3, target 2)

Labels: PROVED / HEURISTIC / NUMERICAL / CONDITIONAL. Numerics are on a reimplementation of the round-2 model
(`sim.py` reproduces round 2's iterates 0.0411 → 0.0688 → 0.0411), not the shipped path. Nothing here edits the repo.

## 0. Verdicts

1. **Criterion (PROVED).** Per realisation the loop is single-valued and free of 2-cycles for every ĉ iff ln J is
   strictly 2-Lipschitz in ln c. Chord slope −2 ⇔ two roots of one ĉ; chord slope +2 ⇔ a period-2 orbit; an upward
   jump of M ⇔ a ĉ-window with no root at all; a downward jump ⇔ a window with two (section 1).
2. **B = 1, exact sign (PROVED at finite n, NUMERICAL to n = 4096).** J jumps where a residual changes sign. At
   T = 2 the jump is at f_1(c) = y to 5e-6 relative, J falls by a factor 2.6 there at every width, and a ĉ²-window of
   that factor has two roots. At T = 5 there are 3-6 jumps per realisation; 11 of 65 are upward (no root), all
   with gaps ≤ 5% in ĉ².
3. **B = 128, exact sign (NUMERICAL).** Round 2's "not seen at n ≥ 1024" is wrong. On a fine grid, T = 5: roots more
   than 5% apart in c in 3/8 realisations at n = 256, 1/5 at n = 1024, 2/3 at n = 2048 (one of the three chosen for
   it); j > 2 somewhere in 3/8, 2/5, 1/3. The feature belongs to the batch sequence: sequence 3 has it at all
   three widths, sequence 0 at none. No width trend can be claimed either way. No true jump was resolved: the
   sharpest stretch at n = 1024 has slope j ≈ 30 over a 0.6% range of c and is still linear below that.
4. **Mechanism (corrected from idea E2).** At B ≥ 2 nothing flips "all at once": the fitted amplitude never crosses
   1 (max 0.79). Steepness comes from (i) the last step's gradient nearly cancelling, which raises the sign-flip
   rate per unit ln c (flip fraction = gradient angle/π, checked), and (ii) at longer T a period-2 oscillation of
   sign descent whose phase is a binary function of c. Features exist exactly in the (η, T) cells where the update
   reverses with steps to spare.
5. **ε (PROVED bound, NUMERICAL test: the hoped-for criterion fails).** A memoryless damped step is Lipschitz in the
   gradient with constant lr/ε, so no jumps and no gaps: a root exists. It does not give |j| < 2: at matched step
   amplitude the damped step at ε-ratio 1 and 10 is as non-monotone as the exact sign (5/5 realisations). What
   removes the features in these runs is Adam's memory (β = .9, .999), at any ε-ratio including 0.01.
6. **Consequence.** In the overshoot region a tuned ĉ does not determine c(L) for a fraction of realisations, and
   the realised ρ* is in any case a batch-sequence-dependent number (sd/mean 0.4-0.5 at T = 5, not shrinking with
   n). Depth dependence was not scanned: nothing here supports or refutes a depth-constant ρ.

## 1. Exact criteria (per realisation; all PROVED, elementary)

Setting. Fix depth L, steps T, and a realisation ω (init, batch sequence, probe). J(c) = Q/D of the run trained with
branch factor c is a deterministic function of c. Loop: Φ(c) = ĉ (L J(c))^-1/2. M(c) := c² L J(c).
Log variables: x = ln c, ℓ(x) = ln J, m(x) = ln M = 2x + ln L + ℓ(x), j = dℓ/dx = d ln J / d ln c (where it exists).
Standing facts: 0 < J ≤ L (Cauchy-Schwarz on Q = ‖Σ U_l‖²), so with J_min := inf J > 0 every solution lies in
[ĉ/L, ĉ/√(L J_min)], M(0+) = 0 and M(∞) = ∞. "Regulated" = left and right limits everywhere, finitely many jumps
on compacts (what Lemma 2.1 gives for the exact sign).

**1.1 Solutions and their number.** c = Φ(c) iff M(c) = ĉ². For regulated M and a level v = ĉ² that is not a
one-sided limit at a jump and is crossed transversally:

    #(up-crossings of v) − #(down-crossings of v) + U(v) − D(v) = 1,                                   (1)

U(v) (D(v)) = number of jumps with M(c−) < v < M(c+) (M(c+) < v < M(c−)). Proof: 1{M(c) > v} is 0 near 0 and 1
near ∞; it changes only at crossings and at jumps across v. Consequences:
- (a) M continuous: at least one root for every ĉ; exactly one for every ĉ iff M is strictly increasing (I.3). If
  M(a) > M(b) for some a < b, every ĉ² in (M(b), M(a)) has at least three roots (one in each of (0,a), (a,b), (b,∞)).
- (b) M strictly increasing between its jumps: the number of roots is N(ĉ²) = 1 − U + D. One upward jump with ĉ²
  in its gap: **no root**: the law has no self-consistent branch factor at this depth for this realisation and ĉ.
  One downward jump with ĉ² in its gap: exactly two roots.
- (c) In general N ≥ |1 − U + D| and N ≡ 1 − U + D (mod 2).

**1.2 Chord criterion.** For a < b put s(a,b) = [ℓ(ln b) − ℓ(ln a)] / ln(b/a) (chord slope of ln J against ln c).
- (i) a and b are both roots of one ĉ iff s(a,b) = −2 (then ĉ² = M(a) = M(b), and (b/a)² = J(a)/J(b) ≤ L/J_min).
- (ii) {a,b} is a period-2 orbit of the plain iteration for some ĉ iff s(a,b) = +2; then ĉ² = √(M(a) M(b)).
  Proof: Φ(a) = b and Φ(b) = a read b² L J(a) = ĉ² = a² L J(b). Its multiplier is j(a) j(b)/4.
- (iii) If |s(a,b)| ≤ q < 2 for all a < b (ln J is q-Lipschitz in ln c), then for every ĉ the root is unique and the
  plain iteration converges to it from any start at rate q/2 (x ↦ x − ½(m(x) − ln ĉ²) is a contraction).
- (iv) J continuous: the set of chord slopes is an interval (the set of pairs is connected) containing values near 0
  (|ℓ(b) − ℓ(a)| ≤ ln(L/J_min)). Hence: multiple roots for some ĉ iff some chord slope ≤ −2 (iff M not strictly
  increasing); a 2-cycle for some ĉ iff some chord slope ≥ +2.
- (v) J with a jump at c+: chords across the jump have slopes → ±∞, so an upward jump of J gives 2-cycles and a
  downward jump gives double roots, for an interval of ĉ, whatever the size of the jump.
So **the loop is single-valued and free of 2-cycles for every ĉ iff ln J is strictly 2-Lipschitz in ln c**; a
sufficient local form is |j| < 2 everywhere, and it fails at every discontinuity of J.

**1.3 Stability.** Damped iteration in the log variable, x' = x + θ(ln Φ(e^x) − x), 0 < θ ≤ 1 (θ = 1 plain). At a
root x* where j exists its multiplier is 1 − θ m'(x*)/2 = 1 − θ(1 + j/2). In the ρ variable (a diffeomorphism of c
at fixed ĉ) the plain multiplier is the same number, F'(ρ*) = −j/2.
- plain: attracting iff |j| < 2; j < −2 (M decreasing, a down-crossing: one of ≥ 3 roots) repels monotonically;
  j > 2 (M rising faster than c⁴) repels with alternation.
- damped: attracting iff 0 < m' < 4/θ. Every up-crossing root is stabilised by θ < 4/(2 + j); a down-crossing root
  (j < −2) is repelling for every θ.
- If M is continuous and increasing with m' ≤ K, then for θ ≤ 2/K the damped iteration is monotone and converges to
  the unique root from any start. No finite K exists at a jump.
- Existence of a 2-cycle: M continuous, root unique with j > 2 there ⇒ a period-2 orbit exists (Φ maps
  [ĉ/L, ĉ/√(L J_min)] into itself; Φ∘Φ has slope > 1 at the root, so it has another fixed point, which is not a fixed
  point of Φ). It is attracting iff |j(a) j(b)| < 4 at its two points: a steep stretch between two flat pieces gives
  a stable 2-cycle with one point on each flat piece.
- Upward jump at c+, ĉ² in the gap, M increasing on both sides: Φ(c) > c below c+ and Φ(c) < c above. No orbit
  converges and every orbit crosses c+ infinitely often (an orbit that stayed below c+ would increase to a limit
  p ≤ c+; p < c+ would be a root; p = c+ is excluded because ln Φ(c+ −) − ln c+ = ½(ln ĉ² − m(c+ −)) > 0). A damped
  iteration is confined to a band of log-width θ·(gap of m)/2 around c+ and does not converge either; bisection
  converges to c+, which is not a solution: the run at c+ − realises J(c+ −), at c+ + J(c+ +), neither consistent.

**1.4 What "loses single-valuedness" means.** The law defines the relation R_L = {(ĉ, c) : M_L(c) = ĉ²}. Read from c
it is always a function, ĉ = √M_L(c): every branch factor is self-consistent for exactly one base constant. Read
from ĉ, which is how a transfer uses it (ĉ fixed at the base depth, c(L) wanted), it is a function iff M_L is
continuous and strictly increasing. Otherwise the tuned ĉ does not determine c(L): the solution set has 0 elements
(ĉ² in an upward gap), or ≥ 2 elements whose spread is bounded by (c_b/c_a)² = J(c_a)/J(c_b) ≤ L/J_min, and which
of them a solver returns depends on its start and damping (1.3). A rule that uses a fixed number ρ0,
c = ĉ (L(1 + (L−1)ρ0))^-1/2, is always single-valued; what is then lost is the existence or uniqueness of a ρ0 equal
to the ρ the run realises.

## 2. Mechanism

**2.1 Frozen-pattern lemma (PROVED, finite n, exact sign, any B, T; ReLU).** Let Z be the set of c at which, in the
run with branch factor c, some entry of some batch gradient at some step vanishes without vanishing on a
neighbourhood, or some training pre-activation at some step is zero. On every interval I that does not meet Z the
trained weights θ_T(c) are constant, and J(c) = J(c; θ_I) is the continuous map "fixed weights, branch factor c".
Proof by induction on t: with θ_{t−1} constant on I the forward pass on batch t is continuous in c, no
pre-activation vanishes so the activation pattern is constant, every gradient entry is then a continuous
non-vanishing (or identically zero) function of c on I, so sign(g_t) and θ_t are constant. Hence J is discontinuous
only on Z, with jump J(c+; θ_{I+}) − J(c+; θ_{I−}). (That Z is locally finite is generic, not proved.)

**2.2 A macroscopic jump needs a positive fraction of entries to flip at one c (PROVED for the weights).** If the
sign patterns left and right of c+ differ in k entries of a hidden matrix at one step, that matrix jumps by
(2η/n)√k in Frobenius norm. A jump of size δ needs k ≥ (δ n / 2η)²: a fraction (δ/2η)² of the n² entries. Isolated
entry flips move the weights by O(1/n) each and J by o(1). (That J is Lipschitz in the weights in operator norm,
given D bounded below, is standard and not written out here.)

**2.3 When do a fraction of entries flip together: when a whole gradient tensor (nearly) vanishes.** For a jointly
Gaussian pair (g, g') with correlation r, P(sign g ≠ sign g') = arccos(r)/π (Sheppard; PROVED). Applied to the
entries of one tensor's gradient at two branch factors (HEURISTIC: entries are not an i.i.d. Gaussian sample):

    fraction of update signs that differ between c and c' = angle(g(c), g(c')) / π.                    (2)

NUMERICAL: holds to about 10% on every pair checked (section 3.4). So the sign update is a continuous function
of the gradient's *direction* and is discontinuous in c exactly where the gradient tensor passes through 0; the
flip rate per unit ln c is (1/π) ‖P⊥ ∂g/∂ln c‖ / ‖g‖, large wherever ‖g‖ is small against its own variation.

**2.4 B = 1: jumps (PROVED at finite n; conditional in the limit).** Every gradient is χ_t (a ⊗ b) with the scalar
χ_t = f_{t−1}(c) − y: sign(g) = sgn(χ_t) sgn(a) ⊗ sgn(b). Where χ_t changes sign at c+ and nothing else does, every
entry of every tensor flips at step t: each hidden matrix jumps by −2 s (η/n) sgn(a) sgn(b)ᵀ, rank one, operator
norm 2η √(p_a p_b) (p = fractions of non-zero entries): Θ(1). So J has a jump at c+ unless
J(c+; θ+) = J(c+; θ−) by coincidence.
T = 2: χ_1's sign is c-free in the limit (f_0 → 0), so the only macroscopic discontinuity is at f_1(c) = y.
Width limit, using the accepted T = 1 limit f_1^(n)(c) → f̄_1(c) for each c: at every c with f̄_1(c) ≠ y the sign
sgn(χ_2) equals sgn(f̄_1(c) − y) with probability → 1 (PROVED given that limit). That J^(n)(c) then converges to the
two-step program with that frozen sign, J^−(c) or J^+(c), needs the round-2 exchange argument for two steps, which
is not written: CONDITIONAL. Granting it, the limit map jumps at c+ = f̄_1^-1(y) iff J^−(c+) ≠ J^+(c+): NUMERICAL
below (ratio ≈ 2.8 on the trained example, n-independent).
T ≥ 3: one candidate jump per (step, sign history); B = 1 sign descent with a fixed step cannot settle on y, so
the residual keeps changing sign and the number of jumps grows with T.
Region (B = 1): a jump exists iff y lies in the range of f_{t}(·) for some t < T: at T = 2 iff 0 < y/sgn < sup_c
f̄_1(c; η), i.e. iff one step can overshoot the target for some branch factor.

**2.5 B ≥ 2: no common scalar; steep stretches, not jumps (HEURISTIC), sharpened by an oscillation (NUMERICAL).**
g = (1/B) Σ_b χ_b a^b ⊗ b^b, ‖g‖_F² = χᵀKχ / B², K_bb' = (a^b·a^b')(b^b·b^b'). K is generically non-singular for
B ≤ n, so g = 0 needs χ = 0 ∈ R^B: B equations in the one unknown c. Generically the gradient never vanishes and,
by (2), the update pattern, the trained weights in the limit, and J are continuous in c. What remains is a steep
stretch wherever χ(c) passes close to the bottom of K: if K has a dominant direction v_1 (a common mode of the
per-example gradients) the gradient direction swings by nearly π while v_1·χ crosses 0, over a c-range set by
(the rest of χ in K-norm) / (λ_1^1/2 d(v_1·χ)/d ln c). This is E2's "spread of flip points", with two corrections
from the runs: (a) the common mode that reverses here is the **offset** of f (mean of f over the batch), not the
fitted amplitude α_t, which stays at 0.4-0.7 < 1 in every run looked at; (b) after the first reversal sign descent at
η = 0.3 **oscillates with period 2 in training time** (cosine of consecutive steps −0.8 to −0.9, mean f alternating
in sign). The phase of that oscillation (which parity overshoots upward) is a binary function of c. At a
**phase slip** 74-77% of the update signs of every later step differ between the two sides (3.4), and the terminal J
differs by a finite amount. A slip is the B ≥ 2 object that plays the role of the B = 1 jump.
Whether a slip is a discontinuity of the width limit is not settled by the argument above (continuity in the
gradient direction at each step composes to continuity of the T-step map, but with a Lipschitz constant that grows
geometrically with the number of oscillating steps); see the zooms in 3.3.

**2.6 Damped steps.**
- Memoryless damped sign, ΔW = −lr q(g/ε), q(x) = x/(1 + |x|): |q'| ≤ 1, so ‖ΔW − ΔW'‖_F ≤ (lr/ε) ‖g − g'‖_F
  (PROVED). With ε = e0 · rms(g_ref) this is (η/e0) ‖g − g'‖_F / ‖g_ref‖_F: the step is Lipschitz in the gradient,
  where the exact sign is not even continuous. At finite n and smooth activation the T-step map c → θ_T is then
  Lipschitz in c; with ReLU the gradient itself jumps at training-kink crossings, one row or column at a time
  (Frobenius size O(η n^-1/2) each).
- Adam with memory, u = m̂/(√v̂ + ε): |∂u_t/∂g_t| ≤ (a_t + U_t √b_t)/(√v̂_t + ε), a_t = (1−β1)/(1−β1^t),
  b_t = (1−β2)/(1−β2^t), U_t = sup |u_t| (PROVED, differentiate; uses b_t g_t² ≤ v̂_t). Since
  v̂_t ≥ b_t β2^(t−1) g_1² ≈ g_1²/t, for t ≥ 2 the second-moment memory acts as an entrywise ε of order |g_1,ij|/√t
  even at ε = 0: Adam past its first step is continuous in c with no ε at all.
- What the bound does and does not give. It removes discontinuities (so by 1.1(a) a root exists for every ĉ) and
  bounds the slope by a constant ∝ (η/e0) per step, compounded over T steps. It does **not** give |j| < 2 at fixed
  step amplitude: the steep stretches of 2.5 are produced by the overshoot of a large step, which a continuous step
  of the same size reproduces. My brief's hoped-for criterion "ε-ratio above a threshold ⇒ single-valued" is
  REFUTED numerically (3.5): at e0 = 1 and 10 with η rescaled to the same mean step size the map is at least as
  non-monotone as under the exact sign. Large e0 at fixed η tames the loop only because the step is ∝ 1/e0.
- At the shipped ε (sibling result, not checked by me: ε/|g| ≈ 1e-11, and a T = 1 width-limit recursion that is
  continuous in everything): the finite-n map is continuous in c with Lipschitz constant ∝ 1/ε-ratio ≈ 1e11, i.e.
  the exact-sign behaviour on every grid one can run. Continuity there is real but of no practical use.

## 3. Numerics

Conventions. Round-2 model unchanged (frozen embedding, d0 = 32, pre-norm ReLU stack, W1 ~ N(0, 2/n), W2 ~ N(0, 1/n),
trainable readout lr 0.05, loss ½ mean (f−y)², fresh batch per step, hidden per-entry lr η/n). ĉ = 1,
c = [L(1 + (L−1)ρ_in)]^-1/2, F(ρ_in) = (J−1)/(L−1); j = d ln J / d ln c = −2F′ by finite differences on the stated
grid step. Common random numbers: a "seed" fixes init, batch sequence and probe, and the **same seed label at
different n has the same batch sequence and probe** (different weights). J on a 512-example held-out probe; the
2048-example probe and the last train batch give the same counts to ±1 realisation (`out/tables_J2k.txt`,
`out/tables_Jtr.txt`); probe noise in F between 512 and 2048 examples is 0.005-0.007 rms, which moves a root
(e.g. 0.031 vs 0.040) but none of the features. Every evaluation is deterministic, so non-monotonicity on the grid
is a property of the realisation, not sampling noise. Compute: 81 minutes of wall time on two single-thread
processes (budget "about 75"), < 2 GB.

### 3.1 P1: B = 1 (one example reused every step), exact sign, constant target y = 0.3, L = 16, η = 0.3 (`p1.py`)

Sign steps are rank one, so W_t is kept in factored form and W_0 is shared by all c. Every change of the
residual-sign pattern on a log grid in c ∈ [0.02, 0.5] is bisected to 1e-5 relative.

**T = 2** (40-point grid; exactly one pattern change in every realisation, always a downward jump of M):

| n | seeds | c+ | abs(f_1(c+) − y) | J(c+ −), train example | J(c+ +) | ln ratio | ln ratio, 256/64-example held-out probe | f_1 at c ≈ 0.1 |
|---|---|---|---|---|---|---|---|---|
| 256 | 8 | 0.0726 ± 0.0270 | ≤ 1e-6 | 3.455 ± 0.240 | 1.282 ± 0.173 | 0.997 ± 0.171 | 0.287 ± 0.051 | 0.371 ± 0.086 |
| 1024 | 6 | 0.0822 ± 0.0120 | ≤ 1e-6 | 3.427 ± 0.078 | 1.299 ± 0.095 | 0.972 ± 0.094 | 0.276 ± 0.025 | 0.337 ± 0.037 |
| 4096 | 3 | 0.0820 ± 0.0074 | ≤ 1e-6 | 3.384 ± 0.035 | 1.306 ± 0.022 | 0.952 ± 0.015 | 0.259 ± 0.008 | 0.336 ± 0.022 |

- The jump sits at f_1(c) = y exactly, per realisation (this is Lemma 2.4, so a check of the code, not a discovery).
- Against the T = 1 limit: I did not evaluate the limit recursion for this model (round 1's recursion is for a
  frozen read and other constants). What is shown instead: f_1(c) is nondecreasing in c on the grid below c = 0.3
  in 17/17 realisations, its seed sd falls with n, and the sd of c+ falls 0.027 → 0.012 → 0.0074 (n^-1/2 would give
  0.027 → 0.0135 → 0.0068). Consistent with a deterministic limit c+ ≈ 0.082; not an independent comparison.
- The jump height does not move with n (J ratio 2.7, 2.6, 2.6): a discontinuity of the limit map, NUMERICAL.
- Two-root window at n = 4096: ĉ² ∈ (0.141, 0.366) on the train example; the two self-consistent ρ are
  (J−1)/15 = 0.159 and 0.020.

**T = 5** (120-point grid; 100 at n = 4096):

| n | seeds | pattern changes per realisation | upward jumps of M (no root in the gap) | largest upward jump of ln M | largest downward jump of ln M |
|---|---|---|---|---|---|
| 256 | 8 | 3-6 (36 in all) | 7 of 36 | 0.012 ± 0.017 | 0.66 ± 0.37 |
| 1024 | 6 | 4-6 (29) | 4 of 29 | 0.017 ± 0.018 | 0.88 ± 0.05 |
| 4096 | 1 | 5 | 1 of 5 | 0.014 | 0.91 |

Jumps on the train example (held-out probe: upward 0.02 ± 0.02, downward 0.32-0.42). So at B = 1: multiplicity is
the rule (a ĉ²-window of factor e^0.9 ≈ 2.4 with two or more roots in every realisation at n ≥ 1024); windows with
no root exist in about half the realisations but are narrow (≤ 5% in ĉ², typically 1-2%). The n = 4096, T = 5 run
was stopped after one seed.

### 3.2 P2: B = 128, linear teacher, exact sign; A: T = 5, L = 16, η = 0.3; E: T = 20, L = 32, η = 0.3 (`drv.py`, `an.py`)

Uniform grids on ρ_in ∈ [0, 0.2] (E at n = 1024: [0.04, 0.16]). Counts are realisations. "Share" columns are
fractions of the scanned ĉ range, uniform in ln ĉ².

| case | n | seeds | grid step | M non-monotone at all | two roots of one ĉ > 5% apart in c | share of ĉ range with ≥ 3 roots | j > 2 somewhere | share of ĉ range whose root has j > 2 | max j | min j | > 1 root at ĉ = 1 | abs F′ > 1 at the ĉ = 1 root |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 256 | 8 | 0.001 | 4/8 | 3/8 | 0.039 ± 0.076 | 3/8 | 0.12 ± 0.18 | 3.7 ± 4.1 | −4.7 ± 5.6 | 0/8 | 0/8 |
| A | 256 | 8 | 0.004 | 3/8 | 3/8 | 0.031 ± 0.073 | 3/8 | 0.13 ± 0.19 | 1.8 ± 1.8 | −2.9 ± 3.2 | 0/8 | 1/8 |
| A | 1024 | 5 | 0.002 | 2/5 | 1/5 | 0.020 ± 0.037 | 2/5 | 0.09 ± 0.18 | 2.6 ± 4.0 | −4.3 ± 5.6 | 0/5 | 0/5 |
| A | 1024 | 5 | 0.004 | 1/5 | 1/5 | 0.000 | 2/5 | 0.08 ± 0.15 | 1.4 ± 1.8 | −2.5 ± 2.6 | 0/5 | 0/5 |
| A | 2048 | 3 (labels 0, 1, 3) | 0.005 | 2/3 | 2/3 | 0.019 ± 0.016 | 1/3 | 0.12 ± 0.21 | 1.6 ± 1.5 | −2.9 ± 1.2 | 0/3 | 0/3 |
| E | 256 | 8 | 0.002 | 4/8 | 3/8 | 0.023 ± 0.030 | 4/8 | 0.09 ± 0.10 | 4.7 ± 5.6 | −3.4 ± 2.6 | 0/8 | 1/8 |
| E | 256 | 8 | 0.004 | 3/8 | 3/8 | 0.012 ± 0.021 | 4/8 | 0.09 ± 0.10 | 2.4 ± 2.6 | −2.4 ± 2.2 | 0/8 | 1/8 |
| E | 1024 | 2 (labels 1, 3) | 0.004 | 1/2 | 1/2 | 0.09 ± 0.13 | 1/2 | 0.11 ± 0.16 | 4.2 ± 5.5 | −5.1 ± 5.5 | 0/2 | 0/2 |

Seed-selection caveat: A at n = 2048 label 3 and E at n = 1024 labels 1, 3 were chosen because those batch
sequences showed features at smaller n. Those two rows are persistence tests, not unbiased fractions. The unbiased
rows are A at 256 (8), A at 1024 (5), E at 256 (8), and A at 2048 labels 0, 1.

Persistence by batch sequence (A; largest drop of ln M along increasing c, and in brackets the largest ln-distance
between two roots of one ĉ):

| batch sequence | n = 256 | n = 1024 | n = 2048 |
|---|---|---|---|
| 0 | 0.001 (0.01) | 0 | 0 |
| 1 | 0.017 (0.10) | 0.011 (0.01) | 0.027 (0.19) |
| 2 | 0.202 (0.28) | 0 | not run |
| 3 | 0.326 (0.28) | 0.349 (0.19) | 0.202 (0.24) |
| 4 | 0 | 0 | not run |

E: sequence 3: 0.104 (0.08) at n = 256, 0.140 (0.09) at n = 1024 (j from −9 to +8); sequence 1: 0.097 (0.14) at
n = 256 with F′ = −4.4 at its ĉ = 1 root, none at n = 1024 in the scanned window.

Reading.
- The referee's two objections are confirmed. With 5 seeds and a 0.002 grid, n = 1024 shows the same kind of feature
  as n = 256, and sequence 3 keeps a 20-35% non-monotone drop of M at 256, 1024 and 2048. Fractions 3/8, 1/5, 2/3
  are statistically indistinguishable; **no width trend is shown, in either direction**.
- For the ĉ of round 2 (ĉ = 1) the root is unique in all 26 realisation-widths; for plain iteration it is
  clearly unstable in one (E, n = 256, sequence 1: F′ = −4.4) and marginal in one (A, n = 256, sequence 2 or 3
  depending on grid step: F′ = −1.0 to −1.06).
- Typical exposure: for a ĉ drawn log-uniformly from the scanned range, about 2-4% have several roots and about 10%
  have a root that plain iteration cannot reach, with seed sd as large as the mean.
- Root at ĉ = 1 (512 probe): A: 0.043 ± 0.017 (n = 256, 8), 0.053 ± 0.029 (n = 1024, 5); E: 0.093 ± 0.014 (n = 256, 8).
  The realisation-to-realisation spread of ρ* is the batch sequence and does not shrink with n.

### 3.3 Does the steep stretch sharpen into a jump? (`zoom.py`, `zan.py`)

Structure function around each realisation's steepest grid step: S(w) = max abs change of ln J over a ρ_in window w
(a jump gives S → const as w → 0, a smooth stretch S ∝ w). Δ ln c ≈ 5.8 w at the centres used for A.

| case, n, sequence | S(0.0001) | S(0.0002) | S(0.0005 / 0.0004) | S(0.001) | S(0.002) | S(0.004) |
|---|---|---|---|---|---|---|
| A, 256, 8 sequences (mean ± sd) | 0.012 ± 0.012 | 0.016 ± 0.018 | 0.024 ± 0.026 | 0.033 ± 0.035 | 0.050 ± 0.054 | 0.090 ± 0.072 |
| A, 256, sequence 3 | 0.028 | 0.044 | 0.065 | 0.096 | 0.149 | 0.160 |
| A, 1024, sequence 3 | - | 0.039 | 0.069 | 0.164 | 0.225 | 0.241 |
| E, 256, sequence 1 | - | 0.135 | 0.126 | 0.230 | 0.226 | 0.200 |

- A, n = 1024, sequence 3: a stretch of height 0.24 in ln J and width about 0.002 in ρ_in (1.2% in c), inside which S is
  linear in w down to the finest step: slope j ≈ 30, **not a jump at this resolution**. At n = 256 the same sequence has
  height 0.16 over about 0.003, with S ∝ w^0.5 below (rough). One sequence, two widths: "narrower and taller at larger
  n" is suggestive of sharpening and nothing more.
- A at n = 256, all sequences: S ∝ w^0.5 on average: the n = 256 map is rough at every scale down to 1e-4 (median step
  of ln J is 0.0014 at w = 0.001). This micro-roughness is why "M non-monotone at all" (4/8) exceeds "roots > 5%
  apart" (3/8); it produces roots within about 1% of each other and is not counted as a feature.
- E, n = 256, sequence 1: S does not fall with w down to 0.0002: jump-like at this resolution (a phase slip, 3.4).
  Not zoomed at n = 1024.
So: **stay / sharpen / smooth out is not decided.** No smoothing with n is seen; a true discontinuity at B = 128
is neither shown nor excluded.

### 3.4 Mechanism checks (`mech.py`, `slip.py`; n = 256)

- Formula (2): over 185 (pair of neighbouring c, step) cells the measured fraction of differing update signs divided
  by angle/π is 1.00-1.15 on average (range 0.84-1.34), for fractions from 0.005 to 0.79.
- Baseline: neighbours 1.7% apart in c differ in 1.5-2% of update signs at every step.
- A (T = 5), sequence 2, the round-2 "period-2" stretch (ρ_in 0.048-0.064): no step flips wholesale. Steps 1-4 stay
  at baseline; the last step differs in 4-8% of signs, where cos(step 5, step 4) passes through 0 and the offset of f
  (batch mean) has grown to 0.13-0.23. α_t ≤ 0.49. Local F′ −1.2 to −1.9 per 0.004. So this stretch is the smooth
  near-cancellation kind of 2.3.
- A, sequence 3, between ρ_in 0.024 and 0.050: 75% of step-5 signs differ, 46% of residual signs differ, F goes
  0.044 → 0.103. E (T = 20), sequence 1, between 0.112 and 0.114: 74-77% of signs differ at every step from 10 on, 53-69% of
  residual signs differ, mean f has opposite sign on the two sides; cos of consecutive steps is −0.8 to −0.9 from
  step 6 on. These are phase slips of the training oscillation (2.5).
- Batch-loss up/down pattern as a slip flag: E at n = 256 has 20.5 ± 6.7 pattern changes per realisation along the
  grid and 19 of its 28 grid steps with |j| > 2 sit at one; A has 2.0 ± 1.1 changes and 4 of 123 (n = 256), 3 of 22
  (n = 1024). So at T = 20 the features are mostly slips, at T = 5 mostly the smooth kind. The flag is crude (HEURISTIC
  attribution).
- The fitted amplitude never crosses 1: max α_t over all grids, steps and seeds is 0.54 (A, 256), 0.61 (A, 1024), 0.77
  (E, 256). "Common-mode amplitude flip" is not what happens in these runs.

### 3.5 Optimizer arms (A, n = 256, 5 sequences, grid step 0.004; ε = e0 · rms of that tensor's first-step gradient)

| step rule | η | e0 | roots > 5% apart | j > 2 somewhere | max j | min j | root ρ* at ĉ = 1 |
|---|---|---|---|---|---|---|---|
| exact sign (8 sequences) | 0.3 | 0 | 3/8 | 3/8 | 1.8 ± 1.8 | −2.9 ± 3.2 | 0.029-0.070 |
| memoryless g/(abs g + ε) | 0.3 | 0.01 | 2/5 | 2/5 | 1.6 ± 1.6 | −3.8 ± 3.5 | 0.031-0.067 |
| memoryless | 0.3 | 1 | 0/5 | 0/5 | 0.21 ± 0.10 | −0.05 ± 0.05 | 0.007-0.012 |
| memoryless | 0.3 | 10 | 0/5 | 0/5 | 0.00 ± 0.01 | −0.03 ± 0.01 | none in [0, 0.2] (ρ < 0) |
| memoryless, step size matched | 0.75 | 1 | 5/5 | 3/5 | 5.6 ± 4.6 | −7.8 ± 6.2 | 0.067-0.168 |
| memoryless, step size matched | 4.2 | 10 | 5/5 | 5/5 | 18 ± 22 | −22 ± 23 | 0.10-0.17 (two roots in 1/5, none in range in 3/5) |
| Adam (.9, .999) | 0.3 | 0.01 | 0/5 | 0/5 | 0.27 ± 0.08 | −0.05 ± 0.09 | 0.053-0.069 |
| Adam | 0.3 | 1 | 0/5 | 0/5 | 0.08 ± 0.03 | −0.07 ± 0.02 | 0.007-0.013 |
| Adam | 0.3 | 10 | 0/5 | 0/5 | 0.01 ± 0.01 | −0.02 ± 0.01 | none in range |

"Matched": η divided by E|z|/(e0 + |z|), z standard normal (0.385, 0.071), so the mean entry step equals the sign
step's at η = 0.3. This matches the first step only; at e0 = 10 the rule is SGD-like with a large lr, a different
unstable regime.
- e0 = 0.01 memoryless is the exact sign (same two sequences, same sizes).
- e0 ≥ 1 at fixed η: tame, but the run has barely trained (ρ* 0.01 against 0.03-0.07). At matched step size the
  features return in all 5 sequences. **An ε-ratio threshold for single-valuedness is not supported.**
- Adam with memory at e0 = 0.01: tame (|j| ≤ 0.4, unique stable root) at the same ρ* as the sign runs, so not by
  under-training. Consistent with 2.6 (memory makes the step Lipschitz in the current gradient, and momentum
  prevents the step-to-step reversal). 5 sequences, n = 256, T = 5 only; the n = 1024 Adam arm was cut.

### 3.6 Where the steep stretch exists: (η, T) at n = 256, L = 16, exact sign, B = 128, 4 sequences, grid step 0.004 (`scan.py`)

| η | T | share of grid points with a reversed step (cos of consecutive steps < 0) | max α_t | max j | min j | realisations with abs j > 2 | with roots > 5% apart |
|---|---|---|---|---|---|---|---|
| 0.03 | 2, 3, 5, 10 | 0 | ≤ 0.18 | ≤ 0.02 | ≥ −0.11 | 0/4 each | 0/4 each |
| 0.1 | 2, 3, 5 | 0 | ≤ 0.19 | ≤ 0.05 | ≥ −0.17 | 0/4 each | 0/4 each |
| 0.1 | 10 | 0.39 | 0.59 | 0.16 ± 0.11 | −0.35 ± 0.31 | 0/4 | 0/4 |
| 0.3 | 2 | 0 | 0.11 | 0.13 ± 0.05 | −0.18 ± 0.05 | 0/4 | 0/4 |
| 0.3 | 3 | 0 | 0.25 | 0.69 ± 0.26 | −0.09 ± 0.03 | 0/4 | 0/4 |
| 0.3 | 5 | 0.67 | 0.54 | 2.1 ± 1.9 | −5.0 ± 3.5 | 3/4 | 3/4 |
| 0.3 | 10 | 1.00 | 0.70 | 6.1 ± 5.1 | −7.2 ± 4.9 | 3/4 | 3/4 |
| 1.0 | 2 | 0.58 | 0.26 | 1.2 ± 0.5 | 0.06 ± 0.09 | 0/4 | 0/4 |
| 1.0 | 3 | 1.00 | 0.41 | 2.0 ± 1.0 | −2.1 ± 0.4 | 3/4 | 1/4 |
| 1.0 | 5 | 1.00 | 0.64 | 8.1 ± 3.8 | −5.3 ± 2.7 | 4/4 | 2/4 |
| 1.0 | 10 | 1.00 | 0.79 | 6.1 ± 2.8 | −5.2 ± 1.7 | 4/4 | 4/4 |

- Region (NUMERICAL, one n, one L, 4 sequences per cell): features appear in exactly the cells where the update has
  reversed over most of the grid and at least one more step follows: (0.3, 5), (0.3, 10), (1, 3), (1, 5), (1, 10).
  No reversal ⇒ no feature in all 9 such cells (|j| ≤ 0.7). Partial or last-step-only reversal ((0.1, 10), (1, 2)):
  no feature.
- It does **not** coincide with the amplitude residual changing sign: α_t < 1 in every cell. The overshoot is of the
  common offset of f, seen as the reversal of the update.
- Not scanned: L, B, n in this table, and the teacher.

## 4. Consequence for a depth-constant ρ

What can be claimed.
- Existence (PROVED): for a continuous J (any ε > 0 with smooth activation; Adam past step 1) a self-consistent c(L)
  exists for every ĉ and L, by 1.1(a), given J_min > 0. For the exact sign at B = 1 it can fail to exist: ĉ² in an
  upward gap (NUMERICAL: gaps of 1-5% in ĉ² in about half the T = 5 realisations).
- Uniqueness fails in the overshoot region (NUMERICAL): at B = 1 always (a factor-2.4 window of ĉ² with two roots);
  at B = 128, T = 5 or 20, η = 0.3 in roughly a third of realisations, with roots 5-28% apart in c. The two
  self-consistent ρ then differ by a large factor: 0.159 vs 0.020 (B = 1, T = 2); 0.099 vs 0.027 (B = 128, n = 256,
  sequence 3); 0.114 vs 0.045 (n = 2048, sequence 3).
- Bracket (PROVED): any two roots of one ĉ satisfy (c_b/c_a)² = J(c_a)/J(c_b) ≤ L/J_min, and every root has
  c ≥ ĉ/L. So multiplicity changes the constant, not by itself an exponent. The lower bracket of HORIZON I.2
  uses J ≥ 1 + c1(L−1), which is Theorem A at T = 1; past one step no floor on J is proved (HORIZON II.3 is open), so
  "the exponent is unaffected" is CONDITIONAL on such a floor at T ≥ 2.
- ρ* is realisation-dependent at fixed (L, T, η, ĉ): 0.043 ± 0.017 and 0.053 ± 0.029 (A), 0.093 ± 0.014 (E), a spread
  that comes with the batch sequence and persists at n = 1024.

What cannot be claimed.
- Anything about the L-dependence of ρ*(L). Each protocol was run at one depth. Whether the features move, multiply
  or disappear with L, and whether ρ*(L) has a limit, is untouched here. A depth-constant ρ is therefore neither
  supported nor refuted by this note; what is shown is that at fixed L the object "the ρ of (T, η, ĉ)" is not a
  number: it is a batch-sequence-dependent set with 0, 1 or several elements.
- That width cures it (round 2's claim), or that it sharpens to a jump at B ≥ 2.
- That the shipped Adam is exposed. The one Adam test (β = .9, .999; n = 256; T = 5; 5 sequences) shows no feature at
  any ε-ratio; the exposure measured here is of memoryless sign-like steps. If the shipped step is sign-like *with*
  memory, 3.5 says the memory, not ε, is what protects it, on this evidence only.

## 5. Noise, cuts, files

Noise. 512-probe noise in F is 0.005-0.007 rms: it moves roots, not features (three probes agree on every count to
±1). At n = 256 the map is rough at all scales (3.3): strict non-monotonicity there is partly micro-roughness, hence
the "> 5% apart" column. All fractions rest on 3-8 realisations: 3/8 vs 1/5 is not a difference.

Cut or not done.
- n = 4096 for P2 (memory and time); n = 2048 only for A, 3 sequences, grid 0.005 (coarser than asked), one chosen.
- E at n = 1024: 2 sequences (asked ≥ 5), both chosen for their n = 256 features, window [0.04, 0.16], grid 0.004.
- Grids: 0.001 (A, 256), 0.002 (A, 1024; E, 256); the ≤ 0.002 target is met only there and in the zooms.
- P1 at T = 5, n = 4096: one seed. P1 uses a constant target and one reused example, not the linear teacher.
- Comparison of c+ with an evaluated T = 1 limit recursion: not done (n-extrapolation only).
- Adam arms at n = 1024; Adam and damped arms for E; any ε-ratio between 0.01 and 1.
- Scans over L and B; the (η, T) scan is at n = 256 only, T ≤ 10.
- Theory: the two-step exchange for the frozen-sign programs (2.4); continuity of the limit map at B ≥ 2 (2.5);
  Lipschitz dependence of J on the weights (2.2) is quoted, not written; local finiteness of Z (2.1).
- Compute overran the budget by about 6 minutes.

Files (this directory): `sim.py` (trainer with a grid axis), `drv.py` (grids), `an.py` (tables), `p1.py` / `b1an.py`
(B = 1), `zoom.py` / `zan.py`, `mech.py`, `slip.py`, `scan.py`; raw rows `out/p*.jsonl`, `out/b1.jsonl`,
`out/Zoom.jsonl`; full tables `out/tables_J.txt` (per-realisation lines at the end), `out/tables_J2k.txt`,
`out/tables_Jtr.txt`; diagnostics `out/mechA2.txt`, `out/mechA3.txt`, `out/mechE.txt`.
