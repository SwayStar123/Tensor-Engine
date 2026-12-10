# P2a: the transfer theorem (T1 existence, T2 coefficient independence of the limit's identity, T3 what transients change)
Read-only, nothing run; all by hand. Inputs: `B2_break_transfer.md` (B2), `B1_break_monotone.md` (B1), `A1_code_audit.md` (A1), RES =
`results/research/onset_open_problems/RESULT.md`. Labels: PROVED (proof given, hypotheses stated), SKETCH (proof with a named
unproved lemma), CONJECTURE (missing step named). Hypotheses: [N] necessary (witness), [S] sufficient. Paper anchors are
file:line under `references/papers/`; quotes are short fragments, everything else is paraphrase with the anchor.

## 0. Verdicts
- **T1 (existence)**: PROVED in the *damped-faithful tier* (every n-power that multiplies a program object is <= 0): condition
  (S_T) is *exactly* "the program's exponent bookkeeping has no positive power", and then the Master Theorem (MT) applies. The
  converse "an over-step breaks the limit" is PROVED for SGD-type steps whose over-stepped quantity is not absorbed, and is
  **false unqualified**: a normaliser or saturating rule absorbs the over-step (B1's C2 has a bounded output). B2's (E) converse
  must carry that qualifier. Degree-0 bounded steps cannot over-step their own output (Lemma B).
- **New, not in B2**: the engine's eps rule (eps at the minimum reading, so Q's argument is >= Theta(1) at every step and
  -> infinity at steady steps) lies **outside the literal MT hypotheses** (pseudo-Lipschitz constant 1/rho unbounded). The literal
  tier is the *opposite* one (eps >= every reading, all steps damped). The engine tier is covered only by Lemma E (sign-type
  limit under no-atom, SKETCH). Same hole for pure sign, Lion, relu', top-k (section 3).
- **T2**: PROVED under (M) deficit-monotone rules + (G) generic constants + (F) the maximal coefficient is stable. The steady-
  maximal step exponent is *unique*; the only exponent freedom is eps, with **three tiers** (damped / deterministic-undamped /
  CLT-random), S(e) monotone in e. The lead's exception (ii) (lr lowered by a peak guard) is **not a freedom inside the admissible
  set**: it is the symptom (F) fails, i.e. the admissible set is empty (C2: sigma = 1/2 gives a one-step kick, sigma > 1/2 a frozen
  group, two different limits).
- **T3**: PROVED: the limit depends on transient orders only through the *support closure* S (which updates are Theta(1)) and
  through *randomness*; deficit values enter only (R). S is a Boolean closure: statically certifiable *dead* (independence, sign
  symmetry, exact zeros: sound, incomplete), alive only under (G) or by evaluation. The order recurrence is needed only for
  (a) T1 feasibility of degree > 0 groups, (b) the eps value e*, (c) windows (R). Corollary: engine `TRAINED_ALIGNMENT` attained
  at a fixed step <=> (N); `Orders.first is None` is exactly "limit-dead at every fixed T".

## 1. Model, notation, admissible set
**Fixed data D**: graph A (TP-representable: MatMul, Nonlin, Avg, finite sums), Gaussian init with the engine's exponents, groups
g in Gamma, entrywise optimizer Q_g (history function of the group's scaled gradients, entry update -eta n^{-lam_g} Q_g), horizon T,
finite input set (N inputs), batch / error-signal sequence (eps_t), all fixed as n -> inf (TP4b.tex:200: "training time to be
constant, and take only the width to infinity"; batch via the error signals eps_t, TP4b.tex:663-674).
**Orders.** For a quantity y, y = Theta(n^{ord(y)}) in probability (rms coordinate / absolute scalar). *Deficit*
delta(y) = -ord(Delta_k y) (width axis: steady change has ord 0). delta < 0 is an over-step; delta = 0 *alive*; delta > 0 *damped*
(exactly 0 in the limit, Lemma D).
**Coefficient** c = (lam_g, e_g, eta_g, eps0_g)_g: lam_g the *effective* step exponent (abc-symmetry absorbs multiplier/init split
for scale-invariant Q; the *effective init* is part of D), eps_g = eps0 n^{-e_g}, base constants eta, eps0 in (0, inf).
Gradient of g at step k: |g_k| = n^{-gam_{g,k}}; steady (trained, aligned) reading gam*_g. Engine step rule (A1 s3):
  update deficit  delta^upd_{g,k} = sigma_g + deg_g * (gam_{g,k} - gam*_g) + damp_{g,k},  sigma_g := lam_g - lam*_g,
with deg_g in {1 (SGD, mom), 0 (Adam, sign, Lion, Muon), -1 (Shampoo-type falling)} and damp = (gam_{g,k} - e_g)^+ for deg 0.
**Steady maximal (A1')**: sigma_g = 0 and, at the fixed point under the *stated* alignment, delta^upd = 0 for every group.
**Stable at horizon T (S_T)**: for all k <= T, every group, every op output y: delta_k(y) >= 0 (TP's "stable during training",
TP4b.tex:1490-1493, restricted to t <= T).
**Admissible set** A_0(D) := { c : (A1') and (S_T) and eps_g not damping any step it need not (defined in 4.3) }; A_1(D) := c with
some sigma_g > 0 (lowered: a peak guard) and (S_T).
**Support (alive) set** S(c) := {(g,k) : k <= T, delta^upd_{g,k}(c) = 0}; onset K_g(c) := min{k : (g,k) in S(c)} in N u {inf}
(inf means limit-dead at every fixed T; the finite-n escape time T_g^n -> inf). **(N_T)**: K_g <= T for every g maximal in D.
**(G) generic constants**: no exact cancellation of a nonzero limit coefficient (sums of structurally nonzero terms are nonzero);
the support recursion below is then a Boolean system independent of eta, eps0. [N]: RES s1 Lemma G(ii) (a tied lr ratio can sit
on the exceptional set: rho-bar = 0 exactly at eta_a = eta_b, W08a Ex 1) and B1 C5 (critical cancellation c = -1).

## 2. Quoted facts (anchors) used
- F1 (scope) TP4b.tex:679-680 "Assume phi', eps_t, and Q^l_t for all l,t are pseudo-Lipschitz."; footnote 680: |f(x)-f(y)| <=
  C|x-y|(1 + sum |x_i|^d + |y_i|^d). Line 688: Adam covered "in the form (eqn:Qexample) with eps > 0"; relu itself "not covered".
- F2 (Setup) TP4b.tex:1063-1067 (Gaussian): iid Gaussian entries; "The initial scalars c^0 converge almost surely to 0."; "All functions
  psi used in OuterNonlin are pseudo-Lipschitz." OuterNonlin (1033-1040) may take scalars c as arguments and has order r+1 >= 1.
- F3 (Master Theorem) TP4b.tex:1219-1235: scalars c converge a.s. to c-ring; with initial scalars O~(n^{-1/2}), c - c-ring = O~(n^{-1/2}).
- F4 (stability, triviality) TP4b.tex:1490-1493 "stable during training"; 1380 "the unstable (training blows up), the trivial
  (training gets stuck at initialization)"; 1567-1568 trivial = "for every training routine ... f_t - f_0 -> 0"; TP4.tex:707 "the
  function f to stay fixed with time, but for the features to change".
- F5 (relaxation) TP4b.tex:1422 pseudo-Lipschitz "likely be relaxed to allow phi=relu and Q=sgn": *not proved* there.
- F6 (locally Lipschitz) TP4b.tex:4247-4251 equivalence to a constant is preserved under maps "locally Lipschitz" at a nonsingular
  point; 4320-4326 matmul by W with a.s. bounded operator norm preserves equivalence; 2625-2632 rows of V behave as iid samples in W.
- F7 (scalar init) TP4b.tex:2100-2101: random scalar parameter init makes the initial process a mixture of GPs.
- F8 (transfer) TP5.tex:1020: optimal HP "converges as width goes to infinity, i.e. it stays approximately optimal"; TP5.tex:1316
  query zero-init "will generally become nonzero after a gradient step" (true when k, v are nonzero Theta(1) with shared index).

## 3. Lemmas (hand proofs)
**Lemma U (coherent envelope; PROVED).** For program vectors u, v: |(1/n) <u,v>| <= rms(u) rms(v) (Cauchy-Schwarz), equality up to
a constant iff aligned; |W x|_rms <= ||W||_op |x|_rms with ||W||_op = O(1) a.s. for init W (F6). Hence ord(<u,v>/n) <= ord u + ord v,
ord(sum) <= max, ord(Lipschitz map) <= ord input (pseudo-Lipschitz, bounded moments, TP4b.tex:3933). Every order the engine's
*aligned* bracket assigns is an upper bound (`Orders.upper`), by induction over the T-step program (finite). The unaligned
bracket is a lower reading only when independent-source sums are CLT (Lemma R).
**Lemma D (damping substitution; PROVED from F2, F3).** Let Q be smooth with Q(0) = 0, Q' polynomially bounded and
pseudo-Lipschitz, rho = n^{-d} with d >= 0. Then h(z, rho) := rho^{-1} Q(rho z) (h(z,0) = Q'(0) z) is jointly
pseudo-Lipschitz on (z, rho) in R x [0,1] (write h = int_0^1 z Q'(t rho z) dt and use the pseudo-Lipschitz of Q'); likewise
phi(rho z) for pseudo-Lipschitz phi. rho = n^{-d} is an initial scalar -> 0 (F2). So a program in which every n-power multiplying a
vector or scalar is n^{-d}, d >= 0, is a NEXORT program with fixed pseudo-Lipschitz maps in (vectors; scalars) and MT (F3) applies.
A term with d > 0 enters the limit program multiplied by rho -> 0: **it is deleted from the limit**. Because T is fixed and every
map is O(1)-Lipschitz on the bounded-moment class, no later step can re-amplify it (no compounding at fixed T).
**Lemma B (bounded entry update; PROVED).** If |Q| <= 1 (Adam with m/sqrt(v+eps^2) under the bias-corrected filter bound
(1-b1)/sqrt(1-b2) when b2 >= b1^2, sign, Lion, smoothed Muon entries) then for any input v, |(DW v)_i| <= eta n^{-lam} n |v|_{l1/n}
<= eta n^{1-lam} rms(v): the *fully coherent* value. Steady-maximal sizing (A1') in an LLN group sets that value to Theta(1) with
rms(v) at its steady order, so no step can have effect order > 0 on its own group's output *if rms(v) <= steady* (induction on k).
Effects on later layers are O(1)-Lipschitz images (Lemma U). If (B) holds (every forward map reached is locally Lipschitz with
n-uniform constants, no unbounded divisor on a below-steady input), then (S_T) follows from steady stability for deg = 0 groups.
[S]; the b2 >= b1^2 condition is [N] (B1 C4: b2 < b1^2 over-steps for ~ ln n steps, n^{0.696 a}).
**Lemma V (SGD descent identity; PROVED).** For SGD (deg 1) and MSE (or any loss), the first-order output change of one step is
Delta f_a = -eta sum_b eps_b K_n(a,b) with K_n the (n-scaled) NTK, PSD; the loss change at first order is -eta eps^T K eps <= 0, a sum
of nonnegative group terms ||grad_g f||^2. So an over-stepped group's term has a definite sign and cannot cancel against another
group's term at first order.
**Lemma R (CLT seed; PROVED for the Gaussian-source class).** If u is a program vector and v = W~ x (or a fresh init vector)
is independent of u given the program history, then s_n = n^{-1/2} <u,v> | u ~ N(0, |u|^2/n) -> N(0, E[(Z^u)^2]) in law (a.s. in u,
F3). So an n^{-1/2}-sized *scalar* is a Theta(1) Gaussian after the amplification sqrt(n); a non-constant bounded continuous Q
applied to it gives a scalar converging **in law, not in probability** (independent across n or LIL fluctuation). This is not an MT
scalar: the MT rate (F3) says only c - c-ring = O~(n^{-1/2}), not that sqrt(n)(c - c-ring) converges.
**Lemma E (sign-type limits; SKETCH).** Q_rho(z) = Q(z/rho) -> Q_0 pointwise, |Q_rho| <= 1, Q_0 continuous off a closed Lebesgue-null set
N (sgn: N = {0}). Suppose every argument ket Z has no atom on N and a bounded density near N (true for a nonconstant analytic
function of Gaussians). (E1) *Stability*: for a T-step program, an l2-perturbation eta of one update vector perturbs every later
vector by <= C eta (finite composition of pseudo-Lipschitz maps and bounded-operator matmuls). (E2) The mollified Q^{(delta)}
(pseudo-Lipschitz, equal to Q_rho off N_delta) differs from Q_rho on a coordinate fraction p_n(delta) -> P(Z in N_delta) = O(delta)
(W2 convergence of rows, F6/2625), so ||Q_rho(x) - Q^{(delta)}(x)||^2/n <= p_n(delta) -> O(delta). MT gives the limit for Q^{(delta)};
(E1) lets delta -> 0 uniformly in n. *Missing step*: (E1) as a written lemma and the continuity of the limit program in delta
(needs non-atomicity along the delta-program, by the same estimate in the limit). **If an argument ket has an atom at N but is
only approximately there at finite n (limit-zero, n^{-d}-nonzero), the limit is not a function of the limit program**: sgn(n^{-1/2} z)
= sgn z is Theta(1) (random by Lemma R). This is precisely the W-B1' mechanism.

## 4. T1: existence
**Hypotheses H_MT.** (a) Gaussian init (or polynomially smooth non-Gaussian: TP4b.tex:1073-1086), scalar parameters deterministic
[S]: F7 shows random Theta(1) scalar init gives a mixture, [N] witness. (b) phi' and eps_t pseudo-Lipschitz [N]: top-k, argmax,
hard gates are discontinuous with Theta(1)-random decisions, W-C2 (selection is a function of iid draws: loss converges at best in
law). (c) every Q_g in the class of Lemma D, or Lemma E with no-atom (ND), or a Gram-type matrix update (3.table). (d) T, N, batch
fixed [N]: lim_T lim_n differs from lim_n lim_T exactly when some K_g = inf with T_g^n -> inf (W-B1).
**Theorem T1.** Assume H_MT.
(a) [sufficiency, PROVED for tier 4.1] If c satisfies (S_T) and every Q argument has deficit >= 0 (eps >= every reading at every
step <= T, i.e. e_g <= gam_{g,k}), then L_T^n converges a.s. (in L^p for the non-Gaussian setup) and the limit is the limit program
with every delta > 0 term deleted. (b) [sufficiency, SKETCH for the engine tier] If (S_T) holds, eps is at the minimum reading
(e_g = max_k gam_{g,k}), and (ND) holds (no limit-zero-but-nonzero argument), the same conclusion holds via Lemma E; if (ND) fails the
loss converges in law (Lemma R) or not at all. (c) [necessity] If the first violation is at step k <= T and deg_g = 1 with an
unabsorbed over-stepped output, then |Delta_k f| -> inf, so L_T^n has no finite limit; the unqualified converse is false (4.4).
*Proof of (a).* Write the T-step training as one program: init vectors and W~ products, per-step gradients as OuterNonlin (r <= 1 for
finite batch: each gradient entry is sum_{a<=B} dh_a(i) x_a(j)), W_t = W_0 + sum of outer products. Every n-power that appears
multiplying a vector/scalar is of the form n^{-(deficit)}: the multiplier n^{1} of an unnormalised sum Sum_j (Avg with n^{1-lam})
combines with the lr into n^{-delta^upd}, a dh/x rescaling into the gradient deficit. (S_T) says these are all <= 0 (this is the
definition of "no positive power"); replace each by an initial scalar rho = n^{-d} -> 0 (F2). Each Nonlin becomes
psi(z; rho) = phi(rho z) or h(z, rho) of Lemma D, jointly pseudo-Lipschitz on rho in [0,1]. MT (F3) gives every scalar's a.s. limit; the
loss is Avg of a pseudo-Lipschitz function of f (F1). Terms with rho = 0 vanish. QED.
*Why (S_T) is the exact boundary*: a positive power n^{+s} cannot be absorbed in a fixed psi (psi(n^s z) is not uniformly
pseudo-Lipschitz), which is TP4b.tex:1380 "training blows up".
*Proof of (c).* Lemma V: the first-order loss change is -eta eps^T K eps with an n^{s}-sized nonnegative contribution from the
over-stepped group; remainders at second order are of size <= n^{2s} times sign-indefinite terms, so cancellation needs n-tuned
fine structure (excluded by (G)); the quantity grows without bound. In W-A1 (B2): b_3 ~ n^{1/2}, f_3 ~ n^{1/2}. QED (modulo (G)).
**4.1 Tier map for Adam-class steps** (arg = g/eps = n^{e - gam}):
| eps exponent | argument | in literal MT? | limit |
|---|---|---|---|
| e < gam_{k} for some k (eps above that reading) | n^{-d}, d>0: damped, Lemma D | yes | that step deleted |
| e = gam_{k} for all alive k | Theta(1) | yes (TP4b faithful) | nonlinear Q, deterministic |
| e > gam_{k} at some alive k (the engine's rule: eps at the min reading; larger readings have arg -> inf) | -> inf: Q -> sgn | **no** (Lipschitz const 1/rho) | Lemma E under (ND) |
So the literal MT covers the *damped* corner (A1's `EPS_DAMPED_ONSET` regime) and the exactly-faithful corner; the engine's
maximal-alive choice is Lemma E territory. [N] for (ND): W-B1' (argument is a Theta(1) Gaussian by Lemma R: limit random in law).
**4.2 Scope table (optimizers / primitives).**
| object | literal MT | status |
|---|---|---|
| SGD, momentum, AdamW decay | yes (linear Q) | T1(a) |
| Adam / AdamW, eps > 0, args <= Theta(1) | yes (TP4b.tex:688) | T1(a) |
| Adam eps at min reading, sign, Lion, smoothed sign | no | T1(b), SKETCH (Lemma E); pure sgn atom at exact zeros is fine iff the zero is exact at every n |
| relu' (step), top-k, argmax, hard gates | no | relu: F5 not proved; selection: law-level only (W-C2) [N] |
| Muon (Newton-Schulz polynomial), Scion | no (not entrywise) | SKETCH: finite batch & T => momentum matrix G = D X^T with D, X in R^{n x BT} program vectors; each NS iterate = D P_j(Gram) X^T with polynomial P_j in BT x BT Gram scalars: a pseudo-Lipschitz scalar function; exact polar needs nonsingular Gram (locally Lipschitz, F6) |
| Shampoo / SOAP with eps > 0 | no | SKETCH: (L + eps I)^{-1/2} D = D f(Gram-type matrix), f smooth on the spectrum; degree -1 => over-step sources (W-A2) |
Anything with fixed finite rank at fixed T is a Gram-scalar function; unbounded-rank (T growing) is outside [S].
**4.4 Absorbed over-steps (refutes the unqualified converse).** B1's C2: zero-init readout U behind y = RMSNorm(W_r ln h), SGD,
lr(W_r) = d^{-1}: delta^upd = -1/2 at k = 2 and Delta a = d^{1/2}, but y = a/|a| stays Theta(1): the output has a Theta(1) *direction
jump*. A limit probably exists in a re-scaled program (a -> a/d^{1/2}), but it is not an instance of F3 as stated.
CONJECTURE: for primitives with a scale-invariant output (normalisers, softmax, saturating phi) the over-step at a *non-output
quantity* gives a limit of the rescaled program; missing step: MT with an n-dependent but deterministic prefactor at the normaliser
(ratio of two program scalars is locally Lipschitz at a nonzero scalar, F6; here the divisor scalar diverges, so the ratio is
the limit direction: needs a conditioning lemma). Consequence for the engine: `Overstep` is *sound as an existence failure only
when the over-stepped tensor reaches the loss without passing a scale-invariant primitive*; otherwise it is an (N)-class event.

## 5. T2: the identity of the limit is independent of the coefficient (admissible set)
**Prop U (uniqueness; PROVED).** Under (A1') the step exponent lam_g is unique: the steady effect is n^{-sigma_g} times a
coefficient independent of lam_g, linear in n^{-lam} for deg 1, bounded for deg 0, so sigma_g = 0. For deg != 0 groups,
A_0 has *no exponent freedom at all*; for deg 0 the only free exponent is e_g; the constants (eta, eps0) are free but drop out
under (G) (the support recursion of 6.1 has no constants).
**Prop M (monotone support; PROVED under (M)).** (M): every primitive's order rule is *deficit-monotone* (output deficit nondecreasing
in input deficits, on the region deficits >= 0) and deg_g >= 0. Order c' >= c if lam'_g <= lam_g and e'_g >= e_g (c' updates at
least as large). If c, c' both satisfy (S_T) and c' >= c then delta_k(c') <= delta_k(c) for every quantity and every k, hence
S(c) subset S(c').
*Proof.* Induction on k. Update deficit sigma + deg*(gam - gam*) + damp is nondecreasing in sigma, in gam (deg >= 0), in damp
(nonincreasing in e); gam is the output deficit of the backward rules, monotone in the state deficits by (M), and the state
deficit after step k is min/sum of earlier update deficits (sum: product order adds; coherent inner product: adds, plus 1/2 if CLT;
add: min). All of these are monotone. QED.
[S] (M); not monotone: deg = -1 (falling step: smaller gradient -> larger update, W-A2) and any divisor / normaliser input
(gradient ~ 1/a: larger state -> smaller gradient, C2). No counterexample to Prop M inside the stable set was found for those
(B1's L4 failures are over-steps, outside (S_T)); the claim is simply not made there.
**Theorem T2.** Fix D with (M), (G), and let c* := (lam = lam*, e* ) be the engine's maximal choice, e*_g := max_k gam_{g,k} over the
*undamped* recurrence (a self-consistent fixed point: if e >= e* the undamped trajectory is the true one).
(F) assume (S_T) at c*. Then:
(a) every c in A_0 has lam = lam* (Prop U), so A_0 = {(lam*, e)}: the exponent set is a line in e.
(b) S(e) is nondecreasing in e (Prop M) and constant for e >= e*: S(e) = S_max for e >= e*. For e < e* at least one alive step is damped,
and the limit program of c(e) is that of c* with every damped step deleted (Lemma D): L_T^inf(e) = L_T^inf(e*) iff the deleted
steps carry no alive seed (support-wise, iff S(e) = S_max).
(c) the *identity* (which groups are alive, K_g, the limit program) is a function of D alone on {e >= e*}; (N_T) holds iff it holds
for c*, independently of all constants (G).
(d) Lowering (sigma_g > 0) and damping only shrink S: S(c) subset S(c*) for every stable c <= c* ((M), (F)). They are therefore *never
a way to repair a lost direction*: a direction dead at c* is dead at every c <= c*; a direction dead at c* is only revived by
*raising* the coefficient, which breaks (A1') (steady over-step, hence (S_T) once the direction lives: B2 L2, W-A1).
(e) [N] each ingredient: (F) fails => A_0 is empty (C2: the stable choices are sigma >= 1/2; sigma = 1/2 gives a one-step kick (alive only at
k = 2), sigma > 1/2 a frozen group: the identity depends on the coefficient, *and* A_0 and the engine's `NotMaximal` coincide);
eps tier (below) is a genuine choice; (G) fails at tied constants; (M) fails in the divisor / falling cases.
(f) fixed point *stated*: A_0 is defined relative to the stated steady alignment (`TRAINED_ALIGNMENT`); with another stated alignment
lam* moves and so does S. [S]. Not a theorem about the unstated truth.
**5.1 The three eps tiers (the full content of "(i) eps of damped steps").** Let e*_L := max_k gam_k over *LLN-alive* readings and
e*_C := over all readings including CLT-seeded ones (Lemma R readings, n^{-1/2} gradients). Then e*_L <= e*_C and
- e < e*_L: some LLN-alive step is damped: S(e) loses an alive step, deterministic limit, *wrong* (lost direction by sizing: the
  eps-trained-scale loop of B2 W-B1', limit dead at every fixed T, onset (1/2) ln n / ln(1+lambda)).
- e*_L <= e < e*_C: deterministic limit L_{S_LLN}, CLT-seeded directions damped dead (valid MT limit, T1(a)).
- e >= e*_C: S_max; the CLT-seeded directions are alive with Theta(1) *Gaussian* amplitude, hence the limit is a random variable of
  the init environment (Lemma R), deterministic only as eps0 -> 0.
So the engine's rule (eps at the minimum over *both* brackets, `eps_readings`) chooses the third tier: *maximal alive set at the price
of randomness*; tier 2 is the deterministic alternative with a smaller S. The choice is a genuine coefficient decision (not an
architecture property): B2's "fixable by coefficient: yes" for W-B1' is correct, with the added cost that the fix converts a
dead direction into a random one. Which tier the user prefers is outside the engine's theory (it never tunes).
**5.2 Why the lead's (ii) is not an exception.** The peak guard lowers lam_g by sigma_g = P_g - gam*_g > 0 when a transient step has
gradient above the steady one (deg 1). At c* that step over-steps, so (F) fails and A_0 is empty. The engine's output (lr
lowered) belongs to A_1, where by (d) the steady updates of g are n^{-sigma} under-steps: g is dead at every steady step and alive
only at the transient peak steps (C2: kick). Hence "a lost direction under a peak guard" is not "W-B1 independent of coefficients"; it is the
statement that *no admissible coefficient exists* and the limit depends on sigma. This refines B2 s6's table row "W-B2(ii)".

## 6. T3: what transients change
**6.1 The support closure (Boolean limit recursion).** Under H_MT, (G), (S_T): the limit program is a recursion on kets; call a
ket/scalar *nonzero* if not a.s. 0. Order-flags suffice: the deficit of a rule's output is 0 iff the output is nonzero at its
steady order, and deficits are min / sum / sum(+1/2 if CLT) of input deficits (Lemma U), so "deficit = 0" propagates as a Boolean
system:
- init: nonzero iff the init law gives Theta(1) (zero-init: 0); MatMul by init W: W~x nonzero iff x nonzero (fresh innovation with variance
  E[(Z^x)^2]); products nonzero iff all factors are (entrywise); Nonlin phi: nonzero iff some argument is or phi(0) != 0;
- an *Avg / inner product* (1/n) <u,v> is nonzero iff E[Z^u Z^v] != 0: this requires a shared source (a common ancestor in the
  init Gaussian family, including Onsager-correction terms of W^T y) and no forced parity zero. **Certified-zero tests** (sound, static):
  (Z1) *independence*: the source sets of u and v are disjoint and one has mean zero => E = 0 (L1 of B2); (Z2) *sign symmetry*: an
  involution of the init family (flip W_j or w_0) under which Z^u v Z^v flips sign => E = 0; (Z3) *exact zero*: structural zero
  at every n (zero-init and Q(0) = 0, sgn(0) = 0), the engine's `onset` (Z) analysis.
- an update (g,k) is alive iff its gradient reading is at its steady order (all factors alive, coherent) and sigma_g = 0 and no
  damping: this is S(c).
Then (Lemma L1, PROVED): the alive set is the least set containing the Theta(1) init seeds closed under these rules; zero is a
fixed point of the limit recursion when every update vanishes at zero gradient, so an LLN-dead seed never promotes at any fixed T.
Static completeness fails: (Z1)-(Z3) are sufficient for dead; positive-mass zero events (token data, label balance, V = 2
cancellation: RES s0 O1/O8) and parity zeros that depend on the value of a moment (O2: lambda_2 = 0 decides nothing) mean alive
is certified only under (G) or by evaluation (quadrature, DICH certificates). Decision of (N_T): sound-dead static, alive by (G).
**Theorem T3 (what transients change).** Assume T1's (S_T) at a c in A_0 with e >= e*_L (deterministic tier) or e*_C (random tier).
(i) L_T^inf is a function of (D, eta, eps0, S(c)) only; deficit *values* never enter the limit (Lemma D: delta > 0 is deleted).
(ii) Hence transient orders change the limit only through S (the set of alive updates and their onsets K_g) and through randomness
(Lemma R). By T2(a)-(d) both are determined by D (and the eps tier), not by lam, eta, eps0.
(iii) For each transient fact:
| fact | changes the limit? | decided statically? |
|---|---|---|
| finite onset K_g < inf (chain of exact zeros: zero readout, adaLN-zero, LoRA, query-zero with shared-index outer product) | T < K only; for T >= K the intended limit with constants shifted | yes: finite step-indexed Boolean fixpoint (Z3) + (G); K <= 1 + longest chain over *full-system* steps (RES O12.4) |
| LLN-dead seed (n^{-1/2} inner product of independent sources feeding a loop, W-B1: scalar gate + trainable readout) | **yes: direction dead at every fixed T**, finite-n escape T^n_g -> inf (ln n or n^{sigma/2} ln n) | dead certified by (Z1)/(Z2); *non*-dead needs (G)/evaluation; the window needs the recurrence but not the decision |
| CLT-seeded alive direction with eps at the CLT reading (tier 3), sign decided by a CLT quantity, selection maps | random limit in law (not a.s.): HP optimum per seed | yes: provenance of the min reading (CLT type, Lemma R) + the list of non-Lipschitz primitives; harmful only if a later non-odd map follows (W-C3) |
| exact ties (identical experts, zero router) | limit stuck at the dense branch for all n | yes (Z3), `DegenerateInit` |
| onset window exponent L_i, ln n factors (RES O12.2: c n^{L_i} <= T_i <= N C n^{L_i} ln n) | **not the fixed-T limit**; the regime T ~ T^n_g | needs the order recurrence (deficits as numbers) |
| n^{-1/2} / n^{-1/4} corrections, deficit > 0 terms | (R) only: |L^n - L^inf| = O~(n^{-1/2}) (F3) | n/a |
(iv) Decidability summary: **(N) and randomness are static** (Boolean closure + provenance); **windows, SGD feasibility (S_T for deg > 0) and the
eps value e*_L/e*_C need the order recurrence**. The recurrence's only coefficient role is therefore e* and the SGD peak, matching
A1's consumer list (T1, T2, T4); everything else it computes is (R) or a report.
(v) Corollary (engine reading): `Orders.first is None` <=> K_g = inf <=> limit-dead at every fixed T; `TRAINED_ALIGNMENT` (the
aligned steady rule) is attained in the limit iff the aligned fixed point lies in the closure of the seeds (6.1). The engine's
unaligned bracket is the CLT reading; its n^{-1/2} entries are exactly the Lemma-R seeds.
**Proof of (i)-(ii).** By T1 (Lemma D) the limit program has the same vertex set as the engine's graph with each update vector
multiplied by rho_{g,k} in {0,1} (1 iff alive, deficit 0). Scalars of the limit are fixed functions of (kets, constants). The alive
flags are fixed by the Boolean recursion of 6.1, which reads orders only through "equals the steady order". T2 fixes lam, e; so
the limit depends on (D, constants, e tier). (iii) is the case analysis of 6.1; the window row: a fixed-T limit sees T^n_g -> inf
as K_g = inf (all deficits > 0 at every k <= T), so growing windows are limit-dead; conversely bounded T^n_g is a finite K_g by Lemma D
(Theta(1) alive step in the limit program). QED.

## 7. Hypothesis ledger
| hyp | role | mark | witness / note |
|---|---|---|---|
| pseudo-Lipschitz phi', eps_t, Q | T1 | [N] | top-k/argmax routing W-C2 (law-level); sgn atoms W-B1'; relu F5 |
| Gaussian init, scalars deterministic | T1 | [S] | TP4b.tex:2100-2101 mixture of GPs |
| fixed T, N, batch | T1,T3 | [N] | W-B1: lim_T lim_n != lim_n lim_T (K_g = inf, T^n_g ~ (1/2) ln n/ln mu) |
| (S_T) all n-powers <= 0 | T1 | [N] | W-A1 (SGD scalar gate lr_g = n^{1/2}): f_3 ~ n^{1/2}; Lemma V |
| (ND) no limit-zero-but-nonzero Q argument | T1(b),T2 tier 3 | [N] | W-B1' (Gaussian argument, limit in law) |
| (F) c* stable | T2 | [N] | C2 (B1): A_0 empty; sigma = 1/2 kick vs sigma > 1/2 frozen |
| (M) deficit-monotone, deg >= 0 | T2(d) | [S] | failing mechanisms: divisor (C2), falling step (W-A2); no counterexample to the conclusion found |
| (G) generic constants | T2,T3 | [N] | RES Lemma G(ii) tied ratio rho-bar = 0 at eta_a = eta_b; B1 C5 c = -1 |
| (B) forward-bounded primitives, b2 >= b1^2 | Lemma B | [S]/[N] | b2 < b1^2: n^{0.696 a} over-step for ~ ln n steps (B1 C4) |
| stated steady alignment | A_0 | [S] | A_0 is relative to `TRAINED_ALIGNMENT` |
| H1 absorption (normalisers) | T1(c) | qualifier | C2: output Theta(1) after a d^{1/2} over-step |
| finite rank (Gram reduction) | T1 for Muon/Shampoo | [S] | rank <= BT at fixed T; unbounded rank outside |

## 8. Open items (CONJECTURE, missing step)
1. Lemma E (sign / Lion / Adam at the engine's eps tier): written stability lemma (E1) and continuity of the limit program in delta.
2. Absorbed over-steps (4.4): limit of the rescaled normaliser program; conditioning lemma for the diverging divisor.
3. Muon / Shampoo at fixed T: Gram-scalar reduction is exact algebra; missing an MT corollary for outer-sum updates with scalar-coefficient
   functions (OuterNonlin of order BT, F2) and nonsingularity of the Gram for exact polar.
4. Prop M beyond deficit-monotone rules: S can be non-monotone only via gradient over-steps (B1: mixed-monotone gradient), outside (S_T);
   CONJECTURE it holds on the whole stable set; missing the sign of the gradient-deficit dependence on each state coordinate. Multi-group
   stable sets may have several maximal elements.
5. Width axis only (depth, batch, duration are other limits). HP transfer (F8) also needs (S_T) uniformly on a compact HP set, continuity
   of L_T^inf and a unique minimiser; not re-proved.

## 9. Corrections to B2 / engine implications (reading only)
- B2 (E) converse needs the absorption qualifier (4.4); B2 s6 "W-B2(ii)": lowering is outside A_0, the identity depends on sigma until sigma_min (peak guard).
- B2 W-B1' "fixable: yes": three tiers (5.1); `eps_readings` takes both brackets, so it is tier 3: add to `EPS_BELOW_TRAINED_GRADIENT` that the limit is
  random in law when the minimum is a CLT reading. The min-reading eps is outside the literal MT (4.1): its correctness rests on Lemma E (SKETCH).
- B2 s7's gap is 6.1: `onset` "a sum of structurally nonzero terms is nonzero" is right for vectors, wrong for inner products (Avg), where the
  test is a shared source (Z1/Z2). **Lost direction = property of (A, init, Q)**: Dead(D) = {g : K_g(c*) = inf} by 6.1; by T2(a),(d) every c in A_0 u A_1 has
  S(c) subset S_max; raising lam leaves A_0 and over-steps one step after the direction lives (unless it lives only at k = T: a different limit at that single T).
