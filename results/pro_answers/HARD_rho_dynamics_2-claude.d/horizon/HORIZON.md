# HORIZON.md — law-E fixed point (I), the rho = 0 end past one step (II), a well-posed horizon statement (III)

Round 2, piece "th". Nothing in the repo was edited; no repo pytest / lake was run. Scripts and raw outputs are in
this directory (numpy only): `sim.py` (finite-n simulator), `s1.py` / `s1.out` (deterministic T = 1 scans, uses
round 1's `attention/mlp.py` unmodified), `s2.py` / `s2.out` (T = 2 discontinuity), `s34.py` / `s3_half.out`,
`s4_one.out` (T in {1, 2, 5}, both branch laws), `e1.py`, `e1b.py` / `e1b.out` (normed-read feedback).

Labels.
- PROVED (finite n): an inequality or identity true for every realisation of the network, proof given.
- PROVED (limit recursion): a proof about round 1's T = 1 width-first recursion (LIMIT.md 2.1), a deterministic object.
  It is a statement about networks only through the sgn / ReLU limit exchange, which another piece of this round
  treats; nothing here closes it.
- NUMERICAL (deterministic): a scan of that recursion by quadrature, no sampling. NUMERICAL: finite-n runs, three seeds.
- HEURISTIC, OPEN, FALSE as usual.

Notation. <x, y> := x.y / n. Stream h_{l+1} = h_l + U_l, U_l = c g_l, g_l = W2_l relu(W1_l N(h_l)); S = rms(h_{L+1});
f = <r, h_{L+1}> / S. D = sum_l ||U_l||^2, Q = ||sum_l U_l||^2 (norms in the <.,.> metric), J = Q / D,
rho = (J - 1)/(L - 1). e_i = eta_i / sigma_i (per-entry step eta_i / n). gamma^2 = sigma1^2 sigma2^2 / 2.
Class C and Theorem A as in round 1 (T = 1, B = 1, probe = train, exact sign, frozen embedding, independent frozen
scalar read, eta2 > 0). "The engine's law E": hidden lr depth-free, branch factor c = c_hat (L J)^-1/2; I did not
re-read the shipped code (another piece does); I rely on the owner's referee's derive call on v43: hidden lr (0, 0),
`res_* op multiplier` and hidden eps (-1/2, -1).

Dropped from my first brief, on instruction: any "rho as a function of tuned constants", the SDE clock (I found no
well-posed statement: under the weak-force family the realised rho is a Theta(1) random function of the batch
history; HEURISTIC, not written up).

## 0. Summary of verdicts

| # | Claim | Label |
|---|---|---|
| I.1 | c -> rho_1(L; c) is continuous on [0, inf) for every L >= 2 | PROVED (limit recursion) |
| I.2 | a law-E fixed point exists for every c_hat > 0; every fixed point lies in [c_hat / L, c_hat / sqrt(L (1 + c1 (L-1)))] | PROVED (limit recursion) |
| I.3 | fixed points of law E = solutions of M(c) := c^2 L J_L(c) = c_hat^2; unique for every c_hat iff M is strictly increasing; implied by d ln J / d ln c > -2; two fixed points differ by a factor < min(sqrt L, c1^-1/2) | PROVED (algebra + I.2) |
| I.4 | M is strictly increasing at T = 1: d ln J / d ln c in [-0.40, +0.06] on the whole scanned grid (10 step pairs, L in {2, 4, 16, 64}, c in [1e-3, 1e2]); L = inf: d ln rho / d ln A in [-0.25, 0] (need > -1) | NUMERICAL (deterministic). Analytic proof OPEN |
| I.5 | the plain iteration rho -> F(rho) has F' in [-0.03, +0.20] on the grid: a contraction, no 2-cycle | NUMERICAL (deterministic) |
| I.6 | so neither the period-2 cycle nor the two-fixed-point seed can be the T = 1 limit object | follows from I.4, I.5 |
| I.7 | at T >= 2 with an exact sign step and B = 1 the map c -> J(c) has jump discontinuities (where the loss derivative at a later step changes sign); a downward jump of M gives two law-E fixed points, an upward one gives none (the iteration then cycles) | jump: NUMERICAL (T = 2, J 6.5 -> 1.7); the two consequences: PROVED (elementary); attribution to round 1's T = 5 / 20, B = 128 loops: HEURISTIC |
| II.1 | at c = c0 L^-1/2 with a depth-free step the stream after the first step has rms >= c0 sqrt(L) eta2 sigma1 / (3 pi): for every horizon T >= 1 the run is not stable during training | PROVED (limit recursion), new short proof without pair kernels |
| II.2 | terminal stream at horizon T: Q_T >= L^2 c^2 dbar^2 e_out^2 with e_out the measured read efficiency | PROVED (finite n) |
| II.3 | terminal makeup grows with depth at T = 2, 5 at the rho = 0 end, also when the loss derivative flips sign | NUMERICAL (slopes of makeup^2 in L: 0.5 to 0.9). Unconditional proof OPEN |
| II.4 | "T-step growth >= c L eta k T" (idea N2) | FALSE as stated (steps are not aligned: consecutive own directions can be anti-correlated; with a sign flip the read projection returns to the target). True replacements: II.1, II.2 |
| II.5 | L* (step-one doubling depth) = smallest L with (L-1) rho_1(L; c0 L^-1/2) >= 1: computed from the recursion; within 20 % of 1 + 1/rho_2(e1, e2) for e <= 0.3 | T = 1: exact for the limit recursion (NUMERICAL deterministic values); T > 1: measured only |
| III.1 | Lemma W: J >= L e_out^2, e_out := |f S - f_abl s_1| / (sqrt(R^) L d_rms) | PROVED (finite n, any T, B, optimizer, block type) |
| III.6 | displacement form: (sqrt(Q_mv) - sqrt(Q_0))^2 <= Q_T <= (sqrt(Q_mv) + sqrt(Q_0))^2; split-free and checkable, but its premise is the conclusion up to the init term | PROVED (finite n); status of the premise: restatement |
| III.2 | Theorem H: (M1) step-one makeup <= K, (M2) horizon branch-carried output >= phi sqrt(R^), with II.1 and the entrywise travel bound, give J_T >= k L, k explicit | PROVED: finite n except II.1 (limit recursion) |
| III.3 | the premises are not the conclusion: runs with J = Theta(L) and e_out -> small exist (target 0.1: e_out 0.07, J / L 0.2) | NUMERICAL |
| III.4 | no noise / drift split is used, so the sign of any init / trained cross term is irrelevant | PROVED (it is inside Q on both sides) |

## I. The law-E fixed point at T = 1

Object: the recursion (i)-(iv) of LIMIT.md 2.1 at fixed L, parameters (sigma1, sigma2, q0, R, eta1 >= 0, eta2 > 0),
s = +1. rho_1(L; c) = sum_{l != l'} E[D_l D_l'] / ((L-1) sum_l (hat_l + E D_l^2)), J_L(c) = 1 + (L-1) rho_1(L; c).
Law E at depth L: c = c_hat (L J_L(c))^-1/2.

### I.1 Continuity. PROVED (limit recursion)

Claim. For every L >= 2, c -> rho_1(L; c) is continuous on [0, inf).

Proof. Let (x, y', u) be iid N(0, 1) and, for pi = (omega, mu, theta, p) in [0, 1] x R x R x (0, inf),
  zeta = sigma1 x,  Zhat1 = sigma1 (omega x + sqrt(1 - omega^2) y'),  uhat = sigma2 sqrt(p) u,
  z = Zhat1 + 1{x > 0} (mu uhat - eta1 theta sign(u)).
The block scalars are Phi_1 = E[uhat relu(z)], Phi_2 = E[1{x > 0} relu(z)], Phi_3 = E[relu(z)^2],
Phi_4 = E[relu(zeta) relu(z)]  (nu = Phi_1 / p, kappa = Phi_2, hat = sigma2^2 Phi_3, Cov = sigma2^2 Phi_4).
(a) Each Phi_i is continuous in pi. For every sample with x != 0, u != 0 the integrand is continuous in pi: the only
discontinuous factors, 1{x > 0} and sign(u), do not contain pi, and relu is continuous. On a compact set of pi,
|z| <= sigma1 (|x| + |y'|) + C |u| + C, so the integrands are dominated by a polynomial in (|x|, |y'|, |u|);
dominated convergence. (This includes omega = 1, the first block.)
(b) Induction on l. q_l = q0 + (l-1) c^2 gamma^2 and p_l = R / q_l are continuous and positive. Suppose the
scalars of blocks k < l are continuous in c. Then S_l^2 = q0 + c^2 sum_{k<l} hat_k + c^2 sum_{k,k'<l} E[D_k D_k'] is
continuous, and S_l^2 >= q0 > 0 (H_l = h_1 + c sum (ghat_k + D_k) with h_1 independent of every ghat and every delta).
Hence omega_l = (q0 + c^2 sum_{k<l} Cov_k)/(S_l s_l), theta_l = sqrt(2/pi) omega_l and
mu_l = (c^2 sigma1^2/(S_l s_l)) sum_{k<l} [nu_k - eta2 kappa_k sqrt(2/(pi p_{k+1}))] are continuous, so by (a) the
scalars of block l are. E[D_l D_l'] is a polynomial in (nu, kappa, sqrt p) times r_ll' = sqrt(q_min / q_max) or
arcsin r_ll', both continuous.
(c) The denominator is >= L sigma1^2 sigma2^2 / (4 pi) > 0 (round 1, Lemma 3). QED.

### I.2 Existence and the bracket. PROVED (limit recursion)

Claim. For every c_hat > 0 and L >= 2 there is c* > 0 with c* = c_hat (L J_L(c*))^-1/2, and every such c* satisfies
  c_hat / L <= c* <= c_hat / sqrt(L (1 + c1 (L-1))),  c1 the constant of Theorem A.
Proof. 1 + c1 (L-1) <= J_L(c) <= L for every c >= 0 (Theorem A (c); Q <= L D is Cauchy-Schwarz). G(c) :=
c_hat (L J_L(c))^-1/2 - c is continuous on [0, inf) by I.1; G(c_hat / L) >= 0 and
G(c_hat / sqrt(L (1 + c1 (L-1)))) <= 0. Intermediate value theorem. A fixed point equals c_hat / sqrt(L J), so the
bounds on J give the bracket. QED.
Limits asked for: c -> 0: J_L(c) -> J_L(0) in [1 + c1 (L-1), L], G -> c_hat / sqrt(L J_L(0)) > 0. c -> inf: G <= c_hat
L^-1/2 - c -> -inf.

### I.3 The uniqueness criterion. PROVED (algebra)

c is a fixed point iff M(c) := c^2 L J_L(c) = c_hat^2. M is continuous, M(0) = 0, M(c) >= c^2 L -> inf. So:
- the fixed point is unique for every c_hat iff M is strictly increasing on (0, inf);
- sufficient: lower Dini derivative of ln J in ln c > -2 everywhere;
- necessary for a period-2 cycle of the plain iteration c -> c_hat (L J(c))^-1/2 at a fixed point: d ln J / d ln c
  > 2 there (the multiplier is -(1/2) d ln J / d ln c). In the rho variable, F(rho) := rho_1(L; c_hat (L (1 + (L-1)
  rho))^-1/2) has F'(rho) = -((L-1) rho / (2 J)) d ln rho_1 / d ln c: F' > 0 where rho_1 falls with c (larger lr;
  monotone iteration), F' < 0 where it rises (small lr; alternating iteration), a 2-cycle needs F' <= -1 somewhere;
- two fixed points c_a < c_b of one c_hat satisfy (c_b / c_a)^2 = J(c_a) / J(c_b) <= L / (1 + c1 (L-1))
  < min(L, 1 / c1). So multiplicity can never change the exponent, only the constant.
Remark (meaning). M(c) = Q / d^2 with d^2 = D / (c^2 L): the squared stream displacement in units of the mean
per-unit-factor write energy. Uniqueness is "that normalised makeup increases with the branch factor".

### I.4 Is M increasing at T = 1? NUMERICAL (deterministic); analytic proof OPEN

`s1.py` (quadrature recursion, 47 log-spaced c in [1e-3, 1e2], sigma = (1.2, 1.3), q0 = 1):

| (e1, e2) | L = 2 | L = 4 | L = 16 | L = 64 |
|---|---|---|---|---|
| (.05, .05) | [-0.000, +0.000] | [-0.000, +0.002] | [-0.000, +0.021] | [-0.000, +0.056] |
| (.1, .1) | [-0.000, +0.000] | [-0.000, +0.007] | [-0.000, +0.043] | [-0.018, +0.050] |
| (.3, .3) | [-0.004, -0.000] | [-0.004, +0.007] | [-0.065, -0.000] | [-0.219, -0.000] |
| (.4167, .5385) | [-0.015, 0] | [-0.034, 0] | [-0.152, 0] | [-0.322, 0] |
| (1, 1) | [-0.048, 0] | [-0.110, 0] | [-0.264, 0] | [-0.395, 0] |
| (3, 3) | [-0.113, 0] | [-0.197, 0] | [-0.289, 0] | [-0.315, 0] |
| (.5, .05) | [-0.003, 0] | [-0.005, +0.005] | [-0.062, 0] | [-0.215, 0] |
| (.05, .5) | [-0.006, 0] | [-0.008, +0.007] | [-0.041, 0] | [-0.183, 0] |
| (3, .1) | [-0.024, 0] | [-0.063, 0] | [-0.179, 0] | [-0.341, 0] |
| (.1, 3) | [-0.090, 0] | [-0.165, 0] | [-0.271, 0] | [-0.320, 0] |

Entries: [min, max] of d ln J / d ln c over the c grid. M is increasing in all 40 cells; no violation found. The
extreme values are a factor 5 inside the thresholds (-2 for multiplicity, +2 for a 2-cycle). F' ranges over
[-0.027, +0.198] on the grid (I.5). L = inf (c = c0 / L, the 2-D ODE; uniqueness of A* = A^ / rho_1(A*) needs
d ln rho_1 / d ln A > -1): [-0.246, 0], [-0.247, 0], [-0.216, 0], [-0.177, 0], [-0.064, 0] for the five diagonal step
pairs, A in [1e-3, 1e4].
Not a proof: a grid of step pairs at one (sigma1, sigma2), finite difference on a c grid. What a proof needs: a bound
|d ln rho_1 / d ln c| < 2 from the recursion; I have none. What is PROVED is the factor bound of I.3.

### I.6 / I.7 What the 2-cycle and the two-fixed-point seed can and cannot be

Cannot be: a property of the T = 1 limit object (I.4, I.5: unique fixed point, contracting iteration, on the grid).
They were seen at T = 5 / 20, n = 256, exact sign, B = 128, eta = 0.3 (round 1, 5.2).

Can be (mechanism; the jump is NUMERICAL at T = 2, its consequences PROVED, the attribution HEURISTIC). With an
exact sign step the update depends on the loss only through sign(chi_t). At T >= 2, B = 1, the sign at step 2 is
sign(f_1(c) - y), and f_1 is increasing in c. At the c where f_1 crosses y the second step reverses, and the
terminal Gram jumps. `s2.out` (n = 1500, L = 16, eta = (.5, .7), y = 0.25, T = 2; seed 0, seeds 1, 2 alike with the
jump at cL in (0.6, 0.7), (0.35, 0.5)):

| cL | 0.35 | 0.5 | 0.6 | 0.7 | 0.8 | 1.0 | 1.3 |
|---|---|---|---|---|---|---|---|
| f_1 | .138 | .203 | .243 | .281 | .316 | .380 | .46 |
| sign(chi_1) | - | - | - | + | + | + | + |
| rho_2 | .387 | .378 | .370 | .050 | .059 | .080 | .104 |
| M = c^2 L J | .052 | .104 | .147 | .053 | .075 | .137 | .271 |

M jumps down from .147 to .053: every c_hat^2 in (.053, .147) has two law-E fixed points (rho* = .37 and
rho* = .05 to .08), and the plain iteration converges to either depending on its start. Elementary consequences
(PROVED): if M is increasing on both sides of a jump at c+, a downward jump gives exactly two solutions of
M = c_hat^2 for c_hat^2 in (M(c+ +), M(c+ -)); an upward jump gives none for c_hat^2 in (M(c+ -), M(c+ +)), and the
iteration then moves up from below c+ and down from above it: it cycles around c+ and does not converge.
So both pathologies are what a sign change of the loss derivative produces: a discontinuity of the trajectory in c,
not a bifurcation of a smooth law. It changes the constant rho (by a factor 5 to 7 here), never the bracket of I.2.
Attribution to round 1's runs (HEURISTIC, not rerun): they sit at eta = 0.3, "in the crossover", T = 5 / 20, with a
linear teacher, where the residual chi_b = (a_t - 1) y_b changes sign for all batch elements at once when the fitted
amplitude a_t crosses 1; B = 128 does not smooth a common-mode flip.
Consequences. (1) For exact-sign runs past one step, the closed-loop rho is not single-valued in c_hat: the
referee's objection stands, with a mechanism. (2) An optimizer whose step is continuous in the gradient history
(Adam with memory and eps > 0) has a continuous c -> J at finite n up to O(1/n) ReLU jumps, so a fixed point exists by
the argument of I.2 given 0 < J <= L; uniqueness is then again "M increasing", unproved. (3) Nothing here changes an
exponent.

## II. The rho = 0 end (c = c0 L^-1/2, depth-free hidden step) past one step

### II.1 Stream growth after the first step, without pair kernels. PROVED (limit recursion)

Claim. Class C, T = 1 recursion, any c > 0, L >= 1:
  |<r, sum_l U_l^(1)>| >= c L eta2 sigma1 sqrt(R) / (3 pi),
hence  ||h^(1)_{L+1} - h_1|| >= c L eta2 sigma1 / (3 pi)  and  |f_1| S_1 >= c L eta2 sigma1 sqrt(R) / (3 pi).
At c = c0 L^-1/2: the stream displacement after one step is >= c0 sqrt(L) eta2 sigma1 / (3 pi): makeup of order
sqrt(L). Also J_1 >= c1'' L with c1'' = e2^2 / (9 pi^2 [1 + (1 + e1/sqrt(pi))^2] [1 + (1 + e2/sqrt2)^2]) (Theorem A's
conclusion with a constant 6 % smaller than c1 and a proof that needs no arcsine kernel and no pair bound).

Proof. U_l^(1)/c = ghat_l + D_l, D_l = nu_l delta_{l+1} - eta2 kappa_l sign(delta_{l+1}) (s = +1). r is an initial
vector, independent of every hat: <r, ghat_l> = 0, and <r, h_1> = 0. (r, delta_{l+1}) is Gaussian with
delta_{l+1} = r / s_{L+1} + (independent increments), so <r, delta_{l+1}> = R / s_{L+1} > 0 and
<r, sign(delta_{l+1})> = sqrt(2/pi) <r, delta_{l+1}> / sqrt(p_{l+1}) = sqrt(2R/pi) sqrt(q_{l+1} / q_{L+1}).
nu_l <= 0 (Lemma 1) and kappa_l >= sigma1 / (2 sqrt(2 pi)) (Lemma 2) give
  -<r, U_l^(1)/c> >= eta2 (sigma1 / (2 sqrt(2 pi))) sqrt(2R/pi) sqrt(q_{l+1}/q_{L+1}) >= (eta2 sigma1 sqrt R / (2 pi)) sqrt(l / L),
using (q0 + l x)/(q0 + L x) >= l / L. sum_{l=1}^L sqrt(l / L) >= 2L/3. Cauchy-Schwarz: ||sum U|| >= |<r, sum U>|/sqrt R.
<r, h^(1)_{L+1}> = f_1 S_1 by definition of f. J_1 = Q / D >= (c L eta2 sigma1 / (3 pi))^2 / (c^2 L C_d). QED.

Corollary (instability during training, every T >= 1; PROVED (limit recursion)). A run of the rho = 0 end
(c = c0 L^-1/2, eta depth-free) has sup_{t <= T} ||h^(t)_{L+1} - h_1|| >= c0 sqrt(L) eta2 sigma1 / (3 pi) for every
horizon T >= 1 and whatever the later loss derivatives do. This is the normed-read form of TP VI's "(alpha, gamma) =
(1/2, 0) is not stable during training" (docs/papers/tp6.md:147, Claim 7.2; :161 gives f_1 = Theta(L^(1-alpha-gamma))
for linear SGD): with a normed read the output cannot grow, the stream does. Scope: exactly Theorem A's (B = 1,
probe = train, exact sign, frozen embedding, independent frozen scalar read, eta2 > 0, width first); a statement about
networks only through the T = 1 exchange.
Check (`s3_half.out`, n = 1500, c0 = 1, eta = (.5, .7)): makeup^2 after step 1 = 3.2, 4.6, 6.4 at L = 8, 16, 32
(bound: 0.06, 0.13, 0.25: valid, loose by 25x, as c1 was).

### II.2 The terminal stream at horizon T: what is provable. PROVED (finite n)

Lemma W (III.1) gives, for every run, Q_T >= (f_T S_T - f_abl s_1)^2 / R^ = (c L d_rms e_out)^2. So at
c = c0 L^-1/2 the terminal makeup is >= c0 sqrt(L) d_rms e_out / s_1: it grows like sqrt(L) whenever the measured read
efficiency e_out and the write RMS d_rms are depth-free. That is a conditional statement; the condition is a
different measurable (III.3).

### II.3 Is terminal growth at T >= 2 a theorem? OPEN; NUMERICAL yes

`s3_half.out` (c = L^-1/2, eta = (.5, .7), n = 1500, B = 1, three seeds; seed means):

| target y | T | makeup^2 at L = 8, 16, 32 | slope in L | J at L = 8, 16, 32 | e_out at L = 8, 16, 32 | sign(chi_t) |
|---|---|---|---|---|---|---|
| 1 | 1 | 3.19, 4.61, 6.41 | 0.50 | 1.96, 2.87, 4.26 | .33, .31, .28 | - |
| 1 | 2 | 4.96, 6.84, 9.67 | 0.48 | 2.45, 3.66, 5.73 | .48, .42, .37 | -- |
| 1 | 5 | 10.3, 16.5, 26.5 | 0.68 | 3.28, 5.73, 10.3 | .59, .55, .53 | ----- |
| 0.1 | 2 | 4.29, 7.26, 11.8 | 0.73 | 2.36, 3.94, 6.65 | .08, .09, .08 | -+ |
| 0.1 | 5 | 8.15, 16.1, 30.2 | 0.94 | 3.23, 6.11, 11.6 | .23, .23, .26 | -++-- |

(The asymptotic slope of makeup^2 is 1; these depths are in the crossover, J = 2 to 12.) The makeup grows at every
T, and grows faster when the loss derivative flips sign: the reversed step does not undo the first one, because the
time-1 stream is drift-dominated, the features and the backward signs at time 1 differ from those at time 0 on a
Theta(1) fraction of coordinates, and the two rank-one updates do not cancel.

Why no proof. A lower bound on <w, sum_l U_l^(T)> for a fixed w needs a sign for <w, sign(delta^t_{l+1})> at every
t < T. For t >= 1 the normed read gives delta^t_{L+1} = (r - f_t v^t)/S_t, and at the rho = 0 end v^t is itself
dominated by the earlier own directions. In the saturated limit (v^1 proportional to sign(r)) one computes
E[sign(r) sign(r - f_1 v^1)] = 1 - 2 erf(sqrt(2/pi)/sqrt2) = -0.15: consecutive own directions are anti-correlated, so
no fixed direction collects all steps (HEURISTIC computation; it is why II.4 is false). An honest route to a theorem
is the T = 2 recursion with its extra terms (III.5 lists them); not done.

### II.4 FALSE: "after T steps with a one-signed loss derivative the stream has moved by >= c L eta k T"

Counter-evidence (NUMERICAL): y = 1, signs all equal, c = L^-1/2, L = 32: makeup^2 = 6.4, 9.7, 26.5 at T = 1, 2, 5,
i.e. displacement 2.5, 3.1, 5.1: sublinear in T at T = 2 (factor 1.23, not 2). Reason: the paragraph above.
True replacements: II.1 (first step, proved) and II.2 (terminal, in terms of the measured read efficiency).
A counterexample to any unconditional T-step growth statement must also be excluded by hypothesis: chi_t = 0 (target
equal to the output: sign(0) = 0, nothing moves).

### II.5 L*

Definition (operational, on the rule's own run). The rho = 0 rule asserts that at c = c0 L^-1/2 the makeup is
depth-free. By K1 / P162's identity makeup^2 = c^2 L d^2 J / q0, so on that run makeup^2(L) / makeup^2(rule) = J(L)
whenever d is depth-free. L*_t := the smallest L at which J at time t reaches 2 (makeup^2 doubled, (L-1) rho = 1).
Past L*, transferring with the rho = 0 rule from L0 to L1 mis-sets the branch factor by sqrt(J(L1) / J(L0)) (the
factor the makeup premise would have required; PROVED algebra, round 1 (2.5)); with a depth-constant rho this is
sqrt((1 + L1/L')/(1 + L0/L')), L' = (1 - rho)/rho (the owner's L*), -> sqrt(L1 / L0) for L0 >> L'.

Step-one value L*_1 (exact for the limit recursion; inputs e1, e2 and the init makeup a = c0^2 gamma^2 / q0, all
quantities the engine holds: lr / init std, init scales, base branch constant). `s1.out`, sigma = (1.2, 1.3), q0 = 1:

| (e1, e2) | 1 + 1/rho_2 | L*_1, c0 = 0.3 | c0 = 1 | c0 = 3 |
|---|---|---|---|---|
| (.05, .05) | 433 | 451 | 430 | 460 |
| (.1, .1) | 109 | 116 | 111 | 122 |
| (.2, .2) | 28.0 | 32 | 32 | 36 |
| (.3, .3) | 13.0 | 16 | 17 | 20 |
| (.4167, .5385) | 5.6 | 8 | 9 | 11 |
| (1, 1) | 2.1 | 4 | 5 | 6 |

rho_2 = (2/pi^2)(e1^2 + 2 e1 e2) + e2^2 / pi is round 1's small-step coefficient. Status of the closed form
L*_1 ~ 1 + 1/rho_2: HEURISTIC (small steps, small init makeup); the table shows it within 6 % at e = .05 to .1,
20-30 % at e = .2 to .3, off by 2x at e = 1. Certified (PROVED, limit recursion): L*_1 <= 2 / c1'' (II.1), which is
loose by three orders (4500 against 9 at e = (.4167, .5385)).
Horizon value L*_T, T > 1: no formula and no bound beyond L*_T <= 2 / e_out^2 (Lemma W, finite n, e_out measured).
NUMERICAL: rho_T at L = 8, c = L^-1/2, e = (.4167, .5385), y = 1: .137, .208, .326 at T = 1, 2, 5, i.e.
1 + 1/rho = 8.3, 5.8, 4.1: L* falls with T, as idea N2 expects, but "(gamma / (eta k T_eff))^2" has no derived T_eff.
What the engine can report from this: L*_1 as an upper estimate of where the rule's run leaves the makeup class
(at step one), stated as a T = 1, B = 1, limit-recursion quantity. Not a horizon value.

## III. A well-posed horizon statement

### III.1 Lemma W (read floor). PROVED (finite n)

Setting: any network whose final stream is h_{L+1} = h_1 + sum_l U_l, read f = <r, h_{L+1}> / S, S = rms(h_{L+1}), r
the read vector in force at the horizon. Any T, B, optimizer, block type, width. Define
  s_1 = rms(h_1),  R^ = <r, r>,  f_abl := <r, h_1> / s_1  (the output with every branch ablated),
  d_rms := sqrt(D / L)  (RMS write norm, branch factor included),
  e_out := |f S - f_abl s_1| / (sqrt(R^) L d_rms)   (read efficiency of the writes).
Then
  (W1)  f S - f_abl s_1 = <r, sum_l U_l>                         (identity),
  (W2)  Q >= (f S - f_abl s_1)^2 / R^,   J >= L e_out^2,   0 <= e_out <= 1,
  (W3)  sqrt(Q) >= s_1 (phi - phi_abl) / (1 + phi),  phi := |f| / sqrt(R^), phi_abl := |f_abl| / sqrt(R^).
Proof. (W1): <r, h_{L+1}> = f S and <r, h_1> = f_abl s_1. (W2): Cauchy-Schwarz, |<r, sum U>| <= sqrt(R^) sqrt(Q);
divide by D = L d_rms^2; e_out <= 1 from Q <= L D. (W3): S >= s_1 - sqrt(Q) and (W2). QED.
Pooled over a probe set: Q, D, and (f S - f_abl s_1)^2 are averaged over probes; (W2) holds for the averages.
Lean shape: in a real inner product space, for U : Fin L -> E and w : E, `inner w (sum U)^2 <= ||w||^2 ||sum U||^2`
(`real_inner_mul_inner_self_le` / `abs_real_inner_le_norm`), then `k L ||w||^2 D <= inner w (sum U)^2 -> k L D <= Q`
for w != 0. On `PNNet`, sum U = `xs L - xs 0` (the owner's bridge item 2), w = the read vector. The hypothesis is a
bound on one inner product with a fixed vector, not on the pair sum: unlike `offdiag_floor_pooled` it is not the
conclusion rewritten.

Check of the identity at finite n: |f S - f_abl s_1 - <r, sum U>| <= 5e-7 in every run (column `id`).

### III.2 Theorem H (horizon). PROVED: finite n, except its use of II.1 (limit recursion)

Premises, all measured on the run at depth L (frozen embedding, frozen independent read for II.1; sign-like step with
per-entry travel <= eta_i T / n):
  (M1) step-one makeup: ||h^(1)_{L+1} - h_1|| <= K s_1            (the stream after the first step is bounded),
  (M2) horizon output: |f_T S_T - f_abl s_1| >= phi sqrt(R^) s_1   (the branches carry a nonzero output at T).
Used facts:
  (A1) ||h^(1)_{L+1} - h_1|| >= k1 c L, k1 = eta2 sigma1 / (3 pi)                                  [II.1]
  (A0) every write has ||U_l|| / c <= d_max := (||W2_l(0)||_op + eta2 T)(||W1_l(0)||_op + eta1 T)   [finite n: the
       update of each matrix has Frobenius norm <= eta T, and rms(N(h)) = 1].
Conclusion: c <= K s_1 / (k1 L) and
  J_T >= L (phi k1 / (K d_max))^2.
Proof. (M1) + (A1): c <= K s_1 / (k1 L). (M2) + (W2): Q_T >= phi^2 s_1^2. (A0): D_T <= c^2 L d_max^2. Divide. QED.
The purely finite-n form, with no use of II.1, is Lemma W itself: J_T >= L e_out^2.

What it says. If (M1) the first step did not blow the stream up and (M2) the trained output is not zero, then the
write Gram at the horizon is coherent at order L. Neither premise mentions an inner product between writes, a
noise / drift split or a width limit. (M1) is the makeup premise the law already carries (`DEPTH_FREE_MAKEUP`), read
at step one instead of at the optimum; (M2) follows from a loss decrease (squared loss: rms f >= (1 - sqrt(1 - eps))
rms y if the loss fell by a fraction eps).
What it does not say. (a) It does not derive c ~ 1/L from the dynamics at the horizon: the forcing is (M1), which
is a premise, and (A1), which is a T = 1 theorem. (b) The constant is useless as a number: at the test point below
k = (phi k1 / (K d_max))^2 ~ 5e-6 (T = 5, K = 1.3, d_max = 30) against a true J / L ~ 0.4 (d_max is an operator-norm bound, k1 inherits Theorem
A's looseness). The measured form J >= L e_out^2 is tight to 20 %. (c) A trained read can carry the output on the
embedding alone; then f_abl absorbs it and (M2) can fail with the model fitting perfectly: correct, such a run needs
no coherent branch.

### III.3 Not vacuous, not the conclusion. NUMERICAL

`s4_one.out` (c = 2 / L, eta = (.5, .7), n = 1500, B = 1, three seeds; seed means) and `s3_half.out`:

| law | y | T | L | J | L e_out^2 (Lemma W) | e_out | step-one makeup^2 | phi = |f_T| |
|---|---|---|---|---|---|---|---|---|
| c = 2/L | 1 | 2 | 8 / 16 / 32 | 2.75 / 4.88 / 9.14 | 2.03 / 3.80 / 7.25 | .50 / .49 / .48 | 1.61 / 1.25 / 1.01 | .82 / .86 / .88 |
| c = 2/L | 1 | 5 | 8 / 16 / 32 | 3.53 / 6.58 / 12.6 | 2.80 / 5.18 / 9.65 | .59 / .57 / .55 | same | .96 / .97 / .97 |
| c = 2/L | 0.1 | 2 | 8 / 16 / 32 | 2.18 / 3.25 / 5.24 | 0.04 / 0.14 / 0.31 | .07 / .09 / .10 | same | .1 |
| c = 2/L | 0.1 | 5 | 8 / 16 / 32 | 3.08 / 5.41 / 9.98 | 0.36 / 0.78 / 1.52 | .20 / .21 / .20 | same | .2 to .4 |
| c = L^-1/2 | 1 | 5 | 8 / 16 / 32 | 3.28 / 5.73 / 10.3 | 2.74 / 4.90 / 8.94 | .59 / .55 / .53 | 3.19 / 4.61 / 6.41 | .95 |
| c = L^-1/2 | 0.1 | 5 | 8 / 16 / 32 | 3.23 / 6.11 / 11.6 | 0.47 / 0.92 / 2.12 | .23 / .23 / .26 | 3.19 / 4.61 / 6.41 | .4 |

- Not vacuous: at c = 2 / L, y = 1, both premises hold with depth-free constants (step-one makeup^2 falls to its
  drift value ~1, phi = .8 to .97, e_out = .48 to .59 with a slope of -0.03 to -0.05 in L), and Lemma W captures 75-80 %
  of J at T = 2 and T = 5.
- Not the conclusion: with y = 0.1 the output premise is weak (e_out = .07 to .10, L e_out^2 = 0.04 to 0.3) while
  J = 2.2 to 5.2 at c = 2/L, and J = 11.6 at L = 32 on the other law. The premise is sufficient, not necessary; it reads a different quantity
  (one projection of the stream displacement, obtained from two forward passes and the write norms).
- The premise that fails at the rho = 0 end is (M1): step-one makeup^2 = 3.2, 4.6, 6.4 at L = 8, 16, 32.

### III.4 The negative init / trained cross term is harmless. PROVED

Lemma W and Theorem H bound Q, the squared norm of the whole stream displacement, from below by one projection.
Any decomposition U_l = N_l + A_l changes neither side. A negative pooled cross term 2 off(N, A) (round 1 measured
-0.38 to -0.40 of the trained term at T = 5, c ~ lr ~ L^-1/2, B = 128) lowers Q, but Q cannot fall below
(f S - f_abl s_1)^2 / R^. In these B = 1, probe = train runs the same cross term in the init-map split is positive
(xa / aa = +0.5 to +2.2, both laws); its sign depends on the protocol and is irrelevant here.
If one does want a split, only noise-noise orthogonality is needed for a two-sided bound (PROVED algebra):
(sqrt(Q_A) - sqrt(Q_N))^2 <= Q <= (sqrt(Q_A) + sqrt(Q_N))^2 with Q_N = D_N when the noises are mutually orthogonal.

### III.5 The feedback term itself (kept from my first brief; HEURISTIC derivation, NUMERICAL check)

For the record, since II.3's missing proof and round 1's F7 both turn on it. At T = 2 the time-1 backward vector
depends linearly on each block's time-1 forward noise through the norms' radial projections:
  d delta^1_{l'+1} / d ghat^1_l = -c f_1 / S_1^2  -  c^2 sum_{k > max(l, l')} <g^1_k, delta^1_{k+1}> / (S^1_k)^2  + (terms with eta1),
the first term from the final norm (delta_{L+1} = (r - f v)/S), the second from each block's input norm
(-(c/S_k) v_k <v_k, W1_k^T b_k> and <v_k, W1_k^T b_k> = <g_k, delta_{k+1}> exactly). By Stein's lemma the init write
of block l then has <g^0_l, sign(delta^1_{l'+1})> = Gamma^01_l x (that coefficient) x 2 p_{delta^1_{l'+1}}(0),
Gamma^01_l = sigma2^2 <a^0_l, a^1_l>. `e1b.out` (n = 1500, y = 1, three seeds, mean over l != l'):


| law | eta | L | measured (3 seeds) | predicted from the two terms (3 seeds) |
|---|---|---|---|---|
| c = 2/L | (0, .7) | 8 | -.074, -.080, -.084 | -.077, -.074, -.088 |
| c = 2/L | (0, .7) | 16 | -.039, -.049, -.032 | -.056, -.049, -.060 |
| c = L^-1/2 | (0, .7) | 8 | -.097, -.100, -.104 | -.099, -.096, -.112 |
| c = L^-1/2 | (0, .7) | 16 | -.075, -.078, -.065 | -.089, -.079, -.100 |
| c = 2/L | (.5, .7) | 8 | -.090, -.100, -.104 | -.102, -.098, -.114 |
| c = L^-1/2 | (.5, .7) | 16 | -.069, -.080, -.052 | -.088, -.080, -.097 |

Sign and size are right; agreement is 3-10 % at L = 8 and the prediction is 15-30 % too large at L = 16 (the density
at zero is a kernel estimate from n = 1500 coordinates, and terms of the next order in c are dropped): a
semi-quantitative check, not a validation of a formula. With eta1 = 0 the two terms account for the measured value; with eta1 > 0 the two
further terms (W1 update along sign(v^0); the dot part of W1(0)^T b along v^0) are missing from the prediction.
Size: relative to the drift pair sum the cross term is of the order of the noise share of the stream,
c^2 L Gamma / S^2 <= D_N / S^2, i.e. O(1 / J) under any law: O(1/L) at c ~ 1/L, Theta(1) in the crossover L ~ L* and
at c ~ lr ~ L^-1/2, small again once the stream is drift-dominated. (Round 1's "O(L^-1/2) at c ~ L^-1/2 with a
depth-free step" is not what this gives.) Sign of the leading term: sign(chi_1 f_1), negative while the output moves
toward the target, positive after an overshoot. No split removes it: projecting each write on the functions of all
backward histories makes noise orthogonal to every drift exactly and leaves a noise-noise term of second order in
the same coefficient (PROVED algebra; orders HEURISTIC).

### III.6 Which premise, honestly (after the numerics piece, ../num/RESULTS2.md Q2)

Every bound of the form J >= <w, h_{L+1} - h_1>^2 / (||w||^2 D) is true at finite n with no hypothesis; the choice of
w decides whether it is informative or a restatement.

| w | premise it turns into | independent of the Gram? | tightness | cost |
|---|---|---|---|---|
| the read vector r (Lemma W) | branch-carried output per unit of summed write norm, e_out | yes: output, stream norm, write norms | 75-80 % of J here (B = 1, probe = train, y = 1); 2-20 % when the target is small (y = 0.1). Not run on the pooled B = 128 protocol | two forward passes |
| the read gradient df/dh_{L+1} (tangent to the stream) | displacement along the current ascent direction | yes | poor: median J_w / J = 0.04 at L = 64, 0.00-0.05 at B = 128 (numerics piece, Table 2.3) | one backward pass |
| the trained displacement h_{L+1}(T) - h_{L+1}(0) | "the stream moved by k L D" | no: J_moved ~ J - 1 | 0.77-1.0 at L = 64 (numerics piece) | one forward at the init weights |

So there are two honest statements, and they are different in kind.
(a) Lemma W / Theorem H: a premise on a different observable (the function the branches compute). It is sufficient,
not necessary, and it is silent when the branch-carried output is small against the read norm or when the coherent
write is not along r. On the numerics piece's protocol I expect it to be weak for the same reason their
target-weighted variants are (0.02 to 0.5); I did not run it there.
(b) The displacement form. PROVED (finite n, triangle inequality): with Q_0 the init value of Q on the probe and
Q_mv := ||h_{L+1}(T) - h_{L+1}(0)||^2,
  (sqrt(Q_mv) - sqrt(Q_0))^2 <= Q_T <= (sqrt(Q_mv) + sqrt(Q_0))^2,   hence   J_T >= (sqrt(Q_mv) - sqrt(Q_0))_+^2 / D_T.
Premise: Q_mv >= k L D_T. This is close to the conclusion (it is the conclusion up to the init term, which is
Q_0 ~ D_0, one unit of J). What it buys, and all it buys: no noise / drift split, no `hNA`, no width limit, one extra
forward pass at the stored init weights, and a two-sided bound, so it can be falsified on a run. It should replace
P+ only as the definition of what is asserted, not as a derivation.
What the numerics piece rules out as premises (I agree and withdraw K3 in that form): net / gross travel efficiency
(sign at T = 20 sits at the random-walk value while the trained-part coherence is 0.64-0.82), and per-step
first-order descent (true for every block of every sign step at finite n, since <grad_l, dW_l> = -lr ||grad_l||_1,
but the realised / first-order ratio falls to 0.03-0.3 while J / L stays 0.29-0.65).
Consistency of the other findings with this file: their T = 1 scan (60 configurations, d ln(c^2 L J)/d ln c >= 1.59,
|F'| <= 0.21) agrees with I.4-I.5 (mine: >= 1.60, <= 0.20); their "F per realisation is non-monotone at T >= 2 because
sign descent overshoots and reverses" is I.7's mechanism, seen there at B = 128; their growth at the rho = 0 end in 13
regimes, random balanced labels fastest, agrees with II.3 (sign flips do not cancel the growth); "no growth at
eta = 0.03 up to L = 64" is what II.5 predicts if their eta is of the order of the relative step (L*_1 ~ 1 + 1/rho_2 is
several hundred at e = 0.05; HEURISTIC, their convention not checked); their cross term decaying at c = 1/L and at
c = L^-1/2 with a depth-free step, persisting only at c = eta = L^-1/2, is III.5's "order of the noise share of the
stream, O(1 / J)".

## IV. What I could not do

- An analytic proof that M(c) is increasing at T = 1 (I.4).
- Any theorem about the terminal stream at T >= 2 at the rho = 0 end that does not use a measured premise (II.3).
- A horizon value of L* (II.5).
- A derivation of (M1): that the tuned run keeps the stream bounded is the makeup premise, not a consequence.
- Statements for B >= 2, probe != train, trained read / embedding inside II.1 (they inherit Theorem A's scope).
  Lemma W has none of these restrictions.
