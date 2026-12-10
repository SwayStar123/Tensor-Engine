# RE_a: random-environment trained CLT at trained steps k >= 1

Read/think only; no code run. Inputs: `ADV.md` (A2, A3(b), MUST-FIX 1), `O5a.md` (T1, T2, CE-A/B), `T4a.md` Thm A, Cor 3.4,
Lemma R+, §3.3 Step 0, `T4b.md`, `T3.md` Prop 6.1/6.2, `P450/T1b.md` Prop 3.1, referee `P452_referee_T4.md`. T4a Thm A and
Cor 3.4 are cited, not re-proved. Did not read RE_b.md.

## 0. Verdicts

| # | Statement | Status |
|---|---|---|
| L1 | Sequential Gaussian conditioning for an m x n readout used forward (R x) and transposed (R^T v), adaptively, any number of times: answers = (regression on earlier answers) + (scale)(I - P_V) xi_k, xi_k iid N(0, I_m) independent of the past; R^T v = (answer-determined part) + fresh Gaussian vector | **PROVED** |
| T3 | Quenched CLT for a trained program with finitely many exactly-Gaussian O(1)-acting answers xi: conditional on xi the program is a T4a program with external constants; sqrt(n)(Theta_n - Theta(c_n(xi))) => N(0, Sigma(xi)), stably; no regression term when conditioning on the exact xi | **CONDITIONAL** on T4a Thm A + Cor 3.4, (E1)-(E6) below |
| T3' | Empirical-process (functional delta, Donsker in eta) form with regression correction Cov(IF_eta, f) Var(f)^-1 eta | **CONDITIONAL**; equivalent to T3 once the centring is read as expansion in c (§3); not an independent route |
| R | Rate in the environment: scalars O_P(n^-1/2) (tight, per xi and unconditionally); vector rms n^-1/2 only in the T4b weighted-L2 class; **no L^q (q>=2) moment rate** (constants blow up like |z|^-q at the 0/0 wall) | scalars CONDITIONAL; no-moment claim **PROVED** by the toy integral (§5) |
| E | Engine exponents survive: exponent reads are quenched statements, attained where the random coefficient is a.s. nonzero; zero on a probability-p event is a data/environment probability | **CONDITIONAL** (T3) |
| iv | Router Adam step in the e1 = 0 (zero-limit gradient) regime at eps matched to the CLT-scale gradient: update = Q_eps~(D(xi)), a Theta(1) C^{1,1} function of Gaussian xi; the trained program is Theta(P_n; xi) with Theta PC^{1,1} in xi off walls | **CONDITIONAL** (needs H_sym-linear D, (E3)) |
| Ob | Exact obstructions: (Ob1) an O(1)-acting CLT-scale scalar that is a *nonlinear* sum (not Gaussian-linear in an init tensor with coefficient computed without it); (Ob2) no uniform-in-xi remainder (blow-up at walls); (Ob3) branch-uniform (RS) across xi-cells (ADV O5-2); (Ob4) k>=1 feedback of *CLT-scale* shifts onto O(1) selection when a wall is within n^-1/2 of xi (a vanishing-probability layer, not controlled) | OPEN |

Release consequence: V4.1/K3 are random environments; their limit is a *kernel* xi -> TP limit. T3 applies to the part whose
O(1)-acting scalars are classes (a)/(b) of §2; the dense Llama arm is outside this file.

## 1. L1: exact answers of a fixed-fan-out readout

**Setting.** R in R^{m x n}, m fixed, rows r_1..r_m iid N(0, I_n) (gauge factors are deterministic scalings, put aside).
R' := every other init array (independent of R). A program is a sequence of F_{k-1}-measurable queries: forward x_k in R^n
(answer a_k = (<r_a, x_k>)_a in R^m) or transposed v_l in R^m (answer w_l = R^T v_l = sum_a v_{l,a} r_a in R^n). F_k is the sigma-field of
R', all previous queries and answers. U_{k} := span of forward queries, V_{k} := span of transposed v's (in R^m).

**Lemma L1 (PROVED).** Let hat u_k := Pi_{U_{k-1}}^perp x_k / |Pi_{U_{k-1}}^perp x_k| (if the denominator is 0, the answer is determined).
(a) a_k = sum_{l<k} beta_{kl} a_l + (|Pi^perp x_k|/sqrt n... in gauge-free form: s_k) (I - P_{V_{k-1}}) xi_k, with beta from Pi x_k = sum beta_{kl} x_l and the
revealed transposed constraint <w_l, x_k> = v_l . a_k fixing the V-component; xi_k ~ N(0, I_m) independent of F_{k-1} and of xi_{<k}.
(b) R^T v' = (answer-determined: P_V v' components and the part of the rows in U) + |(I - P_V)v'| z, z a Gaussian vector on U^perp with iid-like
coordinates (a standard TP fresh vector), independent of F_{k-1}, of xi_{<=k}.
*Proof.* The observed linear functionals of r in R^m (x) R^n are e_a (x) x_l (spanning R^m (x) U) and v_l (x) e_j (spanning V (x) R^n).
Conditionally on them r equals its projection onto S := R^m (x) U + V (x) R^n plus an independent standard Gaussian on S^perp =
V^perp (x) U^perp (Gaussian conditioning on linear observations; adaptivity is handled by conditioning sequentially, the queries being
F-measurable: Bolthausen / T4a Lemma R's invariant). The new functional e_a (x) x_k splits as e_a (x) Pi_U x_k (in S) + P_V e_a (x) Pi_U^perp x_k (in
S, the revealed constraint) + (I - P_V)e_a (x) Pi_U^perp x_k (in S^perp, fresh). The last is N(0, |Pi^perp x_k|^2 (I - P_V)) given F_{k-1}. For (b),
v' (x) e_j has fresh part (I - P_V)v' (x) Pi_U^perp e_j. Independence of xi_k from later fresh vectors: they live in directions hat u_{<=k}^perp. xi_k is then
independent of F_{k-1} (fresh), hence (xi_k) iid independent of R'. ∎
*Supports:* the engine's "readout rows are initial vectors" (provenance kind "fn") with Lemma R+ extended to m x n, m fixed. Together with
T4a Lemma R+ (square blocks), every Gaussian array use is covered.

**Trained R.** After a step, R_k = R_0 - sum (eta^/n^g)Q(g_{.j}) with g_{aj} = sum_t delta_{ta} x_{tj}: column j of R_k is an (N) instruction on the row
omega_j with the scalars delta_{ta} as parameters (no Outer sum, since the summed index is the token index, fixed). So R_k x = R_0 x - (a Moment (M) of the
rows). Queries of the trained matrix are queries of R_0 plus Moments: L1 still reveals R_0 only.

## 2. Which scalars are exact external constants

Say a program scalar is **O(1)-acting** if, after the engine's gauge, it enters a map that is not smooth at its limit (selection, 1/|z| of an rms_norm
over fixed dim, a clipped step) or is the argument of an O(1) nonlinear update. Classes:
- (a) **readout answers** xi_k of L1 (router logits sqrt(n) r, wkv/c_norm/kv_norm/indexer q,k pre-norms, `wkv_a`+`kv_norm` in K3, indexer weights w_th).
  Exactly N(0, I) given the past (L1): independent of R' by construction.
- (b) **H_sym gradients**: a scalar read of the form (1/n)<dz, a> with dz = J R_h linear in a readout/head R_h and a computed without R_h
  (T1b Prop 3.1, PROVED, mixing-stable). E.g. the router's cotangent D_{t,e} = sqrt(n)<g, v_e - u>/n when the only R_h-dependence of g is the head. Conditionally on the
  rest, D is exactly Gaussian N(0, sigma^2 K).
- (c) all other CLT-scale scalars (nonlinear sums, energies) act at O(n^-1/2) only: ordinary IF terms of T4a Thm A.
(Ob1): an O(1)-acting scalar outside (a)/(b) (e.g. n^-1/2 sum (h_i^2 - 1) feeding a selection) is not covered (T1b §3 "Not covered").

## 3. The theorem

**Hypotheses.**
- (E1) Gaussian arrays; readouts have fixed fan-out m, fixed counts of uses (K steps, fixed batch/positions/E/k); all (C1)-(C5) of
  referee §4 D0 for the *conditional* program (AdamW at fixed relative eps~ on the scale each tensor's gradient has *given xi*, SGD, Muon).
- (E2) Every O(1)-acting scalar is class (a) or (b): xi = (xi_1..xi_J) collects them, iid N(0, I) (or N(0, K) for (b)), independent of R' (L1, T1b 3.1);
  J fixed.
- (E3) The remaining program, with xi as external constants entering through Scalar instructions (a_k = s_k (I-P_V) xi_k, s_k = a program scalar
  |Pi^perp x_k|), is in T4a's class (A1)-(A2): kernels PC^{1,1} in (rows, scalars) *near the limit scalars for xi in a compact K away from walls*.
- (E4) Walls W := {xi: some selection tie at its xi-limit scores} union {xi: an rms_norm preactivation has zero limit} union {kink arguments = 0}.
  P(xi in W) = 0: selection and kink walls are zero sets of nonzero piecewise-analytic functions of xi (H-nonconst: each score difference is not
  identically 0 on any open set); rms_norm wall {z = 0} is a point (m >= 1). The cell structure (selection pattern, relu pattern) is locally constant off W.
- (E5) Branch-uniform (RS): for a.e. xi the limit Grams of the conditional program are nonsingular and s_k^2 > 0 (Ob3).
- (E6) gauge: constants enter as c_n = n^-g xi (g = 0 scale-free/SP cells, g = 1/2 mu-P cells) with deterministic Gram-dependent scalings (C^{1,1} at a positive limit Gram).

**Theorem T3 (quenched trained CLT). CONDITIONAL on T4a Thm A + Cor 3.4 and (E1)-(E6).** Let Theta_n be finitely many scalars of the trained program, k <= K.
Let Theta(c) be the TP limit of the conditional program with constants c.
(a) (Theta_n, xi) has exactly Gaussian marginal xi (any n), and Theta_n => Theta(xi) in law: the limit is a *random environment* (kernel xi -> TP limit), not a number.
(b) For a.e. xi: conditional on xi, sqrt(n)(Theta_n - Theta(c_n(xi))) => N(0, Sigma(xi)), Sigma from T4a §3.2 for the conditional program with its walls frozen
(no flip-surface term). Unconditionally (sqrt(n)(Theta_n - Theta(c_n(xi))), xi) => (Sigma(xi)^{1/2}N, xi), N independent of xi (stable convergence).
(c) Expansion of the centring (g = 1/2): sqrt(n)(Theta_n - Theta(0)) => grad_c Theta(0)·xi + Sigma^{1/2}N: Gaussian conditional on xi *with the regression correction
grad_c Theta·xi*; non-Gaussian unconditionally (O5a CE-B). For g = 0 the centring Theta(xi) is random and no correction is separate.
(d) Tightness: sqrt(n)(Theta_n - Theta(c_n(xi))) = O_P(1), so the rate is n^-1/2 in the environment.
*Supports:* TRAINED_CLT (quenched form) and the proposed RANDOM_LIMIT_ENVIRONMENT (§7).
*Proof.* (a): L1. (b): for a given xi, the conditional program is, by L1(b), a TP program in R' and the fresh coordinates z (Lemma R+) with the answers as the
Scalar instructions a_k = s_k (I-P_V)c_k; the independence of xi from (R', z) gives exactness of conditioning; (E3),(E5) give T4a (A1),(A2); localisation radius
chosen smaller than the distance of the limit scalars to the walls (positive for a.e. xi by (E4)); Cor 3.4 gives the centring at Theta(c_n). For bounded continuous f, g,
E[f(sqrt n(Theta_n - Theta(c_n(xi)))) g(xi)] = integral g(x) E[f(.)|xi = x] N(dx) -> integral g E f(Sigma(x)^{1/2}N) dN(x) by dominated convergence: no uniformity in x
(T3 Prop 6.1's argument). (c): Taylor in c. (d): from (b). ∎

**Hand-check of the independence claim (the one non-citation step).** xi_k = <r, hat u_k>, hat u_k in span-complement of earlier queries and measurable w.r.t. R' and xi_{<k}:
given F_{k-1}, <r,hat u_k> ~ N(0, I) by L1; so E[g(R', xi_{<k}) h(xi_k)] = E[g] E[h(N)]: independent. ∎

### 3.1 Functional-delta form T3' (what the task proposes) and why it reduces
Write eta_n := H(P_n) := sqrt(n) P_n[r~ hat u(.; P_n)] (triangular in k). Von Mises: eta_n = G_n[f_bar] + o_P(1), G_n = sqrt(n)(P_n - P), f_bar_k := IF of H_k at P (it contains the
Ud-type term c_k = E_omega[r~ d hat u]). Then Theta_n = theta(P_n; eta_n) and
sqrt(n)(Theta_n - theta(P; eta_n)) = G_n[IF_{eta_n}] + o_P(1) if (D1) mu -> theta(mu; eta) is Hadamard-differentiable at P uniformly over eta in a compact K
(PC^{1,1} regularity in (mu, eta) off walls gives it: the remainder is bounded by sup of the second derivative times |P_n - P|^2 in the weighted norm of T4a V.1);
(D2) F := {IF_eta : eta in K} U {f_bar_k} is P-Donsker (L^2-continuity in eta of PC^{1,1}-kernels with polynomial envelope: bracketing entropy by a Lipschitz
parametrisation of a compact finite-dimensional K; envelope in L^2). Then G_n => G in l^inf(F), and sqrt(n)(Theta_n - theta(P;eta_n)) => G[IF_{eta}]|_{eta = G f_bar} by
asymptotic equicontinuity + the continuous mapping theorem (path continuity of eta -> G[IF_eta]). Gaussian conditioning of the jointly Gaussian (G[IF_.], G f_bar) gives
Z | eta ~ N(Cov(IF_eta, f_bar) Var(f_bar)^-1 eta, ...) — the task's regression correction. By L1, Var(f_bar) = I and eta_n =_d xi exactly; comparing with T3(b), the conditional
law of Z given eta = xi is N(0, Sigma(xi)) once the centring is Theta(c_n(xi)): **the regression term is the first-order part of the centring shift** Theta(c_n(xi)) - Theta(0)
= n^-1/2 grad_c Theta·xi in the mu-P gauge, not an extra term, whenever the O(1)-acting scalars are class (a)/(b) (their coupling to the rest of the program being exactly
the independence of L1). If an O(1)-acting scalar is *not* exactly Gaussian-independent (Ob1), T3' is the only available form and Cov(IF_eta, f_bar) is genuinely
nonzero: **OPEN** (D1, D2 verified only in the §5 toy where everything is explicit). Honest status: T3' adds nothing proved beyond T3.

### 3.2 (iii) transposed use R^T dlogit
From L1(b): R^T delta = (components in span of earlier queries, determined by answers: R Pi_x) + |(I-P_V)delta| z, z fresh (R Pi_x^perp). In the conditional program the first part
is a Scalar-weighted combination of past vectors (an (N) instruction with constants xi and Gram scalars), the second a fresh coordinate: both T4a instructions.
No new Outer structure; the backward vector of the readout therefore carries the *environment* only through the scalars xi. (Its scale is gauge-dependent: mu-P entries n^-1.)

### 3.3 (iv) router step in the e1 = 0 regime
The router's gradient entries g_{e,j} = sum_t delta_{t,e} x_{t,j} with delta = n^-1/2 D, D class (b) (H_sym, Gaussian-linear in the head, coefficient without it).
With Adam at eps = eps~ n^-1/2 (the engine's rule: eps tracks the training-scale gradient; here the CLT scale, which for this tensor *is* its gradient scale):
Q_eps(g_{e,j}) = Q_eps~(sum_t D_{t,e} x_{t,j}) (Theta(1) argument), C^{1,1} (Lemma Q: Hessian constant 1/eps~^2, smooth at fixed eps~ > 0). The resulting logit change
Delta r_{t',e} = -eta^ n^-g' P_n[Q_eps~(sum_t D_{t,e} x_{t,.}) x_{t'}] is a Moment (M) of the rows with scalar parameters D: its limit is the deterministic function
E[Q_eps~(sum_t D_{t,e} x_t) x_{t'}] of xi (Gaussian quadrature over the TP limit law of the rows x). Hence the step-1 logits are Theta(1) *nonlinear* functions of xi, the step-2 selection is a cell
of the conditional program, and Theta_n = theta(P_n; xi) with theta PC^{1,1} in xi off the walls {r_(k)(xi) = r_(k+1)(xi)}; (E4)'s H-nonconst holds because Q_eps~ is odd/
strictly monotone coordinatewise and the experts' D_{.,e} are iid. **Conditional**: if instead eps >> gradient scale (damped source), Delta r = O(n^-1/2): O4. If eps << (sign regime) Q is
discontinuous in D at 0 only; D has a density: a wall of probability 0 in xi but with the T4a §5 obstruction for rows (Q acts rowwise on g_{e,j}): excluded.

## 4. Rate within the environment
- **Scalars:** O_P(n^-1/2) for each xi and unconditionally (T3(d)); constants depend on xi.
- **Vectors:** rms rate n^-1/2 only where T4b's weighted-L^2 class holds per xi; across a discontinuous level the referee's n^-1/4 caveat applies unchanged.
- **Moments in n: none.** E[sup(1/|z|^q)] for the 2-d toy is infinite for q >= 2 (integral r^-q r dr diverges at 0); in dimension m, finite iff q < m. T4a's L^q bounds (V1) are for the localised program;
  the environment adds a heavy tail at the wall, so L^q rates (q >= m) fail and only O_P/distributional rates hold. Near-wall layer: P(|z| < t) ≍ t^m, so by taking t = n^-delta
  the unconditional error is O(n^-m delta) + the conditional rate on {|z| >= t} whose constant ~ t^-q (Ob2/Ob4): a Berry-Esseen rate would be n^{-1/2 + O(delta)} worse, not proved.

## 5. Hand-checked toy (explicit numbers)
x in R^n with x_j = ±1 (unit RMS), R in R^{2 x n} iid N(0,1), z := n^-1/2 R x. Then z ~ N(0, I_2) **exactly** at every n (|x|^2/n = 1). rms_norm over the 2 output coordinates (eps_norm -> 0):
q = sqrt(2) z/|z| = sqrt(2)(cos phi, sin phi), phi ~ U[0, 2 pi) exactly and independent of |z| (rotation invariance). Scalar head s = a·q with a = (1,0): s = sqrt(2) cos phi; loss L = s^2/2 (target 0).
- E[s] = 0, E[s^2] = 2 E cos^2 phi = 1: a *random environment*, no deterministic limit.
- Gradient: dL/dz = s dq/dz·a = (sqrt(2)/|z|) s sin phi (sin phi, -cos phi) = (sin 2phi/|z|)(sin phi, -cos phi): tangent to the circle (scale invariance: dL/dz ⟂ z). Check: z·(sin phi, -cos phi)|z|^-1.. = cos phi sin phi - sin phi cos phi = 0 ✓.
- **SGD step** on R with step eta n^-1/2 (so that Delta z = -eta dL/dz·|x|^2/n = -eta dL/dz exactly): z' = z + eta (sin 2phi/|z|)(-sin phi, cos phi) = |z| hat z + eta (sin 2phi/|z|) hat z^perp. Hence
  tan(phi' - phi) = eta sin 2phi / |z|^2, |z'|^2 = |z|^2 + eta^2 sin^2 2phi/|z|^2.
  Numbers: eta = 1, phi = pi/4, |z| = 1: phi' = pi/4 + arctan 1 = pi/2, q' = sqrt(2)(0,1), s' = 0, |z'|^2 = 2. phi = pi/6, |z| = 1: sin 2phi = 0.8660, phi' = 30° + arctan 0.8660 = 30° + 40.89° = 70.89°, s' = sqrt(2) cos 70.89° = 0.463.
  (a different cell gives a different O(1) post-step value: Theta' = s' has an O(1) random law).
- **Adam step** (first step, eps~ = 1, entries g_{aj} = delta_a x_j, |g_{aj}| = |delta_a|): Delta z_a = -eta delta_a/(|delta_a| + eps~). Take phi = pi/4, |z| = 1: z = (0.7071, 0.7071), delta = (0.7071, -0.7071); Q = 0.7071/1.7071 = 0.4142.
  z' = (0.7071 - 0.4142, 0.7071 + 0.4142) = (0.2929, 1.1213), |z'| = sqrt(0.0858 + 1.2573) = 1.1589, s' = sqrt(2) 0.2929/1.1589 = 0.3574. Smooth in z (Lemma Q), singular only at z = 0.
- **Walls and regularity:** the only wall is z = 0 (a point); theta(xi) is C^∞ off it; derivative scale 1/|z|: the second derivative ~ 1/|z|^2 has E = ∞ in 2-d (§4). Selection walls arise when a second readout ranks two coordinates (as O5a CE-A, P(agree) = 2/3).
- **Quenched CLT inside the toy:** if the model also carries a width-sum S_n = n^-1 sum_j phi(x_j-dependent smooth function of (R_{1j}, R_{2j}, z'))-type moment of rows, then given xi = z the conditional
  program is a T4a program with constants z' (a deterministic function of z): sqrt(n)(S_n - S(z')) => N(0, Sigma(z)) by Thm A; the unconditional S_n has the xi-mixture limit S(z') (random, O(1) spread) with n^-1/2 fluctuation inside.
  (Fully explicit variance not computed: depends on phi.)

## 6. Engine exponent reads
- Exponent of every coefficient (orders in n) is a graph property of the conditional program and is the same for every xi in a cell as long as the *random coefficient is nonzero*: e.g. the engine's `(post-step scale) = Theta(1)`
  is attained a.s. (P(s' = 0) = 0 in the toy; s' = 0 at phi = pi/4, |z| = 1 only: probability 0).
- Reads of the form "upper bound valid, attained iff coefficient nonzero" become: attained with probability 1 - P(zero set), and the zero set is an environment event (data probability, spec §0), never CLT-read.
- Where the engine's current `TRAINED_CLT` read says "CLT size n^-1/2 relative to a deterministic limit": **fails** for quantities whose limit Theta(xi) is nondegenerate in xi (spread O(1)); holds *conditionally* (T3(b)).
  Size reads: max over xi-cells (essential sup over cells of positive probability); exponents unchanged iff cell-independent (true for the engine's route/rms_norm rules, whose cell dependence enters only through counts and positive scalars).
- Scale invariance: for rms_norm over fixed dim the limit does not depend on the gauge of the pre-norm readout (z -> c z leaves q unchanged): the environment is gauge-free, so mu-P vs SP readout scaling gives the same law of xi-effects there.

## 7. Engine premises
- **RANDOM_LIMIT_ENVIRONMENT (proposed Stated):** "the TP limit of this derivation is a random environment: finitely many CLT-scale readout answers and H_sym gradients are exactly Gaussian, act at O(1) through selections / scale-invariant norms /
  nonlinear updates; limits and all coefficient *values* are random kernels of xi; exponents are read quenched and attained almost surely off the walls." Checked from the graph: (i) readout with fixed fan-out (kind "fn"/"nf", non-growing out dim)
  feeds a selection, a scale-invariant op over a non-growing axis (rms_norm over a fixed dim, Gram normalisation) or a trained update whose argument is a CLT-scale zero-limit sum; (ii) each such scalar class (a) or (b); else
  refuse ((Ob1)). Supports: T3(a),(b).
- **TRAINED_CLT:** licensed in its quenched form (T3(b),(d)) when (E1)-(E6) hold; the unconditional deterministic-centred form is retracted for these arms (consistent with O5a T2, ADV A3(a)).
- Narrows: `BOUNDARY_AVOIDANCE`, `TWO_SCALE_SELECTION` (init instance proved in O5a, trained steps now T3 conditional on (E2),(E4)); `RANDOM_BACKWARD_INDEPENDENCE` unaffected at exponent level; `TRAINED_RANDOM_BACKWARD_INDEPENDENCE`: per xi-cell as T4a Lemma R+ (needs (E5)).
- Not discharged: (E5) branch-uniform (RS); damped sources (O4).

## 8. Lean-formalisable statements
1. `gaussian_orthogonal_split`: r ~ N(0, I_n), u unit: <r,u> and Pi_u^perp r are independent, <r,u> ~ N(0,1) (Mathlib `gaussianReal`, `IndepFun`, rotation invariance).
2. `fresh_answer_law`: iterated conditioning: for adaptive unit vectors hat u_k (F_{k-1}-measurable, orthonormal), (<r, hat u_k>)_k iid N(0,1) and independent of the sigma-field of R' (L1 core; induction on k with the previous item).
3. `rmsnorm_scale_invariant`: for c > 0 and eps_norm = 0, rmsnorm (c • z) = rmsnorm z; `rmsnorm_angle_uniform_m2`: z ~ N(0, I_2) => the angle is U[0,2π) and independent of |z|.
4. `tangent_gradient_step`: for s = a·sqrt(m) z/|z|, ∇_z s ⟂ z and, with a step z' = z - η∇L, tan(φ'-φ) = η |∇L|/|z| (the algebra used for the toy numbers; explicit rational/arctan checks at η = 1, φ = π/4).
5. `wall_null`: a nonzero real-analytic (or piecewise analytic with nonzero pieces) f on R^J has Lebesgue-null zero set; hence P(xi in W) = 0 under N(0, I).
6. `gaussian_conditioning_formula`: for jointly Gaussian (η,Z), Z | η ~ N(Cov(Z,η)Var(η)^-1 η, Var(Z) - Cov Var^-1 Cov) (T3').
7. `readout_use_predicate` (Core-style): Bool over {outDimGrows, inDimGrows, usedInSelectionOrScaleInvariantOrUpdate, classAorB} -> stated/refuse; soundness: true => the conditional program has finitely many external Gaussian constants.
The CLT (Thm A, Cor 3.4) is not formalised; T3 stays conditional on it.

## 9. Open problems (crisp)
- **RE-1 (Ob1).** Joint limit of O(1)-acting *nonlinear* CLT-scale sums with the program (e.g. a selection fed by sqrt(n)(ms - c)).
- **RE-2 (Ob2/Ob4).** A rate (Berry-Esseen / moment) near walls: quantify P(wall within n^-1/2) and the 1/|z|^q blow-up; decide whether unconditional vector rms keeps n^-1/2 or degrades (a log or n^-1/4 as in the O7 flip layer).
- **RE-3 (Ob3).** Branch-uniform (RS): nonsingularity of retained Grams across all xi-cells at steps k >= 2 (selected-token Grams move by cell-dependent amounts).
- **RE-4.** (D1)-(D2) of T3' proved in a case where an O(1)-acting scalar is not exactly independent (the only case where T3' is not a restatement of T3).
- **RE-5.** Muon/sign at the router (rows act through sign of D): a wall of probability 0 in xi but a row-level kink; T4a §5 obstruction.
