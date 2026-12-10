# RE_b: random-environment trained CLT at steps k >= 1 (V4.1, K3)

Inputs: `ADV.md` MUST-FIX 1, 3, 2 (read in full for those items); my `O5b.md` (Thm 2, Lemma G, Lemma E); T4a §1 (Lemma R+), §3.1 Thm A, Cor 3.4 (centring at c_n), §3.3 Step 0; referee `P452_referee_T4.md`
(Lemma R+ CONFIRMED, GAP: Lean `resampleGen_law` covers answer-driven inputs only). Not read: RE_a.md. Nothing executed. Labels PROVED / CONDITIONAL / OPEN as before.

## 0. Verdicts

| # | Claim | Status |
|---|---|---|
| R1 | Exact environment lemma: the standardised answers of fixed-fan-out queries are iid N(0,I) at every n, independent of everything revealed before, and of the other initial rows (Lemma E1) | PROVED |
| R2 | Gibbs conditioning on the answers is an O(n^{-1/2}) row tilt that is *inside* T4a's class: it is a constant c_n -> 0 (Cor 3.4), so its centring shift is the derivative of the TP limit in c, a **linear function of the environment** (Lemma T, Cor 2) | PROVED (Lemma T); shift formula CONDITIONAL on H-U |
| R3 | Theorem RE: (xi_n, sqrt n (Theta_n - Theta^(xi_n))) => (xi, N^xi), xi ~ N(0,I) exact, N^xi | xi ~ N(mu(xi), Sigma(xi)); extends O5b Thm 2 from init to every trained step k >= 1, including the e1 = 0 router move, the normalised readouts and top-k walls | CONDITIONAL on H-U (uniformity in the environment constant) |
| R4 | Rate: scalars O_P(n^{-1/2}) around the **random** centre Theta^(xi_n) (constant C(xi) tight, not in L^q: P(r < t) ~ t^2 heavy tail, hand-checked); vector rms n^{-1/2} per environment under T4b Thm B; unconditional relative spread of any xi-dependent read is Theta(1) | CONDITIONAL on H-U; tail claim PROVED |
| R5 | Selection after a trained move: pattern = pi(xi) a.s. deterministic given xi; marginal misselection probability p0 c / sqrt n (not n^{-q/2}) when the margin g(xi) has density p0 at 0 | CONDITIONAL on H-U (conditional bound with explicit margin dependence) |
| R6 | Engine exponent reads survive as exponents of the *environment program* iff P(Theta^(xi) = 0) = 0; the engine's *value* reading (a deterministic TP limit) does not exist; candidate stated premise `RANDOM_LIMIT_ENVIRONMENT` (§6) | CONDITIONAL |
| R7 | Exact obstruction: H-U (T4a's constants uniform over the environment, with (A1), (RS) holding on a full-measure open set of xi and constants allowed to blow up like r^{-p} at the singular set) is not derived line by line; plus RMSNorm eps regime (n* = n0/(3 eps_norm): for n >> n* the readouts are zero-limit smooth, not random-direction, a different theorem) | OPEN |

## 1. The environment (what is random in the limit)

Fixed-fan-out queries: a matrix with m fixed rows (or columns) and growing other side, used forward (readout R: d -> m, `wkv`, `wkv_a`, `wq` of the indexer, router) or transposed (W_o^T g: fixed fan-in into growing d; back-prop of a
fixed-fan-in matrix). Each is a finite set of *answers* a_j = n^{-1/2} Σ_i w_i x_{j,i} in R^m of a revealed program vector x_j against the matrix's rows w_i in R^m (initial vectors, iid N(0,I_m): rows of the program, (C1) non-growing).
Answers are CLT-scale: a Moment times sqrt n, zero TP limit, exact Gaussian. Downstream they enter through maps that are O(1) in a: RMSNorm over the fixed m (0-homogeneous in a: direction), Q_eps~ of a CLT-scale gradient
(eps = CLT scale, `EPS_DAMPED_ONSET`: ADV 3, Q_eps(sqrt n g) = Theta(1) smooth), top-k of CLT-scale logits (O5b).

**Hypothesis H0 (channel).** Every quantity with an O(1) random limit is a map U of the finite vector of answers of the queries issued so far (up to step K), the maps U are O(1) functions: 0-homogeneous (norm), smooth (Q_eps~, sigmoid of
sqrt n times a Moment), or finite-alphabet patterns of a smooth analytic argument (top-k, relu sign, sign). Fixed K, fixed batch, AdamW at the rescaled fixed eps~ of each source; eps_norm = 0 or n << n* (§7).

## 2. Lemma E1 (exact environment; PROVED)

Let q queries be issued in program order against one fixed-fan-out matrix with rows w in R^{n x m} (iid N(0,I_m), independent of the rest of the program at the time of the first use). Let x = (x_1..x_q) be the revealed vectors, each measurable
in the past 𝔉_{j-1} (earlier answers and other initial vectors), and A_j = n^{-1/2} x_j^T w in R^m. Then given 𝔉_{j-1}: A_j = D_j + S_j^{1/2} xi_j with D_j = (earlier answers) x (Gram)^{-1} (cross moment): 𝔉_{j-1}-measurable ("determined part", the Yc + Ud of Lemma R),
S_j = Schur complement of the Gram (x_j against x_{<j}) divided by n, and **xi_j ~ N(0,I_m) exactly, independent of 𝔉_{j-1}**, at every n.
*Proof.* Gaussian conditioning: w | (x^T w, x) is x(x^Tx)^{-1}(x^Tw) + P_x^⊥ w' with w' a fresh Gaussian independent of x; the new coordinate of the j-th answer is the component of x_j orthogonal to x_{<j}, a fresh Gaussian vector of covariance S_j. Induction on j (Lemma R for a fixed-fan-out
matrix; the invariant needs only that queries are 𝔉-measurable: referee §1, Lemma R+). ∎ Consequence: (xi_1..xi_J), J finite, are iid N(0,I) and independent of all other initial rows; S_j -> S_j^ deterministic ((RS): s^2 > 0 on the limit Gram).
*Engine computation:* the same ordered-queries recursion as `tp/gaussian.py` (Z-hat by conditioning); *premise supported:* `RANDOM_BACKWARD_INDEPENDENCE` / `TRAINED_...` for fixed-fan-out uses (the Z-dot-like determined part is explicit).

## 3. Lemma T (tilt: conditioning the rows on the answers; PROVED)

Given 𝔉 and the answers A (m x q), the rows are exactly
  w_i = w'_i + x_i^T G_n^{-1} ( n^{-1/2} A − P_n[x w'^T] ),  G_n = P_n[x x^T],
with w' iid N(0,I_m) fresh, independent of 𝔉 and A. *Proof:* w = w' + x (x^Tx)^{-1}(x^T(w_target − w')), x^T w_target = sqrt n A; rows. ∎
So the conditioned program is T4a's class: one more initial vector w' (iid rows), the scalar P_n[x w'^T] (a Moment, -> 0, CLT-scale, smooth map S(theta) = G^{-1}theta), and the constant **c_n := n^{-1/2} A** (n-dependent, -> 0 at rate n^{-1/2}).
T4a Cor 3.4 (constants c_n -> c, (A1) jointly in (x, theta, c)): the CLT holds centred at Theta^(c_n). Here c = 0, so the **centring shift is mu = ∂_c Theta^ · (A)**: the tilt costs one n^{-1/2} shift, linear in the environment, and the −P_n[x w'^T]
part is an ordinary IF term (this agrees with T4a §3.2 and Gaussian regression of N on the answer: mu(xi) = Cov(IF_Theta, w x) Var(w x)^{-1} A, a consistency check, not a second proof).
The tilt does not change the LLN: Theta^ is the TP limit of the frozen environment program.

## 4. The environment program and Theorem RE

For a value xi of the environment define 𝒜^xi: replace every random-limit map by its value at xi (norm output = sqrt m xi/|xi|, router step = Q_eps~ at the CLT gradient xi' , patterns = pi(xi)), keep the rest. 𝒜^xi is an ordinary program with n-independent constants; its TP limit Theta^(xi)
is computed by the engine's `tp` on the frozen graph (Monte Carlo over xi).

**Hypotheses.**
- **H-U (uniformity).** There is an open set 𝒢 ⊂ ℝ^{mJ} of full N(0,I) measure such that for every xi in 𝒢 the program 𝒜^xi satisfies T4a Thm A (A1 PC^{1,1} given the frozen patterns, A2 (RS) on its limit Grams, Gaussian init, fixed K), and the constants of Thm A's proof
  (kernel C^{1,1} norms, moment norms of the rows, lambda_min of the (RS) Grams, s^2) are locally bounded on 𝒢 and bounded by C(xi) with C a.s. finite (they may blow up near ∂𝒢, e.g. like r^{-p} at |xi| = 0 for a norm). Also the dependence of Theta^, IF, mu, Sigma on xi is continuous on 𝒢. **Status: not derived** (T4a's proof is constant-explicit; the uniformity is by inspection of its Steps 0-3 and Lemma V.1/V.2, and I have not re-derived it).
- **H-W (walls).** The walls of the pattern maps (top-k ties, relu / sign zeros, norm zero) are zero sets of non-identically-zero real-analytic functions of xi on 𝒢's closure, hence N(0,I)-null; in particular the contrast Z^_{e}(xi) − Z^_{e'}(xi) of a trained router move is a nonconstant analytic function (CHECK per derivation: constancy would be a codimension-one resonance, cf. O5b CE3).
- **H-E.** the coupling event of T4a Lemma R+ has P(E_n^c) -> 0 uniformly on compacts of 𝒢.

**Theorem RE (CONDITIONAL on H0, H-U, H-W, H-E).** Let Theta_n be any finite set of the program's scalars at any step k <= K and xi_n the standardised environment (exact N(0,I) by Lemma E1). Then
(a) (xi_n, sqrt n (Theta_n − Theta^(xi_n))) => (xi, N^xi) with xi ~ N(0,I) and, given xi, N^xi ~ N(mu(xi), Sigma(xi)), Sigma(xi) = Var IF of 𝒜^xi (T4a §3.2), mu(xi) = ∂_c Theta^(xi)·A(xi) (Lemma T);
(b) Theta_n converges in law to the mixture Theta^(xi), xi ~ N(0,I), a continuous (not discrete) mixture unless the read is xi-invariant (O5b Lemma E);
(c) at init this is O5b Thm 2 with the pattern law p_pi = P(pi(xi) = pi); at k >= 1 the router logits z_k = Z^_k(xi) + n^{-1/2}(...) with Z^_k a continuous random function of xi, so by H-W the margin is positive a.s., the pattern is pi(xi), and the sub-claims of O5b Thm 1 hold **conditionally on xi**.
*Proof.* Lemma E1 makes xi independent of the other initial rows; by Lemma T, given xi the program is 𝒜^{xi} with the extra constants c_n = O(n^{-1/2}) and fresh w'. Apply T4a Thm A (ii) with Cor 3.4 to 𝒜^{xi} for each fixed xi in 𝒢 (the finitely many
patterns are frozen by H-W via O5b Lemma C), giving the conditional limit; H-U lets the conditional characteristic functions converge uniformly on compacts of 𝒢 and be dominated through C(xi) tight; integrate over xi (dominated convergence). The joint statement (a) follows since
xi_n has its exact law. ∎ (The T4a step "scalars of the program given xi" requires the answer-driven inputs to be measurable in the past, which E1 provides; this is the only place the referee's `resampleGen_law` gap (answer-driven inputs only) matters, and it is not a gap here because every environment-dependent
object is a function of answers.)

**Corollary 2 (rate).** For scalars: Theta_n − Theta^(xi_n) = O_P(n^{-1/2}) (constant C(xi) a.s. finite, hence tight). Vectors (rms): O_P(n^{-1/2}) per environment under T4b Thm B's premise for 𝒜^xi (weighted-L^2 premise); the scalar-level selections and norms add no n^{-1/4} (O5b Prop 4: the kink is applied once to a
CLT-scale scalar). **No L^q rate unconditionally:** the environment constant is heavy-tailed. Hand-check (m = 2): r = |a| has density r e^{-r^2/2}, so P(r < t) = t^2/2 and E r^{-p} = ∫ r^{1-p} e^{-r^2/2} dr < inf iff p < 2; a step Delta a = O(1/r) (§5) has infinite second moment, and a constant ∝ r^{-p} with p >= 2
is not square-integrable. (The bounded normalised outputs have bounded Theta^, but their sqrt n error constants are not.)

**Corollary 3 (selection flips; O6 Lemma S shape).** If the margin g(xi) of a top-k at a trained step has density <= p0 near 0 and, uniformly on compacts of 𝒢, P(mis | xi) <= min(1, C (n^{-1/2}/g(xi))^q) (O5b Thm 1 (d) with explicit margin dependence, Markov on T4a (V1)), then
P(Pi_n ≠ pi(xi_n)) <= p0 n^{-1/2} ∫ min(1, y^{-q}) dy = p0 n^{-1/2} q/(q−1): rate n^{-1/2}, not n^{-q/2}. Hand-check of the integral: ∫_0^1 dy + ∫_1^∞ y^{-q} dy = 1 + 1/(q−1) = q/(q−1). CONDITIONAL (the displayed conditional bound).

## 5. Hand-checked toy (one readout + RMSNorm + one SGD step)

m = 2, x in R^n with |x|^2 = n, R in R^{2 x n} iid N(0,1/n). Answer a = R x ~ N(0, I_2) **exactly** (variance |x|^2/n = 1): xi = a. Output y = sqrt 2 a/|a| (RMSNorm, eps_norm = 0, ms(y) = 1), loss ell = −<v,y>, v = (1,0).
Gradient: g_a = −sqrt 2 (I − â â^T) v/|a|. One SGD step R <- R − (eta/n) g_a x^T gives Delta a = −eta g_a (|x|^2/n) = eta sqrt 2 (I − â â^T) v/|a|. Write a = r(cos t, sin t): (I − â â^T)v = sin t (sin t, −cos t), so Delta a = −(eta sqrt 2 sin t / r) e_t (e_t the unit tangent):
|a + Delta a|^2 = r^2 + |Delta a|^2, the direction rotates by delta with tan delta = eta sqrt 2 sin t / r^2, new angle t' = t − delta, y_1' = sqrt 2 cos t'.
eta = 1.
- a = (1,1): r^2 = 2, t = π/4, tan delta = 1.41421·0.70711/2 = 0.5, tan t' = (1 − 0.5)/(1 + 0.5) = 1/3, cos t' = 3/sqrt10 = 0.94868; y_1' = sqrt 2·0.94868 = 1.34164, y_1 = 1.00000: gain in −ell = **0.34164**.
- a = (0.5, 1): r^2 = 1.25, tan t = 2, sin t = 0.89443, tan delta = 1.41421·0.89443/1.25 = 1.01193, tan t' = (2 − 1.01193)/(1 + 2·1.01193) = 0.98807/3.02386 = 0.32675, cos t' = 1/sqrt(1 + 0.10676) = 0.95055; y_1' = 1.34427, y_1 = sqrt 2·0.44721 = 0.63246: gain **0.71181**.
- a = (2, 0): sin t = 0, Delta a = 0, gain 0.
Same program, same widths, three environment values, three different Theta^ (0.342, 0.712, 0): the limit of the loss change after one step is a random variable with a continuous law, relative spread Theta(1) for every n; there is no deterministic TP limit and a single "n^{-1/2} relative size" statement is false marginally.
Within an environment: let |x|^2/n = 1 + n^{-1/2} s (s ~ the CLT fluctuation of the Moment P_n[x^2]). Then Delta a scales by (1 + n^{-1/2} s) and a = N(0,(1 + n^{-1/2}s)I) has the same direction law (norm kills the scale) so y_1 is unaffected; the step gain changes by n^{-1/2} s ∂_c(gain) with ∂ taken through Delta a ∝ (|x|^2/n): **relative size n^{-1/2} per environment**, e.g. at a = (1,1), d(tan delta)/d(scale) = tan delta = 0.5, gain'(scale) = −d/dt' [sqrt 2 cos t'] · (−d t'/d tan delta)(0.5): dt'/d(tan delta) = −1/(1 + tan^2 delta) = −0.8, d y_1'/dt' = −sqrt 2 sin t' = −1.41421·0.31623 = −0.44721, so d gain/d scale = (−0.44721)(−0.8)(0.5)... sign: t' = t − delta, dt'/dscale = −0.8·0.5 = −0.4, so dy_1'/dscale = (−0.44721)(−0.4) = +0.17889: the gain 0.34164 moves by 0.17889 n^{-1/2} s, relative 0.52 n^{-1/2}|s| (hand check of the Cor 3.4 shift mechanism with c = |x|^2/n − 1).
The same toy with Adam at eps = CLT scale: Delta a becomes Theta(1)·(a/(|a| + eps~)) direction-dependent: smooth in xi, same structure (ADV 3's sign formula is the eps~ -> 0 limit). One step is all the toy checks; later steps are the content of Thm RE.

## 6. Do the engine's exponent reads survive? Premise

- **Exponents of scale (per tensor):** the engine's orders are read from structure. In the environment program they are those of 𝒜^xi for a.e. xi. They survive iff P(Theta^(xi) = 0) = 0 for each read the engine calls attained; if Theta^(xi) = 0 on a set of positive measure (a ξ-symmetric read, a xi-dependent attainment: the toy's a = (2,0) is a single point, null) the exponent drops there. Decidable only per derivation: CONDITIONAL.
- **Values:** the engine's coefficient is the TP limit of a deterministic program; here it is a function of xi. The `tp` Monte Carlo particles sample xi (as in O5b): one `tp` run returns one xi; conformance must be per xi or averaged.
- **Relative size:** n^{-1/2} only conditionally on xi; marginally Theta(1) (toy, R4).
- **Candidate stated premise `RANDOM_LIMIT_ENVIRONMENT`.** "The quantity's limit is a function Theta^(xi) of an environment xi = (the exact Gaussian answers of the fixed-fan-out queries issued up to its step); its size is Theta(1) (unconditionally), n^{-1/2} around Theta^(xi_n) (conditionally); its centre has the law of Theta^(xi)." State it instead of `TRAINED_CLT` for every V4.1/K3 quantity downstream of a normalised fixed-fan-out readout, the router, or the indexer; `TRAINED_CLT` (a deterministic centre) is licensed only for the dense Llama arm and for reads certified xi-invariant (O5b Lemma E; or a read after a norm-removing 0-homogeneous cancellation).
- Narrows: ADV MUST-FIX 1, 2, 3 (every V4.1/K3 trained-step claim is conditional on xi; conditional version now stated); O5b O5-1 ("random-limit coefficients") reduced to H-U + H-W; `TRAINED_RANDOM_BACKWARD_INDEPENDENCE` (exponent part) per environment.

## 7. Exact obstruction and regime

- **H-U** is the single missing proof: T4a Thm A with constants uniform over compacts of the constant space and polynomial blow-up near a null singular set. A proof would redo T4a Steps 0-3 tracking the dependence on c; I believe it holds (all bounds are continuous in the kernels' C^{1,1} norms and in the (RS) Gram margins) but have not checked each estimate.
- **Singular set.** The environment maps blow up at |xi| = 0 (norm), at sign zeros and at top-k walls; the conditional constants blow up there with probability ~ t^{m} (m = dim of the answer): finite moments of the constant only up to order < m, for m = 2 not even L^2 (Cor 2).
- **eps_norm.** `rms_norm(a n^{-1/2}) = x/sqrt(ms(x) + eps_norm)` is scale-free only while ms(x) ~ n^{-1}|a|^2/m >> eps_norm, i.e. n << n* = m n0/(...eps_norm) (ADV A3b: n* = n0/(3 eps_norm)); beyond it the readouts are smooth zero-limit linear maps and the theorem is the O4 class (damped sources), not this one. The release widths are on the pre-asymptotic side of n >> Q (ADV 6) and, for the norm, on the random-direction side; the theory content is exponent structure.
- **Nested environments.** A trained move that is a nonlinear function of a *later* CLT quantity (e.g. Q_eps~(sqrt n g_2) at step 2, g_2 depending on xi_1) adds another fresh xi_2 by Lemma E1; Theorem RE covers any finite K at fixed K. Unbounded K, growing J or Q are not covered.

## 8. Lean-formalisable statements

- **E1 (Lemma E1).** For `w : Fin n -> Fin m -> ℝ` iid standard Gaussian (`Measure.pi`), `x : Fin q -> Fin n -> ℝ` linearly independent, A = n^{-1/2} x^T w: the law of w given A is Gaussian with mean x(x^T x)^{-1} sqrt n A and covariance P_x^⊥ ⊗ I_m (Mathlib `gaussianReal` / conditional of a Gaussian on a linear map). Sequential form with 𝔉-measurable x_j: `GenX.resampleGen_law`'s answer-driven case, already stated by the project.
- **T (Lemma T).** the row identity w_i = w'_i + x_i^T G^{-1}(n^{-1/2}A − P_n[x w'^T]) from w = w' + x(x^T x)^{-1} x^T(w_target − w'): purely algebraic (Lean over a field, no probability).
- **H (heavy tail).** for r = |a|, a ~ N(0,I_2): P(r < t) = 1 − e^{-t^2/2} <= t^2/2 and E r^{-p} < inf iff p < 2: `integral_gaussian`-type computation; with the toy numbers in §5 as `norm_num` checks.
- **S (Cor 3 integral).** ∫_0^∞ min(1, y^{-q}) dy = q/(q−1) for q > 1.
- **K (O5b Lemma K / C)** unchanged, used for frozen patterns.
T4a Theorem A, Cor 3.4 and H-U are not formalised; E1, T, H, S are the clean first pieces and need none of them.

## 9. Open problems

- **RE-1 (H-U).** Uniform-in-constants T4a with a polynomial blow-up near a null singular set (norm zero, sign zero, walls).
- **RE-2.** Joint (not conditional) expansion at nested walls: patterns that are functions of two environments, where H-W must hold for the composite analytic function (a resonance can make it constant: O5b CE3 type).
- **RE-3.** Rate of the pattern / flip law under the marginal density p0: Cor 3 only gives the order n^{-1/2} under a conditional bound that is itself unproved.
- **RE-4.** eps_norm and n* crossover as a joint scale: a uniform statement across n << n* and n >> n*.
- **RE-5.** Growing J (queries per step with batch × positions growing) and n >> Q: the environment dimension grows with the batch; the fresh-batch lift of this theorem (O6).
