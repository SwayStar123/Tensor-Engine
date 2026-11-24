# tok: `tok.weight` (the embedding) on dense Llama and the GDN / KDA hybrids at B = 1, P = 32, V = 64

Piece `tok` of HARD_kappa_certificate. Checkout `36fae2e` (master). Checks (one thread; they check derivations and
never supply a certificate constant): `/home/user/Tensor-Engine/results/pro_answers/HARD_kappa_certificate.d/tok/`
(`exact_zero.py`, `wishart.py`, `tangent.py` and their `.log` files). The unmerged kernel code was read with
`git show FETCH_HEAD:tensor_engine/tp/{kernel,law,limits}.py` (`cl-kappa-exact-a2`, de64905), not checked out.
Labels: **proved**; **proved (code reading)** (what the engine computes, read from the source); **run** (observed on
the shipped path); **numerical** (Monte Carlo or quadrature illustrating a derivation); **heuristic**.
Cited from the other pieces: `map.md` (items 3, 4, 6, flags F1-F8), `forward_dense.md` (Theorems R, L, Z, C,
Lemma G, Lemma S), `forward_hybrid.md` (R6-R8, R11).

## Results

| # | statement | label |
|---|---|---|
| T1 | **Exact zero.** With `tok.weight` stepped alone and no decay on the line, if the held-out row shares no token id with the step row then the held-out logits do not depend on c: a = b = 0 at every width, on dense, GDN and KDA. The event of a shared id has P_c = 0.020151 (K = 50304, P = 32). So E[X](w) = P_c E[X(w) given the event] exactly at every w, for X = a, b. | proved (network); engine: code reading + run to round-off |
| T2 | On the shipped path the zero is a round-off (held-out r^0 logits 1e-13 at c = 1, 3e-10 at c = 1e-3), and **the pilot divides by it**: 6 of 6 id-disjoint seeds end in `no admissible step: at c = 2e+22`. The pilot is replica 0 at V/2 and fixes h for every replica, so at B = 1 master refuses `tok.weight` with probability 0.98, with a message about smooth regions. | run (dense, virtual 2, vocabulary 8192) |
| T3 | The replica law is (1 - P_c) delta_0 + P_c L: kurtosis about 1/P_c = 48 (P410's premise allowed 9). P(no on-event replica) = 0.78 at R = 12, 0.33 at R = 55, 0.068 at R = 132; below 0.0054 needs R >= 257. A plain mean needs about 1/P_c = 50 times the replicas of a mean over id pairs drawn conditionally on the event; the engine's second control variate is the coincidence count itself. | proved (closed form) |
| T4 | **The estimands are first-order.** a and b (h -> 0) depend on the line only through fdot = d(held-out logits)/dc at c = 0, a forward tangent (JVP) of the network along -psi(G) placed on the coincident held positions; b_perp = 0 and r0^T fddot is dropped by `KAPPA_LIMIT_READOUT`. A JVP removes the stencil, the pilot, Richardson, the R3 reach refusal and every replay at c != 0. | proved |
| T5 | **Readout integrated exactly.** Given the trunk, the step field G and the held field d are exactly jointly Gaussian (linear in the readout rows), so E[fdot given trunk] = -sum_i C_i E[psi_eps'(G_i)] with C_i, V_i diagonal entries of Jacobian Grams, = -sqrt(2/pi) sum_i C_i / sqrt(V_i) at eps -> 0. Exact at every width. | proved |
| T6 | `a` is one linear functional of fdot: it needs the init forward and **one backward** on the joint batch (held rows seeded with pi - 1/K), no tangent, no matrix re-applied to a new input, no Z-dot regression with a nonzero right-hand side on dense / GDN. `b` needs fdot per class: one tangent pass (each matrix re-applied once, to at most 32 columns). | proved; engine consequences by code reading |
| T7 | The line c -> logits is real-analytic near 0 at every finite width, but its radius is a random variable with infimum 0 (min over heads of a ratio of 64-channel norms; for the hybrids' output norm of order sqrt(64 eps) / abs(o'), observed 2.5e-5). No uniform stencil bound exists; the JVP needs only differentiability at c = 0, which holds for every draw. | proved (structure), run (radii) |
| T8 | Conditioning: exact two-sided law (Lemma 2.1). In the engine all regressions with a nonzero right-hand side are on the 256w / 704w sides with p <= 96 (JVP) or <= 448 (stencil): p/n <= 1.2% / 5.5% at w = 32. The Z-dot regression Gram is exactly sqrt(R) Wishart_q(n - p_c) sqrt(R) / n given R (engine law), so E of its inverse carries n / (n - p_c - q - 1). | proved |
| T9 | Gate side (4w particles): fills 0.25 (32 transposed seeds) and 0.5 (64 forward leaves) at w = 32. On dense / GDN the 64-leaf regression's right-hand side is zeroed by parity, so the p/n = 0.5 inverse-Gram factor is **a refusal count, not a factor of the estimand**. On KDA the same basis holds 3 series orders x 64 = 192 leaves > 128: **KDA `tok.weight` is SATURATED at w = 32 by count; it needs V/2 >= 49.** | code reading + map's runs; KDA at w = 32 not executed |
| T10 | Toy inverse-Wishart factor F(w) = n/(n - p - 1), n = m w: exact rule error ((p+1)/(m V))^3 (1 + 3.5 x + 8.75 x^2 + ..); any valid M >= a^3 / (1 - 2a/V), a = (p+1)/m. Gate, p = 64: rule error 5.11% (budget 4.33%), M >= 8718 (allowance 2270); needs V >= 68 (exact rule) or V >= 92 (M route). Its square: 28%. p = 32: 0.35%, M >= 757. KDA p = 192: pole at w = 48.25 inside the rungs. Stream-side toys: <= 2.3e-5. | proved for the toy; heuristic as a model |
| T11 | Adam's psi acts on one particle's own backward-field entry, exactly Gaussian given the trunk with V_i > 0: the kink is integrated in closed form (T5), E[fdot given trunk] is analytic in (C_i, V_i), and a population average entering psi's argument additively gives integer powers of 1/n. P411's w^-3/2 example does not arise. | proved (T5); expansion in n: heuristic, numerical illustration |
| T12 | Checks on the materialised dense module (widths 256, 512, 1024; 1500, 500, 160 inits on the event): sum_i d_i sign(G_i) against sqrt(2/pi) (d.G)/rms(G): ratios of means 1.0010 +- 0.0024, 0.9950 +- 0.0031, 1.0045 +- 0.0036; JVP against the backward pairing 1e-14. On-event a = 8.1e-3, 7.7e-3, 9.3e-3 (+- 7 to 15%; per-replica CV 2.6), K b = 1.885 +- 0.047, 1.812 +- 0.055, 1.781 +- 0.079 (CV 0.97): no width dependence visible; c_1 / centre about 0.1 per w for b, against 1.5 to 22 (conditional) for the forward-only roles. | numerical |
| T13 | Sol's route for `tok.weight`: forward chain (29 blocks) + backward chain (28 transposed Gaussians; adjoint Grams over KV groups, m = 1, in every attention layer) + (b only) tangent chain with Z-dot regressions. No rigorous M_X; the norm-based bound is at least the forward-only roles' (3 to 6 orders above the allowance), and on the hybrids the adjoint through the delta output RMSNorm adds a normalised sixth moment of about 4e7 at position 0. | heuristic |
| T14 | Strongest certifiable statement today: T1 (stratification, exact) + T5 (exact conditional identity) + T10 (toy). Recommended: stratify on the event; a by the one-backward pairing in closed form; b by JVP; a first-order (L_2) bias bound on the event would suffice if its constant is within 5.5 x centre at 2V (measured c_1 about 0.1 x centre); or limit-direct: a deterministic recursion for the forward kernel K and the Jacobian cross kernel Pi exists for the dense side (expectations over one KV-group block), giving a_inf and b_inf in closed form in (Pi^HS, Pi^SS). | proved (existence, formula); certificate constants: open |

## 0. Engine facts used

- Joint batch, step rows first, held rows seeded 0, all other groups frozen (`lr=None`), no weight decay on the
  line: `tensor_engine/tp/kappa.py:465-510`, `:747`; `_Line.forward` rebuilds each explicit parameter as
  `with_init(param_init, moves.scale(c))` (`kappa.py:398-400`, `tp/program.py:138-144`). (F1: PR #430's branch adds
  decoupled weight decay on the line; with it T1 is false, every embedding row shrinks.)
- Adam's first step on an explicit array: psi = m_hat / (sqrt(v_hat) + eps_c), 0 where the denominator is 0
  (`tp/updates.py:392-394`); for `tok.weight` eps is "held", coefficient 1e-12 (map 3c).
- Pilot: `_pilot` (`kappa.py:513-521`): s = MOVE / rms(change(1)), h = s MOVE / rms(change(s)); the refusal
  `_NO_MOVE` fires only at rms exactly 0 (`:518`: `rms <= ZERO_TOL * rms`). Replica 0 at V/2 sets h for all
  (`kappa.py:750-756`).
- Gaussian products: `tp/gaussian.py:281-315` (`_apply_unit`: whiten against the same-side basis, residual Schur
  complement, fresh noise times `sqrt_psd` with eigenvalues below `PINV_RTOL` = 1e-9 relative zeroed, verbatim replay
  only when the whole array equals an earlier one), `:317-349` (`_zdot`: in-sample least squares of x on the
  regression basis; odd moments zeroed, `:324-326`), `:351-380` (`_regression`: this side's controls, then the other
  family's leaves; the basis has `zero_odd=False`). SATURATED: `tp/program.py:257` (conditioning basis fills the
  side) and `:276` (the regression basis does, whether or not the regression's result is nonzero).
- Controls: `kappa.py:636-647`; the second is (step token histogram - law) . (held token histogram - law).
- a, b: `_Classes.gain`, `.curvature`, `._shifted` (`kappa.py:299-322`); halves `_masks` (`:363-371`); b_perp = 0 for
  `tok.weight` (map 3b).
- Within-sequence ops: causal attention (`experiments/models/llama.py:31-58`), the delta scan per batch element
  (`tensor_engine/torch_ops.py:33-58`), short conv per sequence (`primitives/shortconv.py:275-285`), every norm per
  token or per head (map item 5). No op reads a statistic across batch elements.

Notation. n = 256 w stream particles. S, H: the step and held-out rows (32 positions each). x0_t = tok[id_t].
z_t: the final norm's output. W in R^((D+1) x n): the reduced readout, columns i.i.d. N(0, Sigma_o),
Sigma_o = sigma^2 diag(1_D, K - D) (`_classes`). s_t: the step seeds. l = sum_{t in S} s_t^T W z_t.
g_t = dl/dx0_t, G_v = sum_{t in S: id_t = v} g_t, u_v = -psi(G_v) (lr coefficient 1).
J_{a,a'} = dz_a / dx0_{a'} (n x n; zero unless a' <= a in the same row). t = 1/w only where F_X(t) is meant.

## 1. Exact structure

### 1.1 The exact-zero theorem

**Theorem 1 (proved).** Let the model be any of dense / GDN / KDA at any width, `tok.weight` the only stepped group,
no decay on the line. If ids(H) and ids(S) are disjoint, then for every c the held-out logits at theta0 + c u equal
those at theta0. Hence fdot = 0, a = 0, b = 0, b_perp = 0 for that replica, at every w.

*Proof.* (i) u_v = -psi(G_v) and G_v = 0 for v not in ids(S) (the lookup's gradient is a scatter-add over the step
positions, and the held rows are seeded 0), psi(0) = 0 (`updates.py:394`), so only rows ids(S) of `tok.weight` move. (ii) The held-out logits are a function of the rows {tok[v] : v in ids(H)} and of the frozen
parameters only: every op of the three models acts within one batch element (section 0), so no value of the held
row reads a value of the step row. (iii) Disjointness gives the claim. ∎

*What the two rows do share* (and why it does not matter): the weights. In the engine the joint batch shares each
matrix's conditioning basis, and the RMS statistics are per token column. The held-out columns are inputs the
matrix has already been applied to, so their conditional law given the basis is a point mass at the recorded value
(zero residual): the joint batch re-derives them from the leaves instead of re-drawing them. `forward_hybrid` R6's
nonzero cross-sequence kernel is a common mode of the law (SiLU's mean), not a dependence on the other row's values.

**Engine replica (code reading + run).** At c != 0 the 64-column array differs from the recorded one, so
`repeat_controls` does not fire (`gaussian.py:293-297` compares whole arrays) and the held columns are rebuilt as
leaves x coefficients + noise x sqrt_psd(residual): their residual is zero in exact arithmetic and round-off in
float64; their Z-dot coefficients on the transposed leaves are zero for the same reason (a held column is itself a
control, so the least squares returns it). Run (`exact_zero_dense_v2_vocab8192.log`; dense, virtual 2, six seeds,
all id-disjoint): held-out r^0 logits rms 6e-14 .. 2e-13 at c = 1, 1.4e-12 .. 2.4e-12 at c = 1e-2,
2e-10 .. 1.7e-9 at c = +-1e-3, exactly 0 at c = 0. The round-off grows like c^-2 (the residual Gram of the moved
columns is O(c^2), and the eigen-decomposition's absolute error is divided by it).

**Corollary 1.1 (the pilot; run).** `_pilot` reads s = 1e-2 / rms(change at c = 1) = 1e-2 / 1e-13, then evaluates
the line at c of order 1e11 and beyond. All six seeds: `LimitRefusal: no admissible step: at c = 2.46e+22 its
change leaves the smooth region of blocks.0.attn_norm.weight@0 (reach 2.6e+22), rms_norm@0 (reach 1.79), ...`
(`_NO_MOVE` cannot fire: it requires rms exactly 0). Since the pilot is replica 0 at V/2 and P(event) = 0.0202,
master's `tok.weight` at the B = 1 probe ends in this refusal with probability 0.98; in the other 2% the pilot's h
is used by 98% of replicas whose rows are round-off / h. The map's dense `tok.weight` run (map item 4) had
vocabulary 512, where the rows share ids with probability 0.87; it does not show this.
Fix, in the engine's own terms: decide the event from the ids (exact), return the exact zero off it, and take the
pilot from an on-event replica; better, drop the stencil (Theorem 3).

**P_c (proved; `wishart.py`, exact rationals).** With d the number of distinct step ids,
P_c = 1 - E[(1 - d/K)^32] = 0.020151 (first order P^2 / K = 0.020356; E d = 31.990; P(a repeated id inside the step
row) = 0.0098; given the event, two or more coincident (held, step) position pairs have probability 0.0101).
For B sequences per batch the same formula with 32B positions gives 1 - exp(-1024 B^2 / K) to first order.

**Corollary 1.2 (stratification; proved).** For X in {a, b} and every w: E[X(w)] = P_c E[X(w) | event], and
X_inf = P_c E[X_inf | event]. P_c cancels in kappa = E[b]/E[a] and in the paired ratio B_g A_h / (A_g B_h) (the same
probe law on both models): **kappa of `tok.weight` at B = 1 is a ratio of on-event means.** All of the width bias of
this role lives on the event; off it there is no leak at any width (unlike `out.weight` / `norm.weight`, whose
off-event means are a pure O(1/n) leak, `forward_dense` F5).

**Corollary 1.3 (the estimator; proved).** A replica's row has the law (1 - P_c) delta_0 + P_c L.
- P(no on-event replica among R) = (1 - P_c)^R: 0.783 (R = 12), 0.326 (55), 0.068 (132), 0.0031 (284); below 5%
  from R = 148, below 0.0054 from R = 257.
- Kurtosis of the event indicator 47.7; of the row at least about 1/P_c - 3. P410's "at least 55 replicas forced by
  a rare-spike law" used the spike weight p = (1 - sqrt(2/3))/2 = 0.0918 that saturates a kurtosis-9 premise
  ((1 - p)^R < 0.0054 from R = 55). **This probe's own law is a spike law with p = 0.0202**: it violates that
  premise by a factor 5 in kurtosis, and the same computation gives R >= 257. P410's adversarial law is the actual
  law of `tok.weight` at B = 1, with a rarer spike.
- Relative standard error cv on a mean: plain replicas R >= (1 - P_c + cv_e^2) / (P_c cv^2), with cv_e the
  on-event per-replica coefficient of variation; replicas drawn conditionally on the event, R_e >= cv_e^2 / cv^2.
  At cv = 2%: 1.22e5 + 1.24e5 cv_e^2 against 2500 cv_e^2. With the numerical cv_e of section 6 (2.6 for a, 0.97 for
  K b, width 256): 9.6e5 plain against 1.7e4 conditional (a); 2.4e5 against 2.4e3 (b). (numerical inputs)
- The second control variate (`_controls`, `kappa.py:647`) is exactly (number of coincident (held, step) position
  pairs) / P^2 - 1/K: the leave-one-out regression on it is a noisy version of the stratification, and it is
  constant on the 78% of 12-replica samples that contain no event.
- Sampling conditionally on the event is exact: draw the step ids, then the held ids from their law conditioned on
  hitting the step set (rejection, or: number of hits ~ Binomial(32, d/K) conditioned positive, positions uniform,
  hit ids uniform on the step's distinct ids, the rest uniform off them). Weight P_c.

### 1.2 The estimand on the event

**Theorem 2 (first-order form; proved).** For every draw and every width,

    fdot_a := d/dc [W z_a(theta0 + c u)]_(c=0) = W sum_{a' <= a, a' in H, id_a' in ids(S)} J_{a,a'} u_(id_a')       (a in H),
    fdot_{a,c} = sum_{a'} <d^(c)_{a,a'}, u_(id_a')>,     d^(c)_{a,a'} := J_{a,a'}^T W_c^T  (W_c the class row),

and, with x_a = fdot_a on C minus fdot_{a,rest} / (K - D) (`_shifted`, beta = 0 since `out.weight` is frozen),

    a = mean_{a in H} sum_{c in C} (pi_c - 1/K) x_{a,c},
    b = (1/K) mean_{a in H} [ sum_c x^0_{a,c} x^1_{a,c} - (sum_c x^0_{a,c}) (sum_c x^1_{a,c}) / K ],     b_perp = 0,

x^h the same with the readout's fan-in restricted to the particles of parity h at weight 2. These are the h -> 0
limits of the engine's stencil values; a and b read nothing of the line beyond fdot.
*Proof.* `_replica` forms f = (L(+c) - L(-c)) / 2c and feeds `gain`, `curvature` (`kappa.py:560-562`); their
Richardson limit is the derivative. `_radial` is False for `tok.weight` (map 3b). The chain rule gives fdot; only
rows ids(S) move (Theorem 1), and held position a reads x0_{a'} for a' <= a in its own row. ∎

So the step moves e_v by -c psi(G_v) for the step's ids v; on the event this perturbs the held input column(s)
carrying v by O(c) per coordinate, along a sign pattern correlated with the step's backward field; a is the
first-order (tangent) change of the held-out loss, b the Gauss-Newton form of the same tangent,
fdot^T (I/K - 11^T/K^2) fdot with the square read across independent halves. Held positions before the first
coincident one have fdot_a = 0 exactly (causality): on a single coincidence at a uniform position, 16.5 of the 32
held rows contribute on average.

**Theorem 3 (the readout integrated exactly; proved).** Condition on the trunk (every parameter but the readout),
ids and targets. Then (g_t)_{t in S} and (d^(c)_{a,a'}) are jointly centred Gaussian vectors (linear images of W),
and for every coordinate i

    V_{v,i} := Var(G_{v,i}) = sum_{tau,tau' in S} (s_tau^T Sigma_o s_tau') [J_{tau,v}^T J_{tau',v}]_ii,     J_{tau,v} := sum_{t: id_t = v} J_{tau,t},
    C^(c)_{a,a',i} := Cov(d^(c)_{a,a',i}, G_{v,i}) = sum_{tau in S} (e_c^T Sigma_o s_tau) [J_{a,a'}^T J_{tau,v}]_ii      (v = id_a'),
    E_W[fdot_{a,c}] = - sum_{a'} sum_{i <= n} C^(c)_{a,a',i} E[psi_eps'(sqrt(V_{v,i}) Z)]
                    = - sqrt(2/pi) sum_{a'} sum_i C^(c)_{a,a',i} / sqrt(V_{v,i}) x (1 - theta_i),   0 <= theta_i <= (eps/s)(1 + ln(1 + s/eps)) sqrt(pi/2), s = sqrt(V_{v,i}).

*Proof.* The seeds are fixed given the targets (limit readout: r0 = 1/K - e_y, `KAPPA_LIMIT_READOUT`), the trunk is
independent of W, and g, d are linear in W. Stein's identity for the centred Gaussian pair (d_i, G_i):
E[d_i psi(G_i)] = Cov(d_i, G_i) E[psi'(G_i)]; psi_eps'(g) = eps / (abs(g) + eps)^2 integrates to 2, and against
N(0, s^2) gives sqrt(2/pi)/s times 1 - theta with the stated bound (`forward_dense` F7's computation). ∎

E[a | trunk] follows by linearity (a is linear in fdot). It is the exact analogue of `forward_dense` Prop. O: the
readout's randomness and Adam's kink are removed at every width; what remains is a function of the diagonal entries
of Jacobian Grams, i.e. of the forward and backward passes of the trunk. For b the two halves share u, so
E_W[x^0 x^1] is not the product of the means at finite n (it is in the limit).

**Corollary 3.1 (a from one backward; proved).** a = mean_a <lambda, x_a> is one linear functional of fdot:
with lambda_c = pi_c - 1/K on C and lambda_rest = -sum_{c in C} (pi_c - 1/K) / (K - D),

    a = (1/abs(H)) sum_{a' in H: id_a' in ids(S)} <d_a', u_(id_a')>,      d_a' := d/dx0_a' [ sum_{a in H} lambda^T W z_a ],

the backward field of the held row seeded with lambda at every position. So a needs the init forward and one
backward over the joint batch (step rows seeded s_t, held rows seeded lambda, the per-position fields read before the
lookup's scatter-add), and E_W[a | trunk] = -(sqrt(2/pi)/abs(H)) sum_{a'} sum_i Cov(d_{a',i}, G_{v,i}) / sqrt(V_{v,i}).
No matrix is applied to a new input; no forward product is conditioned on a transpose.

**Limit form (Theorem 4; proved given the Master Theorem for BP-like programs, `docs/papers/tp2.md`: NETSOR-T with
the "BP-like" condition, extension NETSOR-T+ for layernorm and attention; its hypotheses for this program are not
re-verified here, so: heuristic as a statement about the engine).** As w -> inf with ids and targets fixed, the
diagonal entries concentrate: [J_{a,a'}^T J_{tau,t}]_ii -> Pi(a,a'; tau,t) := lim (1/n) tr(J_{a,a'}^T J_{tau,t}), and

    fdot_{a,c} -> x-bar_{a,c} := -16 sqrt(2/pi) sum_{a'} [ sum_tau <e_c, s_tau>_D Pi^HS(a,a'; tau,v) ] / sqrt( sum_{tau,tau'} <s_tau, s_tau'>_D Pi^SS(tau,v; tau',v) ),

with <x, y>_D = x^T diag(1_D, K - D) y, 16 = n sigma, v = id_a' and Pi(.., v) summed over the step positions
carrying v. Then a_inf = mean_a sum_c (pi_c - 1/K) x_{a,c}, b_inf = (1/K) mean_a [sum_c x_{a,c}^2 - (sum_c x_{a,c})^2 / K],
x the `_shifted` x-bar. Pi^HS is not zero when K_HS is: the identity path of the residual stream contributes
[a = a'][tau = t] / (rms_a rms_tau) whatever the rows (the NTK's cross-sample kernel). The pooled form was checked on
the materialised module (section 6: ratios of means 1.0010 +- 0.0024 and 0.9950 +- 0.0031 at widths 256, 512).

### 1.3 Analyticity in c, and the JVP

**Proposition 5 (proved).** At finite width and for every draw, c -> logits(theta0 + c u) is real-analytic on a
neighbourhood of 0: it is a composition of SiLU, sigmoid (analytic in abs(Im) < pi), softmax (entire), RMS norms
with eps > 0 (analytic off the complex zeros of the mean square plus eps), linear maps, and for the hybrids the
polynomial delta scan, `normalize` (off its clamp, probability <= 1e-339 per row, `forward_hybrid` R9) and
`bounded_decay` (off its cap). Its radius R(omega) is the distance to the nearest of:
- block 0's stream norm on a moved column: the roots of abs(e)^2/n + 2c (e.u)/n + c^2 abs(u)^2/n + eps, modulus
  sqrt((abs(e)^2/n + eps) / (abs(u)^2/n)) = 1 + O(n^-1/2) (psi = +-1);
- each QK-norm / L2 normaliser / delta output norm over 64 channels of one head h at one moved position:
  to first order in c the modulus abs(q_h) / abs(q_h') (resp. sqrt(abs(o_h)^2 + 64 eps) / abs(o_h')), q' the
  tangent; this is what `smooth_reach` measures (R3; `tp/program.py:923-932`);
- each pre-activation of SiLU / sigmoid reaching +-i pi: about pi / abs(u_i') for the largest tangent.
**R is not bounded below uniformly**: it is a minimum over 4w heads x positions (and 704w hidden particles) of
ratios with a density at 0 only for the hybrids' output norm (o_0 = beta c v_0 has a one-dimensional small-ball
law, `forward_hybrid` R7-R8), and of chi_64-type ratios otherwise. Run values: dense, virtual 2, h = 5.95e-3,
rho = 0.034, so R about 0.17 (map 3d); GDN with #440: "at c = 2.95e-05 its change leaves the smooth region of
rms_norm@0 (reach 1.18)" (map item 7), so R about 2.5e-5. For the hybrids R -> 0 as w grows (more heads in the eps
zone; 7.5% of heads have abs(x) below sqrt(eps) at position 0). A step h chosen from the logits' size (`MOVE`)
cannot sit inside R uniformly; P115's bound through rho is per replica and refuses, correctly.

**Theorem 6 (JVP; proved).** fdot is the forward-mode derivative of the held row along the tangent
delta x0_{a'} = u_(id_a') on the coincident held positions and 0 elsewhere. It exists for every draw (every map
above is differentiable at real arguments; the kinks have probability zero) and equals the Richardson limit of the
stencil. Computing it directly leaves: the init forward, one backward (for G), and one tangent pass over the held
row only. It removes: the pilot (Corollary 1.1), the two stencil sizes and their Richardson step, the step
truncation error and `KAPPA_STEP_EXPANSION`'s bound for this group, the R3 reach refusal, the four to six fresh
re-conditionings of every matrix per replica, the step row's recomputation at c != 0 (never read), and the
rank-cutoff crossings of section 2.3. Checked: JVP against the backward pairing <d, u> on the real module, 1e-14.

**Conditioning events that remain in a JVP replica** (per `GaussianMatrix`, B = 1; proved by counting, code reading
for the engine's bases):
1. init forward: 64 columns, empty basis (rank r <= 64, lower with repeated ids at block 0);
2. backward: W^T on 64 columns (32 live: step seeds; 64 live if the held row is seeded for Corollary 3.1); its
   conditioning basis is empty (first transposed product), its Z-dot regression basis is the 64 forward leaves on
   the n_out side, with right-hand side zero by parity on dense / GDN (the adjoint is odd in the readout; map item 4
   run: `zdot_nonzero` 0 on every backward product, including `a_proj`, `b_proj`);
3. tangent: W on at most 32 columns (the held positions from the first coincident one; 16.5 on average),
   conditioned on the 64 init columns (same side), with a Z-dot regression on [64 controls, <= 32 transposed
   leaves] on the n_in side: this regression is where the whole r^0 signal of fdot comes from (the fresh Gaussian
   part of a tangent is independent of the readout and contributes nothing at r^0).
The gate count 64 < 4w (item 2) is unchanged by the JVP, since the backward stays; it would go only if SATURATED
were not read for a regression whose right-hand side is identically zero by parity (`program.py:276` reads the
basis fill regardless).

## 2. The Gaussian conditioning blocks

### 2.1 Exact law

**Lemma 2.1 (two-sided conditioning; proved, classical).** Let W (n_out x n_in) have i.i.d. N(0, sigma^2) entries,
X (n_in x p), U (n_out x q) of full column rank, and condition on W X = Y, W^T U = V. Then

    W  =(law)  Y X^+  +  U (U^T U)^-1 V^T P_X^perp  +  P_U^perp W~ P_X^perp,          W~ an independent copy,

so for a new input x with x_perp = P_X^perp x:

    W x = Y X^+ x  +  U (U^T U)^-1 V^T x_perp  +  P_U^perp W~ x_perp,     W~ x_perp ~ N(0, sigma^2 abs(x_perp)^2 I_(n_out)).

*Proof.* The three terms satisfy both constraints (V^T P_X = U^T Y X^+ by consistency), and the constraint set is
an affine subspace whose direction space is {P_U^perp M P_X^perp}; a Gaussian conditioned on an affine subspace is
its projection plus the projected independent copy. ∎

The engine's product (`gaussian.py:281-349`) is the Tensor Programs form of the same law:

    W-hat x = leaves(Y) X^+ x  +  noise sqrt(R)  +  U c-hat,      c-hat = least squares of x on [X, V] restricted to the V block,

with three differences from Lemma 2.1, each O(p/n) or O(q/n) and each a definite part of the engine's X(w):
(i) the innovation is not projected off span U (energy deficit q / n_out in the exact law);
(ii) the coefficient is (V_perp^T V_perp)^-1 V_perp^T x instead of (U^T U)^-1 V^T x_perp (equal in the limit:
V_perp^T V_perp / n_in -> sigma^2 U^T U);
(iii) odd moments are zeroed and directions with relative residual below 1e-9 are dropped.
Neither is an error against the limit; both are terms of F_X(t).

**Proposition 2.2 (the regression Gram is Wishart in the engine; proved).** A transposed leaf block is generated as
V = N sqrt(rho R_y), N (n_in x q) i.i.d. standard normal drawn from the matrix's own stream, independent of the
forward controls X (rank p_c). The Z-dot regression's Gram on the leaf block, after partialling out the controls,
is therefore sqrt(rho R_y) [N^T P_X^perp N] sqrt(rho R_y) with N^T P_X^perp N ~ Wishart_q(n_in - p_c, I) exactly, and

    E[ (V_perp^T V_perp / n_in)^-1 | R_y ] = (rho R_y)^-1 x n_in / (n_in - p_c - q - 1).

(The basis has `zero_odd=False`, so its Gram is the plain in-sample one; directions below the cutoff aside.)
For the regression's right-hand side V_perp^T x / n_in with x a nonlinear function of the leaves (x = -psi(G), G
containing V's rows), the coefficient's mean is its population value times 1 + O((p_c + q)/n_in) with a constant
that is not the inverse-Wishart mean alone (ordinary least squares on a nonlinear regression function): the
coefficient's first moment is **heuristic**; its second moment (which b reads through the product of halves that
share the trunk) contains tr E[(V_perp^T V_perp)^-1] = q / (n_in - p_c - q - 1) per unit residual variance, proved.

### 2.2 Dimensions at B = 1 (2BP = 64 joint columns, 32 live seeds)

Bases per matrix (counts are upper bounds; rank can be lower with repeated ids). "stencil" = master (k distinct
nonzero c: 4, or 6 for the pilot replica; each c adds up to 64 new directions beyond block 0, map item 4: block-3
w2 went 64 -> 276); "JVP" = Theorem 6.

| basis (side) | columns p | read by |
|---|---|---|
| forward conditioning basis (n_in) | 64 + 64k = 320 / 448 (stencil); 64 + 32 = 96 (JVP) | every forward at c != 0 / the tangent |
| forward Z-dot regression (n_in) | 64 controls + 32 transposed leaves = 96 | every forward at c != 0 / the tangent: the signal |
| transposed conditioning basis (n_out) | 32 (64 with Corollary 3.1's held seeds) | nothing later (one backward); fill counted by SATURATED |
| transposed Z-dot regression (n_out) | 64 forward leaves (KDA from block 0's wo on: 3 orders x 64 = 192, map item 4) | the backward; right-hand side zero by parity on dense / GDN |

p / n at w = 32, 64, 128 (`wishart.log`):

| matrix class (n_in -> n_out) | n_in | n_out | fwd basis, stencil 320 / 448 (n_in) | fwd regression 96 (n_in) | transposed basis 32 (n_out) | transposed regression 64 (n_out) |
|---|---|---|---|---|---|---|
| wq dense; wq, wk, wv, g_proj hybrid; wo (256w -> 256w) | 256w | 256w | 3.9 / 5.5%, 2.0 / 2.7%, 1.0 / 1.4% | 1.17%, 0.59%, 0.29% | 0.39%, 0.20%, 0.10% | 0.78%, 0.39%, 0.20% |
| wk, wv attention (256w -> 64w) | 256w | 64w | same | same | 1.56%, 0.78%, 0.39% | 3.1%, 1.6%, 0.78% |
| w1, w3 (256w -> 704w) | 256w | 704w | same | same | 0.14%, 0.07%, 0.04% | 0.28%, 0.14%, 0.07% |
| w2 (704w -> 256w) | 704w | 256w | 1.4 / 2.0%, 0.7 / 1.0%, 0.36 / 0.5% | 0.43%, 0.21%, 0.11% | 0.39%, .. | 0.78%, .. |
| **b_proj, a_proj (256w -> 4w)** | 256w | **4w = 128, 256, 512** | same as row 1 | same as row 1 | **25%, 12.5%, 6.25%** | **50%, 25%, 12.5%** |
| KDA b_proj blocks 1-2 (3 series orders) | 256w | 4w | x3 | x3 | 75%, 37.5%, 18.75% | **150% (saturated), 75%, 37.5%** |
| KDA f_down, f_up | explicit arrays: no conditioning | | | | | |

wo's input side and wq's output side have 256w coordinates but only w (attention) or 4w (delta) independent units,
each of 256 (64) dependent channels: a regression on that side is over w KV groups in the sense of its
fluctuations (m = 1), although its count is 256w.

**Proposition 2.3 (KDA saturates at V = 64; proved by count from the map's run facts, not executed at w = 32).**
On KDA every matrix from block 0's `wo` onward is applied once per series order of its input (three orders, 64
columns each; forward bases 188-190 at virtual 2, map item 4), so the transposed Z-dot regression basis of
`b_proj` in blocks 1 and 2 holds up to 192 forward leaves on a side of 4w particles. Its fill reaches 1 for
4w <= 190: **w <= 47 is SATURATED**, and the tok gradient reads `b_proj^T`. The ladder needs V/2 >= 48 (49 with the
+1 of the pole), i.e. V >= 98; at V = 64 KDA `tok.weight` cannot produce its first rung. (GDN: 64 < 4w needs
w > 16; clear at w = 32 with fill 0.5.) The KDA backward's Z-dot is also not parity-zero on the two lower orders
(map `kda_out_v2.log`: `zdot_nonzero` 2 of 3 on every matrix, `b_proj` included): there the gate-side regression
is exercised, in-sample over 4w particles. Whether those orders reach the r^0 estimand of `tok.weight`: open.

### 2.3 The toy Wishart corrections, exactly

**Proposition 2.4 (proved for the toy).** Let F(w) = n / (n - p - 1) with n = m w (the mean of a diagonal entry of
the inverse Gram of a p-column standard Gaussian design with n rows; n > p + 1), a = (p + 1)/m, x = a/V. Then
F = 1 / (1 - a t) = sum_k a^k t^k and
(a) the (1/3, -2, 8/3) rule's error is sum_{k>=3} (2^k/3 - 2 + (8/3) 2^-k) x^k = x^3 (1 + 3.5 x + 8.75 x^2 + 19.375 x^3 + ..),
    convergent iff 2x < 1, i.e. iff the smallest rung is beyond the pole w = a;
(b) w^3 abs(F - 1 - a/w - a^2/w^2) = a^3 / (1 - a/w), so **any valid remainder constant on w >= V/2 satisfies
    M >= a^3 / (1 - 2a/V) x F(inf)**, with equality for the smallest valid one.

Numbers (`wishart.log`; Monte Carlo of the inverse-Wishart mean at (n, p) = (128, 64), (256, 64), (128, 32):
2.0318, 1.3402, 1.3472 against 2.0317, 1.3403, 1.3474):

| side, columns | a | F at w = 32, 64, 128 | exact rule error | minimal M (centre 1) | 5M/V^3 |
|---|---|---|---|---|---|
| gate 4w, 64 forward leaves | 16.25 | 2.0317, 1.3403, 1.1454 | **+5.11%** | **8718** | 16.6% |
| gate 4w, 32 transposed seeds | 8.25 | 1.3474, 1.1480, 1.0689 | +0.354% | 757 | 1.44% |
| KDA gate 4w, 192 leaves | 48.25 | -1.97 (beyond the pole), 4.06, 1.61 | meaningless (-550%) | infinite | |
| kv inner 64w, 64 leaves | 1.016 | 1.0328, 1.0161, 1.0080 | 4.2e-6 | 1.08 | 2.1e-5 |
| stream 256w, JVP regression 96 | 0.379 | 1.0120, 1.0060, 1.0030 | 2.1e-7 | 0.055 | 1.1e-6 |
| stream 256w, stencil basis 320 / 448 | 1.254 / 1.754 | 1.0408 / 1.0580, .. | 8.1e-6 / 2.3e-5 | 2.05 / 5.71 | 3.9e-5 / 1.1e-4 |
| MLP 704w, 320 | 0.456 | 1.0144, .. | 3.7e-7 | 0.096 | 1.8e-6 |
| KDA stream 256w, 960 | 3.754 | 1.133, 1.062, 1.030 | 2.5e-4 | 59.9 | 1.1e-3 |

Sol's toy (q = 96, n = 4w) is reproduced: 0.44618. A second-moment factor on the gate side is worse:
(n/(n-p-1))^2 has rule error +28.2%, the exact inverse-Wishart second-order factor n^2 / ((n-p)(n-p-3)) +29.3%.

**Is the 1/w series usable at w = 32 on the gate side?** It converges (pole at w = 16.25, ratio 2a/V = 0.508 per
term at the first rung) but slowly: the first neglected term is 1.6% and the tail triples it to 5.1%.
Against the budget: with all of the 4.33% given to this one factor, the exact rule error needs V >= 68 and the
M route (M <= 0.0433 V^3 / 5) needs V >= 92; for p = 32, 34 and 48; for KDA's 192, 198 and 272. So:

**Corollary 2.5.** A mean that carries the factor n/(n - 65) on the gate side with O(1) weight cannot meet the
2270 x centre allowance at V = 64 (M >= 8718: 3.8 times over; true rule error 5.1% against 4.33%: 1.18 times over);
it can from V = 68 (exact) or V = 92 (through M). **proved for the toy.**
Whether `tok.weight` carries it (code reading + map's runs):
- dense: there is no 4w side with p/n above 3.1%; no.
- GDN: the 64-leaf regression on the 4w side has a zero right-hand side by parity (the first backward at init:
  the adjoint is odd in the readout); its Gram is built and counted (SATURATED) but its inverse multiplies zero.
  The transposed conditioning basis (32 of 4w) is never conditioned on again (one backward). The engine's innovation
  is not projected off span U (difference (i) above). **So on GDN the gate-side p/n = 0.5 enters as a refusal
  count only; the estimand's inverse-Gram factors are the stream-side ones (rule error <= 2.3e-5).** The gate
  population still enters as ordinary 4w-particle averages (adjoint Grams of `b_proj^T`, `a_proj^T`; m = 4), with
  1/(4w) expansions and no pole.
- KDA: saturated at w = 32 (Proposition 2.3); from V = 98 the regression is exercised at the lower series orders
  with p/n up to 0.98 at the first rung: by the toy, V >= 198 before such a factor fits the budget. Open whether
  it reaches r^0.
So the answer to "can `tok.weight` on the hybrids meet the allowance at V = 64 at all": GDN is not excluded by
conditioning (it is excluded by section 4); KDA is excluded at V = 64 by count, and by the toy needs V of about
200 if its lower-order gate regressions matter.

**Rank-cutoff crossings (stencil design; proved scaling, heuristic consequence).** The stencil's inputs are
x(c) = x(0) + c x' + c^2 x''/2 + ..; after x(0), x(1), x(s), x(h) are in the basis, x(-h) has a residual of relative
eigenvalue about h^4 abs(x''_perp)^2 / 4 and x(+-h/2) about h^6: with the run's h = 6e-3, h^4 = 1.3e-9 against
`PINV_RTOL` = 1e-9. **The stencil sits on the cutoff**: whether the second-order direction is kept (a fresh
Gaussian innovation of that size) or dropped (the conditional mean only) is decided replica by replica. The
dropped innovation has mean zero and relative size <= 3e-5, so it changes fdot by O(h) x abs(W x''_perp) with zero
mean: no bias in a at first order, an O(h^2) relative term in b. Harmless in size, but it makes the engine's X(w)
a discontinuous function of the draw near the threshold, which a derivative-based proof would have to exclude or
integrate. The JVP's columns are O(1) and cross the cutoff only at structural rank deficiency.

## 3. Adam's psi on the embedding gradient

**Theorem 7 (proved).** For every width and every coordinate i, G_{v,i} is, given the trunk, a centred Gaussian
with variance V_{v,i} = abs( sum_tau (Sigma_o^(1/2) s_tau) (x) (J_{tau,v} e_i) )^2 (the squared norm of the i-th
column of the seed-weighted Jacobian), and psi enters E[fdot | trunk] only through E psi_eps'(sqrt(V_{v,i}) Z):
the update is a function of the particle's own backward-field entry, never of a particle average, and its kink is
integrated against a nondegenerate Gaussian density in closed form (Theorem 3). E[fdot | trunk] is real-analytic
in (C_i, V_i) on V_i > 0. V_i > 0 unless coordinate i of e_v has no first-order effect on any seeded output. In the limit the field is the
identity-path term plus independent centred transposed leaves, so V >= sigma^2 abs(sum_{t: id_t = v} s_t / rms_t)_D^2
> 0 (the rest entry of every s_t is positive) (limit statement: heuristic as in Theorem 4). `kappa._averaged` (`kappa.py:710-727`) is False for `tok.weight` (its second dim grows):
the engine's screen agrees.

**In the engine's program (proved, code reading).** The backward field at a stream particle is a sum of transposed
leaves, each a row of noise x sqrt(rho R_y): rows i.i.d. N(0, R-hat) exactly given the empirical adjoint Grams, so
all particles share one variance V-hat and E[d_i psi(G_i) | Grams] = C-hat E psi_eps'(sqrt(V-hat) Z): the
population statistics enter psi's law only through the covariance of a Gaussian, smoothly (analytic for
V-hat > 0). The Z-dot part of the first backward is zero by parity (dense, GDN).

**Where a fractional power could still come from, and why it does not (heuristic beyond Theorem 7).**
(a) Real network: V_i varies with i, V_i = V-bar (1 + zeta_i), zeta_i = O(n^-1/2) centred; sum_i C_i V_i^-1/2 is a
smooth function of zeta, and the expansion has integer powers of 1/n if the moments of (C_i, zeta_i) do (they are
moments of quadratic forms in Gaussian matrices). Not proved here.
(b) A population average m = O(n^-1/2) entering psi's argument additively (e.g. the final norm's Jacobian term
-z_i (z . delta)/n; in the engine it is odd and goes to the r^-1/2 coefficient): E[d sign(g + m z)] =
sqrt(2/pi) (r_dg + m r_dz) / sqrt(1 + 2 m r_gz + m^2), analytic in m for abs(m) < 1, hence a series in E m^2 = O(1/n).
Check (`wishart.log`): n (E H - H_inf) = -0.15872, -0.15921, -0.15941, -0.15950, -0.15954 at n = 64 .. 1024
(constant: a 1/n law), against P411's case psi_eps(Z / sqrt(w)), where w^1.5 (1/(eps^2 w) - E psi^2) -> 2 E abs(Z)^3
(3.12, 3.16, 3.17 -> 3.19).
P411's example needs the *whole* argument of psi to be a centred particle average at the scale of eps; here the
argument is an own-particle Gaussian of fixed scale with eps/s of order 5e-10 (s about 16/(n P) x O(1) against
eps_c = 1e-12 x 256/n). The eps correction theta is at most about 1e-8 relative.

**What the hybrids change (heuristic).** Nothing in Theorem 7 (it uses only linearity in the readout). What
changes is the size of V_i and of its fluctuations: the Jacobians pass through the delta output RMSNorm, whose
derivative at position 0 is chi_eps'(x) = eps / (x^2 + eps)^(3/2) (`forward_hybrid` R7), section 4.

## 4. Sol's route for this role

**Structure (proved, from Theorems 2-3 and the engine's products).** Given the population statistics, a and each
half's fdot are averages over stream particles of a single-particle function of Gaussian leaves (the particle's
embedding entries, the forward leaves of wo / w2, the transposed leaves of every stream-input matrix, the readout
column). The population statistics are empirical Grams, each a mean over one population. Blocks, with their
multiplicity m (n_k = m w):

| chain | blocks (dense; per layer unless said) | m | hybrid layers 0-2 instead |
|---|---|---|---|
| forward (as `forward_dense` Theorem R) | embedding Wishart (1); residual cross mean and Wishart (2 x 8); SwiGLU population (4); KV-group Gram (4) | 256; 256; 704; **1** | head Gram, m = 4 (`forward_hybrid` R1) |
| backward (for G, and d of Corollary 3.1) | final-norm Jacobian statistic (1); stream adjoint Gram feeding wo^T, w2^T (2 x 4); hidden adjoint Gram feeding w1^T, w3^T (4); **KV-group adjoint Gram feeding wq^T, wk^T, wv^T (4)** | 256; 256; 704; **1** | head adjoint Gram feeding wq^T, wk^T, wv^T, g_proj^T, b_proj^T, a_proj^T, m = 4 |
| pairing | sum_i d_i psi(G_i): closed form given the Grams (Theorem 3) | exact | exact |
| tangent (b only; or the stencil) | per matrix: fresh-part Gram of the tangent and the Z-dot regression coefficient, over the n_in side: stream (5 per layer), hidden (w2), **KV groups (wo)** | 256; 704; **1** | heads, m = 4 |
| conditioning corrections | inverse Gram / projection of section 2 on the n_in sides | 256, 704 (a <= 0.38 JVP, <= 1.75 stencil) | KDA: x3 orders; gate regression at lower orders |

So `a` (one backward) has 29 + 17 blocks on dense, of which 8 are KV-group averages (m = 1) instead of 4; `b` adds
about 28 tangent blocks, 4 of them KV-group averages, and is the only one that reads an inverse Gram.

**Dominating term and the gap (heuristic; orders of magnitude).**
- The forward chain is a sub-chain, with the same continuation structure (a function of Grams), so the norm-based
  bound is at least `forward_dense` F9's: at point values about 4e2 x centre from one sublayer conditional on a
  coincidence (allowance 2270), all sublayers and cross terms at or above the allowance, and a further 1e2-1e4 from
  the provable one-sided localisation. Stratification (Corollary 1.2) puts `tok.weight` in the conditional column
  for free: its centre on the event is O(1e-2) (section 6), not P_c times it.
- New for this role: the backward doubles the m = 1 blocks, and their vectors are adjoint Grams containing the
  softmax's and the QK-norm's derivatives (1/abs(q), chi_64: moments finite to order < 64, constants moderate).
  The continuation is no longer a function of one 64 x 64 Gram: it reads the Jacobian kernels, a 4-index object
  (section 5), so the L_j are over about 2.8e5 coordinates instead of 4096. No number.
- Among true populations the KV groups (m = 1, prefactor 1 against 1/64 for m = 4 and 6e-8 for m = 256) dominate
  on dense; the residual cross term dominates the norm-based bound as in `forward_dense`.
- Hybrids: the adjoint through the delta output RMSNorm. With chi_eps(x) = x / sqrt(x^2 + eps) and x's density
  p_x(0) at 0: E chi' = 2 p_x(0) (uniform in eps), E chi'^2 = (3 pi / 8) eps^-1/2 p_x(0),
  E chi'^k = sqrt(pi) Gamma((3k-1)/2) / Gamma(3k/2) eps^((1-k)/2) p_x(0) (**proved**, closed form; quadrature check
  in `wishart.log`). With the Gaussian model sd(x) = sqrt(eps) / 0.052 (`forward_hybrid` R7, numerical):
  E chi' = 41.5 (their Lambda_{0,2} = 41), E chi'^2 = 2.4e4, E chi'^4 = 1.6e10: the per-head CV^2 of the adjoint
  second moment at position 0 is 26, so the 4w-head mean of the position-0 adjoint Gram has relative sd 0.45,
  0.32, 0.22 at the three rungs, and its normalised sixth moment E chi'^12 / (E chi'^2)^6 is about 4e7 (Gaussian:
  15). In sol's bracket that is an inflation of about 1e6 over a regular m = 4 block at third order, on top of
  `forward_hybrid`'s 3 to 6.5 orders for the forward composition. **The hybrids' `tok.weight` is further from a
  third-order certificate than their forward-only roles, by the backward's eps^-1/2.** Only position 0 (and to a
  lesser degree 1-3) of each row is affected; its weight in a is not computed.
- Net: no rigorous M_X for `tok.weight` on any of the three models; rigorous norm-based bound >= 3-6 orders above
  the allowance on dense (conditional on the event); on the hybrids `forward_hybrid`'s 3 to 6.5 orders plus up to
  about 6 more at position 0 from the backward. The *true* width dependence on the event looks small (section 6:
  no difference between w = 1, 2, 4 within a few percent), so, as for the forward-only roles, what is missing is
  the proof, not the smallness.

**What a rigorous derivation needs that the forward-only roles did not.**
1. The backward chain's blocks and a continuation in Jacobian kernels (above).
2. Inverse-Gram moments: Proposition 2.2 gives the law of the regression Gram exactly; what is missing is the
   coefficient's bias for a nonlinear regression function (2.1) and, in the stencil design, the same for bases that
   mix init, pilot and stencil columns (not Wishart: x(c) is a curve).
3. Rank-cutoff crossings at 1e-9 (2.3): typical in the stencil design; structural only in the JVP design.
4. SATURATED: decided by count for generic rank (not a probability): GDN clear from w = 17, KDA from w = 48
   (Proposition 2.3). With repeated ids the ranks drop by the number of repeats (probability 0.039 that the 64
   joint ids are not distinct), never rise.
5. The hybrids' `normalize` selection-noise refusal (map item 4: `refuse_untracked`, structural on master at every
   w, because a stencil forward's product carries a sampled Z-dot into the clamp's input). Lemma: the clamp's
   branch is decided with probability >= 1 - 1e-339 per row (`forward_hybrid` R9), so the refusal is dischargeable
   by a probability bound; #440 states it (`CLAMP_BRANCH_PARTICLES`) instead. In the one-backward design for `a`
   no forward product carries a Z-dot at all, so the refusal does not arise.
6. The R3 reach refusal on the delta output norms (#440's next refusal): a property of the finite step
   (Proposition 5: R about 2.5e-5); absent in a JVP. The backward's `_tail_guard` / `FIXED_EPS_PARTICLES`
   (`primitives/norm.py:852-893`, `assumptions.py:1769-1777`) is the engine's statement of the eps^-1/2 moments
   above and stays.
7. The pilot (Corollary 1.1) and the estimator's rare-event law (Corollary 1.3).

## 5. The strongest certifiable statement, and the recommended treatment

**Certifiable today (proved).**
(S1) Stratification: X(w) = P_c X_e(w), P_c = 0.020151 exactly; off the event a = b = 0 with no width dependence.
     kappa and the paired ratio are ratios of on-event means.
(S2) The exact conditional identity of Theorem 3: the readout and Adam's kink are integrated in closed form at
     every width (eps error <= 1e-8 relative); a is a one-backward quantity (Corollary 3.1).
(S3) The estimands are first-order: a JVP is exact where the stencil is refused (Theorem 6).
(S4) Conditioning dimensions and the toy constants of section 2, including: KDA `tok.weight` cannot run at V = 64.
Not certifiable: any M_X or F_X''' bound for `tok.weight`; hence no certified width limit for this role by the
three-point rule, on any of the three models.

**Recommended treatment.**
1. *In the particle engine* (smallest change): decide the event from the ids; return exact zeros off it; sample id
   pairs conditionally on it with weight P_c; compute a by the one-backward pairing in closed form
   (-sqrt(2/pi) n C-hat / sqrt(V-hat) from the empirical backward Grams: no psi evaluation, no readout noise, no
   re-applied matrix, no Z-dot); compute b by a tangent pass. This removes the pilot, the stencil, R3, the
   `normalize` refusal for a, and a factor 50 in replicas. It does not certify the width limit.
2. *A first-order certificate on the event* (heuristic; the cheapest route if a constant can be had): with the
   stratified estimand the plain value at 2V is within the 4.33% budget as soon as abs(c_1) <= 0.0433 x 128 =
   5.5 x centre (1.4 x centre at w = 32), and section 6 suggests c_1 / centre of order 0.1 for b on dense. A bound
   bias <= c / w needs only second derivatives (L_2, `forward_dense` Theorem C's rho1) and may be loose by a factor
   of up to about 50, where the third-order route may be loose by none. For `out.weight` / `norm.weight` this
   route fails (their bias at 2V is 56% to 850% of the limit); for `tok.weight` it is the realistic particle-tape
   certificate. Not derived: c_1 is the trace sum of Theorem C over the forward and backward chains.
3. *Limit-direct* (what a certificate would be built on): evaluate X_e,inf by a deterministic recursion and bound
   its quadrature error, with no width extrapolation, no M_X, no rank gate.

**Does an NTK-style recursion exist for the dense side's E[a | event]? Yes (derivable):**
- state: the forward kernel K_k (64 x 64; `forward_dense` Theorem L) and the Jacobian cross kernel
  Pi_k(alpha, alpha'; tau, t) between a held pair and a step pair (causal pairs: 528^2 = 2.8e5 entries), plus
  Pi^SS for V;
- backward recursion (GIA holds for the first backward at init: the readout is independent and centred, the
  BP-like condition of `docs/papers/tp2.md`): Pi_(k-1)(alpha, alpha''; tau, t'') = sum_{alpha', t'}
  Pi_k(alpha, alpha'; tau, t') T_k(alpha', alpha''; t', t''), T_k = identity + the sublayer's Jacobian kernel;
- SwiGLU: T is a Gaussian integral over (u1, u3) at two positions (4-dimensional; Mehler-type series in the entries
  of K-hat), closed form or low-dimensional quadrature;
- attention: T is an expectation over **one KV-group block** (4 query heads, k, v: 6 x 64 x 64 Gaussians with
  covariance K-hat) of products of the attention map's Jacobian elements along the v, q and k paths (softmax
  derivative bounded; QK-norm derivative of order 1/abs(q)); stream norms: deterministic scalings by the diagonal
  of K plus the rank-one Jacobian term;
- output: x-bar of Theorem 4, then a_inf and b_inf in closed form. No Z-dot appears: by duality the tangent's
  coherent part is the backward kernel pairing.
**Not derivable in closed form:** the KV-group expectation (a 24576-dimensional Gaussian integral of a smooth
function); it is a Monte Carlo quadrature over group blocks (any number, independent of V), with summands that are
bounded for the forward kernel but only moment-bounded for the Jacobian kernels (1/abs(q)^2, chi_64). Its error
propagates through the remaining recursion with first-order (L_1, and L_2 for the O(1/M) bias of a nonlinear
composition) constants, which are not evaluated. **Hybrids:** the same recursion with one head block per delta
layer exists (the per-head map is smooth for eps > 0), with two differences: Pi^SS at early positions scales as
eps^-1/2 (E chi'^2; Pi^HS, a product of derivatives at two different sequences, is bounded uniformly in eps by
(2 p_x(0))^2-type terms), and the quadrature's variance carries E chi'^4 (CV^2 = 26 per head: 1e6 heads for 0.5%).

**What `cl-kappa-exact-a2` would need** (read: `tp/kernel.py`, `tp/law.py`, `tp/limits.py` at de64905):
- it already has the right shape for a: `AdamEntrywise.kernel_gain` closes E[X psi(Y)] = C E psi'(sqrt(V) Z) when
  the gradient has one centred Gaussian factor and constants (`limits.py:285-309`, `_closed`), which is Theorem 3's
  limit; `tok.weight`'s gradient has a single factor (the backward field at the lookup), Gaussian by Theorem 3;
- needed: (i) the lookup's coincidence structure in `Gradient.cov` (the held field at position a' paired with the
  step field summed over the positions carrying the same id); (ii) `kernel_backward` through `attend` / `softmax`
  / `norm` returning the transposed leaves' covariance as a head-block expectation with an error bound (the
  branch's laws are "products of functions of jointly Gaussian leaves", leading order; whether its attention
  backward is complete was not verified); (iii) for the hybrids a `shortconv` rule (absent: "no kernel map") and a
  real `delta_rule` rule (a placeholder), with the output norm's eps kept; (iv) b from the per-class limit tangent
  (the branch states b "with no width rate", `EXACT_B_NO_RATE`; in a limit-direct estimand no rate is needed, b_inf
  is a function of x-bar); (v) sampling of id pairs on the event with weight P_c; (vi) it predates master's
  limit-readout kappa (map item 6) and must be re-based on `_classes`.
- against the particle tape: the recursion has no virtual width, hence no F_X, no M_X, no (1/3, -2, 8/3), no
  SATURATED and no gate count at any B; its error is quadrature error with L_1-type propagation.

## 6. Checks

- `exact_zero.py` -> `exact_zero_dense_v2_vocab8192.log` (**run**, shipped `tp.kappa._stepped` / `_run`, dense,
  virtual 2, vocabulary 8192 to stay under 2 GB, seeds 0-5, all id-disjoint): Theorem 1 to round-off and
  Corollary 1.1 (six refusals at c of order 1e22). An on-event run of the same path is the map's
  `dense_tok_v2_full.log` (row [0.1254, 0.00506, 0.1254, 0.00506], h = 5.95e-3, reach 0.034, vocabulary 512).
- `wishart.py` -> `wishart.log`: P_c and the replica counts (exact rationals); the dimension table; the toy
  Wishart rule errors, minimal M and required V; Monte Carlo of the inverse-Wishart mean; the kink examples; the
  chi_eps' integrals.
- `tangent.py` -> `tangent_w1.log`, `tangent_w2.log`, `tangent_w4.log` (**numerical**; the materialised dense
  module `experiments/models/llama.py` with the limit's init law, attention written out because the CPU kernel has
  no double backward (checked against it to 1e-5), reduced readout as `_classes`, one coincidence at uniform
  positions, Zipf targets, sign in place of psi_eps):

  | width (w) | inits | a on the event | K b on the event | sum_i d_i sign(G_i) | / pooled Gaussian formula | JVP - pairing |
  |---|---|---|---|---|---|---|
  | 256 (1) | 1500 | 8.13e-3 +- 0.54e-3 (sd 2.08e-2) | 1.885 +- 0.047 (sd 1.83) | 7.277 +- 0.073 | 1.0010 +- 0.0024 | 1.2e-14 |
  | 512 (2) | 500 | 7.66e-3 +- 0.68e-3 (sd 1.51e-2) | 1.812 +- 0.055 (sd 1.24) | 7.069 +- 0.116 | 0.9950 +- 0.0031 | 1.1e-14 |
  | 1024 (4) | 160 | 9.27e-3 +- 1.42e-3 (sd 1.79e-2) | 1.781 +- 0.079 (sd 1.00) | 7.103 +- 0.184 | 1.0045 +- 0.0036 | 5.3e-15 |

  (a, b as Theorem 2 with the halves; the pairing is fdot of the coincident held position on the class of the
  coincident step position's target.)

  Readings: (i) off the event max abs(fdot) = 0 exactly (Theorem 1 on the real module); (ii) the JVP equals the
  backward pairing (Theorems 2, 6); (iii) the pooled Gaussian formula of Theorem 4 holds within the noise already
  at width 256, so V_i's spread is immaterial at that precision (Theorem 7); (iv) the smallest abs(G_i) over
  particles is 1e-5 of the mean, 6 orders above eps; (v) on the event the per-replica CV of a is about 2.6, mostly
  the Zipf weight pi_y of the step targets that carry the coincident position's signal (CV of pi_y alone: 2.0), so
  integrating the labels given their equality pattern would cut it (fdot depends on the targets only through that
  pattern; not done); (vi) **no width dependence is visible on the event**: K b falls by 0.10 +- 0.09 from w = 1
  to w = 4 (a first-order coefficient c_1 / centre of 0.08 +- 0.07 per w if read as c_1 / w), the pairing by
  0.17 +- 0.20 of 7.1, a is flat within its 9-15% noise. For comparison the forward-only roles have
  c_1 / centre = 1.5 (a_out) and 22 (b_out) conditionally on the event and 72 / 1085 unconditionally
  (`forward_dense` F5). These are finite-width values of the real network at w = 1, 2, 4, not the engine's virtual
  program (which differs from it at O(p/n), section 2.1) and not a certificate input.

## 7. Failed or open

- No M_X and no F_X''' bound for `tok.weight`, on any model; no proved 1/n expansion of E[a | event] either
  (Theorem 7's integer-power claim is proved for the kink only, heuristic for the trunk statistics).
- The limit formula (Theorem 4) rests on the Master Theorem's hypotheses for this program; the engine's first
  backward having zero Z-dot is read from the map's runs at virtual 2 (dense, GDN), not proved from the code's
  parity algebra.
- The kernel recursion of section 5 is specified, not implemented; its L_1 constants and the Jacobian-kernel
  quadrature bounds are not evaluated. Whether `cl-kappa-exact-a2`'s attention backward is complete was not checked.
- KDA: Proposition 2.3 is a count from the map's virtual-2 facts; no run at w = 32 or 48. Whether the lower-order
  gate regressions reach the r^0 estimand is open. The map's addendum on KDA `tok.weight` refusals was not
  available.
- The engine check ran at vocabulary 8192 (2.7 GB at 50304 exceeded the budget and the 10 minutes); the
  exact-zero statement does not depend on the vocabulary. `tok.weight` as an explicit K x 256w array is
  3.3 / 6.6 / 13.2 GB at w = 32 / 64 / 128 on master (50304 rows; only the <= 64 rows of the probe are read):
  the top rung does not fit 15 GB with anything else.
- Hybrid numbers in section 4 use a Gaussian model for the position-0 argument x with `forward_hybrid`'s numerical
  sd; the weight of the early positions in a and the CV on the event for GDN / KDA were not measured.
- Patterns with two or more coincident pairs (1% of the event) and repeated ids inside a row (1% per row) are
  covered by the theorems but not by `tangent.py`.
