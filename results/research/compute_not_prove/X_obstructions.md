# X (adversary): where "compute the TP limit with certified enclosures at k <= 3" cannot replace the premise

Read-only; nothing run. Labels: QUOTED (source:line), PROVED (argument or explicit counterexample given here),
CONJECTURE. Sources: `A` = `origin/master:tensor_engine/assumptions.py`, `O` = `origin/master:tensor_engine/onset.py`,
`V3` = `origin/pro-answers:results/specs/p450_followups_v3.md`, `DR` = `origin/pro-answers:results/audits/dichotomy_referee.md`,
`RES` = `origin/pro-answers:results/research/onset_open_problems/RESULT.md`, `CLT` = `results/research/trained_clt_release/RESULT.md`.

## 0. What the proposal does deliver (so the obstructions are scoped)

D-1 (PROVED, trivial): for a fixed program (fixed k, B, P, L, V, graph, optimizer, constants c0), a limit scalar N(c0) is a
number; an exact-rational/interval enclosure excluding 0 certifies "N(c0) != 0" at that point. This needs no genericity.
D-2 (CONDITIONAL on DR Thm B class): one certified nonzero evaluation on a component plus analyticity gives "N != 0 for a.e. c"
(DR section 6, Engine reading). So the *a.e.* statement is also a computation (one witness) once the theory class is proved.
Everything below is what neither D-1 nor D-2 touches. Four generic failure modes recur:
(F1) the premise is a statement over a growing axis or a sequence in n, not one scalar;
(F2) the scalar is exactly 0 (or atom-valued) on a set that a finite enclosure can never certify;
(F3) the premise concerns finite n, the enclosure concerns n = infinity, and no rate is available;
(F4) the object is not a number (probability, a.s., "for all data", "for all steps").

## 1. Cross-cutting obstructions (each with a witness)

**X1 (F2). An enclosure straddling 0 decides nothing; exact structural zeros are generic in this engine.**
PROVED: if N(c0) = 0 the computed enclosure is [-e, e] for every e > 0; it never certifies N = 0 (nor N != 0). So the check is
one-sided: "nonzero certified" or "undetermined", never "zero". Exact zeros that are the engine's own defaults:
- QUOTED V3:29: "'a.e. eta-hat' removes cross-group coincidences only, is vacuous on a tied ray"; RES:38: "a tied ratio can
  sit on the exceptional set (W08a Ex 1: rho-bar = 0 exactly at eta_a = eta_b)". Default constants (all multipliers 1) are
  tied rays: the user's c0 may sit exactly on a wall.
- QUOTED RES Ex C (listed at V3:166 area / RES:166): "<chi, w2> = -8/3 cancels Var_U(2w) = 8/3 with Pw != 0": an exact
  second-order cancellation of two nonzero terms. An enclosure of each term is nonzero; the sum's enclosure straddles 0.
- QUOTED V3:140: "constant-kernel cells (sign on a scalar: mass C(k-1,(k-1)/2) 2^-(k-1) at odd k)": at k = 3 the sign of a
  sum of two independent +-1 is exactly 0 with probability 1/2. Parity zero, not a numerical coincidence.
- QUOTED V3:199-200: CE-A "c = 0 at an unseen token, mass 1 - sum pi_j^2".

**X2 (F2). Nonzero but tiny: certification cost.** PROVED: certifying |N| > 0 by interval arithmetic needs an enclosure width
< |N|; for an analytic N with a transversal zero at distance d from c0 in the tuning box, |N(c0)| ~ d, cost ~ log(1/d) bits
(fine) but the *finite-width* consequence is the problem (X6). Near-wall constants are certifiable and meaningless at finite n.

**X3 (F1). Tuning moves c across walls.** The engine's job ends at coefficients; the user then tunes O(1) constants. A check at
c0 is not a check at the tuned c*. PROVED: if N is real-analytic and changes sign on the tuning box (the natural case for a
coherence coefficient: STATED A:606 "where it vanishes a larger init of W is stable"), {N = 0} is a hypersurface inside the
box; no certificate over the box exists, and one at c0 holds only in c0's component (DR section 6: "Nothing is claimed at c0
itself, across a wall"). A box-chain certificate (D-2 style) can show the *box* contains no zero, which for a sign-changing N
is false. So per-user-constant recheck is forced, and the premise cannot be a one-time property of the model.

**X4 (F1). Growing axes: a finite point checks that point.** DR section 4 header (QUOTED): "the width limit at **fixed** k, B
(same batch every step), P, V, depth L ... Batch, depth, duration and head axes are untouched". Witness (PROVED arithmetic):
alternating residual stack, N(L) = sum_{l=1}^{L} (-1)^l a with a != 0: N = 0 for even L, -a for odd L. A certificate at L = 61
says nothing about L = 60 or L -> infinity; the engine's depth rule L^-alpha is exactly a transfer along L. Likewise
N(B) = sum_b s_b with Sum over a batch of centered terms (batch-centred statistics, cross-entropy chi = 1/V - e_l,
QUOTED V3:120 "Thm O1.2: sum_l c(l) = 0") vanishes identically while each term is nonzero.

**X5 (F1). Order of limits and step count.** (a) k <= 3 is a restriction the premises do not share: PROVED toy, heavy-ball
on a scalar quadratic: e_k = r^k sin((k+1)theta)/sin(theta), r = sqrt(beta), 2 r cos(theta) = 1 + beta - eta*lambda. Choose
theta = pi/5: e_1, e_2, e_3 != 0 and e_4 = 0 exactly. A computation at k <= 3 certifies everything and the quantity vanishes
at step 4 (a linear-readout program in TP form has exactly this scalar dynamics; that it is realised by a given user model
is not claimed). (b) QUOTED A:1240 MOMENTUM_NONCANCELLATION: "leading coefficients of different steps do not cancel" is the
statement that m_k = sum beta^(k-l) g_l is not cancelled for every k in the run; the toy gives m_k = 0 for k = 4 at a
codimension-1 set of (eta, beta). (c) The limit n -> infinity at fixed k, then k large, is not the training run at k ~ 10^4.

**X6 (F3). Limit nonzero does not give finite-width nonzero.** QUOTED DR section 4 table, `READOUT_COHERENCE_GENERIC` row and
section 6: the finite-n conclusion is "bounded away from 0 with probability -> 1", needing "P450 T1a Thm C (Tier 1 ...) and NA".
No rate. QUOTED CLT:87: "Every theorem has a fixed number Q of retained queries; the release has Q >= 8192 against n <= 2048.
n >> Q is a premise". QUOTED A:731: "Past the query budget at fan_out / fan_in >= 1 it is refuted in general (P60c: constructed
losses drive the gain to d^-2 or into W0^T's kernel)". So a computed limit of 1 (CLT gain) coexists with a measured finite-n
gain d^-2; the limit calculator is at fixed Q and n -> infinity, the release is Q > n. QUOTED V3:43: for sign/Lion/H_eps the
matrix-vector sums "can be n^-1/4" (finite-width rms differs from the limit's n^-1/2 reading). QUOTED V3:38 area: "DCT gives
convergence in law and O_P only". PROVED (logic): from "N(c0) = delta > 0" one cannot get a finite n0 without a modulus; with
fluctuation c/sqrt(n) the premise fails for n < c^2/delta^2, and delta -> 0 near any wall (X2, X3).

**X7 (F4). "Almost surely", "for all data", "probability" are not interval-valued.** PROVED: if Theta(xi) is continuous on a
connected box and vanishes somewhere, no finite cover of the box by boxes whose enclosures exclude 0 exists; the best output is
P(Theta != 0) >= 1 - delta for any delta > 0 you pay for, never = 1. The a.e. claim comes only from analyticity (theory, D-2).
For P(Theta = 0) > 0 the quantity is an atom mass, not an enclosure of a value.

**X8 (F2/F4). Discontinuities.** The TP Master Theorem identification for sign / Lion / argmax / relu' needs the argument's
limit law to have no atom at the discontinuity (NA). That is a statement about the law, and it fails exactly on the structural
zero sets of X1. QUOTED V3:76: "Lion's atom is arccos(rho_L)/pi at every eps; the mass is not uniform in eps~ (near
arccos(r12)/pi within O(eps~) of 0)", and sign/Adam: no atom "unless beta1 = 0 and two batch gradients are exactly antiparallel
(atom mass 1)". arccos(rho)/pi is computable at a point (a number); "no atom" and "uniform in eps" are not.

## 2. Premise by premise

### 2.1 `READOUT_COHERENCE_GENERIC` (A:580-606)
Text (A:606 area): "(1/n) sum_j Z_W,j dx_j stays bounded away from zero ... assumed for generic base constants only".
- **Computable**: at fixed k <= 3, B, P, L and given c0, the limit coefficient E[Z_W dx] (a polynomial/integral in the TP
  scalars; closed form for relu/tanh Gaussian kernels in low dimension). Enclosure excluding 0 certifies the first-step value.
- **Uncomputable**: (i) "stays": all steps (X5, heavy-ball witness: sign changes at step 4); (ii) tuning-box uniformity (X3);
  (iii) batch: A:600-ish itself says "A batch, a reused matrix or later steps are not covered" even where tested; sum over B
  of coefficients with cross-entropy chi (sum zero) can cancel (X4); (iv) the engine says it is generic because it *vanishes* on
  some set (QUOTED A:606 "where it vanishes a larger init of W is stable"): a vanishing set is exactly where X1 bites;
  (v) bounded away from zero *in n* is F3 (X6).
- Theory still needed: a sign argument or a modulus covering all k and the tuning box, plus the rate (T1a with Berry-Esseen).

### 2.2 `MOMENTUM_NONCANCELLATION` (A:1240)
Text: "The leading exponent of the filtered gradient numerator is the largest exponent in its history; leading coefficients of
different steps do not cancel."
- **Computable**: for k <= 3 the leading-exponent coefficients are finite sums of limit scalars; enclosure test of sum != 0
  (DR says a C2 enclosure at c0 can, a.e. theorem cannot at c0).
- **Uncomputable**: all steps (X5 witness m_4 = 0); Adam's numerator/denominator ratio at an epsilon-regime tie (V3:67 QUOTED:
  "at ord d_n = -1/2 the regime is undetermined unless lim sqrt(n) d_n is derived": a tie in exponents, the *leading
  coefficient* is exactly what decides, and it needs an n^{-1/2}-scale limit, i.e. an O(n^{-1/2}) correction, not the limit);
  DR section 4: "For Adam, reachable only on M3a matrices; Adam on everything at k >= 2 is outside" the proved class, so no
  analyticity, so D-2 gives nothing; the computation could still do D-1 but the TP limit program for Adam at k = 3 has a
  nested outer integral (X10).
- Theory: a cancellation-freeness lemma over the history (e.g. sign-coherence of consecutive gradients, which fails for heavy
  ball by X5) or a per-step certificate for every k <= K_run.

### 2.3 `SUMMED_BACKWARD_NONCANCELLATION` (A:702)
Text: sums over "batch, positions, a shared or depth-tied weight's uses" are "neither cancelling the summed CLT parts nor adding
coherently past a constant, at init and at training gradient scale".
- **Computable**: at fixed (B, P, uses) the ratio |Z-dot part| / |CLT part| of the summed backward vector, as a limit scalar
  when the program is a TP (the Z-dot term is the explicit Onsager-type correction of the Master Theorem).
- **Uncomputable**: (i) "past a constant" = uniformity in B, P, uses (F1; DR table: "uniformity in B, P, uses is part of that
  half"); coherent addition of B equal terms gives ratio ~ sqrt(B) at every finite B with no contradiction at the computed B;
  (ii) the premise lives at finite n with Q = B*P*K retained queries: QUOTED A:702-711 the Lean bound needs "d_w >= 64 ln 9
  (1 + rho) cap / eps^2 ... unsatisfiable at realistic widths"; QUOTED A:731 P60c refutation past the query budget; the limit
  at fixed Q is not the object (X6); (iii) "Out of order a square W0 can cancel it or exceed 1 + rho (P51 6.1)" QUOTED A:731
  area: order-of-training dependent; (iv) "at training gradient scale": g trained depends on W0, TRAINED_RANDOM_BACKWARD_
  INDEPENDENCE "natural training kept it within [0.58, 3.6] (P60c 5d), unproved": a measured band, not a limit.
- Size (X10): B*P positions = hundreds of thousands of columns.
- Theory: delocalisation / non-concentration for the transposed product beyond fixed Q (the Q > n regime), a result that is
  not a TP-limit statement at all.

### 2.4 `PRODUCT_CHANGE_MOMENTS` (A:1246)
Text: "Each term of a product's change (da b, a db, da db) has mean square within constant factors of the product of its
factors' mean squares ... no change concentrated where the other factor is small, as a gate can do".
- **Computable**: at fixed k, B the ratios E[(da b)^2] / (E da^2 E b^2) as limit scalars, each an enclosure; upper bound is
  automatic (DR table), lower bound = enclosure excludes 0.
- **Uncomputable**: (i) exact zero by disjoint support: PROVED witness: b = relu(z), a = relu(-z + delta), da = 1[z < 0]*delta*xi
  at first order: da*b = 0 identically while E da^2 E b^2 > 0; the ratio is exactly 0 (a gate pair with complementary
  supports, which is what SwiGLU/gated attention generate). The enclosure for the ratio is [-e, e]. Decidable only
  structurally (support semiring, V3 item 1) which is theory, not computation. (ii) "within constant factors" quantified over
  every product in the graph: the constants multiply along depth (c^L), uniformity in L and in the batch-mean reading (A:1246
  "the mean over them is this assumption") is F1; DR: "Partial, fixed B only. Gates are O2 (open), so the main use is
  uncovered". (iii) The premise is about training-induced correlation (da correlated with b): the limit program sees the
  correlation, so it is computable at the given k, but "constants" must hold along the whole run (X5).
- Theory: nothing is "discharged" by D-2 here since gates are outside the analytic class (relu', top-k).

### 2.5 `NONCANCELLING_CHANGE_TERMS` (A:2134)
Text: terms "are pairwise nonnegatively correlated, so each is attained (`noncancel_sum`); a tie between anticorrelated terms
can cancel below it".
- **Computable**: for each pair (da b, a db), E[term_i term_j] at fixed k is a limit scalar. Certifying >= 0 needs > 0
  (enclosure) or structural independence.
- **Uncomputable**: (i) the claim is a *sign*, and covariance 0 (independent terms) or any structural zero is exactly the case an
  enclosure cannot certify as ">= 0" (X1); (ii) it ranges over all pairs of all `add_bound/mul_delta/gain_delta` sites,
  including K = depth residual summands (DR: "`noncancel_sum` serves residual stacks (K = depth) and sums over copies (batch),
  where it fails") - the pair count grows as L^2 (1770 at L = 60) and across B; (iii) PROVED anticorrelation exists: terms
  constrained to sum to zero have nonpositive pairwise covariances: cross-entropy chi_u = 1/V - e_l, sum over classes of c(l)
  = 0 (QUOTED V3:120 Thm O1.2); a batch-centred op (BatchNorm) likewise: sum_b d_b = 0. A sum with these terms cancels by
  construction. So the premise is *false* on classes of graphs; the computation can detect a negative pair at k <= 3 and
  refuse, a useful check, but a positive pass proves nothing beyond k <= 3, fixed B, L.
- Theory: a graph-structural criterion (no simplex-constrained or centred summands), i.e. exactly the support/sign semiring.

### 2.6 `TRAINED_ALIGNMENT` (O:62)
Text: "the step it is built by is not derived: it may grow with the width, so `Orders.fixed_point` is where the recurrence
stabilises and those orders hold from it only if the alignment is built by then".
- **Computable**: nothing about the premise's content. PROVED: the premise is about k(n) -> infinity; every fixed-k TP limit
  is the n -> infinity limit at fixed k, which reads the pre-alignment state at every k <= 3 (x_k = x_0 lambda^k with
  x_0 ~ n^-d -> 0 at fixed k). The limit calculator is the wrong side of the limit exchange; it cannot see growth of k with n.
  QUOTED O:100-102 (`linearized_logarithmic_onset`): "the conditional log-width coefficient; the crossing intercept is
  undetermined": onset ~ (deficit / log growth) * log n + intercept. The code itself says the intercept is undetermined, and
  the log coefficient is already a computed number of the right kind (log of the unstable eigenvalue of the GD Jacobian):
  that part is computable, the intercept and "built by the first update" are not.
- QUOTED RES:23 (O12 table): "O(1) interval ∋ 1: undetermined (proved undecidable from orders)"; O12.4 [N]: "an O(1) seed's
  position relative to eps0/2 is not decided by orders". Both are about O(1) constants, which a computation could in principle
  supply, but the ODE/Euler dynamics at k(n) ~ log n steps is a different object from a k <= 3 limit.
- Theory: the onset-window theorems (O12.1-6) are in n-exponent form; they are the right tool, not the TP limit calculator.

### 2.7 `INIT_NONATOMIC` (V3 "Stated / decided"; `INIT_NONATOMIC` text at V3:158-163)
Text: active-set gradient sums nonzero unless class balance "and for each step k the ratio rho_*(delta) is nonzero off the data
events listed ... aligned with probability at most 1 - nu(Z_ex) ... at least 1 - nu(Z)".
- **Computable**: for a *user-declared iid finite-support token law (pi, B, P_in)* the class-level masses in exact rationals
  (V3:25-26). At a given data point delta: the enclosure of c_{u,k}(delta).
- **Uncomputable**: (i) the engine does not take the data law (CLAUDE.md "theory-only"); worst case over data is exactly 0:
  QUOTED V3:136: embedding row "absent from the N = (k-1)*B*P_in training slots => zero", mass at least sum_j pi_j(1-pi_j)^N;
  V3:199 CE-A mass 1 - sum pi_j^2 (V = 2 readout-only). So "no atom" is FALSE for token data under every nondegenerate law;
  there is nothing to compute, the premise's contents are wrong without the data caveat. (ii) QUOTED V3:16-19: "neither t0
  nor C in p_k >= 1 - nu(Z) - C t is computable: print none"; continuous nu: "no uniform t0" (Ex 1.6, C = 2.4504 only under
  UNIFORM_MARGIN). Small lr is an interval t -> 0 (F1 limit); a computation at t = user's lr checks that t. (iii) fresh batches:
  an a.e.-in-delta statement; a point enclosure at one delta does not give nu(Z) = 0, and continuity in delta is needed for a
  neighbourhood. (iv) NA (Master Theorem identification) itself: X8.
- Theory: class-balance / support semiring (V3 item 1, 5); mass formulas.

### 2.8 `TRAINED_CLT` (C1-C6) and `RANDOM_LIMIT_ENVIRONMENT` (V3:32-43, 164-170)
- (C5) "n >> Q (Q = B*T*K)": F3, X6. (C6) fixed-fan-out output entering an O(1) map: the limit is a *random variable* Theta(xi).
  QUOTED V3:38: "exponents survive (quenched; attained iff P(Theta(xi) = 0) = 0)". X7: P(= 0) = 0 is not an enclosure;
  P(nonzero) is >= 1 - delta at best, and by the argument of X7 any continuous Theta with a zero admits no finite cover. For
  top-k routing: CE-T1 QUOTED CLT:261 "E = 8, k = 2: P(expert 1 selected) = 1/4 at every n; relative sd sqrt(3)": the limit is
  not concentrated; "nonzero" is a statement per environment cell; the cell count is C(E, k) (E = 256, k = 8: ~4*10^14) (X10).
- QUOTED V3:37: Theorem RE "CONDITIONAL on [H0], [H-T], [H-W] piecewise analytic, [H-N]; gaps: Lemma E1 needs J <= n
  independent queries, Lemma T omits transposed constraints": the TP limit identification is itself conditional, unrelated to
  computability.
- **Computable**: for a finite-dim xi (E router scores), the quenched limit Theta(xi) at a *given* xi sample (enclosure) and a
  confidence interval for P(Theta = 0) by a certified-sampling bound (probabilistic, not deterministic).
- Theory: piecewise-analyticity of Theta in xi (cell structure) so measure-zero follows from "not identically zero on any cell".

### 2.9 Further premises in spec v3 / DR
- `LOGIT_FIRST_ORDER` (V3 Stated): "for almost every draw, class balance (CB) holds and c_{u,k}(delta) != 0; false for token
  data when a decoupled read, weighted label balance, V = 2 opposing batches ... has positive probability": same as 2.7.
- `UNIFORM_MARGIN`, `SMALL_LR_SUPPORT`: densities at zero and constants C: uncomputable by V3's own words ("C not computed").
- `DECAY_TANGENT`: "assumed not identically zero and the decays off its zero set": a polynomial in decays; computable at a
  point (D-1) but sits on the tied ray of X1 and revokes parity certificates (V3 item 8, RES O3: "decay revokes parity zero
  certificates").
- `MEAN_K3_DATA`: "per label-ratio atom mu0 with a witness"; the all-ones witness fails at mu0 = beta2/beta1: an exact zero
  at a quotable constant (V3:111).
- `FROZEN_COLUMNS`, (RS), (AN), (J2): hypotheses of the limit, not values of it.
- DR section 4 `PRODUCT_CHANGE_MOMENTS` / gates: O2 open; AdamW-on-every-parameter at k >= 2 has no proved member (DR:75
  QUOTED "Consequence: AdamW on every parameter has no member at k >= 2"), so D-2 (analyticity) is unavailable for the
  most common optimizer; only D-1 remains, at fixed k.

## 3. Size (X10) (CONJECTURE: orders of magnitude, not measured)
- A TP limit scalar at step k is an expectation over Gaussians of all vectors created up to step k; for attention the
  columns number ~ B*P per tensor kind; with non-polynomial phi (softmax, gelu, silu) there is no closed form beyond the
  1- and 2-dimensional arc-cosine kernels. Certified quadrature in d dimensions costs ~ (1/e)^d; d = 5-6 is the practical
  limit; Monte Carlo yields probabilistic confidence, not a certificate.
- Depth 60: nested scalar recursions are fine (L scalars) only for deterministic-kernel layers; with trained cross-layer
  correlations (needed at k >= 2) the covariance matrix per layer is k x k but the Z-dot/Onsager terms couple all layers.
- Adam k = 3: the argument of sign/Adam at step 3 is a nonlinear function of (g1, g2, g3), each a function of earlier-step
  limit laws: nested integrals whose inner integrand is discontinuous (X8).
- MoE: C(E, k) router cells (see 2.8).

## 4. Table

| Premise | Computable part | Uncomputable part | Reason (witness) | Still needs theory |
|---|---|---|---|---|
| READOUT_COHERENCE_GENERIC | k <= 3 limit coefficient at (B, P, L, c0); enclosure != 0 | "stays" for all steps; tuning box; batch; finite n | F1 (heavy-ball zero at step 4, X5); F2/F3 (X3, X6); A:606 "where it vanishes" | sign argument or modulus over k and c; rate in n |
| MOMENTUM_NONCANCELLATION | leading coefficient at step <= 3 | all steps; Adam epsilon tie; Adam on all params k >= 2 | F1, F2 (X5 m_4 = 0); V3:67 tie at ord d_n = -1/2; DR:75 | history cancellation lemma; n^-1/2-scale correction at ties |
| SUMMED_BACKWARD_NONCANCELLATION | Z-dot/CLT ratio at fixed (B, P, uses) | uniformity in B, P, uses; Q >= n; order dependence; trained g | F1, F3 (A:731 P60c d^-2; CLT:87 Q >= 8192 > n <= 2048); size | delocalisation beyond fixed Q (not a TP-limit statement) |
| PRODUCT_CHANGE_MOMENTS | limit ratios at fixed k, B | exact zero by complementary support (gates); constants along depth, batch mean | F2 (b = relu(z), da = 1[z<0]xi gives ratio 0); F1 (c^L) | support semiring (theory); gate rules (O2 open) |
| NONCANCELLING_CHANGE_TERMS | each pair's covariance at fixed k, B | a sign over all pairs, sites, K = L terms; zero covariance | F2 (independent => exact 0, can't certify >= 0); F1 (L^2 pairs); anticorrelation exists (sum-to-zero, V3:120) | graph-structural criterion (no simplex/centred summands) |
| TRAINED_ALIGNMENT | log-growth coefficient of the linearised onset (O:100) | k(n) -> infinity; intercept; O(1) seed position | F1: wrong side of the limit exchange; O:102 "intercept undetermined" | O12 window theorems in exponent form |
| INIT_NONATOMIC | exact class masses for a declared iid finite law; enclosure of c_{u,k}(delta) at a point | nu(Z) = 0 over continuous data; t0, C; uniform in t -> 0; NA of the limit law | F4/F2: positive-mass exact zeros (V3:136, 199); V3:16-19 "print none" | class-balance/support certificates; per-pattern decision |
| TRAINED_CLT (C5, n >> Q) | none at finite n | the premise | F3: Q > n in release (CLT:87); A:731 | non-asymptotic Q ~ n theory |
| RANDOM_LIMIT_ENVIRONMENT / (C6) | Theta(xi) at a sampled xi; certified-sampling confidence | P(Theta = 0) = 0; C(E,k) cells; n^-1/2 fluctuation (Theorem RE conditional) | F4 (X7), F2, size; V3:37 | piecewise-analytic cell structure; RE hypotheses |
| Lion/sign no-atom (IN_LAW_ALIGNMENT) | atom mass arccos(rho)/pi at a given rho | "no atom" and uniformity in eps~ | F2/F4 (V3:76: mass not uniform in eps~) | NA proof for the arg law; eps-uniform control |
| LOGIT_FIRST_ORDER / DECAY_TANGENT / MEAN_K3_DATA | polynomial value at a point | a.e. in data / decays; tied-ray default constants | F2 (tied ray: RES:38; all-ones witness at mu0 = beta2/beta1) | Lemma-G-style Fubini + data certificates |
| Finite-width identification (T1a Thm C + NA) | nothing (hypotheses) | rate in n; NA | F3, X8 (DR section 4, "Tier 1 + NA, NA unproved for kernel reads") | Master Theorem with rates for non-pseudo-Lipschitz maps |

## 5. Bottom line (adversary)
The proposal is sound as D-1: "at fixed (k <= 3, B, P, L, V, c0), the limit scalar is certified nonzero" (a decided check that
refuses on straddle). It cannot discharge: (a) any all-steps or any-axis-uniform statement (X4, X5); (b) exact zeros, ties and
atoms (X1, X8) - these are decided only by structure (support, parity, class balance), i.e. the theory the proposal wants to
avoid; (c) the finite-width reading (X6); (d) probabilistic/a.e. statements without analyticity theory (X7). The honest framing
is "computed check at stated (k, B, P, L, c) with a structural-zero pre-pass", never "premise discharged".
