# A1: design of a premise-check system (compute the TP limit quantity with certified bounds), and where it stops
Read-only; nothing run. Labels: QUOTED (path:line), PROVED (argument given here), CONJECTURE (estimate, not shown), ESTIMATED
(release-model numbers I could not read off a config). Inputs: PLAN, I1, I2, M, T, D, X (this directory) and
`../generic_dichotomy_r2/RESULT.md` (unrefereed). I use their quotes as given; I did not re-derive their audits.
Fresh reads: `origin/master` `experiments/release/sweep.py`, `experiments/demos/PROTOCOL.md`, `experiments/models/*`, `assumptions.py`, `onset.py:62`, `P452/T3.md`.

## 0. Answer in five lines

1. A premise check is computable and sound as a POINT certificate: "at traced shape S_c, constants c0, data object D, step k <= 3,
   the limit scalar N is in [lo,hi], 0 not in it" (or structurally 0, or UNDETERMINED with a reason). Theory-only compatible.
2. It reaches only a small check shape (token slots M_c = B_c*P_c <= ~3 deterministically). The release shapes have M = 2.6e5
   (run) or 32-512 (trace). Step >= 2 under feature learning does couple every earlier-batch token: dimension ~ M*k (SGD/Muon)
   or 2*M*k (Adam). No deterministic enclosure reaches it; only (a) exact class factorisation for token-wise layers and
   (b) a randomized tier (dimension-free, failure probability delta) reach the trace shape, and the latter is a weaker credit kind.
3. The release regime (M = 2.6e5 >> n <= 2048) is not the fixed-M, n -> infinity regime the Master Theorem limit describes
   (X6: "the release has Q >= 8192 against n <= 2048"), so even a perfect release-shape computation would not be the premise.
4. Every premise keeps its uniformity / sign-over-axes / k(n) / rate part Stated, reworded to name what was checked. No premise
   is discharged. What is gained: refutation (certified negative covariance, certified structural zero), later steps at one
   sample (k = 2, 3, "not covered" today), a zero-free radius around c0.
5. Verdict (section 7): a useful certified *refuter and local witness*, not a premise remover; do it at small scale first.

## 1. The object computed

**PremiseCheck(P, G, c0, O, D, S_c, K, q) -> Verdict.**
- P: premise id with its sites (from `Stated`/`condition`, e.g. the `readouts` dict of `readout_coherence`).
- G: the traced graph and derivation (exponents resolved), re-traced at the check shape S_c = (B_c, P_c, fixed dims). A
  Stated site is tied to its quantity by a per-premise *functional* q (the I1/I2 inventory):
  READOUT: K(c) = E[zeta(phi(h') - phi(h))]; SUMMED_BACKWARD: R(S) = E[(sum_s Zhat_s+Zdot_s)^2]/E[(sum_s Zhat_s)^2];
  PRODUCT_CHANGE: r_T = E[T^2]/(E[da^2]E[b^2]); NONCANCELLING: M_ij = E[T_i T_j] (sign); MOMENTUM: E[(sum_l h_l Gamma_l)^2];
  TRAINED_ALIGNMENT: rho_k = E[AB]/(|A||B|) for k <= k_max.
- c0: the user's O(1) base constants as exact rationals (inits, group lr ratios, betas, eps ratio, wd), after the engine's gauge.
- O: optimizer descriptor (`calculus`); D: data object (section 2); k <= K = 3.
- Output: NONZERO([lo,hi]); ZERO(cert); for sign premises POSITIVE / NEGATIVE([lo,hi]); UNDETERMINED(reason), with
  reason in {STRADDLE (enclosure contains 0, no structural zero), DIM (over budget), OUT_OF_CLASS (primitive has no enclosure
  rule: correlated softmax P > 4, ties, top-k), ATOM (Var = 0 or a tie: convention-dependent), RANK (singular Gram: polar factor
  discontinuous), FLOAT_FLOOR, CORE_UNAVAILABLE (conservative path, stated as today), NOT_A_LIMIT_VALUE (k(n), rate)}.

**Representation: a Moment DAG over finitely many Gaussian source families (PROVED structure from the Master Theorem form; T A4
count is CONJECTURE).**
- Sources: per matrix W, the forward family {W0 x_{t,m}} and backward family {W0^T g_{t,m}} (independent of each other and
  of other matrices: `gaussian.py:14-17` as quoted in T). Jointly Gaussian; covariance entries are *kernels*, themselves DAG
  outputs at earlier stages (a recursion in layer and step, as `tp/` does by Gram of particles, but exact).
- Nodes: pointwise maps (the per-primitive limit rule: 44 `limit` rules exist for `tp/`; they must be re-expressed as symbolic
  maps, T A4 items 1-2); Z-dot nodes (Stein derivative expectations; E[g'] is again an expectation node); update nodes.
- Premise value = one expectation node. Kernels and q are the only integrals; everything else is exact rational / interval algebra.
- Generation: one rule per primitive and per transform, written once in `rulelang` (generated into `Rules/Gen.lean`), so the
  Lean model and the Python DAG share a source (CLAUDE.md "single source", "no special cases").

**Kernel-level vs coordinate-level (PROVED from the update forms quoted by T, `updates.py:1-25`).**
- Kernel level (SGD, momentum SGD, Muon, any update lying in the span of the M(k) outer products delta x^T with a polynomial /
  polar-of-Gram coefficient matrix): Delta W x' = sum_m delta_m (kernel(m,x')). Kernels are deterministic M x M Grams (LLN).
  Coordinate variables are explicit functions of the sources: pre-activation h' = z' + sum_m c_m phi'(z_m) w_m, with
  *given the gates phi'(z_m)* the w-sum Gaussian. Muon: polar(delta X^T) = U_d polar(R_d R_x^T) U_x^T, a matrix function of
  the Gram limits (exact for the executed quintic; rank-deficient Gram: RANK).
- Coordinate level (Adam, sign, Lion, eps-relative): Delta W_ij = psi(G_1,ij..G_k,ij), G_t,ij = sum_m delta^t_{m,i} x^t_{m,j}.
  Coordinate i's variable is Phi(delta_i) = E_j[psi(delta_i . x_j) x'_j]: an outer integral over delta_i (gates + w) nested
  over an inner one over x_j. Must be evaluated nested; no kernel shortcut except psi linear (SGD) or x_j Gaussian (closed form
  by Stein, only a linear first layer).

**Enclosure per primitive (from M).** Closed form / endpoint-monotone (relu, sign, step kernels: arcsin/arccos/sqrt/pi; orthant r <= 3;
depth-L pairwise recursion costs d^2 L, no wrapping since relu/sign kernels are entrywise monotone); trapezoid on an analytic strip
(tanh, sigmoid, SiLU, GELU, softplus; node count (T ln(2M/eps) sigma_f/(pi a))^r: r = 4, eps 1e-6: 5e4; 1e-12: 3e6); Price path for
orthants r = 4..6 (CONJECTURE: ~1e5 at r = 6); softmax and CE by the existing `softmax_moments` (i.i.d. keys, independent of P); RMSNorm a
deterministic moment ratio (exact ratio of enclosures); Adam k = 1 by splitting at g = 0 then nested Gauss-Legendre (n^2);
polar/Muon by ball arithmetic. Per-layer error propagates through kernels only (telescoping bound, M section 5); residual
stacks with alpha = 1/2 inflate by e^{c sqrt L} (~2e3 at L = 60, so 1e-12 per layer still decides 1e-7 margins).

**Exact zeros: the parity ledger (PROVED, M 4.1).** If a linear T with T C T^T = C and f(T Z) = -f(Z), then E f = 0.
Flips D = diag(+-1) need C_ij = 0 for oppositely flipped pairs: *structural* zeros (independent families, orthogonal inputs,
disjoint supports). This is `Parity`, `par_merge`, `odd_product`, `zdot_parity` in `tp/series.py` and the core's `Support`
(C2 character-support certificate over GF(2)^P, `Core/Support.lean`). Policy: ZERO only from the ledger / Stein rewrite /
exact rational polynomial identity (Wick); never from an enclosure straddling 0. Rewrite *before* enclosing (a cancellation of two
quadratures cannot be decided). Cancelling sums that the ledger misses (X1: `<chi,w2> = -8/3` cancelling `Var_U(2w) = 8/3`) end as
STRADDLE; that is correct and visible, not a failure of soundness.

**Non-finite parts (the report, not a number).** Each premise is rewritten as `checked part (decided here) + residual Stated`:
- uniformity in B, P, uses, depth, tuning box beyond the certified radius, all steps > K, k(n), finite-n rate, "bounded away
  from zero in n" (F3), "within constant factors" along depth, `P(Theta = 0) = 0` (F4), NA of the limit law.
- Template: `Stated(<name>, "checked: N_k(c0, D) in [lo,hi] for k <= K at (B_c,P_c) (certificate <digest>); not checked: <U list>")`.
  The SHA of the certificate joins the premise-list digest the core already records.

## 2. The data object (pick and justify; from D)

Pick a three-layer object, in this order of authority:
1. **Symbolic exact-zero report (default, no data law).** Per cell the certified exact-zero predicates (unseen read token, decoupled
   read, label balance when V | (k-1)BT, V = 2 opposing batches, constant-kernel sign parity at odd k, antipodal pair) and the
   certified-nonzero classes (D section 4: kernel positivity at k = 2, B*T = 1; sign-pattern Gram minors). Source: V3:20-29
   (QUOTED in D). It is what theory-only can say with no data; it never says "a.e.".
2. **The check batch as a finite law (the engine's number-producing object).** The user *declares* the tuple delta_0 = (batch_1..
   batch_{k-1}, read) (a fixed-length token/label pattern, or a generic pattern such as "all M_c tokens distinct"), as an input in the
   same class as the graph (D Q1: declared, never estimated, changes no coefficient, labelled "at this tuple"). Why this one:
   (i) it is what a deterministic enclosure needs: P452 T3 Lemma 1.1 (QUOTED, `T3.md:26-28`): "For each delta, omega -> Phi_n(omega,
   delta) is the quantity of a program P_delta in P450's class ... with kB + r inputs as n-independent constants" - so a fixed
   delta is exactly a TP program; (ii) the tuple must be the *whole* data tuple of P_delta, not one batch repeated (D Q2: a
   fixed batch repeated is not the FB program, REF section 1).
3. **Optional declared iid finite-support law (pi, B_c, P_in), exact class masses (D 5.2).** N depends on delta only through the
   coincidence partition and label partition (Thm O1.2 / O8.2, QUOTED RES:126,183), <= Bell(M) patterns, independent of V.
   Run the check on every pattern (M <= 10, ~1e5 evals) and report certified masses: aligned with probability in [lo, hi]
   (exact rationals). This is the only way to turn the check into a statement about *fresh* batches (section 3, S3).
   Non-iid corpora (causal attention reads a prefix: the Gram law is not a function of the partition): no number (V3:28-29).
Reject: Monte-Carlo mass bounds (probabilistic, needs sampling nu) and worst-case-over-laws (inf over laws is 0 once any zero datum
exists: kept as the "any zero pattern" flag of layer 1). The analytic-piece witness (nu << Lebesgue) only as a labelled premise, never for tokens.

## 3. Soundness (what a verdict implies)

Named premises the verdict rests on:
- (MT) Master-Theorem identification at the program P_delta: the finite-width scaled quantity Q_n(c0,delta) converges *in probability*
  to N(c0,delta) as n -> infinity at fixed (k, B_c, P_c, L, V, dims). Source: P450 T1a Thm C (Tier 1) plus NA (no atom at the
  discontinuities); NA is "unproved for kernel reads" (DR section 4, QUOTED in X). Lean has TP master theorems "convergence in
  probability for Gaussian weights, no rate", nothing after training (`docs/formalization.md:2209`, QUOTED in T).
- (REP) the DAG evaluator computes that limit: each primitive's limit rule and each transform's update node is the TP limit.
  New correctness obligation; today's tp/ rules share code with the engine ("a consistency check of two engine paths, not an
  independent reference", `tp/__init__.py:3-4`, QUOTED in T). Needs an independent source: the rulelang rule and
  differential tests against finite-width torch (the existing primcheck pattern), listed, not hidden.
- (ENC) enclosure correctness: verified core (section 5) or the Stated "enclosure code correct".
- (DATA) delta_0 is as declared; the law is declared; both are printed with the verdict.

**S1 (point certificate, PROVED given MT, REP, ENC).** Verdict NONZERO with lo > 0 (or hi < 0) implies N(c0,delta_0) in [lo,hi];
by (MT), for every eps > 0, P(|Q_n| > lo - eps) -> 1 as n -> infinity, in the check shape and fixed (k, L, V).
**S2 (box and radius, PROVED).** (a) Interval evaluation over a real box Bx of constants (monotone / interval extension) gives
the same conclusion for every c in Bx, pointwise in c (MT per c; uniformity in c over Bx is not given by MT, state it). No complex
analysis is needed, and it is stronger than r2 5.4 where it is affordable: cost grows with box width (dependency, subdivision),
feasible for q <= 2-3 constants varied jointly, not the ~10 of the full group-lr / init vector. (b) When only the value at c0 and a
holomorphic bound are available: r2 5.4 (QUOTED, RESULT.md section 2): "If |N| <= M on Delta(c0,R), N has no zero in the open
polydisc of radius R|N(c0)|/M. Sharp"; 6.1b: "One value a = N(c0) plus (R,M) certifies the radius r iff |a| > Mr/R"; 6.1a: "no finite
jet data at points other than c0 certifies N(c0) != 0". (c) FP (RESULT.md section 2): "If N = A.E[F^2] with F jointly continuous
in (c,x) and F(c0,.) not 0, then Z(N) = Z(A) near c0" - for every premise already a quadratic form (MOMENTUM sum, SUMMED_BACKWARD
numerator, PRODUCT_CHANGE E[T^2], NONCANCELLING E[(sum T)^2]) the check at c0 (E[F^2] > 0) plus FP transports the verdict to a
neighbourhood *with the zero set of the explicit prefactor A*, a rational-polynomial question decided exactly; the radius is then
the continuity modulus, which (a) or (b) bounds. Does this cover the tuning neighbourhood? Only if the user declares the box
(the engine reports the certified radius; tuned c* is a user input, not an engine product), and only up to q ~ 3 jointly.
**S3 (fixed vs fresh batch).** Pointwise in delta_0 only (T3 Prop 1.2a, QUOTED in D: "(LA) holds unconditionally iff nu(x = 0) =
0"). Lifting to fresh batches: (i) finite support, N a function of the coincidence pattern: check every pattern of positive mass
=> P_nu(|Q_n| > lo - eps) -> 1 by finite union (dominated convergence over finitely many atoms): this is T3 Prop 4.1 QUOTED: "a
certificate whose soundness proof uses only 'a program in P450's class with n-independent constants' stays sound under FB if its
premises hold at P_delta for nu-a.e. delta"; "Premises holding only on a data event F give rho_k -> 0 on F: a data-probability, not
K_S = empty" (T3:376-379). So uncertified patterns are reported with their mass, never absorbed. (ii) continuous nu: the witness lemma
only with analytic cell + nu << Lebesgue (stated law-class premise).
**What a NONZERO verdict does NOT imply (PROVED by witness, X):** other c (heavy-ball: e_1..e_3 != 0, e_4 = 0, X5) outside the box;
other B or P (a batch-centred sum vanishes while each term is nonzero, X4); steps > K; finite n without a modulus (X6: a limit 1
coexists with measured finite-n gain d^-2 past the query budget); uniform-in-eps for sign/Lion (V3:76); other data patterns;
"a.e." anything. It does not imply the premise's text; it implies the premise's fixed-(k,B_c,P_c,c0,delta_0) slice.
A NEGATIVE / ZERO verdict (refutation) is *stronger*: it holds without MT's NA only where the zero is structural (ZERO needs
(REP) and the ledger, not an enclosure).

## 4. Scale: cost per release model

**Dimension at step k (the critical question; answer: yes, coupled to every earlier token, no general reduction).**
Let M = B*P token slots per update batch; k = number of updates applied before the evaluated quantity.
- Derivation (PROVED from section 1): after update s, coordinate i's variable contains the sum over every token m' of batch s of
  gate(z_{m',i}) w_{m',i} weighted by kernel(m', .). The kernels are scalars; the gates and w's are per-token sources. Given the
  gates the w-sum is Gaussian, so w collapses to 1 dimension per read; the M gates (relu: 2^M cell pattern; smooth phi: M reals)
  do not. SGD / Muon: D ~ k*M + O(1). Adam: delta_i (M) outer, x_j (M) inner, per batch of the history: D ~ 2*M*k (M's count).
- Numbers (D = integration dimension of the premise expectation; "det" = deterministic tensor quadrature, n ~ 30 per dim):

  | shape | M | SGD/Muon k=1,2,3 | Adam k=1,2,3 | det feasible? |
  |---|---|---|---|---|
  | check shape B_c=P_c=1 | 1 | 3, 4, 5 | 2, 4, 6 | SGD all; Adam k<=2 (1e6 nodes); k=3 is 7e8 (no) |
  | check shape M_c=2 | 2 | 4, 6, 8 | 4, 8, 12 | SGD k=1,2 (relu: orthants); Adam k=1 only |
  | Llama trace (TRACE_SEQ = 32, `predictions.py:45`) | 32 | 33, 65, 97 | 64, 128, 192 | none |
  | V4.1 trace (512, `release_models.py` V41_TRACE_SEQ) | 512 | 513 .. 1.5e3 | 1.0e3, 2.0e3, 3.1e3 | none |
  | release run (256 seqs x 1024; P stage 128) | 2.6e5 (1.3e5) | 2.6e5 .. 7.9e5 | 5.2e5, 1.0e6, 1.6e6 | none |
  Deterministic budget is D <= ~5-6 (M section 7: "r <= 4 (r = 5 at sigma_f ~ 1, eps 1e-6) after reduction").
- Reductions, honestly:
  1. **Kernel-level SGD/Muon: closed forms for the kernel recursion, but not for the premise expectation.** The M x M kernels are
     deterministic (LLN) and for relu / sign they are pairwise closed forms (d^2 L, no wrapping). The premise expectation at k >= 1
     still integrates the gate vector. Dimension reduction is not free here.
  2. **Exact class factorisation (works, narrowly).** If cross-token Grams are exactly block diagonal (distinct tokens at the
     embedding of an iid-row untied init, token-wise MLP stack, no attention coupling), then the gates are independent across tokens
     and the w-sum is a sum of independent terms: E[F(sum_m a_m)] = 1-D integral by the M-fold power of the 1-token characteristic
     function (Gil-Pelaez), cost independent of M, M-fold multiplicity per coincidence class. This is exactly D's coincidence-
     partition structure (RES:183) and gives a release-shape result for token-wise parts. It fails at attention (softmax over P
     positions with correlated scores: cost n^P) and at any shared coordinate (BOS, positional table, tied rows).
  3. **Smaller "check batch".** A *different program*; the premise's content (sum over B, P, uses; "within constant factors") is
     uniform in S, so S_c does not decide it (it is the U-part). Valid and useful at M_c <= 3 for what it is.
  4. **B*P -> infinity population limit.** Replaces the n -> infinity-at-fixed-M limit by M -> infinity first. For tokens with
     weak coupling a CLT/LLN over tokens gives a Gaussian conditional sum with Gaussian-Poincare variance control
     (Var f <= ||C||_op E|grad f|^2, dimension-free, rigorous) - but it needs the M x M Gram's operator norm (2.6e5^2 = 6.9e10
     entries, structured/low-rank or declared law only) and E3 Thm 2 proves the B -> infinity limit only for M1 (finite support).
     CONJECTURE; stays a research item, not part of the check.
  5. **Low-rank structure of the Gram.** No general guarantee; with M >> n (release) G = delta X^T is full rank n, not low rank.
  6. **Randomized, dimension-free, failure probability delta (the checker's own coins).**
     Compatibility with the rules, candidly: it uses no data and no training, so "theory-only" in letter ("never from a training run,
     sweep or fitted constant"). It conflicts with the standard the engine set itself: soundness-critical deciders are written once
     in verified Lean ("no Python twin", "certified derivations"), and O17 ("fixed-seed Monte Carlo on the coefficient path goes",
     `docs/todo.md:219` as quoted in T). A fixed seed's claim "this sample mean is within t" is a probabilistic fact the Lean
     checker cannot verify; it can only re-check the arithmetic given the seed. Proposal: allow it as a distinct credit kind
     SAMPLED_NONZERO(delta, margin t, PRNG assumption Stated) that never changes certified credit and is printed as such; the
     premise stays Stated. Needs an a priori range or sub-Gaussian tail bound of the integrand and Lipschitz constants (derivative
     bounds per primitive) to propagate the Gram errors across steps.
     Cost: Hoeffding at delta = 1e-9, N = 1e7 draws gives t ~ 3e-3 times the integrand range; each draw costs O(M^2) for the
     Gram factor plus the DAG evaluation. Trace shape M = 32-512: ~1e12 flops (hours on one GPU; Adam's nested inner needs a
     U-statistic bound, ~10-100x). Release shape: the Gram alone is 6.9e10 entries; no.
  So at step >= 2 with coupled tokens the honest status is: deterministic only at M_c <= 2-3; randomized to M ~ 500; nothing at release M.

**Per release model** (premises ESTIMATED from the primitives each model uses (`assumes =` in `primitives/*.py`), not read from
`known_misses` or goldens; optimizer: AdamW on every parameter per `experiments/demos/PROTOCOL.md:62-65`, beta (0.9,0.95), eps 1e-8, wd).

| | dense Llama | DeepSeek-V4.1-Flash proxy | Kimi K3 (reduced) |
|---|---|---|---|
| shape | width 256-2048, depth 4 (demo) / 8 (proxy 512), head_dim 64, vocab 50304, seq 1024, SwiGLU 11d/4, qk RMSNorm, untied | width 512, depth 2 (`PROTOCOL["proxy"]`), 8 experts, head_dim 16, window 8, topk 4/8, mHC + Sinkhorn, indexer top-k, MoE | 3 KDA + 1 gated-MLA per block, HEAD_DIM 16, KV_RANK 16, LatentMoE top-k, SiTU-GLU, depth read (attnres) |
| tokens/step | 2.6e5 (256 x 1024) | 1.3e5 (P stage, B=128) .. 2.6e5; trace 512 x 1 | demo plan: same widths, data, tokens (PROTOCOL.md:40-41) |
| optimizer | AdamW | AdamW | AdamW per plan (per-head Muon declared in `kimi.py`; CONJECTURE: not used here) |
| premises (estimated) | READOUT_COHERENCE_GENERIC, SUMMED_BACKWARD (every linear sums over B,P), MOMENTUM (beta1 .9), PRODUCT_CHANGE (SwiGLU `mul`, `attend`), NONCANCELLING (every residual add, depth 4-8 summands), TRAINED_ALIGNMENT (value sums) | same plus routing atoms (RANDOM_LIMIT_ENVIRONMENT; C(E,k) cells, X 2.8), hyper-residual PRODUCT_CHANGE, top-k ties (ATOM) | same plus scan memory sums (ATTAINED_MEMORY_SUM), depth-read pseudo-query (no derived P_eff, findings 2026-12-01), gates (PRODUCT_CHANGE exact zeros, X 2.4) |
| Gaussian sources/coordinate (T count c_m L (2k+1) M) | c_m = 7: 28 (L=4) / 56 (L=8) x (3,5,7) x M: 84/140/196 at M=1 (L=4) | c_m ~ 8-10 incl. experts: ~40-50 at L=2, M=1: 120/200/280 (ESTIMATED) | per block 4+ mixers x L... ESTIMATED ~100-300 at M=1 |
| integration dim per site (Adam, k=1,2,3) | M_c=1: 2/4/6; trace 64/128/192; release 5e5..1.6e6 | M_c=1: same + (E-1) router orthant (+7 at E=8) ; trace 1e3-3e3 | M_c=1: same + scan state 16x16 (256 coords sequential); trace ~1e3-3e3 |
| attention | P-dim softmax over correlated scores; d_head=64 gives 128 Gaussians/position/head: no det enclosure for P>4 | sparse attn with top-k: argmax -> orthant of differences, ties (repeated tokens) are conventions | KDA delta rule: P-step recurrence, state size fixed; MLA latent |
| deterministic check feasible | B_c=P_c=1 (no attention coupling), SGD k<=3, Adam k<=2 | B_c=P_c=1, routers at E<=4 | B_c=P_c=1, scan length 1 |
| randomized tier | trace shape (M = 32) k <= 3 feasible (hours), release shape no | trace M=512 borderline | trace M ~ 32-512 borderline |

Depth: cost linear in L (per-layer kernel problems, M section 5), Lipschitz inflation e^{c sqrt L} at alpha = 1/2; L = 2-8 harmless; attention
over P needs a structured norm per primitive (rule obligation). Width does not enter the cost. V = 50304 and E = 8 are finite multiplicities.

## 5. Lean composition (T's options)

- **Today (CONJECTURE on size, facts from T):** `Proofs/Coefficients/Check.lean` already is a Lean-checked interval decider with atoms
  `sqrt`, `gauss m`, `cdf m`, `arctan`, `pi` ("Adding an atom kind = one constructor, one `atomOk` case, one soundness lemma"),
  covering step 0 and onset step 1 own-update, one sample one position; its docstring lists "onset steps >= 2 (the TP training
  limit)" as not certified. Since arcsin x = arctan(x/sqrt(1-x^2)), the relu / sign / orthant r <= 3 closed forms (section 1) are
  expressible in the *existing* atoms: first target, S-M (move from the Mathlib-side `decide +kernel` to the native core, as T notes).
- **Core extension (option (i) light):** a native op `premise.check` taking the DAG (text protocol like `Core/Api.lean`), exact
  `Rat`/dyadic balls; checker re-evaluates, so the quadrature is the verified code. Needs: transcendental interval functions with
  series remainders (CdfCheck template), a DAG IR with a soundness theorem against Mathlib `gaussianReal` expectations.
- **Witness route (option (ii)) for smooth atoms, d <= 3:** untrusted oracle (Arb or float64) proposes Cholesky L (checked by
  multiplication), polynomial p of degree D, remainder bound, tail constant; Lean computes E[p(Z)] exactly by Isserlis/Wick in `Rat`
  and checks remainder + tail. Mathlib lacks: Isserlis/Wick, explicit Gaussian tail (Chernoff from `mgf_gaussianReal` is two lines),
  exponential-rate trapezoid (Trefethen-Weideman Thm 5.1 needs Poisson + contour shift: heavy); present: Taylor remainders,
  `exp_bound`, `trapezoidal_error_le_of_c2` (O(h^2) only), Poisson `tsum_exp_neg_mul_int_sq`. Do the Taylor-cell version first.
  Size: M for one atom, L for the library at d <= 3, XL for multi-step generic (the DAG IR is the missing piece, T A4).
- **Zero side:** `Core/Support.lean` already is the exact-zero decider (parity); wire the ledger to the DAG's source parities.
- **What Lean cannot certify:** (MT) (no rate, nothing after training), (REP) (the rule-vs-torch boundary: differential tests),
  and the PRNG tier. The theorem Lean proves is `check dag c d = true -> value(dag,c,d) in [lo,hi] and 0 not in it`, with the
  bridge to finite width a Stated (MT)+(REP) conjunction, honest about the same boundary the other primitives have.
- Option (iii) unverified Python only as the oracle proposing certificate data, never deciding (it would be the forbidden twin). Without the core: CORE_UNAVAILABLE, stated.

## 6. Deletion list (what becomes unnecessary, what stays)

Becomes unnecessary (or collapses to this check) **at the checked slice**:
- the *evidence* role of "READOUT_COHERENCE_GENERIC for generic constants" at k = 1-3 one sample / one position: replaced by
  NONZERO at c0 (or a refusal); the "seeded grid test" `tests/test_readout_coherence.py` becomes a validation of the check, not
  the premise's only support. The text "assumed for generic base constants only" can name c0.
- theorem chases whose only purpose is an a.e.-in-c nonvanishing statement *for use at the user's constants* on cells where the
  check applies (r2 3(b): "no data away from c0 certifies N(c0)" - the a.e. theorem never gave c0; the check does). Per-cell dichotomy
  proofs for the small cells of r2 section 4 stop being on the critical path for premise reporting.
- spec v3 Task 5 certificate checkers over small Gram minors / kernel-sign certificates (k = 2, B*T = 1): implement as compute
  checks (same objects), not new theorem programs; the class-level mass formulas (O8.3a) stay, as the data layer.
- wall lists: not needed for decisions at c0 (a verdict is local), only for explaining a STRADDLE.
- refutation machinery: "negative pair covariance" / "gate pair with complementary support" detectors (X 2.4, 2.5) become checks.
Stays (theory still needed, not replaceable at scale):
- everything in the U-parts: uniformity in B, P, uses, depth (X4), all-steps (X5), k(n) onset windows (O12; `TRAINED_ALIGNMENT` is the wrong
  side of the limit exchange, X 2.6), finite-n rate and Q > n (X6), NA, TRAINED_CLT (C5), RANDOM_LIMIT_ENVIRONMENT (X7), data-law masses
  (INIT_NONATOMIC beyond declared finite law), UNIFORM_MARGIN / SMALL_LR_SUPPORT constants.
- the dichotomy results for *release-shape* statements and for all (k,B,P,L) at once (countable union, r2 E3 Lemma 1): the check
  is per slice; the a.e. theorem is all slices for a.e. c. Open cells (i)-(viii) of r2 section 0 are not shrunk by compute at
  release dimension (Adam shared-coordinate rows at B_eff >= 2: dimension >= 4).
- the bridge (MT)+(REP) and P450 T1a Thm C: the check depends on them, does not replace them.

## 7. Verdict

**Does it work?** As a point/box certifier at small check shape: yes, and it is sound under the named premises (S1-S3).
As a replacement of the premises: no. The reasons, exactly:
1. *Scale.* The premises are uncertain exactly where the dimension is large: B, P >= 2 (sums over tokens), AdamW at k >= 2
   (no proved analytic member, DR:75), attention over P positions. The check is feasible exactly where the existing text already
   says the premise is covered ("one sample at one position ... assumed at every base constant"). New ground it does cover:
   k = 2, 3 at one sample, SGD/Muon M <= 2-3, token-wise exact factorisation, and certified refutations.
2. *Regime.* At M = 2.6e5 >> n the fixed-M, n -> infinity Master Theorem limit is not the release regime; a release-shape limit
   computation (if it were possible) would still not be the premise (X6).
3. *One-sidedness.* Only NONZERO/NEGATIVE are decided by enclosure; ZERO only structurally; ties/atoms/convention are UNDETERMINED
   (X1, X8). Generic constants on tied rays (defaults are tied) are exactly where this bites.
4. *Locality.* c0 or a declared box only (X3): the tuning step moves c; the check must be re-run, cheaply, at tuned c*.
5. *Credit.* The deterministic tier reaches Lean credit only with real work (DAG IR, Wick, transcendental atoms); the randomized tier
   is a lower credit kind or a violation of the verified-core rule.
**Candid recommendation.** Build in this order, each step useful alone: (a) the exact-zero + sign-refutation report from the ledger and
the quadratic-form premises (cheap, decides ZERO / NEGATIVE, finds false premises; no quadrature); (b) the closed-form relu/sign/
orthant kernels in the existing atom language at B_c = P_c = 1, k <= 3 for SGD / Muon, k <= 2 for Adam; (c) the declared-finite-law
class masses over coincidence patterns; (d) only then analytic-strip quadrature and the randomized tier. Keep every premise's U-part
Stated and reword it; do not remove premises, delete theorem chases only on the cells in section 6 that the checker actually covers.
Unresolved: whether to permit the randomized tier (owner call, section 4.6); whether the Gram of an attention layer at P_c = 2-3 is
the "same program" for the premise (CONJECTURE: structural cancellations are shape-independent, not proved).
