# A2: design of a computed premise check (limit quantity at user constants, k <= 3), and where it stops
Read-only; nothing run. Marks: QUOTED (path:line), PROVED (argument given here), CONJECTURE. "u" = number of applied updates
(step k reads theta_{k-1}, so u = k-1; QUOTED `PA:results/specs/p450_followups_v3.md:0` "step k reads theta_{k-1}").
Abbrev: A = `origin/master:tensor_engine/assumptions.py`; PA = `origin/pro-answers`; T3 = `PA:results/pro_answers/P452/T3.md`;
RR = `results/research/generic_dichotomy_r2/RESULT.md`; inputs I1, I2, M, T, D, X in this directory.
## 0. Thesis (candid, short)
1. A premise whose finite part is "a TP limit scalar is nonzero" is decidable at the user's constants by an existential
   (witness-box) certificate whose top-level cost is one interval evaluation, not an integral; the cost sits in the scalar
   coefficient nodes (Gram, Z-dot), which are low-dimensional only for u = 0, first-order SGD, Muon, small cells.
2. The check can never discharge a premise: all-steps, k(n), finite-n rate, B/P/L uniformity, data-law masses and exact ties
   stay Stated. It narrows each premise to a named residual and certifies the user's constants (a constants BOX) on the rest.
3. The user's own batch is not a usable object (M = 1.3e5..5e5 tokens; release n <= 2048, so even the limit at that M is the wrong
   limit: v3 §C "Q >> n (top)"). The object is a pattern CLASS with n-body type reduction (§4.3).
## 1. Design
### 1.1 What a check is
`check(site, quantity, scope) -> Verdict`. Inputs, all engine-side (no data values, no run):
- `site`: a rule instance (the rule that `assumes` the premise, as `provenance` records it) plus the traced graph;
- `scope = (C, k_max, pattern, L_axis)`: C a box of base constants (default the point c0; user may declare a tuning box),
  k_max <= 3, `pattern` a data-class descriptor (§2), depth/heads fixed at the traced values;
- optimizer descriptor and its constants (betas, eps, decay) are part of C.
Outputs (closed enum, never a bool):
- `NONZERO(lo, scope)`: certified lower bound lo > 0 for the finite part on all of C, at k <= k_max, for every pattern in the class;
- `ZERO(cert)`: structural certificate (parity ledger, support semiring, class balance, exact rational identity): decided by the
  existing core `Support` / parity, never by an enclosure;
- `UNDETERMINED(reason)`, reason in {STRADDLE(width, nodes), DIM_BUDGET(d), CELL_OPEN(primitive/optimizer without rule),
  IDENT(TP theorem tier/NA not certified), DATA(law needed), RATE, UNIFORM(axis)}.
An enclosure excluding 0 certifies NONZERO; one straddling 0 is never ZERO (PROVED: for N = 0 the best enclosure is [-e, e]; X1, M §4).
`Derivation.stated` then carries the premise rewritten to its residual (§1.6); a premise with empty residual does not occur.
### 1.2 Premise normal form (the engine derives it from the rule, not by hand per premise)
A premise becomes a list of obligations (finite scalar, assertion, residual axes). Assertion types: `NZ` (s != 0), `GRAM` (a Gram
is positive definite: pivots / leading minors), `SIGN` (s_ij >= 0), `BAND` (s_i/s_j in [c, C]; one point gives only c, C finite).
| premise | finite scalar(s) at fixed (k, pattern, C) | assertion | residual (stays Stated) |
|---|---|---|---|
| READOUT_COHERENCE(_GENERIC) | K(c) = E[zeta (phi(h') - phi(h))], per readout use (I1 §1b; Lean `coh`) | NZ | steps > k_max, batch/reuse (A:600), depth, finite-n rate |
| MOMENTUM_NONCANCELLATION | q = sum_{l,m in M} h_l h_m E[Gamma_l Gamma_m], M = argmax exponent (I2 §1b) | NZ (quadratic form) | exponent/tie set M (LP), steps > k_max, CLT-scale Gamma |
| SUMMED_BACKWARD (lower half) | E[(sum_s (Zhat_s + Zdot_s))^2] (I1 §2b) | NZ | |S|-uniformity, "past a constant", training-scale g beyond k_max, Q >> n |
| PRODUCT_CHANGE_MOMENTS | r_T = E[T^2]/(E da^2 E b^2), T in {da b, a db, da db} | NZ (T != 0 a.s.) | uniformity in L, c, B, gate concentration; upper half is Cauchy-Schwarz |
| NONCANCELLING_CHANGE_TERMS | M_ij = E[T_i T_j], m x m Gram | SIGN or NZ(sum) | m = L, batch copies; "not a sign" (RR §5) |
| TRAINED_ALIGNMENT | rho-bar_k(S) = E[AB]/(|A||B|) per listed sum, k <= min(k_max, fixed_point) | NZ | k > k_max, k(n) onset (RES O12), K_S not a half-line (T1c:15) |
| INIT_NONATOMIC pieces (v3) | NA0(i) pivots; NA0^FB Gram; c_{u,k}; rho_*^(k)(pattern) | NZ/GRAM per pattern | nu(Z), t -> 0 liminf, t0, C (data law) |
Obligations come from the same rule instance that attached the premise (CLAUDE.md "knowledge lives in per-primitive rules"):
a primitive that `assumes` PRODUCT_CHANGE_MOMENTS must already say what its terms are (`mul_delta` etc.); the check reads them.
### 1.3 Representation of the limit (LimitIR; a second backend, not a patch of `tp/`)
`tp/` samples particles and keeps no function (T A4: "Not kept: the function"). The check needs a symbolic backend:
- sources: independent Gaussian families, one per (matrix, orientation), covariance = Gram of the inputs applied (QUOTED
  `tp/gaussian.py`: "The two families (W and W^T products) are independent of each other and of every other matrix");
- coordinate variables: explicit expression DAGs over sources and scalar NODES; a node is a Gram entry E[x_a(s) x_b(s')] or a
  Z-dot coefficient E[dx/dZhat] (Stein), an expectation of a lower-level sub-DAG; evaluated in (layer, step) order;
- updates: SGD/momentum and Muon as finite-rank maps of node Grams (QUOTED `tp/updates.py:1-25`: "a finite-rank sum of such outer
  products"; Muon "a polynomial in G G^T applied to G"); Adam/sign/Lion as `OuterNonlin` (entrywise psi of a pair (i,j));
- the primitive contributes only its forward function and its derivative atoms (the graph-equals-model check ties the graph to the
  user's module). Node values come from Master-Theorem rules (Zhat, Zdot), not from the engine's exponent rules: this removes the
  circularity of T A5(b) (the check shares the graph with the derivation, nothing else).
CONJECTURE (my count, from the `tp/gaussian.py` description and T A4): sources per matrix after u updates <= 2M(u+1), M = B P tokens
(forward (u+1)M, backward (u+1)M). `_Basis` caps by rank.
### 1.4 Enclosure methods per node class (M §1; I re-derived the closed forms)
- relu/step/sign pairs (arc-cosine / arcsine kernels), orthants r <= 3: closed forms through sqrt, arctan, pi (arcsin x = arctan(x /
  sqrt(1-x^2))); E[relu X relu Y] = (sqrt(1-rho^2) + rho(pi - arccos rho))/(2 pi) is the standard arc-cosine kernel (PROVED, checked).
- SGD/Muon Gram algebra: exact rational (polynomial in node enclosures); Muon's polar factor by ball arithmetic, valid only where the
  Gram is certified positive definite (rank-deficient Gram: polar not continuous, M table).
- analytic activations (tanh, sigmoid, SiLU, GELU, softplus): tensor trapezoid on a polystrip, error 2M/(e^{2 pi a/h}-1) per
  coordinate (QUOTED `softmax_moments.py` docstring; Trefethen-Weideman is the repo's attribution), tails explicit.
- softmax/CE moments: the shipped Gamma-trick route (`softmax_moments`), exact in G keys; needs iid scores.
- RMSNorm/scale: deterministic moment ratio, no integral.
- discontinuous (top-k, sign at u>=2): orthant of score differences; ties are a stated rule (M §3), atoms treated as discrete parts.
- relu at u >= 1: conditional on kink indicators the variables are Gaussian-linear (cell decomposition); orthants of dimension up to
  M(u+1): r <= 4 closed or 1-D nested, beyond it Price/Plackett path (M §1(iii), CONJECTURE r <= 6).
- Adam/sign/Lion entries: split at the kinks, inner expectation as a function of the outer argument; eps > 0 relative keeps psi
  Lipschitz (1/eps) so eps enters roundoff, not truncation (M §2); eps -> 0 is refused to the sign route.
Arithmetic: dyadic/Rat balls with proved remainders (M §6 row 4). An untrusted oracle (float64, Arb) proposes nodes, h, T, strip a,
bounds; the verified checker recomputes (§5).
### 1.5 The top-level certificate is existential (the main design change; PROVED)
N = E[F^2] > 0 iff F != 0 on a positive-measure set of source space. F = F(zeta; theta) with zeta ~ N(0, Sigma) and theta the scalar
nodes. Hence: find a box Q in whitened source space (zeta = L xi, rational Cholesky factor, checked by multiplication) such that
interval evaluation of F over Q x theta-enclosure excludes 0, |F| >= a on Q. Then
E[F^2] >= a^2 * gamma(Q), gamma(Q) >= prod_i (Phi(b_i) - Phi(a_i)) (product Gaussian, Lean already has Phi brackets: CdfCheck).
Soundness is inclusion-isotonicity of interval arithmetic plus a product-measure bound: no quadrature theorem. Cost: one DAG
evaluation per box, independent of dimension d (the box mass is only exponentially small, which is irrelevant for nonvanishing).
- Eliminates the top-level integral for every premise of the form E[(sum of terms)^2] (rows 2, 3, 5 above; quadratic forms in a Gram:
  also certified by `GRAM` pivots) and for T != 0 (row 4). It does not remove the nodes theta (they are two-sided enclosures).
- A single test point is valid only for continuous F with kink arguments != 0 on Q (NA side condition, itself a pivot > 0 check).
- For Adam the inner expectation psi-average is a node over the box of the outer argument: one inner integral per box, not nested.
Complexity moves to nodes: cost(check) = cost(all nodes of levels <= u) + cost(box search). See §4.
### 1.6 Non-finite parts: reported, never silently dropped
Scope record `Scope(checked, residual)`; `residual` is a subset of a fixed axis list, each with its stating premise:
`STEPS_BEYOND(k_max)`, `K_OF_N` (onset k(n)), `BATCH(B)`, `POSITIONS(P)`, `USES(S)`, `DEPTH(L)`, `CONSTANTS_OUTSIDE(C)`, `DATA_LAW`,
`RATE` (finite-n modulus), `Q_GE_N`, `IDENT(tier)`, `SIGN_TIES(atoms)`, `UPPER_HALF`.
Display: "certified at C, k <= 3, pattern P0, L = 8; stated beyond". The engine's Derivation lists the residual premise text, so a
reader sees exactly which axis is trusted. Uniformity claims never move to NONZERO (RR §5 and X4 witnesses: alternating stack
N(L) = sum (-1)^l a is zero for even L; heavy ball e_k = r^k sin((k+1) theta)/sin theta with theta = pi/5 has e_1..e_3 != 0, e_4 = 0
(I verified: U_k recurrence, sin(5 pi/5) = 0)).
Two exceptions where a finite computation does decide an axis: (i) a constants BOX (interval constants, §1.7); (ii) closed-form
M-dependence for exchangeable patterns (§4.3).
### 1.7 Constants box instead of a point (answers X3 "tuning moves c across walls")
Take C a box, c an interval variable inside nodes and F. NONZERO on C certifies every constants vector the user may tune to inside C;
a wall inside C makes the enclosure straddle and the box is bisected; a persistent straddle at a point is the wall itself:
report the box not certified. This replaces RR 5.4/6.1b ((R, M) polydisc radius) with direct interval arithmetic; RR 5.4 remains a
way to widen a certified point to a radius when M is cheap (Cauchy bound). Output also a margin lo/hi (distance-to-wall proxy).
### 1.8 Exact zeros and ties (pre-pass, before any enclosure)
Order: (1) parity ledger / support semiring (core `Support`, tp `Parity`): exact ZERO, and exact "same sign" for sign-semiring terms
(settles many NONCANCELLING_CHANGE_TERMS pairs structurally, as `keeps_sign` does today); (2) class balance / label histogram
(integer test on the pattern, RES:122); (3) rewrite by Stein/IBP/Isserlis before enclosing so that a cancellation is not between two
separately enclosed quantities (M §4.2); (4) enclosure of the residual. Complementary-support gates (X: b = relu(z), da = 1[z<0] xi)
are ZERO by (1), never by (4). Float64 floor: |N| < ~1e-12 needs ball precision p ~ log2(1/|N|) + guard bits (M §4); the verdict for
non-analytic integrands near zero is polynomial in 1/|N|, so report STRADDLE with the width reached.
## 2. Data (what the check takes; why it stays theory-only)
QUOTED T3:26-28: "For each delta, omega -> Phi_n(omega, delta) is the quantity of a program P_delta in P450's class ... with kB + r
inputs as n-independent constants, in which step m's gradient sums the backward/forward vectors of batch m only." (Lemma 1.1.)
QUOTED T3:40-45 (Prop 1.2a, from D): "(LA) holds unconditionally <=> nu(x = 0) = 0".
QUOTED T3 Prop 6.1: "(sqrt(n)(Theta_n - Theta-ring(D)), D) => (Sigma(D)^(1/2) N, D)"; "Centring is at the data-dependent TP limit
Theta-ring(D)"; "With B = n^c growing, the data fluctuation of a population-zero quantity is O(B^(-1/2)), which dominates n^(-1/2) when c < 1."
Is the fixed-batch limit at the user's batch a sound proxy for the fresh-batch premise? No (PROVED from the quotes):
1. Lemma 1.1: the fresh-batch run is P_delta with k distinct batches; a fixed batch repeated every step is a different program (T3
   "Results that use the fixed-batch structure ... must be redone"). Repeated data make gradients g_l, g_m maximally correlated: the
   momentum cancellation g_2 = -beta g_1 and the alignment ratios differ; neither direction of monotonicity is available.
2. Prop 1.2a: a certificate at delta_0 covers {delta_0}; for continuous nu that is a null set. The certified statement is "nu-a.e." only
   by the analytic witness lemma (D §2: N real-analytic on a connected Omega, one nonzero value => nu(N = 0) = 0 for nu << Leb), false
   for token data (atoms, D §3) and for piecewise-analytic maps (a witness covers one piece).
3. Prop 6.1: the limit is the random variable Theta-ring(D); the realised batches do not exist at derivation time.
4. The release regime has M = B*P >> n (v3 §C: "the release reads >= 8192 tokens per step against n <= 2048 (~5e5 per training step at
   batch 512)"): the fixed-M limit at the user's M is not the finite-width object.
Therefore the check object is a PATTERN CLASS descriptor, not data: the finite combinatorial object RES:126/183 prove everything depends
on: coincidence partition of token occurrences, label partition, position/mask structure (QUOTED RES:183: "<= Bell(M) patterns,
independent of V"). It is a structural input like the graph, never estimated (v3 §0 "never estimated"; D §2 Q1 conditions 1-3).
- Default: the engine enumerates the representative classes of the declared (B0, P0) (all-distinct, all-equal, one coincidence, a
  label-balanced pair, antipodal where the net is odd): 5 classes at M0 = 3 (Bell(3) = 5; Bell values are the standard ones, recalled).
  Output per class: NONZERO / ZERO / UNDETERMINED; the report lists the ZERO classes (D §1: Z_ex: unseen token, label balance,
  antipodal, V = 2 opposing batches, constant-kernel sign parity C(k-1,(k-1)/2) 2^(-(k-1)) at odd k).
- Optional declared law (pi, B, P_in) gives exact masses (v3 §0); the check supplies per-pattern verdicts, the mass formulas supply nu(Z).
- A user-supplied sample is allowed only as the declared finite law of that sample, labelled "at this sample"; never ranks coefficients
  (D §2 Q1 condition 2): the check changes a premise's status, not an exponent. Theory-only is preserved because no step reads a run,
  a seed or a fit; it is the same kind of input as the graph (CLAUDE.md "never from a training run, sweep or fitted constant").
Fixed batch is a sound proxy only when the quantity is data-free by structure (D §4: c = -G A, G != 0 for every label pair, A > 0
by BOS/non-centred features): then the pattern class is a singleton and the check is exact for fresh batches (k = 2, B*T = 1).
## 3. Soundness: what NONZERO implies
NONZERO(lo, scope) implies, under named premises:
(S1) graph = model (existing differential check); (S2) the user's rule instances are the premises' terms; (S3) TP identification of
the finite-width quantity with the limit of P_delta: T1a Thm C (Tier 1: vector kernels of linear growth, moment kernels quadratic
growth; QUOTED `PA:results/pro_answers/P450/T1a.md:15`). SwiGLU gates/GLU/products are Tier 2 and QUOTED ":15" "Polynomial growth is
PROVED only conditional on (MB) (Tier 2). This covers gates, GLU, polynomial phi ... Removing (MB) is OPEN": so for the release models the
identification itself is conditional, an IDENT residual the check must print. (S4) NA at every kink in the program (pivot > 0 per
kink argument: computed GRAM obligation; QUOTED T1a Lemma 5.1 "fresh pivot"; later steps "sufficient conditions only"); (S5) the
enclosure code is correct (§5; Python twin forbidden by CLAUDE.md).
Then: the finite-width coefficient converges in probability to the limit, which is >= lo, so AboveP holds (Lean `aboveP_of_model`
pattern: I1 §1b). It does NOT imply: a width threshold or rate (Lean master theorems have "no rate", T line 147; X6); any k > k_max,
any other (B, P, L) (X4), constants outside C (X3), other patterns, upper bounds, an a.e. statement over data, the Q >> n regime,
signs (unless the SIGN obligation was the one decided), or that training exponents are attained beyond the derivation's own stated
premises. It also does not repair a premise that is false at the limit: a straddle/ZERO is a refusal, not evidence.
Value of a negative: the check refutes (an enclosure of a Gram pair excluding >= 0 refutes the sign premise at k <= 3, e.g. simplex
or batch-centred summands, X 2.5): decided REFUTED(cert) is a fourth outcome for SIGN obligations (an enclosure strictly below 0).
## 4. Scale
### 4.1 Integration dimension, derived from the update rules (CONJECTURE: counts, with the argument)
Per site (one matrix family) after u updates, M = B*P tokens: forward sources M(u+1) (x applied at steps 0..u), backward Mu..M(u+1);
D_site(u, M) = 2M(u+1) upper bound. Why: h_a(s) = Zhat_a(s) + sum_{s'<s} sum_m c_{a,m,s,s'} g_m(s'), g_m(s') = phi'(h_m(s')) xi_m(s'):
a chain in time, so the nonlinear integrand at step s depends on all sources of earlier steps; depth does NOT enter the dimension for
chains (each layer's moment needs its own sources; neighbours enter through scalar kernels: DMFT structure), only the cost (x L).
Residual streams: a block's phi sees the stream gradient, a sum over later blocks' independent contributions: a convolution of
densities in R^(Mu) per block (cost L * grid), not an (L*M)-dim integral (CONJECTURE).
- SGD / momentum: finite rank M per step: D_site as above; moments are Gram-polynomial + one site integral.
- Muon: same dimension (polynomial in the M x M Gram plus a polar factor of an M x M matrix); no extra Gaussian dimension.
- Adam / sign / Lion: (Delta W y)_i = E_j[psi(u_ij) y_j], u_ij in R^u a sum over M tokens: nested, outer D_site(u) (row i), inner
  D_site(u) (column j) and the inner is a FUNCTION of the outer argument in R^(Mu): n^(2 D_site) naive; with the existential
  certificate n^(D_site) per box. M = 1: step-1 Adam/sign update is sign(delta_i) x sign(x_j), rank one: separable, cost ADDS (n^D_i + n^D_j).
  M = 1, u = 2: u_ij = (G_1, G_2) with non-separable psi: inner 6-D at the input site: infeasible two-sided (12-D).
  The "inner depends only on k scalars when x is Gaussian" reduction (M §2(a)) holds only where the inputs are still Gaussian: block-1
  attention inputs; after the first SwiGLU/phi the input x_j = phi(...) is not Gaussian (I corrected this against M).
- First-order in lr (t -> 0; the objects of INIT_NONATOMIC, SMALL_LR_SUPPORT, LOGIT_FIRST_ORDER, DECAY_TANGENT): QUOTED T3:96-107: "rho-bar_*^(k) the
  init-limit correlation of the limit factors", D* = -eta-hat sum_{m<k} U_*^{(m)}, U_*^{(m)} = Q0(G0^{(1)},...,G0^{(m)}) at INIT. The chain
  disappears: sources are init sources of k-1 fresh batches, D ~ 2 M (k-1) with Q0 entrywise nested only for Adam/sign/Lion at M > 1.
  For SGD (PROVED sketch by Stein, E[F(h_a) g_{m,i}] = E[d/d xi (F phi'(h_m) xi_m...)]) the first-order quantity is a SUM OVER PAIRS (a, m)
  of 3-dim integrals times scalar kernels: the NTK structure, cost M^2 * n^3, not n^(2M(u+1)). Second order is triples.
### 4.2 Numbers per release model (QUOTED sizes; premise instances not enumerated by me)
Sources: `experiments/release/sweep.py` (PROTOCOL: widths 256-2048, proxies llama (512, 8), deepseek (512, 2); "P / D at B 128", T at
target_batch 256 or 512; `_resources(..., batch, 1024, 50304, ...)` so seq 1024, vocab 50304; experts 8); `demos/plan.py:32`
"TOKENS = 2**27 ... at batch 256 x 1024 (512 steps)"; `RunConfig` has betas, eps, weight_decay (AdamW); `llama.py` head_dim default 64;
`DEEPSEEK_DIMS` head_dim 64, topk_encoder 64, topk_decoder 128, window 128; kimi.py: Per-Head Muon on per-head blocks, HEAD_DIM 16,
KV_RANK 16, 3:1 KDA:MLA (its batch/experts: not verified by me). The engine's own traces are tiny: `TRACE_SEQ = 32` (predictions),
`V41_TRACE_SEQ = 512` (trace_seqs 1).
| model | user M = B*P | depth | optimizer | traced M0 (engine) |
|---|---|---|---|---|
| Llama dense (proxy) | 128*1024 = 131,072 (P), 262,144 (W/L), 262,144-524,288 (T) | 8 (targets 16-32) | AdamW | B=1, P=32 |
| DeepSeek V4.1 (proxy) | same batches | 2 (targets 4-8), 8 experts, top-k 64/128 | AdamW | B=1, P=512 |
| Kimi K3 (miniature) | not verified | block-repeated 3 KDA : 1 MLA | Muon (matrices), Adam elsewhere (CONJECTURE) | not verified |
User-M cost (PROVED arithmetic): u = 0 pairwise kernels M^2 = 1.7e10 .. 2.7e11 entries per layer (dense matrix infeasible even in
memory); u >= 1 full limit: D_site = 2M(u+1) = 5.2e5 (u = 1, M = 131072); no method. So the user's batch is excluded for every optimizer.
Check-object cost, nodes n^D (n = 10 coarse, 15 ~ eps 1e-6 for tanh-type, 40 ~ eps 1e-12; M §ii table; SiLU poles are twice as far as
tanh's so n is about half, CONJECTURE):
| cell | D | nodes n=10 | n=15 | n=40 | verdict |
|---|---|---|---|---|---|
| u = 0, any optimizer, M0 = 32, pairs | M0^2 * 2-D | 1e5 | 2e5 | 1.6e6 | feasible; closed form for relu |
| SGD/Muon u = 1, M0 = 1 | 4 | 1e4 | 5e4 | 2.6e6 | feasible |
| SGD/Muon u = 2, M0 = 1 (k = 3) | 6 | 1e6 | 1.1e7 | 4e9 | feasible coarse only |
| SGD/Muon u = 1, M0 = 2 | 8 | 1e8 | 2.6e9 | 6.6e12 | infeasible except relu orthant cells |
| AdamW u = 1, M0 = 1 (k = 2) | 2 + 2 separable | 2e2 | 5e2 | 3e3 | feasible |
| AdamW u = 2, M0 = 1 (k = 3) | 12 (nested) | 1e12 | 1e14 | - | infeasible: DIM_BUDGET |
| AdamW u = 1, M0 = 2 | 4 + 4 nested | 1e8 | 2.6e9 | - | infeasible except via sign/orthant cells |
| first-order SGD, M0 = 32 | 1024 pairs x 3-D | 1e6 | 3.5e6 | 6.6e7 | feasible |
| first-order SGD, M0 = 512 (V4.1 trace) | 2.6e5 pairs x 3-D | 2.6e8 | 8.8e8 | 1.7e10 | feasible only with translation/ exchangeability symmetry |
Per premise on the release models (CONJECTURE, from these dimensions and the I/X tables):
- READOUT_COHERENCE_GENERIC at SwiGLU W_down (contraction, "feeds a trained matrix and neither odd nor one-signed", A:586 reasons; also
  routers, latent down-projections): AdamW k = 2 at M0 = 1: feasible, ~4-D, SiLU strip; k = 3: DIM_BUDGET. Verdict: NONZERO at k = 2, UNDETERMINED at 3.
- MOMENTUM_NONCANCELLATION, AdamW: q needs Gamma_2 which contains one Adam update: k = 2 feasible at M0 = 1 (3 history terms need k = 3: infeasible).
  Kimi's Muon: polynomial Gram: feasible to u = 2 at small M0 (exact rational + ball polar).
- SUMMED_BACKWARD: lower half at u = 0 (init): pairwise, all M by the pair-type reduction (§4.3); training-scale reading beyond u = 0: DIM_BUDGET for AdamW.
- PRODUCT_CHANGE_MOMENTS: SwiGLU gate at P = 1: witness box in ~3-4 dims; P >= 2 joint reads are RR §0 open cell (i): CELL_OPEN for identification
  (RR 5: "UNDETERMINED"). Attention products at head_dim 64 FIXED: the logits are not TP scalars (RR: "Softmax and CE are not obstructions
  when the attention logits are TP scalars: d_head ~ n"; the release has fixed 64): CELL_OPEN until a fixed-head-dim rule exists.
- NONCANCELLING_CHANGE_TERMS on the residual stream: L(L-1)/2 pair Grams: 28 (Llama proxy, L = 8), 120-496 (targets), 1 (V4.1, L = 2): the
  pair count is trivial; each is a 3-4-D object at u = 1: feasible with the pairwise structure; the uniform-in-L claim stays Stated.
- TRAINED_ALIGNMENT (566 uses, todo): fixed_point <= 3 needed (`Orders.fixed_point`, onset.py:782-791); where it is, k <= 3 scalars for SGD-like cells;
  AdamW u = 2 infeasible; the persistence and k(n) part is outside by structure (X 2.6: wrong side of the limit exchange).
- MoE routing: top-k cells C(E, k) (E = 8, k = 2: 28 cells, QUOTED X 2.8 for 256/8: 4e14); DeepSeek E = 8 enumerable, K3 not. Ties at init: stated rule.
### 4.3 Reductions, soundness of each
(a) Kernel-level closed forms (relu/sign pair kernels, SGD/Muon Gram algebra): exact; reach all depths (cost L); only u = 0 and first order.
(b) n-body type reduction (my main proposal; PROVED for quadratic quantities): a quadratic premise (E[(sum_m X_m)^2], Gram of change terms) at
    u = 0 is sum over token pairs of pair moments; pair moments depend only on the pair TYPE (same token / distinct, relative position,
    label relation): finitely many types for any (B, P). With type counts N_t(pattern) (integers from the pattern class) the quantity is
    sum_t N_t kappa_t, exact for EVERY B, P: for exchangeable data E[(sum_{m<=M} X_m)^2] = M k_d + M(M-1) k_bar, vanishing exactly at
    M = 1 - k_d/k_bar when k_bar < 0 (the E3 annealed form, RR §2 "Prop 3"); k_bar >= 0 gives >= M k_d for all M. This decides B-uniformity of the
    summed-backward and noncancel premises at u = 0 from TWO pair scalars. First-order SGD: quadruple types (a, m, a', m'): more types, still finite.
    Unsound for AdamW at u >= 1 (the token sum is inside psi): no type decomposition.
(c) Smaller check batch as a proxy: UNSOUND in general (cancellation across tokens: centred sums, antipodal pairs); sound exactly under (b) or when
    every added pair type has nonnegative covariance (then E[(sum)^2] >= sub-batch value by `noncancel_sum`). So "small B0" is allowed only as a pattern class
    plus type reduction, with the premise's B-axis printed otherwise.
(d) Low rank: distinct tokens = rank of the embedding Gram; exact when the declared pattern has few distinct tokens (rank-r Gaussian: dimension r, not M).
(e) B*P -> infinity population limit: needs a declared iid law and finite support; adds the premise "iid + law"; PROVED by E3 Thm 2 only for M1 under (W),(S);
    REFUTED a.s. when the population gradient is centred (RR §3 E3 2d); release V = 50304 types make it infinite-dimensional anyway: not recommended.
(f) Dimension-free randomized certificates (checker-owned randomness, failure probability delta): NOT compatible with CLAUDE.md as certificates. A
    deterministic PRNG gives no probability statement a Lean soundness theorem can quote; true randomness is not reproducible and the checker cannot verify
    iid-ness of the points it is handed. Allowed only as a labelled diagnostic: verdict SAMPLED(delta, seed) that annotates, never reduces `stated`, never
    credits ("Results resting on an approximation say so"). The one deterministic dimension-free tool is §1.5's witness box.
(g) First-order (t -> 0) jet: removes the time chain and makes SGD pairwise; sound for premises stated at t -> 0, NOT for the user's lr (no remainder; "neither t0
    nor C is computable: print none", v3:17-18). Zero-free radius from an analytic bound (RR 5.4) is the only route to the user's t and needs M on a complex disc.
## 5. Lean composition
Checkable now in the Mathlib-free core pattern (Rat/dyadic arithmetic, certificate data, soundness in `Proofs/`): (i) `Coefficients/Check.lean` exact Rat interval
checker with atoms sqrt, gauss m, cdf m, arctan, pi (QUOTED T C): relu/sign kernel nodes via arctan (arcsin through arctan); (ii) Gram pivots / leading
minors / Cholesky witness by exact multiplication (NA0(i), (RS), GRAM obligations); (iii) interval-inclusion evaluation of the LimitIR DAG over a box (soundness is
isotonicity of +, -, *, /, sqrt, brackets: short) plus the product-Gaussian box mass via the existing Phi brackets (CdfCheck, "m = 30 covers |q| <= 4");
(iv) SGD/Muon Gram algebra in Rat; (v) support/parity ZERO via `Core/Support`. A new core op (`premise-nz`) carries the DAG, node enclosures, box and Cholesky witness; the
Python side proposes (untrusted), exactly the `cert` pattern. This is "written once in executable Lean", no Python twin.
Needs Mathlib work: node enclosures for smooth atoms (SiLU, tanh, GELU, sigmoid, softplus as 1-D/2-D integrals): per-atom Taylor-model quadrature with Lagrange
remainders (Mathlib Taylor present) plus Wick moments in Rat (Isserlis absent): L per library; exponentially convergent trapezoid on a strip (absent: Poisson summation
plus contour shift): XL, so use Taylor cells first; Chernoff tails from `mgf_gaussianReal` (two lines); orthant r >= 4 by the Price path: L-XL; nested Adam: XL;
the semantic bridge "LimitIR value = limit of the finite-width quantity": T1a Thm C is paper-proved only and Lean has TP theorems "in probability, no rate", nothing after
training (formalization.md:2209): the bridge stays a Stated premise (S3). CLAUDE.md alignment: coefficients are certified by checking, not by porting the finder.
Size (CONJECTURE, T C): one atom + witness-box checker M; library at D <= 3 L; multi-step generic XL.
## 6. Deletion list
Become unnecessary AT THE USER'S CONSTANTS (the check replaces them for k <= k_max, fixed pattern): the theorem chases whose only product is "nonzero for a.e. c" of a
fixed-k limit scalar: READOUT_COHERENCE_GENERIC and MOMENTUM_NONCANCELLATION fixed-k halves (RR §5 rows 1-2; DREF's "needs D2 witness"), the typing checker G1 / E1
rules K0, ROT, G as a PREMISE gate (RR §0 row 3(a)), RR open problems O2-a/O2-b (SiLU joint reads), O1-a2, O1-b2/e2, O1-f2/f4/f5, O1-d2, O7 (D4 for exp-type), item 9
((R, M) certificates), RR 5.3/5.4/6.1 as the user-facing route (kept as theory of the box), `READOUT_COHERENCE_GENERIC`'s word "generic" (replaced by C and the scope).
`NONCANCELLING_CHANGE_TERMS` need not be "replaced by the weaker premise" (RR §5 row 5): its m(m-1)/2 signs are checked at fixed m.
Parts of spec v3 that shrink: the a.e.-per-component analyticity obligations of Task 5 for premise purposes (kept for the ν-a.e. data statements); Task 3's per-cell
nonvanishing of fixed-k scalars (c_{u,k}, MEAN_K3_DATA's Theta_A, DECAY_TANGENT coefficients) become computed obligations; the O13 "per-pattern enclosures" is exactly §2's check.
STAY (the check cannot touch them): TRAINED_ALIGNMENT's persistence and k(n) (RES O12; X 2.6); Q >> n / TRAINED_CLT (n >> Q) / RANDOM_LIMIT_ENVIRONMENT (Theorem RE
conditional); IDENT (T1a Thm C tier, (MB) for SwiGLU, NA proofs beyond pivots); finite-n rates; B, P, L uniformity (except §4.3(b)); data-law masses nu(Z), UNIFORM_MARGIN's C,
t0; the exponent/tie half of MOMENTUM and ONSET_* (LP and exponent facts); the upper halves (Cauchy-Schwarz, constants in B); IN_LAW_ALIGNMENT "no atom" (the mass is
computable at a given r-hat, the claim and its eps-uniformity are not); SECOND_ORDER_JET; exact zeros by structure (support, parity, balance), which the check consumes.
New work created: LimitIR + 44 primitive derivative/atom rules, `premise-nz` core op, atom library, pattern-class enumerator, residual-scope reporting, planted faults
(a vanishing K at one constant, e.g. phi = 1 + logsigmoid, k = 2, SGD, `c(h,mu) ~ 3.11` with `c(in,sigma) = 0.3`, `c(in,mu) = 5`, QUOTED I1 §1(b) from findings_log 2026-10-31).
## 7. Verdict
Does it work? As a certified GUARD at stated scope, yes; as a discharge of premises, no, and I do not think any variant can be.
- Works: fixed-(k <= 2 for AdamW, <= 3 for SGD/Muon-like cells, M0 <= 1-2) scalars for READOUT_COHERENCE, MOMENTUM (fixed-k half), PRODUCT_CHANGE_MOMENTS lower
  half off gates at P >= 2, NONCANCELLING pairs, SUMMED_BACKWARD at u = 0 for all B (type reduction), the spec-v3 fixed-k scalars (NA0 pivots, Gram, c_{u,k} for
  SGD, MEAN_K3_DATA's 3-D orthant, DECAY_TANGENT polynomial), with a constants box and a printed residual. Its realistic value is bug-catching on isolated vanishing
  constants (the logsigmoid example) and honest scoping, not proof of the engine's coefficients.
- Does not work: (1) AdamW at k = 3 on any hidden matrix beyond M0 = 1 separable cells (nested dimension 12+); (2) the user's batch (5e5 dims; and M >> n makes the
  limit the wrong object); (3) every axis premise (steps, k(n), B, P, L, rate, Q >> n); (4) token-data masses and ties (need a declared law; atoms exist under every
  nondegenerate finite law); (5) SwiGLU/MoE/fixed-head-dim attention cells: identification is Tier 2 conditional on (MB), P >= 2 gates open, C(E, k) cells; (6) any
  sign/NA statement an enclosure cannot decide (straddle stays UNDETERMINED); (7) randomized certificates as a soundness route.
- The strongest new pieces: the existential witness box (top-level integral eliminated, Lean-cheap), the constants box (answers "certify the user's constants"), the
  pair-type reduction (B-uniformity of quadratic premises from two scalars at u = 0), and the first-order jet for t -> 0 premises (removes the time chain).
- Candid cost/benefit: XL build for AdamW generality, M-L for an SGD/Muon + relu/tanh atom library at M0 <= 2; the premises that carry the release (AdamW SwiGLU at k = 3,
  all-steps) are exactly the ones it cannot reach. Do the small library first (Lean-checkable, covers the READOUT_COHERENCE and PRODUCT/NONCANCEL pair cases) and keep
  every residual Stated.
