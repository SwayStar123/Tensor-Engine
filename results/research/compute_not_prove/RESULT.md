# Compute, don't prove: RESULT

**Question.** Some engine premises state that an infinite-width limit quantity is nonzero or does not cancel. Can each
one become a decided check by computing the quantity with certified error bounds at the user's constants at early steps
(k ≤ 3)?

**Sources** (this directory unless named): I1, I2 inventories; M methods; T `tp/` and Lean core; D data; X adversary;
A1, A2 independent designs (A2 read neither A1 nor PLAN); R1 adversarial and R2 cold referees. RR =
`results/research/generic_dichotomy_r2/RESULT.md` (local, unrefereed; its §2 "certificates at c0" taken as given).
On origin/pro-answers: v3 = `results/specs/p450_followups_v3.md`, T3 = `results/pro_answers/P452/T3.md`, RES =
`results/research/onset_open_problems/RESULT.md`. Nothing was run.

**Labels.** QUOTED (path:line); PROVED (argument given or cited, lead-checked); CONJECTURE.

**Terms.**
- **c0** is the user's constants. **Step k** reads θ_{k−1}, so u = k − 1 updates have been applied.
- **M = B·P** is the number of tokens per update batch.
- **Check shape** is the (B_c, P_c, depth) the check runs at.
- **Pattern** is the token-slot coincidences plus the label partition. QUOTED RES:126: "c depends on δ only through
  (token/position coincidence pattern, label partition)".
- **Tier 1/2** are the growth classes of P450 T1a Thm C. Tier 2 (gates, GLU) is "PROVED only conditional on (MB)"
  (QUOTED `P450/T1a.md:15`).
- **Q** is the queries per run (B·T·K). v3 (C5) needs n ≫ Q; the release has Q ≫ n.
- **`Rung.CHECKABLE`** (`assumptions.py:169`): "a `validate` check exists; only its confirming run on a model discharges
  it there".

## 0. Verdict

**PARTIAL.** Computation is a sound decider and refuter at fixed small shapes. The theorem chases do not end.

**Every premise splits in two.**
- (L): a limit scalar N(c; k, check shape, pattern) is nonzero, or has a sign, at one point.
- (U): the rest. That is uniformity over a growing axis (B, P, uses, depth, steps > 3), the step k(n) by which alignment
  is built, persistence, a finite-width rate, identification at Q ≫ n, and data-law masses.

Computation decides only (L). Witnesses that one point says nothing about (U):
- **Step 4.** Heavy ball on a scalar quadratic, started at rest, has e_k = r^k(U_k(cos θ) − r·U_{k−1}(cos θ)), with U_k
  the Chebyshev polynomials. At cos θ = 0.9 and r = 0.7964 (β = 0.634, ηλ = 0.2007), e_1..e_3 > 0 and e_4 = 0. This is
  R1's correction of X's witness; the lead re-checked it by hand.
- **Depth.** X's alternating stack is zero at even L.
- **Width.** TRAINED_ALIGNMENT's build step "may grow with the width" (`onset.py:62`).

**What only computation gives.**
1. **A decision at c0.** RR 6.1a: "without a bound on N", no data away from c0 certifies N(c0) ≠ 0. So a.e.-in-constants
   theorems never certify the user's constants, and an enclosure at c0 (or on a declared box) does.
   - Case in point (QUOTED `docs/findings_log.md:6419`ff): for φ = 1 + logsigmoid at k = 2, "K is affine in the hidden
     step constant and vanishes at one value".
2. **Certified refutations.** A structural zero or a sign flip at a small shape refutes a premise stated for every shape.

**Reach.**
- **Deterministic quadrature** handles r ≤ 4–5 distinct projections (M §1). For a generic token Gram the site dimension
  is ≤ 2M(u + 1) (A1, A2; a CONJECTURE count with an argument).
- **Reach today (R1 M5):**
  - M_c = 1: SGD/Muon to k ≤ 3; Adam to k ≤ 2. Adam at k = 3 is a 6-D nested integral of ~7e8 nodes.
  - M_c = 2: SGD/Muon to k ≤ 2, through relu orthants only; Adam at k = 1.
- **For token-wise cells the generic bound is not the wall (CONJECTURE, the open route).**
  - Tokens with an equicorrelated, class-structured Gram are iid given O(k) common factors. Each class sum is then an
    M-fold power of a low-dimensional characteristic function (A1:168-171; extended by R1 M1).
  - `softmax_moments.py` already uses this: its cost "does not grow with G".
  - At step 3 the shared step-1 sum enters every token. A Fourier delta reduces it to a few-dimensional integral of an
    M-th power (lead's sketch). Certified Fourier inversion is the hard part.
  - Release shapes (M = 2.6e5) are therefore not ruled out for token-wise cells.
  - They are out of reach wherever tokens share a coordinate: attention over P, BOS / position tables, tied rows,
    routers, batch-centred ops. Cross-layer Ż coupling is unshown either way.
- **A release-shape value would still be the n → ∞ limit at fixed M.** At Q ≫ n that is not the finite-width object.
  This is an identification gap, not a computation gap, and the engine's own derivations share it.

**Build first** (recommended; nothing was built here):
1. The structural ZERO / SIGN / REFUTED pre-pass (§2.4, S–M). Intervals never decide zeros; this finds refutations.
2. A native `premise-nz` core op with closed-form kernels at M_c = 1 (§6 stage 2, M).
3. The witness box with interval Cholesky (§2.3, M).

**Stop.**
- Dichotomy rounds aimed at certifying c0 (RR 3(b) answered this negatively).
- Any randomized check used as a decider (§2.5).

**Start (research).**
- The class / population (M → ∞) reduction, with identification in the joint (n, M) limit at M ≫ n.
- The axis-transfer theorems (U).

## 1. Premise inventory

Only the (L) part is in the table; (U) stays Stated. Dimensions are per site at M_c = 1. Data enters through the pattern
in every row.

Methods:
- **CF**: closed form (arc-cosine / arcsine kernels; orthants with r ≤ 3).
- **SQ**: analytic-strip trapezoid (`softmax_moments.py` template).
- **WB**: witness box (§2.3).
- **PL**: parity ledger, support semiring and class balance (exact ZERO / SIGN).

| Premise | (L) quantity | Dim | (L) computable? | Method | (U) residual |
|---|---|---|---|---|---|
| READOUT_COHERENCE(_GENERIC) `assumptions.py:579` | K = E[ζ(φ(h′) − φ(h))] per readout use (I1 §1); Lean `AboveP` form exists | 3–5 (SGD k ≤ 3); Adam 2/4 | yes, within reach | CF relu/sign; SQ; PL | "stays" over steps, batch, reuse, depth; rate |
| MOMENTUM_NONCANCELLATION `:1240` | q = Σ_{l,m∈T} h_l h_m E[Γ_l Γ_m] over the exponent-tied set T (I2 §1) | as Γ_k | yes, same cells | Gram enclosure + WB / GRAM pivots | tie set T (an LP fact); steps > 3; CLT-scale Γ |
| SUMMED_BACKWARD_NONCANCELLATION `:702` | R = E[(Σ_s(Ẑ_s + Ż_s))²] / E[(Σ_s Ẑ_s)²] ∈ [c, C] (I1 §2b) | u = 0: 2-D pair types | u = 0: both halves for every M under §2.6; u ≥ 1: M_c = 1 | CF/SQ | training scale; mixed signs; shared coordinates; Q ≫ n |
| PRODUCT_CHANGE_MOMENTS `:1246` | lower: T ≠ 0 a.s., T ∈ {da·b, a·db, da·db}; upper: Cauchy–Schwarz at c0 (RR §5) | operands' | lower yes; SwiGLU gate at P ≥ 2 outside RR's identification cells | WB; PL (complementary supports give 0, X) | the content: constants uniform over depth, B, gates |
| NONCANCELLING_CHANGE_TERMS `:2134` | E[T_i T_j] ≥ 0, m × m (the engine uses E[(ΣT)²] ≥ c·max E[T_i²]) | terms' | at fixed m: SIGN or REFUTED | PL sign semiring; CF/SQ | m = depth, batch copies |
| TRAINED_ALIGNMENT `onset.py:62` | ρ̄_k(S) = E[AB]/(‖A‖‖B‖) ≠ 0 | as above | k ≤ 3 only; meaningful only if `Orders.fixed_point` ≤ 3 | CF/SQ | k(n), persistence: the actual content |
| INIT_NONATOMIC (v3) | NA0(i) pivots > 0; NA0(ii) class balance (integer); NA0^FB Gram; ρ̄_*^{(k)}(pattern) ≠ 0 at t → 0 | 2(k−1) init sources; first-order SGD is pairwise (A2 §4.1) | per pattern | GRAM, integer test, CF/SQ | ν(Z), liminf t → 0, t0, C (T3 Ex 1.6) |
| MEAN_K3_DATA, DECAY_TANGENT, LOGIT_FIRST_ORDER (SGD), IN_LAW_ALIGNMENT (v3) | 3-D orthant (witness fails at μ0 = β2/β1); degree ≤ 2 polynomial; finite kernel sum; arccos(r̂)/π | 1–3 | yes, at the user's β, decay, constants | CF | small-lr limit; r̂'s derivation |
| UNIFORM_MARGIN, SMALL_LR_SUPPORT, TRAINED_CLT, RANDOM_LIMIT_ENVIRONMENT, EPS_DAMPED_ONSET (v3) | none: a density bound, a t → 0 limit, a rate, P(Θ̊(ξ) = 0) = 0, an exponent | — | no | — | all |

## 2. Design

A1 and A2 agree on §2.1–2.4; §2.5–2.6 are the lead's adjudications.

### 2.1 The check

`check(site, quantity, scope)` returns NONZERO(scope), SIGN(±, scope) / REFUTED(cert), ZERO(structural cert), or
UNDETERMINED(reason ∈ STRADDLE(width), DIM_BUDGET(d), CELL_OPEN (no limit rule, or outside RR §4), IDENT, DATA, ATOM,
NOT_A_NUMBER). **Site:** the rule instance that attached the premise (`provenance`); the obligation (a scalar plus a
type NZ / GRAM / SIGN / BAND) is read from that rule, never written per premise. **Scope:** a box C of constants
(default c0), k_max ≤ 3, a pattern, a check shape. NONZERO on a box covers every constant tuned inside it, stronger than
RR 5.4's zero-free radius (kept as the widening route when a Cauchy bound is cheap).

**Residual.** Printed from a fixed axis list: STEPS_BEYOND, K_OF_N, BATCH, POSITIONS, USES, DEPTH, CONSTANTS_OUTSIDE,
DATA_LAW, RATE, Q_GE_N, IDENT, SIGN_TIES, UPPER_HALF. Each keeps its Stated text, reworded "certified at <scope>;
stated beyond".

### 2.2 LimitIR: a second backend beside `tp/`

`tp/` keeps particles, not functions (T §A: "Not kept: the function"). It uses in-sample conditioning for Ẑ, in-sample
regression for Ż, and a coordinate sample for Adam. No premise quantity is a `tp/` output.

LimitIR: Gaussian source families, one per (matrix, orientation), covariance the Gram applied; coordinate variables as
expression DAGs over sources and scalar nodes (Gram entries; E[∂x/∂Ẑ] by Stein's identity, not regression); SGD,
momentum and Muon as finite-rank maps of node Grams (QUOTED `tp/updates.py:1-25`), Adam / sign / Lion as nested
OuterNonlin integrals. Primitives give only forwards and derivative atoms and nodes follow the Master Theorem, so the
check shares only the graph with the derivation.

Enclosures (M; A2 §1.4): CF through sqrt, arctan, π (arcsin x = arctan(x/√(1−x²))); Gram algebra in rational balls
(Muon's polar factor only on a certified positive-definite Gram); smooth φ by strip trapezoid (~15σ_f nodes per dimension
at 1e-6, so r ≤ 4–5); softmax / CE by `softmax_moments.py` (iid scores); sign at u ≥ 1 and top-k by orthants of
differences; Adam split at the kink (ε > 0 relative; ε → 0 takes the sign route). Stein / Isserlis rewrites run first, so
no cancellation sits between separately enclosed numbers.

### 2.3 Witness box (A2 §1.5, repaired per R1 M2; PROVED)

For N = E[F²] with F continuous on the box:
1. Write ζ = Lξ with ξ ~ N(0, I), where L ranges over an interval Cholesky factor of the enclosed Gram. Every pivot must
   be > 0 (the GRAM obligation); a rank-deficient Gram (coincident tokens) needs a structural rank certificate.
2. If interval evaluation over ξ ∈ Q, L ∈ [L], θ ∈ [θ] gives |F| ≥ a > 0, then N ≥ a²·Π_i(Φ(b_i) − Φ(a_i)) > 0 for every
   true (Σ, θ) in the enclosures. The proof uses only isotonicity and ξ's exact product law.

The top-level cost is dimension-free; the bound is exponentially small (positivity only, not a distance to the wall).
It covers the lower halves of MOMENTUM, SUMMED_BACKWARD, PRODUCT_CHANGE and the GRAM premises, not the cross moments
READOUT_COHERENCE and TRAINED_ALIGNMENT. The nodes [θ] still need two-sided enclosures: the dimension cost sits there.

### 2.4 Pre-pass: exact zeros, signs, atoms

ZERO only from structural certificates (core `Support`, the parity ledger, the class-balance integer test, exact rational
identities). SIGN from the sign semiring (`Primitive.coherence_sign`, `Transform.keeps_sign`) or an enclosure excluding 0
(below 0: REFUTED). Each kink argument adds an NA pivot obligation, else ATOM. It catches (X) tied rays (ρ̄ = 0 at
η_a = η_b), odd-k sign parity, class balance, complementary gate supports, Ex C's −8/3 + 8/3; and cross-entropy's
sum-to-zero terms (v3 Thm O1.2: Σ_ℓ c(ℓ) = 0) are REFUTED candidates for NONCANCELLING_CHANGE_TERMS (X's inference).

### 2.5 Randomized checks: not a decider

A1 proposed a credit SAMPLED_NONZERO(δ) with the checker's own randomness; A2 a diagnostic only. Neither (R1 M7):
CLAUDE.md requires soundness-critical deciders in verified Lean ("No Python twin"), and a failure-probability claim is
not checkable there. CHECKABLE is not the slot either: a CHECKABLE run does discharge its premise, and
`use_sum_noncancellation` (`validate.py:6077`) already tests the summed-backward premise at finite width on the user's
module at real shape, stronger evidence than a sampled limit at a toy shape (~1e12 flops at M = 32–512, A1 §4). Do not
build it.

### 2.6 Pair types at u = 0 (A2 §4.3, corrected per R1 M3; PROVED algebra)

SUMMED_BACKWARD at init over an exchangeable pattern with two pair types: numerator M·k_d + M(M−1)·k̄, denominator
M·k_d^Z + M(M−1)·k̄^Z; with all four ≥ 0, R(M) is a mediant of k_d/k_d^Z and k̄/k̄^Z, so both halves are decided for
every M. Conditions: every pair kernel sign-definite (mixed signs vanish at particular counts, RR E3 2d); no cross-token
Ż terms (position-wise nets; attention, batch-centred ops, shared coordinates break it); u = 0 only (unsound for AdamW
at u ≥ 1). It is the one axis transfer computation gives.

## 3. Data (D; A2 §2)

**No data-free "N ≠ 0".** Exact zeros have positive mass under every nondegenerate finite-support token law (D): an
unseen read token (mass Σπ_j(1−π_j)^N), label balance, antipodal pairs, two opposing batches at V = 2, odd-k parity.
(b), data-free conditions, exists only for structurally one-signed cells (D §4: k = 2, B·T = 1, c = −G·A, G ≠ 0, A > 0).
(c), the worst case over laws, is 0 once one zero datum exists: run it as a search for zero patterns (refutations).

**(a) stays theory-only** if the law is declared, never estimated; it decides a premise's status, never an exponent; and
each number is printed "Stated: law L; certified at L". These are the existing CHECKABLE checks' conditions "on the
declared data". Evaluating a limit on declared inputs is not training.

**Fixed vs fresh batch** (per R1 S3). Given δ, the fresh-batch run is a program P_δ (QUOTED T3:26-28: "with kB + r inputs
as n-independent constants"). The gaps: (1) Prop 1.2a, unconditional alignment iff ν-a.e., so one certified δ covers
{δ} only; D's analytic witness lemma (PROVED: N real-analytic, ν ≪ Leb, one nonzero value ⇒ ν(N = 0) = 0) fails for
token data and covers one analytic piece only; (2) Prop 6.1, the limit is centred at Θ̊(D), a function of the draw.
**So** a fixed batch is a sound proxy only for a structurally singleton pattern class; otherwise the check runs per
pattern, with fresh-batch probability only from exact masses under a declared iid finite-support law (v3 §0). At most
Bell(M) patterns (RES:183): enumerable at M ≲ 12, class-level formulas beyond (RES:200, open).

## 4. Soundness

**What NONZERO gives.** NONZERO on (C, k ≤ 3, pattern p, shape S) implies N(c; S, p) > 0 for all c ∈ C. Under (S3) and
(S4), that is the Lean `AboveP` form for READOUT_COHERENCE (I1 §1). The other premises have no Lean consumer of their (L)
part yet (R1 M6).

**It rests on:** (S0) the program is built at the engine's derived exponents (a derivation error moves the program
checked); (S1) graph = model; (S2) the obligation is the rule instance's own term; (S3) T1a Thm C identification:
unconditional for Tier 1 only, needs NA and fixed M, no rate; (S4) NA at every kink, by GRAM pivots; (S5) LimitIR = the
Master Theorem limit (REP), by differential tests against `tp/` and finite width; (S6) enclosure correctness, verified in
Lean for landed stages (§6), else no decision.

**It does not imply:** a width threshold; k > 3; another B, P or L, or upper halves (except §2.6); constants outside C;
other patterns or a.e.-in-data; the Q ≫ n regime; persistence. A STRADDLE is a refusal, not evidence.

**Use of RR.** 6.1a: evaluate at c0 or on a box containing it, never by transfer. (FP): N = A·E[F²] with F(c0, ·) ≢ 0
has the zeros of A near c0, so a WB-certified F ≢ 0 plus a closed-form prefactor A (an lr multiplier, a β polynomial)
gives N's zero set near c0.

## 5. Cost per release model

Shapes (lead-checked):
- **Dense Llama** (`experiments/demos/plan.py:31-32`, `experiments/release/sweep.py:44-58`): width 256–2048; depth 4
  (demo) or 8 (proxy); seq 1024; batch 256, i.e. 2.6e5 tokens per step; SwiGLU; head_dim 64 with qk RMSNorm; vocab 50304;
  AdamW on everything.
- **DeepSeek-V4.1 proxy:** width 512, depth 2, 8 experts with top-k, mHC + Sinkhorn, B = 128 at the P stage.
- **Kimi K3:** KDA + gated MLA, LatentMoE, SiTU-GLU, depth read; its batch was not verified.

Premise lists are ESTIMATED from the primitives' `assumes` (A1).

| Model | Premises (estimated) | u = 0 quadratic premises, any M | M_c = 1, k ≤ 3 | Token-wise cells at release M | Attention / routing at release M |
|---|---|---|---|---|---|
| dense Llama | RC_GENERIC, SUMMED_BACKWARD, MOMENTUM, PRODUCT_CHANGE (SwiGLU, attend), NONCANCELLING (residual adds), TRAINED_ALIGNMENT | 2-D pair scalars: feasible at MLP-only sites (§2.6) | SGD/Muon k ≤ 3; AdamW k ≤ 2 (k = 3 needs ~7e8 nodes) | open route (CONJECTURE): O(k) dims + M-th powers; the SwiGLU gate at P ≥ 2 is CELL_OPEN for identification (RR §4) | CELL_OPEN: head_dim-64 logits are not TP scalars (RR X6 needs d_head ∝ n) |
| DeepSeek-V4.1 | above + routing atoms (RANDOM_LIMIT_ENVIRONMENT), hyper-residual PRODUCT_CHANGE, top-k ties | as Llama | as Llama + an (E−1)-dim router orthant (E ≤ 4 closed form) | as Llama | the router is a shared coordinate; top-k ties are ATOM |
| Kimi K3 | above + scan memory sums, depth-read query, gates | as Llama | scan length 1 only | as Llama | the scan over P couples positions |

- Width never enters the cost. Depth enters linearly, with an e^{c√L} Lipschitz inflation at α = ½ (M §5).
- Every release-M column inherits the Q ≫ n identification gap.

## 6. Verified core, and the deletion list

**Certificates.** An untrusted oracle (float64 / Arb) proposes node values with a witness each (an interval Cholesky, a
closed-form atom, quadrature data (h, strip a, tail cut, sum), WB boxes with Φ brackets); the verified checker recomputes
every node in Rat / dyadic balls. This is T's option (ii), and CLAUDE.md's "Certified derivations".

| Stage | What | Lean today | Size |
|---|---|---|---|
| 1 | pre-pass ZERO / SIGN / REFUTED (§2.4) | `Core/Support` checks exist | S–M |
| 2 | native `premise-nz` op: CF kernels, steps 2–3 DAG at M_c = 1 | `Proofs/Coefficients/Check.lean` is a kernel-`decide` Rat-interval checker over a constants box (atoms sqrt, gauss, cdf, arctan, π), for the repo's own generated certificates, whose generator stops at steps ≤ 1 (R1 S6). User models need a native core op: port these atoms | M |
| 3 | WB: interval Cholesky, Φ box mass | Φ brackets exist (`CdfCheck.lean`) | M |
| 4 | smooth atoms, d ≤ 2, Taylor cells | Mathlib has Taylor remainders and `trapezoidal_error_le_of_c2` (O(h²)) | L |
| 5 | strip trapezoid, nested Adam, orthants r ≥ 4, class-reduction Fourier inversion | Mathlib lacks the strip bound, Euler–Maclaurin, erf, Isserlis (T, grep-verified) | XL |

S3 and S5 stay Stated or under differential test. Until a stage lands, its premises are not decided (CLAUDE.md "No
Python twin").

**Decided once stage 2 lands (stage 3 for WB):**
- READOUT_COHERENCE_GENERIC's (L) part at M_c = 1 (SGD/Muon k ≤ 3, Adam k ≤ 2). It replaces the seeded grid in
  `tests/test_readout_coherence.py` at those shapes and decides the logsigmoid-type zero at c0.
- MOMENTUM_NONCANCELLATION's quadratic form in the same cells.
- NONCANCELLING_CHANGE_TERMS at fixed m.
- PRODUCT_CHANGE's lower half at M_c = 1.
- SUMMED_BACKWARD at u = 0 for every M (§2.6).
- v3's fixed-point numbers: Task 5 item 3's hand certificates ("pairs rational r > −1, triples rational leading minors
  of Σ_X"), MEAN_K3_DATA at the user's (β1, β2), DECAY_TANGENT, LOGIT_FIRST_ORDER (SGD), IN_LAW_ALIGNMENT given r̂.

**Theory work replaced (named per R1 S2):**
- RR 5.4 / 6.1b radius certificates for (L) scalars;
- the (R, M) half of RR §7 open problem 9 (the D1-decidability half stays);
- the c0-specific certificate design in v3 Task 5 item 3;
- dichotomy rounds aimed at certifying c0, which RR 3(b) shows could never deliver.

**Not replaced:** the a.e.-in-c dichotomy over all (k, B, P, L) (the only statement spanning every axis, the basis of
the "generic" wording) and RR's open release cells (O2-a, O2-b, O1-a2, ...) that serve it; axis transfer (U);
identification (Tier 2 (MB), NA, rate, Q ≫ n); data-law masses beyond a declared law, t0, C, UNIFORM_MARGIN;
RANDOM_LIMIT_ENVIRONMENT.

## 7. Obstructions

| Category | Premises / parts | Why computation cannot decide it |
|---|---|---|
| Growing axis | B, P, uses, depth, steps > 3; k(n); "within constant factors" | one point per computation; witnesses vanish first at k = 4 or at even L |
| Not a number | RANDOM_LIMIT_ENVIRONMENT, UNIFORM_MARGIN, SMALL_LR_SUPPORT, TRAINED_CLT, exponents, tie sets | a probability over ξ, a sup over data, a t → 0 limit, a rate; for a continuous Θ(ξ) with a zero, no finite box cover excludes 0 |
| Exact zeros | tied rays, odd-k parity, class balance, complementary supports, CE sum-to-zero | intervals give [−e, e]; only the pre-pass decides. Near-zeros cost ~log(1/\|N\|) (analytic) or poly(1/\|N\|) (kinked) |
| Atoms | sign / Lion at k ≥ 2 (Lion's atom arccos(ρ)/π), top-k ties, kinks on atoms | discontinuous in the covariance at degeneracy; ATOM unless an NA pivot is certified |
| Data | INIT_NONATOMIC, every fresh-batch claim | per pattern; masses need a declared law; worst case over laws is 0 |
| Identification | every NONZERO | T1a Thm C has no rate; Tier 2 (MB) for SwiGLU; Q ≫ n at release |
| Shared coordinates | attention over P, BOS / position tables, tied rows, routers, scans | the class reduction fails; generic bound 2M(u+1) ≫ r ≤ 5 |

## 8. Referee record

R1 (adversarial): M1–M7 and S1–S6 all accepted (class reduction as open route; interval Cholesky in WB; SUMMED_BACKWARD
as a ratio with conditions; u = 0 column; reach at M_c = 2; (S0) and `AboveP` scope; randomized tier refused on "No
Python twin"; named replaced work; T3 gaps relabelled; heavy-ball witness corrected; quotes fixed). R2 (cold): all
must-fix accepted (§6 gated by stage; consistent reach; build / stop / start; terms; length). Not re-refereed after the
fixes; the lead re-checked the heavy-ball arithmetic and the WB repair. The class-reduction route stays CONJECTURE.
