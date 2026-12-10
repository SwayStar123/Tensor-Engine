# P450 follow-ups 3, 5, 6, 7: implementation specs (after PR #670)

Base: PR #670 (`cl-p448-interval-upper` @ 0114490b72), branch line numbers. P450 = `origin/pro-answers:results/
pro_answers/P450.md`; R2-X, T1c, T2, T3 = its parts; A# = items of `results/audits/p450_engine_audit.md`.

## 0. Conventions and one shared design decision

- **Steps and alignment.** Step k reads θ_{k−1} (T1c §1); (LA) means ρ_k(S) has a nonzero limit. The engine's aligned
  reading is a sum's coherent count (`rules.gradient_common` :320, `vocabulary._gradient_coherence` :134,
  `base.backward_coherence` :1652, base.py:1646); k ∈ K_S means it is attained at step k. `onset._recurrence` :1284
  (`scale = TRAINING if aligned and k > 1`) assumes K_S ⊇ {2, 3, …} for every sum read aligned: the blanket premise
  P450 refutes (T1c §0 item 2; Theorem E item 3).
- **D0: K_S moves attainment, not the upper reading, unless a trained CLT holds.** k ∉ K_S gives ρ → 0, not a CLT size,
  and degenerate reads can be slower than CLT (R2-B Prop 4.4: √n/log n, n^{1/6}). The trained CLT (R2-B Thms 1, 3)
  holds only in the row-wise class (SGD ± mom ± wd or Muon on matrices; entrywise rules on vectors and scalars; (RS),
  (D)). Only there may the upper read k ∉ K_S at init coherence (stating `TRAINED_CLT`). Elsewhere, e.g. AdamW on
  hidden matrices (the release run, `experiments/release/arms.py`), the upper stays aligned and K_S changes only what
  is attained and stated.
- **Constants.** (LA) is proved for t ∈ (0, t₀(k)) (T1c Thms 1, 4) and per constant region (CE-3a); the engine decides
  the base-lr component meeting 0 and states the rest (`SMALL_LR_SUPPORT`).

## Task 3: restate the alignment premises (replaces the blanket `TRAINED_ALIGNMENT`)

**Implements.** P450 §2 Theorem E items 2–4, §4.5, §5 (bullet 1, "In-law cells"); T1c Prop 3.1(ii)–(iii) (Program G),
§4.1 (CE-3a), §2.1 (NA₀(iii)). Audit A2, A5.

**Code sites.** `onset.py`: docstring :10–11 ("Generically: …"), `Onset` docstring :608 ("liveness only grows"),
`TRAINED_ALIGNMENT` :63, `_orders` :1154–1167, `alignment_params` :832, `gradient_rests` :863, plus new
`in_law_sources(derivation, optimizer)` and `support_shifted(graph)`. Also `assumptions.py` (two `Stated`),
`solve.py:4094` (placement), `tp/compare.py:386` `ALIGNMENT_NOTE`, and the derivation goldens (stated lines only).

**Decision.** Graph-derived, in Python with no Lean (stating more is the conservative side). An in-law source is a
trained parameter with no growing dim, or a score op whose init order vanishes (H_unif), whose init gradient is odd
under a certified flip (`measurable` parity, extended to gradient contractions) and whose transform is scale-invariant
(`noise_powers[0] == 0`) with eps below that gradient's CLT size (`_eps_at` vs the init gradient; else linear, "3, D").
`IN_LAW_ALIGNMENT` goes on every parameter downstream of a source; `SMALL_LR_SUPPORT` on parameters reading a sum over
an activation with breakpoints whose input a trained parameter enters additively (`Rescaling.param_summand`).

**Stated (exact wording).**
- `TRAINED_ALIGNMENT`, renamed "alignment from step 2": "onset reads every sum it reads at the training scale as
  aligned at every step k >= 2 (`onset._recurrence`): it assumes each such k is in the sum's set K_S of steps whose
  alignment ratio has a nonzero limit (P450 Theorem E items 2-3). K_S is a set, not a half-line: a width mean of
  preactivations misses step 2 under every optimizer (P450 T1c Prop 3.3, T3 Thm 2.3) and an in-law gate can miss step
  3 (Program G, T1c Prop 3.1(iii)); no step is derived to be in K_S. The orders listed (`Orders.trained_alignment`)
  differ at the fixed point from the init-coherence recurrence (`Orders.lower`), so each holds at a step only if every
  sum it reads has that step in K_S. Stated on a parameter whose update, or whose op's output change, is listed."
- New `IN_LAW_ALIGNMENT`, "alignment in law": "a trained tensor with no growing dim (a scalar gate, a depth or router
  logit), or attention scores at a vanishing init scale, has an init gradient whose width limit is zero (odd under a
  sign-symmetric draw, `measurable`). Under a scale-invariant step whose eps is below that gradient's CLT size, its
  first step is the sign of a sqrt(n)-scale fluctuation: the alignment ratio of every sum downstream converges in law,
  not in probability, with a deterministic |ratio| at step 2 (P450 T1c Prop 3.1(ii); T1b Thms 2.2, 3.4; Theorem E
  item 4). Its orders hold in law. From step 3 the law may put an atom at zero: probability 1/2 on open base-lr sets
  under sign and Lion, and under Adam on beta2 = beta1 (2 + beta1) (Program G)."
- New `SMALL_LR_SUPPORT`, "liveness at small base lr": "onset's liveness (a sum of structurally nonzero terms is
  nonzero; liveness only grows) is generic in the base constants on the component of base lr meeting zero. A trained
  parameter that shifts a kink's input can make two live factors' supports disjoint, and a sum over them zero at
  every width from some step on, at O(1) base lr and under every optimizer (P450 T1c CE-3a: from step 1 + beta0 / t
  under sign descent). Stated on the parameters whose orders read a sum over such a kink." Docstrings :10–11 and :608
  cite it instead of asserting genericity.

**Plants** (only if the predicates return bool). `in_law_sources` fires on Program G under sign, and is silent on a
GELU MLP + Adam and on Program G under SGD. `support_shifted` fires on CE-3a's biased relu pair, silent on SwiGLU.
**Validation.** Unit (`tests/test_alignment_premises.py`): where each statement sits and is absent, on Program G (sign,
Lion, Adam (0.1, 0.21) and (0.9, 0.999), SGD), CE-3a and the dense Llama replica. Cloud (`GraphModel`): Program G at
n = 2^12…2^16 with 8 seeds per optimizer. Δα₂/t should take P450's two values (sign, t = 0.4: {0, 2}) with
frequencies inside a binomial band around ½, and Adam (0.9, 0.999) should show no zero branch.

**Release models.** No exponent moves. `IN_LAW_ALIGNMENT` lands downstream of the first attention layer in all three
(μP 1/d scores give H_unif under AdamW), and downstream of the routers (V4.1, K3), the mHC scalars (V4.1) and the
AttnRes depth logits (K3). `SMALL_LR_SUPPORT` is absent (SwiGLU is smooth). **Size:** S–M (~150 src lines, ~200 test
lines, golden churn).

## Task 5: the k_S rule

**Implements.** P450 §2 Theorem E items 2–5 and its primitive × optimizer table, §5 bullets 1 and 3–8; T1c §2.1, §3
(C1–C9), §4.1, §5 (Thm 4); R2-C §2.5 (M4), §2.6, §3.1 (Euler), §5; R2-E §0 (Lemma F), §2.2 (C6), §2.3
(tight-coefficient rule); T2 §4(d) (C1–C3).

**Code sites.**
- New `tensor_engine/alignment_steps.py` (K_S per sum per step). Primitive hooks `sum_cells(op)` (summed axis → cell
  kind) and `support`; Euler reuses `rescaling(op).degrees`. `calculus.Transform` gains derived properties only:
  `step_class` (linear / entrywise scale-invariant / spectral, from `noise_powers[0]`, `entrywise`, `Orthogonal`),
  Adam's (β₁, β₂), Lion's nonvanishing momentum sign (M4).
- `_recurrence` :1284: `scale` becomes per sum, via a new `Assumptions.unaligned_sums` filled only under D0 (precedent
  `copy_common` :2544), read by the four coherence sites of §0. `_orders` :1160 lists only orders reading a sum with an
  undetermined step; `Orders.first` :806 becomes the first k from which every sum read is certified in K_S.
  `solve.py:4094` places statements; `NEVER_ALIGNED` goes into `Derivation.decided`.
- `measurable.py`: parity over the unrolled forward, backward and update program (T2 C2; optimizer maps are odd).
  `soundness.check_homogeneity` executes f(s·y) = s^p f(y).

**Decision,** per sum S (a growing-axis contraction) and step k = 2 … fixed point.
1. **Exact zero, k ∉ K_S:** an `onset` zero flag at θ_{k−1}, or disjoint factor supports from `support` rules (relu:
   {x > −b}) on `_values`' constants. At k ≥ 2 this is decided only where the constants are frozen or move to the side
   they start on (zero-init trained biases in relu(h + b₁)·relu(−h + b₂) are disjoint from step 2).
2. **K_S = ∅, only from P450's list:** C1 (`onset.invariances` ANY / SCALE, Euler p = 0 included); C2 on the unrolled
   program; C6 (a W-free factor against a centred, W-row-local one); the tight-coefficient composition; M4 (Lion, a
   relu unit, a frozen readout, each unit's gradients nonnegative multiples of one vector). Never a zero jet, a
   sign-type level-1 zero, or "no symmetry found" (the D2 Stein zero).
3. **Mean-type** (a growing-width contraction of a preactivation against a constant, under a zero-mean symmetric
   independent readout): C2 on the step-1 tangent decides 2 ∉ K_S for every step class (T1c Prop 3.3; SGD: T3 Thm
   2.1). k ≥ 3 needs the MM certificate (two-layer; M ≠ 0, or L ≠ 0 under Adam with β₁ ≠ β₂, R2-C Thm M2); otherwise,
   and always under Muon, it is undetermined.
4. **⟨y, dy⟩ at a normaliser:** compose `degrees` from y to the scalar output. p = 1 gives K_S ⊇ {2, …} (R2-C §3.1;
   B > 1 via Σχ_u f_u); p = 0 gives ∅; anything else is undetermined.
5. **ΔW·x, ΔWᵀ·dz, own-W φ change, residual adds, vector gates:** K_S ⊇ {2, …} at small lr under `INIT_NONATOMIC` (T1c
   Thm 1). Vector gates also need (RS_lim) (audit task 4).
6. **In-law cells:** 2 ∈ K_S in law; k ≥ 3 undetermined. Betas on β₂ = β₁(2 + β₁) are flagged by an exact check.
7. **W₀·Δx_built:** never ∅ (R2-G Thm 2.1).
**Lean vs Python.** Python searches, classifies and assembles K_S. Verified-core checkers (`formal/TensorEngine/Core/`)
check every ∅ and "∈": (a) support facts, each a `support` rule instance; (b) C2 over GF(2)^P, local propagation per
instruction plus final disjointness (P450 §6: clean); (c) degree composition, p ∈ {0, 1}; (d) the C6 (with Lemma F)
and M4 predicates. Without the core every step stays undetermined, stated. `support`, `flip_parity`, `degrees` are
rule data, tied to torch by `check_homogeneity` and the existing checks.

**Stated / decided (exact wording).** `TRAINED_ALIGNMENT` is removed from quantities whose sums are all certified in
K_S from the fixed point on.
- `INIT_NONATOMIC`, "init non-atomicity": "each kink argument at init has an atomless limit or is an exact structural
  zero (NA0(i)); each trained tensor's active-set gradient sums are nonzero almost surely, an empty active set only as
  an exact finite-n zero, never a kink right after a norm under a sign-type step (NA0(ii) amended, P450 R2-C §3.3);
  each scalar parameter's init gradient has a nonzero limit (NA0(iii)); and the level-0 ratio rho_* (an init-limit
  expectation, T1c §2.1) is nonzero. Then the sum is aligned at every step k >= 2 for small base lr (T1c Theorem 1)."
- `TRAINED_CLT`, "trained CLT rate": "a sum certified unaligned at a step is read there at its init (CLT) coherence:
  sound in the row-wise class (SGD +- momentum +- decay or Muon on matrices; any entrywise rule on vectors and scalars)
  under rank stability (RS) of each two-sided hidden matrix and a bounded crossing density (D) of each kink argument
  (P450 R2-B Thms 1, 3); where (D) fails the rate can be slower (R2-B Prop 4.4)."
- Decided, never stated: `NEVER_ALIGNED`, "sum never aligned": "K_S of <sum> is empty by <certificate>: the derived
  step is stable, but its maximal update is not attained through this sum."

**Plants** (fault rejected / clean accepted). Support: relu(h + b)·relu(−h + b), b > 0, claimed disjoint / zero-init
biases. C2: a dropped bilinear sumset / CX0 constant-folded; it also certifies nothing on a = x + y, b = xy² − x²y and
on D2. Euler: a gated downstream claimed p = 1 / final RMSNorm → linear readout. M4: a trained readout claimed ∅ / a
frozen readout. `check_homogeneity`: SiLU declared degree 1 / relu.
**Validation** (cloud `GraphModel`, ≥ 3 seeds, null-calibrated bands). MM mean-type (two-layer relu, B = 1) under sign,
Lion and Adam: m₁/t → 0, m₂ ≠ 0 (R2-C §2.7). Lion + relu + frozen readout: the M4 identity holds to rounding, ∅ via M4
only. D2 stays undetermined; CE-3a gets no certified 3 ∈ K_S; Program G gets 2 in law, 3 undetermined. Models B–D
(`test_interval_upper.py`) and fuzz 25 / 34 unchanged; an SGD LayerNorm MLP drops its spurious step-2 peak only under
`TRAINED_CLT`.

**Release models.** AdamW keeps the upper reading (D0), so no coefficient moves. They have no mean-type cell, and C2 is
not expected to fire (SiLU is not odd), so `TRAINED_ALIGNMENT` stays, undetermined, on most deep orders. The final
norm's Euler p = 1 waits on §A4. Exponents can move only for SGD / Muon grid models in the row-wise class.
**Size:** XL, split as 5a (support pass + `unaligned_sums`, M), 5b (C2 unrolled + Lean checker, L), 5c (Euler, C6
and M4 checkers, M), 5d (cells, M).

## Task 6: onset windows

**Implements.** P450 §2's onset paragraph, §1 rows T3.4 / T3.5, §5 "Growth"; R2-G §1 (onset LP Definition, Thm 1.1,
Cor 1.2, Prop 1.3, "Engine reading"); R2-F §2 (Lemma E, Thms 2.1–2.3); T3 Prop 4.1. Audit A8.

**Code sites.** `Orders.first` :806 (None for a width-growing deficit); `_recurrence` :1335 (the round-limit cut); new
`Orders.onset_window(quantity, name) -> OnsetWindow(sigma, log_factor, cls, certificate)`, using `solve.py`'s
exact-rational LP. Delete `linearized_logarithmic_onset`, `LogarithmicOnset` and `linearized_log_growth_factor`
(:82–124), whose only callers are tests.
**Data,** per scaling ray (`ray_label`): deficits d_i = steady_i − fixed_i of the quantities left below steady at the
fixed point; slope matrix A in x_i = q_i / steady_i, row i the exponents of the monomial (a `solve.state` rule
instance) writing q_i's per-step increment. Refuse unless A ≥ 0 and the rates are positive and bounded.

**Decision.** σ* = max{σ : (A − I)δ ≥ σ1, 0 ≤ δ ≤ d}, by exact LP with primal δ and dual y of equal value; report the
window [n^{σ*}, n^{σ*} log n] steps, or Θ(n^{s}) without the log under Prop 1.3 (α > 0, activation closure of argmin
d/α is everything). σ* = 0 gives O(log n); Θ(log n) only in the proved classes (T3 Prop 4.1; R2-F Thms 2.2, 2.3). The
coefficient ½/ln r is undetermined (κ* > 2 is a constant).
**Lean vs Python.** Python extracts A and d and solves. The verified LP checker (exact dual) checks (δ, y), and each A
row is a checked rule instance. Add claim `onset_lp_window` (`tensor_engine/claims/`): R2-G Thm 1.1 in the Euler-step
model, in Lean (P450 §6: clean), `used_by` `Orders.onset_window`.

**Stated.** New `MONOMIAL_ONSET`, "monomial onset growth": "a quantity the recurrence leaves below its steady order at
its fixed point grows by a per-step increment that is a positive multiple, bounded above and below, of one product of
the normalised sizes of the quantities it reads (P450 R2-G §1's model, Euler steps): no cancellation within an
increment. Its onset then takes between c n^sigma* and C n^sigma* log n steps, sigma* the onset LP's value (R2-G Thm
1.1); Theta(log n) only in P450's proved classes." Nothing is removed (`first` returned a silent None).

**Plants.** LP checker: the fault is A = [[0,3],[1,2]], d = (1,10) certified at σ = 2 (min d/α) or at the Perron
value; the clean case is σ* = 11 with δ = d, y = e₂. Refusals: a negative A entry; d_i ≤ 0.
**Validation.** Exact ODE / Euler tests (numpy) on R2-G §1.4's rows: σ* = 11, 11/3, 1 (n log n), ½.
`test_provenance.py`'s deficient-state model (:925) gets a window. Cloud: R2-F's deep linear (L = 2) and two-layer
tanh nets, n = 1024…8192, 3 seeds, with τ − ½ ln n/ln r = O(1).

**Release models.** No coefficient changes. A window replaces None wherever `first` is None today (to be measured; the
K3 depth stack's `NORMALISER_ATTAINED` path is the candidate). **Size:** M (~300 src lines, ~400 Lean lines for Thm
1.1, ~200 test lines).

## Task 7: discharges P450 allows

**Implements.** R2-G §2 (Thm 2.1, "Decision"); T1c C1 / C2 and Theorem E item 2 (level 0, fixed batch); T3 §T3.3
Prop 3.1 and R2-F Cor 4.2 (rewording only). Audit A9, A10.

**(a) Readout coherence, first step** (`assumptions.readout_coherence` :581, `provenance.coherent_readouts` :1570).
- Discharged: the branch without a sign-flip reason, for the first upstream step on one sample, one use per matrix,
  W iid Gaussian, an odd nondecreasing step map ≢ 0 (`Transform.keeps_sign`). Under coupling (Thm 2.1(c)): SGD at
  every κ, sign-type at κ ≥ κ₀, met wherever coherent and CLT gains differ (κ = fan_in/fan_out grows there).
- Wording: "For the first upstream step on one sample, one use per matrix, W iid Gaussian: derived (P450 R2-G Thm
  2.1). The change through W's own transpose is live iff E[Z psi(Z, zeta)] != 0, true for every odd nondecreasing
  step map psi not identically zero. With the backward depending on W x0 the theorem gives a lower bound, for SGD at
  every fan ratio and for sign-type steps once fan_in/fan_out exceeds a constant, which holds along every ray where
  the coherent and CLT gains differ. Later steps, a batch and a reused matrix stay assumed."
- Lean (both clean): `odd_monotone_stein` (ψ odd, nondecreasing, ≢ 0 ⇒ E[Zψ(Z)] > 0), and Thm 2.1(a)'s
  ‖W₀b‖² = ⟨a,b⟩² + ‖W_⊥b‖².

**(b) `FIRST_STEP_ALIGNMENT` (:2209) and `UPDATE_INPUT_ALIGNMENT` (:1490) on own inputs** (`rules.tested_use_stated`
:393). Discharged where B·T grows along no axis and the tested input is one the update was built from: ν ~ r/fan_in → 0,
and T1c C1 (Thm 4.1's F(r)) gives k_S = 2 deterministically. They are replaced by `INIT_NONATOMIC` + "batch Gram of the
column preactivations nonsingular, every chi_u nonzero" + `SMALL_LR_SUPPORT`, and kept where B·T reaches a growing fan
or the input is fresh (§A1).

**(c) `USE_SUM_NONCANCELLATION` (:1533): reworded, not discharged.** γ = 1 iff E_ξ[χ dy K] ≠ 0, a data premise.
Wording: "...has a nonzero population coherent part (P450 T3 §T3.3: gamma = 1 iff it is; an exact zero at every n
gives gamma = 1/2; a zero only in the limit leaves gamma <= max(1/2, 1 - 1/(2c)) at P = n^c, R2-F Cor 4.2). A data-law
premise: no graph certificate decides it; the sampled check validates it at the base build."

**Plants.** (a) The predicate keeps the statement (fires) on a batch-2 readout, a reused matrix and an even step map,
and discharges a one-use B = 1 readout under sign (clean). (b) It fires on B·T growing with width, clean at fixed B·T.
**Validation.** `tests/test_readout_coherence.py` gains R2-G's κ = 1, 16, 64 table (n_out = 256). ρ_op must fall in
the calibrated band around 0.7071 / 0.8246 / 0.8958 (SGD) and 0.6397 / 0.6689 / 0.7179 (sign), and above 2.1(c)'s
coupled bounds. The `first_step_alignment` check stays as (b)'s regression.

**Release models.** No exponent moves. `READOUT_COHERENCE` narrows to later steps, batch and reuse on fan_in > fan_out
uses (GQA K/V, MLA compressions, expert down-projections). `FIRST_STEP_ALIGNMENT` is discharged where B·T is fixed.
**Size:** S–M (~120 src lines, 2 small Lean claims, ~150 test lines).

## A. Where P450 is ambiguous or seems wrong against the code's semantics

1. **Fixed batch.** Theorem E trains on one fixed batch; the engine reads fresh batches. C1 on a fresh input needs a
   population coherent part (T3.3; R2-F Cor 4.2 is two-layer only). "Per region" presumes constants (β₀, t).
2. **k ∉ K_S gives no order** (R2-B Prop 4.4: slower than CLT), hence D0: A5's "scale per step from K_S" is sound only
   in the row-wise class, which excludes the release optimizer (Adam / sign / Lion on hidden matrices are Outer, §1,
   §7 item 1; their in-law limits are "assumed", §5).
3. **"Width / position / batch means."** The proofs (T1c Prop 3.3, T3 Thm 2.3, R2-C M1–M4) cover width means of a
   preactivation under a zero-mean symmetric independent readout and zero-init biases. A position or batch mean is
   ΔW·x̄ (C1, live); a zero-init readout is outside MM (undetermined).
4. **Euler p = 1 is proved for a scalar output per example.** Vocab cross-entropy needs the loss-level descent
   identity along step 1 with z₀ → 0: one lemma not in P450. Referee it before 5c.
5. **The onset LP is single-monomial, single-axis;** engine rows are max-plus sums. Solve per ray; for sums the lower
   bound takes every term's constraint and the upper a convex mix (weighted AM–GM), equated by minimax. Needs a
   refereed lemma; until then report [σ_lo, σ_hi]. Its rate premise is an alignment premise (K_S), and ½ ln n/ln r
   needs κ* > 2, a constant.
6. **C4, C5, C8 need constants** (regime limits at t, Hermite coefficients); M4 needs χ_l < 0 on an event (MSE, B = 1)
   and fixed-direction histories, met by no release model. All undetermined beyond these cases.
7. **H_ε at the CLT scale.** In-law cells need √n ε_n → 0, but `solve.size_eps` sizes eps at the trained gradient; a
   source whose eps exceeds its CLT gradient steps linearly (3, D), so task 3 checks eps against the init gradient.
8. **W₀·Δx_built is "live in exponent" for the first upstream update only;** later steps are open (R2-G §2).

## B. Dependencies and parallelism

- **3 → 5:** shared `onset._orders`, `alignment_params`, `solve.py:4094`; 5 reuses 3's sources and `SMALL_LR_SUPPORT`.
- **6 ∥ 3** (disjoint sites). 6 conflicts with 5 on `Orders.first` and the round cut: merge 6 before 5a, or rebase.
- **7 ∥ 3, 6.** 7(b) needs `SMALL_LR_SUPPORT` (3) and `INIT_NONATOMIC` (5): land 7(a, c) now, 7(b) after 5a.
- **5b** (C2 Lean checker + claim) can start now: no Python consumer yet.
- **Outside the batch:** audit task 1 (Adam β domain) precedes 5's Adam cells; audit task 4 ((RS_lim), norm → kink)
  supplies premises 5 cites, or 5 states them. **Waves:** 1 = 3, 6, 7(a, c), 5b; 2 = 5a, 5c, 5d, 7(b).
