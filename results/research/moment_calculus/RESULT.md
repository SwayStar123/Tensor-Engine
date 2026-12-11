# Moment calculus: can each moment `Claim` become a computed, certified query? (2026-12-11, research)

Master c2b094b. Branch `cl-moment-calculus`. Swarm: 4 census slices (`census{1..4}.md/.tsv`), `measure.md`, two independent
designs (`design_A.md` exact symbolic decider, `design_B.md` certificate checker), one adversary per design
(`adversary_A.md`, `adversary_B.md`), two Lean prototypes (`prototype.md` + `prototype/`, `prototype2.md` + `prototype2/`),
a cold referee (`referee.md`, §9). Labels: **QUOTED** (path:line), **PROVED** (built in Lean here, or an argument the lead
checked), **MEASURED** (command given), **CONJECTURE**. Given and not redone: primitive_calculus §2.3 (law domain
Iso/Co/Prod/Sum/Atoms/Dict/Opaque; evaluator tiers closed form / certified quadrature / Laplace-Fourier; Lean checker by
dyadic intervals) and compute_not_prove (a computation decides a value at a point (L), never uniformity over a growing axis (U)).

## 1. Verdict

**Build two small calculi, not one moment calculus. "Every moment claim a computed query, a new claim costs nothing" does
not hold for this corpus.**

1. **The corpus is mostly not moments.** Of 1,421 claims, 248 (17%) have *any* conjunct a moment procedure could decide
   (114 YES, 134 PART); 561 are limit theorems, 288 pointwise algebra, 199 engine meta / witnesses, 63 recursions
   (MEASURED, census TSVs, §2). Only 117 (8%) are Gaussian by kind, and only 4 of the 118 claims mentioning `gaussianReal`
   feed a number the engine reads (`measure.md` §1).
2. **The bespoke cost is already thin.** The per-claim `_identity_holds` theorem has median 3–4 lines; the work sits in
   shared helper lemmas with many users. Replacing a claim's proof deletes ≈5–15 lines, not hundreds (§2, §5).
3. **What does pay, both built here (PROVED, Lean, only `propext / Classical.choice / Quot.sound`):**
   - **Gram calculus** (distribution-free second moments of linear forms; `prototype2/`, 196 lines + 7-lemma hypothesis
     vocabulary): **20 generated claims re-proved, each typed as `<claim>_identity`**. It is the largest decidable family
     (DISTFREE-SOS, 111 of the 248). It unifies 8 partial Gram helpers that the repo re-grew per area (§6 E2); a new
     claim of the family costs 5–15 lines. Lean-only: its content (∫, L², IndepFun, symbolic `Fin n` sums) is not a
     computation.
   - **Half-line Gaussian moment decider** (`prototype/`, 113-line Lean-core-only decider + 415-line soundness proof):
     exact E f(Z), Z ~ N(0, v), every v ≥ 0, for f piecewise polynomial on the two half-lines (relu, |·|, leaky at rational
     slope, relu′, sign, z, closed under + · powers), **10 theorems: 8 claim conjuncts across 6 claims** (+ 1 out-of-claim
     spot check). This is the only part that fits "the implementation is the calculus": compiled into the core it gives
     the engine the exact Gaussian moments of any such activation with no per-activation claim, and it subsumes ≈185
     lines of single-variable Gaussian moment lemmas re-proved in 9 places (§6 E1).
4. **Do not build** design A's full exact stack (Price/Mehler, orthant tables, sign-pattern `≤`; ≈1.4k core + 5k proof
   lines for ≈6–7 decided claims, a v = 0 unsoundness, an `≤` that decides none of its worked inequalities:
   `adversary_A.md`) or design B's moment-LP Positivstellensatz (≈1k core + 3.7k proof for ≈15–30 claims; Cauchy–Schwarz
   is not linear-certifiable: `adversary_B.md`). Both are net Lean growth with no consumer.
5. **What it buys, honestly:** soundness and single sourcing of the 4 engine-read Gaussian constants (today Python
   `consts` mirrored in Lean); zero-proof exact moments for future piecewise-polynomial activations; one Gram theorem in
   place of ~8 helper variants; ≈−300 to −500 Lean lines net after migration (§7), not thousands. Test deletion is small
   (§7): the claims are already proofs, and their tests are generic.

## 2. Census (MEASURED: `census{1..4}.tsv`, every claim read by a worker, no keyword classifier)

| kind (TAXONOMY.md) | claims | YES | PART | NO |
|---|---|---|---|---|
| A1 limit / CLT / uniform over a growing axis | 561 | 0 | 0 | 561 |
| P1 pointwise op algebra | 288 | 16 | 14 | 258 |
| S1 meta: abstract interpretation, witnesses, programs | 199 | 0 | 21 | 178 |
| D1 distribution-free moment (in)equality | 150 | 70 | 55 | 25 |
| R1 optimizer / recurrence / SDE | 63 | 1 | 1 | 61 |
| G5 Gaussian structure (conditioning, laws) | 42 | 1 | 8 | 33 |
| G2 Gaussian expectation of a nonlinearity | 35 | 11 | 10 | 14 |
| X1 other (exponent polyhedra) | 28 | 0 | 0 | 28 |
| G1 polynomial Gaussian (Wick) | 19 | 8 | 8 | 3 |
| N1 numeric enclosure | 15 | 2 | 7 | 6 |
| G4 Stein / Price | 14 | 1 | 7 | 6 |
| G3 correlated pair kernels | 7 | 4 | 3 | 0 |
| **total** | **1,421** | **114** | **134** | **1,173** |

Smallest deciding procedure among the 248 YES/PART: DISTFREE-SOS 111, WICK 41 (degree ≤ 4, half on non-Gaussian laws with
stated moments), POINTWISE-RCF 36, QUAD 18, HALFLINE 14, STEIN 9, PAIRKERNEL 8, other 11.
The brief's 1,343 is an older count; `AREAS` holds 1,421 at c2b094b (MEASURED, `python -c 'import tensor_engine.claims'`).

**Recurrence per case.** Identity-theorem spans (theorem line to next declaration): YES 1,661 lines / 114 claims, PART
1,990 / 134, NO 9,081 / 1,173 (MEASURED, spans in the TSVs). They are wrappers: the work is in helpers shared across
claims (`gaussian_relu_sq` 20 uses, `integral_sq_gaussianReal_zero` 56, `weighted_mean_plus_noise_uncorr` 13: MEASURED,
`grep -rnw`). Families that recur:

| family | members | procedure | per-member bespoke lines |
|---|---|---|---|
| E(linear form)² under orthogonality / independence / masks | ≈60 (11+13+16+23 across slices, overlapping names deduplicated ≈55–60) | Gram (prototype 2) | 3–49, median ≈8 |
| Paley–Zygmund / reverse-Markov / small ball (AttnBall) | 8 | DISTFREE (event atoms) | 357 total |
| 1-D Gaussian moments of piecewise polynomials | 8 conjuncts in 6 claims + 9 helper lemmas | HALFLINE (prototype 1) | 1–52 |
| degree-4 moments (kurtosis, fourth moments of weighted sums) | ≈8 | WICK on stated moments | 10–40 |
| symmetric-law brackets E φ(z)² (silu, gelu, gelu-tanh, hardswish) | 4 | POINTWISE + symmetrisation | shared 18-line theorem |
| program master theorem restated per setting | 124 | none (limit) | 1–6 |
| AbsInt obligations | 64 | none / PART at a point | 2–3 |

## 3. The calculi

### 3.1 Half-line Gaussian moments (decider in the core; PROVED, `prototype/Core/Moment.lean`, `Proofs/Moment.lean`)

- **Syntax** `Term := var | const q | relu | abs | leaky s | reluD | sign | add | mul | neg | pow` (q, s ∈ ℚ).
- **Normal form** `Term.norm : Term → PW`, `PW = (p₊, p₋ : ℚ[z], at0 : ℚ)` (f = p₊ on z > 0, p₋ on z < 0, at0 at 0).
- **Decision** `moments t = momList 0 (trim (p₊ + p₋(−z)))`: a list m with E f(Z) = Σ_k m_k τ^k κ_k, τ = √v,
  κ_k = 1 (k even), 1/√(2π) (k odd); `dd (k+2) = (k+1)·dd k` is (k−1)!!.
- **Soundness** (`Proofs/Moment.lean`):
  `theorem sound (t : Term) (v : NNReal) (h : v ≠ 0 ∨ t.norm.mid = true) : ∫ z, sem t z ∂(gaussianReal 0 v) = momVal (√v) 0 (moments t)`.
  The truncated moments E[Z^k 1{Z>0}] are derived from Mathlib's `integral_rpow_mul_exp_neg_mul_rpow` and the Gamma
  recursion. At v = 0 the law is a Dirac mass, so `mid` (at0 equals the average of the one-sided limits) is checked by
  `decide +kernel`; this is the guard adversary A found missing from design A (its R1 is false at v = 0 for degree ≤ 0).
- **Use** per conjunct: reflection `Ops.op z = sem t z` (pointwise, by the existing `*_real` lemmas), `sound`,
  `decide +kernel` on the rational list, `simp`/`ring`. ≈8–12 lines per conjunct (a tactic macro would make it ≈1;
  CONJECTURE).

### 3.2 Gram expansion (Lean library; PROVED, `prototype2/Gram.lean`)

- `PairInt Y := ∀ i j, Integrable (Y i · Y j)` is the only analytic side condition.
- `expand : ∫(Σ c_i Y_i)² = Σ_ij c_i c_j ∫ Y_i Y_j` and `expand_affine` (a constant part).
- Entry rules, one lemma each: orthogonal pair (hypothesis, or `entry_orth_of_indep_centred`), factorised
  (`entry_indep`), row independence (`entry_vec_indep`, `pairInt_vec_indep`), Boolean mask m² = m (`mask_moments`).
- Normal forms: `expand_orth`, `expand_affine_orth`, `expand_mean_noise`, `mean_noise_moment` (with the Cauchy–Schwarz
  bound), `expand_rows`, `expand_ge_diag`.
- Instance = op bridge (`sumFin_eq_sum`, `linear_apply`, `attend_eq`, `residualStack_eq`, existing) + one normal form +
  `ring`/`simp`.
- Why not a decider: the objects are integrals over arbitrary Ω with symbolic index sets; there is nothing to compute.
  The compilable remainder (an entry-kind table zero / diag / factor / unknown acting on a linear form) is CONJECTURE and
  has no engine consumer today (the exponent readings do not need its closed form).

### 3.3 What stays outside (and why), from the adversaries
- exp / erf / Φ integrands (tanh, sigmoid, silu, gelu): no rational normal form; their claims are `∀ v` inequalities,
  so a box quadrature (Core/Gauss) decides a point or a box, not the unbounded v axis (compute_not_prove (U)). The
  shipped `bracketOk` route (distribution-free conjunct + E z⁴ = 3v²) stays (`adversary_B.md` #8).
- Cauchy–Schwarz-type and event (Paley–Zygmund) inequalities: need division, case splits, ∀λ families
  (`adversary_B.md` #3, #5); hand proofs stay.
- Pair kernels (arcsine, Mehler): one claim uses the arcsine row (`sign_product_arcsine`, 378 proof lines,
  `Proofs/SignLaws/Arcsine.lean`), so there is no family to amortise a 1.2k-line Price/Mehler soundness proof.
- 561 limit claims: limit calculus's scope.

## 4. Worked derivations of existing claims (hand, then checked by the prototypes' builds)

| claim (Generated) | derivation | value | claim's constant | status |
|---|---|---|---|---|
| act_relu_forward (Elementwise.lean:34) | relu² ↦ (p₊ = z², p₋ = 0); q = z²; m = [0,0,1·1·½] | v/2 | `second_moment` 1/2 | PROVED |
| act_abs_forward (Elementwise.lean:104) | |z|² ↦ (z², z²); q = 2z²; m₂ = 2·1·½ = 1 | v | 1 | PROVED |
| act_leaky_relu_forward (Elementwise.lean:117) | leaky² = relu² + s²(relu − z)² (pointwise, any real s), each [0,0,½] | v(½ + s²/2) | 1/2, 1/2 | PROVED (s real by the split, not by the decider) |
| shift_gaussian_moments (ShiftExp.lean:24) | z² ↦ [0,0,1]; |z|³ ↦ q = 2z³, m₃ = 2·(2!!=2) = 4, value 4τ³/√(2π) = 2√(2/π)τ³ | τ², 2√(2/π)τ³ | statement | PROVED |
| act_backward_lower relu (ActLower.lean:57) | (relu′)² ↦ (1, 0); m₀ = ½; needs v ≠ 0 (mid fails: at0 = 0 ≠ ½) | ½ | statement has `v ≠ 0` | PROVED |
| step_gaussian_atoms (StepConstants.lean:15–17) | |z| ↦ q = 2z, m₁ = 2; z·sign z the same; z² ↦ 1 | √(2/π)√v, v, √(2/π)√v | statement | PROVED (3 of 4 conjuncts; the 4th is a.e. sign² = 1, not an integral) |
| weighted_sum_orthogonal (StreamMix:31) | `expand` + orthogonal off-diagonals | s² Σ E u_i² | statement | PROVED |
| dropout_noise_sum (Dropout:57) | rows w_i x_i (m_i/q − 1); mask m² = m, E m = q, masks independent of (w,x); G_ii = E(wx)²·(1−q)/q, G_ij = 0 | (1−q)/q Σ E(w_i x_i)² | statement | PROVED (37 lines vs 49 bespoke) |
| independent_update_action (Updates:27) | `expand_rows` + factorised entries | statement | statement | PROVED (9 lines vs 41) |
| act_tanh_lower (ActLower.lean:19) | conjunct 2 `v/(1+3v) ≤ E tanh²` for all v | — | — | NOT decidable by either calculus (∀ v, no closed form); shipped proof stays |

## 5. Prototypes (PROVED; lead re-ran prototype 1's build)

**Prototype 1** (`prototype/`, `prototype.md`). `wc -l`: Core/Moment.lean 113 (Lean core only), Proofs/Moment.lean 415,
Proofs/MomentInstances.lean 186, Proofs/MomentAxioms.lean 18. Lead's rebuild:
`PATH=$HOME/.elan/bin:$PATH LEAN_NUM_THREADS=4 flock …/lean.lock python tools/lean_cache.py build TensorEngine.MomentProto.Proofs.MomentAxioms`
→ `Build completed successfully (3216 jobs).`; `sound`, `integral_denote`, `hmono_moment`, `sem_eq` and the 10 instance
theorems each `depends on axioms: [propext, Classical.choice, Quot.sound]` (`lead_build_prototype1.log`). Instances are
tied to the claims by `example … : <claim>_identity := ⟨…, instance⟩` blocks (or by projecting the claim), so their
statements are the Generated text.
Replaced: the claim-proof conjuncts (≈10 lines: ElementwiseClaims.lean:53, :57–59, part of :61–109, ShiftExp.lean:12–15,
ActLower.lean:73, :226, StepConstants.lean:23–28) and `integral_abs_gauss` (HomMean.lean:89–103, 1 use). The 9
duplicated helpers of §6 E1 (≈185 lines) go only after their users (56 + 20 + 11 + 8 + …) are rewired to `sound`
instances (not done; CONJECTURE that each rewire is ≤ 3 lines).

**Prototype 2** (`prototype2/`, `prototype2.md`). `wc -l`: Gram.lean 196, Instances.lean 250, Axioms.lean 33. Agent's
build `… build TensorEngine.GramProto.Axioms` → `Build completed successfully (3202 jobs).`; the log's 30 `depends on axioms`
lines are all `[propext, Classical.choice, Quot.sound]` (lead checked `build_prototype2.log` with grep; sources identical to the
built copies by `diff`). 20 theorems typed `<claim>_identity`: weighted_sum_orthogonal, add_forward, residual_forward,
sum_of_mean_plus_noise, attend_mean_plus_noise, grouped_member_sum, linear_init_forward, linear_backward_random,
independent_update_action, dropout_noise_sum, attend_backward_values, attend_backward_probs, contract_backward_keys,
contract_backward_queries, noncancel_sum, mul_forward, delta_rule_readout_moment, coefficient_gradient,
gain_param_gradient, broadcast_backward_sum. Bespoke roots 252 lines → 207 instance lines + 196 shared; not attempted:
fourth-moment members (contract_self_diagonal, mlp_init_forward, linear_init_coherent, keymask_hidden_diagonal).

Side effect: `lean_cache.py build` uploaded the prototypes' module objects (8 + 4) to the shared R2 cache (its normal
behaviour; they expire by age).

## 6. Engine findings (each verified by the lead)

- **E1 (duplication).** Single-variable Gaussian moments are re-proved per area: E z² = v at
  ActLower/Gaussian.lean:31, Rates/Gaussian.lean:62, ElementwiseBasic.lean:239, ShiftExp/Gaussian.lean:63 (τ² form),
  Soundness/Rates.lean:25 (v = 1); E|z| at ActLower/HomMean.lean:89, UpdatesBasic.lean:54, and E|z|ⁿ at
  Programs/OuterNG/Swap/OneDim.lean:70 (private); E|z|³ ShiftExp/Gaussian.lean:10 (52 lines); E z⁴
  Limits/Gaussian.lean:210 (43); E relu² ElementwiseBasic.lean:267 (23). ≈185 lines, every one an instance of §3.1 at a
  fixed power (MEASURED, span script on the listed lines). CLAUDE.md "no duplication".
- **E2 (duplication).** The Gram expansion exists as 8 partial helpers: `integral_sq_sum` (SumsBasic.lean:19, 10 uses),
  `second_moment_random_weights` (:41, 7), `weighted_mean_plus_noise_uncorr` (:79, 13),
  `Elementwise.mean_plus_noise_weighted_orth` (ElementwiseBasic.lean:484, 5), `indep_sq_integral` (:370, 4),
  `indepFun_pair_products` (Linear.lean:25, 6), `linear_init_forward_pairwise` (:38, 5), `sum_lower`
  (Positivity/NonCancel.lean:42, 3) (MEASURED, `grep -rnw`). Prototype 2's `expand` + entry rules subsume them.
- **E3 (single source).** The 4 engine-read Gaussian constants (relu/abs/leaky second moments, abs-mean ratio ½) live
  twice: as Python `Fraction` consts (`constants.claimed_second_moment`, constants.py:138; `act_abs`, :416) and as the
  Lean claims they instantiate (QUOTED `measure.md` §1). Not a wrong value; a twin the core decider removes.
- **E4 (certification gap, known class).** `softmax_moments.py` (#681) is float Python with a docstring error bound and
  no core call (MEASURED, `grep -n core`), and feeds unit-scaled attention's `op_scale` (QUOTED, commit e81def3's message).
  This is primitive_calculus's "cert-Py" class for gauge constants, not a new error; a core port is outside this calculus
  (it is a Dirichlet / Laplace tier, §2.3 (iii)).
- Not a finding (recorded): `test_claims.py::test_every_claim_a_derivation_computes_from_is_read_statically` failed in
  the measurement run with `capture_frame` read dynamically, but that run had no compiled core (conservative path);
  unverified with the core, so not reported as an engine bug.

## 7. Staged build plan

| stage | Lean add | Python | deletes | tests deleted |
|---|---|---|---|---|
| S1 Gram library into `Proofs/Common/Gram.lean`; migrate the 20 proved instances | +200 (Gram) | 0 | 20 bespoke roots (252 → 207); `sum_lower` (13) now; the other 7 helpers of E2 (≈110) after their remaining users migrate (Compression, AttnCalc2/Grown, Steps, ReuseRound3, WriteErasure, `mul_backward`) | none (Lean proofs only) |
| S2 Gram fourth-moment entries (squares as variables, stated E X⁴) | +150 (CONJECTURE) | 0 | 4 more claims + ≈8 degree-4 WICK-on-stated-moments claims' roots | none |
| S3 `Core/Moment.lean` into the core (`Core/Api` request `moment <term>`; soundness in `Proofs/Core/Moment.lean`) | +530 (113 + 415) + ≈40 Api | +≈40 binding (term from the activation's piecewise spec); −≈30 (`claimed_second_moment` tables, the 4 claims' `consts`) | ≈10 claim-proof lines; ≈185 duplicate lemma lines (E1) after rewiring ≈100 call sites; the 4 claims' constants and their `Rules/Claims` stubs regenerate from the core value | the per-constant cross-checks of these 4 constants only (CONJECTURE; `test_claims_gaussian.py` is 8 tests, 1 s, MEASURED in `measure.md`) — the generic `test_claims.py` / certificate tests stay |
| not built | exp/erf/Φ, pair kernels, moment-LP | — | — | — |

Net: Lean ≈ +920 added (S1–S3) against ≈ 600–800 deleted once call sites migrate (CONJECTURE; the rewire is the
uncertain term); Python ≈ 0. Every-new-claim cost: 0 for a new piecewise-polynomial activation's Gaussian moments (core
query), 5–15 lines for a new Gram-family claim, unchanged elsewhere.

## 8. Obstructions (candid)

1. **Wrong unit of work.** A `Claim` is a conjunction that mixes moment, pointwise, limit and structural content; a
   calculus discharges conjuncts, so the claim still needs a hand-assembled proof (prototype 1's leaky claim: the
   pointwise bound conjunct stays).
2. **Parametric statements.** Claims are `∀ v`, `∀ s : ℝ`, `∀ n`; a computation decides a point (compute_not_prove).
   Prototype 1 covers ∀ v only because the moment is exactly homogeneous; real slopes needed a pointwise split; any
   exp/erf integrand is a box-only computation.
3. **v = 0 and a.e.** The Dirac law at v = 0 and junk integrals of non-integrable summands make "pointwise rules" a.e.
   rules with integrability side conditions; prototype 1 carries the `mid` guard, design A did not.
4. **Thin targets.** The repo already factored helper lemmas; per-claim savings are small and the deletions are gated on
   rewiring many call sites (adversaries' grep counts).
5. **Reflection is not free.** `Ops.sumFin` is a fold (`Ops.lean:52`), so every op needs its bridge lemma; these exist
   for the ops touched here, not for all 59 `Ops.*` in the abstract claims (`adversary_B.md` #2).
6. **Runtime consumers are few.** Only 4 Gaussian constants are engine-read; a core decider's runtime value is bounded by
   that until new activations arrive.

## 9. Referee verdict

See `referee.md` (cold referee: given this file, the census TSVs, the prototype sources and build logs; not the designs or
adversaries). Its findings and their disposition are summarised here after it reports.
