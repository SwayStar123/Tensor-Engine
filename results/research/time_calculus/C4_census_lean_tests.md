# C4 census: Lean, claims and tests on the time axis (master c2b094b52a; read-only, nothing executed)

Labels: QUOTED (path:line), PROVED (argument given), CONJECTURE. Line counts are `wc -l` of `.lean` / `.py` files.
Test functions = `grep -c "def test_"` (parametrize cases not expanded).

## 0. Headline findings

1. PROVED by grep: `Axioms/<F>.lean` contains no `axiom` declaration anywhere (`grep -rn "^\s*axiom " formal/TensorEngine` is empty).
   Every `Axioms/` file is only the generated block of `#print axioms <thm>` lines (e.g. Axioms/AdamSde.lean:1-4:
   "a proof is accepted iff every theorem uses only the three standard axioms ... no declared axiom"). Nothing is axiomatised.
2. The Lean family named `Recurrence` is NOT the onset recurrence. QUOTED claims/recurrence.py:1: "the gated delta rule (linear
   attention with a decaying, erasing matrix state) and the short causal convolution". It is a sequence-mixing primitive
   (sequence position axis), not optimizer steps. `LoraOnset` (171 lines) is LoRA's two-step onset under fixed gradients
   (claims/lora_onset.py:32), also not the engine's `onset.py`. No Lean file mentions staircase collapse / the engine's onset
   recurrence (`grep -rli "staircase\|onset" formal` hits only LoraOnset, Capture, Pairing, VardimRate/BalancedBias).
3. Only one family has the engine CALL its claims to compute a time-axis exponent: `Schedules` (not in the assigned list but it is
   the real (i)): `sde.py` calls `SDE_STEPS.exponent`, `SDE_MOMENT_CANDIDATE.exponent`, `SDE_TRANSFORM_RESPONSE.exponent`,
   `SDE_FIXED_MEAN_RESPONSE`, `SDE_FIXED_MATCHING`, `SDE_HORIZON_RESPONSE`, `SDE_DECAY_DISPLACEMENT`, `SDE_STEP_RMS`,
   `SDE_STEP_DIFFUSION`, `SDE_FILTERED_NOISE`, `SDE_FIXED_INTEGRATED_COVARIANCE`, `SDE_FILTER_PARTIAL_SUM` (sde.py:503,612,823,842,
   966,973,975,976,1032,1144,1145,1278,1397,1404,1406,1429,1437). The theorems prove each ONE linear form (e.g. SDE_STEPS:
   "K = D^1 B^-1", claims/schedules.py:21-35); composition is the Python `schedule` (sde.py:1095..1465). The composition, the
   memory-class dispatch, the eps sizing and the onset recurrence are not Lean.
4. The verified core decides nothing on the time axis (section 2).

## 1. Lean families (lines = Axioms + Generated + Proofs top file + Proofs/<F>/ directory)

| Family | Axioms | Generated | Proofs top | Proofs dir | Total | Class |
|---|---|---|---|---|---|---|
| AdamSde | 32 | 307 | 643 | 3110 | 4092 | (ii)/(iv): proves what the Adam response is; engine cites by name |
| AdamSdeLimit | 15 | 74 | 315 | 1777 | 2181 | (ii)/(iv), plus an exponent-reading tied by a test |
| AdamSdeVariants | 17 | 117 | 415 | - | 549 | (ii)/(iv) for AdEMAMix / Adam-mini |
| BatchLimit | 26 | 236 | 99 | 6250 | 6611 | (iii) |
| UniformInTime | 17 | 47 | 21 | 7651 | 7736 | (iii) (one instance; tie by test) |
| StepConstants | 23 | 173 | 92 | 1450 | 1738 | (i') value/formula the engine reads (`.value`, `.formula`, `.evaluate`) |
| StepShare | 15 | 80 | 22 | 354 | 471 | (iv) discharges / special case of one stated assumption |
| Recurrence | 55 | 312 | 476 | 1982 | 2825 | tied (i), but NOT time-axis (delta rule over positions) |
| TrainedRules | 77 | 314 | 155 | 5539 | 6085 | tied (ii) to `rules.propagation_gain`; width axis, NOT time |
| (extra) Schedules | 42 | 268 | 437+240+387 | - | 1374 | (i): `.exponent(...)` calls in sde.py |
| (extra) UpdateActions | - | 160 | 103 | 2925 | ~3190 | (ii): ADAM_CLOCK/HORIZON/DIRECTION_BOUND -> `Decided` records |
| (extra) FilterKernels / PostFilter | - | - | 279 / 325 | - | 604 | BETA_CLOCK_KEPT, filtered RMS / "not yet consumed" |
| (extra) LearningRateTransfer (+LrTransfer, TwoStepCert) | - | 197 | 59 | 36519 | ~36.8k | (iii): lr transfer, one MLP instance, 1-2 steps |

Class key: (i) exponent formula the engine evaluates via a claim call; (ii) bound used as a `Decided` record; (iii) separate model
not tied to shipped code by a call; (iv) proved statement about the executed op, engine only cites it (tie = Stated text + a test).

### 1.1 AdamSde (Proofs/AdamSde.lean 643 + 3110)
Headline theorems (statements read from Generated/AdamSde.lean, claims/adam_sde.py):
- `adam_sde_centring` (claims/adam_sde.py:43): sign-symmetric innovations give the exact zero offset of the fixed-memory step at every batch size.
- `adam_sde_cross_covariance` (:62): covariance kernel of two steps sharing innovations.
- `adam_sde_susceptibility(_bounds)` (:86), `adam_sde_linear_response` (:110): Adam's response under Gaussian innovations has R(r)=E u(r) differentiable, R'(0)=J finite nonzero.
- `adam_sde_var_m_lower` (:266): Var M_K = Theta(K) lower half in every memory class.
- `adam_sde_ema_linear_response_efree`, `..._integrated_covariance_efree` (:427,:483): the e-free remainders, uniform in t, K, beta1 for beta2 >= bmin > 0.
- `adam_sde_executed_tie` (:207): "ties the AdamSde claims to the executed op Ops.adamUpdate".
Engine tie: `Elementwise.response_claims` / `centring_claims` (calculus.py), cited in `sde._gaussian_response_assumption` (sde.py:697-705)
as text ("Proved in Lean for the executed step ... (claim names)") and gated by `_response_stays_stated` (sde.py:678-695). The engine
does not compute anything from them; the exponent `schedule` returns is derived in Python and claimed equal (class iv). QUOTED
claims/adam_sde.py:128,173,189,231: "not yet consumed by the engine" for `denominator_second_moment`, `denominator_fourth_moment`,
`denominator_window`, `ema_rho`; :242 `ema_lambda` "context only, no longer read". Five theorems with no engine reader (Proofs/AdamSde.lean:179,193,213,251,254).

### 1.2 AdamSdeLimit (Proofs/AdamSdeLimit.lean 315 + 1777)
- `adam_sde_limit_column_sums` (claims/adam_sde_limit.py:49): rows a_tk = emaWeight b (t+1)(k+1): K <= sum_k W_k^2 <= 6K uniformly in b.
- `adam_sde_limit_classes` (Generated/AdamSdeLimit.lean:21-42): for K Adam steps, b1(K) in [0,1), b2(K) in [bmin,1) (any K-dependence, so all
  memory classes), gradients f + s xi, f/s = phi/sqrt K, eps = e s, iid N(0,1) xi: E S_K, sd S_K and Var S_K >= K/(sqrt3+e)^2 bounds (explicit constants in bmin).
- `adam_sde_limit_decay` (:109): "tests/test_adam_sde_limit.py checks that its exponent is sde.schedule's decoupled weight decay".
Tie: Elementwise.response_claims; test_adam_sde_limit.py:`schedule_matches_the_proved_exponents` (28 lines) compares exponents (class iv with a test tie).
Hypotheses that the engine must guard: co-scaled eps (eps = e s with s the NOISE scale), Gaussian innovations, beta2 >= bmin > 0, phi^2 <= K.
The first three are guarded by `_response_stays_stated` (sde.py:678-695); the window is `scope.window_holds` (:690).

### 1.3 AdamSdeVariants (Proofs/AdamSdeVariants.lean 415)
AdEMAMix / Adam-mini versions: `adam_sde_mixture_tie` (claims/adam_sde_variants.py:22), `..._mixture_linear_response`, `..._mixture_efree`,
`..._mixture_covariance_efree` (:132,:160): e-free J and diffusion upper bound, "linear in 1 + alpha". Tie: AdEMAMix.response_claims;
test_adam_sde_variants.py (107 lines) executes `AdEMAMix.execute` against the claim row forms.

### 1.4 BatchLimit (Proofs/BatchLimit.lean 99 + 6250), class (iii)
Headlines: `batch_mlp_t_steps_executed` / `_free` (claims/batch_limit.py:81,105,128): T executed batch-SGD steps of a deep tanh MLP on the MEAN gradient of B
inputs converge at infinite width, no pivot hypothesis; `batch_mlp_trained_averages` (:147); relu versions under no-atom (:201,:239) or freshness (:299,:312), one-step
(:344,:357); weighted distinct batch (:441). "Batch" here = a batch of input vectors at fixed B, T fixed, width -> infinity: it is NOT the batch axis B
of `sde.schedule`. QUOTED claims/batch_limit.py:294: "_ENGINE = executed batch relu SGD under the engine's mu P rules has an infinite-width
limit ...". No engine function calls a BatchLimit claim (grep of `from .claims import` finds none outside claims/). Tied only by
test_claims_batch_limit.py (614 lines) comparing the Lean network program with torch. Not a time-axis calculus input.

### 1.5 UniformInTime (Proofs/UniformInTime.lean 21 + 7651), class (iii)
`uniform_in_time` (claims/uniform_in_time.py:54-63): small-target basin (0 < eta <= 1/784, |y| <= 2^-79) / order-one targets
(eta <= 2^-960): the executed output converges to its fixed-time limit uniformly over ALL steps. `adam_uniform_in_time` (:82): Adam MLP,
0 <= b1 < 1, 0 < b2 < 1, eps > 0, 0 < eta <= eta0(eps, b1, Y) ~ 2^-5313 at eps=Y=1, b1=.9. `feature_learning` (:72): one SGD step moves
the first hidden activations order one. QUOTED :18-21 `_HORIZON`: "solve.derive's width exponents read at every step count at a fixed lr,
for one instance ... outside a basin the reading can fail at log n steps ...; not sde's duration factors". Tie: test_claims_uniform_in_time.py
(132 lines) shows the engine's run IS the theorem's network; no call site. It speaks to the k/n wall only for one instance at lr values that are astronomically small.

### 1.6 StepConstants (Proofs/StepConstants.lean 92 + 1450), class (i')
`step_gaussian_atoms` (claims/step_constants.py), `step_first_order_gain`, `step_gain_gaussian`, `step_function_space_sign`, `step_norm_mean`,
`softmax_backward_second_moment`, `weighted_sum_fourth_moment`, `step_function_space_coherent`, `readout_coherence`, `quintic_divided_difference`;
Lean-only: `StepConstants.orthogonalise_rank_one(_ne_zero)`. They fix the STEP-ONE limit constants. Engine calls: step_constants.py:88 `STEP_GAUSSIAN_ATOMS.value`,
:123 `STEP_NORM_MEAN.value`, :357 `READOUT_COHERENCE.formula`, :739 `STEP_FUNCTION_SPACE_SIGN.value`, :781 `STEP_GAIN_GAUSSIAN.value`, :974,:982
`STEP_FIRST_ORDER_GAIN.value`, :992 `QUINTIC_DIVIDED_DIFFERENCE.evaluate`. The only time-axis content is k = 1 (first step); constants, not exponents.

### 1.7 StepShare (Proofs/StepShare.lean 22 + 354), class (iv)
`entry_attainment_criterion`, `damped_entry_share`, `rank_window`, `rank_fraction_spread`, `damping_floor_limit` (claims/step_share.py:21,55,77,110,135):
each "a special case" of one stated assumption (ATTAINED_STEP_MAGNITUDE / NORMALISATION_FLOOR / newton_schulz.orthogonal_saturated_branch), step-one entry shares. The
engine uses them as references of a `Stated` (assumptions.py:1419, `references`/`discharges` machinery at assumptions.py:279-316), never to compute a value. CONJECTURE: this is
the pattern the time calculus can generalise (an assumption discharged for a special case), at 471 lines for step one only.

### 1.8 Recurrence (Proofs/Recurrence.lean 476 + 1982) and TrainedRules (155 + 5539): tied, not time-axis
Recurrence: `delta_rule_unroll`, `_contraction` (||(I - e beta k k^T) y||^2 identity), `_state_bound` (b/(1-a), or b t without decay), `_readout_moment`,
`_backward_*`, `_decay_weights`, `_state_cap`, `shortconv_window`, `bounded_decay_forward`; each with an `_identity` and a `_scaling`
(exponent reading) statement; the rules in primitives/delta_rule.py compute from the claims (test_claims_recurrence.py:"(b) the rules compute from the claims: patch a claim").
That is class (i) tied to shipped code, on the sequence-position axis (T = sequence length: the k/n and T/n wall side), not on optimizer steps.
TrainedRules: `rule_model_mlp2_trained_gaussian` etc. (claims/trained_rules.py:1-20): the exponents bound the TRAINED network without gradient independence,
via operator norm of init matrices on an event of probability 1 - O((9e^-8)^width); tied to `rules.propagation_gain` ('spectral', default). Width axis; no step axis.

### 1.9 Axioms
No declared axiom in any family (finding 1). The `Axioms/` files check only that the proofs depend on `propext`, `Classical.choice`, `Quot.sound` (tests/test_claims.py).
What is ASSUMED instead lives in hypotheses of the statements (iid Gaussian innovations, co-scaled eps, `bmin > 0`, `phi^2 <= K`, KinksOK / freshness, basins) and in
the Python `Stated` records, not in Lean axioms.

## 2. The verified core (formal/TensorEngine/Core, 4155 lines, 23 `.lean` files + shim.c; tensor_engine/core.py 282 lines)
QUOTED core.py:1-8 and Core/Api.lean:1-17. What it decides today:
- Scale order and arithmetic on exponent scales: `le`, `witness`, `max`, `add` (Scale.lean 156, Linear.lean 380, Lp.lean 92; core.py:189-217).
- Update structure `aligned | flat | sign` from a descriptor (Structure.lean 94, core.py:236).
- Read analysis `reads.*` (Reads.lean 764, ReadsApi 180): per-op transfer of `index_maps.reads` and count arithmetic (positions, floors).
- C2 character support (Support.lean 133), Gaussian expectation enclosure `quad` (Gauss.lean 148, Cell.lean), zero set `vanish` (Vanish.lean 54, Elementary/Dyadic/Program),
  copy `ties` (Ties.lean 28: exact copy symmetry along a copy axis), and the derivation certificate checker `cert` (Cert.lean 1158: LP rows, exact duals, stated premises, SHA-256).
CONFIRMED (PROVED by grep + reading): no time-axis decision. `grep -in "clock\|onset\|beta\|eps\|memory" Core/{Cert,Reads,Ties,Vanish,Support,Program}.lean`
returns only "step" in the LP-step / lexicographic-order sense (Cert.lean:22,956-1051,1123) and the update-structure comment (Structure.lean:26); no onset recurrence, no eps
sizing, no clocks, no memory class, no schedule exponents. certificate.py has no mention of sde / schedule / duration (grep), so a derivation's certificate covers the width/depth LP
and never the schedule from `sde.schedule`. CONJECTURE (from that grep): the schedule (lr, wd, eps, betas for B, D) is not certified at all today, only computed and `Decided`.
Nearest decision to the time axis: `Reads` (positions/counts with "eventualCmp ... for every large enough count and records the floor"), which is the same mechanism the k/n wall needs.

## 3. Tests: lines, functions, content, redundancy under a proved-once calculus in the core
Rule applied (CLAUDE.md, git show c2b094b52a): logic moved into the core is tested only at boundaries (few Lean-vs-torch differential spot checks, release conformance, a smoke test);
checks proved in the core need no plant. R = deleted outright; P = the derivation/decision part is deleted, the execution/boundary part stays; N = conformance, execution, numerics, goldens, experiment tooling.

| File | Lines | Fns | What it tests | R/P/N |
|---|---|---|---|---|
| test_batch_duration.py | 1826 | 121 | `sde.schedule` cases: exposure, memory classes, declared clocks/responses, Gaussian/sign-symmetric innovation premises, eps premises, heavy-ball, L2 decay, MOVING_BETA bound records | P |
| test_beta_clocks.py | 138 | 10 | gap order of a declared clock in K = D/B classifies it; clock outlasting the run refused on uncorrected v | R |
| test_fuzz_clocks.py | 372 | 21 | experiments/fuzz/clocks.py: quadratic constants A1-A4, the paper's momentum rule as rendered, plumbing | N |
| test_symbolic_betas.py | 191 | 12 | `symbolic_betas` exact orders of filter coefficients, `_squared_weight_ratio` (mpmath cross-check) | P |
| test_duration_exponent.py | 198 | 11 | asserted gamma_D (P135), dominance at both ends | P |
| test_duration_gamma.py | 487 | 25 | experiments/duration_gamma.py sweep, bracketing, median/mean curve statistics calibration | N |
| test_duration_gamma_probes.py | 232 | 12 | metric operator, Adam metric vs executed step, q estimators on known quadratics | N |
| test_eps_duration.py | 318 | 15 | experiments/eps_duration: gauge control, renderer, nulls, joint fit, MLP task, detectors | N |
| test_eps_damped_onset.py | 261 | 15 | EPS_DAMPED_ONSET: eps sized at smallest reading, stated/fallback/zero | P |
| test_eps_gated.py | 179 | 5 | eps where a zero-init matrix gates a gradient (HDiT), negative controls, executed exponent check | P |
| test_eps_sizes_breakit.py | 145 | 4 | executed eps/Q grows with width => must carry EPS_DAMPED_ONSET | P |
| test_eps_cancelling_paths.py | 183 | 4 | vanishing heads' paths cancel; eps vs executed init gradient | N |
| test_damped.py | 624 | 27 | what each executed step adds its eps to (`EngineOptimizer.damped`), conformance row "damped" | N |
| test_damping.py | 661 | 37 | per-step damped regime from the derivation's gradient series | P |
| test_damping_regime.py | 160 | 7 | experiment CLI/registration of paired configurations | N |
| test_damping_observation.py | 184 | 11 | damping observer, history validation, JSON round trip | N |
| test_norm_eps_dominance.py | 3247 | 131 | `validate.norm_eps_dominance` init diagnostic; "no premise of a coefficient" | N |
| test_gradient_peak.py | 572 | 23 | SGD sized by the run's largest gradient (`grad_peak`, `onset.peak_gradients`) | P |
| test_onset_step_breakit.py | 154 | 3 | peak-sized SGD steps, TRAINED_ALIGNMENT dropped, executed through shipped path | P |
| test_recurrence.py | 2494 | 93 | delta-rule scan, shortconv, bounded decay executors vs references (NOT onset recurrence) | N |
| test_sde_post_filter.py | 61 | 2 | post-momentum normalisation transfer, descriptive measurement | N |
| test_sde_refutations.py | 309 | 9 | P47 counterexamples run through `Transform.execute`, pin the corrected statement/refusal | P |
| test_adam_clock_bound.py | 372 | 16 | Adam/AdEMAMix step bounds along moving clocks on executed steps; extremal histories; refutations | P |
| test_adam_sde_limit.py | 28 | 2 | `schedule` exponents = the proved ones | R |
| test_adam_sde_variants.py | 107 | 6 | executed AdEMAMix/Adam-mini = claim row forms; claims reach `schedule` via transform data | P |
| test_adam_uniform_constants.py | 37 | 2 | quoted magnitudes = `tools/adam_uniform_constants.py` from Lean constants | N |
| test_attained_step.py | 558 | 17 | `needs_attained_step` vs executed step, `keeps_row_space`, `unit_rows` | P |
| test_two_step_cert.py | 218 | 11 | two-step certificate enclosures contain the float oracle (Gauss-Hermite) | N |
| test_step_correlation.py | 304 | 15 | optimizer step correlations vs executed steps on Gaussian gradients | N |
| test_step_constants_1/2/3.py (+tests/step_constants_cases.py 3002, 117 fns) | 70+16+48 | 0 (cases file) | step-one constants vs measurement; thin wrappers | N |
| test_claims_schedules.py | 285 | 11 | each claim's reading equals what `schedule` computes; patching a claim changes output | R |
| test_claims_steps.py | 433 | 21 | SGD step on a 2-layer net vs torch autograd (alignment, not time-axis) | N |
| test_claims_step_constants.py | 613 | 33 | step-one constants vs float64 executed ops; claim patching | N |
| test_claims_step_share.py | 80 | 3 | P40 counterexample on the shipped Adam first step | P |
| test_claims_recurrence.py | 499 | 28 | delta-rule claims: exponents, rules compute from claims | N |
| test_claims_uniform_in_time.py | 132 | 3 | the engine's mu-P SGD/Adam runs are the theorems' network | N |
| test_claims_batch_limit.py | 614 | 9 | Lean batch network program vs torch | N |
| test_lean_differential_recurrence.py | 60 | 2 | Lean delta-rule / shortconv vs torch | N |
| test_lean_differential_two_step.py | 177 | 1 | Lean checker computations vs Python mirror, bit-exact | N |
| test_sgd_adapter_onset.py | 42 | 5 | experiments/sgd_adapter_onset summary helpers (crossing, growth, seed spread) | N |
| test_first_step_*.py (11 files: alignment 302/12, changes 125/5, concat_slice 392/12, mhc 455/22, mhc_at_mean 122/7, mhc_latent 265/13, mhc_shared 49/3, norm_statistic 530/22, pool 525/24, reading 240/10, softmaxes 292/12) | 3297 | 142 | first-step norms/alignment vs measurement per primitive | N |

Test-file note: test_claims_step_share.py (80) and test_damping.py are P because their derivation half would disappear and their execution half stays.
test_claims_schedules.py and test_adam_sde_limit.py are exactly the "claim-tie" pattern CLAUDE.md retires when logic moves into a proved core: the guarantee that replaces them is
"the core computes the exponent from the proved rule".

### 3.1 Plants (tests/plants/, `tests/test_plants.py`)
Time-axis checks with plants: `solve:eps_mismatch` (plants/engine.py:485-488, incl. the `_onset_claimed` plant :321), `onset:Onset.check` (:747-750), `sde:_memory_error`
(:877), `sde:_run_clock_carrier` (:884), `sde:_response_stays_stated` (:886), `bounds:_damping_change` (:888), `damped:Sizes.size` / `damped:consumed` /
`torch_optim:EngineOptimizer._keep_damped` (plants/damped.py:43-46), `validate:` first-step guards (plants/first_step.py:94-135), `objectives:` and `sde:_objective_batch`
(plants/objectives.py:48-64). Plants import test fixtures (plants/engine.py:51-53 imports from tests/test_batch_duration.py and tests/test_eps_gated.py), so deleting
those test files would break the plants: a coupling to remember when pruning. A check moved into the core (e.g. memory-class refusal, run-clock carrier) would drop its plant per CLAUDE.md.

## 4. Totals
Lean (Axioms + Generated + Proofs), assigned families: 32,288 lines.
- Tied by an engine call to a claim (i, i'): StepConstants 1,738 (+ Schedules 1,374 outside the list) = 3,112 time-related; Recurrence 2,825 and TrainedRules 6,085 are tied but not time-axis (8,910).
- Tied by name / stated text / test only (ii, iv): AdamSde 4,092 + AdamSdeLimit 2,181 + AdamSdeVariants 549 + StepShare 471 = 7,293 (+ UpdateActions ~3,190 and FilterKernels/PostFilter 604 outside the list).
- Untied (iii): BatchLimit 6,611 + UniformInTime 7,736 = 14,347 (+ LearningRateTransfer ~36.8k outside the list).
- Of 32,288 assigned lines only about 3,112 + 7,293 = 10,405 touch the time axis with an engine tie; the Lean mass that proves how coefficients depend on B, D, beta, eps as a CALCULUS is the 1,374-line Schedules.

Tests listed (not counting step_constants_cases.py 3,002 helper lines): total 20,986 lines.
- R: 451 (test_beta_clocks 138, test_adam_sde_limit 28, test_claims_schedules 285).
- P: 5,613 (test_batch_duration 1826, symbolic_betas 191, duration_exponent 198, eps_damped_onset 261, eps_gated 179, eps_sizes_breakit 145, damping 661, gradient_peak 572, onset_step_breakit 154, sde_refutations 309, adam_clock_bound 372, adam_sde_variants 107, attained_step 558, claims_step_share 80).
- N: 14,922 (of which 2,494 + 499 + 60 delta-rule / recurrence, 3,247 norm_eps_dominance, 3,297 first_step, ~2,000 experiment-harness tests that stay unless the experiments are deleted).
CONJECTURE: a time calculus in the core retires at most R plus the derivation half of P: roughly 451 + about half of 5,613 = about 3,250 lines (15%); the rest is execution conformance.

## 5. Suspected issues (unexecuted)
1. Per-step-beta bound tied only in Python. QUOTED claims/update_actions.py:165: "`adamDirS` ... with per-step betas a mirror of `Elementwise.execute` checked only in Python
   (tests/test_adam_clock_bound.py)", and :252-253 for AdEMAMix ("checked only in Python"). Yet sde.py:1062-1090 (`clock_bound_record`, `horizon_bound_record`) records
   `MOVING_BETA_STEP_BOUND` as `Decision.DERIVED` from these claims. The Lean statement is about a Lean mirror, not the executed optimizer: weaker than the use (class ii with an untied step).
2. `adam_sde_limit_classes` hypotheses vs use. Claims/adam_sde_limit.py (Generated/AdamSdeLimit.lean:21-42) needs eps = e s(K) with s the NOISE scale, f/s = phi/sqrt K, phi^2 <= K, b2 >= bmin.
   sde.py cites it for slow/hybrid memory (:1454, `_response_stays_stated`). CONJECTURE: guards for eps co-scaling and the window exist (:688-693), but the shipped eps comes from
   `solve.eps_params` sizing at gradient peaks, not from the noise scale; whether those are the same scale is established only by the `EpsilonResponse.CO_SCALED` declaration, not derived.
3. Dead or context-only claims in the time family. adam_sde.py:128,173,189,231 "not yet consumed by the engine", :242 "context only, no longer read"; schedules.py:327 `GRADIENT_NOISE_SCALE`
   "nothing reads this claim"; post_filter.py:12,38 "not yet consumed". Roughly 500+ Lean lines for no reader, against CLAUDE.md "Lean work serves coefficient correctness and must be tied to the shipped engine".
4. `SDE_STEPS` is a real relaxation. claims/schedules.py:25: "the real-valued relaxation of the executed ceil(D / B), which has the same exponent when D >= B". `schedule` applies it
   at every (D, B); the regime D < B (a single partial step) is outside the claim's own premise. CONJECTURE: harmless for exponents but the stated premise D >= B is not
   checked where `schedule` reads `SDE_STEPS` (sde.py:1144).
5. `UniformInTime` is a coverage-by-name risk. claims/uniform_in_time.py:22-25 says the width exponents hold "at every step count at a fixed lr under Adam" for eta <= ~2^-5313 and `event_bad_le` < 1 only
   for n >~ 2^73. Used in docs as support for time-uniformity of derived exponents, yet its own text says "not sde's duration factors". It does not address the k/n wall for any practical lr or width.
6. Name collisions may mislead the time-calculus effort. `BatchLimit` ("batch" = B inputs at fixed T), `Recurrence` (delta rule over positions) and `LoraOnset` are not the engine's batch axis, onset recurrence
   or staircase collapse. The onset recurrence (onset.py 1277 lines), eps sizing (solve.py `eps_params`..`_peak_sized_steps`) and memory-class dispatch have no Lean statement; their only guarantees are
   the 5,613 P-lines of tests plus the plants of section 3.1.
7. `test_adam_sde_limit.py:schedule_matches_the_proved_exponents` compares `schedule` to the claim's `scaling` form, but `schedule` and the claim each hold the Python inputs separately
   (claims/adam_sde_limit.py:109 text "checks that its exponent is sde.schedule's decoupled weight decay"). If both share a wrong constant the test passes: it tests agreement, not truth (CONJECTURE; not executed).
8. test_norm_eps_dominance.py (3247 lines, 131 fns) states "It is no premise of a coefficient" (its docstring line 5): a diagnostic, not a time-axis guarantee; it is the largest test file in the census and N.

## 6. Ten-line summary
1. No Lean `axiom` exists; `Axioms/*.lean` are `#print axioms` checks. What is assumed lives in theorem hypotheses and Python `Stated` records.
2. Assigned families total 32,288 Lean lines; only StepConstants (1,738, value constants at step one) is called by the engine, plus Schedules (1,374, outside the list) for `.exponent(...)` calls in sde.py.
3. AdamSde, AdamSdeLimit, AdamSdeVariants, StepShare (7,293 lines) prove facts about the executed Adam/AdEMAMix step; the engine cites them by name and ties by tests (class iv), computing the exponents itself.
4. BatchLimit (6,611) and UniformInTime (7,736) are separate models for one instance (class iii), not the batch/duration axis; the 36.5k-line LearningRateTransfer is the same kind.
5. `Recurrence` is the gated delta rule (positions), `TrainedRules` is width; both are tied but not time-axis. No Lean exists for the onset recurrence, eps sizing, memory classes or staircase collapse.
6. The verified core (4,155 lines) decides scale order, update structure, reads, Gaussian expectation, zero sets, copy ties, and the derivation certificate; NO time-axis decision, and certificate.py never mentions sde/schedule.
7. Tests: 20,986 lines census: R 451, P 5,613, N 14,922; a core calculus retires about 3,250 lines (R plus the derivation half of P).
8. Plants for time-axis checks (eps_mismatch, Onset.check, _memory_error, _run_clock_carrier, _response_stays_stated, damped guards) would be dropped for whatever moves into the core, but they import fixtures from test_batch_duration.py / test_eps_gated.py.
9. Weakest tie: MOVING_BETA_STEP_BOUND is `DERIVED` in sde.py:1062-1090 from a Lean statement about a mirror "checked only in Python" (update_actions.py:165,252).
10. About 500+ Lean lines have no engine reader (adam_sde.py:128,173,189,231,242; schedules.py:327; post_filter.py:12,38), against the "tied to the shipped engine" rule.
