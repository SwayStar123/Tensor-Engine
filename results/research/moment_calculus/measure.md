# Moment calculus: measurements (what a replacement would delete, how the engine consumes claims)

Repo at master c2b094b. All numbers measured by the command in the "How" column or the section notes (scripts in scratchpad:
`ovh.py`, `run.sh`). "gauss claims" = the 118 of 1421 claims whose `lean` field contains `gaussianReal`
(`python3 -c` filter on `results/research/moment_calculus/claims.json`).

IMPORTANT CAVEAT for the test runtimes: the verified core could not be built (no Lean builds allowed), so `libtecore.so` is absent and
`tests/conftest.py::check_core_built` refuses to start. I ran with a scratch plugin (`-p nocore`, in scratchpad, bypasses only that check).
So every test needing a certified Gaussian expectation or the core's order fails with `verified core unavailable`; those failures are
environment, not bugs. Passing/failing counts below are therefore "no-core" counts; wall times are valid for the passing part only.

## 1. Which claims are Gaussian, and who reads their constants

| Quantity | Value | How |
|---|---|---|
| Claims total / with `gaussianReal` | 1421 / 118 | claims.json |
| ... with `consts` (named constants) / `evaluator` / `facts` | 12 / 4 / 0 (of the 118); all claims: 43 consts, 25 evaluators | claims.json fields |
| Claims whose Lean statement mentions erf/Phi/exp/tanh/gelu/silu/relu/sigmoid/sin/abs | 52 of 118 | regex on `lean` |
| Library | all 118 in default `TensorEngine` library | claims.json |
| Areas holding them | 34 areas; largest: CLT 16, AdamSde 15, ActLower 10, TrainedStack 8, Elementwise 6, TrainedRules 6 | counter |

Classification of the 118 (CONJECTURE, by names/area): pure moment/expectation claims a moment calculus could state about an activation or
a Gaussian law: ~35 (act_lower 10, elementwise 6 [act_gelu_exact, act_relu/abs/leaky_relu_forward, act_bounded_forward, act_gaussian_moments],
coefficients 5, shift_exp 5, norm_limit 3, erf_bridge 1, gaussian 1, sign_laws 1, programs `gaussian_stein`, step_constants
`step_gaussian_atoms`, readouts 1). The other ~83 use the Gaussian only as the law inside a limit / training-dynamics / CLT / Adam-SDE
statement (clt 16, adam_sde* 20, trained_* 22, attention_ball 4, vardim 3, post_filter 2, ...): out of scope (limit/time calculus).

### Who reads a gaussianReal claim's constants in the engine (outside `tensor_engine/claims/`)

Only 4 of the 118 are read by the engine as numbers. `grep -rnE "second_moment_claim|abs_mean_claim|\.value\(|\.evaluate\(" tensor_engine`:

| Claim | constant | Read by | Feeds |
|---|---|---|---|
| act_relu_forward | second_moment = 1/2 | `constants.claimed_second_moment` (constants.py:138) via `Activation.second_moment_claim` (activations.py:533) | `act_rms`, `act_moment(p=2)`, `gauss_quad.act_moment_bound` (exact enclosure), `primitives/act.py:252` (second-moment claim reading), `min_width.py:514` |
| act_abs_forward | second_moment = 1 | same (activations.py:604) | same |
| act_leaky_relu_forward | second_moment 1/2, slope_second_moment 1/2 (evaluator `claim.evaluate(s=...)`) | same (activations.py:471) | same, at each negative slope |
| act_abs_mean | abs_ratio = 1/2 | `constants.act_abs` (constants.py:416) via `abs_mean_claim` (activations.py:566,582: silu/gelu-like) | `act_abs` -> `primitives/act.py:582` abs_mean of a step rule |

The other consts of gauss claims (act_tanh_lower min_coef, act_gelu_lower coefficients, relu6/sin coefficients, smooth_readout_bracket lower, ...) are read only
by claims/tests/`coefficient_certificates` (`ATTAINS` / nondegeneracy), not by derivation code: `grep -rn "\.value(" tensor_engine | grep -v claims/`
shows only MUON_RANK_CAP, ORTHOGONAL_FULL_RANK_RMS, NETSOR_MOMENT_MASTER_JOINTPL (tp/claim_bridge.py:25,30) and `rulelang/semantics.py:254` (generic
`claim.value(name)`), none of them Gaussian-moment claims except via the four above. `act.py:519` reads `claim.constants["lipschitz_<fn>"]` (not a gaussianReal claim).

Engine consumers of claim objects overall (`grep -rlE "claims\.[A-Z_0-9]+" tensor_engine | grep -v claims/`): 57 files reference claim objects; `claim.facts`
is read in ~10 places (measurable.py, fixpoint.py, sinkhorn.py, norm.py, contract.py, base.py): none on a Gaussian claim. `term_constants` is read only
in `crossover.py:641-642`. `k_<name>` placeholders are template-only (claims/core.py), not engine reads.

### Python Gaussian / quadrature / moment code (lines; what; certified vs Python)

`wc -l` per file; functions via `grep -n "^def "`.

| File | Lines | Computes | Certified by core? |
|---|---|---|---|
| tensor_engine/constants.py | 484 | `act_moment`, `act_rms`, `act_corr`, `act_corr_map`, `act_abs`, `act_kurtosis`, `act_derivative_*`, `scalar_moments`, `gaussian_mean(_vector)`: composite Gauss-Legendre (GL_ORDER 24, panels, kinks) in float64 scipy/numpy | NO for the value. Only `act_moment` p != 2 on non-closed-form activations is cross-checked: the float lies inside `act_moment_range` (core enclosure, tol 1e-4 relative) else DerivationError (constants.py:211-217). `act_corr`, `act_abs`, kurtosis, derivative moments, `scalar_moments` are uncertified float quadrature (tests compare to `gauss_quad.act_corr_bound` / `hermite_coefficients`). Closed forms (`Activation.gaussian` forms) and the 4 claim constants are exact. |
| tensor_engine/gauss_quad.py | 227 | `Program` builder (straight-line instructions), `expectation`, `act_moment_bound`, `hermite_coefficients`, `act_corr_bound`; chooses cells and calls the core | YES: the enclosure is computed by `Core/Gauss.lean` (`expect_sound`); Python only picks cells (refuses without core). Used for `act_moment_range`, `min_width.py:181`, `vanish.Program`. |
| tensor_engine/softmax_moments.py | 338 | Exact moments of softmax weights over i.i.d. Gaussian scores (trapezoid on t-integral with analytic Trefethen-Weideman error bound, 1e-10 relative) | NO: pure Python float with an error bound argued in the docstring; no core call. Readers: `primitives/softmax.py`, `pool.py:638`, `feature_softmax.py`. |
| tensor_engine/gaussian_quadrature.py | 41 | Gauss-Hermite / discrete nodes, scrambled normals (Monte-Carlo-ish nodes) | NO; used by latent.py, channel_law.py, lerp.py, sinkhorn.py and claims (clt.py, vardim_recursion.py, coefficient_certificates.py) |
| tensor_engine/core.py | 282 | generic ctypes text protocol (`request`, `le`, `witness`, `scale_max/add`, `structure`); NO Gaussian binding in this file: the `quad` request is issued from gauss_quad.py:113-121 via `core.request` | n/a |
| tensor_engine/scalar_maps.py | (reads `constants.scalar_moments`, ~1e-12 rel. per its docstring) | generic scalar-map moments for user ops | NO |
| tensor_engine/step_constants.py | 1738 lines used; 152 defs | one read of `constants.cross_entropy_gradient_ms` (line 1738) | NO |
| tensor_engine/claims/clt.py | `gaussian_mean(_vector)` at 64-117 | claim-side validation numerics (Gaussian targets of CLT claims) | NO |

Core side (for scale): `formal/TensorEngine/Core/` 4155 lines total (Gauss.lean 148, GaussApi 78, Cert 1158, Elementary 186, Dyadic 167, Reads 764);
`Proofs/Core/` 12529 lines (Gauss 669, Elementary 866, Cert 303, Dyadic 376, Cell 81, Midpoint 102, Erf 41). `wc -l` of those files.

Python quadrature/moment lines a decider could subsume (ESTIMATE, upper bound): constants.py 484 + gaussian_quadrature.py 41 + softmax_moments.py 338
(only if the evaluator tier covers Dirichlet/Gamma-type integrals) + scalar_maps share. gauss_quad.py (227) stays as the core's binding.

## 2. Tests touching claims and Gaussian constants

Run: `PYTHONPATH=<scratch>/plug python3 -m pytest <file> -q -p nocore -p no:cacheprovider --durations=0 -m "not lean and not slow"`, 600 s timeout each,
sequential, torch 2.15.0+cpu, Python 3.13. "def tests" counted by `grep -c "def test_"`; "param" = `@pytest.mark.parametrize` decorators.
Failures column: causes found in the logs (`o_test_*.txt` in scratchpad/t).

| Test file | Lines | def tests | param | Real summary line (no-core) | Wall s |
|---|---|---|---|---|---|
| test_claims_act_lower.py | 466 | 23 | 17 | 47 failed, 153 passed, 2 deselected in 9.65s | 12 |
| test_claims_elementwise.py | 1071 | 63 | 6 | 1 failed, 92 passed, 1 deselected in 26.17s | 37 |
| test_constants.py | 486 | 31 | 25 | 133 failed, 97 passed, 1 deselected in 28.54s | 32 |
| test_gauss_quad.py | 125 | 6 | 5 | 44 failed, 19 passed in 1.16s | 3 |
| test_softmax_moments.py | 121 | 7 | 2 | 13 passed in 6.57s | 10 |
| test_core.py | 354 | 15 | 5 | 151 failed, 27 passed, 1 deselected in 3.61s | 6 |
| test_claims_coefficients.py | 643 | 39 | 19 | 107 passed in 32.08s | 35 |
| test_coefficient_certificates.py | 1565 | 70 | 19 | 283 passed in 325.05s | 329 |
| test_claims_gaussian.py | 214 | 7 | 1 | 8 passed in 1.20s | 4 |
| test_claims_clt.py | 634 | 19 | 5 | 22 passed, 5 deselected in 20.33s | 23 |
| test_claims.py | 816 | 27 | 4 | 2 failed, 272 passed, 122 deselected in 322.21s | 335 |
| test_closed_forms.py | 195 | 10 | 10 | 111 passed in 93.29s | 96 |
| test_second_moment.py | 386 | 16 | 7 | 3 failed, 27 passed, 4 deselected in 29.74s | 33 |
| test_min_width.py | 1021 | 36 | 12 | 46 failed, 10 passed, 15 deselected in 42.09s | 53 |
| test_lean_differential_elementwise.py | 494 | 21 | 1 | 24 deselected (all lean-marked) | 2 |
| test_lean_differential.py | 115 | 4 | 0 | 4 deselected (all lean-marked) | 3 |
| test_claims_trained_rules.py | 479 | 11 | 0 | 1 failed, 10 passed in 14.76s | 18 |
| test_claims_universality.py | 342 | 15 | 8 | 26 passed in 20.97s | 24 |
| test_claims_vardim.py | 243 | 7 | 5 | 31 passed, 8 warnings in 23.11s | 35 |
| test_adam_sde_variants.py | 107 | 6 | 1 | 7 passed in 0.24s | 3 |
| Sum (20 files) | 9677 | 433 | 153 | | ~1060 (17.7 min) |

Failure causes: 197 `DerivationError: no certified Gaussian expectation: verified core unavailable` (act_lower, constants, gauss_quad, min_width,
elementwise); 121 `core.le` / `UNKNOWN == False|True` (test_core.py, differential checks of the core's own ops); `test_claims.py` 2 failures:
`test_every_lean_file_is_reachable_from_a_lake_root` fails on untracked `TensorEngine.GramProto/MomentProto` prototype modules of other swarm workers
(not related to the engine), `test_every_claim_a_derivation_computes_from_is_read_statically` (assertion {'capture_descent','capture_frame'} vs
{'capture_descent'}, probably no-core path or in-flight work; UNVERIFIED which). `test_second_moment` 3 failures: one "underpowered" statistic
and two numerical assertions, likely no-core (UNVERIFIED). Tests tied to Gaussian constants specifically:
- Per-claim parametrised: `test_claims_act_lower::test_quadrature_constants_lie_in_the_brackets` (27 cases fail without core) and `..._at_every_scale` (18),
  `test_moment_lower_constants`, `test_pair_lower_on_symmetric_laws` (fn x claim x scale grid), `test_box_brackets_hold_over_the_box` (kind x box);
  `test_claims_elementwise::test_act_constants_satisfy_the_provable_brackets`; `test_claims_coefficients` (19 param decorators, per-activation brackets).
- Generic per-claim structure in `test_claims.py`: `test_generated_lean_is_current` parametrised over every generated file (124 Generated files),
  `test_every_claim_states_its_theorems`, `test_lean_proofs_check_against_the_generated_statements` (lean, per area), `test_used_by_references_resolve`.
  These are not Gaussian-specific; they would shrink only with the claim count.
- Lean differential tests (all `lean`-marked, not runnable here): `test_lean_differential_elementwise.py` (21 tests) compares Lean `Ops` Float vs `torch_ops`
  for the elementwise/activation ops: not Gaussian-expectation tests, they validate op semantics the generated claims are stated about.
- Gaussian-quadrature checks that a verified decider would make redundant (the core-vs-torch boundary tests stay): `test_gauss_quad.py` (125 lines, 6 tests:
  program-equals-executed-function, enclosure refinement) mostly stays as boundary; `test_constants.py` 31 tests (closed forms vs quadrature vs core enclosure).

Slow part: `test_coefficient_certificates.py` 325 s and `test_claims.py` 322 s dominate (62% of the 17.7 min); neither is Gaussian-specific
(coefficient certificates re-derive every coefficient certificate; test_claims regenerates all areas' Lean text).

## 3. Per-claim cost beyond the proof

Per gauss claim, measured by `ovh.py` (AST span of the `Claim(...)` call; theorem blocks parsed from generated/proof .lean files by name prefix; approximate within ~10%):

| Artifact | Total (118 claims) | Per claim | Notes |
|---|---|---|---|
| Python `Claim(...)` text in `tensor_engine/claims/<module>.py` | 2875 lines | 24.4 | AST end_lineno - lineno + 1 of the `Claim(` call; incl. statement prose, used_by, lean templates |
| Generated statements `Generated/<Area>.lean` | 1665 lines | 14.1 | the `<name>_identity` / `_scaling` / `<name>_<fact>` defs (statement blocks) |
| Lean Prop text in claims.json (`lean` field) | 1510 lines | 12.8 | what the generator expands |
| Axiom checks `Axioms/<Area>.lean` | 135 `#print axioms` lines | 1.1 | 1 line per theorem |
| Rule-stub `Rules/Claims/<CamelName>.lean` | 98 lines (119 files overall) | 0.8 | only claims with exponent reading/rule constants |
| Proofs `<name>_*_holds` theorem bodies in `Proofs/` | 1929 lines | 16.3 (median 6) | LOWER BOUND: counts only the `_holds` theorems, not helper lemmas; largest: adam_sde_limit_classes 262, sign_update_coherence 112, adam_sde_mixture_covariance_efree 73, act_gaussian_moments 71, gaussian_rms_direction_moment 69; 3 claims have 0 (proof elsewhere) |
| Credit entries `claims/credit.py` | 9 | 0.1 | 212 entries in the file total |
| formalization_map.md mentions (`Area.name`) | 123 | 1.0 | docs/formalization_map.md is train-only generated (`tools.formalization_map --write`), 912 lines total |
| Total beyond the proof | ~4800 lines | ~41 | py 2875 + generated 1665 + axioms 135 + rule stubs 98 (formalization_map and credit excluded) |

Whole-file totals of the areas containing gauss claims (34 areas; `wc -l`, includes non-Gaussian claims of the same area, so an UPPER bound on what
could be deleted by replacing only the gaussian claims): Generated 9945, Axioms 2208, Proofs (top-level `<Area>.lean`, subdirectory helpers like
`Proofs/ActLower/`, `Proofs/CLT/` not counted) 9189, Python claim modules 20827. All Generated: 25053 lines / 124 files; all Axioms 4968 lines.
Largest per area: Vardim 1094 gen / 2094 py (but only 3 gauss claims of 73), Programs 892 gen (1 of 37), Elementwise 772 gen / 1653 proof (6 of 45),
CLT 513 gen / 1079 py (16 of 35), TrainedStack 631 gen (8 of 26).

Generator: `python -m tensor_engine.claims --write` (`claims/__init__.py` `generated_lean`/`write`; 402-line registry + `claims/core.py` 695 lines for
`Claim`) writes `Generated/<Area>.lean`, `Axioms/<Area>.lean` (+ `<Area><Library>` variants), root `TensorEngine.lean`; related generators/tests that go stale
per claim: `claims.solver_certificates`, `claims.coefficient_certificates --write` (1565-line test), `tests.gen_rulecheck_claims`, `claims/credit.py`
(`formalization_map --credit`), `tools.lean_imports --write` (import graph). Stale-checks: `test_claims.py::test_generated_lean_is_current` (124 cases, 322 s
for the whole file), `test_claim_credit.py`, lean_imports test.

## Notes (labels: QUOTED / PROVED / CONJECTURE)

1. QUOTED (constants.py:1-5, gauss_quad.py:1-5): the engine already splits Gaussian work: closed forms and four claim constants exact; everything else in
   float Python GL quadrature, with the core's certified enclosure used only as a gate on `act_moment` (p != 2) and as input to `min_width`, `delta_rule`
   (`act_moment_range`), and `vanish`. `act_corr`/`act_abs`/kurtosis/derivative moments/`scalar_moments` are NOT certified by the core. A moment calculus whose
   evaluator is the core's `quad` request would first have to extend certification to these readers (CONJECTURE: constants.py's 9 uncertified public
   functions would then collapse to calls of one core evaluator; deletion potential ~300 lines of quadrature + `_abs_breaks`/`_panel_*` in constants.py).
2. The gauss claims barely feed the engine: only 4 of 118 have constants read at runtime (relu/abs/leaky_relu second moments and the abs_ratio). 114 claims
   exist as theorems (limit statements, brackets, witnesses). Replacing them by a decider changes what the engine reads for 4 claims; for the rest
   the saving is purely Lean/Python statement and proof volume (CONJECTURE for any individual claim, until classified claim by claim).
3. The exact softmax moments (softmax_moments.py, #681) are uncertified Python with an analytic bound, not in the core. It is the one large Gaussian-integral
   computation consumed by the engine (softmax/pool/feature_softmax rules) that a calculus would have to handle at the Dirichlet/Gamma tier.
4. core.py has no Gauss binding itself (#695/#699 live in gauss_quad.py + Core/Gauss.lean + GaussApi.lean); the status text in the task prompt ("core.py's Gauss expect binding") should read gauss_quad.py.
5. Test runtime measured is no-core; with core, the 197 failing Gaussian cases would run actual quadrature and could add time (not measured). Lean-marked tests
   (differential, lake builds, per-area proof checks: 122 deselected in test_claims.py alone) were not run.
6. Per-claim test cost is mostly generic: the claim tests scale with claim count through `test_claims.py` (generated files, theorems, used_by resolution), the
   parametrised bracket tests in test_claims_act_lower / coefficients, and the whole-area regeneration (~322 s). Deleting the 118 claims would remove proportional
   fractions of those, not whole files, except `test_claims_gaussian.py` (214 lines, 8 tests, 1 s), `test_claims_shift_exp.py`, `test_adam_sde_variants.py`
   (CONJECTURE: whole-file deletable only if every claim in the file is replaced).
7. Nothing in the repo was modified by me (git status shows only other workers' prototype files); `pip install -e '.[torch,dev]'` ran (cpu torch 2.15.0).
   Stray outputs written to `/` by a first mistaken run were moved into scratchpad.
