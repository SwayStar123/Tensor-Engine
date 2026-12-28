# Review of N5 cuts (cl-necessity-b, uncommitted)

Checks: pyflakes clean on the 4 files; no removed helper or test name is referenced elsewhere in tests/, tools/, tensor_engine/, formal/; the survivor run `-k "sum_of_independent_lookups or average_over_a_normed or average_of_softmax or compiles_past or norms_gain or compiles_a_norm or ray_step or colliding"` on the two certificate files gave `14 passed, 99 deselected in 22.43s`. No fault planted: core decisions are compiled Lean, so these rest on reading the plants, theorems and kernels.

| file | cut | verdict | reason |
|---|---|---|---|
| derivation_certificate | given pin justified only at a feasible point (2) | OK | `Cert.justify_ok` (Given needs Feasible), axioms read by test_core CertAxioms; acceptance by ray_step_pins |
| derivation_certificate | pin twice / also a step target (2) | OK | `Cert.justify_fault` |
| derivation_certificate | strict step reading no decided fact | OK | `_strict_clean` is the silent=_certified(CLEAN) arm of many plants |
| derivation_certificate | rows left out move an exponent | OK | control on a test helper; the `_missing` plant needs x* to violate the row |
| derivation_certificate | certificate missing rows not certified | OK | `_missing` plant; "no coefficient certified" is `Cert.certified` (unmet is global) |
| derivation_certificate | compiles a norm, gain=True cases | OK | compiles_past_a_norm[rms,layer] (gain on), norms_gain test |
| derivation_certificate | refuses loss law without proved gradient | OK | `_callable_loss(True/False)` plant |
| derivation_certificate | decides lookup input whatever op line says | OK | `_lookup_checked` plant; callFields prepends the core's `selects`, first entry wins |
| derivation_certificate | lower change replay only on noncancellation | OK | `_premises(drop=...)` plant |
| derivation_certificate | update structure whatever st says | OK | `_xf(_flat)` / `_xf(_no_xf)` plants |
| derivation_certificate_b | sum of uncorrelated addends (2) | OK (survivor misnamed) | real survivor: kept test_a_sum_of_independent_lookups_is_sliced_by_their_joint_flip [two]/[same] (same = x + x refused "without exact divisor inputs"), plus `_sum` plant. `exactScale_attained` does NOT prove attainment (Cert.exactOf is trusted); do not cite it |
| derivation_certificate_b | average decided from both sides exact scale (2) | OK | the `coreAverage` gate on exactOf is seen by average_over_a_normed_sum[untied]; dense upper-only by softmax-average "over blocks"; acceptance by [None] |
| lint_demo | unselected router logits (6) | OK | torch-only validation of a finding; lint output pinned by test_lint_demo |
| lint_demo | vit key bias (2) | MUST-FIX (comment only) | cut fine; line 32 comment `# which the real-model test below perturbs` now points at a deleted test |
| lint_demo | sd3 last block text queries | OK | torch-only; dead row pinned by test_lint_demo |
| module_conformance | coord_check CLI smoke | OK | audits experiments/ |
| module_conformance | multiple steps + explicit cpu | OK | dropout_with_eval_probes (steps=2, off==[]), keyword_width (device="cpu") |
| module_conformance | EngineOptimizer vs torch Adam on frontend groups | OK | setup_oracle engine == stock two steps, stronger (has planted coupled-Adam failure) |
| module_conformance | unknown ratios axes | OK | MISUSES ratios={"bogus":...} |
| module_conformance | one-block stack base | OK | validates_every_stack_axis matches the message |
| module_conformance | result starts without unobservable | OK | dataclass default |
| module_conformance | pass-through node + PassThrough | OK | every_recorded_pass_through, op_returning_its_input; one generic branch |
| module_conformance | reference path, probe/step params | OK | check_reference plant (probe); len(checks)==3 keeps the step pass's check |
| module_conformance | training mode seeds=1 | OK | asserts modes only |

Note (not blocking): README.md ~462-489 says several demo findings were "checked on the real model"; those three real-model tests are gone (the statement is now a historical experiment result).
