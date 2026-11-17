# O17(g): unread numerical code

## Changes and grep evidence

Audited before deletion with `rg -n 'ORTHOGONAL_HIGHER|POLAR_HIGHER|orthogonal_map|correlation_map|orthogonal_linear_fraction|MeasuredMap|shape_map|measured_map|_probe_effective_positions|linear_effective_positions|probe_loss' tensor_engine tests experiments tools`, then followed `decay_correlation_factor`, `stateless_step`, `higher_chaos`, `linear_nodes`, `linear_lookup_use`, and `probed_effective_positions`.

- `tensor_engine/newton_schulz.py`: deleted `ORTHOGONAL_HIGHER`, `POLAR_HIGHER`, `ORTHOGONAL_TABLE_SHAPE`, `OrthogonaliserRules.higher_chaos`, `correlation_map`, and `orthogonal_map`. Tables fed only the local map through `RULES`; the generator was test-only. The map reached `calculus.Orthogonal.correlation_map`, `dual.Dual.correlation_map`, and `update_norms.SignOrthogonal.correlation_map`, then diagnostic tests/tools or the decay diagnostic; no coefficient derivation consumed its values.
- `tensor_engine/calculus.py:Orthogonal.correlation_map` and `tensor_engine/update_norms.py:SignOrthogonal.correlation_map`: deleted table-backed methods. The inherited protocol raises explicitly. Removed `SIGN_CORRELATION_MAP` and its emitted assumption, since its numerical method no longer exists; updated `tools/formalization_map.py` dispositions. Other transform laws remain available.
- `tensor_engine/step_correlation.py`: removed `MeasuredMap`, `MeasuredMapView`, `_MEASURED`, `measured_map`, `shape_map`, and sampling constants. `shape_map` had one engine caller, `decay_correlation_factor`; grep found no engine caller of that diagnostic, only its claim provenance string, tests, and `experiments/wd_momentum_equilibrium.py`. It now uses stated maps and returns exactly 1 for zero lag correlations.
- `experiments/step_correlation.py:MeasuredMap,MeasuredMapView`: moved the seeded sampler and required constants here, without the unused cache or lookup wrappers. `experiments/sde_post_filter.py:predicted_tail_energy` and `experiments/wd_momentum_equilibrium.py:predicted_factor` now request experiment-side measurements explicitly. Identity baselines give ordinary piecewise-linear interpolation of measured knots, replacing interpolation relative to the removed nonlinear table.
- `tensor_engine/frontend.py:trace,_probe_effective_positions,ProbedEffectivePositions,Traced.linear_nodes`: removed the option, loss/backward pass, report, and write-only node bookkeeping. The report's only engine reference was its producer assigning `op.attrs['probed_effective_positions']`; all reads were tests. The node map likewise had only probe and test readers; the node-name test now uses the existing `tensor_nodes` map.
- `tensor_engine/probes.py:linear_effective_positions`: removed it, `LinearEffectivePositions`, lookup-use construction, and private coherence helpers; grep showed only the frontend probe, tests, and `experiments/attn_seq_nonlazy.py:stats` consumed them. That experiment now computes its single dense-use forward diagnostic in `linear_positions`; no unused shared/lookup reporting was moved. Removed the public export and unused imports.
- Deleted tests of removed tables/probe/cache wrappers and sampled engine-map behavior. Added high-precision/exact regression tests with deliberately wrong controls; retained optimizer measurement pins at their original tolerances. Replaced post-filter prediction pins tied to the removed interpolation baseline with independent finite-covariance and exact aggregation checks; updated the slow-test registry name.
- Updated README and affected method/assumption descriptions. Final grep across the four requested directories has no deleted symbol references except `probe_loss` in the intentional rejected-keyword test; experiment sampling references point only to `experiments.step_correlation`.

## Retained quadrature and mathematics

- `tensor_engine/newton_schulz.py:orthogonal_linear_fraction` is retained unchanged: `rg -n 'Marchenko|marchenko|MP law|mp_density|marchenko_pastur' tensor_engine tests experiments tools` found no other MP quadrature. Its direct remaining callers are tests and `tools/behaviour_dump.py:correlation_section`; O17's follow-up needs it.
- MP linear fraction: with m = min(rows, cols), s = sqrt(lambda/m), c1 = m (E[p(s)s])^2 / E[p(s)^2]. Integrate the MP density on [(1-sqrt(q))^2, (1+sqrt(q))^2], q = m/n; the cosine substitution regularizes its edges.
- Exact memoryless decay: Gaussian filter outputs with zero off-diagonal covariance are independent; centered odd directions have f(0) = 0. Hence K_a = 1 + 2 sum a^d f(0) = 1. Tests also use f(rho) = rho^p and EMA rho_d = beta^d, giving K_a = (1+a beta^p)/(1-a beta^p).
- Finite experiment diagnostic: G = signals^T values; P_eff is the reciprocal average of (x_q dot G_i)^2/(||x_q||^2 ||G_i||^2), including zero-energy entries as zero coherence. Covariance gives an independent scalar reference.
- Post-filter reference: normalize the finite filter coefficient rows to form their Gram C; E||W_t||^2 per unit step energy is eta^2 sum_(i,j<=t) a^(2t-i-j) C_ij. The new reference evaluates this directly at 60 decimal digits, including nonzero uncertainty shifts.

## Exactness limits

No general exact spectral correlation law is claimed or substituted. A first-chaos fraction cannot determine higher chaos: normalized mixtures of Hermite degrees (1,3) and (1,5) have the same c1 but maps c1*rho+(1-c1)*rho^3 and c1*rho+(1-c1)*rho^5.

The retained MP approximation cannot equal the finite Gaussian coefficient universally: for scalar polar/sign, c1 = (E|Z|)^2 = 2/pi, whereas square MP yields (8/(3*pi))^2. This disproves that identification, rather than asserting exact integration impossible; the MP quadrature itself was deliberately left for the follow-up task.

Finite sampling and linear interpolation remain only in experiments. They cannot be universally exact: scalar correlated sign pairs have product variance 1-[(2/pi)asin(rho)]^2 > 0 for |rho|<1, so any finite sample mean has positive variance; the arcsine law also has nonzero curvature between knots.

## Verification and cloud commands

Local: grep, AST parsing without imports/execution, and `git diff --check` only. No pytest, Lean, build, benchmark, commit, or push was run.

Cloud focused tests:

```sh
python -m pytest -n 4 --dist loadfile tests/test_step_correlation.py tests/test_experiment_correlations.py tests/test_sde_post_filter.py tests/test_frontend.py tests/test_frontend_reach.py tests/test_probes.py tests/test_typed_refusals.py tests/test_orthogonaliser.py tests/test_update_norms.py tests/test_dual_max_norm.py tests/test_embedding_max_norm.py tests/test_weight_decay.py tests/test_calculus.py tests/test_behaviour_dump.py tests/test_formalization_map.py
```

Then run the full Python suite in the cloud. `tests/golden/execution.txt` and `docs/formalization_map.md` were not edited. The execution reference needs an authorized Windows refresh because removed maps now dump `unavailable`; the integration train must regenerate the formalization map to remove deleted assumptions. Neither change is hidden by filtering golden comparisons. `tensor_engine/route.py`, `tensor_engine/primitives/route.py`, and `ALIGNED_ROUTED_PRODUCT` were untouched.
