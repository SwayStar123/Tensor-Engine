# Zero-init depth audit report

## Diagnosis

For `prenorm_mlp_stack(L^-1/2)` with `init={"W_b": "zero"}`, `_build` expanded the residual's imposed input through
`W_b`'s *grown* forward rule. Because `sigma[W_b]` was absent, the only initialization variable in that alternative was
`sigma[W_a]`. The imposed-scale desideratum contributed the lower-bound alternative
`-(factor[res] + sigma[W_a] + init gains) <= 0`, labelled `residual op 'res' has imposed scale on input 1 (parameter
'W_a')`; `init_independent_of=("depth",)` pinned `sigma[W_a]=0`. The residual stability rows simultaneously required
the depth-half branch bound. At depth exponent `factor=-1/2`, those rows and the false lower bound were infeasible, so
the solver reported that no stable parameterization existed. The branch is exactly zero at initialization because its
last map is zero, so there is no initialization magnitude on which the imposed multiplier can act. `_build` now computes
primitive structural zeros and does not create an imposed-init desideratum for such an input.

The resulting writer rules are SGD `lr(W_b)=L^(2 alpha-1)` and Adam `lr(W_b)=L^(alpha-1)n^-1`. The multiplier and the
zero-init writer update are the expected abc-symmetry pair; no init scale is invented.

## Propagation and assumptions

The former `prop` channel conflated two maps. It is now the independent mean-zero init-map channel, while `prop_grown`
tracks action by accumulated updates and sums coherently. A linear primitive routes each term according to the map that
acts on it. The depth-coherence statement is emitted only if an evaluated growing stream has a nonempty init-map
channel. Thus the zero-init writer stack makes no whole-channel independence claim; the nonzero-init stack retains the
stated robust-propagation obligation.

## Behaviour dump

Command (without `--update`): `python tools/behaviour_dump.py derivation`.

The diff has 10 hunks / 357 lines, all in the five `pretrained_deep` optimizer derivations. Their pretrained grown maps
are now correctly read coherently: block gradient exponents change from `L^-1/2` to `L^-1`, and the previously free
residual factors selected at `L^-1/2` become `L^-1`. No ordinary non-pretrained derivation coefficient changed. No
golden was updated. `execution` was not run because the changed modules affect derivation, not the frozen execution
rules.

## Tests

Mutation check: I replaced the structural-zero guard with `False` and ran the new writer-rule test. The alpha-one-half
case failed with the original `residual op 'res' ... parameter 'W_a': imposed scale cannot be honoured` error; the
alpha-one case passed. I restored the implementation before the final runs.

Real pytest output gathered during development:

- `tests/test_depth_zero_init.py tests/test_imposed_scale.py`: `22 passed` (pytest's configured quiet output printed 22 dots).
- First requested aggregate run: `1 failed, 167 passed in 147.29s`; the failure was the intentionally updated serialized
  channel list in `tests/test_assumptions.py`, then corrected.
- A malformed command naming nonexistent `tests/test_nondegeneracy_structural.py` collected no tests; the repository has
  only `tests/test_nondegeneracy.py`.

- `tests/test_depth_zero_init.py`: `5 passed in 7.31s`.
- Corrected channel/provenance regressions: `2 passed in 2.68s`.
