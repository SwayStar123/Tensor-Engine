# Does #427 remove the refuted `norm eps dominance` from the GDN/KDA release coefficients?

Base: #456 head e88321e. Merge: e88321e + `cl-norm-eps` 70cd146, made locally and not pushed (see Merge).
Models: `arms.derived(proxy_config(v, seq=TRACE_SEQ))` for v = gdn and kda, raw rules (no `failed` applied). Each was
checked as a `validate.UserModule(builder, example, traced, d, rules, inputs_are_data=True, optimizer=ADAM)`, one seed
per call through `first_seed` 0, 1 and 2.

## Refuted ops

All three refuted norms are delta-rule output norms. Each normalises a `delta_rule` output (`delta_rule`, `delta_rule_1`,
`delta_rule_2`, in blocks 0–2). The eps moment is `(1, 1e-06, 'unit')`, so its exponent is 0 on every axis.

## #456: smallest row moment / eps (`norm_eps_dominance`)

| model / op | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| gdn rms_norm   | 0.0507 | 0.3296 | 0.0629 |
| gdn rms_norm_1 | 0.8242 | 0.3435 | 0.0617 |
| gdn rms_norm_2 | 0.3068 | 0.6811 | 0.0033 |
| kda rms_norm   | 0.0022 | 0.0064 | 0.0015 |
| kda rms_norm_1 | 0.0012 | 0.0097 | 0.0000 |
| kda rms_norm_2 | 0.2283 | 0.0103 | 0.0345 |

- Every seed refutes exactly these three ops, with none unmeasured or partial. The other norms have margins from about
  1e6 to 1e23.
- Rows resting on it: `norm eps dominance` (and its remainder) is derivation-wide (`d.stated`), so every rendered
  coefficient row carries it in `Rule.verification[field].stated`:
  - GDN: 420 rows (60 params × 7 fields: multiplier, init_std, lr, eps, weight_decay, 1-β1, 1-β2).
  - KDA: 441 rows (63 × 7).
- `assumption_reach.rests_on` lists 59 of 60 (GDN) and 62 of 63 (KDA) params; only `out.weight` is missing, which is
  attributed through `d.stated` only.

## Merge

- `NORM_EPS_DOMINANCE` is gone. The same 420 / 441 rows now rest on four derivation-wide statements, each instanced per
  op, including `rms_norm`, `rms_norm_1` and `rms_norm_2`:
  - `floored divisor attenuation attained at init`
  - `floored divisor attenuation attained in training`
  - `floored divisor gradient at its mean moment at init`
  - `floored divisor gradient at its mean moment in training`
- KDA also has `eps below the trained gradient` and `onset eps under the batch law` on all 441 rows on both trees. These
  are about the Adam eps, not the norm.
- None of these four is checkable: they have no `check` (labelled LIMIT in my merge, see Merge).
- The checkable premises that #427 adds do not arise on these models:
  - `floored divisor base branch` (`floor_branch`): not stated. `floor_bound` is False and the exponents of the two
    branches coincide because the moment has exponent 0, so there are no eps crossovers on these ops.
  - `upstream floored rows above eps`: not stated.
  - Both checks return empty readings on all 3 seeds: no observations, nothing refuted.
- The quantity the branch reads, mean row moment / eps, is about 2000 everywhere, firmly eps-free:
  - GDN: 1953 / 2497 / 1948, 2214 / 2710 / 2405, 2132 / 2284 / 2029.
  - KDA: 2204 / 2299 / 2173, 2060 / 1955 / 2706, 2397 / 1877 / 2237.
  - (Each triple is rms_norm / rms_norm_1 / rms_norm_2; the triples are seeds 0, 1, 2.)
- The `norm_eps_dominance` diagnostic still gives the identical refuting margins, but it is no longer a premise.
- `past_crossover`: empty for every rule in both models.
- Coefficient values: comparing every field of every rule between #456 and the merge gives **0 differences** (same
  parameter sets).

## Verdict

**Yes, for the refuted premise.** No GDN/KDA coefficient rests on `norm eps dominance` after #427, and no value changed.

**No, if "discharged" means checked.** All 420 / 441 rows still rest on `floored divisor attenuation attained at init`
(and its training remainder) and `floored divisor gradient at its mean moment at init` (and its training remainder),
instanced at `rms_norm`, `rms_norm_1` and `rms_norm_2`. These are unchecked statements:
- Their branch reading is consistent with the data (E m / eps ≈ 2000).
- "Attained" (a bounded-below share of rows keeps m ≳ E m) is not tested.
- Sampled rows down to m/eps = 0.0000 (kda rms_norm_1, seed 2) show a heavy low tail on exactly these delta-rule output
  norms. That is the case the attainment statement is about.

These are the fixed-group, delta-rule output norms that #427 says are "still stated".

## Merge

There were 8 source conflicts, resolved minimally:
- Imports: union, without `NORM_EPS_DOMINANCE`.
- `CHECKS`: union.
- Statements: #427's, plus #456's `unverifiable=` kwargs.

#456's `Stated` requires a check or an unverifiable label, so the merge also had to label #427's new statements:
- `floor_attained`, both sides, init and training: LIMIT.
- `NORM_EPS_NEGLIGIBLE`: TRAINING.

These labels are my choice and need review. Golden and test conflicts were left unresolved and the merge was not pushed.
`tests/test_norm_eps_dominance.py` and `tests/test_norm_init_certificate.py` on the merge: `125 passed in 29.53s`.
