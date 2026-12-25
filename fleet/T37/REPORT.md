# F200-T37: 'beyond the sample' premises, structural half vs data half

Master bbf02df. Read-only on engine, tests and docs. Check: `python fleet/T37/check.py` (numpy, 9 lines, all PASS).

## What the kind is

Four statements in `tensor_engine/assumptions.py`, each the `remainder` of a base-build check:

| remainder | line | stated by | goldens stating it (of 38) |
|---|---|---|---|
| dense gradient support beyond the sample | 1407 | `param_geometry.support_premises` (:461) | 36 |
| use-sum noncancellation beyond the sample | 1823 | `solve._use_sum_stated` (:5161) | 26 |
| spread attention beyond the sample | 2057 | `primitives/{softmax,sink_softmax,attend}.py`, `defn/key_sum.py:85` | 25 |
| bounded radial share beyond the sample | 2633 | `defn/normalise.py:113` | 30 |

Counts are files in `tests/golden/derivation/` containing the name (grep). The 36 matches the task's release figure;
I did not re-count the zoo (no torch here, no derivation run).

## The general rule

A premise "P held on the sample, so P holds on every input of the law" has a proof in exactly two cases.

**(I) Invariance.** P's statistic is constant in the input (or confined to a fixed interval) by an identity of the
ops. Then it holds for every law, at every size the identity is size-free for, and in training when the identity holds
for every parameter value. No sample is needed, not even one.

**(II) Genericity.** P is `s(x, theta) != 0` with `s` real-analytic on a connected domain, and the joint law of
(x, theta) absolutely continuous. One witness gives `s != 0` almost surely (the zero set of a non-zero analytic
function is Lebesgue-null). Qualitative only: no constant, no exponent along an axis. With piecewise-analytic ops
(relu) it weakens to positive probability under a density positive at the witness.

Everything else is a data premise: a constant uniform along a scaling axis or in training for a statistic that is not
invariant, and absolute continuity of the law itself (II's hypothesis).

## The split

| premise clause | half | why |
|---|---|---|
| dense support: no structural zero in the pairing or the downstream reads, at the base build | structural (II) | already how `validate.dense_gradient_support` (:5797) reads a witness ("law-free") |
| dense support: the same at every size | structural, **not yet derived** | needs the support pattern's equivariance along the grown axis (one witness per orbit); `Primitive.gradient_support` reads no per-coordinate zeros |
| dense support: the data has no always-zero coordinate | data | a singular law; II's hypothesis fails |
| radial share: consumer 0-homogeneous in the norm's output (another norm, a cosine read) | structural (I) | Euler: `<grad l(y), y> = 0`, share exactly 0, all sizes, in training |
| radial share: consumer reading only the magnitude | structural (I), refuting | share exactly 1; the check already refutes it |
| radial share: `c < 1` uniformly for any other consumer | data | same ops, share 0.50 or 0.9997 by input law (check) |
| spread attention: weights in `[a/keys, b/keys]` where scores are bounded by a fixed M | structural (I) | `[e^-2M, e^2M]/keys` for every input, size and parameter value; today only the init form (`SOFTMAX_UNIFORM_INIT`) |
| spread attention: the same for unbounded scores (q.k), and in training | data | score range is the law's and the trained sharpness |
| spread attention: derivative's `|v - mean v| >= eps |v|` | data | a joint law of cotangent and keys; (II) gives only `!= 0` |
| use-sum: uses are copies read by a permutation-symmetric reader | structural (I) | every `g_u` is the same tensor: coherence = count exactly |
| use-sum: a fixed coherent fraction for uses with their own data | data | independent targets cancel as 1/count (check) |

Rough size of the structural half: dense support's graph clause is structural on all 36; the other three are
structural only on graphs with the named structure (bounded scores, 0-homogeneous consumer, copy uses), which needs a
per-graph count I did not run.

## Numpy check

`fleet/T37/check.py`, seed 0. Structural cases use Cauchy inputs and weights scaled by 100, so nothing leans on moments.

- II dense support: tanh net, witness at sample 0, 0 zeros over 100,000 inputs. Controls: relu is zero on 0.50 of
  inputs though witnessed; an always-zero input coordinate kills its column on every input.
- I radial share: 0-homogeneous consumer, max share 4.3e-31 over widths 16..2048. Control: consumer `|W y|^2 / 2`
  gives 0.496 on isotropic inputs (the stated on-paper bound is 0.50) and 0.9997 on inputs along W's top direction.
- I spread: cosine scores times M = 1.5, `K p` in [0.22, 4.42] for K = 16..4096, inside [0.050, 20.1]. Control: q.k
  scores, `K max p` grows 10.5 -> 169; at 4x score scale `K_eff / K` = 2.5e-3 against 0.38.
- I use-sum: copy uses, coherence / count = 1 to 5.1e-14 for counts 16..4096. Control: independent uses fall
  0.066 -> 0.0030; uses sharing a mean keep 0.20..0.35.

## Claim statements (drafts, not added)

1. `radial_share_zero_of_homogeneous`: for `l` differentiable on `R^n \ {0}` with `l(c y) = l(y)` for all `c > 0`,
   `<grad l(y), y> = 0`. Discharges `BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE` with c = 0 for such consumers. Elementary.
2. `softmax_weights_of_bounded_scores`: `|s_k| <= M` for all k implies `e^-2M / K <= p_k <= e^2M / K`. This is
   `SOFTMAX_UNIFORM_INIT`'s algebra with the bound taken from the scores' bound kind in place of the init law.
3. `use_sum_of_copies`: if `g_u = g` for all u in a set of size T then `|sum_u g_u|^2 = T sum_u |g_u|^2`. The engine
   side is the decider that the uses are copies (inputs constant along the axis, reader symmetric in it).
4. `analytic_nonvanishing_generic`: `s` real-analytic on a connected open `U`, `s(z0) != 0`, `mu << Lebesgue` on `U`
   gives `mu {s = 0} = 0`. I have not checked that Mathlib has the several-variable null-set lemma; the polynomial
   case would cover init-time graphs of polynomial ops.

## Where it would land

- Claims 1-3 are decisions on graph structure, so by CLAUDE.md they belong in the verified core
  (`formal/TensorEngine/Core/`), consulted where the premise is stated: `defn/normalise.py:_stated` (:89),
  the softmax `assumes` tuples, `solve._use_sum_stated` (:5161). A discharged remainder is dropped; the base check stays.
- Claim 4 backs the "law-free" sentences in `validate.dense_gradient_support` (:5797) and
  `validate.bounded_radial_share` (:5941), which today assert the transfer without a claim.

## Limits

- The check exercises the mathematics on toy ops, not the shipped code path; no engine rule was run.
- The every-size clause of dense support is placed in the structural half by argument only; no rule or check here.
- No zoo count, and no count of how many release graphs have each discharging structure.
