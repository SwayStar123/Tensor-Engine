# F200-X11: stated premises (N-Z) a model's own graph refutes

Master bbf02df, verified core built (elan 4.34.1, `tools/build_core.py`). `assumptions.py` has 263 module-level
`Stated` names; the N-Z half is 121 (nominal shape RMS .. window ids). In ~45 min, 11 of them were attacked with
traced MLPs (`fc1 -> body -> head`, widths 4/8, MSE, Adam): **7 findings (severity P)**, 4 negatives. The other ~110
kinds (routes, attention, optimizer transforms, lookups, depth) were not attempted.

Repro: `python fleet/X11/repro.py [case]` (`harness.py` beside it); raw output in `repro_output.txt`.
Caveat: `Derivation.stated` entries carry `at=()` for these kinds, so the charged op is attributed by elimination
(each finding has one op of the premise's kind, or the others are decided).

| # | Premise (assumptions.py) | Refuting body | Engine | Why the graph refutes it |
|---|---|---|---|---|
| F1 | symmetric activation input (:2501) | `gelu(relu(h))` | stated | relu's output is >= 0: never symmetric |
| F2 | relu change unmasked (:2456) | `relu(-(h*h))` | stated | input <= 0 everywhere: output and change identically 0, all of d masked |
| F3 | signed sum separation (:1503) | `tanh(h) + tanh(-h)` | stated, no issue | tanh is odd: the sum is exactly 0, rho = 1 |
| F3b | same | `h - h` | stated, plus issue "identically zero" | the cancel is decided, the premise is still exported |
| F4 | summed terms not anticorrelated (:2525) | `(t - t.mean(-1, keepdim=True)).sum(-1)` | stated | the summed axis has fixed sum 0, exactly the layer-norm case the statement names |
| F5 | orthogonal addends (:1509) | `relu(h) + 1.0` | stated | "for a fixed offset, E[X] = 0", but E relu(h) > 0 (`offset_mean` already derives this sign) |
| F6 | representative selection (:905) | `pad(tanh(h), (0, n))[..., n:]` | stated, plus a parameter issue | the slice keeps only the padding: a zero share of the energy |
| F7 | undrawn init read as a draw (:803) | `fc2(relu(h))`, `fc2.weight` constant | stated | constant W on a nonzero-mean input: the statement's own sqrt(fan_in) failure case |

## General fixes (decide from structure)

- **F1** `measurable.symmetric_input` (measurable.py:401) and `attainment._symmetric` (claims/attainment.py:130) return
  only True / None. Return False where `entry_floor` / `entry_ceiling` (already used by `offset_mean`,
  measurable.py:410) bound the input on one side: the entry then reads `upper_only` and is recorded failed.
- **F2** RELU_CHANGE_UNMASKED is a claim regime (claims/elementwise.py:734) with no decision. Add it to
  `DECIDED_READS` (claims/attainment.py:137): False where `entry_ceiling(x)` is nonpositive (output identically zero,
  the relu is a structural zero), True where the input is symmetric and not grown (the claim's first branch).
- **F3** The cancel detector reads fixed linear combinations only. Give primitives a parity fact (odd / even in their
  input) and canonicalise `f(-x) = -f(x)` before the cancel check; where a cancel is decided (F3b), drop
  SUM_SEPARATION for that op as `_row_premises` does for `refuted_premises` (solve.py:3091).
- **F4** `measurable.summed_terms` (measurable.py:378) reads `Primitive.fixed_sums` of the direct producer only
  (centred norms). Make fixed sums a propagated linear fact: `x - mean_axis(x)` has fixed sum 0 along that axis, kept
  by per-entry scalings that are constant along it.
- **F5** `defn/rules.py:749` charges ORTHOGONAL_ADDENDS to every `SumRules` joint value. For an offset decide it with
  the mean `offset_mean` derives: exact 0 holds; a derived nonzero mean reads the cross term 2 c E[x] (same sign: a
  lower bound, no premise; opposite: `offset mean not cancelled`'s failed branch).
- **F6** `primitives/base.py:720` states REPRESENTATIVE_SELECTION on every entry-selecting op. Decide it from the
  kept positions' provenance (the copy tracking that already raises the parameter issue): all kept entries structural
  zeros = refuse / zero scale; all nonzero entries kept = exact.
- **F7** `defn/matrix.py:211` states UNDRAWN_INIT_READING whenever `init_law.base_law` is not a draw. For a constant
  law decide the reading from the input's mean (`conditional_mean`, entry floors): nonzero mean = coherent gain
  fan_in (derive otherwise), zero mean = the CLT reading holds without the premise.

## Negatives (engine decides or refuses)

- offset mean not cancelled: `sigmoid(h) - 0.5` decided failed ("fails from the graph at sub").
- norm eps negligible: `layer_norm(h / n^2, eps=1e-5)` not stated; issue "degenerate ... vanishes".
- nonzero norm rows: `layer_norm(0, eps=0)` refused at trace (NaN graph check).
- spread feature softmax: softmax of growing scores refused by the frontend.
- sign arguments nonzero: not testable this way (a fixed-count feature slice is refused by the frontend).

## Setup notes

`apt` needed `apt-get update` first; `tools/build_core.py` needs elan (not in the task's setup line). Without the
core, three cases refuse with "verified core unavailable" instead of stating. No engine, test or doc file edited.
