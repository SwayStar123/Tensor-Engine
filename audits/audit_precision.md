# Audit: precision lints, low-precision readings, eps vs dtype (origin/master bbf02df8f5)

Read-only, nothing executed: every "actual" below is traced by reading, not run. Scope: `tensor_engine/precision/`,
`compounding.py`, `formats.py`, `working_precision.py`, the `lint(precision=)` entry. Skipped as known:
accumulation term count not floored / the `ValueError` on K < 1 (`audit_primitives2` #4), v as an instantaneous
square, no first-moment row, compounding's vs stagnation's two update ratios, `schedule_tail` not in lint
(`docs/research/precision.md`).

Counts: soundness 1, wrong-coefficient 0, over-refusal 1, quality 4.

---

## 1. Under fp32 master weights + a narrower autocast format, no weight is range-checked in the format the forward reads it in (soundness: lint silent on a real hazard; CONFIRMED-BY-READING)

`Precision(weights=FP32, tensors=FP16)` is the standard AMP run. Under `torch.autocast` every `linear` / `matmul` /
`conv` casts its weight operand to the autocast dtype, so the forward reads each weight (and, under a unit gauge, each
materialised effective weight) as an fp16 tensor. No loss scale touches that copy. The lint checks weight rows in
`precision.weights` only.

```python
from tensor_engine import ADAM, Precision, lint
from tensor_engine.formats import FP16, FP32
from tensor_engine.model_zoo.models import mlp

def weight_range(p):
    return [f for f in lint(mlp(), ADAM, precision=p)
            if f.kind == "range" and f.reason.startswith(("stored weight", "stored effective weight"))]

print(weight_range(Precision(FP16, FP16)))   # W_h1: "entries like n^(-1/2) ... within a size ratio of 2^60.0 along width"
print(weight_range(Precision(FP32, FP16)))   # traced: [] 
```

- Expected: the second call still reports W_h1 (n^-1/2) and W_out (n^-1) against fp16's 30 binades (2^60 and 2^30
  along width): the autocast copy has the stored weight's exponent and fp16's window, and nothing rescales it.
- Actual: no weight finding. `_range` sends `WEIGHT`, `EFFECTIVE_WEIGHT`, `UPDATE` to `precision.weights`
  (`precision/lint.py:35`, `:200-201`); fp32's 254 binades over |p| <= 1 exceed `MAX_AXIS_BINADES`, so the row is
  dropped (`:217-220`). `stored_tensors` has no row for a weight read in the tensors' format
  (`precision/range.py:223-226`).
- Fix (general): a weight the forward reads is also a forward tensor: check `WEIGHT` / `EFFECTIVE_WEIGHT` rows in
  both formats wherever `tensors` has the narrower window (one extra row kind "weight as read", format `tensors`),
  or state in `Precision` that `tensors` narrower than `weights` leaves the cast unchecked and emit
  `precision unchecked` for it.

## 2. `rounding_noise` adds two `Undetermined`s when the verified core is unavailable (over-refusal: crash in place of the conservative path; line CONFIRMED-BY-READING, reachability SUSPECTED)

`sde.schedule` without the compiled core returns `ScheduleExponents(u, u, ..., u)` with every field
`Undetermined` (`sde.py:985-988`), `steps` and `one_minus_beta1` included. `precision/rounding.py:232` computes
`s.one_minus_beta1 + s.steps` unguarded; `Undetermined` defines no `__add__` (`sde.py:556-562`), so it is a
`TypeError`. Range, stagnation and compounding all guard the same fields (`scheduled`, `_times`, `_sum`).

```python
from fractions import Fraction
from tensor_engine import ADAM, Precision, TrainingScale, core, lint
from tensor_engine.formats import BF16, FP32
from tensor_engine.model_zoo.models import mlp

core._LIB = None                     # the "core unavailable" path CLAUDE.md promises is sound and stated
weak = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
lint(mlp(), ADAM, training=weak, precision=Precision(BF16, FP32, rounding="stochastic"))
```

- Expected: a `precision unchecked` "rounding: verified core unavailable ..." finding per parameter (as stagnation
  and range give through `Quantity.open` / `Undetermined`).
- Actual (traced): `TypeError: unsupported operand type(s) for +: 'Undetermined' and 'Undetermined'`, if nothing
  earlier in `lint` refuses first without the core (not traced). `RoundingNoise.steps` / `.memory` are typed `Mono`
  and `accumulated` calls `self.memory.value` with no undetermined branch.
- Fix: carry `memory` as `Mono | Undetermined` (first undetermined wins, as `range._times`), make `_known` return it,
  and have `accumulated` raise the named `DerivationError`.

## 3. `at_regime` mixes rows that never share a step (quality: findings and loss-scale windows on wrong evidence; CONFIRMED-BY-READING)

`precision/range.py:295-299`: a tensor with no row of the asked regime contributes **all** its rows ("else its only
one"). `_transient` (`:279-292`) emits INIT, PEAK and LOW rows independently, so a gradient can have TRAINED + PEAK +
LOW and no INIT (its step-1 reading equals its trained one), or TRAINED + INIT and no PEAK. Backward tensors only ever
have a TRAINED row (`:209`), so the "(init)" window compares step-1 gradients with trained backward tensors
(`tests/test_lint_precision.py:337-363` pins that mix: "span -1 to 1/2" is ln's trained backward n^-1 against W_r's
init gradient n^1/2).

```python
from fractions import Fraction
from tensor_engine import Mono
from tensor_engine.formats import FP16
from tensor_engine.precision.lint import _loss_scale
from tensor_engine.precision.range import Kind, Regime, Stored, at_regime

G, half = Kind.GRADIENT, Fraction(1, 2)
rows = (Stored("A", G, Regime.TRAINED, Mono(), "A"), Stored("A", G, Regime.INIT, Mono.of(width=1), "A"),
        Stored("B", G, Regime.TRAINED, Mono(), "B"),            # B: step 1 reads its trained scale, so no INIT row
        Stored("B", G, Regime.PEAK, Mono.of(width=half), "B"), Stored("B", G, Regime.LOW, Mono.of(width=-half), "B"))
print([t.key[1:] for t in at_regime(rows, Regime.INIT)])
print([f[2:5] for f in _loss_scale(rows, FP16, lambda name: ()) if "(init)" in f[2]])
```

- Expected at step 1: A n^1, B n^0: span 0 to 1, closed within 2^30, both groups flat (a per-group scale keeps each).
- Actual (traced): `at_regime` returns A@INIT and B@TRAINED, B@PEAK, B@LOW; the finding says "span -1/2 to 1: closed
  within a size ratio of 2^20.0" and lists B as "their own powers spread: per-tensor scales". The public
  `loss_scale(..., regime=Regime.INIT)` takes the same members: its window is the intersection over B's three rows,
  and it returns `(None, None)` with no `why` unless the caller supplies base values for B's PEAK and LOW keys
  (`range.py:449-450`).
- Direction: over-warning for gradients; for the backward rows the init window is neither bound (the init backward
  scales are not derived at all), so "(init)" can also be too wide.
- Fix: per tensor and regime pick one reading: its own row; INIT falls back to TRAINED only; PEAK to the max of its
  rows, LOW to the min. Backward tensors get per-step rows from onset's recurrence, or the non-trained regimes state
  them unchecked.

## 4. `Precision.moments` is dead, and its default names the wrong dtype (quality; CONFIRMED-BY-READING)

Every `SECOND_MOMENT` row carries a law refusal: `_moment` sets `law = input_law or _moment_law(...)`
(`range.py:168`) and `_moment_law` returns an `Undetermined` on all three paths (`:150-160`); the string-statistics
branch sets `law=v` (`:266-268`). `_range` `continue`s on `range_law` (`lint.py:191-194`) before the format is chosen,
so `fmt = precision.moments or precision.tensors` (`:202-203`) never reaches a finding:
`lint(mlp(), ADAM, precision=Precision(E4M3, E4M3, moments=m))` is identical for every `m`
(`tests/test_lint_precision.py:499-503` asserts as much). The drift finding is exponent-only and needs no entry law;
refusing it for the law's sake also hides v's n^-2-type drift, the fastest of any stored tensor.
The default `None -> tensors` is also the wrong state dtype: `torch.optim` and `EngineOptimizer` states take the
parameter's dtype (`weights`), so it would misreport AMP runs the day the row goes live.
- Fix: either delete the field (no dead knobs) or emit the base-free drift for v from its root exponent (entries =
  2 x root; event rates stay refused), defaulting the format to `weights`.

## 5. No lint row for eps against the state format (quality: missing check; CONFIRMED-BY-READING that no row exists)

The engine's eps tracks the gradient scale (recipe step 5), so it shrinks with width and batch like the stored
gradient. `compounding.vanishes` (eps <= tiny/2 rounds to 0 where it is added, `compounding.py:193-196`) has no
caller in `tensor_engine/` (only docstrings cite it), `stored_tensors` has no eps row, and `compounding.onsets`'
"eps" condition is the flush comparison, not the rounding of eps itself.
`lint(mlp(), ADAM, training=..., precision=Precision(FP16, FP16))` reports gradient drift toward underflow and says
nothing about eps, though in an fp16 state eps underflows first: fp16's tiny/2 = 2^-25 ~ 3e-8 is above Adam's
default 1e-8 at the base already, and any eps like n^-1 B^-1/2 crosses it within a few doublings (0/0 = NaN on a
flushed entry, or m/eps steps).
- Fix: a stored-scalar row for eps in the format it is formed in (`grades.Formed` per damped quantity: STATE -> the
  state's format, FLOAT32 -> fp32), with `vanishes` as its flush threshold; base-free it is one more drift line.

## 6. `compounding._onset` returns None both for "never holds" and "holds at every size" (quality; CONFIRMED-BY-READING)

`compounding.py:466-469, 476`: an atom with no power along the axis returns None when it fails at the base and is
skipped when it holds; with no moving atom left the result is also None. So `onsets(...)["freeze"]["width"]` is None
for beta2 = 0.999 in bf16 (1 - beta2 = 1e-3 <= u/2 = 2^-9: frozen at every width) and for beta2 = 0.99 (never
frozen). A caller reading None as "no onset, safe" is wrong in the first case; the docstring says only "None where
that does not move".
- Fix: return a named value for "holds at the base and at every size" (e.g. the base size itself, or a two-valued
  result), as `RangeCrossing.why` does with "past the bound at the base already".

---

## Checked and found consistent (no finding)

- `formats`: IEEE / E4M3 / E5M2 constants, `overflow` / `normal` / `flush` boundaries, `ulp`; u = 2^-t used
  consistently (stall u|w|/2, Kahan u^2|w|/4, freeze u/2, SR 2u|x||d|).
- `stagnation`: `stays`, `_cells` (power-of-two quarter spacing, subnormal cell, top binade), `law.below`,
  `guaranteed_fraction`, `schedule_tail` inversion (linear and half-cosine), `ratio` (update over trained weight,
  gauge-free).
- `range`: stored weight / gradient / update gauge factors, mean-loss 1/B on backward rows, `window`, `fractions`,
  `block_fractions` (amax density, clamp, non-maximal bands), `loss_scale` closing sizes.
- `rounding`: `_position_variance` (Fourier and partial-moment branches), `expected_variance` tails, `_pieces`.
- `accumulation` / `_swamped`: gain bounds, move / stall crossings (2^t and 2^(t+1) at rho = 1).
- `compounding`: `freezes`, `rise_band`, `flush_gradient`, `_flush_level`, onset rounding direction (exact for float
  sizes).
- Not a bug: gradient rows in `tensors` (under AMP the weight gradient is formed in the autocast dtype before the
  cast back).
- Nit, other area: `damped.Sizes.roundoff` is `torch.finfo.eps` = 2u, documented as the unit roundoff
  (`damped.py:65`; `validate.damped_units`' sqrt threshold is off by sqrt(2)).
