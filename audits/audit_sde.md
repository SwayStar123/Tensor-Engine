# Audit: batch / duration scaling (SDE, time calculus, clocks, exposure, decay) — 2026-12-30

Read-only, on `origin/master` bbf02df8f5. Nothing was run: every finding is from tracing the code and re-deriving the
exponent algebra by hand. Files traced: `tensor_engine/sde.py` (S), `formal/TensorEngine/Core/TimeProgram.lean` (L),
`TimeUnits.lean`, `TimeForms.lean`, `TimeOrder.lean`, `TimeFilter.lean`, `TimeProgramApi.lean`, `core.py` (the
`time.schedule` wire), `parameterization._rendered`, `torch_bridge.param_groups`, `stock_reading.py`,
`primitives/route.py` (exposure attrs), `decay_reading.py`, `tests/references.py` against `docs/papers/complete_d_p.md`.

Skipped as already known: `results/audit/sde_rules.md` F1–F7 (HANDOFF 2315: asserted γ_D vs the Δ readers, fixed-memory
mean dominance, `off` as an equality, lookup rows without an Exposure, `uncertain` gating), `results/audit/optimizer_rules.md`
F2/F3 (coupled L2 refused for fixed memory, RMSprop), todo O10 / O19, "Routed ε in the sparse regime", "An unrecorded
routed share refuses all of `parameterize`", the tied table's batch law.

Result: **no wrong coefficient and no soundness bug found** on the paths traced. Two over-refusals and one quality item.

## Findings (newest first)

### F1. Decay, weight-relative and shared-eps comparisons are decided on the wrong cone (over-refusal) — CONFIRMED-BY-READING

`TimeProgram.lean` compares monomials after exposure with `Exp.le`, which is componentwise over every axis taken
independently ≥ 1 (`Rules/Exp.lean:72`). The schedule's own domain is smaller: every answer states `AT_LEAST_ONE_STEP`
(K = D/B ≥ 1, `sde.py` `schedule`, the `assumptions` list), the filter orders are read "uniformly over every batch
B ≥ 1 as K grows" in (own batch, K) coordinates (`TimeOrder.lean` header, `Order.le`), and a routed parameter's dense
rule holds only at own batch B·E ≥ 1 (below it is the recorded sparse crossover). On that cone {B·E ≥ 1, K ≥ 1} a
monomial `B^a D^d` is `(BE)^(a+d) K^d` and is ≤ 1 iff `a + d ≤ 0` and `d ≤ 0`. `Exp.le` instead asks `a ≤ 0`, `d ≤ 0`
and every exposure axis ≤ 0, so it calls ordered scales "crossing". Sound (the big cone contains the small one), but it
refuses determined cases:

- `trained` (L: `def trained`, used for `decay`, `decoupled`, `coupled`): nonzero init, Δ neither componentwise ≤ 1
  nor ≥ 1 → `.trained` ("the displacement and the init's scale cross").
- `finish`: `if i.relative && !i.delta.le []` → `.relative` for a weight-relative step.
- `least` (shared eps): two damped scales such as `D^-1/2` (a slow filtered first moment) and `B^-1/2` (root second
  moment) are ordered on K ≥ 1 (`D^-1/2 ≤ B^-1/2`) but refused as `.damping` "scales cross" (SUSPECTED for a shipped
  transform: needs one eps on a first-moment and a second-moment quantity, e.g. a graft of slow Muon with Adam; the
  Lean path is confirmed).

Reproducer A (dense, no exposure):

```python
from dataclasses import replace
from fractions import Fraction
from tensor_engine import Mono, TrainingScale
from tensor_engine.calculus import Identity
from tensor_engine.sde import schedule
weak = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
r = schedule(Identity(), replace(weak, displacement=Mono.of(batch="1/4", tokens="-1/2")), zero_init=False)
print(r.lr, r.weight_decay, r.weight_decay_decoupled)
```

Actual: `lr` is a Mono, `weight_decay` and `weight_decay_decoupled` are `Undetermined("decay: the displacement
batch^1/4 tokens^-1/2 and the init's scale cross")` (pinned by
`tests/test_batch_duration.py::test_decay_under_a_displacement_needs_the_init_and_comparable_scales`).
Expected: Δ = B^1/4 D^-1/2 = B^-1/4 K^-1/2 ≤ 1 for every B ≥ 1, K ≥ 1, so the trained size is the init's (t = 1):
`weight_decay_decoupled = H + Δ = batch^5/4 tokens^-3/2`, `weight_decay = that − lr = batch^-1 tokens^1/2`
(lr = `batch^9/4 tokens^-2`).

Reproducer B (routed parameter, the natural displacement):

```python
from tensor_engine import Exposure
routed = TrainingScale.noise_dominated("experts", duration_exponent=Fraction(-1, 2))
r = schedule(Identity(), replace(routed, displacement=Mono.of(tokens="-1/2")),
             exposure=Exposure(Mono.of(experts=-1), Fraction(1, 4)), zero_init=False)
print(r.weight_decay)
```

Actual: `Undetermined(... cross)` (pinned by `test_decay_at_an_expert_refuses_where_the_displacement_crosses_the_init`,
whose docstring argues "Delta grows with experts at fixed tokens"). Expected: Δ read at the expert's data is
(D·E)^-1/2 ≤ 1 wherever the expert sees one token (D·E ≥ B·E ≥ 1); it exceeds 1 only at experts > D, outside the
rule's domain. So t = 1, `weight_decay_decoupled = batch tokens^-3/2 experts^1/2`, `weight_decay = batch^-1 tokens^1/2`.
Consequence today: any displacement other than Θ(1) leaves the weight decay of every nonzero-init expert weight
undetermined; a weight-relative step on it is refused outright.

Cause: `formal/TensorEngine/Core/TimeProgram.lean` `trained` (`i.delta.le []`, `Exp.le [] i.delta`), `finish`
(`i.relative && !i.delta.le []`), `least` (`x.le ·`); `Rules/Exp.lean:72`.

General fix: one order on the schedule's cone, used by all three. Read each compared monomial in own coordinates
before the exposure shift (own-batch power = `unitDegree x`, K power = `x.get "tokens"`, as `TimeUnits.unitDegree`
already computes) and compare those two powers plus any remaining non-data axes componentwise, i.e. the `Order.le` the
filters already use. The two tests above then flip to determined values; the genuine crossing case (e.g. Δ =
`tokens^1/2 batch^-1`) stays refused.

### F2. A weight trained through uses of different exposure refuses the whole `parameterize` (over-refusal) — behaviour CONFIRMED-BY-READING, rule SUSPECTED

`sde.parameter_exposures` (S: the `len(distinct) > 1` branch) raises `DerivationError("...parameter uses have
different data exposures")`, and `parameterization._rendered` calls it unconditionally (`exposures =
parameter_exposures(d.graph, d.trained_uses)`), so width-only rules of every parameter are lost, with or without
`training`. Sibling of the todo item on an unrecorded share (same function, same blast radius), but a different case
and not listed.

Reproducer: `tests/test_routing.py::_tied_router(cut=False, top=2)` (a router weight shared with a dense use):
`parameterize(derive_for(g, ADAM), ADAM)` raises for the whole model (pinned by
`test_a_weight_trained_through_differently_exposed_uses_is_refused`).

Expected: the gradient is the sum of the uses' gradients; a dense use sees B tokens per step and a routed one B·E
with E ≤ 1, so the per-step noise variance is σ_d²/B + σ_r² E/B and the mean E-weighted likewise. Where the uses'
per-token gradient scales are equal (one parameter, the uses' `d.grad` equal) the dense use sets the order: exposure
`Exposure()`. In general the exposure is that of the use with the largest contribution `grad_use + E_use/2`; only a
tie between different exposures along some ray is undetermined, and then only for that parameter. Not derived further
here (the mean part weights by E, not √E, so the dominance check must be done for both moments).

General fix: return a per-parameter `Undetermined` exposure (as the todo item asks for the unrecorded share), and
derive the dominant use from the uses' gradient scales instead of requiring equality.

### F3. The lag-lift refusal raises instead of leaving one schedule undetermined (quality) — CONFIRMED-BY-READING

`sde.parameter_schedules` raises `DerivationError` for a parameter whose transform counts a rank under slow or hybrid
memory (`data.memory_class is not FIXED and data.transform.cap is not None`), outside the `try` that the neighbouring
per-parameter refusals go through, so one such group removes every group's batch / duration rule; the routed-unit
refusal next to it returns an `Undetermined` for that parameter only (`test_a_refused_routed_weight_gradient_refuses_
only_its_own_schedule`). Pinned as a raise by `tests/test_muon_rank.py:490`. Fix: return that parameter's
`ScheduleExponents` with the reason as `Undetermined` in the fields that read R (lr, update, diffusion), keep the rest.

## What checks out (hunt list)

- **Exposure per token, not per step.** `shiftMono` moves batch and tokens by the same E, so steps `D/B`, the horizon
  clocks and the per-step decay carry no E; the unit `E^1/2` is the static gradient's own (independent sum of B·P·E
  terms under a 1/B mean), and both the noise `σ (BE)^-1/2 · E` and the mean `E · A_sel` reduce to the coded factors.
  Checked for Adam and for SGD (whose lr reads the gradient unit): lr `B D^γ E^(γ+1/2)` in rule units both ways.
  Coupled L2 for an expert comes out `E^-γ` after the static `E^1/2`, as a direct drift balance gives.
- **No clocks on fixed-memory groups.** `MemoryClocks.default` gives ONE for fixed memory and for a hybrid first
  moment; `valid` rejects a contradicting declaration on the wire; a normalising manifold forces fixed memory and
  refuses a declared scaling clock; `param_groups` scales `1 - beta` by the rule only.
- **lr × B for scale-invariant steps.** Noise-dominated Adam / sign (fixed, hybrid, slow Adam): `B^1/2`; SGD fixed
  `B^1`, slow heavy ball `B^2 D^-3/2` with effective `B D^-1/2`; mean-dominated Adam and sign: `B/D` (lr·K fixed), which
  is the deterministic sign-descent law, not a misapplied linear rule. Fixed Adam under mean dominance now matches
  jointly with Γ = (σ_step/A)², which satisfies `2m − Γ = H` exactly.
- **No double counting of batch and duration.** The static rules carry no batch axis for a mean objective (the
  weight-gradient accumulation's batch length is used only for coherence and `exposure_unit_errors`); a batch-sum
  objective adds B once, in `seen_scale`, to A and σ alike. The duration shift is applied once to lr and once, with
  the opposite sign, to decay and coupled L2.
- **Schedule shape.** No coefficient reads a warmup or cosine shape; `precision/stagnation.Arc` is a diagnostic.
- **eps along batch.** eps reads `least` of its damped quantities at their state scales: `B^-1/2` on √v, `B^-1` on v,
  the filtered first moment's scale where it is first-moment damped, A under mean dominance, `+B` under a batch sum.
- **Complete(d)P.** `tests/references.py` `COMPLETE_D_P_SCHEDULE` matches `docs/papers/complete_d_p.md` [tab:40, 47,
  52-55, 58, 59, 61] and [cdp:109]; the eps disagreement is recorded as a disagreement and attributed correctly (the
  paper derives only η, k, λ on an iteration without ε).
- **Decay.** lr·wd = (B/D)·Δ/t for decoupled decay in every class; `EngineOptimizer` applies `1 − lr·wd` with the raw
  lr (not through the momentum gain), as the slow-SGD rule `wd = B^-1 D^1/2` assumes; stock SGD with decay is refused.
