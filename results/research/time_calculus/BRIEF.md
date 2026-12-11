# time_calculus: brief (lead, 2026-12-11, master c2b094b52a; #670 = origin/cl-p448-interval-upper, unmerged)

Question. Does one calculus, proved once in Lean and compiled into the verified core, derive everything about how
coefficients and their premises depend on the time axis (steps k, batch B, duration D/T, beta1/beta2 clocks under
slow / hybrid / fixed memory, eps placement and damping, warmup / schedules, onset and transients, first-step norms, SDE
factors), so that the hand-written per-case code, its stated premises and the tests it makes redundant can be deleted?
Never propose generating tests. Candidate shapes: a time-scaling algebra over (k, B, D, beta, eps) exponents; a
max-plus / tropical recurrence over the optimizer state; a two-timescale / matched-asymptotics calculus for transients.
Known wall: k/n and T/n (steps or sequence length against width).

Code in scope: `tensor_engine/sde.py`, `step_constants.py`, `onset.py`, `objectives.py`, `symbolic_betas.py`,
`step_damping.py`, `damped.py`, `compounding.py`, `decay_reading.py`, `step_correlation.py`, the time parts of
`calculus.py` (MemoryClass, MemoryClocks, GapOrder, horizon_power, Transform memory / damping / bias correction /
response scope / falling step / lag lift / momentum_filter / step_degree / noise_powers / below_damping_degree),
`solve.py` eps sizing (`eps_params` 3618 .. `_peak_sized_steps` 3997), `first_step*` hooks in `primitives/*`, the
first-step parts of `validate.py`; #670's diff (`git diff master...origin/cl-p448-interval-upper`): history-max steps,
earliest-layer and placed-read readings, `_upper_reads`, `_moved_by`, `interval_params`, `_falls_reads`,
`EPS_DAMPED_ONSET`, `objectives.seed_attained`.
Lean: `formal/TensorEngine/{Proofs,Generated,Axioms}/{AdamSde,AdamSdeLimit,AdamSdeVariants,BatchLimit,UniformInTime,
StepConstants,StepShare,Recurrence,TrainedRules}*`; claims in `tensor_engine/claims/` (adam_sde*.py, batch_limit.py,
schedules.py, steps.py, step_constants.py, step_share.py, recurrence.py, trained_rules.py, uniform_in_time.py, ...).
Verified core: `formal/TensorEngine/Core/` (no time-axis decider there today).

Precedents (read, quote, do not redo): `git show origin/pro-answers:results/research/<dir>/RESULT.md` for
`primitive_calculus` (format and rigour), `compute_not_prove` (computation decides a value at one point (L), never
uniformity over a growing axis (U)), `transient_irrelevance` (staircase collapse theorem: for degree-0 steps with every
eps sized and the run bracketed, the onset recurrence is <= K+1 rule evaluations at static staircase states),
`many_tokens_limit` (Q = B T is the wrong variable; c_pop; P_eff(inf)/n crossover).

Out of scope (sibling swarms): per-architecture x optimizer Lean limit proofs (limit calculus); moment claims (moment
calculus); assumption bookkeeping in general (assumption calculus); width / depth / heads axes (axis calculus).

Labels: every claim QUOTED (path:line), PROVED (argument given) or CONJECTURE. Engine findings are unexecuted: label them
so, with path:line and the reasoning.
