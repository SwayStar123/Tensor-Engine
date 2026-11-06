# Theory fuzzer (task 69): open follow-ups

IDs (A1-A13, B1, C1-C2, V1-V8, Q1-Q2) and minimal cases are in `results/fuzz/REPORT.md` (the "Follow-up PRs
(not here)" list there maps the engine items to PRs); each line below is one follow-up PR's scope.

## Engine bugs
- A2: feed the row-share law into the parameter-gradient scale (position tables).
- A3: run `_has_joint_scaling` in sde.py's slow / hybrid branches.
- A4 / B1: positivity attainment keys by slot, the missing rows, and a configuration-space coverage test.
- A6: scale invariance for a dimensionless gain before a norm.
- A12: divisors restricted to the loss's ancestors.

## Missing preconditions
- A1: HyperP-family flat steps state `FULL_RANK_GRADIENT`.
- A5: the displacement scale in `TrainingScale` or `ISO_HORIZON`.
- A7: P·k/N ≳ 1 in `BALANCED_EXPOSURE`.
- A8: refuse a binding clip.
- A9: document `mean_noise_ratio`.
- A13: the training-gradient reading in the affected rules' `assumes`.

## Validator and diagnostics

V2 RMS over visible keys; V3 TP feature_reduce; V4 onset step 1; V5 the rank check in
`tp.compare`.

## Fuzzer calibration
- the random-graph false-alarm rate at base widths matched to calibration, with the A13 structure out of the null;
- a seq-axis calibration set;
- full common random numbers in `validate.measure`;
- the unshrunk tail, and the unattributed SGD fires (seeds 8, 11, parts of 1 and 25), plus C1 / C2;
- the band re-selected to 0.23 at train 11 (was 0.20): the AttnRes case's in-allowance depth profile now enters
  the null (findings 2026-11-06); whether the fuzzer should drop a case's documented in-allowance mechanisms; the
  random-graph rate and power are not re-measured at 0.23;
- a quantity the engine bounds is judged on its closed side only: an upper bound's attained floor
  (`Check.floor`) is not gated on fuzzed graphs, so a collapse below it agrees.

## Theory

Q2 (zero-init depth read) and the α = 1 stream `delta` decay along depth. Q1 (fixed-filter sign / polar batch rule)
is derived under stated assumptions (task 79, `optimizer_calculus.md`).

## Bug-fix task (roadmap, 2026-11-05)

From `results/fuzz/REPORT.md` on #114; each has a minimal case:
- A2: a learned position table's gradient goes as seq^-1;
- A6: a zero-gradient gain before a norm still gets an lr;
- A12: a dead branch ending in a norm raises KeyError;
- A13: SGD parameters whose init-scale gradient is below the training-scale gradient their lr is sized from; the
  training reading is missing from `Rule.assumes` (`vocabulary.py:93`, `mix.py:119`, `solve.py:254` / `:1776`,
  `calculus.py:2145`); plus C1 / C2 from its shrink;
- the slow-memory K^0 case;
- the positivity-classification refusals (hardswish / relu6 / hardsigmoid before a norm, delta-rule variants, zero-init
  shortconv);
- the B^((d+1)/2) one-step case;
- the HyperP full-rank and MoE all-experts-get-tokens preconditions;
- an active clip on SGD.
