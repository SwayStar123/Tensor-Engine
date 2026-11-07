# Theory fuzzer (task 69): open follow-ups

IDs (A1-A13, B1, C1-C2, V1-V8, Q1-Q2) and minimal cases are in `results/fuzz/REPORT.md` (the "Follow-up PRs
(not here)" list there maps the engine items to PRs); each line below is one follow-up PR's scope.

## Open after task 77
Task 77 fixed A2, A3 (+ p11 and the fixed-force K^0 case refused), A4 / B1, A6, A12 and M9, and derives or states
A1, A5, A7, A8 (also through wrappers), A9 and A13; C1 is A13 plus finite size, C2 states `UNIT_LOSS_GRADIENT`.
Open:
- C2: a cross-entropy seed for a scaled class dim (l1 at most 2, RMS classes^-1/2), not only the stated reading;
- C1: SGD's batch-mean cross-sample crossover (m ~ examples per step) is not recorded;
- A5: the displacement is stated Θ(1), not a `TrainingScale` input;
- a lookup whose ids and uses grow along different rays is refused (derive per ray with `Graph.along`);
- HyperP on a traced MoE is refused on every axis, not only along experts;
- `TRAINING_GRADIENT_LR` is read off the whole parameter, not each coupled slice (`parts._slice_gradients`);
- the router's exposure is the experts' (experts^-1), though it reads every token: unchecked.
- `experiments/fuzz/clocks.py`'s fixed family is off the iso-horizon family (A3): its rows now run at base lr, so the
  2026-11-05 fixed-problem numbers (findings 'SCG's batch rules...') are stale until a full rerun.

## Validator and diagnostics

V2 RMS over visible keys; V3 TP feature_reduce; V4 onset step 1; V5 the rank check in
`tp.compare`.

## Fuzzer calibration
- the random-graph false-alarm rate at base widths matched to calibration, with the A13 structure out of the null;
- a seq-axis calibration set;
- full common random numbers in `validate.measure`;
- the unshrunk tail, and the unattributed SGD fires (seeds 8, 11, parts of 1 and 25);
- the band re-selected to 0.23 at train 11 (was 0.20): the AttnRes case's in-allowance depth profile now enters
  the null (findings 2026-11-06); whether the fuzzer should drop a case's documented in-allowance mechanisms; the
  random-graph rate and power are not re-measured at 0.23;
- a quantity the engine bounds is judged on its closed side only: an upper bound's attained floor
  (`Check.floor`) is not gated on fuzzed graphs, so a collapse below it agrees.

## Theory

Q2 (zero-init depth read) and the α = 1 stream `delta` decay along depth. Q1 (fixed-filter sign / polar batch rule)
is derived under stated assumptions (task 79, `optimizer_calculus.md`).
