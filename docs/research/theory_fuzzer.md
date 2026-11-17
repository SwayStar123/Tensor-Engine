# Theory fuzzer (task 69): open follow-ups

IDs (A1-A13, B1, C1-C2, V1-V8, Q1-Q2) and minimal cases are in `docs/research/fuzz_report.md` (the "Follow-up PRs
(not here)" list there maps the engine items to PRs); each line below is one follow-up PR's scope.

## Open after task 77
Task 77 fixed A1-A9, A12, A13, B1, M9 (A3 also refuses the fixed-force K^0 case, A8 also through wrappers; A5 is
derived: `TrainingScale.displacement`); C1 is A13 plus finite size, C2 is stated (`UNIT_LOSS_GRADIENT`). A9 has
nothing left to derive: the absolute reading is the only one with constant-free noise candidates, and the crossover
at K* = r² (`_dominant` refuses it inside the ranges) is not a monomial; r is a property of the loss, a user input.
Open:
- C2: not reachable with one exponent per tensor. g = p − onehot has RMS C^-1/2, l1 ≤ 2, peak Θ(1)
  (`cross_entropy_uniform_gradient`); CLT and g-built aligned sums need the RMS, aligned sums against a dense partner
  not built from g need Hölder l1(g) × peak(partner), the readout's maximal update needs the peak. Seeding the RMS
  alone fixes the mix grad row but leaves W_gate's training gradient +1/2 off and raises a scaled-class readout's SGD
  lr to n^-1/2. Missing: a peak (ℓ∞ per dim) exponent beside the RMS one, read by contractions' aligned sums (min of
  Cauchy-Schwarz and Hölder, with a Hölder claim) and by the loss input's maximal-update desideratum.
- C1: SGD's batch-mean cross-sample crossover is not recorded.
- A lookup whose ids and uses grow along different rays is refused (`Graph.along` per ray).
- The peak-sized step's gap (`solve.peak_sized_step`) is read per parameter, not per coupled slice (`parts._slice_gradients`).
- The router's exposure is the experts' (experts^-1) though it reads every token: unchecked.
- `experiments/fuzz/clocks.py`'s fixed family is off the iso-horizon family: its rows run at base lr, so the
  2026-11-05 fixed-problem numbers are stale until a rerun.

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
  random-graph rate and power are not re-measured at 0.15 (selected with the init-noise floor and the depth read's own feature, findings 2026-11-17);
- a quantity the engine bounds is judged on its closed side only: an upper bound's attained floor
  (`Check.floor`) is not gated on fuzzed graphs, so a collapse below it agrees.

## Theory

Q2 (zero-init depth read) and the α = 1 stream `delta` decay along depth. Q1 (fixed-filter sign / polar batch rule)
is derived under stated assumptions (task 79, `optimizer_calculus.md`).
