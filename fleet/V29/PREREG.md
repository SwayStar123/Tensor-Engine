# F200-V29 preregistration: Adam's normaliser sqrt(v) against batch B and duration D

Written before any measurement run (only a timing smoke test at a size outside the grid may precede the grid).

## Question
Adam's eps is added to sqrt(v_hat). Which batch/duration eps rule tracks the measured per-entry sqrt(v_hat) of a small
transformer, in the noise-dominated and in the mean-dominated regime, and is the engine-vs-Complete(d)P disagreement a
differing regime definition?

## Frozen predictions (slope of log sqrt(v_hat) per unit log B, log D)
Sources read before measuring; no engine, test or doc file is edited.

| side | regime | d/dlogB | d/dlogD | source |
|---|---|---|---|---|
| engine | noise-dominated | -1/2 | 0 | `tests/test_rule_findings.py::test_engine_eps_is_root_v_in_both_regimes` (`noisy.eps == Mono.of(batch="-1/2")`); `sde.py` co-scaled eps premise (H4: path average carries no D power) |
| engine | mean-dominated | 0 | A's own D power; -1/2 only on the iso-horizon family | same test (`signal.eps == mean_gradient`), `docs/research/adam_eps_duration.md` "Signal-dominated corner" |
| Complete(d)P | any (the table names no regime) | -1/2 | +1/2 | `tests/references.py` `COMPLETE_D_P_SCHEDULE["eps"]`; `docs/papers/complete_d_p.md` [tab:47] |

The paper claims no kept eps/sqrt(v) along D (paper note 9a item 5): its row is "what sqrt(v) would have to do for the
paper's eps to keep eps/sqrt(v)", by the paper's own "eps matches the gradient scale" [app:169].
The engine's mean-dominated D slope on a fixed loss is not derived (A's power is the problem's): no number is frozen
for it; the measured A-driven slope is reported descriptively. The engine's emitted schedule could not be read live
(the verified core is not built on this VM: `schedule` returns Undetermined), so the engine side is frozen from the
shipped test's asserted Monos.

## Setup (fixed in `fleet/V29/measure.py`)
- Model: plain-torch pre-norm transformer LM, width 32, 2 blocks, 2 heads, context 8, vocab 32; standard init.
- Task (one fixed loss): online samples from a fixed order-1 Markov chain (logits 2*N(0,1), seed 0); mean
  cross-entropy. D = sequences seen, K = D/B steps.
- Optimizer: `torch.optim.Adam`, eps = 1e-12 (eps/sqrt(v) << 1, so both rules give the same trajectory and the
  normaliser is rule-independent), shared schedule of both rules: lr = 0.1 sqrt(B/D), 1-beta1 = 8 B/D,
  1-beta2 = 4 B/D, zero moments, no weight decay.
- Cells: NOISE B in {1,2,4,8}, D in {2^11..2^14}; MEAN B in {256,512,1024,2048}, D in {2^16..2^19}; both from the
  same initialisation law. Seeds 0,1,2 (model init and data stream).
- Statistic: per parameter tensor, the median over entries of log2 sqrt(v_hat) (bias-corrected) at the end of the run
  (primary) and at run fractions 1/4, 1/2 (secondary). OLS of the seed-mean on (log2 B, log2 D) per tensor; headline =
  mean over tensors; SE = standard error over the 3 seeds' headline slopes; per-tensor range reported.
- Regime diagnostic (decides the label, not the cell's name): at each run's end state, 16 fresh batches of size B;
  mean share S = max(0, |gbar|^2 - tr(Var)/16) / mean|g|^2 over all entries. Cell-mean S < 0.2: noise-dominated;
  S > 0.8: mean-dominated; else mixed (reported as such, no regime verdict).

## Decision rule
- A side "tracks" the normaliser in a regime on an axis if the headline slope is within 0.15 of its prediction; the
  other side is "off" if it is further than 0.25 from its own. Between: unresolved.
- "Differing regime definition" is supported only if the paper's (-1/2, +1/2) tracks in one measured regime and the
  engine's noise-dominated (-1/2, 0) in the other. If the paper's D slope tracks in neither, the disagreement is not a
  regime definition (it is the differing assumption on record, or an error): NEGATIVE for the regime hypothesis.
- No exclusions; all 96 runs enter. A non-finite run is reported and its cell dropped from that seed's fit.
