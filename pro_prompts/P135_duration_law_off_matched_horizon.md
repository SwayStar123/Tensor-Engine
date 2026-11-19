# P135 — The learning-rate duration law for real runs (off the matched horizon)

You are a research mathematician with read access to the Tensor Engine repository (the current directory). Do not run
tests, builds or training; read code, docs and result files freely. Write the complete answer in your reply. Label every
claim **proved**, **heuristic** or **numerical (from the cited measurements)**, with explicit hypotheses. For any
target that is false, give the counterexample and the strongest true replacement. Go beyond the targets where the
mathematics leads.

## Setting

The engine's batch/duration factors come from an SDE argument (`tensor_engine/sde.py`, `TrainingScale`, `SDE_STEPS`;
`CLAUDE.md` recipe step 7). Under Adam its duration lr factor is D^-½ (D = tokens), resting on a "weak force /
iso-horizon" convention: A/σ = ½ at the base point and D/B_simple equal on the base and transferred runs
(B_simple = tr Σ / |G|², the gradient noise scale). PR #329 (branch `cl-weak-force-premise`) makes this an explicit user
assertion (`TrainingScale.iso_horizon()`, premise `MATCHED_HORIZON`); without it lr/eps/decay are undetermined.

Measurements (tiny dense LM, Adam, 3 seeds; `research/batch_duration_regime/REPORT.md` on branch
`cl-batch-duration-regime`, and `research/model_kappa_replication/REPORT.md` on `cl-model-kappa-replication`):
- Duration ×4 at three horizons: the optimal lr scales as D^-0.37, then D^-0.20, then D^-0.11 (not D^-½); the miss does
  not close at longer horizons; warmup and constant-vs-cosine do not explain it.
- Batch ×4 at fixed tokens: √B holds while the batch is below B_simple at both ends (B^0.58, B^0.62) and collapses to
  B^0.18 once the target batch is mean-dominated.
- B_simple measured 5 at init, 48 at ¼ of the run, 81 at ½: it grows during training. D/B_simple grows ×1.3–4 per ×4
  tokens.

## Targets

1. **The right duration law.** Derive the optimal lr's dependence on D for Adam (and SGD) when D/B_simple is not held
   fixed, i.e. along the runs people actually do (fixed batch, more tokens). Use a model where the gradient noise scale
   grows during training (as measured) and the loss follows a power law in steps. Give the exponent (or its
   dependence on measurable quantities) and its limits; explain the measured D^-0.37 → D^-0.11 trend, or show it is
   inconsistent with your model.
2. **What the engine can state.** The engine is coefficient-only: it must not fit or measure. Which quantities would a
   user have to assert (e.g. a noise-scale growth exponent, a loss power law) for the engine to derive the duration
   factor off the matched horizon, and what is the rule given them? Is there a regime in which the factor is
   graph-determined?
3. **Batch above the critical batch.** Derive the batch law across B_simple (√B below, saturating above) and how B_simple's
   growth during training enters a fixed-tokens batch transfer.
4. **Check.** A decisive pre-registered experiment separating your law from D^-½ and from D^0.
