# Parallel batch: McCandlish noise-scale claim, formalization map, weight decay principle, codegen

Draft for the main session to fold into `docs/findings.md`, `docs/todo.md` and `docs/formalization.md`. Each item below has
up to three parts: a findings entry, todo changes, formalization-checklist changes.

## 1. Gradient noise scale claim (todo P1.9a, formal side item 1)

### Findings entry

**2026-10-04: McCandlish's quadratic-model result is a proved claim; the noise / signal boundary is derived from it.**
New claim `gradient_noise_scale` (`tensor_engine/claims/schedules.py`; proof `formal/TensorEngine/Proofs/SchedulesNoise.lean`).
- **What is proved.** One minibatch SGD step on an exactly quadratic loss, θ1 = θ0 − ε g with g = (1/B) Σ_b (G + ξ_b),
  where the B per-sample noises are independent, mean zero, in L² and share the covariance Σ. Only these moments are
  assumed: no Gaussianity, no identical law.
  - (a) E[L(θ1)] − L(θ0) = −ε|G|² + (ε²/2)(GᵀHG + tr(HΣ)/B), exactly.
  - (b) If GᵀHG > 0 and tr(HΣ) ≥ 0, the expected change has a unique minimiser ε* = ε_max/(1 + B_noise/B), and its
    minimum is ΔL_max/(1 + B_noise/B), with B_noise = tr(HΣ)/(GᵀHG). Every other ε is strictly worse.
  - (c) If B_noise and the best step's progress are constant and step counts are real numbers (McCandlish's
    continuum reading), then (S/S_min − 1)(E/E_min − 1) = 1, with S > S_min and E > E_min. Also S → S_min as
    B → ∞ and E → E_min as B → 0⁺, so S_min and E_min are the infima.
  - Exponent reading: max(1, B_noise/B) ≤ 1 + B_noise/B ≤ 2 max(1, B_noise/B).
- **Engine.** `sde.regime(batch, noise_scale)` and `TrainingScale.measured(batch, noise_scale)` take the regime from
  the claim's terms. The run is in the noise regime when the batch-reading term B_noise/B dominates (B < B_noise), and
  in the signal regime otherwise; at B = B_noise the constant term is taken. The stated regime
  (`TrainingScale("noise" | "signal")`) is unchanged, so the behaviour dump is byte-identical.
- **Cross-check (test).** Two independent derivations agree for SGD at fixed tokens. The SDE iso-horizon rule's learning
  rate has batch exponent 1 in the noise regime and 0 in the signal regime, and so does McCandlish's
  ε* = ε_max/max(1, B_noise/B).
- `claim_readers` now also scans `sde.py` (`RULE_MODULES`), so the schedules claims print their readers
  (`sde.schedule`, `sde.anytime`, `sde.regime`). Before this, they showed none.
- **Not claimed:**
  - the per-transform (Adam / sign / Muon) version, which is formal item 2 and waits for the GPU test;
  - B_noise varying during training, under which (c) holds only piecewise;
  - real losses being quadratic beyond second order in the step.

### Todo changes

- P1.9a "Formal side", item 1: done (2026-10-04). The claim is `gradient_noise_scale`. `sde.regime` /
  `TrainingScale.measured` derive the regime from a measured B_noise. The measurement itself (the two-micro-batch
  estimator) is still the GPU item.

### Formalization checklist changes

- Schedules: + `gradient_noise_scale_identity_holds` (minibatch SGD step on a quadratic: expectation, unique minimiser,
  minimum, steps / examples hyperbola with its limits) and `gradient_noise_scale_scaling_holds` (the denominator within a
  factor 2 of max(1, B_noise/B)). Proofs in `Proofs/SchedulesNoise.lean`. Axioms: propext, Classical.choice and
  Quot.sound only.
