# Todo

Prioritised. Each item lands as its own commit with tests and, where it changes what the engine
predicts, a `findings.md` entry. Items should *replace* special cases, not add to them.

## P1 — generalise the compiler

1. ~~Correlation-aware sums~~ (done: `rules.sum_gains`).
2. ~~Envelopes for multipliers and gradients~~ (done: joint extraction over coupled axis groups).
   Remaining: envelopes for init scales (sigma is still pinned to per-axis values).
3. ~~What sets the depth dilution K~~ (resolved: no dilution; own updates coherent, propagated
   changes dominate by a constant at practical depths). Follow-up belongs with item 10 (constants):
   predict the own/propagated crossover depth.

4. ~~Composable geometry~~ (done: nGPT stream, generalized Sphere, unit gauge, presets).
   Open: unit-scaling *constants* (Gaussian-integral activation gains, as muNit Scaling) are not
   derived yet, only exponents + unit matmul base scales; nGPT's s_qk / s_u / s_z scaling vectors
   beyond the engine's gains; SLERP vs LERP.

5a. ~~Zero-init embeddings~~: architecture-dependent (helps nanoGPT, dead start on the modern
    model). Under HyperP the embedding init does not matter.
5b. ~~Head angle drift~~: not reproduced on the modern transformer (2^-2.3 at both widths, ~0.005 nats).
5b'. **Duration-free lr-free training** (findings, `experiments/anytime.py`): DoG until the weights are
    confined, then `sde.anytime` (eta ~ t^-1/2) and polynomial averaging r ~ 8. Matches cosine tuned per
    T at 128 and 512, 500-8000 steps. Next: seeds; depth x4; 32k steps; derive or estimate r; move it
    into EngineOptimizer (anytime mode); other architectures / the ViT and LoRA validation targets.
5c. **Angle-space lr-free (HyperP + engine rules)**: sphere + schedule-free + `CurvatureFeedback`
    (c = 1/2) is within ~0.01 of tuned schedule-free, ~0.02-0.03 behind tuned cosine (0.016 at 128 with
    averaging power r = 1). Open, in order:
    - why averaging cannot replace annealing a fixed angular step: on the sphere cosine gains 0.04-0.06
      and schedule-free ~0.003 (findings). Ideas: a principled averaging weight; anneal by the
      measured Euclidean-equivalent norm growth (the orthogonal-step virtual radius is ~4x too strong).
    - depth: the curvature target is below the best angle early in deep-model training (measuring
      sooner does not help).
    - **Confinement schedule** (findings): lr-free via DoG + decay once the weights are confined; best
      lr-free so far (0.957 / 0.843 vs cosine 0.940 / 0.832), no horizon, no HVP. Open: its decay rate
      (c per tau_r does not transfer; the best rate is ~fixed per step). Try the horizon (decay over the
      remaining steps once confined) and the basin-drift velocity from three windows; then depth.

## P2 — connect to reality

5. **Probe-measured structural inputs.** The frontend measures P_eff (and its growth with width),
   position correlation beta, gradient noise scale from one forward/backward and annotates the
   IR. Inputs to the theory, like shapes, never fitted rules. Goal: predict HDiT's drift.
6. ~~Measure P_eff at widths 1024-2048~~ (done: saturates by 512-1024; finite-width correction only).
7. **Validate the final-norm epsilon finding**: large-width run where a constant eps freezes ln_f.
   Note: ln_f's gradient is ~0.044/n, so a typical eps (1e-8) only binds at n ~ 1e6: the exponent
   is right but practically harmless unless eps is large. Low priority.
8. **Validate the batch/token epsilon disagreement** with Complete(d)P (B and D grown together).

## P3 — larger refactors

- Alignment derived from weight history (Tensor Programs). Demoted: in end-to-end training nearly
  every change's history passes through W^T, so it would mostly re-derive today's defaults.
- Epsilon inside preconditioners (Shampoo/Adafactor): part of item 9. Adam's eps already tracks
  the stored gradient (sqrt(v)), including through envelopes.

9. ~~Compositional optimizer calculus~~ (done: `calculus.py`, reproduces Qiu et al. Table 1 + depth +
   blocking + grafting + stable-rank knob; torch execution in `torch_precond`). The hand-written
   classes are gone (SGD/ADAM/MUON are chains). Torch execution of any chain, also on the sphere, is done. SOAP's drift is explained: measured
   spread (0.75, 0.2) -> rules that transfer within 0.36 octave (findings). Remaining: predict the
   spread exponents from theory (gradient covariance spectrum), or measure them in the frontend
   (with P_eff, item 5).
10. **O(1) constants.** Measured (findings): per-group constants matter (~0.05 nats), differ by up
    to ~5x (embed vs hidden) and transfer across width. Equal-change theories overshoot. The
    greedy quadratic model is within ~1 octave but recovers only ~1/4 of the gain. Open: a theory
    that includes the long horizon, or estimate a few per-group scalars online (lr-free).
11. **Codegen**: emit a patched `nn.Module` + param groups directly.

## Open questions (not tasks yet)

- Merge/split under-updating in HDiT with independent level widths.
- CNN lr grid not bracketed.
