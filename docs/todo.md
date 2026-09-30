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

5a. **Zero-init input embeddings by default** for pre-norm streams (measured: removes the
    embedding-init constant, worth ~0.05-0.1 nats). A normalised (nGPT) stream normalises the
    embedding at once (Norm(0) undefined): test a tiny init or the gauge argument there.
5b. ~~Head angle drift~~: not reproduced on the modern transformer (2^-2.3 at both widths, ~0.005 nats).
5c. **Zero-init embeddings in the presets** on the modern model (traced-GPT result: removes a constant,
    ~0.05-0.1 nats). Then per-group constants for HyperP on the modern model.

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

9. **Compositional optimizer calculus**: precondition (diag / Kronecker / orthogonalise) ->
   momentum -> normalise / retract; each transform has a derived gain. Lion, SOAP, Shampoo,
   Adam+Muon hybrids for free. Momentum over steps is item 1 on the steps axis.
10. **O(1) constants.** Measured (findings): per-group constants matter (~0.05 nats), differ by up
    to ~5x (embed vs hidden) and transfer across width. Equal-change theories overshoot. The
    greedy quadratic model is within ~1 octave but recovers only ~1/4 of the gain. Open: a theory
    that includes the long horizon, or estimate a few per-group scalars online (lr-free).
11. **Codegen**: emit a patched `nn.Module` + param groups directly.

## Open questions (not tasks yet)

- Merge/split under-updating in HDiT with independent level widths.
- CNN lr grid not bracketed.
