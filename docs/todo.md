# Todo

Prioritised. Each item lands as its own commit with tests and, where it changes what the engine
predicts, a `findings.md` entry. Items should *replace* special cases, not add to them.

## P1 — generalise the compiler

1. ~~Correlation-aware sums~~ (done: `rules.sum_gains`; depth coherence diluted by positions).
2. ~~Envelopes for multipliers and gradients~~ (done: joint extraction over coupled axis groups).
   Remaining: envelopes for init scales (sigma is still pinned to per-axis values).
   **Validate the alpha prediction**: an alpha / lr transfer sweep crossing L ~ P_eff (vary
   positions per batch at fixed depth, e.g. 8 vs 256 tokens).
3. **Alignment derived from weight history** (Tensor Programs): a change is aligned with W iff W
   appears in its history (e.g. via backprop through W^T). Replaces `update_alignment`,
   `delta_propagation`, `activation_alignment` knobs where possible; settles the GQA K/V case.
4. **Epsilon derived from what it is added to** (sqrt(v) of the stored gradient), for every
   optimizer, instead of per-optimizer placement.

## P2 — connect to reality

5. **Probe-measured structural inputs.** The frontend measures P_eff (and its growth with width),
   position correlation beta, gradient noise scale from one forward/backward and annotates the
   IR. Inputs to the theory, like shapes, never fitted rules. Goal: predict HDiT's drift.
6. **Measure P_eff at widths 1024-2048** in HDiT: does it saturate (muP asymptotically right) or not?
7. **Validate the final-norm epsilon finding**: large-width run where a constant eps freezes ln_f.
8. **Validate the batch/token epsilon disagreement** with Complete(d)P (B and D grown together).

## P3 — larger refactors

9. **Compositional optimizer calculus**: precondition (diag / Kronecker / orthogonalise) ->
   momentum -> normalise / retract; each transform has a derived gain. Lion, SOAP, Shampoo,
   Adam+Muon hybrids for free. Momentum over steps is item 1 on the steps axis.
10. **O(1) constants alongside exponents** where the theory gives them (sqrt(2/pi), crossovers),
    marked unknown otherwise. Needed for LR-free: predict per-layer base LRs up to one scalar.
11. **Codegen**: emit a patched `nn.Module` + param groups directly.

## Open questions (not tasks yet)

- Merge/split under-updating in HDiT with independent level widths.
- CNN lr grid not bracketed.
