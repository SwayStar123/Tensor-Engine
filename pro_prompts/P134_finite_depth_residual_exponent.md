# P134 — The residual depth exponent at finite depth: why α = 1 is too strong, and what the engine should derive

You are a research mathematician with read access to the Tensor Engine repository (the current directory). Do not run
tests, builds or training. Reading code, docs and result files is encouraged; small mental or pencil calculations are
fine. Write the complete answer in your reply. Label every claim **proved**, **heuristic** or **numerical (from the
cited measurements)**, with explicit hypotheses. For any target that is false, give the counterexample and the strongest
true replacement. Be ambitious and go beyond these targets where the mathematics leads.

## Setting

The engine derives, for each residual block's output projection (branch outputs, e.g. `wo`, `w2`), a depth factor
L^-α on init and lr (CompleteP's α = 1; Depth-μP uses α = ½). The engine's choice rests on its stated depth-coherence
policy: blocks' trained updates add coherently over depth. Read:
- `tensor_engine/assumptions.py`: the depth-coherence and stream assumptions (grep "depth coherence", "coherent").
- `docs/papers/completep.md`, `docs/papers/` Depth-μP entries; `CLAUDE.md` recipe step 4.
- Three pre-registered CPU experiments (Adam, 3 seeds, width 64, depth 4→32, branch factor scanned at the tuned base lr):
  - `research/branch_depth_exponent/REPORT.md` on branch `cl-branch-depth-exponent`:
    Block AttnRes branch exponent −0.74 ± 0.06 (engine predicted 0; CompleteP −1);
    pre-norm −0.66 ± 0.12 (val, flagged flat L=4 surface) / −0.95 ± 0.17 (test); planted-control −0.57.
  - `research/mhc_transfer/REPORT.md` on branch `cl-mhc-transfer`: mHC branch factor −0.09 ± 0.21 (engine/CompleteP
    predicted −1); engine base-lr drift +0.67 octave L 4→32, μP −0.45; drift-free exponent ≈ −0.4.
  - Measured during training: the coherent sum over blocks adds as L^-0.15…−0.32 per doubling (sub-coherent);
    sources become correlated (cosine ∝ L^+0.58 on AttnRes); mHC's Sinkhorn mixing sharpens with depth and its learned
    write gate shrinks with depth.
  (Use `git show <branch>:<path>` to read files on those branches.)

## Targets

1. **Theory of the effective exponent.** Derive what sets the maximal-update depth exponent of a residual block's
   output when the blocks' trained updates are only partially coherent across depth. Model the per-step change of the
   stream as a sum over L blocks of updates with a pairwise correlation structure that training induces (Adam; also
   SGD and Muon if the answer differs). Give the exponent as a function of that structure; state exactly when it is
   1 (fully coherent), ½ (incoherent), and what lies between. Is a finite-depth correction (e.g. α_eff(L) → 1 as
   L → ∞) or a genuinely different limit the right reading of the data?
2. **What the engine can derive.** Which graph-structural facts (normalisation placement, gates, mixing, readout) fix
   the coherence structure, and which are genuinely training-dependent? Give the rule the engine should ship: an
   exponent, or a family α ∈ [½, 1] plus the stated assumption that selects within it. Never fit to the measured
   numbers; use them only to check.
3. **The three architectures.** Apply your theory to pre-norm, Block AttnRes (each read is a softmax over earlier block
   outputs with zero-init queries) and mHC (Sinkhorn-mixed multi-stream residual with learned gates). Predict each
   one's exponent and compare with the measurements; explain any residual mismatch.
4. **Check.** Propose a decisive pre-registered experiment (sizes, seeds, statistic) that separates your prediction from
   α = 1 and α = ½.
