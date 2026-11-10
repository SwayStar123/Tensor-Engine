I need a structural lower bound on the trained RMS of a router's input when the router reads a normalisation output with a trained gain. A scaling engine's two-scale selection statement (never-selected experts tie at a coarse score and are separated by the fresh readout (U_e − U_f)·h/√d) assumes this RMS stays positive; an earlier answer gave a counterexample in which it collapses. It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If the target is false, give the counterexample and the strongest true replacement.

## Setting
h = γ ⊙ RMSNorm(z) with a trained gain γ ∈ ℝ^d (init 1), z the stream, router scores s = W_r h/√d, W_r rows at init N(0, 1) (fixed expert count N), top-k selection. K fixed steps of SGD or Adam at the maximal-update rates on γ, W_r and the upstream parameters, with or without decoupled weight decay.

## Take as given (proved; quote, do not re-derive)
- Never-selected router rows stay exactly at init (zero score gradient off the selection; no weight decay or cross-row update), and selection is the lexicographic top-k of (coarse trained score, fresh readout) under: F1; joint convergence of the fresh fields; positive trained RMS of h; strict coarse cutoffs where a trained row ties.
- The trained RMS of the router input can collapse (counterexample: an upstream map driven to zero).
- Adam: for every ε ≥ 0 the supremum over gradient sequences of one coordinate's bias-corrected step |m_t/(√v_t + ε)| is a constant S_t(β1, β2) independent of ε, finite and uniform in t for stable clocks (reconciled P45).

## Target
1. A lower bound on ‖h‖/√d after K steps in terms of the gain's update and the optimizer (SGD vs Adam's per-coordinate step bound), with the counterexample's mechanism excluded by a checkable structural condition (e.g. the normalisation sits directly before the router, the gain's lr exponent).
2. Whether decoupled weight decay on γ can drive it to 0 within K steps at the maximal-update rates.
