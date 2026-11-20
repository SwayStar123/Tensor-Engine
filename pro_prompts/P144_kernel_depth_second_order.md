# P144 — Second-order constant and PSD preservation for kernel certificates through depth

You are a research mathematician with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean or training. Tiny numpy sanity checks of a formula are fine.
- Write the complete answer in your reply.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces.
- The givens are refereed; take them as given. Answers are under `results/pro_answers/` and referee reports under `results/pro_answers/verify/`.

## Givens
- `lipschitz-fable.txt` + `verify/lipschitz.md`:
  - Theorem A, the five-term derivative;
  - Theorem P, a depth recursion that is rigorous to first order only.
- Still missing:
  - the operator norm of the second derivative, H (the referee measured 0.9–1.9 at T = 5);
  - PSD preservation of the computed kernels.
- At demo init the branches are Y/9, and SwiGLU's κ(1) = 0.0111.

## Targets
1. Bound the operator norm of the second derivative of a pre-norm attention block's kernel map (softmax, QK-norm, RoPE) explicitly, and close Theorem P beyond first order.
2. A PSD-preserving certified kernel recursion (a projection, or a Gram-form estimator), so the estimate stays a Gram matrix through depth.
3. The resulting end-to-end certificate for the demos' dense stack (4–8 layers, T = 32, d = 64, 4 heads, finite heads included), and its cost.
