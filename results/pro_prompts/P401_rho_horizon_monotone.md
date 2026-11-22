# P401: carry the depth-coherence certificate from step one to the training horizon

You are a research mathematician with read access to the Tensor Engine repository (the current directory). Read
CLAUDE.md first; it is binding. Do not run tests, builds, Lean, lake or training; tiny numpy/sympy checks are fine. Edit
no file. Put your exact model name on the first line. Never kill a process you did not start. Label every claim
**proved**, **heuristic** or **numerical**. Aim for the complete end-goal theorem, and go beyond the targets where the
mathematics leads.

## Why it matters
The engine can call a residual depth factor *derived* (ρ cancels in the transfer ratio L₀/L₁) only past the crossover
L* = (1−ρ)/ρ. What is proved so far:
- **Step one:** for a pre-norm ReLU MLP at one sign or damped step, B=1, width first, ρ₁ has a uniform floor of about
  0.010, and an exact build-specific value by quadrature (P400; `results/pro_answers/P400-{astra,sol}.txt`).
- **The uniform route fails at T=2:** there is a proved two-step counterexample.

Real training runs for thousands of steps with Adam's memory and B ≫ 1. Numerically, ρ grows with T: the crossover is
about 8 blocks at T=1, 2 at T=5 and 1.5 at T=20, in the shipped-path test PR #383. A certificate at the horizon the user
actually tunes at is what's missing.

## Givens
- P400's answers and the referee report `results/pro_answers/verify/P400.md`, if present.
- The three ρ-dynamics rounds and their referee reports: branches `claude/sweet-hypatia-bju5ag`, `cl-referee-rho`,
  `cl-referee-rho2` and `cl-referee-rho3`. Read them with `git show origin/<branch>:<path>`.
- In particular: the two-step counterexample, the non-single-valued closed loop, and noise–drift orthogonality failing
  at T ≥ 2.

## Targets
1. **Monotonicity in the horizon.**
   - Find the weakest natural conditions, checkable from the graph, the optimizer and the declared loss/data law,
     under which ρ_T ≥ ρ₁, or ρ_T ≥ κ·ρ₁ with explicit κ, for all T up to a horizon.
   - Candidates: Adam with β₁ memory instead of memoryless sign; B ≥ 2 with a declared batch law; one-signed or
     non-sign-balancing loss derivatives; a smooth loss. Treat the SDE clock.
   - Explain exactly why the two-step counterexample is excluded, and give counterexamples to anything stronger.
2. **A horizon certificate the engine can compute.** Extend P400's build-specific quadrature into a recursion or
   bound that gives ρ_T, or a lower bound on it, at the declared horizon, from inputs the engine reads. State its cost.
3. **Large batch.** P400 left a floor for one-signed batches as a named gap. Close it, or show what replaces it.
4. **Attention and mixed stacks** under the shipped Q/K ε (n^-3/2). Is there a floor along bounded-makeup
   trajectories for the release models' mixed MLP + attention stacks, given the Q/K step?
5. **The rule.** Give the exact `Stated` text, the inputs, the refusal conditions, and how this combines with P400's
   module gate, which is the fallback when the certificate refuses.

Write the complete answer in your reply.
