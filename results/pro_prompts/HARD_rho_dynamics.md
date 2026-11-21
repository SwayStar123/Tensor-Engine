# Hard problem: derive depth write-coherence ρ from training dynamics

**Repo:** SwayStar123/Tensor-Engine (private), master 3e44c256d. Read CLAUDE.md first; it is binding. The engine is
theory-only: no fitted constants, every assumption explicit, and results resting on an approximation say so.

## The problem
The engine's depth rule for a residual block's multiplier and lr is the factor `[L(1 + (L-1)ρ_T)]^(-1/2)`.
- `ρ_T` is the **horizon write-coherence**: the Gram ratio of the L blocks' whole terminal writes (init included) at
  the training horizon T, read in the pre-final-norm stream.
- With D = Σ_l‖U_l(T)‖² and Q = ‖Σ_l U_l(T)‖², ρ_T = (Q/D − 1)/(L − 1).
- ρ = 1 recovers CompleteP (α = 1); ρ = 0 recovers Depth-μP (α = ½).

Today the user must assert ρ_T. Otherwise the engine reports the exponent as an interval.

**What is settled.**
- Structure alone cannot fix ρ.
  - The sharp graph-implied range is a Rayleigh quotient of the sum map over admissible write tuples (P301).
  - Same-marginal population pairs give ρ = 1 against ½ (P162).
- "Complete law and exact constants determine the population functional." So ρ is a property of the training
  dynamics plus the data law, not of the graph.

**Target.** For a delimited, honestly stated class, compute ρ_T, or its L → ∞ limit and the resulting depth exponent,
from the joint large-width, large-depth limit of training. Do it exactly, or with an error bound. The class:
- pre-norm residual networks: first an MLP stack, then attention blocks;
- trained by Adam, or by its sign/SignSGD limit;
- for a declared data law, from Gaussian init, at a fixed number of steps T or under an SDE clock.

Concretely:
1. **The limit object.** Set up the infinite-width limit (Tensor Programs / DMFT) of the residual stream and block
   writes under the engine's own parameterisation, then take depth to infinity jointly or iterated. Say which order of
   limits is right, and whether the answer depends on it.
2. **Compute ρ_T.** Give closed form, a deterministic recursion, or quadrature over the declared input law. Say
   whether it is depth-free (a "depth-free makeup"), and how it depends on T, the optimizer and the data law. Pin down
   the cases where it is exactly 0, exactly 1, or in between.
3. **The engine rule.** Give the exact inputs the engine would read, the derived exponent or interval, the refusal
   conditions, and the replacement text for the stated premises `RUN_DEPTH_COHERENCE` and `DEPTH_FREE_MAKEUP`. Where
   the true answer is "not determined without X", give the minimal X.
4. **Validation spec.** Say which small CPU experiment would confirm it: three seeds, a calibrated null, and a
   negative control.
5. **Lean, stretch goal.** Statements that formalise against `formal/TensorEngine/Proofs/TrainedDeep/` and
   `Proofs/DepthRay/`. The α = ½ HDEPTH theorem there is already proved, given InitHolder and HORTH.

Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For anything false, give a
counterexample and the strongest true replacement. Aim for the complete end-goal theorem, not the next increment.

## Read first
- `results/pro_answers/P301-{astra,sol}.txt`: the structural range, unrefereed.
- `results/pro_answers/verify/P162.md`, with `P162-{astra,sol}.txt`: the counterexamples and same-law pairs.
- `tensor_engine/depth_law.py` (branch `origin/cl-train-v42`) and `tensor_engine/rules.py:273-295`: the consumer.
- `docs/research/complete_d_p.md` and `docs/findings.md`, the depth entries.
- `formal/TensorEngine/Proofs/TrainedDeep/ThmHalf.lean` and `Flow.lean`, plus PR #372: the HDEPTH theorem and its
  hypotheses.

## Why it matters
This is the last guess left in depth transfer. With ρ derived, the engine sets every residual block's depth factor
itself, for dense Llama, the GDN/KDA hybrids, DeepSeek-V4.1 and Kimi K3. Without it, users must assert ρ or accept an
interval.

## Rules
- Do not run tests, builds or training on the owner's PC. Tiny numpy/sympy checks are fine.
- Write the full answer to `results/pro_answers/HARD_rho_dynamics-<model>.txt` on a branch you push, or paste it back.
- Never kill a process you did not start.
