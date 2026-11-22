# P400: a usable floor on depth write-coherence ρ, so the engine can certify the crossover

You are a research mathematician with read access to the Tensor Engine repository (the current directory). Read
CLAUDE.md first; it is binding. Do not run tests, builds, Lean, lake or training; tiny numpy/sympy checks are fine. Edit
no file. Put your exact model name on the first line. Never kill a process you did not start. Label every claim
**proved**, **heuristic** or **numerical**. Aim for the complete end-goal theorem, and go beyond the targets where the
mathematics leads.

## Why it matters
The engine's residual depth factor is [L(1+(L−1)ρ)]^-½. Past the crossover L* = (1−ρ)/ρ, the transfer ratio between
two depths is L₀/L₁ and ρ cancels, so the depth factor could be reported as **derived** instead of asserted. To use
that, the engine needs a certified lower bound ρ ≥ ρ_min that is actually usable.

Theorem A (one exact or damped sign step, B=1, pre-norm ReLU MLP, width first) proves ρ₁ ≥ c₁ > 0, but its explicit
constant is c₁ = 4.7×10⁻⁴. That is 2.7–4 orders loose against the true minimum of about 0.064, so it certifies
"past the crossover" only beyond about 2000 blocks.

## Givens (refereed; take as given)
- Round-1 to round-3 answers: `results/pro_answers/HARD_rho_dynamics{,_2,_3}-claude.txt`, on branch
  `claude/sweet-hypatia-bju5ag`. Read them with `git show origin/claude/sweet-hypatia-bju5ag:<path>`.
- Their referee reports: `results/pro_answers/verify/HARD_rho_dynamics{,_2,_3}.md` on branches `cl-referee-rho`,
  `cl-referee-rho2` and `cl-referee-rho3`.
- Theorem A's proof, its recursion (LIMIT.md, Lemmas 1–3) and the constants are there.
- The engine consumer is `tensor_engine/depth_law.py` on `origin/cl-train-v43`.

## Targets
1. **A tight floor at T=1, B=1.**
   - Prove ρ₁ ≥ ρ_min with ρ_min within a small factor of the true minimum (about 0.064), uniformly in L and in the
     branch factor c. Use the explicit recursion: monotonicity in c, Price's theorem, the exact κ_l, r_ll' structure.
   - If uniformity in c makes it impossible, give the sharp floor as a function of the quantities the engine knows
     at the base build, in closed form or by quadrature over the declared law.
2. **Past one step.**
   - Extend the floor to T ≥ 2, or to the SDE clock, under premises the engine can state and check.
   - Or prove that no depth-uniform floor exists past T=1, with a counterexample.
   - Use the referee's findings: noise–drift orthogonality fails at T ≥ 2, and closed-loop ρ is not single-valued.
3. **The certified crossover and the rule.**
   - From the floor, give L*_cert. Say exactly when base and target depths both past L*_cert make the transfer ratio
     L₀/L₁ exact to a stated tolerance.
   - Include ρ's measured depth drift (slope about +0.10 at T=5), its effect on the exponent (g/2), and a stated
     bound on it.
   - Give the exact `Stated` text, the inputs the engine reads, and the refusal conditions.
4. **A check on the user's module.** A validation gate, not an input to any coefficient: a measurable statistic on the
   user's base model that certifies ρ ≥ threshold at the base depth. Calibrate it against its null, and show the
   detector can fire.
5. **Attention and mixed stacks.**
   - What floor holds for the mixed MLP + attention stacks the release models use, under the shipped Q/K ε?
   - Attention-only stacks are known to have no uniform floor. Is there one along bounded-makeup trajectories?
6. **Lean, stretch:** state the tight floor so it verifies `depth_factors` at the engine's INDEPENDENT/ALIGNED ends.

Write the complete answer in your reply.
