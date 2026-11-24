# Hard problem: a certified kappa for cross-architecture transfer (demo arm (d)), the width-limit remainder

**Repo:** SwayStar123/Tensor-Engine (private). CLAUDE.md is binding: theory only, nothing fitted, constants from closed
forms or quadrature over the declared law, every assumption explicit. Read with `git show <ref>:<path>`. No builds or
training on the owner's PC; CPU numerics on your own machines are fine.

## Why it matters
Arm (d) of the release demo transfers tuned base constants from dense Llama to the GDN/KDA hybrids by Theorem S
(`docs/research/cross_arch_conversion.md`). That needs the model kappa per matched parameter group: a ratio of step-zero
means B_g A_h / (A_g B_h). The engine estimates kappa with its Tensor Programs limit calculator (`tensor_engine/tp/`:
kappa.py, program.py, gaussian.py, tape.py), at virtual widths V/2, V, 2V (V = 64), extrapolated with weights
(1/3, -2, 8/3).
For the release the owner chose to report kappa as an ESTIMATE with Monte Carlo error bars (PR #435). This problem is
what it takes to turn that estimate into a guarantee.

## Givens (refereed; don't re-derive)
- **P410** (`results/pro_answers/P410-{astra,sol}.txt`) and its executed referee (`verify/P410.md` on `cl-ref-p410`):
  - the registered operating point saturates the conditioning basis;
  - a sharper Fieller interval is finite from 132 replicas (the current one from 284); 12 are impossible, and at least
    55 are forced by a rare-spike law;
  - the QR reduction of the conditioning eigensystem is exact;
  - the cubic counterexample breaks the current particle remainder premise.
- **P411** (`results/pro_answers/P411-{astra,sol}.txt` on `pro-answers`):
  - **Sharp non-identification:** for any s > 0 there is a smooth Gaussian particle program with the same three
    observed ratios and limit s, so three widths can't certify the limit under the stated premise, even with exact
    means.
  - **Sufficient replacement:** a derived bound |r_X(w)| <= M_X / w^3 per mean (residual <= 5 M_X / V^3), or a signed
    third-divided-difference bound F_X''' on the extrapolation.
  - **Sol's route:** a conditional Taylor expansion for empirical-moment blocks, with an explicit n^-3 error bound in
    terms of L_4..L_6 (derivative sups of the continuation) and conditional moments m_2..m_6.
  - **Astra's observation:** for `out.weight` and the final `norm.weight` alone, the step is affine or quadratic, so
    step differencing is exact for two of the three matched roles.
  - Heads must grow with width.
  - At V = 64, P = 32, only B = 1 clears the gate regression by count.
- **Engine state:** PR #437 cut GDN replica time about 10x exactly. PR #440 narrows the q/k clamp refusal under a stated
  premise and is being fixed. A lead is clearing the next refusal (the smoothness reach of GDN's output norms).

## Targets (hardest and most valuable first)
1. **Derive M_X, or F_X''' bounds, for the actual matched groups on the release pairs** (dense Llama -> GDN and KDA at
   the B = 1 probe). Carry sol's conditional Taylor route through the real program:
   - every Gaussian conditioning, nonlinearity (SiLU, RMSNorm with eps, softmax, the GDN/KDA delta rule and gates,
     short conv) and the step map;
   - computable bounds on each L_j and m_j from the declared init law and the program's structure;
   - numbers at the demo shape.
   If the bound is too loose to certify a quarter-octave interval, say by how much, and which single op dominates.
2. **The strongest certifiable statement** if (1) is out of reach: for example a two-sided bound on the extrapolation
   bias in terms of observable width differences plus ONE derived smoothness constant, or a certificate for the two
   affine/quadratic roles only, reported per group.
3. **The cheapest certifiable design** given (1) or (2): operating point, R, which groups are certifiable, and cost on
   the sped-up code (re-measure from #437's numbers).
4. **The engine change:** the exact Stated replacement for the particle-bias premise, the inputs it reads, its refusal
   conditions, and a test with a negative control: the cubic counterexample must fail it.
Label every claim **proved**, **heuristic** or **numerical**. Give counterexamples and the strongest true replacements.
Do this problem by breaking it into smaller parts, with a fable or opus agent on each piece. Manage a swarm: judge by
difficulty, upgrade the model when a piece fails, and use opus or even sonnet where it's straightforward. Do the best
possible version of the solution, not the minimum that meets the bar. Write
`results/pro_answers/HARD_kappa_certificate-claude.txt` on a pushed branch.
