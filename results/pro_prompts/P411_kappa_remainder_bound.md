# P411: the width-limit remainder bound that certifies kappa, and whether heads count as width for gates

You are a research mathematician with read access to the Tensor Engine repository (the current directory, at PR #430's
head). Read CLAUDE.md first; it is binding. Do not run tests, builds, Lean or training; tiny numpy/sympy checks are fine.
Edit no file. Put your exact model name on the first line. Never kill a process you did not start. Label every claim
**proved**, **heuristic** or **numerical**. Aim for the complete end-goal result, and go beyond the targets where the
mathematics leads.

## Givens (refereed, see results/pro_answers/verify/P410.md on branch cl-ref-p410)
- kappa (demo arm (d), cross-architecture transfer by Theorem S in docs/research/cross_arch_conversion.md) is a ratio
  B_g A_h / (A_g B_h) of step-zero means, each estimated at virtual widths V/2, V, 2V (V = 64) and extrapolated with
  weights (1/3, -2, 8/3). See tensor_engine/tp/kappa.py (_particle, the three-point calculation) and
  tensor_engine/assumptions.py, the particle-bias premise near :695.
- The current particle remainder premise does not certify the extrapolation: a cubic counterexample on the shipped
  _particle gives a bias bound of 3e-12 against a true gap of 0.2 with the premise met as worded. A sufficient
  replacement is a derived bound |r_X(w)| <= M_X / w^3 per mean X in {A_g, B_g, A_h, B_h} (residual <= 5 M_X / V^3),
  but the M_X are not derived for the release networks.
- Rank saturation: GDN/KDA per-head gates a_proj and b_proj have 4v particles, so batches above about 127 step tokens
  are refused at V = 64. That holds if heads count as width-growing for the gates.

## Targets
1. **Derive M_X**, or an equivalent bound directly on the extrapolation contrast, for the four means on the release
   pairs (dense Llama -> GDN/KDA hybrids at the demo shape). Use the Tensor Programs expansion in 1/width (finite-width
   corrections of NETSOR programs: the Gaussian conditioning, nonlinearity smoothness, the step map). State checkable
   premises. Give closed forms or computable bounds and their numerical values at the demo shape. If no useful bound
   exists, prove why, and give the strongest certifiable statement instead (e.g. a two-sided bound on the
   extrapolation bias in terms of observable differences between the three widths).
2. **Heads as width for the gates:** in the engine's scaling model, should GDN/KDA's per-head gate projections
   (a_proj, b_proj: one output per head) grow with width? Analyse both modelling choices: the limit each defines, the
   coefficients each gives, consistency with how the engine treats heads elsewhere (heads axis, GQA), and which matches
   how these models are actually scaled. If treating heads as a separate axis is right, what does that do to arm (d)'s
   rank saturation?
3. **The cheapest certifiable design** given 1 and 2: the operating point, R, the remainder certificate and the cost.
Write the complete answer in your reply.
