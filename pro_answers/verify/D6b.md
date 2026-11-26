# P151 referee (Claude Opus, native subagent, 2026-11-27), verdicts in brief

## Results
- **Shallow-base transfer is correct.**
  - Exact relative error: m_L*/m_{L0}* − 1.
  - Sol's boxed bound: C(1/L+1/L0)/(1−C/L0).
  - The Γ expansion with its exact remainder E is correct.
  - Non-identifiability of Γ from one base depth is correct as abstract constructions (sol varies the makeup term, astra the risk term).
  - The Newton bound K|R′|²/(2λ³) is correct, but it is a user-side diagnostic (R″, λ and K are unobservable).
  - Gaps: R2's constants are asymptotic only at L0=2–8, and H* at the optimum excludes ρ extrapolation.
- **Drift is correct.**
  - ρ_L = (p_L L^{2α−1} − 1)/(L−1).
  - The plateau-plus-lag-one model gives ρ = p + 2b/L, PSD when 1−p ≥ 2|b|.
  - Numbers: p=0.038857, 2b=0.132571. Predictions ρ64/ρ128: plateau 0.04093/0.03989; g=0.22 gives 0.03692/0.03170; α=½ gives 0.02116/0.01050.
  - The fit is two parameters on two points, so it predicts and tests nothing yet. Running L=64 and 128 discriminates the three.
- **The engine certificate is correct.** The Adam reduction needs ε/L outside the root, or ε/L² inside the root as √(v̂/L²+ε′). It applies only to blocks acting through Σaθ (not serial untied stacks), and global-norm clipping breaks it.
- **The real untied transformer verdict is fair.**
  - The missing estimate is the uniform through-training hypergradient R_L′ (C¹ needed only for R).
  - Astra's conditional α=1 proof by one-layer swaps holds logically. Its condition 3 (bounded second variations uniform in width) is the whole difficulty; Adam's x/(|x|+ε) kink breaks it pointwise.
  - Sol's bias-only counterexample needs unscaled ε, so it is not a threat to the engine's scaled ε.

## Next theory step
Prove condition 3 for untied pre-norm MLP blocks at α=1: a one-layer replacement bound on the trained Adam hypergradient, uniform in width, with the near-zero-gradient region averaged at correctly scaled ε̄>0. Then do the same for attention.
