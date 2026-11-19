# P134b — Is the trained cross-block coherence ρ determined by init, graph and optimizer?

You are a research mathematician with read access to the Tensor Engine repository (current directory). Do not run
tests, builds or training; tiny numpy sanity checks of a formula are fine. Write the complete answer in your reply.
Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the
counterexample and the strongest true replacement. Go beyond the targets where the mathematics leads.

## Established (refereed; take as given — `results/pro_answers/verify/p134.md`, answers `p134-fable.txt`,
`p134-astra.txt` in `results/pro_answers/`)

- For the maximal-update branch factor of L residual writes: α + γ = β (Adam / sign / Muon), 2α + γ = 2β − 1 (SGD,
  extra hypothesis), with β = ½ d log S / d log L and S(L) the Gram sum of the transported per-block update directions.
- If the mean pairwise correlation of those directions is ρ, S = L(1 + (L−1)ρ) and
  β_eff(L) = ½ + ½·Lρ/(1 + (L−1)ρ): α_eff = 1 iff ρ is bounded below, ½ iff ρ = O(1/L); crossover at L* ≈ 1/ρ.
- In a Gaussian-feature model under sign updates, ρ = nq/(1 + (n−1)q) ≈ 1/(1 + π·r_eff/(2n)) for noise-like gradients
  (n width, r_eff the data's effective rank); re-simulated 0.4827 vs 0.4826 at n = 32.
- Measured ρ ≈ 0.07–0.14 on width-64 LMs at depth 4–32 (pre-norm, Block AttnRes, mHC); predictions within 1–2 SE for
  pre-norm and AttnRes; mHC 0.3–0.5 below, unexplained.
- Zero-query Block AttnRes is exactly pre-norm at init (function and shared-parameter gradients).
- One answer argued that initialisation cannot decide whether ρ stays bounded below during training; the other derived
  ρ from width, data rank and optimizer in a model. This disagreement is the target.

## Targets

1. **Determinability.** Is ρ — or at least its regime (bounded below vs O(1/L)) — a function of (init law, graph,
   optimizer descriptor, and one stated data statistic such as an effective rank r_eff) for the first T steps of
   training, in the width-then-depth or joint limit? Prove it, or construct two training setups with identical init
   statistics, graph, optimizer and r_eff whose ρ differ in regime.
2. **The minimal checkable premise.** If ρ is not determined, give the weakest premise a user could check or assert
   that fixes the regime (e.g. width/rank ratio, a gradient-alignment statistic at init, the optimizer's
   sign-saturation), and the depth rule it implies.
3. **Through training.** Does ρ drift with training phase (early vs late), and in which direction for Adam, SGD,
   Muon? Does a schedule change it?
4. **The three architectures.** Apply to pre-norm, Block AttnRes (now known equivalent to pre-norm at init) and mHC
   (Sinkhorn-mixed streams, learned gates that shrink with depth, mixing that sharpens with depth); explain mHC's
   0.3–0.5 gap if you can.
5. **Decisive experiment.** Sizes, seeds, statistic, separating "ρ determined by width/rank" from "ρ training-dependent".
