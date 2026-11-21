# Follow-up: ρ past one step (for the swarm that wrote HARD_rho_dynamics-claude)

Your round-1 answer is on `claude/sweet-hypatia-bju5ag` (10d3cc7). A Fable referee is checking it in parallel; its
report will land at `results/pro_answers/verify/HARD_rho_dynamics.md` on branch `cl-referee-rho`. Fetch that branch
before you finalise, and fix anything it rejects. Rules as in round 1 (CLAUDE.md is binding; no builds or training on
the owner's PC).

## Targets, in order
1. **The horizon premise.** Prove, or refute with the strongest true replacement, the premise your exponent at T ≫ 1
   rests on: the pooled drift Gram floor plus the drift-share floor. Do it for the pre-norm ReLU MLP stack under the
   engine's Adam law, at a fixed T and under the SDE clock.
   - The referee's point stands: noise–drift orthogonality fails for T ≥ 2, because the normed read feeds every
     block's noise back into the gradient. Build the proof on what survives that.
   - Explain the 6 non-converged loops of 276, and the seed with two fixed points. Are they an instability of the
     training dynamics or of your solver? A genuine bifurcation would change the engine rule.
2. **ρ as a function of the tuned base constants.** The owner tunes the O(1) base constants on a small model. So the
   engine may report the depth factor as a function of those tuned constants without guessing anything.
   - Give that function, or a certified interval, from your T = 1 limit and (1).
   - Give what the engine reads at runtime: the graph, the declared data law, the tuned base constants, T, B.
   - Give the refusal conditions.
   This is how ρ stops being a user assertion.
3. **The engine's ρ = 0 end.** You showed it is the J ≈ 1, L ≪ 1/ρ regime of the coherent end. State the exact depth
   crossover L* past which the ρ = 0 rule mis-transfers, as a function of (2)'s inputs, so the engine can report it.
4. **Attention.** You found that attention-only stacks have no uniform floor. Determine what does hold: a
   non-uniform floor, a regime split by the Q/K step, or a proof that no depth-free statement exists. Cover the mixed
   MLP plus attention stacks the release models use.
5. **Lean bridge.** Connect your 27 Gram-algebra theorems to `formal/TensorEngine/Proofs/TrainedDeep/` (`Flow.lean`,
   `ThmHalf.lean`, PR #372's `PNInitHolder`), so they verify what `depth_coherence` computes.
   - Every statement must meet `docs/cloud_tasks.md`'s "Statement quality bar".
   - No `sorry` and no new axioms.
   - Put the files under `formal/` in your PR, with the build line and the `#print axioms` output.

Label every claim **proved**, **heuristic** or **numerical**. Give counterexamples and the strongest true
replacements. Write `results/pro_answers/HARD_rho_dynamics_2-claude.txt` on a pushed branch.
