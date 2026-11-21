# P302 — MoE regime map for Muon and Moonlight

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 3e44c256d). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters

The current MoE Muon golden prints a starred router lr `G^(1/2) n^(-1/2)` under the selected-row upper reading (`tests/golden/derivation/moe.txt:484-497`, `tensor_engine/primitives/linear.py:57-61`). Master admits a flat router with carried row selection and still refuses unsupported uses (`tensor_engine/primitives/route.py:148-158,225-251`). The starred V4.1 and K3 router rows are archived at `results/pro_answers/P156-engine-9ca8e43e5.txt:122,162` and `results/pro_answers/P157-kimi_k3-engine.txt:148`. Llama dense and GDN/KDA provide controls (`results/pro_answers/P157-{llama,gdn,kda}-engine.txt`).
Target: **Derive a joint width–expert-count–granularity regime map for fresh-token router lr under the refereed RouterSources law and for router and expert ε under Muon-type and Adam updates, with explicit crossovers and engine rules.**

Out of scope: round 9, especially P260 mark coherence/WEIGHTS, P261 upstream training SELECTED_RMS, P267 init/lr envelope and P269 aux-free batch/duration. The round-9 answers are unrefereed. Do not read `results/pro_answers/P26*/P27*` answers or redo those scopes. P300, P307/P308 and PR #379 are also excluded.

## Givens (refereed; take as given)

Do not re-derive these results. Paths are relative to `results/pro_answers/` unless specified.

- `verify/P163.md` and `P163-{astra,sol}.txt`: astra (1), (2), (7), (13) give the signed cotangents, polar certificate and NS response. Same-structure V = 16/256/4096 gives batch E secants 0.15/0.33/0.30. Fresh iid A² = 0.99–1.10.
- `verify/P169.md` and `P169-{astra,sol}.txt`: astra (5)–(8) floor plus source action, two-sided polar bounds, NS integrand and coverage conditions, and (9)–(10) Frobenius moments under the declared block law. Use item 3's per-route `RouterSources` proposal (coherent share, coherent marks, count and axis powers, fresh tag), with N ≤ n and population sources for fresh tokens. With k = 2G and fixed V_eff, item 3c has plain-Muon lr 1 / (nE)^(-1/2) / G^(1/2)n^(-1/2) (floor/source/cap). Shape matching adds n^(-1/2) on that side of the aspect boundary. Block fixture fresh A² = 8.36 ± 0.05 in [7.86, 8.55]. Replica V = 4096 fresh/batch polar E secants 0.115/0.302, NS5 0.138/0.318.
- `verify/P164.md` claims 1, 5, 7–10, item 1 and `P164-{astra,sol}.txt`: use mean p times hit mean, tensor RMS √p, p = k/N = 2/E. Per-hit G exponents for router, gate/up, down are −1−2u₀, −½−u₀, −1−2u₀ for the declared gauge. Probes at u₀ = 0 and ½ give (−0.86, −0.49/−0.50, −0.99) and (−1.93, −1.08/−1.06, −2.09).
- `verify/routed_eps_adjudication.md` and `results/blind/P180_moe_eps_second_referee.md`: for iid hits and stated moments, S_t² = [pa/M + (1−1/M)p²c][1−w_t+w_t/q], with q = 1−(1−p)^M, w_t = (1−β₂)/(1−β₂^t), hit second moment a and coherent cross moment c. Use the r = (M−1)pc/a, Mp = 1 and Mp ≈ w_t boundaries. Demo Mp ≥ 32,768. Dense slopes −1/−½. In the tail, pooled −½ and hit E^0. P180's isolated-hit ratio is 0.224 at β₂ = 0.95.
- Saved probes are under `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/` in `P163/`, `P164/`, `P169/` and `routed_eps/`.

Code: `experiments/models/deepseek.py:98-133` and `experiments/models/kimi.py:144-170` (count, fan, score maps). `tensor_engine/geometry.py:46-55` and `tensor_engine/update_norms.py:79-88` (shape matching and grouped blocks). `tensor_engine/calculus.py:1436-1476,2238-2251,2336` and `tensor_engine/newton_schulz.py:75-101` (damping loci). `tensor_engine/solve.py:6787-6803` and `tensor_engine/primitives/route.py:771,827` (use reduction, coverage, carried selection).

## Targets

1. **Joint lr law.** Put n, E, G and V_eff on declared rays, with N = EG, k = k₀G and expert inner fan proportional to n/G on admissible integer builds. Compose the two-sided fresh action with the plain or shape-scaled transform through coverage, floor/source, source/cap, aspect and NS boundaries. Give order exponents, secants and explicit bounds. Recover the P169 fixture and flag unsupported rays, including the open N > n floor.
2. **Joint ε law.** For router and each gate/up/down expert block, map the declared per-hit RMS and coherent moments, history taps, fans, and γ/shape recipe to the filtered Frobenius scale read by NS and the hit-conditioned entry scale read by Adam. Treat the entire router matrix and each expert matrix in their executed normalization domains. Include diagonal/coherent, coverage and damping crossovers and the exact-polar inert-ε case. Show where p is already in the moments and where P164's use-mean correction enters an engine reading. If amplitude, conditioning or nondegeneracy prevents a two-sided ε law, give a counterexample and the sharp safe or refused reading.
3. **Engine rule.** Specify what `derive_for` reads and returns per route use and group, with `Stated` entries and refusal conditions. Predict MoE Adam identity/noise rows 294–297 and 308–311 and Muon rows 494–497 and 522–525. Cover the archived V4.1 and K3 rows and dense/hybrid controls. The V4.1-Flash counts are n = 5120, N = 384, k = 6 (`docs/research/frontier_deepseek_v41_flash.md:32,202`). Leave release laws undeclared unless supplied.
4. **Executed-path test design.** Specify a joint ray through shipped route/grouped operations and `EngineOptimizer`, using `derive_for` predictions for fresh action, block NS norm and Adam hit divisor. Include a changed-G arm at fixed E, a crossed occupancy boundary, and a must-fire control (swap source declarations or scramble hit structure). Give cloud acceptance thresholds.
5. **Lean.** State the finite joint-ray consequence of the conditional action bounds and the norm/EMA identities. Reuse `pair_spectral` and `sum_sq_transpose_mulVec_le` (`formal/TensorEngine/Proofs/Calculus/Semi.lean:98,41`), `newton_schulz_band_identity_holds` (`formal/TensorEngine/Proofs/Updates.lean:305`), `routed_effective_positions_identity_holds` (`formal/TensorEngine/Proofs/Routing.lean:664`) and `adamEma_eq_sum`/`sum_emaWeights` (`formal/TensorEngine/OpsReal/Updates.lean:63,100`).

If the mathematics leads beyond these targets — a more general theorem, a sharper constant, a different engine reading — go there and say what it changes.
