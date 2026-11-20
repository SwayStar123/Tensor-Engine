# P151 — The normaliser tail guard at the shipped ε: what the limit should read at the delta rule's degenerate positions

You are a research mathematician with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean, derivations or training. Tiny numpy sanity checks of a formula are fine.
- Write the complete answer in your reply.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line.
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`.

## Why this matters
The cross-architecture demo (todo R2, arm (d)) needs tok.weight's κ on GDN/KDA hybrids. Its first blocker is `norm._tail_guard` (`tensor_engine/primitives/norm.py:836`): at every delta layer it refuses the q and k gradients pulled back through the delta mixer's output RMSNorm, because `DeltaRule.vanishing_order` (`tensor_engine/primitives/delta_rule.py:445`) returns 1 for the whole tensor (position 0's order), which is at most the threshold 4 (8 under SGD), and q, k are not in `DeltaRule.radial_inputs`. tok.weight reaches q and k at every delta layer, so its κ is refused.

## Givens
- `P141-astra.txt` + `verify/P141.md` (positions 1–3: small-ball exponents ℓ = t+1, the mean and second-moment asymptotics in ε, the measured per-particle relative second moments 26 / 25 / 16 / 10 at positions 0–3 at ε = 1e-6, the infeasibility of cubature, the β-radial fix), and `deltakernel`, `delta2`, `row0`, `kappaexact` (+ their `verify/*.md`).
- The shipped mixer (`experiments/models/llama.py:80-97`): q, k = normalize(silu(short_conv(linear))), v = silu(short_conv(linear)), β = sigmoid, `bounded_decay`, erasing `torch_ops.delta_rule`, then `F.rms_norm(o, (head_dim,), eps=OUTPUT_NORM_EPS = 1e-6)` over a fixed head_dim = d_k = d_v (64 in the demos), then a sigmoid gate.
- The guard's rationale (`norm.py:836-870`, `NORMALISER_TAIL` and `DELTA_RULE_ROWS` in `tensor_engine/assumptions.py:1656-1675`): it models the normaliser with ε negligible, so the leading gradient's mean square is E‖x‖⁻² and its particle estimate's variance E‖x‖⁻⁴, finite iff the input's vanishing order exceeds 4.
- The particle program and its error model: `tensor_engine/tp/` (program.py, kappa.py, `KAPPA_PARTICLE_BIAS` in assumptions.py:673).

## Targets
1. **Is the ε-negligible model the right width limit here?** The statistic is over a fixed d = head_dim with a fixed ε, so in the width limit the normaliser stays x/√(mean x² + ε), smooth with bounded derivatives. Decide, with proof, what the limit's κ reads at positions 0–3: the ε-regularised gradient (finite at any order, but dominated near contact: P141's E Z_ε ∝ ε^-½ at position 0), or something else. Say whether the engine's existing ε conventions for fixed statistics (`_floor`, `_against`, `_degenerate`, `NORM_EPS_DOMINANCE` in norm.py / assumptions.py) already imply an answer, and whether the guard's refusal is then forced, over-conservative, or wrong.
2. **The sound replacement rule, fully general.** Not delta-specific: any primitive with per-position (or per-row) vanishing orders feeding any fixed-statistic normaliser with fixed ε. Specify:
   - per-position orders in `Primitive.vanishing_order` (DELTA_RULE_ROWS gives min(t+1, d_k, d_v)), so only rows of order ≤ threshold are treated specially;
   - for those rows, an admission criterion for the particle estimate at the shipped ε: a **certified, cheaply computable upper bound** on the per-particle relative second moment (and, if the error model needs it, a higher moment) of the pulled-back gradient Gram, from explicit small-ball constants P(r < u) ≤ C_ℓ u^ℓ derived from the declared init laws (not fitted), so that the particle count N gives a valid error bar;
   - the rule when the bound is too large at the available N (refuse, as now).
   Give the explicit C_ℓ for the shipped head at positions 0–3 (or a general recipe the engine can evaluate from the producers' rules, like `Orders`), and the resulting bound at ε = 1e-6, d = 64 against P141's measured 26 / 25 / 16 / 10.
3. **Position 0 and SGD.** At position 0, o₀ = β₀(q₀·k₀)v₀ is rank one, so q, k move only o₀'s scale; say exactly what the normalised output's gradient is there with ε > 0, and whether position 0 needs anything beyond target 2. Under SGD (threshold 8) positions 0–7 are below threshold: does the criterion still admit them?
4. **What it unblocks.** With the rule, which arm (d) groups' κ (tok.weight, wq/wk, b_proj, …) become computable on the GDN/KDA hybrids, which stated assumptions are added, removed or narrowed (NORMALISER_TAIL, DELTA_RULE_ROWS, a new one if needed), and what still blocks arm (d) (K/N = 6.14 `KAPPA_PARTICLE_BIAS`, now addressed by PR #354's analytic readout; the export memory).
5. **Lean.** The statements an engine-tied Lean proof would need (the small-ball bound ⇒ moment bound lemma, the ε-normaliser derivative bounds), naming existing `formal/TensorEngine/` declarations to reuse.
