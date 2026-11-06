I need the scaling of a maximal-update training step through a discontinuous selection: top-k routing, as in mixture-of-experts layers. It decides how router learning rates must scale with width, and whether hyperparameters transfer, when selections can flip. It will be formalised in Lean 4 + Mathlib.

Give the complete end-goal result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, and use named lemmas with explicit hypotheses and constants. If the target is false, give the counterexample and the strongest true replacement.

## Setting
Tokens t = 1..T, with T fixed or growing. Each token has a hidden vector h_t ∈ ℝ^d (d the width, → ∞) with Θ(1) RMS. E experts, k selected, E and k fixed.
- Router scores: s_t = d^{−1/2} W h_t ∈ ℝ^E, or with a 1/d multiplier (state which parametrisation you use, and treat both).
- Selection: the top-k set S_t = top_k(s_t). Weights g_t = normalise(softmax(s_t) restricted to S_t).
- Output: y_t = Σ_{e∈S_t} g_{t,e} F_e(h_t), each expert F_e a wide block with Θ(1) output.

One step of SGD or Adam moves the router W, the experts and the input. In a maximal-update parametrisation the scores' change Δs_t is Θ(1) per token; with a 1/d router multiplier, Δs_t can be Θ(1) while s_t at init is o(1).

## Take as given
- As d → ∞, the token's score vector (s_t, Δs_t) has a limit law with a density, and the experts' outputs converge, conditionally on the scores. A separate result proves this for continuous dependence on finitely many non-averaged readouts. Assume it, and state the exact form you need.
- Without flips (a fixed selection), the routed update's scaling is the smooth rule: the change of the weights g plus the experts' changes.

## Target
1. **The flip term.** Split Δy_t into the smooth part (fixed S_t) and the flip part (tokens whose S_t changes).
   - Give the fraction of flipped tokens as a function of the law of the score gaps (the gap between the k-th and (k+1)-th scores) and of |Δs_t|.
   - Give the size of a flip's contribution, which jumps by the difference of two experts' outputs times a weight.
   - Give the flip part's RMS over tokens. When is it of the same order as the smooth part, and when negligible?
2. **Exponents.** For each parametrisation of the router (init scale, multiplier, lr exponent), find:
   - whether the scores at init are Θ(1) or vanish;
   - the order of the flip fraction;
   - the order of the flip contribution to the output change, relative to the maximal-update target.
   Which parametrisation gives a nondegenerate width limit of the routed layer after t steps, with flips, and which makes flips dominate or vanish?
3. **Transfer consequence.** Does the trained loss after t steps converge, as d → ∞, to a limit continuous in the router's lr? Identify the margin or density condition on the score gaps that this requires, and show it holds at init for Gaussian scores. Say whether it can fail after training, for example by gaps collapsing as the router saturates.
4. **Generality.** State the result for any selection map that is piecewise constant with a boundary of measure zero (argmax, sort or ranking, hard thresholds, top-p), isolating what depends on the boundary's geometry.

Beyond these: expert load balancing (the fraction routed to each expert) and its limit, and T growing with d.
