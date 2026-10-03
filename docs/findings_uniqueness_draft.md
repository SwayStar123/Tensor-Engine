# Findings draft: is the derived parameterization unique? (2026-10-03)

Draft for `docs/findings.md` (kept separate to avoid merge conflicts). Code: `tensor_engine/uniqueness.py`,
`claims/solver_certificates.py` (`certify_uniqueness`, `verify_uniqueness`), Lean `Solver.uniqueOk` /
`uniqueness_certificate_identity_holds` (Proofs/Solver/Check.lean, Proofs/Solver.lean), per derivation
`Solver.<Name>.unique` (Proofs/Solver/<Name>.lean, generated). Tests: `tests/test_uniqueness.py`.

## Question

`solve._solve_axis` maximises the objectives (S, sigma, mu, alpha) lexicographically in graph order ("upstream
first") under the stability rows, so its answer is unique by construction. Do the constraints determine it, or does
the order? Per `_solve_axis` call of the final `_solve`:

- (a) **Order independence**: every objective's maximum over the pinned feasible set, the other objectives free,
  equals its engine value. Certified by a dual step with only the pins fixed. If every objective passes, Lean proves
  that every priority order has x* as its lexicographic maximum, with the same values. Where an objective fails, it
  gets a **witness**: the lexicographic optimum of the order that puts it first, an exact feasible point that beats
  x* on it. Lean proves that any order maximising it first ends above x*. If it is unbounded alone, it also gets a
  certified **ray** (recession direction).
- (b) **Face uniqueness**: each reported sigma / mu / alpha has min = max over the lexicographic optimal face (the pins
  and every objective fixed at x*). Two dual bounds per quantity.

All ten certified derivations are kernel-checked, and every theorem uses only propext, Classical.choice and Quot.sound.
The Python side verifies every alternative exactly as the lexicographic optimum of its order. In every case the
engine's own `_solve_axis` solved the reordered problem, so the defensive fallback never fired.

## Results

(b) holds everywhere, but it is **vacuous by construction**: every quantity `derive` reports (sigma, mu, alpha) is
itself an objective or a pin, so fixing the objectives fixes it (the certificates have empty duals). The derived
quantities (forward, delta, grad) are functions of these through `evaluate`. So uniqueness is entirely a question
of (a), and (a) **fails in every certified derivation**. Order independence holds only in the multi-axis ray solves
that pin sigma and S: the 26 ray solves of MlpPositionsAdam, and NgptAdam's depth+width. A one-linear-layer graph is
fully determined (a test), as a positive control.

| Derivation | Axis | Objectives | Determined | Competing | Unbounded alone |
|---|---|---|---|---|---|
| MlpSgd / MlpAdam / MlpMuon | width | 9 | 5 | 4 | 4 |
| MlpPositionsAdam | positions, width (each) | 6 | 2 | 4 | 4 |
| MlpPositionsAdam | 26 ray solves | 3 | 3 | 0 | 0 |
| DeepTransformerAdam | depth / width / depth+width | 15 / 29 / 15 | 13 / 12 / 13 | 2 / 17 / 2 | 0 / 17 / 0 |
| TransformerAdam | width | 40 | 12 | 28 | 28 |
| AttentionScaledAdam | seq / width / seq+width | 17 / 17 / 8 | 6 / 6 / 7 | 11 / 11 / 1 | 11 / 11 / 0 |
| DeepTiedAdam | depth / width / depth+width | 14 / 28 / 14 | 12 / 12 / 12 | 2 / 16 / 2 | 0 / 16 / 0 |
| NgptAdam | depth / width / depth+width | 14 / 25 / 12 | 12 / 17 / 12 | 2 / 8 / 0 | 0 / 7 / 0 |
| DeepGqaAdam | depth / width / depth+width | 15 / 29 / 15 | 14 / 12 / 12 | 1 / 17 / 3 | 0 / 17 / 0 |

The undetermined directions fall into two classes.

### 1. Rescaling gauge between consecutive layers (width; also depth without `init_independent_of`)

Raising a layer's sigma (or mu) by s lowers the sigma and mu of the layer that feeds it by s (and its biases' mu),
with no bound. For example, `MlpAdam`'s `sigma[W_h1]` competes with `sigma[W_in]`, `mu[W_in]` and `mu[b_in]`, each at
-1 per +1, and `mu[W_h1]` comoves +1. In transformers the norm gain trades with every projection it feeds:
`ln_attn` against W_q, W_k and W_v together, `ln_mlp` against W_up, and `ln_f` against unembed. Each projection
also trades with its consumer: W_v against W_o, and W_up against W_down. Each free multiplier trades with the weight
before it: `alpha[scores]` against `k_norm`, `alpha[res_*]` against W_o / W_down on width, `alpha[attn_scale]` against
W_v on seq, and the tied head's multiplier against `ln_f`.

**Effects** (`Tradeoff.effects`, by re-evaluating the alternative): only the tensors strictly between the competing
layers move (e.g. `forward[h0]`, `delta[h0]` by -1), along with their gradients. Everything at and after the raised
layer is invariant, including the loss input. So the stability rows constrain only products along a path. The scale
of each intermediate tensor is a gauge, and the upstream-first order fixes it at its largest allowed value, Θ(1).

**Why it matters:** the LP cannot see whether a nonlinearity is homogeneous. The trade-off is identical for
`mlp(act="tanh")` under SGD. For relu (and linear maps, norm gains) the direction is an exact symmetry of
training, given matching lr and ε. For tanh / GELU / softmax inputs, the alternative's n^-1 pre-activations
linearise the nonlinearity. So "upstream first" stands in for an **unstated desideratum: hidden tensors are Θ(1),
not just O(1)** (nondegeneracy of the nonlinearities). The answer is right, but it rests on the order, not on a stated
constraint. CLAUDE.md "theory-only" asks for that desideratum to be explicit.

With `init_independent_of=("depth",)` (CompleteP's convention) the sigma are pinned on depth and this gauge
disappears from the depth axis. Without it, the depth axis has the same gauge as width
(`derive_for(deep_transformer(), ADAM)`: every projection / norm-gain pair competes on depth).

### 2. Residual multiplier against block learning rates (depth): α = 1 vs α = ½ is an order choice

On depth, in every pre-norm depth model (DeepTransformer, Tied, GQA for the MLP branch): `alpha[res_attn]` is L^-1
in the engine's order, but L^-1/2 alone. Reaching L^-1/2 lowers every mu of that block's branch by L^-1/2:
`ln_attn`, W_q, W_k, W_v, q_norm, k_norm and W_o (and `ln_mlp`, W_up and W_down for `alpha[res_mlp]`). nGPT's learned
step `sigma[step_*]` shows the same trade-off with the branch's mu. The engine orders the block's mu before the
multiplier (graph order), so it gets α = 1 (CompleteP). Putting the multiplier first gives α = ½ with block updates
L^-1/2 smaller (Depth-μP's Adam rule). Both are stable and Pareto-optimal for the stated desiderata.

**Effects:** at the exponent level the alternative changes only those parameters' gradient scales, by +1/2 (hence
Adam's ε). No reported forward or delta exponent changes: the stream's scale is Θ(1) either way, and the branch
tensor before the multiplier is the same. This is **not** a pure gauge, though. The multiplier lives inside the
residual op, so no reported tensor carries a block's own contribution to the stream. That contribution differs: at α = 1
a block's init output and its update both enter at L^-1. At α = ½ the init output enters at L^-1/2 and the
update at L^-1, so the update is L^-1/2 relative to the block's own init output. That is the laziness CompleteP
argues against. So the order "mu before alpha" stands in for a **second unstated desideratum: blocks are not lazy**
(each block's update is Θ(1) relative to its own contribution). The engine's `lazy()` does not check it, because it
skips stream ops. This lines up with the open question in CLAUDE.md (CompleteP: only α = 1 transfers; Complete(d)P:
α = ½ works too). At the exponent level the theory does not decide it; the desideratum does. Which desideratum
matters empirically is what the transfer experiments measure.

### Smaller observations

- **nGPT width:** `sigma[unembed]` has the one bounded width trade-off seen: n^-1 in the engine's order, n^-1/2 alone,
  competing with `mu[embed]` and with both sigma and mu of `step_attn` and `step_mlp` (each -1/2). Unexplained beyond the LP;
  worth a look given the open question "HyperP unembedding multiplier may let logits grow as √width".
- **GQA (K/V heads fixed, repetition ∝ width):** the attention multiplier `alpha[res_attn]` is *determined* on depth
  (only the MLP branch competes), but on depth+width `mu[W_o]` and both residual multipliers compete again (with
  `mu[embed]`, `mu[ln_attn]`, `mu[W_v]`; -1/2 each). Why grouped K/V removes the attention branch's depth trade-off on
  the depth axis alone is not understood yet. K/V get the readout-like rule (sigma = mu = n^-1) that
  `tests/references.py` KNOWN_DISAGREEMENTS predicts.
- **Coupled solves (seq+width):** `AttentionScaledAdam` has `mu[W_o]` at n^-1 with order, n^-1/2 alone, competing with
  the earlier block mu's (-1/2 each): the same multiplier-vs-lr shape as depth, on the coupled ray.

## What is certified and what is not

- **Certified (Lean kernel, no extra axioms):** the classification of every objective (independent, or a competing
  witness); the independent maxima; for each witness, that any order maximising it first ends above x*; the rays; the
  face bounds; and, when no objective competes, the order-free corollary.
- **Python only (exact):** that each alternative is the lexicographic optimum of its order (`sc.verify`); `ranges`
  (their lower ends are only attained by some order, not a global minimum over orders); and `effects` (via
  `evaluate`, not an LP).
- **Negative controls in each generated file:** x* as a witness for its own objective is rejected, and the engine's
  lexicographic dual offered as an order-independence certificate for a competing objective is rejected.
- **Cost:** the generated files are 9-137 KB. Lean build is 4-93 s per module, except TransformerAdam at 244 s (40
  objectives, 28 witnesses).

## Proposed follow-ups (todo)

1. State the two implicit desiderata as constraints, or as derived structure, rather than an order: (i) nondegeneracy
   (each hidden tensor Θ(1), at least where a non-homogeneous op reads it), which needs a lower bound on a max of terms,
   a disjunction the LP cannot express directly; (ii) block non-laziness (a branch's own update relative to its own
   init output). Then re-run the uniqueness certificates. The goal is order independence on every axis, with the
   remaining freedom reported as a gauge.
2. Decide α by the desideratum and test it: run the CompleteP vs Depth-μP transfer comparison through
   `uniqueness.report` (both are this trade-off's two ends).
3. Explain the GQA depth asymmetry and nGPT's `sigma[unembed]` trade-off.
4. Make `derive` warn on undetermined objectives (`uniqueness.undetermined`) instead of letting the order decide
   silently, or record the order's choice in `Derivation.stated`.
