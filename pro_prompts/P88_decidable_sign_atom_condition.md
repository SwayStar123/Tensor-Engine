I need a decidable, exact graph-level condition for when sign descent's leading first-step gradient at a wide network's initialisation has exact zeros with positive probability (atoms). A scaling engine must decide this from the computation graph and a declared finite data law. The result will be implemented and formalised in Lean 4 + Mathlib.

Give complete results with full proofs. Label every claim
**proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the
counterexample and the strongest true replacement. Write everything in the reply; no attached files.

## Common setting

Setting:
- Width m → ∞. Batch size B (N loss rows), K classes, depth and sequence length fixed.
- μP initialisation: hidden weights i.i.d. N(0, σ²/fan_in). Readout R = (λ_R/m)Z, Z i.i.d. N(0, 1), untied, read
  only at the output: logits f_i = R x_i(θ), with x_i the final features.
- One first step on a hidden parameter group h (all coordinates indexed by the width axis, e.g. an m × m matrix),
  sign descent: θ ← θ − c·η_h·sign(g).
- a = −dL_held/dc and b = d²L_held/dc² at c = 0, on an independent held-out batch:
  - a = −E[rᵀḟ] and b = E[ḟᵀHḟ] + E[rᵀf̈], with r = p − e_y and H = diag p − ppᵀ;
  - at the m → ∞ limit p = 1/K, r₀ = 1/K − e_y and H₀ = (I − 11ᵀ/K)/K.
- The "leading model" uses the leading gradient G = Σᵢ r₀ᵢᵀ R Jᵢ, where Jᵢ = ∂xᵢ/∂θ_e, with sign(0) = 0.
- An *exact-tie atom* is a data event of positive probability on which Σᵢ r₀ᵢᵀ R Jᵢ = 0 identically at every finite
  width. Example: N identical token sequences with label counts balanced, n_k = N/K for every k.


Further setting. Inputs are token sequences from a finite vocabulary with a finite, rational data law. Token
embeddings are i.i.d. N(0, 1) per coordinate. Primitives: linear maps, residual sums, RMSNorm/LayerNorm, GELU / SiLU /
tanh, ReLU, softmax attention (uniform at the m → ∞ limit at initialisation), and masks.

Write each loss row's limiting final feature (and, for a hidden coordinate, its Jacobian row) as a formal rational
combination of *atomic* features: outputs of a nonlinear primitive on structurally distinct arguments.

Prove or refute:
1. *Atomic independence (A1).* For analytic non-polynomial activations, atomic features at pairwise non-parallel
   arguments are linearly independent almost surely, i.e. their limiting kernel is positive definite. This should hold
   through depth, residual streams, norms and uniform attention averages. State exactly when parallel arguments occur:
   norms make scale-only differences identical.
2. *Exact characterisation.* Under A1 and analytic primitives:
   - the readout class-k leading gradient is 0 with positive probability iff some positive-probability batch has
     Σᵢ r₀ᵢₖ sigᵢ = 0 as a rational vector;
   - a hidden coordinate needs this for every k.

   Extend it to ReLU-type kinks via positive-probability exact-zero strata, with an atom only when the active rows
   cancel and are not all zero. Known numerical fact: ReLU features, K = 2, B = 3, two tokens. No batch is
   label-balanced, yet per-column atoms change E b by 0.0067.
3. *Exact versus limit ties.* Classify which relations Σᵢ r₀ᵢₖ sigᵢ = 0 hold identically at every finite width
   (identical computations) and which hold only in the limit. Example of the second kind: uniform attention, which at
   finite width has logits q·k/d ≠ 0. Give the graph-level decision procedure and its complexity in B, T and the
   vocabulary size.

