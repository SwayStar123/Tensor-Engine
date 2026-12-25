# F200-T10: does a pairing row derive `non-lazy tensor`?

**Verdict: CORRECT UNDER ADDED HYPOTHESIS.** The pairing gives a rigorous lower bound on the tensor's move. It
reaches the maximal scale only under hypotheses the proposal omits, and "the output gradient attains its scale" is not
the one that does the work. Check: `python fleet/T10/check_pairing.py` (numpy, ~10 s, all assertions pass at
bbf02df). Nothing in the engine, tests or docs was changed; nothing here was run against the engine.

## Derivation

Tensor `y_u = f(θ, x_u)` over its uses `u` (batch, tokens); `ĝ_u = ∂L/∂y_u`; `G = ∂L/∂θ = Σ_u J_uᵀ ĝ_u`
(`Σ_u ĝ_u x_uᵀ` for a linear map); step `δθ = -η T(G)`; own change `δy_u = J_u δθ` (exact for an op linear in θ,
first order otherwise).

1. **Pairing identity (chain rule).** `<ĝ, δy> = <G, δθ> = -η <G, T(G)>`, stacked over all uses of θ.
2. **Lower bound (Cauchy-Schwarz).** `‖δy‖ = η <G,T(G)> / (ρ ‖ĝ‖)` with `ρ = cos(-δy, ĝ) ∈ (0,1]`, so
   `‖δy‖ ≥ LB := η <G,T(G)> / ‖ĝ‖`. It needs only `<G,T(G)> > 0`.
3. **Reaching the budget.** With `U` the engine's upper reading of the move, `LB/U = ρ·τ`, `τ = ‖δy‖/U`. Non-lazy
   is `τ = Θ(1)`; the pairing row proves it iff `ρ·τ = Θ(1)`.

`<G,T(G)>` is the dual norm of the **parameter** gradient for steepest-descent transforms (SGD `‖G‖_F²`, sign
`‖G‖₁`, Muon `‖G‖_*`), and `‖ĝ‖` sits in the denominator. So the working hypothesis is that `G` attains its scale
*relative to* `ĝ` (no cancellation in `Σ_u ĝ_u x_uᵀ`), not that `ĝ` attains.

## Conditions

- **H1 cut (own change).** θ reaches the loss only through the stacked tensor: a tied parameter pairs with all its
  uses together, and one use alone is not bounded.
- **H1' cut (total change).** If `y` separates a parameter set `P` from the loss, `<ĝ, δy_total> = -η Σ_P <G_θ,T(G_θ)>`.
  Under descent every term has one sign, so `‖δy_total‖ ≥ η Σ_P gains / ‖ĝ‖`: upstream changes cannot cancel the
  total below the own lower bound. With a path around `y` this fails: check (d') makes `δy_total = 0` exactly while
  both parameters descend. This matches the engine exempting stream tensors.
- **H2 descent alignment.** `<G_t, T_t> ≥ c ‖G_t‖_dual` with `c > 0`. Automatic at a first step; an assumption with
  momentum or at stationarity, where the bound is vacuous (not false): check (e).
- **H3 parameter gradient uncancelled.** `‖G‖_dual ≍ ‖ĝ‖ · ‖J‖`. Automatic for a single use (`G = g xᵀ`). It fails
  exactly, with `ĝ` attained, for a gain or bias read by a normaliser (`<ĝ, y> = 0`, so `∂L/∂γ = 0`): check (a).
- **H4 scale.** SGD, and Adam with ε at the predicted gradient scale: the move is degree 1 in the gradient, so `G`
  must attain its predicted scale (a gradient `N⁻¹` small moves the tensor `N⁻¹` less: check (c)). Sign and Muon
  with ε = 0 are degree 0: only `G ≠ 0` is needed and scale attainment is irrelevant.
- **H5 shape (sign / Adam).** `ρ = flat(ĝ) = ‖ĝ‖₁ / (√m ‖ĝ‖₂)`. RMS attainment does not bound it: a cross-entropy
  cotangent over `V` classes has `ρ ≈ 2/√V`. The tensor still moves fully (`τ` flat in `V`), so here the pairing row
  is inconclusive while the premise is true: check (b).
- **H6 batch.** Width limit at fixed `B`, or coherent samples.

## Alignment constants (single use, `G = g xᵀ`, `m` outputs, `n` inputs)

| class | move `‖δy‖` | ρ | measured |
|---|---|---|---|
| SGD | `η‖x‖²‖g‖` | 1 | ρ = τ = 1.000 |
| sign (Adam first step, ε→0) | `η‖x‖₁ √|supp g|` | `flat(g)` | ρ = 0.797, τ = `flat(x)` = 0.797 (Gaussian: √(2/π) = 0.798 each) |
| Adam, ε = rms G | between the two | `flat(g)..1` | ρ = 0.958, τ = 0.355 |
| Muon (exact polar) | `η‖x‖₂` | 1 | ρ = τ = 1.000 |

Only SGD and Muon have a constant set by the class. For sign and Adam it is set by the laws of `g` and `x`
(and ε/|G|), which is what "up to a constant" hides; it need not be width-free (H5).

Batch of `B` independent samples, per-sample move against the `B = 1` budget: SGD `B⁻¹` (measured slope -0.96),
sign `B⁻¹ᐟ²` (-0.48), Muon `B⁰` for `B ≤ min(m,n)` (+0.00); SGD with coherent samples has no dilution (τ = 1.000).
Muon at full rank moves `‖x‖` when `n ≤ m`, and between `√(m/n)‖x‖` and `‖x‖` when `m < n` (derived, not checked).

## Counterexamples to the statement as proposed

1. Gain or bias before a normaliser: `ĝ` attained, `G = 0`, move 0 (a). Two uses with `x₂ = x₁`, `g₂ = -g₁` (a').
2. Small-but-nonzero gradient: lazy by the deficit for SGD and Adam with ε; not lazy for sign and Muon (c).
3. Sparse cotangent with sign: non-lazy true, pairing bound short by `√V` (b).
4. Total change with a path around the tensor: exact cancellation (d').
5. No descent alignment: bound vacuous (e).

## Not done

No engine code read beyond the premise text and `lazy()`; the 1,482 golden instances were not classified by which
hypothesis each would need. Newton-Schulz Muon (singular values not exactly 1), weight decay and second-order terms of
non-linear ops are not checked.
