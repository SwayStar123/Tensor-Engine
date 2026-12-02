# Failure contracts of the release models' most frequent stated assumptions (todo O32, 2026-12-02)

Unrefereed theory reading (a model-generated derivation from the cited code paths; no proof in Lean). It feeds
`tensor_engine.narrowing.Contract`; `tagged_solve` applies the sign-gain pair's per axis: θ in [½n − g, n − g] at the
solve's weights (g the nominal gain), so [−½, 0] along width where only the fan-in grows, and 0 where it does not.

A tag's name does not say what happens when it fails. Its contract does: θ is the shift of the exponent of the quantity
the premise sizes, shared by every row that encodes it, and each row moves by its own coefficient on that quantity.
Row kinds: **U** stability upper bounds (positive coefficient), **L** lower bounds (maximal update, non-lazy,
nondegenerate reads), **D** the quantity as a divisor or an ε / decay matched to it. θ ≤ 0 keeps U rows, breaks L
rows and is unsafe for D rows. A loosened binding U row moves the optimum (the LP would pick a larger exponent), so a
one-sided contract still lets the coefficient move: test B decides by the numbers.

| Stated (constant) | Quantity, nominal | Contract (θ) | Why | Confidence |
|---|---|---|---|---|
| attained step magnitude (`ATTAINED_STEP_MAGNITUDE`) | a damped / sign step's size, Θ(lr) per entry | (−∞, 0] | ε only damps and \|m\|/√v ≤ `adam_horizon_bound`; when g ≪ ε the step is g/ε, no lower bound | U, L rigorous; D plausible |
| conditionally Gaussian update coherence (`CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE`) | sign action's coherent term over fan-in n, n − ½P_eff | whole gain in [½n, n] | \|μ\| ≤ 1; with independent coordinates E y² = n²μ² + n(1 − μ²) | rigorous given tested-use noncancellation; shares θ with declared P_eff |
| declared P_eff (`declared_positions`) | the same row term | as above | P_sign = μ⁻² ∈ [1, ∞] | as above |
| random backward independence, init and trained (`RANDOM_BACKWARD_INDEPENDENCE`, `TRAINED_…`) | RMS of W0ᵀg, σ + ½fo + g | square: [−n, 0]; wide, fixed ratio: (−∞, 0]; growing ratio: (−∞, ½(fo − fi)] | Gaussian W0's extreme singular values hold for every g (wide W0ᵀ has a kernel a loss can drive g into) | rigorous (in probability) |
| summed backward noncancellation (`SUMMED_BACKWARD_NONCANCELLATION`) | mean over P uses of W0ᵀg_p terms | (−∞, the per-vector upper bound] | triangle inequality; antithetic uses cancel | upper side rigorous |
| tested-use noncancellation (`TESTED_USE_NONCANCELLATION`) | RMS of Σ x_j sign G_j, max(n − ½P, ½n) | (−∞, n − nominal] | \|y\| ≤ √n‖x‖; paired x with tied G give y ≡ 0 | rigorous |
| dense gradient support (`DENSE_GRADIENT_SUPPORT`) | the gradient's support fraction k/m | entrywise steps: RMS (−∞, 0], action 0; normalised steps: [0, ½(m − k)] (upward: U unsafe) | the base-build check gives k ≥ 1 there only | plausible |
| attained change not cancelled (`attained_change_uncancelled`) | a change read at its attained part (lower bound) | delete its L rows | U rows read the full envelope; the unattained part can be −attained | rigorous |
| backward alignment (`BACKWARD_ALIGNMENT`) | RMS of ΔWᵀg | (−∞, U], U = 0 aligned / flat, min(½P, ½fo) sign | ΔW's operator norm; rank one uvᵀ with g ⊥ u gives 0 | rigorous |
| product scale coefficient (`PRODUCT_SCALE_COEFFICIENT`) | a certified W0ᵀg's constant and delocalisation | whole vector: 0; a slice of size k: (−∞, ½(n − k)] | the exponent is certified; mass can leave a slice | rigorous |
| consumer-sum noncancellation (`consumer_sum_noncancellation`) | k consumers' gradient at its largest term | (−∞, 0] (k fixed), (−∞, k] (k grows) | triangle inequality; opposite terms cancel | rigorous |
| use-sum noncancellation (`USE_SUM_NONCANCELLATION`) | per-example mean over T uses at one use's size | width: (−∞, 0]; batch / duration rows: arbitrary | triangle inequality; a degenerate data law gives −∞; SDE crossovers not traced | width rigorous |
| bounded radial share (`BOUNDED_RADIAL_SHARE`) | the norm input gradient's tangential part | (−∞, 0] | projection contracts; a consumer reading ‖y‖ gives 0 | rigorous |

**Consequences.** Only the sign-coherence pair (bounded both sides, one shared θ), random backward independence at
square uses and the product scale coefficient on whole vectors are bounded both sides. Every other contract is
one-sided with an unbounded lower side: its L rows vanish, which removes exactly the rows that pin a maximal
coefficient from below, and along batch / duration several are arbitrary. So even once rows carry their assumptions, a
maximal coefficient keeps a tag whose rows bind, and narrowing releases a tag only where its rows are slack at the
optimum and stay so under the shift.

`tensor_engine.narrowing` takes only finite interval and deletion contracts: an unbounded side, like most above, needs
recession directions and is not expressible yet.
