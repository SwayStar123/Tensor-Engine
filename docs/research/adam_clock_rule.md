# Adam's batch / duration rule as a two-moment normalisation (external, 2026-10-12)

Unverified transcription of a gpt-6-astra-pro result (proofs not in the repo). Follows the finding that the engine's
SDE factors fix noise and memory clocks but not the rescaled force (findings 2026-10-12).

## Source claims

- **Exact change of variables for AdamW.** Raw recurrence: m⁺ = β1 m + (1 − β1) Ĝ, v⁺ = β2 v + (1 − β2) Ĝ²,
  θ⁺ = (1 − η ρ λ) θ − η ρ (m⁺/γ1)/(√(v⁺/γ2) + ε), with schedule multiplier ρ, bias corrections γj = 1 − βj^k and
  lr-coupled decay λ (the engine's `weight_decay`; the per-step `weight_decay_decoupled` = η ρ λ is then c ℓ h ρ).
  For per-group scales a_g (first moment) and b_g (root second moment), h = B/D: η_g = c_g h b_g / a_g, 1 − β_j ~ κ_j h (or β_j = e^{−κ_j h}), ε_g = e_g b_g, λ_g = ℓ_g a_g / b_g.
  The update is then exactly −c h ρ [(M/γ1)/(√(V/γ2) + e) + ℓ θ] in M = m/a, V = v/b², coordinatewise. A common limit
  (an SDE in normalised time) additionally needs convergence of the normalised force G/a, the joint (cross-group) noise
  Σ/(D a²), and the second-moment forcing (G² + diag Σ/B)/b², plus tightness and well-posedness; optimal constants
  transfer only with an identified limiting minimum. The engine's factors are a = D^−½, b = B^−½.
- **Regimes** (fixed task; mean-gradient scale A, token-noise scale σ; ζ = D A²/σ², χ = B A²/σ²):

  | Regime | η | ε | `weight_decay` λ |
  |---|---|---|---|
  | Weak force, A ≲ σ/√D (engine today) | √(B/D) | σ/√B | √(B/D) |
  | Coherent drift, noise denominator, σ/√D ≪ A ≪ σ/√B | √B σ/(D A) | σ/√B | √B A/σ |
  | Signal denominator, A ≫ σ/√B | B/D | A | 1 |

  In every row 1 − β_j ~ κ_j B/D. The rows are asymptotic examples of the general rule (η, ε, λ from a, b): a group
  can cross ζ ≈ 1 or χ ≈ 1 within a requested axis range, and a drifting A/σ gives non-row exponents (below).
- **Batch with moving v has no scalar fix** (one-step vector field): with population-RMS denominators
  d_i(B) = √(G_i² + Σ_ii/B), take G_i = 1 and Σ_ii = (0, 1, 4). Matching B > 1 to B = 1 by one group lr and ε needs
  d_i(B) = t d_i(1) + u for all i, but d(B) = √(1 − 1/B + d(1)²/B) is strictly convex in d(1), so three distinct
  points cannot lie on a line.
- **Forgetting obstruction:** an early-phase first moment m0 decays to the D^−½ noise floor only once the number of
  post-transition relaxation times κ1 Δs ≳ ½ log D + log(|m0|/σ); with κ1 Δs fixed, a drift-then-noise run cannot be
  treated as two independent regimes (nor without a state reset).
- **Weight decay:** a fixed retention clock T η_peak λ ∫ρ gives λ ∝ 1/(T η_peak) (algebraic matching, not
  optimality). Compare [Power Lines](../papers/power_lines.md): its one-epoch LLM fit τ_opt ∝ TPP^−0.527 implies
  λ_opt ∝ η^−1 D^−0.473 at fixed N, B (derived here, not printed).
- **Duration exponent (P1.7):** for a frozen-denominator short-memory quadratic with residual-weighted spectrum
  μ([0, x]) ~ M x^q and schedule endpoint ρ(1 − u) ~ k u^r, η*_T ∝ T^−p with p = (q(r + 1) − r)/(q(r + 1) + 1):
  constant lr p = q/(q + 1), cosine-to-zero p = (3q − 2)/(3q + 1). The measured 0.36 corresponds to q = 9/16
  (constant) or q ≈ 1.23 (cosine). A changing signal profile A/σ ∝ D^−ω gives a finite-range exponent
  ½ + ½ ζ/(1 + ζ)(1 − 2ω) < ½ for ω > ½.
- **Reported, not reproduced:** algebra checks against raw AdamW and two small simulations (a two-neuron weak-force
  model at B = 1, 4, 16; a constant-force full-Adam check at B = 1, 16, 256).

## Open

- Which regime each group of a real run is in (measuring an O(D^−½) mean costs Ω(D) probe tokens), and moment
  histories across a regime change.
- Whether the drift-regime rule improves transfer on the shipped path; what explains γ ≈ 0.36 (measure the
  residual-weighted spectrum exponent q; check whether β was held fixed).

## Follow-up: memory class and output scale

The clock rule is per parameter group and includes a declared transform memory class. **Slow** memory scales both
`1 - beta1` and `1 - beta2` as `B/D`. **Hybrid** memory fixes beta1 and scales only `1 - beta2`; in the weak-force
regime Theorem 5 gives lr and coupled decay proportional to `sqrt(B/D)` and epsilon proportional to `B^-1/2` from
the force and covariance alone. **Fixed** memory fixes both betas. Its same weak-force factors additionally assume a
stationary update offset of `O(sqrt(B/D))`, or `o(sqrt(B/D))` for the centred limit, together with nonzero
susceptibility and an integrated covariance; non-weak-force factors are undetermined unless that response is supplied.
For a scalar sign or Lion response, a distribution-free sufficient condition for bias at most `eps_bias` is
`2 rho3 tau_w sqrt(D) / B <= eps_bias`, where `rho3` is the standardised third absolute moment and
`tau_w = S3 / S2^(3/2)` is computed from the transform's actual momentum-filter weights. Muon's filter is its
Nesterov input, and Lion's two coefficients do not reduce to a plain EMA. Matrix-valued Muon additionally requires
control of joint third cumulants. These are stated conditions, not quantities inferred from training data.

For slow memory, each transform declares its output homogeneity `u_D` in the moment scales and the rule is
`lr = c h / u_D`, `weight_decay = l u_D`: an EMA has `u_D = a`, Adam has `u_D = a/b`, and a slow polar/sign transform
has `u_D = 1`. This is transform data, not an optimizer-name branch. Post-filter normalisers instead need their own
stationary averaged response and integrated covariance; Adam's centred response does not transfer, and sign updates
have zero susceptibility in the Rademacher example. Lion's direct-gradient weight, rotating frames and sphere
retraction terms remain undetermined where that response is not stated.
