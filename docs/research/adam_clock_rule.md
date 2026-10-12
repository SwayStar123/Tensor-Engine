# Adam's batch / duration rule as a two-moment normalisation (external, 2026-10-12)

Unverified transcription of a gpt-6-astra-pro result (proofs not in the repo). Follows the finding that the engine's
SDE factors fix noise and memory clocks but not the rescaled force (findings 2026-10-12).

## Source claims

- **Exact change of variables for AdamW** (moving v, bias correction, coordinatewise division kept). For per-group
  scales a_g (first moment) and b_g (root second moment), h = B/D:
  η_g = c_g h b_g / a_g, 1 − β_j ~ κ_j h (or β_j = e^{−κ_j h}), ε_g = e_g b_g, λ_g = ℓ_g a_g / b_g. The update is then
  exactly −c h ρ [(M/γ1)/(√(V/γ2) + e) + ℓ θ] in M = m/a, V = v/b². A common limit (an SDE in normalised time) needs
  convergence of the normalised force G/a, the joint (cross-group) noise Σ/(D a²), and the second-moment forcing
  (G² + diag Σ/B)/b², plus tightness and well-posedness; optimal constants transfer only with an identified
  limiting minimum. The engine's factors are a = D^−½, b = B^−½.
- **Regimes** (fixed task; mean-gradient scale A, token-noise scale σ; ζ = D A²/σ², χ = B A²/σ²):

  | Regime | η | ε | AdamW λ |
  |---|---|---|---|
  | Weak force, A ≲ σ/√D (engine today) | √(B/D) | σ/√B | √(B/D) |
  | Coherent drift, noise denominator, σ/√D ≪ A ≪ σ/√B | √B σ/(D A) | σ/√B | √B A/σ |
  | Signal denominator, A ≫ σ/√B | B/D | A | 1 |

  In every row 1 − β_j ~ κ_j B/D. At fixed B the drift rows have raw lr exponent −1 in D; the batch exponent is ½
  (noise denominator) or 1 (signal denominator).
- **Batch with moving v has no scalar fix:** coordinates with equal means and token variances (0, 1, 4) cannot be
  matched across B by one group lr and ε (the per-coordinate denominator map is strictly convex in its B = 1 value).
- **Forgetting obstruction:** with a fixed number κ1 of first-moment relaxation times, an early-phase moment m0 decays
  to the D^−½ noise floor only after κ1 Δs ≳ ½ log D + log(|m0|/σ); a drift-then-noise run cannot be treated as two
  independent regimes unless κ1 grows like log D or the state is reset.
- **Weight decay:** a fixed retention clock gives λ ∝ 1/(T η_peak) (algebraic matching, not optimality); an exact
  long-memory example has a positive optimal decay at every T, and a short-memory model gives λ* ~ η σ²/(4 B μ²). Power
  Lines' fit at fixed N, B is λ_opt ∝ η_peak^−1 D^−0.473.
- **Duration exponent (P1.7):** for a frozen-denominator short-memory quadratic with residual-weighted spectrum
  μ([0, x]) ~ M x^α and schedule endpoint ρ(1 − u) ~ k u^r, η*_T ∝ T^−p with p = (α(r + 1) − r)/(α(r + 1) + 1):
  constant lr p = α/(α + 1), cosine-to-zero p = (3α − 2)/(3α + 1). The measured 0.36 corresponds to α = 9/16
  (constant) or α ≈ 1.23 (cosine). A changing signal profile A/σ ∝ D^−γ gives a finite-range exponent
  ½ + ½ ζ/(1 + ζ)(1 − 2γ) < ½ for γ > ½.
- **Checks (source):** exact identities against raw AdamW; a two-neuron feature-learning model with forced weak force
  gives matching final loss across B = 1, 4, 16 at T = 1024 (0.2292, 0.2301, 0.2306 vs SDE 0.2298).

## Open

- Which regime each group of a real run is in (measuring an O(D^−½) mean costs Ω(D) probe tokens), and moment
  histories across a regime change.
- Whether the drift-regime rule improves transfer on the shipped path; what explains γ ≈ 0.36 (measure the
  residual-weighted spectrum exponent α; check whether β was held fixed).
