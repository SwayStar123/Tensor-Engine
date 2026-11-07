# Adam's batch / duration rule as a two-moment normalisation (external, 2026-10-12)

Unverified transcription of a gpt-6-astra-pro result (proofs not in the repo); raw source texts:
`external/2026-10-12:staged/results/` (git tag on github.com/SwayStar123/Tensor-Engine, commit ecedb9f6). Follows the finding that the
engine's SDE factors fix noise and memory clocks but not the rescaled force (findings 2026-10-12).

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
  optimality). The external, unverified `external/2026-10-16b:staged/results/qJ_decay_horizon.txt` says this is
  final-loss optimal only at spectral matching α = β = min(β0, 2), where α = (q − 1)/p and β0 = (s − 1)/p (q = 2p + 1 for a smooth target);
  otherwise exposure grows as log D or decays as D^−c. It also says joint η/λ optimisation cannot yield Power Lines'
  polynomial horizon, while fixed-η fits can; Power Lines fits λ at a per-model lr.
- **Duration exponent (P1.7):** for a frozen-denominator short-memory quadratic with residual-weighted spectrum
  μ([0, x]) ~ M x^q and schedule endpoint ρ(1 − u) ~ k u^r, η*_T ∝ T^−p with p = (q(r + 1) − r)/(q(r + 1) + 1):
  constant lr p = q/(q + 1), cosine-to-zero p = (3q − 2)/(3q + 1). The measured 0.36 corresponds to q = 9/16
  (constant) or q ≈ 1.23 (cosine). A changing signal profile A/σ ∝ D^−ω gives a finite-range exponent
  ½ + ½ ζ/(1 + ζ)(1 − 2ω) < ½ for ω > ½.
- **Reported, not reproduced:** algebra checks against raw AdamW and two small simulations (a two-neuron weak-force
  model at B = 1, 4, 16; a constant-force full-Adam check at B = 1, 16, 256).

## Follow-up (external, 2026-10-12): regime identification, memory classes, other optimizers

Unverified; raw source `external/2026-10-12:staged/results/adam_clock_followup_c1c4.txt`. Arithmetic of
Theorem 4's bounds, the spectral exponents and the C1 exponents checked here; proofs not.

- **The regime is a task / trajectory statistic.** An exact two-neuron family has identical architecture, init and
  entire initial sample-gradient law for every curvature H, yet different gradients after one Adam step; gradient
  units cancel in A²/σ². Given A/σ ∝ D^−γ and B ∝ D^b: exp_D ζ = 1 − 2γ, exp_D χ = b − 2γ (sign decides). One D-token
  run cannot consistently tell zero mean from an O(D^−½) mean (bounded KL). A history-window mean estimator has error
  (Lh(m + 1)/2) + σ̄√(2ℓ/(Bm)), optimum ~ (σ̄² L ℓ / D)^⅓ (minimax under Lipschitz paths); half-batch differences
  estimate σ² unbiasedly. Intervals crossing a regime boundary should be reported unresolved.
- **Variable β and observed scales:** with variable β, γj = 1 − Π βj,r; a stochastic scale observer adds Itô terms
  (½ M d[A] − Γ d[W, A], 2V d[C]) that change the limit (exact finite-support check: 0.48185 vs 0.76902 without them).
  κ1 ~ log D flushes inherited momentum over a fixed interval but changes the limit (κ → ∞ turns momentum into SGD
  diffusion) and is not a reset; a drifting mean G ∝ D^−γs leaves m/G → c/(c − γ). Switching an exponent at a
  threshold does not give whole-trajectory matching.
- **Memory class decides the rule.** Fixed β: the drift is the stationary update law E[m/(√v + ε)], not set by G, Σ
  (the engine's m = A + (q − 1)b, Γ = 2qb and 2m − Γ = h are stated, unproved laws; it checks only their exponent
  algebra); at (β1, β2, ε) = (0.9, 0.95, 0.1) a zero-mean, variance-2 asymmetric token law gives a strictly negative mean update
  (proved bounds [−0.0285, −0.0039]) while a symmetric law with equal moments gives 0. So fixed-β weak-force scaling
  needs a centred stationary response with nonzero susceptibility J as a stated assumption (for fixed-β Adam;
  the sign of a Rademacher gradient has J = 0, so sign-like updates need a different limit). **Hybrid (β1 fixed, β2 = e^{−κ2 B/D}, η ∝ √(B/D), ε ∝ B^−½, λ ∝ √(B/D)):** a G, Σ-determined diffusion
  coupled to a second-moment ODE, full covariance, no symmetry assumption (Theorem 5; checked to SE at
  T = 4096-16384, B = 1-16).
- **Other optimizers:** a slow normalised state with output scale u_D gives η = c h / u_D, λ = ℓ u_D (SGD/EMA u = a,
  Adam a/b, slow polar / sign u = 1 so η ∝ h); fast states need averaged response and integrated covariance. Muon's
  normalisation ε scales with a, not b; Frobenius SNR does not control small singular directions. Lion's two betas
  play different roles (direct-gradient weight survives only at O(√h)). Rotating frames (SOAP) add transport terms. On
  a sphere, radial decay is exactly a step-size change and retraction curvature supplies an Itô drift.
- **0.36 discriminator:** measure the preconditioned, gradient-weighted spectral measure μ(I) = ½ g̃ᵀK†E_K(I)g̃ (K = P^½HP^½,
  g̃ = P^½G) with an
  unbiased two-independent-probe estimator (same-probe estimates are biased upward); the spectral mechanism predicts
  q = 59/48 and γ = 0.551 / 0.422 / 0.36 for constant / linear-endpoint / cosine schedules (change the endpoint to
  test it). The decaying-SNR mechanism predicts A/σ ∝ D^−0.64 and eventual drift of the exponent to ½.

## Second follow-up (external, 2026-10-12): fixed-momentum Muon, Lion, sign; hybrid Adam beyond weak force

Unverified; raw text `external/2026-10-12:staged/results/adam_clock_followup_e1e4.txt`. Spot-checked here: the
filter constants (S2 = 0.02564, J = 4.983 for sign of a 0.95 EMA), the zero-third-moment counterexample and a⁵.

- **Fixed-β certificate.** With filter weights w (Muon's Nesterov input: w0 = 1 − μ², wj = (1 − μ)μ^{j+1} for lags j ≥ 1; Lion's
  w0 = 1 − u, wj = u(1 − v)v^{j−1}), the √(B/D) lr needs the stationary update offset b_B = O(√h) (o(√h) for the
  centred limit), plus susceptibility J and integrated covariance Λ (lag sum kept). Gaussian constants are closed
  form for sign / Lion and Gaussian integrals of the finite quintic for Muon (with 2-sided bounds on Λ).
- **Skewness survives batching as √D/B.** For sign / Lion (Edgeworth hypothesis) b_B ≈ −γ3 τ_w /(3√(2πB)) with
  τ_w = S3/S2^{3/2}; under lr ∝ √h the extra drift is ∝ γ3 √D/B, so B = D^q with q > ½ removes it, q = ½ leaves a
  finite drift, q < ½ breaks the centred limit. A distribution-free sufficient condition: 2ρ3 τ_w √D/B ≤ ε_bias
  (ρ3 the absolute third moment). Zero third moment is not enough; exact symmetry is. Muon needs the joint
  third-cumulant tensor: an exact rational 2×2 counterexample has zero marginal skewness but E[Ψ(X)11] ≈ −0.218.
- **Middle-memory alternative:** 1 − μ = δ_D → 0 with h/δ_D → 0 gives lr ∝ √(hδ_D), decay ∝ √(h/δ_D) and a limit set
  by Gaussian integrals of the transform; δ_D = h^a, ½ < a < 1, removes the skewness offset at fixed B (Lion's direct
  weight must shrink too). A different memory class, not a justification for fixed 0.95.
- **Hybrid Adam beyond weak force:** fixed β1, 1 − β2 ∝ B/D and the same (a, b) normalisation give a limit in all three
  regimes and across crossovers, under the same convergence, tightness, well-posedness, moment and startup hypotheses as
  above; constants transfer only with an isolated limiting minimum. Lost relative to slow β1:
  inertia (first- vs second-order tracking of a moving optimum); neither dominates.
- **Regime certificate:** block-coupled, Hoeffding-calibrated test returning conditional / falsified / unresolved, with
  explicit false-alarm and power bounds; it cannot resolve all near-boundary cases in one run. Half-batch differences
  are symmetric, so they carry no third-moment information.
- **Finite quintic depth:** for fixed K Newton-Schulz steps, p^{∘K}(x) = a^K x + O(x³) (a⁵ ≈ 484.9), so once stable
  rank grows (‖Y‖op/‖Y‖F → 0) the executed map is ≈ a^K Y/‖Y‖F, not the polar factor: width asymptotics of a fixed-K
  quintic differ from exact polar.

## Third follow-up (external, 2026-10-12): the executed quintic's width rule, Muon's third cumulant, middle memory

Unverified; raw text `external/2026-10-12b:staged/results/quintic_width_memory.txt` (commit aec2d407). Checked here: a⁵ = 484.876, C5 = 29998.1, the scalar bounds below on
a grid only (the source's Sturm certificate is unchecked), and the Nesterov 0.95 constants (N_cov = 8.194 B, w0/√S2 = 0.559).

- **Executed map:** five Frobenius-normalised quintic steps act on singular values t_i = s_i/(‖Y‖F + ε_NS) by
  f = P^∘5. With the clipped spectral count N5 = Σ min(a¹⁰ t_i², 1): ⅔√N5 ≤ ‖Φ5(Y)‖F ≤ 5/4 √N5 (spectrum, not rank,
  decides). If stable rank ≥ C5/η the map is within relative error η of a⁵ Y/(‖Y‖F + ε_NS), which is close to
  a⁵ Y/‖Y‖F only when ε_NS ≪ ‖Y‖F (nearly parallel to its input).
- **Width exponents:** for full effective rank ∝ n the saturated (polar-like) branch has Frobenius ∝ √n, operator
  Θ(1), entry RMS ∝ n^−½; the linear branch, the true fixed-K asymptote, has Frobenius → a⁵, operator ∝ n^−½, entry RMS
  ∝ n^−1. Marchenko-Pastur knee at p ≈ 2.4·10⁵ (square upper edge 9.4·10⁵); spikes ∝ √p stay saturated. Each extra
  step moves the knee by a² ≈ 11.9; bounded block sizes stay saturated. The reference code's multiplier is
  √max(1, rows/cols), not √max(rows, cols).
- **Token exposure (an earlier crossover):** a gradient of B tokens per step under a fixed momentum filter has a
  singular spectrum given by the filter weights when width ≫ N_cov = B S2²/S4 (8.19 B for Nesterov 0.95), not
  Marchenko-Pastur; isotropic entries do not imply an MP spectrum.
- **Muon's third cumulant:** under spatial isotropy and centred rank-one tokens the offset is
  τ_w (α + β)/√B · E[δ‖δ‖² xᵀ‖x‖²] (α + β a precomputable shape constant), a product of two vectors under
  input/backward independence. Conditional sign symmetry (δ | x) =d (−δ | x) gives zero offset at every B; marginal
  symmetry does not (exact counterexample).
- **Middle memory:** bounded non-symmetric noise has a diffusion limit when lr ∝ √(hδm), decay ∝ √(h/δm),
  1 − μ = δm, h log(1/h)/δm → 0 and ρ3 δm √D/B → 0. For the finite quintic, ε_NS ∝ σ B^−½ h^{a/2} when δm = h^a; with
  B ∝ D^b, centring requires a(1 − b) + b > ½.

## Fourth follow-up (external, 2026-10-12): Muon's spectral contract

Unverified; raw text `external/2026-10-12c:staged/results/muon_spectral_contract.txt` (commit 5f8a0494). Checked
here: the Nesterov 0.95 filter constants S2 = Σw² = 0.03039, S4 = Σw⁴ = 1.127·10⁻⁴, N_cov/B = S2²/S4 = 8.194 (weights
as in the second follow-up; the EMA's S2 = 0.02564 there is a different filter), and the γ = 0 threshold row (p = L).

- **Output action, not update size, sets the lr.** Write the step ΔW = −η s_shape U, U = Φ5(Y) the executed quintic
  output (m output rows), s_shape every storage / shape multiplier. For inputs with second moment C_in,
  E‖ΔW x‖²/m = η² s_shape² H_U/m with H_U = tr(U C_in Uᵀ), so unit output change needs η = √m /(s_shape √H_U)
  (local, one layer, one step). N5 sets ‖U‖F; H_U = Θ(N5) only when C_in is well conditioned on U's right subspace.
  Square width n, C_in normalised to trace n, N5 ∝ n^ν, H_U/N5 ∝ n^ω: exp_n η = (1 − ν − ω)/2 − exp_n s_shape.
  A failed saturated entry-RMS rule (ν < 1) therefore does not imply lr ∝ √n.
- **Same spectrum, different lr** (independent Gaussian-factor model, covariance diag(i^−α), α > 1, normalised as
  above): steep backward covariance gives η = Θ(√n), the same covariance on the input side η = Θ(1), with identical
  update singular values. Both sides summable (α_δ, α_x > 1, fixed aspect): squared singular values decay as
  k^−(α_δ + α_x − 1), entry RMS Θ(1/n), η = Θ(1).
- **Non-identifiability:** marginal covariances of x and δ do not determine N5 (an exact counterexample with
  isotropic marginals has rank one); a joint model is required. N_cov = 8.194 B/L_rep when each token gradient is
  repeated L_rep times, so N_cov is a dependence statement, not nominal B.
- **Sizes (source's numbers, independent-factor model):** at B = 10⁵, p = 10⁴, N_cov/p ≈ 82 (well sampled); the
  source's MP quadrature for white noise gives a saturated fraction 0.87 at square p = 10⁴; steep spectra leave the
  saturated branch much earlier.

## Fifth follow-up (external, 2026-10-13): Muon's local lr assumption, composition, measurement

Unverified; raw text `external/2026-10-13:staged/results/muon_local_depth.txt` (commit c2f48db9; condensed
transcription). Spot-checked: f(1), E_U and the lr table of the rank-4 frame example, and the generic sketch radii.

- **The minimal local assumption:** the aligned-polar lr η0 = √m /(s_n √tr C) moves the layer output by √κ_in,
  κ_in = H_U / tr C, so the current exponent is right iff κ_in = Θ(1) (≤ 25/16 automatically). This is weaker than
  N5/p = Θ(1): a fixed-rank update qualifies if it captures a constant fraction of input energy (finite input frame,
  mean direction); a saturated update fails if its row space misses the inputs. κ_in ∝ n^−z corrects the lr exponent
  by +z/2. C is the evaluated input law (own batch, probe batch or fresh inputs): the unit-output lr of one fixed-rank update is
  Θ(1) on its own input frame but Θ(√n) on fresh isotropic inputs.
- **Joint witness:** H_U ≥ ⟨G, U⟩F² / E‖δ‖² (Cauchy-Schwarz, any x / δ dependence, exact on the batch), so
  |⟨G, U⟩| ≥ c √(E‖δ‖² tr C) certifies κ_in ≥ c².
- **Compensation can break composition:** at unit local RMS ‖ΔW‖op² = m ‖U‖op² / H_U, which is m / stable rank on
  isotropic inputs; a √n lr for a fixed-rank update breaks bounded operator increments.
- **Network movement:** local Θ(1) needs transport along the injected directions (a readout or norm can erase them),
  bounded aggregate coherence S·C of the transported pieces, and a finite-step remainder. Depth: η_L ∝
  L^(α−(1+ω)/2)/k_L when the transported coherence grows as L^ω. First-step single-example Muon is exactly coherent
  (all layers' contributions share a sign).
- **Persistence:** κ_in survives a fixed number of steps with width-independent margins (Loewner and Frobenius
  perturbation bounds); in centred linear models training cannot create the missing capture (H_U ≤ ‖C‖op ‖U‖F²),
  nonlinear means can supply it.
- **Measurement:** reductions E_U, q_x, q_δ, ⟨G, U⟩ give (16/25)E_U ≤ N5 ≤ (9/4)E_U and ⟨G, U⟩²/q_δ ≤ H_U ≤ (25/16)q_x;
  a streaming Gaussian input sketch (O(Ndk + mdk)) estimates H_U unbiasedly with an explicit Chernoff interval; the
  input-mean term can be computed exactly. Result per layer: certified on the batch, falsified, or unresolved.

## Sixth follow-up (external, 2026-10-13): role-specific capture, depth coherence

Unverified; raw text `external/2026-10-13b:staged/results/muon_role_depth.txt` (commit 3f3e19b1; condensed
transcription).

- **Input law per role:** κ_in uses the input of the actual forward use: Q/K/V and MLP up/gate read the normalised
  residual (with gains), O reads the attention-weighted value rows (cross-head covariance, not the residual's), MLP down
  reads φ(W_gate a) ⊙ W_up a, the embedding table a one-hot (C = diag p, trace 1). Fused QKV is one jointly normalised group.
- **Positive (fixed frame):** if C ⪰ c (tr C / r) P_S and row(Y) ⊆ S, the pinned quintic gives 4 c v0²/(9r) ≤ κ_in ≤
  25/16; at step 1 row(Y) ⊆ range(X) automatically, so every nonzero first-step role is Θ(1) on a conditioned frame.
  After steps, momentum needs observability (old momentum along v, inputs along w ⊥ v: capture 0).
- **A mean is not enough:** on the RMS mean model κ = q‖Uv‖² + (1−q)/(n−1)(‖U‖F² − ‖Uv‖²); the same forward law gives
  Θ(1) with a constant backward signal and Θ(1/n) with a contrast-correlated one. Diffuse populations cap κ by
  (‖C‖op / tr C)·min(A², (25/16) rank Y), A = 3.4445⁵.
- **K is blind to a shared mean** (unrotated keys, separately orthogonalised): Σ_j δk_j = 0 by softmax shift invariance,
  so G_K v = 0 and κ_K = (1−q)/(n−1)‖U_K‖F² on the fresh law (own batch can stay Θ(1)). RoPE removes the identity; fused
  QKV can reintroduce the mean only as a functionally null key shift. V and Q have no forced cancellation.
- **Gated MLP:** for φ(t) − φ(−t) = t and symmetric inputs μ_h = ½ w_gᵀ C_x w_u; at independent init the mean fraction is
  ≈ 1/(4 v_φ r_eff) (SiLU: 0.70/r_eff, O(1/n) isotropic), or q K_φ(q)/K_φ(1) with a mean fraction q. Ungated ReLU keeps
  1/π. On a uniform RMS-sphere input a fixed number of bounded Muon steps leaves κ_down = O(log n / n).
- **Depth:** η ∝ L^(α−(1+ω)/2)/k_L; the L^(α−1) factor needs transported coherence ω = 1. Proved only for one example
  with a scalar output; a vector-output counterexample has ω = 0 with every gradient of one sign, and Nesterov can
  cancel scalar coherence at step 2.
- **Measurement:** the width slope over 256–4096 from a calibrated, mean-deflated Gaussian input sketch (sample sizes
  in the raw text).

- **Checked here** (float64; `tests/test_capture.py`, `experiments/capture_claims.py`): the mean-model identity (6)
  exactly; the K null (10) by autograd and its loss under RoPE, Q and V not cancelling; the fused Φ5 entries; the O
  share 0.64; v_φ, 0.70269 / r_eff, the q-table, ungated 0.119998, ReLU 1/π; the gated mean (17). With per-token
  RMSNorm of the mean model, fresh κ_K is 0.083, 0.021, 0.0059 at n = 64, 256, 1024 (source: 0.088, 0.020, 0.0053).
  **Refined:** (11) needs per-key factors that agree. When the fluctuation's per-token scale varies by Θ(1) (uniform in
  [0.5, 1.5]) |G_K v| / |G_K| stays ≈ 0.13 and fresh κ_K is 0.13, 0.072, 0.059, not ~1/n. Not checked: (20)-(21), the
  concentration constants, the sketch radii.

## Seventh follow-up (external, 2026-10-13): structural capture certificates

Unverified; raw text `external/2026-10-13d:staged/results/muon_graph_certificates.txt` (condensed transcription).
Notation: Y the filtered gradient, U its quintic image, f the scalar quintic composition, C the input second moment
with frame gap C ⪰ c (tr C / r) P_S (r the frame rank, 0 < c ≤ 1), b0 the fraction of ‖Y‖F² inside that frame, v0 a
lower bound on ‖Y‖F / (‖Y‖F + ε_NS), X the layer's input matrix (one column per example).

- **Certificates, not a role table:** each record names the physical group, forward use, input law and time scope,
  with premises split into derived facts, adopted models and measurements; outcomes are certified (own frame or a
  declared fresh law), structurally obstructed, or undetermined. Undetermined is necessary: two balanced binary
  tasks with the same graph, input law and backward marginals (the label read from one of two input coordinates
  carrying energy fractions q and (1−q−q0)/(n−2), q, q0 > 0, q + q0 < 1) give κ = f(1)² q versus f(1)² (1−q−q0)/(n−2).
- **Terminal rules:** frame capture κ ≥ 4 c b0 v0²/(9r) (b0 = 1 at step 1, rows in span X); joint mean dominance
  (needs the input–backward covariance, not a forward mean); null-complement obstruction κ = O(n^(ν−β)) (U null on a
  subspace, C/tr C ⪯ c+ n^−β on its complement, ‖U‖F² = O(n^ν); exponents ν, β ≥ 0).
- **Primitive facts:** RMSNorm transfers a frame gap when its gains and per-token RMS factors are bounded above and
  below, but does not preserve a context-constant projection unless the per-token RMS factors agree; softmax gives
  D_K 1 = 0 (key nullspace only for exactly context-constant projections and unrotated keys); causal attention
  multiplies the transferred gap by σ_min(A)², uniformly ≥ (e^(−2M)/S)^(2S)/S^(S−1) for a fixed sequence length S and
  logits bounded by M; gated MLPs keep a Gram gap at independent init (SiLU factor 0.2066²) even when the fresh mean
  fraction is O(1/n); fusion and tying act before the optimizer map.
- **CE depth coherence:** coherence of per-layer logit tangents d_ℓ is ‖Σ d_ℓ‖² / Σ ‖d_ℓ‖². At the first step
  d_ℓ = K_ℓ ρ with K_ℓ ⪰ 0 (ρ the logit residual); if ‖P_ℓ ρ‖ ≥ ρ* ‖ρ‖ (P_ℓ the projection onto K_ℓ's range) and
  K_ℓ's largest / smallest positive eigenvalue is ≤ Q*, then cos(ρ, d_ℓ) ≥ ρ* 2√Q*/(1+Q*), so coherence is Θ(L) when
  the ‖d_ℓ‖ are comparable; a designed CE example with same-sign updates has coherence L/(L+1).
- **Momentum persistence:** with q_s the backward RMS and d_k the paired input drift per step, an old gradient leaves
  the current frame by at most q_s Σ_{s<k≤T} d_k, so by the triangle inequality the filtered gradient's leak is at most
  C · max q · max d, C the filter's closed form at unit DC gain (claim `momentum_ledger`, any taps-plus-tails
  filter; Σ_k k |h_k| for one-signed tails; Nesterov at β = 0.95: 18.05). Capture stays ≥ 4 c v0²(1 − ℓ²)/(9r) at
  every step if C max q max d / min_t ‖Y_t‖F ≤ ℓ < 1. Input drift alone cannot suffice (a constant-input example
  zeroes the Nesterov input).

- **Proved here** (Lean, `Proofs/Capture.lean`): for `Ops.orthogonalise` at every step count, rule A with lower =
  17/25 (U^T U >= (17/25)^2 g^T g / (||g||_F + eps)^2, so 289/625 in place of 4/9) and descent <g, U> >= (17/25)
  ||g||_F^2 / (||g||_F + eps); the executed softmax's key invariance; abstractly, the ledger (26) with its uniform
  bound and the Kantorovich inequality behind (18).
- **Checked here:** in `tests/test_capture.py`, the quintic bounds (2/3) t <= f(t) <= min(A t, 5/4) by interval
  arithmetic on the executed coefficients, rule A on random frames through the executed orthogonalisation, the ledger
  (26) on random drifting frames through `Orthogonal.execute` (μ²/(1 − μ) = 18.05 from its filter) and the cone bound
  (18) (tight: Kantorovich); printed against the source by `experiments/capture_claims.py`, the causal σ_min bound (12)
  (random, ratio >= 3.5), C_L = L/(L + 1) for (22) and the sixth's Nesterov cancellation (Y = (0.057375, 0.123125),
  contributions +0.1 and -0.1); the undetermined pair (7) as arithmetic. Not checked: the float64 tables, (15), the
  channel-replication family. Used by `capture.py`.

## Eighth follow-up (external, 2026-10-13): fixed-momentum batch / duration rules

Unverified condensed transcription (`external/2026-10-13e:staged/results/b1_fixed_momentum_batch.txt`); arithmetic
checks are not retained.

- **Matching conditions:** with h = B/D, the stationary mean update b_B and integrated covariance Γ_B must keep
  η b_B / h and η² Γ_B / h fixed; for b_B ∝ B^a D^d, Γ_B ∝ B^g D^z a scalar lr exists only if 2a − g = 1 and
  2d − z = −1. Decoupled wd follows from η λ / h fixed. An update homogeneous of degree q in the gradient (its
  normaliser ε co-scaled with the filtered gradient) gives η ∝ B^((1+q)/2) D^−½ in centred weak noise (weak-force
  convention below).
- **Candidate exponents (frozen response):** these preserve the trajectory when the leading noise is θ-independent
  (no homogenisation corrector); with state-dependent coloured noise the frozen response can miss an Itô drift, so a
  rule must carry a corrector status (zero, computed, or not certified).
  - Centred weak noise, fixed filter coefficients (Muon μ, Lion β1 and β2, sign μ): η, λ ∝ √(B/D) for Muon, Lion
    and momentum sign. Muon's executed NS5 is scale-covariant (F_cε(cY) = F_ε(Y)), so with ε co-scaled it is degree
    zero even where the quintic is locally linear; the source proves its susceptibility and integrated covariance are
    nondegenerate. The D exponent needs a weak-force convention (A ∝ D^−½).
  - Signal-dominated with fixed coefficients, or horizon memory (1 − μ ∝ B/D for Muon and sign; 1 − β2 ∝ B/D with
    1 − β1 = o(√(B/D)) for Lion): η ∝ B/D, λ ∝ 1 (not Adam's √(B/D): post-filter normalisation removes the momentum
    amplitude).
  - Crossover or asymmetric noise: no scalar rule; drift and diffusion need different lr exponents (Gaussian sign at
    filtered SNR 1: 0.646 vs 0.893).
- **Centring is a separate certificate:** a bounded zero-mean asymmetric token law gives stationary mean updates in
  [−0.98, −0.68] (float64) for the three; the bias must be o(√(B/D)). N_cov alone does not certify it.
- **Muon ε** follows its storage gauge (B^−½ for fixed μ in noise-dominated training; zero needs none). With ε held
  fixed and dominant the map is linear in the gradient (degree one), a different rule.
- **The measured Adam lr exponent ≈ 0.36:** not a trajectory exponent; a one-step loss-optimal lr has exponent
  rφ(r)/(2Φ(r)−1), 0.36 at filtered SNR r ≈ 0.978, and a fixed-β Adam quadratic gives 0.352 (numerical). A true 0.36
  transfer would need b_B ∝ B^0.64 and Γ_B ∝ B^0.28 (testable).

## Ninth follow-up (external, 2026-10-13): Adam under asymmetric token noise

Unverified condensed transcription (`external/2026-10-13g:staged/results/b2_adam_asymmetric.txt`); arithmetic checks are
not retained. Notation: κ3 the standardised token third cumulant, e = ε √B / σ, h = B/D, A_D = σ a / √D the weak-force
convention, b_{0,B} the stationary mean update at zero force, J its force response, Γ the integrated covariance.

- **Fixed β is biased:** b_{0,B} = −κ3 C_skew(β1, β2, e)/√B + O(1/B) with C_skew > 0 (explicit integral; an explicit
  fourth-moment remainder, no density assumption), so lr ∝ √h needs B ≫ √D for a skewed law. At B ~ c√D the limit gets
  an extra drift −η0 κ3 C_skew / c; outside the centring regime the exponents are incompatible (2a − g = −1), so the
  compiler should report a biased drift, not pick another lr exponent. κ3 = 0 is not sufficient at finite B (a
  three-point law with κ3 = 0 gives b0 > 0.196 at B = 1). J ≥ max(β1, 2/π)/(1+e) and Γ ≥ J² > 0.
- **Slow second moment removes the obstruction:** the bias is set by the overlap of numerator and denominator memories,
  b0 ≈ −κ3 (1−β1)(1−β2) / (2(1+e)²(1−β1β2) √B), an extra factor h for hybrid (1−β2 ∝ h) and slow-both; no B ≫ √D
  condition. J → 1/(1+e), Γ → 1/(1+e)².
- **Slow momentum keeps a state:** with 1−β1 = k1 h the limit is an integrated Ornstein–Uhlenbeck momentum, not a
  parameter diffusion. For stationary momentum at zero force Var(θ_T − θ_0) = η0²/(1+e)² · [T − (1 − exp(−k1 T))/k1],
  a factor exp(1) ≈ 2.7 below the Brownian value at k1 T = 1 (checked with Adam: 0.301 vs 0.304); a zero-initialised
  momentum, as Adam starts, differs again, and bias correction leaves a factor 1 − exp(−k1 s). The shipped step's slow-class
  constant is the bias-corrected v(κ) ≥ 1 (`adam_sde_theorem.md` D3), not this value. The lr exponent stays ½.
- **Exponents (e fixed):** fixed (centring certified), hybrid and slow-both all give η, λ ∝ √(B/D), raw ε ∝ B^−½ (decay as
  (1 − ηλ)θ). A changing e needs J/√Γ fixed, which need not hold; ε-dominated (fixed raw ε) gives η ∝ B/√D.
- **Diagnostic:** split a batch into two independent halves with gradients g1, g2, set m = (g1+g2)/2, d = (g1−g2)/2,
  s_B = σ/√B, and take m′ from an independent second batch at the same parameters; then E[d²(m − m′)]/s_B³ = κ3/√B
  estimates the skew (d alone is symmetric). For iid token gradients, the raw third cumulant is proportional to B^−2,
  and normalising by s_B³ gives the B^−1/2 standardised-skew decay. Certifying the weak force at scale s_B √h needs
  ~D/B independent batches, which the source shows is unavoidable (Gaussian mean testing).

## Open

- The engine derives one rule from each parameter update's resolved transform and manifold data. Adam is slow by
  default; hybrid memory (β1 fixed, 1 − β2 ∝ B/D) is conditional on its stated joint limit in every regime.
  Fixed-memory Muon, Lion and sign remain underived unless the transform declares a centred response or the user
  states stationary mean-response and integrated-covariance scalings.
- Whether the drift-regime rule improves transfer on the shipped path; what explains γ ≈ 0.36 (measure the
  residual-weighted spectrum exponent q; check whether β was held fixed).

## Follow-up: memory class and output scale

The clock rule is per parameter group and includes a declared transform memory class. **Slow** memory scales both
`1 - beta1` and `1 - beta2` as `B/D`. **Hybrid** memory fixes beta1 and scales only `1 - beta2`; its two-moment rule
applies in every derived regime conditional on the stated joint limit. **Fixed** memory fixes both betas. Its factors
assume a stationary update offset of `O(sqrt(B/D))`, or `o(sqrt(B/D))` for the centred limit, together with nonzero
susceptibility and an integrated covariance; non-weak-force factors are undetermined unless that response is supplied.
The centred response must also hold locally at force scale `D^-1/2`: despite the CLT, lattice noise (for example,
`+/-1` tokens with odd `B`) has zero susceptibility when `B/sqrt(D) -> 0`.
For a scalar sign or Lion response, a distribution-free sufficient condition for bias at most `eps_bias` is
`2 rho3 tau_w sqrt(D) / B <= eps_bias`, where `rho3` is the standardised third absolute moment and
`tau_w = S3 / S2^(3/2)` is computed from the transform's actual momentum-filter weights. Muon's filter is its
Nesterov input, and Lion's two coefficients do not reduce to a plain EMA. Matrix-valued Muon additionally requires
control of joint third cumulants. These are stated conditions, not quantities inferred from training data. The scalar
inequality is checked only where executed betas and both `rho3` and `eps_bias` are available; otherwise it is reported
as unchecked.

For slow memory, each transform declares its output homogeneity `u_D` in the moment scales and the rule is
`lr = c h / u_D`, `weight_decay = l u_D`: an EMA has `u_D = a`, Adam has `u_D = a/b`, and a slow polar/sign transform
has `u_D = 1`. This is transform data, not an optimizer-name branch. Post-filter normalisers instead need their own
stationary averaged response and integrated covariance; Adam's centred response does not transfer, and sign updates
have zero susceptibility in the Rademacher example. Lion's direct-gradient weight, rotating frames and sphere
retraction terms remain undetermined where that response is not stated.

## External two-moment comparison (2026-10-15, unverified)

Raw source `external/2026-10-15e:staged/results/qC_batch_duration_theory.txt`, section 3. The engine matches Adam's
`lr = c h b/a`, `eps = e b`, fixed-memory normaliser `sqrt(h)`, horizon-memory normaliser `h`, and decoupled decay
`lambda ~ h/lr`; Lion needs joint, not marginal, covariance data and therefore remains underived.
Declared clocks require stated response exponents satisfying $2m-\Gamma=h$. Under the stated post-filter laws,
sub-horizon memory gives $\eta\sim\sqrt{h\delta}$ and external decay $\sqrt{h/\delta}$; longer-than-horizon
bias-corrected memory retains $\eta=h b/a$. Adam's raw-second-moment cancellation is separate.

Gradient-coupled L2 (derived here from a stated force balance; not verified externally or by experiment). Decoupled
decay $\lambda_d=c\,a/b$ over $\mathrm{lr}=c\,h\,b/a$ gives product $h$. A coupled term adds $\lambda\theta$ to the
gradient, so it enters the update as $\mathrm{lr}\,\lambda\theta/b$; balancing the mean force $a$ at the stationary
parameter scale $r$ needs $\lambda\theta\sim a$, i.e. $\lambda\sim a/r$; the engine takes $r$ as the init scale (an
assumption: no batch or duration dependence). Engine scope: slow and hybrid memory without a declared response; the
balance is stated only where the response is the engine's own, and a nonlinear fixed-memory or declared map may shift
the zero of the mean update, so those are undetermined (conservative, not derived).

## The 0.36 duration exponent: third follow-up (external, gpt-pro 2026-10-15, unverified)
Raw text `external/2026-10-15c:staged/results/q6_duration_exponent.txt` (hypotheses and discriminating measurements
there). It re-derives the cooldown formula above and adds two candidates: fast-mixing executed-update mean and
integrated-covariance scaling ($D^{-0.64}$ and $D^{-0.28}$), or a second moment lagging behind integrably decaying
gradient energy under a horizon-long $\beta_2$ with a fast $\beta_1$ ($\gamma=1-\nu/2$ for $\mathbb Eg^2\propto s^{-\nu}$,
$1<\nu<2$). Mixing the $D^{-1}$ and $D^{-1/2}$ rules, or a growing raw noise scale under well-tracked Adam, cannot give
an exponent below ½.

## Joint post-filter lr / memory clock (conditional algebra, 2026-10-15)

Write $h=B/D$, where $B$ is batch size and $D$ is duration, and let $1-\mu\asymp h^\kappa$ with
$0\leq\kappa\leq1$, where $\mu$ is filter momentum.  Let $m$ and $g$ be the assumed exponents of the
mean response and integrated covariance, and let $\eta$ be the learning-rate exponent.

**Proved.** `post_filter_moments_identity_holds` gives the complete filter-tap power sums $S_2,S_3,S_4$ and,
for positive $B$, positivity and denominator-cleared relations for $\tau_w=S_3/S_2^{3/2}$ and
$N_{\rm cov}=B S_2^2/S_4$. `post_filter_sign_response_identity_holds` proves the derivative of the analytic
Gaussian-CDF response and proves that the explicit two-point sign average is zero on $|f|<s$ and has derivative
zero at the origin. It does not identify the Gaussian expression with a probability-law expectation.

**Algebraic consequence.** Conditional on $m=(1-\kappa)/2$ and $g=-\kappa$,
`post_filter_joint_clock_algebra_identity_holds` substitutes these values into
$\eta+m-1=0$ and $2\eta+g-1=0$. It gives $\eta=(1+\kappa)/2$ and external-decay coefficient exponent
$(1-\kappa)/2$. It makes no claim about decoupled decay: that needs the product of
$\theta^+=(1-c h^{d_d}\rho)\theta$ over $D=B/h$ updates under explicit assumptions on $c$ and the schedule mass,
and that limit theorem remains open. More generally,
`post_filter_response_exponent_algebra_identity_holds` proves the same matching arithmetic from $2m-g=1$.

**Conjecture.** An executed nonlinear degree-zero post-filter normaliser has the response exponents above. The
fast-mixing diffusion for $\kappa<1$, integrated-OU endpoint for $\kappa=1$, sufficient offset and skew
conditions, and nonlinear homogenisation corrector are also conjectural. The formal results do not prove nonlinear
response scaling, homogenisation, the endpoint limit, or the corrector.

### Scalar Gaussian sign case (proved, 2026-10-22)

Let $\xi_j$ be independent $N(0,\sigma^2)$ variables, $\delta=1-\beta$, and let the stationary EMA be
$X_t=\delta\sum_{j\geq0}\beta^j(f+\xi_{t-j})$. Thus $X_t\sim N(f,s_\delta^2)$ with
$s_\delta^2=\sigma^2\delta/(2-\delta)$. For $Q(x)=\operatorname{sign}(x)$,
$E Q(X_t)=2\Phi(f/s_\delta)-1$. Its derivative at zero is
$\sqrt{2/\pi}/s_\delta=\Theta(\sigma^{-1}\delta^{-1/2})$. Under the weak-force law
$f/\sigma=\Theta(h^{1/2})$ and $\delta=\Theta(h^\kappa)$, Taylor's theorem gives the mean-response exponent
$m=(1-\kappa)/2$ when $0\leq\kappa<1$, precisely the regime where $|f|/s_\delta\to0$. At $\kappa=1$ the exact CDF
expression is order one and generally nonlinear in the limiting ratio $f/s_\delta$; the Taylor asymptotic does not
apply. For $\kappa>1$ the sign response saturates rather than following the displayed power law.

At $f=0$, the Gaussian sign identity gives
$\operatorname{Cov}(Q(X_0),Q(X_k))=(2/\pi)\arcsin(\beta^k)$. Hence the discrete integrated covariance is
$\Gamma_\delta=1+(4/\pi)\sum_{k\geq1}\arcsin((1-\delta)^k)$. With
$u=\delta k$, monotonicity and integrability of $a(u)=\arcsin(e^{-u})$ give the Riemann-sum limit
$\delta\Gamma_\delta\to(4/\pi)\int_0^\infty a(u)\,du$; the integral is finite because
$a(u)\leq(\pi/2)e^{-u}$ after splitting off a bounded neighbourhood of zero. Therefore the integrated-covariance
exponent is $g=-\kappa$. These are exact consequences of the stated Gaussian innovation law, apart from the explicit
weak-force and clock asymptotics; no fitted constant is used.

Lean already checks the finite analytic CDF derivative in `post_filter_sign_response_identity_holds`. The covariance
exponent additionally needs an infinite stationary Gaussian process, the Gaussian sign identity, and a Riemann-sum
limit, so it is a written result rather than a finite claim about the shipped transform.

Extending the result to RMS or Muon requires uniform susceptibility and covariance-kernel limits; until then, the
engine must require validated response declarations.

## Joint-transition compiler (external, gpt-pro 2026-10-15, unverified)
External, unverified (gpt-pro 2026-10-15; raw text `external/2026-10-15e:staged/results/qC_batch_duration_theory.txt`). Details
(normaliser constants, schedules, the 0.36 interventions) stay in the raw text; $h=B/D$.

**Conditional.** Hypotheses: the optimizer is one joint transition of slow and fast states sharing the gradient innovation;
the corrected process has converging drift and quadratic variation (Lindeberg, compact containment, unique martingale
problem); weak force $g=D^{-1/2}F+B^{-1/2}Z$. Then, with frozen stationary fast states, drift is $-(\eta/h)\mu$ and
diffusion $(\eta^2/h)\Gamma$; with $\eta\sim B^{r_B}D^{r_D}$, $\mu\sim B^{p_B}D^{p_D}$, $\Gamma\sim B^{q_B}D^{q_D}$ the
necessary matching is, componentwise in (B, D), $r+p=(1,-1)$ and $2r+q=(1,-1)$, so $2p-q=(1,-1)$. Matching can fail, in
which case no joint drift-diffusion scaling exists.

**Not engine rules.** Trajectory transfer and terminal-optimal targets are distinct; 0.36 belongs in a
terminal-optimality certificate until interventions identify the mechanism.

**Validation.** Replay the executed optimizer to estimate drift, response and HAC covariance, and emit
`NO_JOINT_DRIFT_DIFFUSION_SCALING` when the matching equations fail.

## Is a constant decay horizon final-loss optimal? (external, unverified)
External derivation (gpt-pro 2026-10-16; raw text
`external/2026-10-16b:staged/results/qJ_decay_horizon.txt`). This bears on todo P0.11
"Power Lines decay conflict" ([Power Lines](../papers/power_lines.md), $\tau_{\rm opt}\propto{\rm TPP}^{-0.527}$). Notation: $u=\eta\lambda N$
(decay exposure; here $\lambda$ is the decay coefficient $\lambda_{\rm wd}$), $\tau=1/u$.

**Claimed, conditional on the model (fixed $B$, $D\to\infty$; unverified).** Hypotheses: SGD on a quadratic with weight decay $\rho=\lambda_{\rm wd}$, step $\eta$ and
martingale-difference noise of variance $\sigma_i^2/B$; power-law Hessian spectrum $\lambda_i=\lambda_0i^{-p}$, initial error energy $\tfrac12\lambda e_0^2=Ai^{-q}$
with random signs (no cross term with the target), $\sigma_i^2\sim s_0^2i^{-r}$ with $r>1-p$, target energy $\tfrac12\lambda(x^*)^2\sim Ci^{-s}$ with $s>p+1$,
stable steps, a decay schedule with $f(1-t)\sim at^m$, $b=1/(m+1)$. Write $\alpha=(q-1)/p$, $\beta=\min((s-1)/p,2)$, $\nu=(p+r-1)/p$, $v=\max(b,2-\nu)$.

The proposed argument takes the mode cutoff as $i_D\asymp(\eta D)^{1/p}$. It asserts that, after optimizing the stable
step size at fixed exposure, the two terms that decide exposure have the asymptotic balance
$D^{-\alpha}u^{-\alpha}$ (unlearned initial tail) against $D^{-\beta}u^v$ (decay bias/noise), up to positive
constants and boundary logarithms. For $u\downarrow0$, equating them gives
$u^{\alpha+v}\asymp D^{-(\alpha-\beta)}$. This is an interior small-$u$ balance only for $\alpha>\beta$.
For $\alpha=\beta$ the powers of $D$ cancel and the limiting risk is a nonconstant function of $u$, whose interior
minimum is $\Theta(1)$. For $\alpha<\beta$, the optimum is in the large-$u$ region: the resolved initial component
is exponentially suppressed, so balancing $e^{-c u}$ with the $D^{-(\beta-\alpha)}$ advantage of the smoother
target gives $u=(\beta-\alpha)c^{-1}\log D+O(\log\log D)$. These steps do not yet derive the reduced risk uniformly,
check every stability boundary, or prove that the stationary balance is the global optimum. Subject to those gaps, the
claimed regimes are
- $\alpha<\beta$: optimal exposure $u^*\sim c\log D$; $\alpha=\beta$: $u^*=\Theta(1)$; $\alpha>\beta$: $u^*\sim D^{-(\alpha-\beta)/(\alpha+v)}$. So a constant horizon is optimal only at spectral matching. Example $p=2,q=4,r=0$: a finite-support
  target gives $\tau^*\sim1/\log D$, an $i^{-4}$ target $\Theta(1)$, an $i^{-3.5}$ target $\sim D^{1/12}$.
- Other regimes (source statements, narrower hypotheses). Smooth target, white noise, $p>1$: constant horizon optimal exactly at $q=2p+1$ (distributed target $p+1<s<2p+1$: at $q=s$; boundaries add logs, e.g. $s=2p+1$, $q=s$ gives $\tau^*\sim\log D$).
- A zero power exponent is not a constant horizon (the $\log$ changes the loss exponent). Zero-ending schedules do not remove decay
  bias. With a fixed parameter count (spectral gap), $\tau^*\sim D/(\log D)^{b+1}$ grows.

**Claimed exclusion within this model (unverified).** The argument says $-0.527$ is not a joint-optimal horizon exponent for any $(p,q)$: it needs polynomially growing exposure,
which the large-exposure first-order conditions exclude. Holding $\eta$ fixed, $\tau^*\sim D^{-1+(1-b)/(\beta+\kappa)}$ ($\kappa=v-b$) can equal $D^{-0.527}$ (linear schedule,
$p=2$, $q=s=3.02$, $r=1.9058\ldots$), but optimising $\eta$ jointly in the same example gives $\tau^*=\Theta(1)$.

**Conditional / caveats.** The source reads Power Lines as fitting $\lambda$ at a per-model lr (AdamW, linear schedule with warmup), not a joint
optimum. In the literal model $\|x^*\|$ does not fix the target spectrum or alignment, and the joint infimum can be zero without a minimizer
(finite-time bias cancellation). A quadratic-model result, not an LLM measurement.

**Numerical probe (exploratory, finite-range only).** `tools/verify_power_lines_decay.py` uses the
exact per-mode mean/variance recursion, not a fitted engine rule, with bounded multi-start optimization and independent
optimization at two truncations. Measured interval slopes over four durations (D = 256..2048): exposure $+0.103$
($\alpha<\beta$), $-0.009$ ($\alpha=\beta$), $-0.062$ ($\alpha>\beta$); fixed-$\eta$ horizon $-0.5274$ (D = 2048..16384),
in agreement with $-0.527$. No conclusion about the claimed asymptotics follows.

## Open work (from todo P1.7)

### P1.7 Duration exponent gamma
Rerun 2026-11-07 (task 93; findings 2026-11-07 'The duration exponent 0.36 is a finite-range slope...'): the slope is
finite-range and width-dependent on a flat lr basin. p23 (unverified) is tested on its own table:
- cap (Cor. 4.1/4.2): the edge ratio η·S_pre/b nears 1 only at short T, one octave above the optimum, but the local
  slope beyond the 1k–4k plateau is 0.10 [−0.31, 0.85] (8k→32k), not a settled ½;
- spectrum endpoint (Theorem 5): linear / constant slopes (0.41 / 0.57) match 35/83 / 59/107, but the residual-weighted
  q measured two ways is ≈ 0.1–0.3, not 59/48, so Theorem 5 would predict a negative cosine γ;
- betas were fixed at (0.9, 0.99) (short memory), so the horizon-long β2 route (γ = 1 − ν/2) does not apply.
Engine: the SDE duration / batch lr rules state `sde.OPTIMUM_TRANSFER` (p23 Theorem 7: uniform terminal-risk
approximation with a margin; cheapest certificate: optima within a factor 1 + δ of η0 at K1 < K2 bound the slope error
by 2 log(1 + δ)/log(K2/K1)). Theorem 5's exponent needs q, a property of the data and loss, not of the graph: the engine
could take it only as a stated input with the schedule endpoint order p derived from the schedule; none is added.
Open:
- what sets the slope's width dependence (0.36 at d_model 32, 0.17 at 64) and the 4k→8k drop; a model of the flat
  basin's optimum (risk curvature in log η is tiny, so Theorem 7's margin m is small and ε_K must be too);
- the certificate itself: measure ε_K / m at two horizons (needs a risk model, not a fit);
- the slow optimisation mode's dependence on lr and T (it biases per-seed optima);
- γ is a probe-measured input (todo P2.12, `probe_inputs.md`).
