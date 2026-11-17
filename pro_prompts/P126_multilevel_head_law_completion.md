# Completing the unbiased multilevel estimator of head-law expectations through depth: discontinuous sample maps, the forward/adjoint chain, singular token covariances, a second-order closure, and mean-field particles

## What this is for

I'm building a scaling engine. It derives, from a network's computation graph, the per-parameter rules that make hyperparameters transfer across width, depth, batch size and training length. It works in the infinite-width limit with Tensor Programs and never fits constants. To transfer a learning rate between architectures (a dense transformer to 3:1 hybrids with gated-delta-rule (GDN) or KDA blocks, at vocabulary K = 50304, under Adam), it computes κ_h = E b_h / E a_h per parameter group. This is the curvature over the gain of the held-out loss along the first step, in the width limit.

At fixed head dimension, the layer covariances that κ needs are nonlinear in other blocks' head-law expectations. The engine will estimate them with an **antithetic randomised multilevel (Rhee–Glynn) estimator**, which is unbiased with finite variance. This prompt asks for the five pieces that are still missing for that estimator to cover every case the engine meets, with constants informative at the engine's scale. The results will be implemented and later formalised in Lean 4 + Mathlib.

Please give the complete theory and construction, as far as it goes. Be ambitious: prove general theorems, give algorithms with their costs, and go beyond the targets where the mathematics leads. **Constants must be informative at practical sizes.** The previous round's level-moment constant was valid but vacuous: 1.15·10⁷ on a 2×2 toy whose measured value is 0.036, and 10²⁴–10¹³² at engine scale. Where a worst-case constant is unavoidably vacuous, give instead a computable a-posteriori certificate, or a bound in terms of quantities the engine can estimate. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.

## Setting

**Network.**
- Pre-norm residual transformer: x^{ℓ+1} = x^ℓ + α F_ℓ(N(x^ℓ)), where N = RMSNorm_ε (ε > 0).
- A final RMSNorm, then logits f = R·N(x^L), with R i.i.d. N(0, 1/n²).
- Width n → ∞, with H = n/d_h heads and d_h fixed (8 at the demo).
- Batch B and sequence length T are fixed: M = B·T positions (tiny models T = 32, B = 4; demo T = 256, B = 2). Depth L is 4 (tiny) or 12 (demo, 3:1 hybrids).

**Attention.** Causal softmax of ⟨q_t, k_u⟩/d_h, with q, k, v ~ N(0, C^ℓ) per head after the normaliser.

**GDN/KDA.**
- The delta-rule scan S_t = α_t S_{t−1}(I − β_t k_tk_tᵀ) + β_t v_tk_tᵀ, with o_t = S_tq_t.
- q and k are L2-normalised with a clamp, q/max(‖q‖, c).
- β = sigmoid(linear); α_t is a decay gate, per head or per channel.

**Covariance-state recursions.**
- Forward: C^{ℓ+1} = C^ℓ + α² E_head[h_ℓ(C^ℓ, Z)].
- Adjoint: P^ℓ = 𝒜_ℓ(C^ℓ)*[P^{ℓ+1}], linear in P, with its sample map's C-derivative proportional to P.
- The engine's functionals are smooth functions of (C^L, P^0..P^L).

## Known results (refereed and executed; quote freely)

1. **Moment bounds for attention.** Explicit fourth-moment and derivative-moment bounds hold for attention's sample map (unbounded Gaussian values). They are nearly tight: adversarial search reaches 0.77 and 0.91 of the first two derivative bounds.
2. **The antithetic multilevel theorem.** With fresh samples per stage, population derivative bounds and a first-derivative L² moment of the sample map give level second moments E Δ_N² ≤ D²N⁻². In a depth-3 toy the measured slope is −1.98; with independent coarse paths it is −1.00. The randomised estimator is unbiased (z = −0.45), and always running level 0 cuts variance × work from 1.22 to 0.12. The constant D is vacuous at engine scale.
3. **The GDN clamp.**
   - No smooth exact-in-law replacement exists under the derivative-moment bounds.
   - The forward clamp is Lipschitz, so its level variance falls like N⁻² (slope −2.01).
   - The clamp's Jacobian, which enters backward and curvature integrands, gives N^{−3/2} numerically (slope −1.49), still enough for finite variance and finite expected cost (unbiased, z = −0.09). That rate is not proved.
4. **The pure 1/V expansion.** With fresh samples per stage, a pure 1/V expansion holds through fixed depth, with V⁻² and V⁻³ certificates. Three-width Richardson bias then decays like V⁻³.
5. **Score-scale expansion.** At d = 8, with T = 8 and 32, the value-integrated attention covariance satisfies (Ω_θ − Ω₀)/θ² = 0.0128 at θ = 0.1 and 0.3, and 0.0120 at θ = 1, so the θ⁴ term is about 6% at θ = 1. The existing remainder bound is 160× too loose.
6. **Real token data breaks C ⪰ c₀I.**
   - Sequences sharing a prefix (e.g. a BOS token) give identical covariance rows at every depth, so these must be quotiented out structurally.
   - A token repeated at different positions makes the input Gram singular. The first block cures this empirically (λ_min 0 → 0.05).

## Targets

1. **Discontinuous sample maps.**
   - Stages are x_{j+1} = (1/N)Σ_i f_j(x_j, Z_{j,i}) with fresh i.i.d. Z. The population maps μ_j are C² with ‖Dμ‖ ≤ L and ‖D²μ‖ ≤ H. The sample map is only L²-Hölder-½: ‖f(x,Z) − f(y,Z) − μ(x) + μ(y)‖_{L²} ≤ w‖x − y‖^{½}. For example, f contains 1{‖q(x,Z)‖ > c}, with the crossing variable's density bounded by ϱ, and fourth moments are bounded by m.
   - Prove E Δ_N² ≤ D²N^{−3/2} for the split antithetic difference through J stages, with an explicit recursion for D.
   - Give the optimal level law p_k, the variance and the expected cost of the randomised unbiased estimator.
   - Give the explicit w for the clamp Jacobian with Gaussian q ~ N(0, A(C)A(C)ᵀ).
2. **The joint forward/adjoint chain.**
   - Prove L⁴/L² bounds for the joint sample map on {C ⪰ c₀I} × {‖P‖ ≤ ρ}.
   - Give a certified ρ for the population trajectory from the final-norm boundary condition. Alternatively, prove the antithetic recursion for the augmented state (C, P) without localisation, via moment bounds for the products.
   - Then give the variance and cost of the multilevel estimator of the engine's functionals of (C^L, P^0..P^L).
3. **Singular input covariance.**
   - C⁰ is the token-identity Gram, singular whenever a token repeats, on the quotient by identical prefixes.
   - The first block's empirical output is C¹_N = C⁰ + α²(1/N)Σ_i h_i, with each h_i = O_iO_iᵀ/d of rank ≤ d.
   - Give conditions (for example N·d ≥ M + 2p) and explicit bounds for E λ_min(C¹_N)^{−p}.
   - Then give the version of the multilevel theorem that needs only these negative moments in place of C ⪰ c₀I.
   - Also give the population analogue: when is λ_min(C¹) > 0, and by how much, as a function of the token pattern?
4. **A second-order deterministic closure in the score scale.**
   - Write Ω_θ = E[P_θ R P_θᵀ] with scores θ·q·k/d. Give Ω₂ = ½∂²_θΩ|₀ in closed form by Wick contraction.
   - Give a certified bound on Ω_θ − Ω₀ − θ²Ω₂ using fourth moments of the score maxima, informative at θ ≤ 1.
   - Give the first-order term of the W_q/W_k tangent, whose gain vanishes at θ = 0.
   - Say how far in depth and θ this deterministic closure certifies κ to a given tolerance. Where it does, no sampling is needed.
5. **Mean-field particles.**
   - In the engine's current limit model, each width coordinate is a particle whose state carries across depth, and each layer reads only empirical moments of all particles. This differs from fresh samples per stage.
   - Prove or refute E F(empirical law at depth L) = F(limit) + c₁/V + c₂/V² + O(V⁻³), with the remainder in terms of derivative bounds of the layer maps.
   - Give the condition under which a V/2, V, 2V Richardson combination is certified.
   - Give the multilevel analogue (coupling coarse and fine particle systems), with its variance rate.
6. **The engine rule.** For each group (attention W_q, W_k, W_v, W_o; GDN/KDA projections, gates, conv, W_o, output gate) and optimizer (SGD, damped Adam, sign), state:
   - what the multilevel estimator covers unbiasedly;
   - what it costs at the tiny models and at the demo with R = 32;
   - which hypotheses the engine can check on the user's model;
   - what must stay stated.
