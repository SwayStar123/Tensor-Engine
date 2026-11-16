# How Muon's learning rate should scale with batch size and training length: the complete theory, including momentum and the Newton–Schulz nonlinearity

## What this is for

I'm building a scaling engine that derives, from a network's computation graph and its optimizer, the per-parameter rules (init scale, learning-rate multiplier, Adam ε, weight decay, and so on) that make hyperparameters transfer across width, depth, batch size B and training duration D (tokens). For batch and duration it uses an SDE (diffusion) argument. For a scale-invariant update map u = Ψ(gradient), the noise-dominated regime gives lr ∝ √(B/D) along an iso-horizon family, and the mean-dominated regime gives lr ∝ B/D. The SDE argument needs the map's **mean linear response** to gradient noise to be well behaved.

For Muon (orthogonalised momentum, Newton–Schulz quintic) and HyperP (a normalised step on a sphere), the engine currently derives lr ∝ √(B/D) under a stated premise: the quintic's mean susceptibility is positive definite. The default Muon preset, Nesterov momentum 0.95, measurably departs from that rule. I need the complete theory of what the rule actually is, when it holds, and what the engine should check on a user's model. The result is implemented in the engine and later formalised in Lean 4 + Mathlib.

Please give the complete theory, as far as it goes. Be ambitious: prove general theorems with explicit constants and give computable criteria, not only examples, and go beyond the targets where the mathematics leads. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample (with rigorous enclosures where possible) and the strongest true replacement. Write everything in your reply; don't put proofs in attached files.

## Setting

- **The Newton–Schulz map.**
  - p(t) = 3.4445t − 4.7750t³ + 2.0315t⁵ (exact decimals), and q = p∘p∘p∘p∘p.
  - For G ∈ ℝ^{m×n} with thin SVD U diag(s) Vᵀ and ε ≥ 0, Φ_ε(G) = U diag(q(s_i/(‖G‖_F + ε))) Vᵀ.
  - If m > n, iterate on Gᵀ and transpose back.
  - Φ is odd, bi-orthogonally equivariant, and 0-homogeneous with ε co-scaled.
- **Susceptibility.** For G ~ N(0, Σ) on ℝ^{mn}, J_{Σ,ε} = d/dμ E[Φ_ε(μ + G)] at μ = 0. "Positive" means sym J ≻ 0.
- **Muon.** The update is x_{t+1} = x_t − η Φ(u_t), where u_t is Nesterov momentum of the minibatch gradients:
  - m_t = βm_{t−1} + g_t;
  - u_t = (1+β)g_t + β² m_{t−1}, i.e. filter weights w₀ = 1+β and w_j = β^{j+1};
  - c = Σw and v = Σw² (stationary values; finite-t values c_t, v_t with startup).
  - Minibatch gradients are g_t = ∇f(x_t) + ξ_t, with Cov ξ ∝ 1/B.
- **The protocol.** Along B → λB, K_steps → K/λ (total tokens fixed, or D varied at fixed B), the learning rate that minimises the final loss scales as η* ∝ B^{s_B} D^{s_D}. The engine claims s = ±½ in the noise-dominated regime. The standard test problem is a frozen quadratic, f(x) = ½xᵀHx with H isotropic or with a spectrum, at 8×8 or larger matrices.

## What is known (refereed; you may quote these)

1. **The quintic's band.**
   - p keeps [0, 5/4] invariant; q ≤ min(5/4, a⁵t) with a⁵ = q′(0) ≈ 484.9.
   - q(t) ∈ [17/25, 121/100] on [1/500, 1], and q(t) ≥ (17/25)t on [0, 1].
   - ‖Φ‖_op ≤ 121/100.
   - q is not monotone: q′(1/160) < 0, q′(1/2) ≈ −5.44, q′(1/√2) ≈ −1.88, q′(1) = −1.029.
   - Pointwise descent: ⟨G, Φ(G)⟩ ≥ (17/25)‖G‖_F²/(‖G‖_F + ε).
2. **No monotone band.** At ε = 0 the symmetric diagonal Jacobian block (1/R)[D − ½(Dttᵀ + ttᵀD)] is indefinite iff q′ is non-constant on the positive t_i. At ε > 0 it is PSD iff α(1+√(μν)) ≤ 2, so the linear branch ‖G‖ ≪ ε is monotone. There is no open PSD set at ε = 0 for h = min(m, n) ≥ 2; every rank-one G is PSD.
3. **Positivity proved.**
   - Isotropic noise: J = jI by Schur, with mn·j·v = E⟨G, Φ(G)⟩ > 0 (the trace bound is checked in Lean).
   - Vectors, h = 1, any Σ and any ε: λ_min ≥ c₀/(√(S + 2λ₊) + ε).
   - One-sided Kronecker Σ = A⊗I or I⊗C, any condition number κ and any ε, with explicit bounds.
   - Near isotropy: ‖Σ/v − I‖_F ≤ ¼ suffices for 2 ≤ h ≤ 1000 at ε = 0. Very loose: the least eigenvalue there is 0.84, the same as at isotropy.
   - Large ε: ε ≥ 310·√(E‖G‖²) gives J ≻ 0 for every law.
   - The exact polar factor UVᵀ has J^P ≻ 0 for every Σ ≻ 0.
4. **Positivity fails.**
   - A rigorous 2×2 counterexample at condition number 1000 with signature (2, 2): Σ_δ = ½vec(I)vec(I)ᵀ + δI, j₊ ∈ [−0.17172, −0.031784]. The sign change is at κ ≈ 846 at ε = 0.
   - **Generic low rank:** at ε = 0, a rank-k law vec G = Fw gives J = E[1/χ_k]·E_ŵ[DΦ(Fŵ)]. Random rank-2 F is indefinite at every shape tested (least eigenvalue −0.3 to −13.5 in rms units at 4×4..16×16); rank 8 and 31 read positive. Near generic rank-one rays J is indefinite with a log(1/δ) divergence. So positivity needs effective rank, not a bounded condition number.
   - **Damping is non-monotone:** on Σ_δ the sign change moves from κ ≈ 846 at ε₀ = 0 to κ ≈ 20–25 at ε₀ ≈ 0.5, and positivity returns at ε₀ = 1.
   - **Quaternion subspace at 4×4** (every nonzero element a scaled orthogonal matrix): negative at κ ≈ 101. The same mechanism (equal singular values where q′(1/√h) < 0) exists at 2298 of the h ≤ 4096, including h = 512 and 768.
   - **Independent entries and two-sided Kronecker are refuted.**
     - A 513×513 independent-entry array has j₁₁ = −0.00231 ± 0.00012 (an exact-integer certificate exists).
     - A **separable** array V = a cᵀ at 1001×1001, with condition number 37.6 on each side, has j₀₀ = −0.112 ± 0.019; its large-d limit is −0.152. By bi-orthogonal equivariance this covers K-FAC's A⊗C.
     - The mechanism: when many entries feed two "arms", their two singular values concentrate where h(u) = √u·q(√u) decreases, and h′ < 0 on 11 separate intervals of t in (0, 1]. The participation ratio there is about 10³, so effective rank is a risk flag, not a test.
   - **Gaussian F of rank k** (five shapes):
     - k = 2: indefinite in 34/34 draws;
     - k = 3: indefinite in 13/34;
     - k ≥ 4: positive in all 154.

     The ray-average limit is reached only when the full-rank floor is ≲ 10⁻⁴ of the signal rms.
   - **Damped rank-2 limit:** negative windows at ε₀ ∈ (0, 0.011), (0.21, 0.71), (2.36, 10.7) and (48.3, 66.7), so there are 7 sign changes. ε₀ ≥ 301 is the only universal positivity rule.
   - **Certificates.** A covariance-dependent certificate built on an exact one-SVD operator for sym DΦ is sound, but it never concludes at a feasible budget: about 6·10⁷ samples for a positive 64×64 case, against margins of 0.7–10. The engine therefore plans a **numerical** estimate instead: Lanczos on E DΦ_ε under FFᵀ + λP at the executed ε, with split-half errors, reporting any negative direction. It costs about 37 CPU-minutes per layer shape at 1000×1000.
5. **Linear filters (proved).** For any linear filter with c = Σw and v = Σw², the susceptibility of Φ applied to the filtered gradient is (c/√v)·J_{Σ, ε/√v}. Nesterov at β = 0.95 has c/√v ≈ 5.49 (59-step window), 5.74 stationary; at β = 0.5 it is 1.31.
6. **Cubic and window.**
   - Mean response L(a) = 1 − κ₃a² + …. On an 8×8 isotropic law the measured 10% window is ρs ≤ 0.465 (ρ = c/√v, s the signal-to-noise ratio); for a rank-one signal direction it is 0.206 (a 4.8× larger cubic term). The proved bound certifies only 0.0122.
   - k(u) = ⟨E[Φ(G)(ℓ³ − 3ℓ)], u⟩/(6j) with ℓ = ⟨u, G⟩ gives −0.0082 for Gaussian u and −0.0391 for rank-one u at 8×8, and −1/20 exactly at 1×8.
   - Drift: a linearly drifting mean gives F(ρ(μ − τd)) with τ = β²/(1−β).
7. **The measured slope at β = 0.95** (ratio 0.1, 8×8 frozen quadratic, shipped optimizer, paired seeds). It splits into two parts:
   - **An exact linear lag/startup term** from the filter's linear recursion, with no Monte Carlo: 0.699, 0.517, 0.490 and 0.494 at K₀ = 128, 512, 2048 and 8192. It tends to ½ once K_min(1−β) ≳ 6.
   - **A nonlinear excess Δ_NL that does not decay with K:** +0.013, +0.071, +0.067 and +0.079 ± 0.02 (Muon minus a linear surrogate with the same filter). At β = 0.5, Δ_NL ≤ 0.03.
   - **A mean-only account (F(ρμ̄) at the run's filtered SNR) explains part of it:** +0.037 of +0.071 at K₀ = 512 and +0.061 of +0.067 at 2048. Adding the matching drop in update noise V(a) overshoots.
   - **Δ_NL is not a function of ρs alone.**
   - **The iid-gradient premise is false in training:** μ_{t−j} = Hx_{t−j} is correlated with the noise in the same filter window. The run-mean ρs splits into mean path / self-induced fluctuation as 0.30 / 0.16 at K₀ = 512 and 0.48 / 0.20 at 2048.
8. **The engine's current check** estimates Σ from 32 minibatch gradients at the base shape (rank ≤ 31). It probes J along single rays and on a random subspace. It confirmed a false premise on a 24×24 planted bad law.

## Targets

1. **Where the premise holds.**
   - Find the largest condition number K* such that two-sided Kronecker A⊗C with κ(A), κ(C) ≤ K* gives J ≻ 0 at every shape and ε. The numerics give K* < 37.6.
   - Characterise the separable "two-arm" failure exactly: which variance profiles a cᵀ fail, and how the answer depends on the decreasing intervals of h(u) = √u·q(√u).
   - Prove the Gaussian-F rank threshold: k = 2 indefinite, k ≥ 4 positive with high probability. Explain k = 3, and give how the threshold depends on shape.
   - Give the exact sign pattern of the damped rank-2 limit in ε₀, and the sharp universal ε₀*, which is below 301.
   - Then say which gradient laws real transformer layers produce at init and early training: are they in the positive region?
2. **A check computable at scale.**
   - Give a certificate for λ_min(sym J) > 0 that concludes at N ≲ 10³ samples for d = mn = 10⁶ when the true margin is O(1) in rms units. For example, use only lower operator bounds and drop the large positive eigenvalues. Otherwise prove a sample-complexity lower bound showing it is impossible.
   - If no certificate is feasible, give the best numerical estimator (variance, bias and the number of Lanczos steps), and what the engine must estimate from a user's gradients (dominant subspace, floor, damping), with the sample counts.
3. **The batch/duration exponent, beyond linear response.**
   - On the noisy quadratic with the Nesterov filter, derive d log η*/d log B = ½ + Δ: the exact linear lag term, as an asymptotic expansion in 1/(K₀(1−β)) with a rigorous bound, plus the nonlinear term from both the mean and the noise response of Φ. Give Δ as an explicit functional of the trajectory's filtered SNR (including the self-induced part, in closed form at stationarity) and of the signal direction's spectrum.
   - Decide whether Δ tends to a nonzero constant as K → ∞ at fixed starting SNR. Explain the measured +0.07 at β = 0.95, and its absence at β = 0.5.
   - Give the condition, on β, the filtered SNR and the spectrum, under which |Δ| ≤ θ, in a form the engine can compute.
4. **The rule to ship.** State the corrected batch/duration rule for Muon and for HyperP's normalised sphere step (lr exponents in B and D, and how the momentum and Adam-ε clocks scale), with its hypotheses as checkable conditions. If the honest answer is "√(B/D) plus a derived correction", give the correction. If it is "a different exponent in a stated regime", give the exponent.
5. **Generalise** to any odd, equivariant, 0-homogeneous spectral map Ψ = U r(s/‖s‖) Vᵀ: which properties of r decide positivity and the size of Δ, and how the answer changes for exact polar (r ≡ 1), for the cubic Newton–Schulz, and for the quintic with other coefficients.
