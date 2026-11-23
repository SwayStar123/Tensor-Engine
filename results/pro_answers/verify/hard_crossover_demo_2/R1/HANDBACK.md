# R1 / O1 hand-back: the loss-optimal base lr under sign-type updates with feedback, and its width drift

Work dir: `<scratch>/work2/R1` (`DETAILS.md`, `core.py`, scripts, `.out` logs). Nothing fitted. Drift = octaves of optimum base lr per width doubling, positive = rises. Bracketed digits are standard errors in the last places.

## 0. Result

1. A closed recursion (NSR, §1) gives the final-loss optimum of SGD, sign descent and Adam on linear reads with a sample Gram. It reproduces the referee toys' drifts in sign and size, and 10 of 15 new toys within ~2 SE.
2. F and Q are not the law. Under the premise that makes h exist (Gaussian-coordinate features, M1), the T-step optimum reads the curvature of the slowest loaded modes of the sample Gram. That curvature moves with width at first order, √(N/n); the 1+h/n factor of F and Q is second order.
3. No functional of the step-1 statistics determines the drift. A counterexample pair with matching (ρ², P_x, P_Ḡ, h(1), n, T) drifts −0.75 against +0.05.
4. At demo shapes the sign depends on whether the loaded modes are resolved at width n: resolved gives ≤ 0 (three demo-shape simulations: secant −0.072 to −0.078), unresolved gives > 0 (up to +1). The registration stays `undetermined`. Round 1's interval [0, +0.17] should not be registered as the prediction.

## 1. The functional (NSR)

**Class.** m iid rows, W (m×n) from 0, atoms v with law p, features x_v, residual r = WXᵀ − A, L = (1/2m)Σ_v p_v|r_v|². Batch: counts c ~ Mult(P, p), label noise τ. Step: W −= (η₀ s_t/n)·u_t.

**Function space [proved algebra].** With r̃ = rD^{1/2}, M_n = D^{1/2}XXᵀD^{1/2}/n = QΛQᵀ and z = r̃Q: L = |z|²/2m. With e_k = E z_k²:
- signal power per entry S = Σλ_k e_k;
- noise power N = Σλ_k N_k, N_k = (τ² + Σ_v q_vk² ρ_v/p_v − e_k)/P;
- ρ² = S/N; 1/P_Ḡ + 1/n = Σλ²e/Σλe; 1/P_x + 1/n = Σλ²/(Σλ)².

So round 1's kernel numbers are the 0th–2nd moments of the joint spectral measure (λ_k, e_k).

**Closure [heuristic].** Entries of G are exchangeable and Gaussian; cross-mode correlations are dropped; the entrywise map is replaced by its Bussgang form u = (c_s Ḡ + c_n Noise)/σ_N + ν ξ, ξ white in weight space.
- SGD: c = 1, ν = 0.
- sign: c = √(2/π)/√(1+ρ²), ν² = 1 − 2/π.
- Adam: gains κ·E(1+r²)^{-3/2} on the signal that persists over the momentum window and κ·E(1+r²)^{-1/2} on fresh parts, with κ = 0.985347 and white long-run variance from c₂ = 0.979326 (round-1 quadratures). Momentum is exact per mode.

**Recursion.** Per mode, second moments of (z, EMA z, EMA noise):
z_k ← z_k − a s_t λ_k (g_s μ̂ᶻ_k + g_n μ̂ᵉ_k) + white of variance a² s_t² ν² λ_k/n, with g = c/√N_t.
L_T(a) = ½Σ_k e_k(T); η₀* = argmin.

**What one step reads [proved inside the closure].**
E ΔL = −a s g_s Σλe + ½a²s²[g_s² Σλ²e + g_n² Σλ²N + ν² Σλ/n].
- The aligned gain reads the first moment (trace, no crossover; this is T3.0).
- The curvature cost reads the second moments and ν²/n; that is the fresh action with its 1+h/n.
- The per-step-greedy optimum is Q.
- Over T steps the fast modes deplete first, so L_T reads the whole measure: Σ e_k(0)·exp(−2aλ_kΓ_T) + floor, Γ_T = Σ s_t g_t.

**Width enters in three places only:** the spectrum Λ_n, the white term ν²/n, and e_k(0; n).
- Under M1, Λ_n is the generalised Marchenko–Pastur law of the population spectrum.
- A cluster of N_c near-degenerate modes spreads to (1 ± √(N_c/n))².
- Population modes beyond rank ~n are unresolved, with sample curvature (tail mass)/n.

## 2. Checks [numerical]

**Loss curve.** NSR/simulation loss ratio over lr 2⁻⁶..2⁷ (V = 128, n = 256): SGD 0.956–1.005, sign 0.957–1.005, Adam 1.001–1.104.

**Referee toys (REF_T2).** NSR uses feature draws independent of the referee's. Drift per doubling:

| toy | referee | NSR | F |
|---|---|---|---|
| gaussA Adam, 128→2048 | −1.163 −0.859 −0.447 −0.238 | −1.062 −0.867 −0.398 −0.189 | +0.21 … +0.041 |
| gaussA SGD | −1.276 −0.870 −0.469 −0.226 | −1.189 −0.899 −0.429 −0.205 | |
| gaussA T=512 Adam | −0.911 −0.451 −0.289 | −0.979 −0.420 −0.223 | |
| teacher Adam, 64→1024 | +0.875 +1.015 +0.722 +0.315 | +0.959 +0.980 +0.737 +0.333 | +0.17 … +0.03 |
| teacher SGD | +1.154 +1.083 | +1.141 +1.082 | |
| orth Adam | −0.026 −0.006 −0.005 | +0.001 0.000 0.000 | |

Absolute optima agree within 0.02–0.14 octaves.

**New toys.** 8 seeds, paired SE, widths 64→128→256→512:

| toy | measured | NSR |
|---|---|---|
| A1 unif V32, sign | −0.813(44) −0.403(17) −0.211(12) | −0.884 −0.434 −0.176 |
| A2 same, τ=4 | −0.441(20) −0.271(14) −0.142(11) | −0.437 −0.277 −0.128 |
| A3 unif V32, Adam, τ=.1, T=256 | −0.802(57) −0.351(23) −0.153(13) | −0.928 −0.361 −0.163 |
| B1 Zipf V512, sign | +0.883(45) +0.896(52) +0.581(26) | +0.971 +0.795 +0.605 |
| B2 same, Adam | +1.089(35) +1.209(36) +0.659(29) | +1.138 +1.056 +0.695 |
| B3 same, SGD | +1.157(38) +1.253(32) +0.690(24) | +1.231 +1.149 +0.750 |
| C1 Zipf + spike .3 + shared target, Adam, T=256 | +1.193(69) +1.006(74) +0.502(79) | +1.131 +1.117 +0.709 |
| D1 Zipf V2048, Adam | +0.962(30) +0.991(20) +1.031(39) | +1.060 +0.956 +1.060 |
| E1 unif V256, sign, T=32 | +1.249(60) +1.130(71) +0.339(48) | +1.224 +1.079 +0.365 |
| E2 unif V256, Adam, constant lr | +1.328(14) +1.188(14) **−0.127(19)** | +1.284 +1.188 −0.081 |
| F1 teacher V2048, sign | +0.861(42) +0.833(33) +0.613(32) | +0.929 +0.878 +0.595 |
| G1 orthogonal V64, sign | +0.033(5) +0.008(4) +0.016(5) | +0.031 +0.016 +0.008 |

E2's sign flips at n = V, and NSR tracks it.

**Failures.**
- C2 (spike .5, V64, sign): measured +0.120(34) at n = V, NSR +0.358; the later doublings agree.
- D2 (Zipf 1.5, sign, τ=.3): measured +0.222(59) +0.113(40) +0.123(17), NSR +0.449 +0.238 +0.258. Sign right, size 2× off.
- G2 (orthogonal, Adam): measured −0.068(10) −0.033(7) −0.024(8), NSR 0.000. An O(N/n) negative term is missed.
- Three-mode targets (pair II B): NSR off by 0.1–0.3.
- Softmax heads (Vin = 64): the row-wise local-quadratic NSR gives the wrong sign.
  - V_out=16 sign: measured −0.103(14) −0.098(49) −0.134(43), predicted +0.51 +0.32 +0.19.
  - V_out=16 Adam: measured −0.279(27) −0.207(41) −0.184(39).
  - V_out=1024 sign, n 32→256: measured +0.343(150) −0.092(90) −0.181(43).

**Regime boundary.** NSR needs many loaded modes (few modes with sign break the self-averaging of the row normaliser), n ≠ V, and a quadratic loss. No softmax functional is claimed.

## 3. Drift law and mechanism

**Decomposition [heuristic].** From the reduced functional (no memory, constant g), with κ_k = 2aΓ_Tλ_k and w_k = κ_k e_k e^{−κ_k}:

drift = −[⟨(κ−1)δ⟩_w + f_n − ⟨φ⟩_w]/⟨κ⟩_w

where δ_k = dlogλ_k/dlog n, φ_k = dlog e_k(0)/dlog n, and f_n = dlog floor/dlog n.

Check against NSR (SGD, formula/NSR): −0.747/−0.910, −0.349/−0.450, −0.169/−0.247 at T=128; −0.975/−1.019, −0.461/−0.499, −0.229/−0.269 at T=512. ⟨κ⟩ = 2.9–6.5. The formula carries 65–95% of the drift.

- **Spectral term.** The optimum reads the width slope of the curvature of the marginal modes (the slowest loaded modes at the horizon).
  - Resolved cluster: δ > 0 at its lower edge, so drift < 0, measured at 0.4–0.65 of dlog₂(1−√(N_c/n))².
  - Unresolved tail: δ ≈ −1, so drift up to about +1.
- **Floor term.** This is the only F-like term: +h′/((n+h′)⟨κ⟩), with h′ = (π/2−1)·N_eq for sign and 0.0087·N_eq for Adam(0.9, 0.95). N_eq is a rank count, not a participation ratio. G1 isolates it: measured secant +0.019(2), NSR +0.019, F +0.16.
- **Failed candidate [numerical].** "Drift = width slope of the late population gradient's Rayleigh share (P_Ḡ at the horizon), read at each width's optimum": correlation −0.15 and sign agreement 0.41 over 27 doublings (`marg.out`).

**Why the referee toys misbehaved.**
- gaussA (V ≤ n): the lower MP edge rises with n. This is first order in √(V/n) against F's second order, hence −0.24 against +0.041 (6×).
- teacher (V > n): n loaded modes share a fixed trace, so the marginal curvature goes like 1/n and the drift is about +1.
- orthogonal: Λ_n is width-free and only the floor term is left.
- SGD shows the same because the spectrum carries the width dependence, not the entrywise map.
- REF_T3's toy (trained hidden matrix, relu, softmax) is outside the class and was not recomputed. Its signs follow the resolution rule [heuristic]: V=4096 > n positive throughout; V=16 positive only while n < Vin = 64.

## 4. Step-1 statistics do not determine the drift [numerical counterexample]

**Pair II.** Uniform V=64, same features and noise, T=128.
- A: flat mode energies.
- B: energy on three modes with the same 0th, 1st and 2nd spectral moments.

Measured step-1 statistics at n = 128/256/512:

| | ρ² | P_x | P_Ḡ | fresh sign-action h(1) |
|---|---|---|---|---|
| A | .490(7) / .494(6) / .497(6) | 63.7–63.9 | 65.2(1.1) / 64.9(.7) / 64.6(.3) | 102.6(1.5) / 101.9(1.2) / 101.8(.7) |
| B | .494(19) / .518(49) / .499(44) | same | 61.0(6.1) / 64.9(4.0) / 63.7(.9) | 96.3(3.5) / 101.7(2.5) / 101.5(.5) |

Optimum drift 128→256→512:

| | A | B |
|---|---|---|
| sign | −0.753(15) −0.386(6) | +0.048(40) −0.005(34) |
| Adam | −0.915(24) −0.437(11) | −0.097(64) −0.125(49) |

B's targets are set per width in mode space. Pair I has nothing tuned per width.

**Pair I.** A: uniform V=128, τ²=1. B: 40 tokens at 1/80 and 160 at 1/320, target energies (0.625, 2.5), τ²=0.4375. ρ², P_x, P_Ḡ are equal (0.25, 128, 127); the measured h(1) differs (202 against 257).

| | A | B |
|---|---|---|
| sign | −0.474(36) −0.670(14) | +1.026(54) −0.582(23) |
| Adam | −1.148(41) −0.865(13) | +1.226(35) −1.229(32) |

**Minimal extra input** inside the class: the joint spectral measure (λ_k(n), e_k(0)) of the read's sample Gram, that is, where the residual sits relative to the resolved modes.

## 5. Demo shapes (Adam, T=512, demo schedule, 256→2048, P=262,144; no weight EMA or decay in NSR)

NSR on a declared family: N uniform atoms, shared feature direction of share s, shared-target share b, ρ₀² ∈ {0.3, 30}. F at the same P_x gives +0.001 to +0.085 across the family.

| read type | secant | first doubling |
|---|---|---|
| trained position-mixed, P_x 1.2–6.5 (s .3–.9, N 8–16) | −0.003 … −0.107 | −0.003 … −0.197 |
| block-0 w2/wo-like, P_x 35 | −0.141 … −0.255 | −0.246 … −0.441 |
| token reader, 128 degenerate atoms | −0.49 … −0.55 | |
| token reader on the counted unigram table (V=50,304 ≫ n, iid per-token targets, fixed features) | +0.69 (ρ₀² .3), +1.08 (ρ₀² 40) | |

The unigram row is NSR only; its small analogue D1 is simulated: +0.994(10) against NSR +1.026.

**Simulations at the demo shape (5 seeds):**

| member | measured per doubling | measured secant | NSR secant |
|---|---|---|---|
| s=.6, N=16, bulk targets, ρ₀²=.3 | −0.133(20) −0.067(13) −0.033(9) | −0.078(5) | −0.097 |
| s=.6, N=16, shared targets, ρ₀²=30 | −0.120(19) −0.069(16) −0.033(10) | −0.074(5) | −0.092 |
| s=.3, N=16, bulk targets, ρ₀²=30 | −0.120(8) −0.069(17) −0.027(15) | −0.072(6) | −0.100 |

NSR overstates these by 25–40%. Adam's floor term is below +0.001 at these fans.

**Error bar.** The premises are fixed Gaussian-coordinate features with a width-independent population spectrum (M1 + W), a linear read with quadratic loss, exchangeable entries, and one read. Under them:
- If position-mixed trained reads with ≤16 clustered loaded modes dominate: secant −0.11 to 0.00 (NSR), about −0.075 in the three simulated members, first doubling to −0.13. That is at or inside τ on the secant and outside it on the first doubling.
- If an unresolved token-level read dominates: +0.7 to +1.1.
- Which read dominates is not derived. The real token readers sit behind trained embeddings, and the real curvature is the softmax's; both are outside the class.

The demo drift is therefore **undetermined**. Round 1's CPU measurement (−0.011(56), and −0.097(59) over 64→256) is compatible with the first case and excludes the second and step-1 F/Q.

## 6. Signs, and what a measurement refutes

Inside the class:
- **S− (resolved, clustered loaded modes; N_load < n):** drift ≤ 0.
- **S+ (loaded modes beyond rank n):** drift > 0, +0.5 to +1.2.
- **S0 (width-invariant sample Gram):** floor term only, about +0.02 for sign and −0.07·N/n to 0 for Adam.
- Mixed spectra change sign across doublings (E2; pair I B).

What a measured demo drift would mean:
- **Negative beyond noise:** refutes F and Q (both ≥ 0); fits S−.
- **In (0, 0.17]:** not evidence for F or Q. They fail in every M1 toy; the only F-like term is 1/⟨κ⟩-suppressed and ≈ 0 for Adam.
- **Above +0.2:** an unresolved read dominates (S+).
- None of these outcomes refutes an engine exponent.

**Checkable premise for the sign.** On one run per width, take the eigen-spectrum of each read's held-out input Gram weighted by the late residual. If the loaded modes number ≤ ~16 and are separated from an unloaded tail, S− holds with |secant| ≤ 0.11.

## 7. Open

- A softmax functional (time-varying H(π_t)); the row-wise closure fails.
- The few-mode sign regime, and Adam's O(N/n) term (G2).
- Which read dominates the network's optimum.
- Trained features (embeddings) in front of token readers.
- The weight EMA was not modelled.
- REF_T3's toy was not recomputed.
- The unigram number is NSR only, with no simulation at V = 50,304.

`DETAILS.md` was written and holds the full tables.