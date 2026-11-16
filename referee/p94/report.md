# P94 referee report: nonlinear window for the Newton–Schulz quintic under momentum

Scripts: branch `cl-referee-p94`, `referee/p94/`. All use numpy in float64 and the executed quintic (3.4445, −4.7750, 2.0315) with K = 5.
- `constants.py` checks every rational and closed form; each check asserts.
- `response.py` and `efficiency.py`: Monte Carlo of F(h) = E Φ(h + G).
- `drift.py`: checks (10.2) against the filter itself.
- `linear_exact.py`: exact linear-response recursion, with no Monte Carlo.
- `slope.py`: the break-it quadratic, run through the harness's own optimum search, for five update rules.
- `analyze.py` builds the slope table.

**Summary.**
- **Correct but unusable.** Every item the answer labels proved checks out. As certificates, however, they are 14–500× loose at the run's operating point. The certified 10% window (5.3) is ρs ≤ 0.0122; the measured one is 0.465.
- **The answer cannot predict the measured slopes.** It gives bounds on the mean response only, and its one heuristic about the experiment (§11.3) is wrong.
- **Referee decomposition.** The measured β = 0.95 slope is the sum of two parts:
  - a *linear* lag/startup term. The exact recursion gives 0.699 / 0.517 / 0.490 at K0 = 128 / 512 / 2048. This term explains the K0 = 128 value.
  - a *nonlinear* excess of about +0.07. It does **not** decay with K: +0.013, +0.071, +0.067 and +0.079 at K0 = 128, 512, 2048 and 8192.
- **The answer's mean response explains only part of the excess.** Its F(ρμ̄), evaluated on the run's own filtered SNR, accounts for 52% of the excess at K0 = 512 and 90% at 2048. Adding the matching update-noise reduction overshoots at 512. At ratio 0.025, an excess of 0.043 is left unexplained.

## Verdicts

| claim | label | verdict | evidence |
|---|---|---|---|
| Lemma 1: p maps [0, 5/4] into itself; q ≤ min(5/4, a⁵t); ‖Φ‖_F ≤ M | proved | CORRECT | All rationals are exact (`constants.py`). On a 2·10⁵ grid, max q = 1.2024. |
| κ₃ = (1+4e^{−3/2})/(3√2π), κ₅ closed form | proved / numerical | CORRECT | Quadrature agrees to 10⁻¹²: κ₃ = 0.2516688, κ₅ = 0.0492507. |
| Thm 2: Hermite smoothing (3.3), cubic term 𝒞_δ, bounds (3.1) and R₅ | proved | CORRECT | Re-derived. Hermite ⟨𝒞(u),u⟩/j = −0.00817 (8×8, generic u), and 1 + (𝒞/j)a² tracks the MC efficiency to ≤ 0.002 for a ≤ 2. The bound holds at every tested a. |
| (3.2) C₃ = Mκ₃/λ_min^{3/2} | proved | CORRECT, vacuous | On the run's law (8×8, Σ = σ²I, ε ≈ 0), bound/actual is 14 at a = 0.25 and 300–500 for a ≥ 1. |
| Thm 3: E Φ_ε(cμ+√vG) = F_{ε/√v}(ρμ); (4.1)–(4.3) | proved | CORRECT | Scaling identity. `drift.py` matches the direct filter with T = 400 against the exact law. |
| §5.1–5.2, (5.3)/(5.4): certified 10% window | proved | inequality CORRECT; as the requested window, GAP | Run's law, γ from (5.7): ρs ≤ 0.0122, i.e. raw s ≤ 0.0021 at β = 0.95. The measured 10% efficiency loss is at ρs = 0.465 (raw 0.081): the certificate is 38× too small. |
| (5.5)/(5.6): directional cubic certificate | proved | CORRECT | The only usable form. Needs K_u from Monte Carlo. |
| §5.4: J = j I for isotropic Σ; γ = 17m_d²/(25d(σm_d+δ)) | proved | CORRECT | The Stein estimate is j·σ = 0.268, against the bound γσ = 0.0848. |
| Thm 4: no covariance-free trace-SNR threshold | proved | CORRECT | k₀ = √2/(2πe) re-derived. It needs ε = 0 and a vanishing-variance direction, so it does not bear on the isotropic run. |
| §7.1–7.3: singular Σ | proved | CORRECT | Elementary. |
| Thm 5: c, v, ρ² = (1+β)/((1−β)(1+2β−2β³)); 12/7, 156000/4741, ratio 91000/4741 | proved | CORRECT | Exact rationals, and brute-force sums. The claim "5.49 is inconsistent" holds for stationary weights only: 5.49 is ρ_T at T = 59, the finite window of the p82 simulation. (10.5) already contains this. |
| §8: window narrows by ρ_{.5}/ρ_{.95} = 0.2283 at a fixed law | proved | CORRECT; GAP in application | In training, ρ_t s_t is not ρ × ratio (G3). |
| Thm 6: scalar R(t); t* ∈ (0.8127, 0.8128); raw windows 0.6208 / 0.1417 | proved | CORRECT | t* = 0.8127914. The P₅/P₆ inequalities hold exactly. |
| Thm 7: L_d(t) = E e^{−t²U/2}, U ~ Beta(½, (d+1)/2); cubic −1/(2(d+2)); (13.2); √19/9 sharp | proved | CORRECT | At d = 8, j_d = 0.23867 (MC 0.23831); cubic −0.0500 (MC −0.0507); 10% point t = 1.512 (MC 1.491). (13.2) holds for d = 1…1000. The optimality limit was not re-proved; the argument reads sound. |
| §10.1–10.2: affine drift ⇒ F(ρ(μ−τd)); τ = β²/(1−β); bias −ρτJd | proved | CORRECT | Direct filter vs exact law: within 5 s.e., and the drift effect exceeds the tolerance in all three cases, so the test can fail. The first-order bias is within 3% of the exact difference. |
| (10.3)–(10.6): drift and cubic error budget | proved | CORRECT as a bound; GAP as a slope criterion | On the K0 = 512 path, τ‖d‖/‖μ‖ reaches 0.05 / 0.10 / 0.19. The budget fails, yet the exact linear slope is 0.517: the drift is linear, and the optimum absorbs it. |
| (10.7), (10.8), (10.5): second-difference, tail and startup constants | proved | CORRECT | Brute-force sums at T = 0, 5, 31, 60. |
| §11.1: duration threshold ratio 91000/4741 under s = K√(B/D) | proved (conditional) | CORRECT conditionally; the premise is false for the break-it harness | The harness fixes the ratio at the base point for every K0, so s₀ does not fall with K0. The duration dependence comes from lag and from the SNR trajectory. |
| §11.2: duration alone does not force linearity | proved | CORRECT | — |
| §11.3: β = 0.95 needs ≈ 19.2× the duration; the later onset is explained | heuristic | WRONG | (a) The K0 = 128 excess is linear: the exact linear slope is 0.699, the linear surrogate 0.728 and Muon 0.741. (b) The nonlinear excess does not shrink with duration: it is +0.071, +0.067 and +0.079 ± 0.02 at K0 = 512, 2048 and 8192. No finite duration brings the slope within 0.05 at ratio 0.1. |
| §11.4: θ/(1−θ) for an inverse | proved | CORRECT | — |
| §12.1 odd Hermite series; §12.2 residual-energy bound (12.3) | proved | CORRECT; (12.3) vacuous | E W² = sinh r² − r² re-derived. The measured linear fraction j²d/E‖Φ‖² is 0.687, so S² = 0.313 E‖Φ‖², and (12.3) is ~300× loose at a = 1. |
| Premise of every theorem: iid gradients with a deterministic μ | — | GAP in application | In training, μ_{t−j} = H x_{t−j} depends on ξ_{t−j−1}, …; the filter sees the iterate's own noise-driven fluctuation (G3). |

## Failing steps and corrected statements

- **W1 (§11.3).** The answer's mechanism is that a larger ρ needs SNR ∝ D^{−½} to fall 19× further. That rests on its own §11.1 premise s = K√(B/D), which the break-it run does not satisfy. Corrected statement (numerical, this harness): slope(K) = slope_lin(K) + Δ_NL.
  - **slope_lin** comes from the exact linear recursion of the filter (`linear_exact.py`). It tends to ½ once K_min(1−β) ≳ 6, with ratio-dependent size: 0.517 at ratio 0.1, 0.542 at 0.025 for K_min(1−β) = 6.4.
  - **Δ_NL ≈ +0.07** at β = 0.95, ratio 0.1, for every K0 from 512 to 8192. It is +0.006 to +0.028 at β = 0.5.
- **G1 (the window).** (5.3) is a valid inequality but 38× conservative. The usable statement is the measured efficiency curve for the run's law (8×8, isotropic, ε ≈ 0, generic direction): L(a) = 1 − 0.52(ρs)² + …, with the 10% point at ρs = 0.465.
  - The window depends on the signal direction's spectrum: a rank-one u gives a cubic ratio 4.8× larger (−0.0391 against −0.0082), and its 10% point is ρs = 0.206.
  - Raw windows at β = 0.5 / 0.95: 0.355 / 0.081 for a generic direction; 0.157 / 0.036 for rank one.
- **G2 (mean only).** The √(B/D) slope depends on the update's mean and on its noise. Splitting the nonlinear excess at β = 0.95, ratio 0.1:

  | K0 | mean response only (`meanfield`) | mean + noise (`meanvar`) | measured excess |
  |---|---|---|---|
  | 512 | +0.037 | +0.094 | +0.071 |
  | 2048 | +0.061 | +0.075 | +0.067 |
  | 8192 (seed 0) | +0.048 | — | +0.115 |

  The update-noise ratio V(a) = E‖Φ − F‖²/E‖Φ(G)‖² falls with a (it is 0.916 at a = 3), which is an even-order covariance response. At ratio 0.025, K0 = 2048, a paired excess of +0.043 remains (per seed: 0.035, 0.046, 0.047), against +0.016 from meanvar. Some third mechanism is unmodelled. A candidate is the faster decorrelation of Φ's higher-chaos noise (the `ORTHOGONAL_HIGHER` table).
- **G3 (iid premise).** The SNR the step sees includes the iterate's noise-driven fluctuation, H(x_t − x*), which is correlated with the noise in the same filter window. That breaks the premise of Theorem 3.
  - Size, from the exact second moments of the linear recursion at β = 0.95 (the run-mean ρ_t s_t split into mean path / fluctuation):
    - ratio 0.1: 0.30 / 0.16 (K0 = 512, B = 1) and 0.48 / 0.20 (K0 = 2048, B = 4). At the end of every ratio-0.1 run, the fluctuation dominates: 0.255 against 0.132 at K0 = 2048, B = 4.
    - ratio 0.025: the fluctuation is ≤ 0.5 of the mean path.
  - The recursion's moments match the Monte Carlo logs (e.g. 0.78 vs 0.81 at K/4, K0 = 2048, B = 4), so the engine can compute both parts.

## Measured decomposition (3 seeds, mean ± s.e.)

β = 0.95, ratio 0.1:

| K0 | exact linear | linear surrogate | Muon (this loop) | break-it | Δ_NL |
|---|---|---|---|---|---|
| 128 | 0.699 | 0.728 ± 0.003 | 0.741 ± 0.005 | 0.723 | +0.013 |
| 512 | 0.517 | 0.515 ± 0.005 | 0.586 ± 0.001 | 0.590 | +0.071 |
| 2048 | 0.490 | 0.506 ± 0.001 | 0.574 ± 0.003 | 0.570 | +0.067 |
| 8192 | 0.494 | 0.506 ± 0.005 | 0.585 ± 0.022 | — | +0.079 |

- At β = 0.5, ratio 0.1, Muon reads 0.553, 0.530 and 0.510, against linear 0.538, 0.501 and 0.504.
- `linnoise` (Muon's constant 31% non-linear noise share) moves the slope by only +0.005, so the constant share is not the cause.
- A one-number proxy, −d log₂L/d log₂B at the exact model's run-mean ρs, gives +0.056, +0.101 and +0.073 at K0 = 128, 512 and 2048 (measured +0.013, +0.071, +0.067). That is right to within 1.5× for K0 ≥ 512, and it misses at 128 and at ratio 0.025 (+0.014 vs +0.043).

## Engine consequence (#249)

The √(B/D) rule is a linear-response result. The engine can derive and state two conditions.

1. **Lag/startup (derivable, exact).**
   - Compute slope_lin from the linear recursion of the declared filter on the quadratic. The inputs are the TrainingScale's ratio, B, D and β (`linear_exact.py` is about 40 lines).
   - State "|slope_lin − ½| ≤ θ_lag". On this harness that holds within 0.02 for K_min(1−β) ≥ 6.4 at ratio 0.1, and within 0.01 at K_min(1−β) ≥ 25. Ratio 0.025 needs about twice the steps.
   - This alone explains the K0 = 128 reading.
2. **Filtered SNR (derivable input; tolerance stated, not derived).**
   - Compute the run's ρ_t s_t from the same recursion, including the self-induced part. Compare its maximum over the path with the 10% mean-response window W = 0.465 (generic direction) or 0.206 (rank one) for the isotropic matrix law.
   - Only the window is a theory quantity. The map from W to a slope tolerance is open (follow-up Q1).
   - Numerically, Δ_NL ≤ 0.03 held in every β = 0.5 cell (run-mean ρs at B_max ≤ 0.21).
   - At β = 0.95 with K0 ≥ 512, every cell had run-mean ρs at B_max ≥ 0.23: 0.42–0.68 at ratio 0.1, about 0.23 at ratio 0.025. Δ_NL was +0.04 to +0.08 there.
   - So Δ_NL is not a function of ρs alone (0.21 gives +0.014 at β = 0.5, 0.23 gives +0.043 at β = 0.95).
   - **So for Muon at β = 0.95 on this quadratic, the engine should mark √(B/D) as "linear-response; violated by ≈ +0.07 in slope at ρ̄s ≳ 0.2", not claim it at long K.**

Labels: the derivable quantities (filter constants, linear recursion, ρ_t s_t) are proved or exact. The efficiency curve and the Δ_NL figures are numerical (Monte Carlo, three seeds).

## Lean candidates tied to the engine

1. **`nesterov_filter_constants`.** For β ∈ ℚ, 0 ≤ β < 1, and the finite window T:
   - c_T = (1−β^{T+2})/(1−β);
   - v_T = (1+2β−2β³)/(1−β²) − β^{2T+4}/(1−β²);
   - ℓ_{1,T} as in (10.5).

   Verifies `Momentum.filter` / `Filter.geometric(1+μ, μ, μ)`, the ρ that `post_filter_muon_scale` uses, and ρ² ratio = 91000/4741.
2. **`quintic_iterate_bound`.** p([0, 5/4]) ⊆ [0, 5/4] and q(t) ≤ min(5/4, a⁵t) on [0, 1], in exact rationals (Lemma 1). It feeds the M in every Gaussian-smoothing bound, next to the `newton_schulz_band` claim.
3. **`affine_drift_filter`.** Σ_{j≤T} w_j(μ − jd) = c_Tμ − ℓ_{1,T}d, with τ = β²/(1−β) in the limit. Pure algebra; it backs any lag correction the engine states.
4. **`gaussian_smoothing_cubic`** (heavier). For a bounded odd f with ‖f‖ ≤ M and G ~ N(0, Σ), Σ ≻ 0: ‖E f(G+h) − DF(0)h‖ ≤ Mκ₃ r(h)³. It is tied to the susceptibility claims (`post_filter_muon_susceptibility_trace`). Mathlib has Gaussian measures and `Polynomial.hermite`. The value is low until the engine uses a certified window: today the bound is 38× loose.

## Follow-up prompts for gpt-6-pro (new chats, no overlap)

**Q1 — the slope from mean and covariance response.**
- **Setting.** Minimise f(x) = (h/2)‖x‖² over x ∈ ℝ^{m×n} with gradients g_t = h x_t + ξ_t, ξ_t iid N(0, σ²I). The update is x_{t+1} = x_t − η Φ(u_t), where:
  - u_t is a linear filter of past gradients with constants c and v (stationary);
  - Φ is a 0-homogeneous odd map;
  - its Gaussian response is E Φ(a e + G) = a j L(a) e + (off-direction terms) for unit e and G ~ N(0, I), with L(0) = 1 and L(a) = 1 − κa² + O(a⁴);
  - the noise ratio is V(a) = E‖Φ(ae+G) − EΦ(ae+G)‖²/E‖Φ(G)‖² = 1 − νa² + O(a⁴).
- **Protocol.** Along the path B → λB, K → K/λ (σ² ∝ 1/B, total samples fixed), let η*(B) minimise the expected final loss after K steps from x₀, with ‖hx₀‖/(σ√(mn)) = r₀ at B = 1.
- **Ask.**
  - Derive d log η*/d log B = ½ + Δ to leading order in κ and ν, in the continuous-time (SDE) limit with the filter's lag neglected.
  - Give Δ as an explicit functional of r₀, the optimal-lr trajectory and ρ = c/√v.
  - Show whether Δ tends to a nonzero constant as K → ∞ at fixed r₀. Numerics say Δ ≈ 0.07 at ρ = 5.74, r₀ = 0.1, for K from 512 to 8192.
  - Label everything proved / heuristic.

**Q2 — exact linear lag correction.**
- **Setting.** Per coordinate, x_{t+1} = x_t − η_t[(1+β)g_t + β²m_{t−1}], m_t = βm_{t−1} + g_t, m_{−1} = 0, g_t = h x_t + σξ_t. Here η_t = λ/√(v_t)/σ, with v_t = (1+β)² + β⁴(1−β^{2t})/(1−β²). Loss: E x_K².
- **Protocol.** Along B → 2B, 4B with σ = 1/√B, K = K₀/B and λ = c√B, let c*(B) minimise the loss.
- **Ask.**
  - Give the asymptotic expansion of s(K₀) = ½ + d log₂ c*/d log₂ B in 1/(K₀(1−β)), with explicit coefficients depending on hx₀/σ and β.
  - Give a rigorous bound |s − ½| ≤ C/(K_min(1−β)).
  - Check against: β = 0.95, h = 0.1, x₀ = 1 gives s = 0.699, 0.517, 0.490 at K₀ = 128, 512, 2048; h = 0.025 gives 0.698, 0.542, 0.509.

**Q3 — the self-induced filtered SNR.**
- **Setting.** Per coordinate, x_{t+1} = x_t − η[(1+β)g_t + β²m_{t−1}], m_t = βm_{t−1} + g_t, g_t = h x_t + σξ_t with ξ_t iid N(0, 1) and x* = 0. Take fixed η and stationarity (t → ∞), and v = (1+β)² + β⁴/(1−β²). Let f_t = Σ_j w_j h x_{t−j} be the filtered true gradient, with w₀ = 1+β and w_j = β^{j+1}.
- **Ask.**
  - Give the stationary E f_t²/(v σ²) in closed form in β, ηh and the filter.
  - Give its leading behaviour as ηh → 0 with β fixed, and as β → 1 with ηh/(1−β) fixed.
  - Find the conditions under which the self-induced filtered SNR exceeds a given W. Numerics: 0.1–0.2 at β = 0.95 even when the deterministic part is ≈ 0.
  - Also bound the correlation between f_t and the noise inside the same filter window: it breaks the iid premise E Φ(cμ + √v G).

**Q4 — spectral dependence of the cubic coefficient for matrices.**
- **Setting.** Φ(X) = U q(S/‖X‖_F) Vᵀ, with q the 5-fold composition of p(t) = 3.4445t − 4.7750t³ + 2.0315t⁵ (exact decimals), X ∈ ℝ^{m×n}, G with iid N(0, 1) entries.
- **Definitions.** For unit u with singular values s_i(u), let j = E⟨Φ(G), G⟩/(mn) and k(u) = ⟨E Φ(G)(ℓ³ − 3ℓ), u⟩/(6j), with ℓ = ⟨u, G⟩.
- **Ask.**
  - Express k(u) through the singular values of u. Is it a function of Σs_i⁴ alone, plus constants depending on m, n?
  - Give its extreme values over unit u. Numerics at 8×8: k = −0.0082 for a Gaussian u and −0.0391 for rank-one u; at 1×8, −1/20 exactly.
  - Give the mean-response 10% window in a = ‖h‖ as a function of the spectrum shape, with large-m, n asymptotics at fixed aspect ratio.
