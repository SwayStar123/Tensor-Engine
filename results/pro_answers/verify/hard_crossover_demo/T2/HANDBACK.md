# T2 report: the crossover past step 1, under Adam

**Delivery note.** `REPORT.md` could not be written: the harness refuses report files from subagents. This message is the full report. Scripts and logs are in `<scratch>/work/T2/`:
- `adamlaw.py`: quadratures and the scalar Adam chain.
- `quad.py`, `quad.out`: Adam constants.
- `mc.py`, `mc_<case>.out`, `mc_<case>.npy`: matrix Monte Carlo, 7 cases.
- `summarize.py`, `summary.out`, `ranges.out`: MC against formula.
- `ratio_bias.py`, `ratio_bias.out`: the step-1 ratio bias.
- `horizon.py`, `horizon.out`: closed law, schedule, full grid.
- `illustrative.py`, `illustrative.out`: illustrative unigram laws.

Nothing is fitted. No repo file or git state was touched.

## 0. Result

1. **There is no single "Adam P_eff".** Three observables have three crossover fans (§3). Memory raises one and lowers the other two.
2. **The accumulated change on a fresh input** has, in the linear regime, `h(T) + 1 = [P_Ḡ·T/T_mix + P_x·c₂/c²] / (T/T_mix + 1)`, with `T_mix = P_Ḡ/(ρ²P_x)`. It moves from the noise count `P_x` (cross-batch collision count, no π/2 and no momentum factor) to the population-gradient count `P_Ḡ`. It can go down or up.
3. **A horizon exists iff `n > h_∞`**, with `h_∞ ∈ [P_Ḡ − 1, (π/2)P_Ḡ − 1]`. Otherwise it never arrives (counterexample D).
4. **At the demo batch, Adam memory is not what decides.** With P = 262144, `ρ² = P/T*_SNR` is large for any non-negligible signal fraction, so `T_mix < 1` step. `P_Ḡ` per matrix decides it; it is a two-batch replica statistic.
5. **The drift of the optimal base lr is undetermined without a named premise.** It is `h/(2(n+h))` octaves per doubling under premise F, `h/(n+h)` under Q, and 0 under R (§5).

## 1. Model and premises

- **M1 (Gaussian atoms).** `x_p = Σ_a φ_{p,a} E_a`, atoms `E_a ~ N(0, I_n)` iid (tokens, shared directions), Gram `S_pq = φ_p·φ_q`. Row i of the gradient at step t is `Σ_a a_{t,a} E_a`, with `a_{t,a} = Σ_p d_{t,p,i} φ_{p,a}`.
- **M2 (slow weights).** The cotangent law and atoms are fixed over the window. Then `a_t = ā + α_t`, with `α_t` independent across steps and zero mean, and `Ḡ_i = Σ_a ā_a E_a`.
- **M3 (exchangeable history).** `M_ts = a_t·a_s` is replaced by `σ²(δ_ts + ρ²)`, a ratio of expectations. This is the only approximation and it is the P161 row 6 issue. Its error is measured in §6.
- **Adam.** Entrywise, bias-corrected, ε = 0, (β₁, β₂) = (0.9, 0.95).

Four kernel numbers per row come from the declared law (`mc.kernel` computes them exactly for multinomial counts). Here `μ_v = E[d|v]`, `s_v = E[d²|v]`, `Ω := ρ²χ_Ḡ`.

| symbol | definition | token-level closed form | meaning |
|---|---|---|---|
| `ρ²` | `‖ā‖²/E‖α‖²` | `P·Σp_v²μ_v²/Σp_v s_v` | per-entry SNR² of one batch gradient, `= P/T*_SNR` |
| `1/P_x` | `E_*[Var α_{v*}]/σ²` | `Σp_v²s_v/Σp_v s_v` (= Σp²) | a fresh position's collision rate with one batch; no 1/P term |
| `1/P_in` | same, test position inside the batch | `1/P_x + (1+2ρ²)/P` | P300's `P_eff^(1)` at ρ = 0 |
| `χ_Ḡ = 1/P_Ḡ` | `E_*[ā_{v*}²]/‖ā‖²` | `Σp_v³μ_v²/Σp_v²μ_v²` | Rayleigh share of `Ḡ`'s row in the input covariance |

- **General Gram forms.** `1/P_x = E_{p,q indep}[S_pq²]/⟨s⟩²` (participation ratio of the input covariance) when `d²` is independent of the inputs. `χ_Ḡ = Ḡ_iΣ_xḠ_iᵀ/(‖Ḡ_i‖² tr Σ_x) − 1/n`.
- **SNR heterogeneity is derived, not assumed.** Within a row, `r_ij = Ḡ_ij/σ_i ~ N(0, ρ_i²)` across columns (exact under M1). Rows differ through `(ρ_i², χ_i, P_x,i)`, and `A²` is the row mean of each row's law.
- **One-hot inputs (embedding).** The entry SNR² is `P p_v μ_v²/s_v` per token, so the quadrature runs over the unigram table directly.

## 2. Laws

**L1 [proved under M1].** For any readout f of an entry's history (one step `u_T`, or `Σ_t ω_t u_t`), columns are iid given the cotangents, so

    A² = (1/m)E‖f(G)x*‖² = n·D + n(n−1)·C
    D = E[X*²f²],   C = E_H (E[X*f | H])²
    E[X*f | H] = Σ_t k_t E[∂f/∂z_t]  (Stein),   k_t = Cov(X*, Z_t) = ā_{v*} + α_{t,v*}

`D = E f² + εC`, with ε = 0 for a sign step and ε = 2 for a linear readout (Isserlis). So `A² = n E f² + n(n−1+ε)C`.

**L2 [proved under M1–M3].** With `g_t = E[ξ_t f]` and `K_tt' = E[k_t k_t']/σ²`:

    C = Σ_{t,t'} g_t g_t' K_tt'
    fresh:       K_tt' = Ω + δ_tt'/P_x
    in batch τ:  K_ττ = Ω + 1/P_in,   K_τt = Ω + ρ²/P
    fresh:       C = Ω(Σ_t g_t)² + (1/P_x)Σ_t g_t²,   Σ_t g_t = E_r[dE[f|r]/dr]

**Structural question [proved].** For `|t−s|` beyond Adam's memory, `E[(u_t x*)·(u_s x*)]/m = n·E_r F(r)² + n(n−1)·Ω·(E_r F′(r))²`.
- It is nonzero iff ρ² > 0. Successive updates' actions on a fixed fresh input are correlated across steps through `Ḡ`, even when every step is before its own crossover.
- The persistent part has its own incoherent piece `n E F²`, which also accumulates as T². That is why the limit is `P_Ḡ`, not 1.

**L3, scalar Adam constants [proved quadratures; `quad.out`].** With taps `p_l, b_l` and `Π(t) = Π_k(1+2tb_k)`:

    g_l = p_l π^(−1/2) ∫₀^∞ t^(−1/2) Π^(−1/2) (1+2tb_l)^(−1) dt
    E u² = Σ_k p_k² ∫₀^∞ Π^(−1/2) (1+2tb_k)^(−1) dt
    c = Σ_l g_l = F′(0)   (P161's F_s differentiated; checked 0.985347 both ways)

| (β₁, β₂), stationary | E u² | κ = g₀ | c | Σg_l² | (2/π)E u²/κ² |
|---|---|---|---|---|---|
| (0.9, 0.95) | 0.05110 | 0.09716 | 0.98535 | 0.050468 | **3.4464** |
| (0.9, 0.99) | 0.05229 | 0.09951 | 0.99587 | 0.052155 | 3.3618 |
| (0.95, 0.95) | 0.02522 | 0.04858 | 0.99371 | 0.024912 | 6.8046 |
| (0.8, 0.95) | 0.10698 | 0.19431 | 0.97880 | 0.105638 | 1.8037 |
| (0, 0.95) | 0.95600 | 0.97157 | 0.97157 | 0.943945 | 0.6448 |

- **(a) answered.** The P161 history factor at (0.9, 0.95) is 1, 1.484, 1.883, 2.469 at s = 1, 2, 3, 5; then 3.179 (s = 10), 3.469 (s = 20), and **3.446 as s → ∞**. P161's 1, 1.47, 1.86, 2.43–2.47 are reproduced.
- **Frozen-v limit (β₂ → 1) [proved limit].** `(2/π)/(1−β₁²)` = 3.351.
- **Long-run variance [numerical].** `c₂ = Σ_l E[u_s u_{s+l}]` = 0.977–0.982 (scalar chain, 8·10⁵ replicas), so `c₂/c²` = 1.009. The exact two-time quadrature is not derived.
- **Mean readout.** Stationary `F(r)` against frozen-v `r/√(1+r²)`: 0.0981/0.0995, 0.7050/0.7071, 0.9489/0.9487 at r = 0.1, 1, 3. Step 1 is `2Φ(r) − 1`.

**L4, closed accumulated law [heuristic: M3 + stationarity; checked].** Weights `ω_t` (schedule × EMA × decay), `S₁ = Σω`, `S₂ = Σω²`, `T_eff = S₁²/S₂`, `r ~ N(0, ρ²)`:

    D = S₁² E_r F(r)² + S₂ c₂ E_r[1/(1+r²)]
    C = (E_r F′(r))² (S₁²ρ²/P_Ḡ + S₂/P_x)
    h_acc(T_eff) = D/C − 1

- **Linear regime (ρ² ≪ 1).** `h + 1 = (c₂/c² + T_eff ρ²)/(T_eff ρ²/P_Ḡ + 1/P_x)`.
- **Limits.** Noise side: `h = 1.009·P_x − 1`. `T_eff → ∞`: `h = P_Ḡ − 1` (ρ² ≪ 1), up to `(π/2)P_Ḡ − 1` (ρ² ≫ 1, sign of `Ḡ`).
- **Mixing time.** `T_mix = P_Ḡ/(ρ²P_x)` steps.
- **Horizon (linear regime, needs n + 1 > P_Ḡ).** `T*_eff(n) = [c₂/c² − (n+1)/P_x] / [ρ²((n+1)/P_Ḡ − 1)]`. It is 0 if the numerator is negative and never if `n + 1 ≤ P_Ḡ`.
- **Step 1 (exact sign, Gaussian r).** `h(1) = (π/2)(1+ρ²)/(ρ²/P_Ḡ + 1/P_x) − 1`. This is P300's law with the shared target included, which is Target 1's quantity.

**L5, one stationary step [proved under M1–M3].** `C_step,in = κ²(1/P_in − 1/P_x) + Σ_l g_l²/P_x + Ω(E F′)²`, and `h = E u²/C − 1`.
- **Independent histories (P_x = ∞, ρ = 0).** `P_eff × 3.4464`.
- **Collision-dominated (P·Σp² ≫ 1; the demo has about 2600 at Σp² = 0.01).** `h → 1.0126·P_x − 1`, that is `P_eff × 0.645`. Momentum's dilution cancels, because earlier batches collide with the test token as often as its own batch does.

## 3. Which h belongs to which observable (noise only, ρ = 0)

| observable | fan | at P_x = 100 |
|---|---|---|
| step 1, in-batch (P300) | `πP_in/2 − 1` | 156 |
| one stationary step, in-batch, independent histories | `3.446·πP_in/2 − 1` | 540 |
| one stationary step, collision-dominated or fresh | `1.013·P_x − 1` | 100 |
| accumulated over T ≫ 20 steps, fresh or in-batch | `1.009·P_x − 1` | 100 |

Accumulated in-batch equals fresh up to one term out of T (case A, T = 500: 2073 against 2071).

**Counterexamples [numerical: MC and law].**
- **"Adam memory always raises P_eff" is false.**
  - Case A, fresh single step: h 3213 → 2068 from T = 1 to 500.
  - Case B, in-batch single step: 202 → 132.
  - Case C, accumulated: 214 → 46.
- **"Adam memory always lowers the crossover" is false.**
  - Case A, in-batch single step: 354 → 828.
  - Case D (population gradient spread evenly over tokens, `P_Ḡ` = 2048 > `P_x` = 165), accumulated h: 283, 237, 256, 506, 1163 at T = 1, 5, 20, 100, 500. The law gives 265, 219, 243, 497, 1168.
- **Strongest true replacement.** L4: memory moves the accumulated count monotonically from `P_x` to `P_Ḡ` on the time scale `T_mix`. The single-step in-batch count is multiplied by a factor in [0.645, 3.446], set by `P_x/P_in`.

## 4. Trained regime

- **S1, spiked Gram.** `S_pq = Σ_k λ_k φ_k(p)φ_k(q) + (1−Σλ)R_pq`.
  - `1/P_x = Σλ_k² + (1−Σλ)²/P_res` for zero-mean features.
  - A constant feature (mean direction, share λ) gives `λ² + (1−λ²)/P_res` [proved; case E gives 0.01735 both ways].
  - So `P_x ≤ 1/Σλ_k²`: a share of 0.1 caps `P_x` at 100, and a share of 1/π caps it at 10 (compare `wo`'s 11–16).
- **S2, cotangent structure.** Only the cotangent's mean given the input features enters.
  - `ā_a = P·E[dφ_a]`, `ρ² = P·Σ_a E[dφ_a]²/Σ_a E[d²φ_a²]`, `χ_Ḡ = Σ_a λ_a ā_a²/‖ā‖²`.
  - A rank-K cotangent covariance matters only through these projections.
  - If the gradient lives in the spikes, `P_Ḡ ≈ 1/λ̄`. Case E: `P_Ḡ` = 9.3 at λ = 0.1; accumulated h goes 92 → 10.7 over 500 steps (law 81 → 11.1).
- **P_eff(t).** `1/P_eff = (E F′)²(T_eff ρ²χ_Ḡ + 1/P_x)/(T_eff E F² + c₂E(1+r²)⁻¹)`, `h = P_eff − 1`. The kernel numbers are read at time t, and `T_eff` is capped by the correlation time of `Ḡ`.

Checks on a real run use two independent batches `G, G′` and held-out inputs `X″` at the same weights.

| number or premise | statistic | null |
|---|---|---|
| `ρ_i²` | `⟨G_i,G′_i⟩/(‖G_i‖² − ⟨G_i,G′_i⟩)` | ρ = 0: mean 0; permute batch labels |
| `χ_Ḡ` | `⟨G_iX″ᵀ, G′_iX″ᵀ⟩/(n⟨s⟩P″⟨G_i,G′_i⟩)` | random row: 1/n |
| `P_x` | cross-batch Gram `S× = XX″ᵀ/n`: `Σ_p d_p²Σ_q S×_pq²/(P″⟨s⟩dᵀSd)` | isotropic: 1/n, subtracted as in `law.inv_p` |
| S1 | top eigen-shares of `S×S×ᵀ` | Marchenko–Pastur edge at aspect P/n |
| M2 | `⟨G_t, G′_{t+Δ}⟩/√(⟨G_t,G′_t⟩⟨G_{t+Δ},G′_{t+Δ}⟩)` against Δ | its decay gives the cap on `T_eff` |
| M3 | coefficient of variation across steps of `‖G_t,i‖²` | must be ≪ 1; a shared atom gives a χ²₁-like spread and the over-read in §6 |

## 5. Width scaling and base-lr drift

**[proved under M1–M3 plus premise W: `ρ², P_x, P_Ḡ` are width-independent].** With `η = η₀/n`:

    (ηA)² = η₀² S₂ c² [ (T_eff ρ²/P_Ḡ + 1/P_x)(1 + 1/n) + (T_eff ρ² + c₂/c²)/n ]

- **The engine exponent −1 is right.** The coherent part is Θ(1) in width. Its size is `cρ/√P_Ḡ` per step (drift) and `c/√P_x` (noise), not 1.
- **The deficit is not a fixed n^(−1/2).** The local exponent is `−h/(2(n+h))` with `h = h_acc(T_eff)`, so it depends on T through `T_eff/T_mix`.
- **The drift part is SGD on `Ḡ_ij/σ_ij` [proved, linear regime].** `E ΔW = η S₁ c Ḡ/σ`. Its first-order loss gain `η S₁ c σ m n ρ²` has no crossover term.

**The optimum's drift is undetermined without naming the functional the optimum tracks.**
- **Premise F** (P300 #1, equal function-space change): `½log₂[(1+h/n)/(1+h/2n)]` octaves per doubling, locally `h/(2(n+h))`.
- **Premise Q** (quadratic model, curvature reads coherent and incoherent parts alike) [heuristic]: twice F.
- **Premise R** (downstream reads only the coherent part; Target 3's backward kernel): zero.

Under F, the secant over 256 → 2048:

| h | 5 | 30 | 51 | 100 | 128 | 300 | 1000 | 3000 |
|---|---|---|---|---|---|---|---|---|
| oct/doubling | 0.004 | 0.023 | 0.038 | 0.068 | 0.083 | 0.154 | 0.287 | 0.395 |

Gate τ = 0.083: the secant passes iff `h ≤ 128.2`. The local slope at n passes iff `h ≤ 0.199n`, that is 51, 102, 204, 408 at the four widths.

## 6. Monte Carlo

- **Setup.** 24 rows × 2048 columns, V = 2048, Zipf–Mandelbrot (a = 1, q = 2.7, Σp² = 0.00742) or uniform tokens. A fresh multinomial batch each step, Gaussian cotangents with a token-conditional mean, entrywise Adam, 500 steps, 10 seeds. Widths are disjoint column blocks.
- **Formula.** L1 + L2, with `g_t` and `E f²` from the scalar chain (10⁶ replicas) and kernel numbers from the declared law.
- **Table.** Range of MC/formula over T ∈ {1, 5, 20, 100, 500} and n ∈ {64…2048}. Per-cell values with SE are in `mc_<case>.out` and `summary.out`.

| case | ρ², P_x, P_in, P_Ḡ | step in-batch | step fresh | accum in-batch | accum fresh | worst cell |
|---|---|---|---|---|---|---|
| A uniform, P=256 | 0, 2048, 228, – | 0.992–1.018 | 0.996–1.004 | 0.982–1.008 | 0.997–1.006 | 1.018 ± 0.013 |
| B Zipf noise, P=1024 | 0, 135, 119, – | 0.926–1.019 | 0.948–1.005 | 0.926–1.015 | 0.924–1.009 | 0.924 ± 0.024 |
| C Zipf weak signal | 0.020, 135, 119, 42 | 0.923–1.035 | 0.946–1.057 | 0.923–0.986 | 0.924–0.990 | 0.924 ± 0.028 |
| D rare-token signal | 0.029, 165, 141, 2048 | 0.927–1.014 | 0.945–1.016 | 0.927–1.007 | 0.923–1.006 | 0.923 ± 0.025 |
| E shared direction λ=0.1 | 0.020, 58, 55, 9.3 | **0.781–0.949** | **0.785–0.949** | **0.852–0.949** | **0.856–0.949** | 0.781 ± 0.050 |
| F Zipf saturated | 2.63, 136, 75, 42 | 0.929–1.034 | 0.974–1.003 | 0.929–1.019 | 0.974–1.001 | 0.929 ± 0.031 |
| G Zipf mid | 0.29, 135, 112, 42 | 0.906–1.009 | 0.937–1.011 | 0.906–1.004 | 0.937–0.993 | 0.906 ± 0.045 |

Crossover fans D/C for the accumulated fresh action at T = 1, 5, 20, 100, 500:

| case | MC | law | closed L4 at T = 500 |
|---|---|---|---|
| B | 223, 177, 154, 141, 136 | 211, 164, 147, 139, 138 | 136.1 |
| C | 215, 153, 99, 58, 46 | 202, 143, 98, 57, 46 | 44.9 |
| D | 283, 237, 256, 506, 1163 | 265, 219, 243, 497, 1168 | 1187 |
| E | 92, 56, 30, 14.5, 10.7 | 81, 53, 30, 14.4, 11.1 | 10.1 |
| G | 151, 79, 52, 45, 44 | 141, 77, 52, 44, 44 | 43.2 |
| F | 83, 56, 50, 48, 48 | 80, 57, 51, 47, 47 | 48.0 |

Closed L4 against the scalar chain (`horizon.out`):
- D is within 2% at T = 500 for ρ² ∈ {0, 0.02, 0.29, 2.63}.
- `Σg` is within 0.5%.
- At T = 100 the bias-correction transient adds about 10%.
- With the demo's cosine schedule at ρ² = 0.02: D is 1656 against 1653, and `Σg_t²` is 197.8 against 189.6.

**Failures.**
- **M3 over-reads the coherent term.**
  - Uniform tokens: exact to 1%.
  - Zipf: −3 to −8% at T = 1, within 2σ per cell but systematic. `ratio_bias.out` gives expectation-of-ratio = 0.969 × ratio-of-expectations (P161 row 6), which matches the gap.
  - Shared direction (case E): ×0.904 at step 1, and −12 to −22% on stationary single steps (0.781 ± 0.050 at T = 100). One atom carrying a χ²₁-fluctuating share of the row energy breaks M3.
  - The fans still agree within 14% (28.4 against 24.9), and within 4% for the accumulated action at T = 500.
  - The multi-step expectation-of-ratio correction is not derived.
- **A chain-estimator noise bias in `Σg_t²` (size T·D/N) was in my first formula table.** It is removed (`mc.py`, the NCHAIN line), and the tables above are post-fix.
- **L4's stationary constants are off for T < 20.** `D_T/Σg_t²` is 1.571, 1.205, 1.079, 1.028, 1.012 at T = 1, 5, 20, 100, 500–600. Use the scalar chain there.

## 7. Horizon for the demo widths

The formula is L4's `T*_eff(n)`.

**Schedule, EMA and decay only reweight `ω_t` [proved algebra; `horizon.out`].**
- Demo schedule (512 steps, 10 warmup, cosine to 10%): `T_eff` = 383.6.
- With EMA half-life 32: 370.3.
- With decay at peak lr·wd = 1e-4: 372.1. At 1e-3: 387.2, and `W₀` retention is 0.755.
- **Warmup does not matter.** The sign-like first steps carry about 0.5% of the noise weight.
- **Weight decay does not change the count.** It is decoupled and does not enter u. It only caps accumulation at about 1/(lr·wd) steps.
- **EMA of weights adds no new averaging of noise.** It averages a running sum, not independent draws. It removes about 47 steps of weight. At constant lr, `T_eff` = 490.6 of 512 (drift ×0.911, noise variance ×0.866).

`h_acc` at `T_eff` = 1, 20, 100, 372 (the demo run) and ∞, with the secant drift under premise F. The full grid over P_x ∈ {30…3000}, P_Ḡ ∈ {10, 30, 100, 1000} and ρ² ∈ {1e-4…10} is in `horizon.out`.

| P_x | P_Ḡ | ρ² | h(1) | h(20) | h(100) | h(run) | h(∞) | T_mix | drift |
|---|---|---|---|---|---|---|---|---|---|
| 100 | – | 0 | 156 | 100 | 100 | 100 | 100 | ∞ | 0.068 |
| 100 | 30 | 0.01 | 153 | 73 | 46 | 34 | 29 | 30 | 0.026 |
| 100 | 30 | 1 | 72 | 34 | 32 | 32 | 31 | 0.3 | 0.024 |
| 100 | 1000 | 0.01 | 158 | 119 | 183 | 345 | 999 | 1000 | 0.168 |
| 300 | – | 0 | 470 | 302 | 302 | 302 | 302 | ∞ | 0.154 |
| 300 | 30 | 0.01 | 432 | 122 | 54 | 36 | 29 | 10 | 0.028 |
| 300 | 100 | 0.01 | 461 | 229 | 151 | 116 | 99 | 33 | 0.077 |
| 300 | 100 | 1 | 235 | 115 | 108 | 107 | 107 | 0.33 | 0.072 |
| 1000 | – | 0 | 1570 | 1008 | 1008 | 1008 | 1008 | ∞ | 0.288 |
| 1000 | 30 | 0.01 | 1189 | 159 | 58 | 37 | 29 | 3 | 0.028 |
| 1000 | 100 | 0.01 | 1441 | 408 | 183 | 123 | 99 | 10 | 0.080 |
| 1000 | 1000 | 1 | 1570 | 1122 | 1086 | 1079 | 1077 | 1 | 0.295 |
| 3000 | 30 | 0.01 | 2379 | 174 | 59 | 37 | 29 | 1 | 0.028 |
| 3000 | 100 | 0.01 | 3660 | 525 | 195 | 126 | 99 | 3.3 | 0.082 |
| 3000 | 1000 | 0.01 | 4620 | 2301 | 1520 | 1170 | 999 | 33 | 0.304 |

`T*_eff(n)` at n = 256, 512, 1024, 2048 with ρ² = 0.01:
- `P_x` = 1000, `P_Ḡ` = 100: 49, 12.5, 0.03, 0 steps.
- `P_x` = 3000, `P_Ḡ` = 100: 60, 21, 7.4, 1.8 steps.
- `P_Ḡ` = 1000: never at 256 and 512.

**At the demo batch.** `ρ² = γ·P·Σp²` for a uniform signal fraction γ (the share of the cotangent's second moment that is its token-conditional mean).
- `P·Σp²` = 1300–5200 at Σp² = 0.005–0.02, so ρ² ≥ 1 once γ ≥ 2·10⁻⁴ to 8·10⁻⁴.
- `T_mix < 1` step once γ exceeds about 10⁻⁴.

Illustrative declared laws, **not the real tokenizer** (`illustrative.out`; V = 50304, uniform γ so `P_Ḡ = Σp²/Σp³`). Cells give h(1) → h(run).

| Zipf–Mandelbrot | Σp² | P_x | P_Ḡ | γ = 0 | γ = 10⁻³ | γ = 10⁻² | γ = 0.1 | drift at run, γ = 0 / 10⁻² |
|---|---|---|---|---|---|---|---|---|
| a=1, q=0 | 0.0127 | 79 | 15.6 | 123 → 79 | 29 → 17 | 24 → 21 | 24 → 23 | 0.055 / 0.016 |
| a=1.1, q=2.7 | 0.0067 | 149 | 38.7 | 233 → 149 | 82 → 42 | 62 → 50 | 60 → 57 | 0.093 / 0.037 |
| a=1, q=2.7 | 0.0033 | 301 | 62.8 | 472 → 303 | 170 → 67 | 106 → 78 | 99 → 91 | 0.155 / 0.055 |
| a=0.9, q=2.7 | 0.0015 | 683 | 112 | 1071 → 688 | 443 → 116 | 212 → 131 | 179 → 156 | 0.244 / 0.084 |

Reading for token-level matrices:
- Random targets (γ = 0) leave the accumulated fan at about `P_x`, which is 0.64 of the step-1 fan.
- Any γ ≳ 10⁻³ moves it to between `P_Ḡ` and `1.5·P_Ḡ` within the first steps.
- The demo widths are past the accumulated crossover iff `P_Ḡ` is at most about 80 (secant gate), or about 35–50 (local gate at width 256).
- Both outcomes are possible inside the stated range of Σp². The real unigram table and γ decide it.

## 8. Labels

- **[proved]** L1; L2's Stein form; the cross-step correlation statement; the L3 quadratures; the `T_eff` algebra; decoupled decay not entering u; `1/P_x = λ² + (1−λ²)/P_res`.
- **[proved under M1–M3]** L2's C; L5; the two limits of h; the existence condition `n > h_∞`.
- **[heuristic]** M3 itself; L4's stationary constants at finite T; the frozen-v form `c₂(r) ≈ c₂/(1+r²)`; premise W; premises F, Q, R; M2 on a real run.
- **[numerical]** `c₂` = 0.980; all MC ratios; the M3 bias sizes; the illustrative tables.

## 9. Open

1. The expectation-of-ratio version of L2 past step 1, which would remove the 3–15% over-read.
2. The exact two-time quadrature for `c₂`.
3. `P_Ḡ` and `P_x` for position-mixed matrices from the declared law. They are inputs here and need Target 1's fresh-to-batch kernel.
4. Which of F, Q, R holds. This needs Target 3's backward-kernel theorem.
5. M2 fails once the drift has done its work: `Ḡ` rotates, plausibly toward rarer tokens and a larger `P_Ḡ`. Its correlation time caps `T_eff`. Not derived.
6. Non-Gaussian atoms and heavy-tailed cotangents were not tested.