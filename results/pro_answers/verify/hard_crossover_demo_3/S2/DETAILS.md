# S2 / Target 2: the weight of one group's crossover in the shared-lr optimum

Files: `toys.py` (LinToy, MlpToy, Adam), `wlib.py` (FD weights, optimum shift, jackknife), `scan.py` → `scan_{lin,mlp}.out`,
`exp1.py` → `exp1_{lin,mlp,mlp2}.out` (+ `.jsonl`), `modes.py` → `modes.out` (exact rate-additive class), `drift_table.py`
→ `drift_table.out`, `NEEDS.md` (request to NUM). Nothing fitted. Octaves throughout (log2 lr). Brackets = SE in the last digits.

## 1. The identity

Setting. G groups. θ ∈ R^G: per-group log2 lr. At width n the final loss is L_n(θ). The rule sets θ = s·1 + c(n).
Shared optimum s*(n) = argmin_s L_n(s1 + c(n)).

**T1 [proved].** F: R^G → R, C² near θ⁰ = s₀1; 1ᵀ∇F(θ⁰) = 0; c := 1ᵀH1 > 0, H = ∇²F(θ⁰). Then for small δ ∈ R^G the map
s ↦ F(s1 + δ) has a unique local minimiser s*(δ) near s₀, C¹ in δ, and

    s*(δ) − s₀ = −(1ᵀHδ)/(1ᵀH1) + o(|δ|) = −Σ_g w_g δ_g + o(|δ|),   w_g = (H1)_g / 1ᵀH1,   Σ_g w_g = 1.

Proof: implicit function theorem on ψ(s, δ) = 1ᵀ∇F(s1 + δ): ∂_sψ = 1ᵀH1 > 0, ∂_δψ = H1. With F ∈ C³ the remainder is O(|δ|²).
Not needed: ∇F(θ⁰) = 0 (only its sum vanishes), H ⪰ 0, H invertible. H is the Hessian at the shared optimum, which is in
general not a per-group optimum.

**T1' (what "mis-scaling" means) [proved].** Premise T (translation): there is c°(n) with L_n(θ) = F(θ − c°(n)) + a(n) near
the optimum. Then s*(n) = s*(δ(n)) with δ = c − c°: δ_g is the log ratio of the rule's lr to the lr that keeps group g's place
in a width-free landscape. Local form, no global premise: if H is invertible define ċ° := −H⁻¹ ∂_ν∇L_n (ν = log2 n); then

    ds*/dν = Σ_g w_g (ċ°_g − ċ_g).

The shared-lr drift is the w-weighted sum of the per-group ideal-lr drifts relative to the rule. c° is not the per-group
optimum; it is the translation velocity of the landscape. If the landscape also deforms (not a translation), ċ° is still
defined by the gradient field at the optimum and the identity holds to first order.

**T2 (costs) [proved, second order].** g := ∇F(θ⁰), 1ᵀg = 0.
- no retune: F(s₀1 + δ) − F(θ⁰) = gᵀδ + ½δᵀHδ.
- retuned: F(s*1 + δ) − F(θ⁰) = gᵀδ + ½δᵀ(H − H11ᵀH/1ᵀH1)δ.
- transfer regret (proxy-tuned shared lr used at the target): F(s₀1 + δ) − min_s F(s1 + δ) = ½(1ᵀHδ)²/1ᵀH1 = ½ c Δ²;
  one group: ½ c w_g² δ_g².
The prompt's ΔL = ½δᵀ(H − H11ᵀH/1ᵀH1)δ is the retuned cost only when g = 0 (a full per-group optimum); otherwise the first-order
term gᵀδ dominates it. The quantity a transfer test sees is the regret ½cΔ².

**T3 (range of w) [proved].**
- Σ w_g = 1 (shifting every group equally is a shared shift).
- H ⪰ 0 ⇒ w_g² ≤ H_gg / 1ᵀH1 (Cauchy–Schwarz on e_gᵀH1). H ⪰ 0 holds at a full per-group minimum, not at the rule in general.
- H ≥ 0 entrywise ⇒ w ∈ [0, 1]^G.
- Decoupled groups (F = Σ F_g(θ_g)): w_g = F_g''(s₀)/Σ F_g''(s₀); negative iff group g sits on the concave part of its own
  loss-vs-log-lr curve at the shared optimum (under-stepped, between the plateau and its minimum).
- No bound in general: H = [[1, −2], [−2, 5]] is positive definite with w = (−½, 3/2).

## 2. What determines w

**T4 (one-step greedy model) [proved inside the model; the model fails over a run].** One step, ΔL = −Σ η_g a_g + ½Σ η_gη_g' C_gg'
(a_g aligned gain, C curvature incl. cross terms). At the greedy shared optimum (Σηa = ΣηηC =: A):
w_g = 2κ_g − α_g, α_g = η_g a_g/A (gain share), κ_g = η_gΣ_g' η_g' C_gg'/A (row share with cross terms).
w_g < 0 iff κ_g < α_g/2. Needs the cross terms (round 2 §4: 72–89% of the row). Check against the exact pair of §2-T6:
2κ−α = −0.172 for both networks; true w_g = 0.115 and 0.825. The greedy formula is not the run's weight.

**T5 (rate-additive class) [proved].** Premise RA: L(θ) = Σ_k L_k(log μ_k), μ_k = Σ_g η_g λ_gk, λ ≥ 0 (GD/SGD on a model linear
in its parameters whose group kernels commute; per-mode rates add over groups). Then, with ρ_gk = η_gλ_gk/μ_k (group g's share
of mode k's rate) and h_k = d²L_k/d(log μ_k)² at the optimum,

    w_g = Σ_k ρ_gk h_k / Σ_k h_k.

Consequences: if every h_k ≥ 0, min_k ρ_gk ≤ w_g ≤ max_k ρ_gk (the support: modes with h_k > 0). A mode with h_k < 0 (not
yet fit at the horizon: the concave part) gives the groups driving it negative weight. Edge-of-stability modes have huge
h_k: when the optimum sits on a stability wall, w_g = rate share on the stiffest mode.
Check (`modes.out` §1, exact recursion q ← q(1−μ)² + μ²σ², demo schedule, T = 128; 6 random networks, 3 groups, 6 modes):
theorem = FD Hessian to 4 digits; direct optimum shift at δ = −0.1: max deviation 0.016 (second order).

**T5' (continuous-time form) [heuristic; algebra inside].** L_k = ½e_k e^{−κ_k} + floor, κ_k = 2μ_kΓ, floor Φ of degree 1 in
the lrs, Φ_g = ∂Φ/∂θ_g. With π_k ∝ e_kκ_k e^{−κ_k}:

    w_g = [⟨(κ − 1)ρ_g⟩_π + ϕ_g] / ⟨κ⟩_π,   ϕ_g = Φ_g/Φ.

For ρ, ϕ ∈ [0,1]: −⟨(1−κ)₊⟩/⟨κ⟩ ≤ w_g ≤ (⟨(κ−1)₊⟩ + 1)/⟨κ⟩, so w_g ∈ [−1/⟨κ⟩, 1 + 1/⟨κ⟩]; round 2 measured ⟨κ⟩ = 2.9–6.5.
Check: agrees with the exact weights to 0.01–0.07 on the six random networks and the §3 pair; fails when the floor is not at
steady state or a rate is near the wall (`modes.out` §2, §4: wrong by O(1)). Use T5, not T5', for numbers.

So w_g is the group's share of the *rate of the modes that carry curvature at the horizon* (marginal modes, wall modes), not
its share of the step-1 gain. This is the same object round 2 §1.3 found for the drift itself.

**T6 (impossibility for group-local statistics).**
(a) [proved] Decoupled family: F = F_g(θ_g) + K·F_r(θ_r), F_r minimal at g's own optimum. Adam/sign trajectories of every
group are unchanged by K. Group g's fan h_g(t), its gradients, its curvature second moment, its parameter count, its
∂L/∂θ_g at every point and even H_gg are identical for all K, and w_g = H_gg/(H_gg + K·H_rr) takes every value in (0,1).
No absolute group-local statistic determines w_g; the denominator 1ᵀH1 is needed.
(b) [numerical, exact recursion] Shares do not rescue it. Pair in class RA (`modes.out` §3): group g drives one mode,
identical in A and B (λ_g = 0.3477, the rest's rate on it 0.0298, e = 4.2304, σ² = 0.5). The rest's other modes are
A: λ = (0.1291, 1.9235), e = (0.1571, 1.51); B: λ = (0.3018, 0.6672, 1.9953), e = (0.0348, 0.258, 1.3743), matched in Σe,
Σλe, Σλ²e, Σλ²σ². Step-1 statistics equal to 5 digits: g's gain 1.47093, own curvature 0.57190, own noise 0.06045, gain share
0.32530, curvature-row share (cross terms included) 0.07645, initial loss 2.94875. Weights: **w_g = 0.115 (A) against 0.825
(B)** (theorem = FD; direct shift 0.140 / 0.824). Interior optima, every rate < 0.5.
(c) [numerical, exact] Negative weight: g's mode is the only loaded mode and stays unfit while the rest is a noise floor
(`modes.out` §4, e_g = 0.02): w = (−1.07, +2.07); direct shift (−1.07, +2.08).
(d) Own lr-sensitivity ∂L/∂θ_g at a non-optimal point: identical across the family (a) while w_g varies.

**Minimal sufficient quantity.** The row sum (H1)_g = ∂_θg ∂_s L at the shared optimum, and c = 1ᵀH1 = ∂_s²L. Both are
derivatives along directions the release sweep already uses; w_g = (H1)_g/c. Equivalent: w_g = −∂s*/∂θ_g.

## 3. Toys (Adam (0.9, 0.95), eps 1e-8, demo schedule, T = 128, final population loss, common random numbers across lr configs)

Method. Weights from seed set A by finite differences: mixed difference at the grid point nearest the optimum, a = 0.5,
b ∈ {0.25, 0.5, 1}, denominator on the same stencil. Optimum shifts from the disjoint seed set B: 5-point parabola on a
quarter-octave grid, at offsets δ ∈ {±0.25, ±0.5, ±1} and at the planted crossover series δ_g(n) = ½log2((1+h/n)/(1+h/n₀)),
h = 300, n₀ = 256, n = 512/1024/2048 (−0.227, −0.374, −0.461). Jackknife SE over seeds. The network is the same at every
"width": only δ_g is planted (this is premise T by construction).

(a) LinToy: E (64×32, std 1) → W (8×32), quadratic loss, Zipf tokens, P = 32. Groups E, W. Rule constants (log2 multipliers) m.
(b) MlpToy: E (64×32) → relu(W1) (32×32) → softmax W2 (16×32), teacher labels sampled, P = 32. Groups E, W1, W2.

| case | group | w (FD, b = .5) | planted n = 2048: predicted −wδ | measured shift | w from shift at δ = −1 |
|---|---|---|---|---|---|
| lin m = (0, −5), 8+8 seeds | E | +0.632(13) | +0.291(6) | +0.299(6) | 0.639(22) |
| | W | +0.270(14) | +0.125(6) | +0.152(19) | 0.336(15) |
| lin m = (8, −5) | E | **+0.983(3)** | +0.453(1) | +0.456(4) | 0.981(3) |
| | W | **+0.021(3)** | +0.010(2) | +0.006(1) | 0.011(2) |
| lin m = (−10, −5), 24+24 | E | **−1.53(1.02)** | −0.70(47) | **−0.81(23)** | −1.50(21) |
| | W | **+2.59(1.09)** | +1.19(50) | **+0.86(14)** | 1.74(19) |
| mlp m = (0, −3, −3), 12+12 | E | +0.365(109) | +0.168(50) | +0.234(45) | 0.364(53) |
| | W1 | +0.259(98) | +0.119(45) | +0.165(31) | 0.266(40) |
| | W2 | +0.397(42) | +0.183(20) | +0.264(49) | 0.525(45) |
| mlp m = (0, −8, −3) | E | +0.480(44) | +0.221(20) | +0.246(57) | 0.452(82) |
| | W1 | **−0.007(43)** | −0.003(20) | +0.026(64) | — |
| | W2 | +0.490(47) | +0.226(22) | +0.213(51) | |
| mlp m = (6, −3, −3) | E | +0.436(71) | +0.201(33) | +0.201(70) | 0.517(104) |
| | W1 | +0.076(43) | +0.035(20) | −0.019(95) | |
| | W2 | +0.338(52) | +0.156(24) | +0.181(64) | 0.471(86) |

Reading [numerical]:
- Δ = −w_gδ_g holds in all 15 group-cases within 2 SE of the combined error, except lin-rule W (1.4σ on the planted row, 3σ at
  δ = −1: 0.336(15) against 0.270(14); the b = 0.25 stencil gives 0.300(17)). The FD stencil has a truncation bias of about
  10–20% on asymmetric curves; Σ_g w_g = 0.92–1.00 (lin), 1.02 (mlp rule, b = .5).
- MLP: shifts for δ < 0 exceed the prediction and for δ > 0 fall short (E: +0.364(53) at −1, −0.187(65) at +1): a third-order
  term. The first-order law is the mean of the two sides.
- w ≈ 1 and ≈ 0: lin m = (8, −5). w ≈ 0: mlp W1 under-stepped by 2⁻⁸. w < 0 and w > 1: lin m = (−10, −5), where E is nearly
  frozen at the shared optimum: slowing E further *lowers* the shared optimum (shift −1.50(21) at δ_E = −1). The FD weight is
  noisy there (c = 0.0057(64), a shallow bowl); the direct shift is 7σ.
- Regret ½cw²δ²: lin-rule E at δ = −0.461: predicted 0.00044, measured 0.00045(6); lin m = (8, −5): 0.00115 against 0.00110(10).
  MLP regrets are inside noise.
- Scans (`scan_*.out`): in LinToy w_E stays 0.65–0.75 while the E multiplier moves over 2⁻⁶…2³ (the shared lr compensates);
  the PSD bound √(H_gg/c) is not a safe shortcut at the rule: it is exceeded by 0.02–0.05 in three resolved LinToy cells
  (m = (0, −5): E 0.653(17) against bound 0.62, W 0.279(15) against 0.23; m = (3, −5): E 0.727(16) against 0.71), and H_gg
  is negative or unresolved in several MLP cells. H is not PSD at the rule in general.

## 4. The demo: drift per unit weight (premise F_g, heuristic)

Premise F_g: group g's ideal lr is the one that keeps its own-output step width-free; the rule's step is ∝ √(1 + h_g/n), so
δ_g(n) = ½log2((1+h_g/n)/(1+h_g/n₀)) < 0 for n > n₀ (the step shrinks towards the plateau) and the optimum **rises**:

    drift_g(n → 2n) = + w_g · ½ log2((1 + h_g/n)/(1 + h_g/2n))   octaves per doubling.

Round 2 §1 found F is not the mechanism on frozen linear reads (the aligned gain has no crossover; the sample Gram's width
dependence dominates). So this table is the size of the crossover channel alone, per unit weight; it is not the demo's drift.

| h | 256→512 | 512→1024 | 1024→2048 | secant | w_max, first doubling | w_max, secant |
|---|---|---|---|---|---|---|
| 27 | 0.035 | 0.018 | 0.009 | 0.021 | 2.35 | 3.96 |
| 40 | 0.051 | 0.027 | 0.014 | 0.030 | 1.64 | 2.74 |
| 100 | 0.109 | 0.062 | 0.033 | 0.068 | 0.76 | 1.22 |
| 150 | 0.147 | 0.087 | 0.048 | 0.094 | 0.56 | 0.88 |
| 300 | 0.227 | 0.147 | 0.087 | 0.154 | 0.37 | 0.54 |
| 1000 | 0.366 | 0.290 | 0.205 | 0.287 | 0.23 | 0.29 |
| 2600 | 0.438 | 0.390 | 0.321 | 0.383 | 0.19 | 0.22 |

w_max = τ/factor, τ = 0.083. The factor is < ½ for every h, so |w_g| ≤ 2τ = 0.166 is safe at any fan.
With the remaining weight 1 − w_g on collapsed reads at fan h_c (same premise, all weights in [0,1]):
w_max = (τ − d(h_c))/(d(h_g) − d(h_c)): h_g = 300: 0.25 (first doubling) / 0.47 (secant) at h_c = 27; 0.17 / 0.42 at h_c = 43;
h_g = 2600: 0.12 / 0.17 and 0.08 / 0.14. The collapsed reads alone use 0.035–0.054 of τ at the first doubling under F.

## 5. What theory says about w_g for block 0's wq/wk/wv [heuristic unless marked]

w_g is **not derived**. What can be said:
- [proved, T3/T5] It is a share: of the lr-Hessian row sums in general, of the rate on curvature-carrying modes in class RA.
  It needs a network-level denominator; T6 rules out any group-local route.
- Parameter count: block 0's q/k/v hold 1.5n² of the 43n² hidden-matrix entries (q n², k and v n²/4 each under GQA;
  SwiGLU 3 × 11n²/4), 3.5%. A count is not a weight (T6).
- [closed form from the declared unigram] The token readers' unweighted input participation is 1/Σp_v² = 129.3; the probe
  measured 125–132. The fan does not collapse because token embeddings are near-orthogonal across tokens.
- The same orthogonality suppresses the branch. Block 0's attention output is W_o Σ_j a_ij W_v x_j: every q/k/v update acts
  on the output through a pooled embedding x̄_i = Σ_j a_ij x_j. With independent std-1 embeddings, ‖x̄_i‖²/‖x‖² =
  Σ_j a_ij² + (1 − Σ_j a_ij²)Σp² : mean over positions 1…1024 is 0.015 (uniform attention) to 0.025 (std-1 logits, which is
  what QK-norm at head dim 64 gives at init), amplitude 0.12–0.16. In class RA the rate share scales with that norm² times
  the lr; under a sign step the own-output step scales with the amplitude. Either way the branch starts suppressed by
  0.02–0.16 relative to a same-size read of the un-pooled stream (block 0's w1/w3).
- "q/k gradients are second-order small at uniform attention" is false here: QK-norm makes the init logits std ≈ 1, not 0,
  and ∂out/∂logit ∝ a_ij(v_j − v̄), first order. The suppression is the pooling factor above, shared by q, k and v.
- This is an init statement. Once embeddings acquire a shared mean (round 2 §2) the pooled vector is not small in that
  direction, and the readers' cotangent-weighted fan (probe: 35–4900) is noise-limited. Sign and size of w_g in training:
  undetermined. Minimal premise that would bound the crossover channel: the readers' share of the lr-Hessian row sums
  |w_g| ≤ 0.17 (any fan), or ≤ 0.37 at h ≤ 300 with the rest crossover-free.

## 6. Cheapest exact measurement of w_g

One width (the proxy), shared optimum s₀ on the release half-octave grid, group multiplier θ_g:
- corners L(s₀ ± a, θ_g = ± b): **4 extra runs per seed** → (H1)_g = [L₊₊ − L₊₋ − L₋₊ + L₋₋]/(4ab).
- c from the existing shared curve on the same stencil: [L(s₀+a+b) − L(s₀+a−b) − L(s₀−a+b) + L(s₀−a−b)]/(4ab)
  (a = b: [L(s₀+2a) − 2L(s₀) + L(s₀−2a)]/4a²). No extra runs.
- one-sided variant: 2 extra runs (θ_g = +b only, the θ = 0 points from the sweep); bias O(b).
- same seeds and data order in all cells (paired).
Noise: with independent per-point loss noise σ, sd((H1)_g) = σ/(2ab) per seed, so sd(w_g) ≈ σ/(2abc)/√N.
CPU shape (round 2 §6.2: σ = 0.02–0.04 nats, bowl 0.05 nats over ±0.75 octaves, c ≈ 0.18 nats/octave²): a = b = 1 gives
sd(w_g) ≈ 0.08/√N per seed (0.33/√N at a = b = ½). ±0.05 needs about 3 seeds at a = b = 1; resolving w_g against 0.17 at 2σ
needs N ≈ 1–2, against 0.08 N ≈ 4. Bias: fourth-order terms, 10–20% in the toys at a = b = ½; check with a second stencil.
Direct alternative: refit the optimum with θ_g = ±1 (two 7-point curves): w_g = −Δs*/Δθ_g; 14 runs per seed, no stencil bias.
NUM is running the corner design (`work3/NUM/A.jsonl`); it was not complete when this was written and is not used here.

## 7. Open
- w_g for the demo's block-0 readers (measurement of §6; no derivation).
- Premise F_g itself (round 2: not the mechanism on frozen reads). With trained features c° is not derived.
- T5 is proved for rate-additive GD/SGD. For Adam/sign the per-group normalisation breaks additivity; the toys follow T1
  (which needs nothing), not T5.
- No interior RA pair with opposite signs of w_g at matched step-1 shares was found (4000 random draws).
- FD truncation bias and the third-order asymmetry of the shift.
