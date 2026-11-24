# S2 hand-back: weight of one group's crossover in the shared-lr optimum

Work dir: `<scratch>/work3/S2` (`DETAILS.md`, `toys.py`, `wlib.py`, `scan.py`, `exp1.py`, `modes.py`, `drift_table.py`, `.out` logs, `NEEDS.md`). Nothing fitted. Octaves (log2 lr); brackets are SE in the last digits; drift positive = optimum rises with width.

## 0. Result
- The weight identity is proved and holds in the toys.
- w_g is **not derivable** from group-local statistics (proof plus an exact counterexample pair). It is a rate share on the modes that carry lr-curvature at the horizon.
- The demo's w_g for block 0's wq/wk/wv stays **undetermined**. It is measurable with 4 extra runs per seed at one width.
- Under premise F_g the crossover channel stays inside τ for any fan if |w_g| ≤ 0.166.

## 1. Functional

**T1 [proved].** Premises: F is C² in θ (per-group log lr) near θ⁰ = s₀1; 1ᵀ∇F(θ⁰) = 0; c := 1ᵀH1 > 0. Then s ↦ F(s1+δ) has a unique local minimiser with

s*(δ) − s₀ = −Σ_g w_g δ_g + o(|δ|), w_g = (H1)_g/1ᵀH1, Σ_g w_g = 1.

Proof: implicit function theorem on 1ᵀ∇F(s1+δ). Not needed: ∇F = 0, H ⪰ 0. H is taken at the shared optimum, which is generally not a per-group optimum.

**T1' [proved]. What "mis-scaling" means.** If L_n(θ) = F(θ − c°(n)) + a(n) near the optimum, then δ = c_rule − c°. Local version: with ċ° := −H⁻¹∂_ν∇L_n (ν = log2 n), ds*/dν = Σ_g w_g(ċ°_g − ċ_g). c° is the translation velocity of the landscape, not the per-group optimum.

**T2 [proved, second order]. Costs.** With g = ∇F(θ⁰):
- Retuned cost: gᵀδ + ½δᵀ(H − H11ᵀH/1ᵀH1)δ. **Correction to the prompt:** its formula drops gᵀδ, which vanishes only at a full per-group optimum.
- Transfer regret (proxy-tuned shared lr used at the target): ½(1ᵀHδ)²/1ᵀH1 = ½cΔ²; for one group ½c·w_g²δ_g².

**T3 [proved]. Range of w.**
- H ⪰ 0 ⇒ w_g² ≤ H_gg/1ᵀH1.
- H ≥ 0 entrywise ⇒ w ∈ [0,1].
- Decoupled groups: w_g = F_g''(s₀)/ΣF''; negative iff g sits on the concave part of its own loss-vs-lr curve (under-stepped).
- Unbounded in general: H = [[1,−2],[−2,5]] is positive definite with w = (−½, 3/2).

**T4 [proved inside a one-step greedy model; fails over a run].** w_g = 2κ_g − α_g, with α the aligned-gain share and κ the curvature-row share including cross terms. On the exact pair below it gives −0.172 for both networks; the true weights are 0.115 and 0.825.

**T5 [proved]. Rate-additive class** (GD/SGD, L = Σ_k L_k(log μ_k), μ_k = Σ_g η_gλ_gk):

w_g = Σ_k ρ_gk h_k / Σ_k h_k,

with ρ_gk group g's share of mode k's rate and h_k the mode's log-rate curvature of the final loss.
- If all h_k ≥ 0: min_k ρ_gk ≤ w_g ≤ max_k ρ_gk.
- A mode not yet fit at the horizon has h_k < 0 and gives its drivers negative weight.
- Near a stability wall, w_g is the rate share on the stiffest mode.
- Check (exact recursion, 6 random networks, 3 groups × 6 modes): theorem equals the FD Hessian to 4 digits; direct optimum shift at δ = −0.1 deviates by at most 0.016.

**T5' [heuristic]. Continuous-time form:** w_g = [⟨(κ−1)ρ_g⟩_π + ϕ_g]/⟨κ⟩_π, π_k ∝ e_kκ_ke^{−κ_k}, ϕ_g the group's share of a degree-1 noise floor. It gives w_g ∈ [−1/⟨κ⟩, 1+1/⟨κ⟩]. It is within 0.01–0.07 of exact on generic networks and fails by O(1) near the wall or off steady state.

## 2. Impossibility for group-local statistics

- **(a) [proved].** Decoupled family F = F_g + K·F_r. Group g's fan h_g(t), gradients, curvature moment, parameter count, ∂L/∂θ_g everywhere and even H_gg are identical for all K under Adam/sign. w_g = H_gg/(H_gg + K·H_rr) takes every value in (0,1).
- **(b) [numerical, exact recursion; `modes.out` §3]. Shares do not help.** Group g's mode is identical in A and B. The rest's modes are matched in Σe, Σλe, Σλ²e, Σλ²σ². Step-1 statistics agree to 5 digits: g's gain 1.47093, own curvature 0.57190, own noise 0.06045, gain share 0.32530, curvature-row share 0.07645, initial loss 2.94875. Weights: **0.115 against 0.825** (direct shift 0.140 / 0.824). Both optima are interior.
- **(c) [numerical, exact].** g's mode is the only loaded one and stays unfit; the rest is a noise floor: w = (−1.07, +2.07), direct shift (−1.07, +2.08). This optimum is degenerate (nothing is learnt there).
- **Minimal sufficient quantity:** (H1)_g = ∂_θg∂_sL and c = ∂_s²L at the shared optimum; equivalently w_g = −∂s*/∂θ_g.

**Cheapest measurement.**
- 4 corner runs per seed at one width, L(s₀±a, θ_g=±b): (H1)_g = [L₊₊−L₊₋−L₋₊+L₋₋]/(4ab).
- c comes from the existing shared curve on the same stencil; no extra runs.
- A one-sided variant needs 2 runs, with bias O(b).
- Noise: sd(w_g) ≈ σ/(2abc)/√N. At CPU shape (round 2 §6.2: σ 0.02–0.04 nats, c ≈ 0.18 nats/octave², my estimate from the 0.05-nat bowl) that is 0.08/√N at a = b = 1 and 0.33/√N at ½. About 3 seeds give ±0.05.
- Stencil bias in the toys is 10–20%.
- Stencil-free alternative: refit the optimum at θ_g = ±1 (14 runs per seed).

## 3. Toys [numerical]

Adam (0.9, 0.95), demo schedule, T = 128. Weights come from FD on seed set A; optimum shifts from the disjoint set B. Planted series: δ_g(n) = ½log2((1+h/n)/(1+h/n₀)) with h = 300, n₀ = 256. The network is the same at every "width", so premise T holds by construction. m = log2 rule constants per group.

- (a) LinToy: embedding 64×32 → read 8×32, quadratic loss.
- (b) MlpToy: embedding → relu 32×32 → softmax 16×32.

| case | group | w (FD) | planted n = 2048: predicted | measured |
|---|---|---|---|---|
| lin m = (0,−5), 8+8 seeds | E | +0.632(13) | +0.291(6) | +0.299(6) |
| | W | +0.270(14) | +0.125(6) | +0.152(19) |
| lin m = (8,−5) | E | +0.983(3) | +0.453(1) | +0.456(4) |
| | W | +0.021(3) | +0.010(2) | +0.006(1) |
| lin m = (−10,−5), 24+24 | E | −1.53(1.02) | −0.70(47) | −0.81(23) |
| | W | +2.59(1.09) | +1.19(50) | +0.86(14) |
| mlp m = (0,−3,−3), 12+12 | E / W1 / W2 | .365(109) / .259(98) / .397(42) | .168(50) / .119(45) / .183(20) | .234(45) / .165(31) / .264(49) |
| mlp m = (0,−8,−3) | E / W1 / W2 | .480(44) / −.007(43) / .490(47) | .221(20) / −.003(20) / .226(22) | .246(57) / .026(64) / .213(51) |
| mlp m = (6,−3,−3) | E / W1 / W2 | .436(71) / .076(43) / .338(52) | .201(33) / .035(20) / .156(24) | .201(70) / −.019(95) / .181(64) |

- **Fit.** 14 of the 15 planted rows agree within 2 combined SE; lin m = (8,−5) W misses at 2.2σ (+0.010(2) against +0.006(1)).
- **Stencil bias.** Lin-rule W is 3σ off at δ = −1 (0.336(15) against 0.270(14)); the b = 0.25 stencil gives 0.300(17). Σw = 0.92–1.00 across the lin scan; in the MLP it ranges 0.68–1.17 with SEs 0.08–0.35.
- **Asymmetry.** MLP shifts are larger for δ < 0 and smaller for δ > 0 (E: +0.364(53) at −1, −0.187(65) at +1). This is third order.
- **Cases found.** w ≈ 1 and ≈ 0: lin m = (8,−5). w ≈ 0: under-stepped W1 in the MLP. w < 0 and > 1: lin with E nearly frozen; the direct shift at δ_E = −1 is −1.50(21), 7σ. The FD weight there is noisy (c = 0.0057(64)).
- **Regret ½cw²δ².** 0.00044 against 0.00045(6); 0.00115 against 0.00110(10). MLP regrets are inside noise.
- **PSD bound fails at the rule.** √(H_gg/c) is exceeded by 0.02–0.05 in three LinToy cells. Do not use it as a shortcut.

## 4. Demo: drift per unit weight [heuristic, premise F_g]

Premise F_g: group g's ideal lr keeps its own-output step width-free. The rule's step is ∝ √(1+h/n), so it shrinks toward the plateau, δ_g < 0, and the optimum **rises**:

drift_g(n→2n) = + w_g·½log2((1+h_g/n)/(1+h_g/2n)).

| h | 256→512 | 512→1024 | 1024→2048 | secant | w_max first doubling | w_max secant |
|---|---|---|---|---|---|---|
| 40 | 0.051 | 0.027 | 0.014 | 0.030 | 1.64 | 2.74 |
| 100 | 0.109 | 0.062 | 0.033 | 0.068 | 0.76 | 1.22 |
| 300 | 0.227 | 0.147 | 0.087 | 0.154 | 0.37 | 0.54 |
| 2600 | 0.438 | 0.390 | 0.321 | 0.383 | 0.19 | 0.22 |

- The factor is below ½ for every h, so **|w_g| ≤ 2τ = 0.166 is safe at any fan**.
- If the remaining weight 1 − w_g sits on collapsed reads at h_c = 27 under the same premise, w_max at h_g = 300 is 0.25 (first doubling) and 0.47 (secant); at h_c = 43 it is 0.17 and 0.42. The collapsed reads alone use 0.035–0.054 of τ at the first doubling.
- Caveat: round 2 §1 found F is not the mechanism on frozen reads. The table sizes the crossover channel alone; it is not the demo drift.

**w_g for block 0's q/k/v: not derived.** What can be said:
- [closed form, declared unigram] 1/Σp_v² = 129.3. The probe's unweighted P_x is 125–132. The fan stays high because token embeddings are near-orthogonal.
- [heuristic, init only] The same orthogonality suppresses the branch. Every q/k/v update acts through the pooled embedding Σ_j a_ij x_j. Its norm² share, averaged over positions 1…1024, is 0.015 (uniform attention) to 0.025 (std-1 logits), amplitude 0.12–0.16. That suggests small weight early. It does not survive embeddings acquiring a shared mean.
- "q/k gradients are second-order small at uniform attention" is false here: QK-norm at head dim 64 gives init logits of std ≈ 1 [my reading of `llama.py`, not simulated], and ∂out/∂logit is first order.
- Parameter share is 1.5n² of 43n² hidden entries (3.5%). By §2 a count is not a weight.
- Minimal premise for the gate: the measured lr-Hessian row-sum share of block 0's readers satisfies |w_g| ≤ 0.17, or ≤ 0.37 at h ≤ 300 with the rest crossover-free.

## 5. NUM
`NEEDS.md` was written at the start (corners at s₀±1, θ_g=±1 for block 0's wq/wk/wv, then H_gg, then a second width). NUM is running that design (`work3/NUM/A.jsonl` had one seed of one class when I looked). It is not used here.

## 6. Failed / open
- T4 (greedy) and T5' (near the wall) fail as stated above.
- T5 is proved only for rate-additive GD/SGD. Adam's per-group normalisation breaks additivity; the Adam toys test T1, not T5.
- No interior rate-additive pair with opposite signs of w_g at matched step-1 shares was found (4000 draws). The pair differs in size (0.115 against 0.825), not sign.
- Premise F_g and the ideal exponent c° are not derived for trained features.
- FD truncation bias (10–20%) and the third-order asymmetry are not corrected.
- No real-width toy was run; δ was planted at fixed width only.