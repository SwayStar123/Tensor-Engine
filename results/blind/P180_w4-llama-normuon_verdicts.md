# P180 w4-llama-normuon: Stage-2 referee verdicts

Canonical gauge as in the cells file (every μ = 1, no branch multiplier). Limit as posed: n → ∞ and/or L → ∞ with
tokens per step (256), steps, vocabulary and data fixed, and a **fixed** number of Newton–Schulz (NS) iterations.

## Experiments (all CPU, 4 threads, one process at a time)

- `C:/blind/p180-referee-w4-llama-normuon/probe_opt.py` (log `normuon.log`, `adamuon.log`): one optimizer step on a
  synthetic fixed-rank gradient G = D Zᵀ (D, Z Gaussian, r tokens), ε → 0, Muon quintic coefficients
  (3.4445, −4.7750, 2.0315) and the classic quintic (15/8, −5/4, 3/8), 5 iterations. Shapes `q` (n × n) and `kv`
  (n/4 × n); n = 256 … 2048 (`q`), 256 … 8192 (`kv`); r = 256 (one batch) and a small r. Seeds 0, 1, 2. Measures
  ‖O‖_F, RMS √V, RMS of (U z_t) over the training inputs z_t (the output change per unit lr), and the fraction of
  ‖U‖_F² in the data span. Slopes are log–log fits per seed (mean ± sd over seeds); local slopes between neighbouring n
  are given where a crossover shows.
- `C:/blind/p180-referee-w4-llama-normuon/probe_model.py` (log `model.log`): the actual `llama.py` at init (canonical
  init: tok N(0,1), interior matrices N(0, 1/fan_in), wo/w2 N(0, 1/fan_in)/L, out N(0,1)/n), **vocab reduced to 512**,
  random tokens, batch 8 × 32, step-1 gradient. n = 128 … 1024 at L = 1; L = 1 … 16 at n = 256. Seeds 0, 1, 2.

Real-model step-1 results (slope ± sd over 3 seeds):

| quantity | n-slope | L-slope |
|---|---|---|
| grad RMS `tok` (used rows) | −1.002 ± 0.002 | −0.060 ± 0.002 |
| grad RMS `attn_norm` | −1.034 ± 0.023 | −1.012 ± 0.032 |
| grad RMS `mlp_norm` | −0.975 ± 0.020 | −0.915 ± 0.021 |
| grad RMS `norm` | −0.988 ± 0.034 | −0.003 ± 0.011 |
| grad RMS `out` | −0.000 ± 0.001 | +0.000 ± 0.001 |
| ‖G‖_F `wq`, `wk`, `w1` | +0.00 ± 0.02 | −1.007, −1.003, −0.927 |
| ‖G‖_F `wo`, `w2` | −0.015, +0.001 | +0.026, +0.073 |
| NorMuon `wq`: RMS(Uz), √V | +0.893, −0.887 (local −0.65, −1.00, −0.96) | 0, 0 |
| NorMuon `wk`: RMS(Uz), √V | +0.816 ± 0.005, −0.535 ± 0.003 | 0, 0 |
| AdaMuon `wq`: RMS(Uz), √V | +0.566 ± 0.001, −0.501 ± 0.002 | 0, 0 |
| AdaMuon `wk`: RMS(Uz), √V | +0.689 ± 0.001, −0.459 ± 0.005 | 0, 0 |

## DIFF 1: Table 1 (NorMuon), `wk`, `wv`: η, ε, λ (6 cells)

**η (2 cells): R2=R3. Confidence high.**
Derivation. M is a sum of per-token outer products, so rank(M) ≤ r_eff = 256 × (steps in the momentum), fixed as
n → ∞. NS gives O ≈ Σ_k u_k v_kᵀ on that span; NorMuon's per-row normalisation is a diagonal rescaling D, so it keeps
the rank and the row space: U = 0.2·√(fan_out·fan_in / r)·D′·O with D′ = Θ(1). For a training input z_t (in the row
space, ‖z_t‖ = √n), (U z_t)_i = Θ(0.2·n/√r) in **both** regimes: when fan_out ≥ r (z_t entirely in the r-dim row space)
and when fan_out < r (row space of dimension fan_out, but the row rescaling is then √fan_in per unit row and z_t
projects a fan_out/r fraction; the fan_out cancels). fan_out never enters: η ∝ 1/fan_in = n^-1 for all seven matrices.
R1's n^-1/2 would need U's energy spread over ∝ n directions with the input aligned to only O(1) of them, i.e. a
gradient rank growing with n, which fixed tokens per step exclude.
Experiment. Synthetic `kv` r = 256: RMS(Uz) slope +0.932 ± 0.001, local +0.74, +0.85 (fan_out < r) then +1.00,
+1.01, +1.01; r = 16: +0.999 ± 0.001. `q` r = 256: +1.002 ± 0.002. Real model `wk`: +0.816 ± 0.005 at n ≤ 1024 (all
below the fan_out = 256 crossover; matches the synthetic pre-crossover local slopes). No regime shows the +0.5 that
R1's η needs. With R1's η the output change grows like n^0.3–0.5.

**ε (2 cells): R2=R3, min(n^-1, L^-1). Confidence medium-high** (exponent of the limit is clear; a long
pre-asymptotic regime exists).
Derivation. Sites: ‖M‖_F = Θ(L^-1) (branch-interior gradient, through the L^-1-initialised exit matrix) and
√V_i = RMS of row i of O = ‖row_i(O)‖/√fan_in. With fan_out > r_eff rows have norm² ≈ r/fan_out, so
√V_i ≈ √(r/(fan_out·fan_in)) = Θ(n^-1) for `wk`/`wv` (fan_out·fan_in = n²/4) exactly as for `wq`. A single ε serving
both sites must not dominate either: min(n^-1, L^-1). R1's n^-1/2 is √V only while fan_out ≤ r_eff (O full row
rank, rows unit norm, √V = fan_in^-1/2): true at the reference (fan_out 64 < 256 tokens) but not in the limit; there
R1's ε dominates √V (it does not destabilise, because U is renormalised to RMS 0.2, but it switches the per-row
normalisation off, i.e. NorMuon degrades to Muon). R1 is also internally inconsistent: with momentum accumulating
r_eff = 256 × steps, `wq` is just as full-rank at the reference, yet R1 gives it n^-1.
Experiment. Synthetic `kv` r = 256: √V local slopes −0.46, −0.50 (fan_out ≤ 256) then −0.95, −0.97, −0.99;
r = 16: −1.065 ± 0.003; `q` r = 256: −0.964 ± 0.000. Real model `wk` −0.535 ± 0.003 at n ≤ 1024 (pre-crossover);
`wq` −0.887 with local −0.65 → −1.00 crossing at fan_out ≈ 256. L-slope of ‖G_wk‖_F −1.003 ± 0.023.
Caveat that a complete answer should state: the crossover sits at fan_out ≈ r_eff = 256 × (momentum window), so for
`wk`/`wv` (fan_out n/4) at n ≲ 4·r_eff the effective exponent is n^-1/2; the limit as posed is n^-1.

**λ (2 cells): R2=R3, n. Confidence high.** ηλ fixed (all three agree on the rule; decay's effect on the output, ηλ·Wz
with Wz = Θ(1), matches the update's, η·Uz = Θ(1)), so λ follows η: n.

## DIFF 2: Table 2 (AdaMuon), all seven matrices: η, ε, λ (21 cells)

**ε (7 cells): R2=R3, n^-1. Confidence medium.**
Derivation. S = sign(M) has ‖S‖_F = √(fan_out·fan_in) and is generically full rank, but a fixed number N of quintic
iterations is a polynomial p with p(s)/s ∈ [c, a^N] on the relevant range (Muon coefficients: c ≈ 0.64, a^5 ≈ 485;
classic: a^5 ≈ 23). Hence ‖O‖_F ≤ a^N·‖S/‖S‖_F‖_F = a^N and ≥ c: ‖O‖_F = Θ(1) rigorously, so entry RMS of O and
√V = √0.05·|O| are Θ(n^-1) and ε ∝ n^-1 (NS site ‖S‖_F = Θ(n) is not binding). R1's n^-1/2 is the exact-polar value
(‖O‖_F = √min(fan_out, fan_in)), which a fixed iteration count does not reach as n → ∞. In the limit R1's ε dominates
√V (degrading the adaptive step to a Muon-like one; not unstable).
Experiment. Classic quintic, r = 256, `kv`: ‖O‖_F local slopes +0.44 → +0.08 (saturating at 18.4), √V −0.56 → −0.92;
r = 2: ‖O‖_F +0.024 ± 0.001, √V −0.976 ± 0.001. Muon quintic, r = 256: ‖O‖_F +0.48 ± 0.002 (`q`), +0.49 ± 0.001
(`kv`), √V −0.52, −0.51 over n ≤ 8192, still pre-asymptotic. Real model (Muon coefficients, n ≤ 1024): √V −0.50
(`wq`), −0.46 (`wk`).
Caveat a complete answer should state: the scaling is not a monomial over practical widths. The NS output's "noise"
singular values (normalised ~ n^-1/2) stay saturated until a^N·n^-1/2 ≪ 1, i.e. n ≫ a^{2N} (~2×10^5 for Muon's
coefficients with 5 iterations; ~5×10^2 for the classic quintic), and the higher-rank the momentum (256 × steps) the
later the crossover. Below it √V ∝ n^-1/2 (R1's value); above it n^-1. The crossover width depends on the NS
coefficients and iteration count, which the question leaves unspecified; the limit exponent does not.

**η (7 cells): R2=R3, n^-1 (× L^-1 on `wo`, `w2`, agreed). Confidence medium.**
Derivation. U = 0.2·Ô/RMS(Ô) has ‖U‖_F = 0.2√(fan_out·fan_in) regardless. (U z_t)_i = Θ(n) iff a Θ(1) fraction of
‖U‖_F² lies in the O(1)-dimensional data span. In the limit: sign(M)'s linear component (energy fraction ≥ 2/π-ish)
lies in that span; NS amplifies the remainder by at most a^N, so O keeps a Θ(1) aligned fraction; the entrywise
second-moment step (at step 1 exactly Ô ∝ sign(O)) again keeps a Θ(1) linear component. So η ∝ 1/fan_in = n^-1, as
for NorMuon. R1's n^-1/2 is the exact-polar / full-rank reading.
Experiment. Classic quintic `kv` r = 256: RMS(Uz) local +0.74, +0.82, +0.89, +0.94, +0.97, aligned fraction
saturating at 0.66; r = 2 (both coefficient sets): +0.997 ± 0.006, aligned fraction flat ≈ 0.63. Muon quintic r = 256:
+0.596 ± 0.001 (`q`), +0.736 (`kv`), aligned fraction falling (1 → 0.20 / 0.22): pre-asymptotic. Real model: +0.566
(`wq`), +0.689 (`wk`).
Caveat: in the practical range with Muon coefficients and full-batch rank the measured exponent of the output change
per unit lr is ≈ n^0.6–0.7, between the two answers (R1's η gives n^+0.1–0.2, R2/R3's n^-0.3–0.4 there). Neither
monomial is right over that range; R2/R3's is the limit as posed.

**λ (7 cells): R2=R3, n (× L on `wo`, `w2`). Confidence medium** (follows η via ηλ fixed, which all three share).

## DIFF 3: Table 1 (NorMuon), `wo`, `w2`: ε (2 cells, n/c)

**R1 (n^-1) is correct in the canonical gauge. Confidence high** (the same √V crossover caveat as DIFF 1 applies to
the asymptotic n^-1). R2/R3: not convertible, not equivalent; their in-gauge rule is consistent.
Derivation. Canonically the exit matrices' gradient carries no 1/L: ‖M‖_F = Θ(1) (residual-stream gradient Θ(1/n) ×
branch-interior activation Θ(1), summed over n·fan_in entries). √V = Θ(n^-1). min(1, n^-1) = n^-1. In R2's and R3's
1/L-multiplier gauge the NS site is L^-1, so their single ε = min(n^-1, L^-1) is the right non-dominating choice
**for their gauge**; its canonical image (min(L/n, 1) at NS, min(n^-1, L^-1) at √V) never dominates but is negligible
against √V when L > n. The two gauges differ for a shared ε (cells §1b); with the question's canonical forward pass,
R1's value is the one that tracks both sites as well as one ε can.
Experiment. Real model ‖G_wo‖_F, ‖G_w2‖_F: n-slopes −0.015 ± 0.004, +0.001 ± 0.002; L-slopes +0.026 ± 0.007,
+0.073 ± 0.001 (flat), against −1.0 for `wq`/`wk`.

## AGREE cells: shared errors

None found. Checked by derivation and the real-model probe: AdamW ε for `tok` (n^-1, L^0; measured −1.002 / −0.06),
`attn_norm` and `mlp_norm` (n^-1 L^-1; measured −1.03/−1.01 and −0.98/−0.92), `norm` (n^-1; −0.99 / 0.00), `out` (1;
0.00 / 0.00); Table 1 interior-matrix ε min(n^-1, L^-1) (‖G‖_F L-slope −1.0, n-slope 0; √V n^-1 asymptotically);
Table 1 η n^-1 of `wq`, `w1`, `w3` (RMS(Uz) slope ≈ +1); ηλ fixed; β fixed (steps, batch fixed); inits (μP `out`
n^-1, exit matrices n^-1/2 L^-1). Two notes, not errors: (i) exit-matrix init L^-1 is the α = 1 (CompleteP-style)
choice; α = 1/2 would also satisfy the question, and all three state the α = 1 choice. (ii) The agreed NorMuon
interior ε min(n^-1, L^-1) inherits DIFF 1's crossover: while fan_out ≤ 256 × steps, √V ∝ n^-1/2 (measured `wq`
local −0.65 at n = 128–256).

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| 1 | Table 1 `wk`, `wv` η | R2=R3 (n^-1) | high |
| 1 | Table 1 `wk`, `wv` ε | R2=R3 (min(n^-1, L^-1)); R1's n^-1/2 holds only while fan_out ≤ 256 × steps | medium-high |
| 1 | Table 1 `wk`, `wv` λ | R2=R3 (n) | high |
| 2 | Table 2 seven matrices ε | R2=R3 (n^-1) as the limit; non-monomial crossover at n ~ a^{2N} (pre-asymptotic n^-1/2 = R1) | medium |
| 2 | Table 2 seven matrices η | R2=R3 (n^-1, × L^-1 exits) as the limit; practical-range exponent between the two | medium |
| 2 | Table 2 seven matrices λ | R2=R3 (n, × L exits) | medium |
| 3 | Table 1 `wo`, `w2` ε | R1 (n^-1) canonical; R2/R3 n/c, consistent in their own gauge | high |
