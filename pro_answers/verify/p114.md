# P114 referee report

**Verdict.** P114 (`pro_answers/p114.txt`) is careful and its proved steps hold up: I found **no WRONG proved claim**.
Every lemma, identity and counterexample I re-derived or executed is right. It does not, however, deliver the theory the
prompt asked for. Its own §12 says so, and the gaps are large:

- **Target 1 (recursions):**
  - Forward covariance maps and jet/reverse rules: delivered and correct.
  - An exact finite-width readout integration: delivered and correct (§4). This is the answer's most useful result.
  - The limit **tangent/kernel** recursion for hidden groups inside attention / GDN / KDA: not delivered.
  - The sign / damped-Adam limit recursion: not delivered.
- **Target 2 (premises):** only M4 for MLP/SwiGLU under SGD is proved (§5). E, M_W and D are not proved for any
  attention, GDN or KDA group.
- **Target 3 (the O(1/n) rate and its coefficient):** reduced to unproved fluctuation hypotheses (§7). The 12·b∞ was
  "not reproduced". I reproduce it here: it is a difference of large terms.
- **Target 4 (sign and Adam):** sharp abstract bounds (§8). The new general-K sign expansion (§9) is **correct**
  (verified for K = 2, 3, 5, 8).
- **Target 5 (cross-architecture ratio):** reduced to per-model evaluation (§10). Correct but thin; no
  attention-vs-GDN coefficient.
- **Target 6 (depth):** elementary bounds only.

The three counterexamples of §1 are correct and important for the engine's stated hypotheses:
- heavy-tailed embeddings break the kernel-bias rate (n^{1−ρ});
- a zero-logit gradient atom gives sign descent an n^{−½} term and a wrong frozen-residual limit;
- the damped-Adam ε → 0 error has no universal rate.

A second correct catch: the prompt's statement "T flips with R" has the parity reversed. T is R-even and W is R-odd; the
conclusion E[r₀ᵀW⁰] = 0 survives.

**Where things are.** Branch `cl-referee-p114`, directory `referee/p114/` (scripts, logs, this report). Nothing is on
master.
- Scripts run on CPU in float64. Each prints PASS/FAIL and ends with its FAIL count.
- Every check compares against a stated prediction and could fail. Statistical checks of a formula carry a control (a
  plausible wrong formula) that is shown to fire; algebraic identities are checked to rounding.
- Failures of my own checks are listed in "Check failures" below with their cause; none is a failure of the answer.

**Executed networks** (`net.py`): μP pre-RMSNorm residual networks, x⁰ = W⁰X (d₀ = 6), ε = 0.1, final RMSNorm, untied
R ~ N(0, 1/n²).
- Data: K = 3, B = 4 training sequences plus 1 held-out sequence, length 3, labels index mod K.
- Blocks:
  - MLP (tanh) and SwiGLU;
  - causal softmax attention: scores q·k/d_h, d_h = 8, n/8 heads;
  - GDN: L2-normalised q and k, sigmoid β, sigmoid decay, per-head RMS_{0.01} over d_v = 8, silu output gate, W_o.
- Steps: SGD (η = 1), sign (1/fan_in), damped Adam g/(|g| + ε_A) (1/fan_in, ε_A = 0.03/n ≈ the median |g|).
- Jets: T and W are exact (nested forward mode) and match finite differences for all 16 groups (`jetcheck.py`).
- P83's network (tanh, L = 2, block-0 W_up, SGD) is reused unchanged (`resmlp.py`).

## Claims

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| §1.1 heavy-tailed embeddings: ‖EK_n − ηq∞I‖ ≥ ηC_ρn^{1−ρ}; (1.2) gain gap; L² tangent rate fails | proved | **CORRECT** | Re-derived (reciprocal identity, max-event bound). Executed readout model, ρ = 1.5: q∞ − Eq_n is above C_ρn^{1−ρ} at n = 10…1000, with log-log slope −0.48 (pred −0.5). Gain gap above (1.2)'s bound. Control ρ = 3: slope −0.93. |
| §1.2 sign readout: (1.3)–(1.5), the n^{−½} term (1.6), frozen-residual limit wrong (1.7) | proved | **CORRECT** | Executed model (actual sign step on R) against the exact formulas, n = 4, 64: \|z\| ≤ 1.7. √n(A_n − A∞) → 0.118480 (pred 0.118480). Remainders inside the stated bounds up to n = 10⁶. n(A_n − A∞) doubles from n = 10⁴ to 4·10⁴. E‖T − T⁰‖² = 4η²c²p(1−p): z ≤ 0.33. |
| §1.3 damped Adam: (1.8) ηλ/2 ≤ ηc − A ≤ 2ηλ, so no universal width rate | proved | **CORRECT** (elementary) | Executed: gap/λ = 1.75, 1.27. The point is that width error and damping error must be separate terms. |
| (2.1)–(2.2) clamp / RMSNorm derivative bounds | proved | **CORRECT, loose** | The sup of ‖D²[v/√(\|v\|²+1)]‖ is 0.86 ≤ 6. |
| (2.3) inverse-χ moments and thresholds (L^{2+δ}: d > 4 + 2δ; M4: d > 8) | proved | **CORRECT** | MC within 0.5%. |
| §2.1 "with τ = 10⁻¹² all head-jet moments are finite" | proved | **CORRECT; practically empty below d_k = 8** | Clamped M4 ~ τ^{d_k−8}: 10³⁶ at d_k = 5, log(1/τ) ≈ 28 at d_k = 8, unclamped-finite at d_k ≥ 9. |
| (2.4), (2.5) hard-clamp surface term in the curvature of the expected loss | proved | **CORRECT; negligible at the shipped clamp** | Gaussian reweighting E[ℓ(X)(X₁²−1)] against the a.s. jet, d = 3, 5, τ = 1: agreement to 10⁻⁸. At τ = 10⁻¹², d = 8 the term is f_χ(τ)/τ ≈ 2·10⁻⁷⁴. |
| (3.1)–(3.4) linear, elementwise and RMSNorm jets | proved | **CORRECT** | Autograd: 4·10⁻¹⁶. |
| (3.5)–(3.6) mixed moments through the norm and the residual | proved | **CORRECT** | Re-derived term by term. |
| (3.7) MLP, (3.8) SwiGLU, (3.9) attention, (3.10) any fixed head (GDN) forward maps; (3.11) | proved | **CORRECT** | Executed block Grams against head-law MC, n = 64…1024: max z 2.3–3.1 at n = 1024. Controls are rejected with z 10.9 to 37.6: Q₀ for N; no N_st factor; mean attention weights; v independent across positions. |
| §3.2 "at fixed d_k attention does not become uniform as n → ∞" | proved | **CORRECT** | Consistent with the prompt's O(1/d) estimate (heads → ∞ at fixed d). Confirmed by the mean-P control above (z 15.6). |
| §3.2 Gaussian-dimension counts (2Md_k; M(2d_k + 2d_v + 2); conv c(2d_k + d_v)) | proved | **CORRECT** (counting) | KDA's side and order of decay are rightly left unspecified. |
| §3.3 softmax jets and attention reverse rules; (3.12) delta-rule reverse rules; (3.13) | proved | **CORRECT** | Autograd: ≤ 2·10⁻¹⁶. |
| (3.14) ‖S_t‖_F, ‖o_t‖ ≤ Σ‖v_u‖ | proved | **CORRECT** | 2000 random cases, β ∈ [0, 1]: no violation. |
| (3.15)–(3.17) covariances do not determine E[X sign Y]; Gaussian formulas | proved | **CORRECT** | MC within 2·10⁻³. |
| (4.1)–(4.3) frozen-residual SGD readout integration | proved | **CORRECT** | P83 network: T⁰ = −Σw Z B_s Zᵀ r⁰_s draw by draw (10⁻¹⁵). (4.1)–(4.2) against 4·10⁵ readout draws on fixed tapes: \|z\| ≤ 0.26. A control without the Wishart terms is rejected (z 138–205). (4.3) recovers item 7's K/m. |
| (4.4)–(4.8) realised-residual readout conditioning (SGD, Adam, sign) | proved | **CORRECT** | Re-derived (orthogonal Gaussian decomposition; truncated-normal first moment). The cost is O(P·n) per tape, as stated. |
| (4.9) Gaussian conditioning with transpose reuse | proved | **CORRECT** | Re-derived: A₀ meets both constraints and is ⊥ to {C = (I−UU⁺)C(I−XX⁺)}. |
| (5.1) conditional readout fourth moment | proved | **CORRECT, loose** | Re-derived. P83 network: the bound is 38–57 against E‖T‖⁴ = 3·10⁻⁷ … 1.4·10⁻⁶ (×10⁸). sup E E_s⁴ = 0.015, 0.011, 0.010 at n = 64, 256, 1024 (bounded). |
| (5.2)–(5.4) explicit uniform Jacobian bound: **M4 closed** for fixed-depth MLP/SwiGLU, SGD | proved | **CORRECT** (structure); constant vacuous | Net bound, Schatten–Hölder split (n^{1/(2s)} per diagonal factor) and path expansion re-derived. Constants not re-derived term by term. For tanh, L = 2, ε = 0.1: J = 7.7·10⁷, so (5.4) is ≈ 5·10⁶⁶ (`logs/m4.log`). |
| (6.1)–(6.3) transfer theorem with explicit constants | proved, conditional | **CORRECT, loose by √n** | Re-derived. On P83's numbers at n = 256: the gain bound 0.013 against an actual \|A_n − A∞\| ≈ 5·10⁻⁵. |
| §6 "data has signal does not imply a* > 0 for every group" | proved | **CORRECT** | Executed: GDN W_o has a∞ ≈ 0 on this data (a = −8·10⁻⁵ ± 5·10⁻⁵ at n = 512). Its κ is undefined. |
| §7.1 parity: T is R-even, W is R-odd; the prompt's "T flips with R" is reversed; (7.2) | proved | **CORRECT** (catches a prompt error) | Re-derived. |
| (7.3)–(7.5) second-order expansion; (7.6)–(7.7) fluctuation recursion | proved, conditional | **CORRECT; GAP for target 3** | Taylor algebra re-derived. The hypotheses (innovation covariance S_ℓ, bias b_ℓ) are computed for no block. |
| (7.8)–(7.9) frozen-SGD 1/n coefficient | proved | **CORRECT** | Assembled from the exact (4.2) on 600–4000 tapes per width. It is the dominant part of the measured 12·b∞; see R2. |
| §7.3 "the 12·b∞ is not determined; not reproduced" | — | **GAP** (closed here) | R2: frozen GGN +(22–28)·b∞ = Σ ≈ +18 to +21, Wishart ≈ +10, kernel bias ≈ −3 to −6; realised-logit GGN +0.25·b∞; network curvature −12 to −15·b∞. The sum, 12–14·b∞, matches. |
| (8.1)–(8.2) sign perturbation with an atom term; optimality | proved | **CORRECT** | Optimality example executed: mismatch t^α, ‖Δ‖_p^p = 2^pα t^{α+p}/(α+p) within 3%. |
| (8.3) contraction rate n^{−α/(4(α+2))} | proved, conditional | **CORRECT** | Hölder re-derived. It needs A₀ = 0, a coupling and an L⁴ weight. |
| (8.4)–(8.9) Adam-to-sign smoothing | proved | **CORRECT** | (8.5) by quadrature to 10⁻⁸; (8.6) holds. |
| (9.1)–(9.6) general-K realised-residual sign expansion, minimal model | proved | **CORRECT** | MC, m = 8…256, with zero-logit control variates. Fits over m ≥ 32: gain coefficients 0.1538 ± 0.0022 vs 0.1500 (K = 5) and 0.1077 ± 0.0020 vs 0.1071 (K = 8); curvature coefficients 2.139 ± 0.008 vs 2.142 (K = 3), 5.483 ± 0.007 vs 5.483 (K = 5), 10.180 ± 0.011 vs 10.174 (K = 8). The zero-logit-only curvature coefficient is rejected (z 31, 17). |
| (9.7) zero-logit sign formulas; (9.8) K = 2 gain exactly λ/√π | proved | **CORRECT** | MC \|z\| ≤ 1.7. |
| (9.3)–(9.4) remainder constants, M_K = 2²⁵⁶(3K+1)¹⁰⁰99!! | proved | **CORRECT as stated, vacuous** | M_K > 10³⁰⁰. Below m ≈ 16 the expansion is visibly pre-asymptotic (R4). |
| (10.1)–(10.3) per-model κ; only true scalar factors cancel | proved | **CORRECT** | Readout at n = 512: κ from each model's own kernel against the executed κ: attention 0.02418 vs 0.02501, GDN 0.02495 vs 0.02576, with b +3.6% (an O(1/n) term). The ratio is 0.969 predicted, 0.971 executed. |
| §10.1 "matched-W_o energy statistic only in the isolated branch; downstream Jacobians remain" | proved | **CORRECT** | Last-block W_o: the gain matches the branch-Gram kernel ηα²(o·o/n)/(s_L s_L) (z ≤ 0.9). The control with an MLP after attention misses the gain by 15σ. |
| (10.4)–(10.5) quotient remainder | proved | **CORRECT** | Algebra re-derived. Conditional on expansions that the answer does not supply for any attention/GDN group. |
| (11.1)–(11.4) depth bounds | proved | **CORRECT; GAP for target 6** | Elementary. No depth-uniform backward or fluctuation result. |
| Target 1: limit tangent recursion for attention/GDN/KDA hidden groups; sign/Adam limit recursion | — | **GAP** | Only forward maps, jets and the readout reduction. R3 gives the missing sign/Adam structure. |
| Target 2: E, M_W, D for attention/GDN/KDA, embedding, first matrix | — | **GAP** (declared) | Numerical rates in the sweep table below. |
| Target 5: κ^{(A)}/κ^{(D)} coefficient | — | **GAP** | The finite-n error is dominated by Σ terms with coefficients ~10²–10³ (R1). |

## Executed rates (sweep_net.py, summarize_net.py; n = 64, 128, 256, 512; 512/512/256/96 antithetic pairs)

These are numerical rates for target 2 (the answer proves none of them for attention or GDN). Full per-group output:
`logs/summarize_net.log`; compact table: `logs/rate_table.log`.

| Quantity | MLP, SwiGLU | attention q, k, v, o | GDN q, k, v, β, decay, gate, o |
|---|---|---|---|
| E, fluctuation: n·tr Cov(T_n), n = 64 → 512 | flat (×0.9–1.2), all optimizers | flat (×0.85–1.0), all optimizers | flat (×0.7–1.3), all optimizers |
| M4: E‖T‖⁴ | decreasing (SGD ×0.07–0.42) | decreasing | decreasing; heavy-tailed for q, k (one-draw spikes) |
| M_W: n·E‖W‖² | flat or decreasing | flat or decreasing | q: 0.03, 0.16, 0.01, 0.11 (**heavy-tailed**; rate not established) |
| D: n·E‖W − W⁰‖ | flat (1/n) | flat (1/n) | **grows ×1.7–2.2** for q, k, β, decay: slower than 1/n, or heavy tails |
| ‖T − T⁰‖² (realised vs frozen residual) | slope −1.0 to −1.45, sign and Adam included | −1.0 (v, o), −1.6 (q, k); sign −1.9 | −1.6 to −2.2 |
| E b_n: 1/n coefficient c₁/b∞ (SGD) | MLP 1.down 18, SwiGLU down 120, gate 31 | W_o 109 (= xarch2's 100–110), W_v 40 | W_o 1144 (a∞ ≈ 0) |
| E b_n: 1/n vs n^{−½} fit (χ², 2 dof) | 1/n preferred or tied | SGD 1/n (W_o 0.3 vs 6.2). **Sign / Adam W_o, W_v prefer n^{−½}** (9.6 vs 1.2; 4.2 vs 0.5; 5.5 vs 2.1) | 1/n (W_o 0.0–3.9 vs 21–26) |
| E a_n | 1/n, small coefficient | flat within 2% | ≈ 0 or negative for every group: κ undefined on this data |

Conclusions:
- Premise E's fluctuation part, n^{−½}, holds for every group and every optimizer tested.
- The realised-residual effect is O(1/n) in L² for sign and damped Adam when the zero-logit gradient has no atom. That is
  far better than (8.3)'s n^{−1/12} bound.
- GDN's q/k/β/decay curvature jets are heavy-tailed at ε_h = 0.01 (P79's ε-dominated position-0 RMS). D and M_W cannot be
  certified there from 96–512 draws.
- Whether sign/Adam on attention W_o/W_v has an n^{−½} term in E b is **unresolved**: the fits prefer it, but the 1/n
  coefficients are ~100·b∞, so n ≤ 512 is pre-asymptotic.

## Failing steps and corrected statements

There are no WRONG steps. The gaps, and corrected or strongest statements:

**R1. The 1/n coefficient of attention and GDN groups is dominated by per-head kernel fluctuation (xarch2.py).**
- **Finding.** For a group whose SGD kernel is a head average, k_n = (1/n_h)Σ_h k_h (W_o, and every projection inside a
  fixed-d_h head), the frozen GGN contains (1/K)ΣΣ w w r·r Cov(k_n(H,s), k_n(H,t)).
- **Size.** n·Cov = d_h·Cov_head(k_h). This is the Σ term of (7.9). It is O(1/n), but with a coefficient set by d_h and
  the head-level variance-to-mean² ratio.
- **Executed** (W_o, last block, SGD):
  - n·(b_n/b∞ − 1) = 110, 109, 100 (attention, n = 128, 256, 512) and 1250, 1272, 1458 (GDN).
  - The executed b equals the (10.2) formula averaged over per-seed kernels (\|z\| ≤ 0.4 at every n).
  - The gain is unaffected (z ≤ 0.9).
- **Consequence.** The leading-order κ of attention W_o is off by 20–80% at n = 128–512 and still 2.5% at n = 4096.
- **Corrected statement.** κ_n = κ∞(1 + c₁/n + O(n⁻²)) with c₁ including
  Σ_h = d_h·(1/K)ΣΣ w w r·r Cov_head(k_h(H,s), k_h(H,t)) / B∞, a fixed-dimensional head-law integral. It is computable
  with the same head-law MC as (3.10), plus the input-Gram fluctuation of the stream.
- **Status.** Numerical; the Cov_head formula for c₁ is my derivation, not yet tested against the executed coefficient.

**R2. The measured 12·b∞ of P83's network is a difference of large terms (p83decomp.py, p83real.py).** Per (7.9),
with the exact readout integral (4.2) on each tape:

| n | n(E B⁰ − b∞)/b∞ | Σ | Wishart d + e | kernel bias | realised-logit GGN | network curvature n·E[rᵀW]/b∞ |
|---|---|---|---|---|---|---|
| 64 | 29.3 ± 1.1 | 20.3 | 12.4 | −3.3 | +0.25 | −17.0 |
| 128 | 28.4 ± 1.9 | 18.9 | 10.9 | −1.3 | +0.22 | −15.0 |
| 256 | 22.8 ± 2.6 | 19.4 | 9.9 | −6.6 | +0.18 | −13.5 |
| 512 | 22.3 ± 6.1 | 17.4 | 9.7 | −4.8 | +0.20 | −13.5 |

(All entries in units of b∞ = 1.654·10⁻⁴. The last two columns are from `p83real.py`, 8000–20000 antithetic pairs, SE ≤ 0.5·b∞. P83's n = 1024 network curvature was −12.1·b∞.)

- **The sum.** (23–28) + 0.2 − (13–15) ≈ 12 ± 3·b∞, against the measured 12.3 ± 0.9·b∞.
- **What remains small.** The realised-residual logit part of the GGN, unlike the minimal model's exact cancellation,
  is not exactly 0, but it is only ~0.2·b∞.
- **What does not cancel.** The O(1/n) network curvature with the realised residual is −13 to −15·b∞. Zero-logit parity
  does not remove it: the answer's warning is right.
- **Corrected statement for the engine.** c₁ needs, per group:
  1. the kernel bias β_s (second-order TP);
  2. the trace fluctuation Σ (a fluctuation TP; R1 for heads);
  3. the readout Wishart terms d, e — limits of n·tr(B_sB_t), n·tr(B_sB_tᵀ), deterministic and computable from the
     limit (n·tr(B_sB_t) is a four-point kernel contraction);
  4. the realised-residual network-curvature coefficient — not covered by any recursion given.
- **Precision.** The kernel-bias column is the least precise, since tape variance grows like √n in n·E.

**R3. Sign / damped Adam: the missing limit structure (target 1).** This is my statement, standard Tensor Programs, not
executed against a limit implementation.
- **Setting.** Hidden matrix W with input coordinates z_j (columns) and backward coordinates δ_{s,i} (rows). The frozen
  zero-logit gradient is the rank-B sum G_ij = Σ_s δ_{s,i} z_{s,j}.
- **Limit update.** ψ(G) acting on a held-out input gives, per row i,
  - Δu_{H,i} = −η E_z[ψ(Σ_s δ̂_{s,i} Z_s) Z_H],
  - where E_z is over the column law of (Z_1 … Z_B, Z_H): a (B+1)-dimensional integral, not a covariance formula unless
    z is Gaussian.
  - When z is Gaussian (pre-norm inputs to a first projection), (3.16) gives
    Δu_{H,i} = −η√(2/π)·(N_{H,·}δ̂_i)/√(δ̂_iᵀNδ̂_i).
- **Readout contraction.** T then follows by Stein's lemma over the backward law.
- **Where the joint law comes in.** This is where (3.15)'s point applies: φ(u) inputs to W_down are non-Gaussian.
- **Effect of the realised residual.** It changes the limit only through atoms of the zero-logit gradient (§1.2). Without
  atoms, the realised-vs-frozen gap is measured in the sweep: E‖T − T⁰‖² has log-log slope −0.96 to −2.2 for sign (−0.95 to −2.1 for damped Adam), so the gap is O(1/n) in L² on these networks.

**R4. §9 is pre-asymptotic below m ≈ 32.** A c + d/m fit over m = 8…64 rejects (9.2) at K = 5, 8 (z 8, 6, χ² 20/2).
- That fit is wrong because the curve is not yet 1/m. Over m ≥ 32 (to 256) the coefficients match to < 0.6σ.
- The answer's explicit remainder (9.3)–(9.4) cannot show where the expansion starts to hold.

## Check failures (mine, not the answer's)

All of these are in the logs and were fixed in the script, not in the answer.
1. `analytic.py`, first run:
   - quadrature tolerance at n = 10⁶ (a 10⁻⁹ remainder below the default error);
   - an infinite-variance MC for E‖G‖⁻⁸ at d = 9.
2. `jetcheck.py`, first run: a second difference with h = 10⁻⁴ is rounding-dominated. W is now checked against
   differences of the exact first jet.
3. `fmaps.py`, first run: the MLP control (Q₀ for N) was underpowered at 32 seeds (z 6.8). It is rejected at 128 seeds
   (z 10.9).
4. `minimal_sign.py`: fitting c + d/m down to m = 8 (R4).
5. `summarize_net.py`, first run (`logs/summarize_net_run1.log`): I required E‖T‖⁴ and n·E‖W − W⁰‖ to be flat. The
   premises need them bounded, and many decrease. Re-run with "does not grow"; the 5 remaining FAILs are the GDN
   findings in the table.
6. `xarch.py` reports 3 FAIL:
   - W_o b at n = 512 misses the limit formula by 26% (attention) and 4× (GDN): R1's finding, confirmed by `xarch2.py`;
   - my "readout ratio differs from 1 by > 5%" threshold: the ratio is 0.97 and predicted to 0.2%.

## Engine consequences

**Recursions to implement** (tied to `tensor_engine/tp`, branch `cl-kappa-exact-a`):
1. **Analytic readout integration**, replacing the sampled readout in `kappa._group`:
   - SGD frozen residual: (4.1)–(4.2) per hidden particle tape.
   - Realised residual and sign/Adam: condition on the logits by (4.4) and integrate each coordinate's ψ in one or two
     dimensions, (4.5)–(4.8).
   - This removes the readout part of `KAPPA_PARTICLE_BIAS` (agrees with P84/P86's referee).
2. **Fixed-head forward maps** (3.7)–(3.10) as the attention / GDN covariance step: a head-law integral of dimension
   2Md_k (attention) or M(2d_k + 2d_v + 2) (GDN). The particle program already is this.
3. **A head-fluctuation term for the finite-width correction** (R1): Σ_h = d_h·Cov_head, by the same head-law MC.
   Until it exists, the engine must not report κ∞ for head-internal or W_o groups as a width-n value.
4. **The sign/Adam outer-nonlinearity limit** (R3), with an atom check on the zero-logit gradient.

**What the κ error bound may state:**
- **MLP / SwiGLU hidden matrices, SGD, final RMSNorm, BP-like readout, Gaussian embeddings.**
  - E (n^{−½}), M_W and D (polylog/n): proved, P83.
  - **M4: now proved** (§5).
  - The rate |κ_n − κ∞| = O(n^{−½}) by (6.1)–(6.3): proved.
  - O(1/n) with c₁ ≈ 12·b∞ (tanh): numerical.
  - Never print (5.2)'s or (6.2)'s constants.
- **Attention and GDN groups, and SGD on the embedding / first matrix:** rates numerical only (sweep table). State them
  as "numerical, n = 64–512".
  - The O(1/n) coefficient is large (~10²·κ for W_o) and must be computed (R1), not assumed small.
- **Sign and damped Adam:** only conditional rates (8.3), plus the minimal-model 1/m (9.5). Keep damping error and width
  error as separate terms (§1.3).

**Refuse:**
- sign / Adam groups whose zero-logit gradient has an atom (an exact tie, e.g. repeated inputs with balanced labels):
  §1.2 gives an n^{−½} term and a wrong frozen limit;
- groups with a∞ ≈ 0 (here GDN W_o, and the decay gate at position 0): κ is undefined;
- embedding laws without a finite fourth moment (§1.1; engine inits are Gaussian, so state it as an assumption);
- SGD on q/k projections with unclamped L2 normalisation at d_k ≤ 8 (M4 infinite or clamp-sized, (2.3));
- κ_n = κ∞(1 + c₁/n) with c₁ assumed universal or taken from another architecture.

**Assumptions to restate:**
- `KAPPA_AT_INIT` needs "embedding law with finite fourth moment" and "no zero-logit gradient atom for sign/Adam".
- Damped Adam's ε error is a separate term from width.

## Lean candidates (each tied to an engine computation)

1. `readout_wick_frozen`: E[(ZBZᵀ)ᵀH(ZCZᵀ)] = (trB trC + tr BC)H + tr(BCᵀ) trH·I and (4.1)–(4.2). Ties to change 1.
2. `gaussian_condition_transpose` (4.9): ties to the particle program's weight-reuse conditioning.
3. `readout_fourth_moment` (5.1) via weighted Jensen on Σλχ²_K. Ties to M4 in the κ bound.
4. `transfer_explicit` (6.1)–(6.3) and `quotient_remainder` (10.4). Ties to `FirstStep.error`.
5. `sign_perturbation` (8.1)–(8.2) and `adam_sign_identity` (8.5). Ties to the sign refusal and the damping term.
6. `delta_rule_contraction` (3.14). Ties to GDN moment bounds.
7. `parity_T_even_W_odd` (§7.1). Ties to `KAPPA_AT_INIT`'s network-curvature argument.

## Open gaps (givens for the next round)

1. **Limit tangent kernel through attention and GDN for every group** (W_q, W_k, W_v, W_o, β, decay, gate, conv).
   - Known: forward maps (3.7)–(3.10) (verified); jets and reverse rules (§3.3, verified); the frozen readout identity
     (4.2).
   - Numbers: attention W_o kernel = ηα²(o·o/n)/(s_L s_L) in the last block (gain verified to z ≤ 0.9); with a block
     after it, the downstream Jacobian enters (15σ miss).
   - Open: the backward covariance through softmax and the delta scan at fixed d_h.
2. **Head-fluctuation coefficient** (R1).
   - Numbers: attention W_o n(b/b∞ − 1) ≈ 105 (n = 128–512); GDN W_o ≈ 1300 (a∞ ≈ 0); d_h = 8, T = 3, K = 3, B = 4.
   - Open: prove Σ_h = d_h·Cov_head and add the stream-Gram fluctuation; test the prediction against these numbers.
3. **The full 1/n coefficient for the MLP** (R2).
   - Numbers (tanh, L = 2, K = 3, B = 4, ε = 0.1, b∞ = 1.654·10⁻⁴):
     - Σ ≈ 18–20·b∞;
     - Wishart ≈ 10·b∞;
     - kernel bias ≈ −1 to −7·b∞ (imprecise);
     - logit GGN +0.2·b∞;
     - network curvature −13 to −15·b∞;
     - total 12.3 ± 0.9·b∞; SiLU total 8·b∞.
   - Open: a deterministic recursion for β_s, Σ, the network-curvature coefficient, and the limits of n·tr(B_sB_t).
4. **Sign / Adam limit recursions on networks** (R3) and their width rate.
   - Numbers: minimal model 1/m with (9.6) verified; network rates in the sweep table.
   - Open: the atom-free rate (is it 1/n, or n^{−½} from sign flips?) and a proof.
5. **Premises E, M_W, D for attention/GDN** with clamps.
   - Numbers: the sweep table.
   - Known: clamp moments (2.1)–(2.3); the contraction (3.14).
6. **Cross-architecture ratio coefficient.**
   - Numbers: readout κ_A/κ_D = 0.971 (n = 512), predicted 0.969 per model.
   - Open: c_A − c_D, which R1 says is dominated by the head terms.
7. **Depth.** Only (11.1)–(11.4). Open: depth-uniform versions of the premises at α = L^{−γ}, γ ∈ [½, 1].
