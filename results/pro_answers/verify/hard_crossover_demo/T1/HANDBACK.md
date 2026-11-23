# T1 handback: P_eff of the first sign step from the declared token law

**`REPORT.md` was not written**: the harness refused the Write of a report `.md`, and I did not work around it. This message is the report; save it as `REPORT.md` if you want the file. Everything else is in the work directory `<scratch>/work/T1` (file list at the end). Repo untouched.

Scope: step 1, init kernels, model as constructed (torch default init). Nothing fitted. Labels: **[proved]**, **[heuristic]**, **[numerical]**.

Notation: P = B·S, unigram p, π_k = Σp_v^k, c_v token multiplicities, M_k = E Σc_v^k (M_2 = P + P(P−1)π_2, M_3 = P + 3P(P−1)π_2 + P(P−1)(P−2)π_3), κ = M_2/P. "exact" = expectation of the ratio (the law's estimand); "roe" = ratio of expectations.

## Main results
1. **[proved]** P_eff = tr S / mean_i R_i, R_i = d_iᵀS²d_i/d_iᵀSd_i, so tr S/λ_max ≤ P_eff ≤ tr S/λ_min⁺. It is a property of (input Gram, cotangent law), not a count.
2. **[proved]** Token-determined input (collision Gram): R_i = Σ_v c_v D_iv²/Σ_v D_iv², D_iv the row's cotangent summed over token v's positions. Exact per-row value by a 1-D Laplace quadrature, Poissonised counts (`peff.expected_ratio_tokens`).
3. **Three-share target law** (mean shared by all positions μ², mean shared per input token τ², independent residual σ²; r = (μ²+τ²)/σ²) **[proved as roe, heuristic as the estimand]**:
   `1/P_eff = (1−w)(1/P + (1−1/P)π_2) + w·M_3/(P·M_2)`, `w = rκ/(1+rκ)`, `M_3/(P M_2) → π_3/π_2`.
   Your first-pass heuristic is right as the r → ∞ limit. The interpolation weight is the mean's share of the token sums' energy, and it grows with P: any fixed r > 0 wins once r·P·π_2 ≫ 1. P_eff then falls from ≈ 1/π_2 to ≈ π_2/π_3.
4. **The roe is not the estimand under Zipf [numerical]**. Exact/roe at large P, independent cotangents: 1.000, 1.027, 1.091, 1.135, 1.177 for s = 0, 0.8, 1.0, 1.1, 1.2. For rows whose cotangent carries a token-determined factor (w1, w3): 1.000, 1.12, 1.34, 1.46, 1.57. MC confirms the exact values and rejects the roe.
5. **Real law at the demo shape (256, 1024)** (π_2 = 0.00773, π_3/π_2 = 0.0306, b_3/b_2 = 0.0280), at init:
   - token-determined inputs, independent cotangents: P_eff 134.9, h 211, secant −0.121;
   - same with the real bigram targets: Gaussian rows (w2) 40.2 (h 62, −0.045); w1/w3 rows 46.5 (h 72, −0.051);
   - wv 33–37 (h 51–58) [roe]; wo 2.9 (declared targets) to 11.8 (uniform targets);
   - head: uniform rows 48–55 (h 75–85), target-weighted rows 70 (h 110); embedding: no crossover.
   So on real text every kind has h < 256 at the demo batch, against h ≥ 3,400 under uniform ids. **This rests on the declared cotangent law**, which I checked on the torch model only for Zipf(1) ids with targets drawn independently from the unigram, at B ≤ 4. The real bigram share (τ² = 0.055, seven times μ² = 0.0077) goes through the same formula but was never executed on a model.
6. **More sequences lower the crossover** when targets share anything: Zipf(1), unigram targets, exact: P_eff 49.7, 60.2, 55.0, 37.1, 25.4, 20.9, 19.5 at P = 128, 512, 1024, 4096, 16384, 65536, 262144.

## Formulas per kind
**Embedding [proved]**: the input is a one-hot, so there is no fan-in sum and no n(n−1) term. A sign step moves every coordinate of a present token's row by exactly lr; an absent row has G = 0 exactly and does not move. In-batch A² = 1 per coordinate; held-out A² = coverage Σp_v(1−(1−p_v)^P), at any width. **No crossover.** What collisions set is the step's usefulness: alignment E[δ sign(G)]/E|δ| = √((r_v + 1/c_v)/(r_v + 1)) (1/√c_v for independent cotangents). Real law: coverage 0.30 / 0.47 / 0.61 / 0.96, alignment 0.87 / 0.73 / 0.63 / 0.33 at the four shapes.

**Head**: token sums D_yu = c_u/V − N_uy, N_uy | c_u ~ Binomial(c_u, q(y|u)).
- Rows absent from the targets **[proved]**: fully shared cotangent, R = 1ᵀS²1/1ᵀS1; on a collision Gram 1/P_eff = M_3/(P M_2) → π_3/π_2. All absent rows take the same step.
- One occurrence **[proved]**: R = c of the preceding input token. k occurrences **[heuristic]**: Poisson mixture of conditional ratios. Frequent rows: roe with a tabulated exact/roe factor; large P gives B_3(y)/B_2(y).
- Two readings: uniform-row (P300's A²; also the softmax Fisher metric at init) and target-weighted. **The diagnosis measured the uniform-row reading** (256 random rows, 98% absent at one sequence).
- As constructed (logit variance 1/3), an absent row's cotangent (1/V)e^{w·x} is aligned with the row: Num = 1ᵀS²1 + σ_ℓ²(M_3 + 2P·M_2/n), Den = 1ᵀS1 + σ_ℓ²(M_2 + P²/n) **[heuristic; denominators match the model to 2%]**.
- **431 / 747 / 1198 reproduced**: formula 436 / 867 / 1700; model over 6 seeds 455 / 824 / 1748 (split-half), 448 / 875 / 1900 (direct). The diagnosis' 1198 is a low draw (seeds range 1150–1830). The head sits below P because the absent rows' shared cotangent couples to the causal context kernel of the final stream (1ᵀS1/P ≈ 2.5–2.9), plus the self term. It is not a collision count.
- The CPU model's P_eff 28 at 128 tokens was not reproduced (engine-rendered init); collision-only gives 70–85.

**Position-mixed (general functional) [roe, heuristic]**: S = αC + ρ11ᵀ + χ(I_B⊗K), cotangent d = μg + a_tok + e with residual covariance Γ:
`1/P_eff ≈ [μ² gᵀS²g + τ² tr(CS²) + σ² tr(ΓS²)] / (P⟨s⟩[μ² gᵀSg + τ² tr(CS) + σ² tr(ΓS)])`, all terms closed in (π_2, π_3, P, K, Γ, g) (`peff.mixed_moments`). Exact for a given Gram: `peff.expected_ratio`.
- A causal attention average at init has output Gram **1/max(p, q)** off the diagonal **[proved under independent logits]**, participation k_p on it (QK-norm gives logit variance 1; k_p·p → e), plus a level π_2 shared by all positions and sequences (the unigram-mean value). tr K ≈ e·ln S, tr K² ≈ 2·ln S.
- `stream_parts` recursion against the model (within-sequence off-diagonal of the stream at the four MLP inputs, ×10⁻⁴): 2.2, 5.4, 9.4, 14.5 against 2.1–2.4, 5.0–5.8, 8.5–9.2, 13.4–13.9.
- As constructed the branches are 0.2% (attention) and 1.1% (MLP) of the stream per block, so every block reads a near-collision Gram. That is a property of this init; gains are inputs.
- Cotangent laws **[heuristic]**: stream cotangent shares μ² = π_2 − 1/V, τ² = b_1 − π_2, σ² = 1 − b_1. w2/wo rows carry a row-dependent global mean. w1/w3 rows carry a token-determined factor, so the global mean becomes a per-token mean; on a collision Gram the two are equivalent:
  `1/P_eff = Σ_v[E c³(β_v − 1/V) + E c²(1 − β_v)] / (P·Σ_v[E c²(β_v − 1/V) + E c(1 − β_v)])`, β_v = Σ_y q(y|v)².
- wv: d_s = Σ_{p≥s} a_ps(woᵀδ_p). The mean survives the causal sum (profile ≈ 1 + ln(S/s)); the residual is averaged down. Its shared share is about 100× the stream's at S = 1024.
- **The 2,200 end** is wv in the last block: its early-position, sequence-correlated cotangent aligns with the context kernel upstream attention added. Formula at B = 4, blocks 0–3: 3783, 3425, 2982, 2502; model (6 seeds, direct) 3761, 3263, 3067, 2612. It is a B-independent factor, part of b in a + b/B.

**wo**: Gram = gain_v[π_2·11ᵀ + (1−π_2)(I_B⊗K)].
- Uniform ids **[proved given K]**: P_eff = c(S)·B, c = 5.2, 11.6, 19.3, 21.9 at S = 16, 128, 1024, 2048 (roe ≈ (e²/2)·ln S). One sequence carries only ~c(S) effective positions because every position reads a causal mean of the same early values.
- Measured 11–16 / 17–25 / 32–48: model over 6 seeds gives 10.2–14.2, 17.7–25.8, 31.7–46.1; formula 19.3 / 35.9 / 68.9. The gap is identified but not in `peff.wo`: the model's cotangent is 1.2–1.5× larger at the first positions (18.6/15.3/11.7/19.4 with the model's cotangent against 24.4/19.6/13.7/25.6 white, same inputs); 64-dimensional values give ±30% per seed; GQA head copies add ≈ 0.38 to the law's diagonal constant.
- With collisions the level π_2 is common to all sequences, so P_eff saturates in B: → ((π_2 + k̄)/π_2)² white, (π_2 + k̄)/π_2 with a shared mean (k̄ = 0.0150 at S = 1024).

## Table, demo shape (256, 1024), V = 50304: P_eff / h / secant 256→2048
| kind | zipf 0 | 0.8 | 1.0 | 1.1 | 1.2 | real |
|---|---|---|---|---|---|---|
| collision Gram, independent (exact) | 42,206 / 66,295 / −0.494 | 687 / 1078 / −0.295 | 86.2 / 134.5 / −0.086 | 39.4 / 60.9 / −0.044 | 21.4 / 32.7 / −0.025 | 134.9 / 210.9 / −0.121 |
| same, roe 1/(1/P+π_2) | 42,205 | 669 | 79.0 | 34.8 | 18.2 | 129.3 |
| declared targets, Gaussian rows, w2 (exact) | 42,206 | 175 / 274 / −0.145 | 19.5 / 29.7 / −0.023 | 11.5 / 17.0 / −0.013 | 7.6 / 11.0 / −0.009 | 40.2 / 62.2 / −0.045 |
| declared targets, w1/w3 rows (exact) | 42,207 | 229 / 359 / −0.172 | 25.2 / 38.6 / −0.029 | 14.6 / 21.9 / −0.017 | 9.6 / 14.1 / −0.011 | 46.5 / 72.0 / −0.051 |
| fully shared limit | 37,183 | 64.7 | 15.6 | 9.3 | 6.2 | 32.7 |
| wv block 0 / 3, declared targets (roe) | 42,196 / 47,020 | 74.7 / 97.7 | 15.7 / 18.5 | 9.3 / 10.5 | 6.2 / 6.7 | 33.0 / 37.3 |
| wo, uniform targets (exact) | 4174 / 6555 / −0.444 | 135.5 / 212 / −0.121 | 6.8 / 9.7 / −0.008 | 3.3 / 4.2 / −0.003 | 2.3 / 2.5 / −0.002 | 11.8 / 17.6 / −0.014 |
| wo, declared targets (exact) | 4174 | 12.4 / 18.5 / −0.015 | 2.2 / 2.4 / −0.002 | 1.5 / 1.4 / −0.001 | 1.3 / 1.0 / −0.001 | 2.9 / 3.6 / −0.003 |
| head, uniform rows (collision, uniform softmax) | 42,173 | 271 / 424 / −0.190 | 26.8 / 41.1 / −0.031 | 12.1 / 18.1 / −0.014 | 7.0 / 10.0 / −0.008 | 48.1 / 74.6 / −0.053 |
| head, target-weighted rows | 42,204 | 290 / 454 / −0.197 | 24.0 / 36.6 / −0.028 | 11.4 / 16.9 / −0.013 | 6.8 / 9.7 / −0.008 | 70.4 / 109.6 / −0.073 |
| head, uniform rows, as constructed | 41,782 | 376 / 589 / −0.226 | 32.3 / 49.8 / −0.037 | 14.2 / 21.4 / −0.017 | 8.1 / 11.7 / −0.009 | 55.0 / 85.3 / −0.059 |
| head rows absent (fraction) | 0.005 | 0.136 | 0.352 | 0.501 | 0.645 | 0.462 |

Zipf columns draw targets independently from the unigram; the real column uses the measured β_v and head vectors. First step at 2048 over the proxy's: 0.358 (uniform), 0.778 (real, independent), 0.90–0.91 (real, declared targets). The other three shapes are in `tables.md`.

Uniform-id checks: V = 256, P = 128: 85.33 (roe), 85.97 (exact), measured 82–87. V = 50304: 1003.6 / 1967.9 / 3787.6 at 1 / 2 / 4 sequences (model w1 block 0, direct: 1013 / 1971 / 3859); 42,205 at 256 (secant −0.494).

## Torch model against the formulas [numerical]
Repo `Llama` as constructed, width 256, S = 1024, V = 50304; seed means (6 uniform, 3 Zipf).
| law, B | w1/w3 formula | model | w2 formula | w2 model est / direct | wv formula (roe) | model | wo formula | model | head formula | model |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform ids, 1 | 1004 | 1006–1023 | 1004 | 959–973 / 960–972 | 1002…644 | 920…706 | 19.3 | 10.2–14.2 | 436 | 455 |
| uniform ids, 4 | 3788 | 3599–3849 | 3788 | 3193–3231 / 3204–3230 | 3783…2502 | 3761…2612 | 68.9 | 31.7–46.1 | 1700 | 1748 |
| Zipf 1, uniform targets, 1 | 96.2 | 97–102 | 79.7 | 80–91 / 102–109 | 26.7–30.8 | 35.3–36.4 | 4.8 | 4.7–6.5 | 22.8 | 23.0 |
| Zipf 1, unigram targets, 1 | 70.9 | 70–83 | 55.0 | 53–60 / 76–81 | 19.5–23.3 | 24.5–26.2 | 2.5 | 2.4–3.2 | 22.8 | 23.1 |
| Zipf 1, unigram targets, 2 | 61.7 | 66–70 | 46.0 | 46–56 / 67–74 | 18.3–21.9 | 25.1–26.8 | 2.5 | 3.0–3.4 | 22.5 | 23.3 |
| Zipf 1, unigram targets, 4 | 51.1 | 53–61 | 37.1 | 33–48 / 56–65 | 17.4–20.7 | 18.1–22.0 | 2.4 | 2.5–3.1 | 22.6 | 21.2 |

The model shows P_eff falling from 70 to 53 as B goes 1 → 4 with unigram targets, and staying at ~100 with uniform targets.

## Monte Carlo [numerical]
Direct A² = ‖sign(DᵀX)Xᵀ‖²/(mP), not the law's estimator.
- **Collision formulas** (V = 50304, P = 2048, 6 draws, n = 64 / 256 / 1024): exact against MC: 1968 vs 2019, 1980, 1969 (uniform); 82.9 vs 82.7, 83.5, 80.7 (Zipf 1, white); 46.1 vs 45.9, 46.2, 44.3 (per-token mean); 46.1 vs 48.9, 49.0, 46.8 (row-dependent global mean); 28.4 vs 28.8, 28.2, 27.4 (b_1 = 0.06); 100.9 vs 104.6, 103.2, 99.6 (w1 rows); Zipf 1.2: 21.2 vs 18.7, 19.7, 20.5; 8.69 vs 7.5, 8.1, 8.4; 28.2 vs 25.3, 26.9, 28.8. SE 0.4–4% at n ≥ 256, 8–12% at n = 64. Largest deviation 1.9 SE. The roe is 8–36% low and fails.
- **General Gram** (P = 1024): roe / dense exact / direct: 925 / 926 / 912–942; 225 / 249 / 247–257 (wv Γ); 549 / 554 / 482–571; 79.6 / 85.1 / 87–89; 26.3 / 28.2 / 27–29; 6.4 / 8.6 / 8.3–9.3 (wo-like). The dense quadrature passes; the closed roe is 0–25% low.
- **Head** (V = 4096, P = 2048): target-weighted 1365 vs 1367–1373; Zipf 1: 27.6 vs 25.4–32.5; with a bigram (θ = 0.5) 37.5 vs 34–42. **Fails by 6%** for uniform ids with a deterministic-successor share 0.5 (1286 vs 1362). Uniform rows: 14.2 vs 13.2 mean over 15 draws; noisy because absent rows share one cotangent.
- **wo declared law**: direct 18.6–20.4 at B = 1 against 19.3.

## Counterexamples
1. "P_eff = number of positions": V = 256 uniform, P = 128 gives 85.3; wo at 1024 positions gives 19 (model 10–14).
2. "P_eff = number of distinct tokens": Zipf(1), P = 262,144 has 32,602 distinct tokens and P_eff 86 (independent) or 19.5–25.
3. "P_eff = 1/Σp² for real text": the estimand is 134.9, not 129.3, even for independent cotangents; with any shared target mean it is 40–47 with limit 32.7; and it depends on B.
4. "More sequences never lower the crossover": false whenever r > 0 (π_3/π_2 > π_2 by Cauchy–Schwarz unless p is uniform). Real law, roe: 76.6 at P = 1024, 54.3 at 4096, 36.1 at 262,144. The diagnosis' "P_eff at 256 sequences is at least the 4-sequence value" holds only for r = 0.
5. "The head's P_eff is the collision count": 436 against 1004.
6. "A global mean and a per-token mean act alike": true on a collision Gram, false on wo's (2.5 against 4.8).

## Where the Gaussian-coordinate premise fails
- **Embedding**: one-hot inputs; the law does not apply.
- **w2** (SwiGLU-product input): when one token carries a row's gradient the coherent term scales by γ_x = (E|silu(a)|)²/E silu(a)² = 0.534 **[proved for a single-token row]**, so P_eff is up to 1.87× the law's. Model under Zipf(1): direct/estimator = 1.26–1.44; at uniform ids ≤ 1%.
- **Few-term sums**: with Gaussian inputs the law holds; what fails is the roe (9–18% white, 34–57% modulated rows at s = 1.0–1.2).
- **Ties**: only absent embedding rows (exact zeros). None elsewhere.
- **Cotangent depending on the input**: absent head rows, self term P²/n; matters when P_coll ≳ n (≤ 15% under real text).
- **Dependent coordinates**: GQA copies in wo (+0.38 on the diagonal constant); 64-dimensional values (±30%).
- RMS-normed against Gaussian embeddings: +1 to +5%. n = 64: nothing beyond 1.3 SE.

## Statistics needed from the real corpus (all delivered by the DATA worker)
1. Unigram p → π_2, π_3, π_4.
2. β_v = Σ_y q(y|v)² per input token (unbiased N(N−1) estimate) → b_k = Σp_v^k β_v, k = 1, 2, 3.
3. Head: A_k(y) = Σ_u p_u^k q(y|u), B_k(y) = Σ_u p_u^k q(y|u)², k = 1, 2, 3.
4. Checks only: in-batch Σc²/P² and Σc³/(PΣc²) by B (burstiness: +27% on Σc² at B = 1, +0.1% at 256).
Run: `python table.py file unigram.npy out.json beta.npy head_A.npy head_B.npy` (about 5 minutes, one core).

## Failures and open points
- **`peff.wo` is off by 20–50% against the model**: high at uniform ids, about 25% low under Zipf (a 1/n diagonal term is not derived). Its h is small either way.
- `peff.value` and `peff.mixed` are roe: 0–25% low in P_eff.
- **wk is not derived** (model: 0.86× wq at uniform ids, 0.55–0.65× under Zipf). Q is assumed to behave as w1 (within 10–20%).
- **The cotangent laws are first order at init for the as-constructed model**, and the real bigram share was not executed on a model. This is the premise the real-text numbers rest on. Direct check: `init_kernels.py` on real token windows at B = 1, 4.
- The init matters: with the engine's rendering or O(1) branch outputs, (α, ρ, χ) differ and need the recursion beyond first order.
- `peff` uses multinomial moments; real windows are burstier at B ≤ 4.
- w2's floor at uniform ids (1/P_eff = 1/P + 6.7·10⁻⁵ at n = 256) is half derived (2.9·10⁻⁵).
- Not addressed: steps after the first, Adam memory, the logits' joint change.

## Files (all in the work directory above)
- `peff.py`: `collision`, `mixed`, `value`, `wo`, `head`, `embedding`, each returning 1/P_eff, h, secant, transfer; plus `stream_parts`, `target_shares`, `modulation`, and the exact quadratures.
- `tables.md`, `table.py`, `format_table.py`, `table_{zipf0,zipf0.8,zipf1.0,zipf1.1,zipf1.2,real}.{json,out}`
- `mc_collision.py/.out`, `mc_head.py/.out`, `mc_mixed.py/.out`, `mc_wo.py/.out`, `extras.py/.out`
- `init_kernels.py`, `run_kernels.sh`, `k_*.json`, `summarize.py`, `sim_*.out`, `check_sim.py/.out`
- `attn_probe.py/.out`, `head_probe.py/.out`, `wo_probe.py/.out`, `NEEDS.md`