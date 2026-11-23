Referee of T1 (HARD_crossover_demo Target 1: P_eff and crossover fan h of the first sign step from a declared token law). Report: `<scratch>/work/T1/HANDBACK.md`.

**Overall.** The core is correct. Results 1–2 (P_eff = tr S / mean_i E R_i, and on a collision Gram R_i = Σ_v c_v D_iv² / Σ_v D_iv²) re-derive exactly. My direct sign Monte Carlo agrees with the estimand to within 1–2%. The three-share formula is algebraically right as a ratio of expectations (roe). The headline real-law number for Gaussian-input rows with unmodulated cotangents, **40.2**, is confirmed with no formula at all. I took real corpus windows, used the actual (input, target) pairs, and projected the cotangent J·(u − e_y). That gives 40.17 ± 0.4 for the estimand, and a direct sign step at the demo batch gives 39.4 ± 0.5. The w1/w3 value of 46.5 is also confirmed: 46.5–47.9.

Three things are wrong or mislabelled:
1. **The row labelled "w2" is not w2.** w2 reads SwiGLU-product inputs, and its direct sign MC at the demo batch gives **54–58** (h 84–90), not 40.2 (h 62).
2. **"A global and a per-token mean act alike on a collision Gram" holds for the roe only.** For the exact estimand it is off by −7% to +12% at the demo batch, and by up to 38% elsewhere. The 40.2 agreement is partly a cancellation.
3. **The "real" columns at B = 1 and 4 are multinomial numbers.** On real windows they are 16–22% too high at B = 1.

The T1-vs-T2 gap (40 vs 36) is fully explained by expectation-of-ratio versus ratio-of-expectations. T1's exact value is the right one.

All scripts and logs (numpy only, 1 thread, each under a minute) are in `<scratch>/work/REF_T1/`:
- `real_pairs.py` and `rp_B1.out`, `rp_B4_8.out`, `rp_B256.out`: real windows, projected cotangent, exact estimand.
- `sign_mc.py` / `sign_mc.out` (P = 4096) and `sign_demo.py` / `sign_demo.out` (P = 262,144): direct A² of a sign step.
- `dsynth.py` / `dsynth.out`, `glob_check.out`, `limits*.out`, `zipf_unigram_targets.out`, `real_unigram_targets.out`: brute-force E[R] with multinomial counts and Gaussian D.
- `head_real.py` / `head_real.out`, `mono.py` / `mono.out`, `embed.py` / `embed.out`, `wo_kernel.py` / `wo_kernel.out`, `wo_burst.py` / `wo_burst.out`.
- `author_rerun.out`: T1's own `peff.collision`, rerun only for comparison.

## Verdicts
| # | Claim | Verdict | Check |
|---|---|---|---|
| 1 | P_eff = tr S / mean_i R_i, R = dᵀS²d / dᵀSd; tr S/λ_max ≤ P_eff ≤ tr S/λ_min⁺ | **CORRECT** [proved] | Re-derived (see derivation below). Direct sign MC against the estimand on the same draws: ratio 0.98–1.02 (`sign_mc.out`, `sign_demo.out`) |
| 2 | Collision Gram: R_i = Σ c_v D_iv² / Σ D_iv² | **CORRECT** [proved] | Same derivation. The quadrature uses Poisson counts, which is a (good) approximation to the multinomial: brute force agrees within 1.3 SE |
| 3a | 1/P_eff = (1−w)(1/P + (1−1/P)π_2) + w·M_3/(P·M_2), w = rκ/(1+rκ), as a roe | **CORRECT** | Algebra: it equals (M_2 + rM_3)/(P(P + rM_2)), and E D_v² = c²(μ²+τ²) + cσ² for both kinds of mean |
| 3b | "On a collision Gram a global and a per-token mean are equivalent" (exact estimand; `peff.collision` treats every shared share as per-token) | **WRONG** (roe only) | Brute force (`dsynth.out`, `glob_check.out`, `*_targets.out`): Zipf(1), P = 4096, μ² = 0.05: row-random global 27.3 ± 0.15, fixed global 20.7, per-token 25.2 (roe 19.9). Real unigram with unigram targets, P = 262,144: global 40.6 vs per-token 36.4 (+11%); real windows with shuffled targets: 41.2 vs formula 36.7. Zipf(1), P = 262,144: 18.3 vs 19.6 (−7%). The author's own MC already showed it (46.1 vs 48.9/49.0/46.8) |
| 3c | "P_eff then falls from ≈ 1/π_2 to ≈ π_2/π_3" | **OVERSTATED** | π_2/π_3 = 32.7 is the limit for a constant cotangent only. For the declared bigram law the σ→0 limit is b_2/b_3 = 35.76 as a roe and **39.6 ± 0.2** exact (`limits2.out`) |
| 4 | Exact/roe under Zipf, independent cotangents: 1.091 (s = 1), 1.177 (s = 1.2); real law 134.9 vs 129.3 | **CORRECT** (within 1.5 SE) | Multinomial brute force, P = 262,144: 87.8 ± 1.1 (claimed 86.2; ratio 1.111), 21.7 ± 0.3 (21.4; 1.193), real 133.5 ± 1.1 (134.9; 1.032) |
| 4b | Modulated-row factors 1.12–1.57 | **UNVERIFIED** as factors | The exact value they produce is verified at the real-law point (row 5b) |
| 5a | Real law, demo shape, Gaussian-input rows with unmodulated cotangent: 40.2, h 62, secant −0.045 | **CORRECT** [numerical] | Real windows, projected cotangent: 40.17 [39.77, 40.58]. Direct sign step: 39.35 ± 0.5 (n = 1024), 39.40 (n = 256). Secant −0.045 and transfer 0.911 recomputed |
| 5b | w1/w3 rows: 46.5, h 72, −0.051 | **CORRECT** | Real windows: w1 47.9 ± 0.8, w3 46.9 ± 0.8. Direct sign (w1 factor, Gaussian inputs): 46.5 (n = 1024), 47.2 (n = 256) |
| 5c | That 40.2 row is "w2" | **WRONG** (mislabel) | w2's input is silu(a)·b, not Gaussian. Direct sign MC at B = 256 with real pairs: **57.7 ± 1.0 (n = 1024), 53.9 ± 2 (n = 256)**, i.e. 1.35–1.44× the estimand and h ≈ 84–90. The backed-out P_eff depends on n, so P300's Gaussian law does not hold in form for w2. T1's own text flags γ_x (×1.26–1.44 in the model), yet the headline still says "w2 40.2" |
| 5d | Fully shared limit 32.7 | **CORRECT** as a number; **mislabelled** as the limit of the declared rows | Σc³/Σc² → 32.77. The declared-law limit is 35.8 (roe) / 39.6 (exact) |
| 5e | Head, collision Gram, uniform softmax: uniform rows 48.1, target-weighted 70.4, absent fraction 0.462 | **CORRECT within 3–6%** at B = 256 | Real windows, exact per row: 46.6 ± 0.2, **74.3 ± 0.3**, absent fraction **0.523** (multinomial undercounts the absent rows; DATA's 26,356/50,304 agrees with 0.523) |
| 5f | Head "as constructed" 55.0; 431/747/1198 reproduced | **UNVERIFIED** | Needs the torch model, which I was told not to run |
| 5g | wv 33–37 (roe) | **UNVERIFIED** [heuristic, roe] | The roe was low by 10% on the Gaussian-row type and by 0–25% in T1's general-Gram MC, so the exact value is plausibly 36–41 |
| 5h | wo 2.9–11.8 | **OVERSTATED as numbers**; the qualitative claim h ≲ 25 stands | Kernel: own MC gives c(1024) = **18.8** (expected K) vs 19.3. A realised pattern gives 16.5 with one head and 18.4 averaged over 4. Shared keys (QK-norm, d = 64) change it by < 1%. Burstiness changes the B = 256 white-cotangent value by ×1.38 (11.3 → 15.6) and the B = 1 value by ×0.78 (`wo_burst.out`, heuristic uniform-excess model). T1 itself says `peff.wo` is 20–50% off the model |
| 6 | T2's closed form h(1) = (π/2)(1+ρ²)/(ρ²/P_Ḡ + 1/P_x) − 1 vs T1 | **Reconciled** | See "The T1/T2 gap" below |
| 7 | "More sequences lower the crossover whenever targets share anything"; roe 76.6 / 54.3 / 36.1 | **Numbers CORRECT; statement OVERSTATED** | Own roe: 76.55, 54.34, 36.14. Real windows, exact, by B = 1/4/8/256: 67.9, 61.2, 56.5, 40.2 (monotone). In general P_eff(1) = 1 and the real law peaks at P ≈ 512 (81.9). At S = 1024 with a uniform share r on the real unigram, P_eff rises from B = 1 to B = 2–4 for r ≲ 1–3·10⁻³. T1's own Zipf(1) row rises from 49.7 to 60.2 before falling |
| 8 | Embedding: no crossover; held-out A² = coverage Σp_v(1−(1−p_v)^P) | **CORRECT** [proved] | A row moves iff its token is present, by lr per coordinate, with no fan-in sum. Coverage is 0.96 multinomial but **0.945 on real windows** at B = 256 (0.42 vs 0.47 at B = 1; 0.57 vs 0.61 at B = 4); `embed.out` |
| 8b | Alignment √((r_v + 1/c_v)/(r_v + 1)) | **CORRECT** for an in-batch position; **mislabelled** beside held-out coverage | For a held-out position: E[δ sign G]/E|δ| = r/√((r + 1/c)(r + 1)), which is 0 for independent cotangents, not 1/√c |
| 9 | Causal attention Gram 1/max(p, q); participation k_p·p → e | **CORRECT** under independent logits | Off-diagonal mass of the realised A Aᵀ over the 1/max model: 1.001 (iid logits) and 0.999 (shared QK-normed keys) |
| 9b | Approximations tr K ≈ e·ln S, roe c ≈ (e²/2)·ln S | **WRONG** as approximations | k_p·p is 2.0 / 2.44 / 2.66 at p = 10 / 100 / 1000. tr K = 15.5 (e·ln S = 18.8). Roe c = 16.6, against (e²/2)·ln S = 25.6. Only the exact c (≈ 19) should be quoted |
| 10 | Tables "real" columns at B = 1 and B = 4 | **WRONG label**: multinomial, not real text | Real windows at B = 1: white 100.2 vs 119.5, proj 67.9 vs 82.9, w1 76.4 vs 98.0, head target-weighted 82.4 vs 100.9 (16–22% lower). At B = 4: white 120.5 vs 130.7; proj agrees (61.2 vs 61.0). At B = 8: proj 56.5 vs 52.6 (+7%) |
| 11 | "Every kind has h < 256 at the demo batch on real text" | **CORRECT**, with the w2 correction | Largest is the head target-weighted row: h ≈ 116 (real 74.3). w2 is h ≈ 84–90 |

**Derivation behind rows 1–2.** Columns are iid given D. Z_j = d_iᵀX_{:,j} and x*_j are jointly Gaussian with Cov = (Sd)_{p*}. Then E[sign(Z)x*] = √(2/π)(Sd)_{p*}/√(dᵀSd), and averaging over p* gives dᵀS²d/P. The bounds follow from the Rayleigh quotient of y = S^{1/2}d.

**The T1/T2 gap (row 6).**
- With ρ² = 40.84 (replica), P_Ḡ = 35.72, P_x = 1/π_2 = 129.3, T2's form gives P_eff-equivalent **36.35**, h 56.1. In-batch, the extra (1+2ρ²)/P term changes P_eff by < 0.1%. With the multinomial ρ² = P(b_2 − π_2/V) = 66.5 it gives 36.15.
- T1's roe is 36.14. The two are the same roe quantity: R/P ≈ (ρ²χ_Ḡ + 1/P_x)/(1+ρ²), algebraically identical at large P.
- The gap to 40.2 is the expectation of the ratio versus the ratio of expectations (T2's M3 premise). It is ×1.11 on Gaussian rows and ×1.29 on w1/w3 rows. Modulation leaves the roe unchanged, since E f² = 1, so T2's form gives 36 for every row type.
- The direct MC sides with T1's exact value for Gaussian-input rows. Neither formula gives w2 (54–58).
- The replica ρ² of 40.8 against the multinomial 66.5 comes from bigram pairs repeating within documents: the noise is 1.63× that of iid positions. This does not affect step-1 P_eff, but it does affect T2's T_mix.

**Item 5: the declared-cotangent premise.**
- (i) A row's share matches the share of ‖d‖² only in expectation over the projection J_i. `peff` replaces the projected structure (a global part coherent across tokens, plus per-token parts that are correlated across tokens) with independent per-token Gaussians. This is not exact: row 3b, and the +7% at B = 8. At B = 256 it lands within 0.1%, but by cancellation (centred 39.3, shuffled 41.2, real 40.2). So 40.2 is a numerical result, not a proved consequence of the quadrature.
- (ii) On a collision Gram only the bigram enters the per-token mean. Context beyond the bigram enters only through correlated targets among positions that share an input token. My real-window MC uses the actual targets and differs from the bigram formula by < 1% at B = 256. So β^(2) (0.127–0.134) is irrelevant at init for block-0-type inputs. For deeper blocks the input stays close to a collision Gram only because the branches are 0.2% / 1.1% under torch-default init. The demo uses the engine's init, which is not established to have small branches. The cotangent passing "unchanged" through the backward Jacobian also needs small branches. It is exact only for the last block's w2/wo, up to the RMSNorm projection, which is O(1/n) in energy.
- (iii) A non-uniform softmax (logit variance 1/3) adds |s − u|² ≈ (e^{1/3} − 1)/V = 7.9·10⁻⁶, against the global share 7.7·10⁻³. That is 0.1%, negligible for hidden rows. It matters only for absent head rows, which T1 handles.

**Item 9: burstiness.**
- For collision kinds it is negligible at B = 256 (real-window MC within 1–3% of the multinomial formulas) and material at B ≤ 8 (row 10).
- For wo/wv it is **not** negligible at any B. The same-window level is 0.01231, against π_2 + E[1/max] = 0.00966 under the multinomial (excess ε = 0.0026). The excess sits inside each sequence, raises tr S, and moves wo's P_eff by ×1.38 at B = 256 under my uniform-ε model. The h of wo/wv stays ≲ 25 either way.

## Corrections (numbers to use)
- **w2 at the demo shape:** about 54–58 (h 84–90, secant ≈ −0.06, transfer ≈ 0.88), not 40.2 [numerical, direct sign MC on real pairs].
- **Gaussian-input rows with unmodulated cotangent:** 40.2 [numerical, confirmed]. No demo matrix is exactly this type: block-0 Q/K/V/w1/w3 have modulated cotangents, and w2 has non-Gaussian inputs. Present it as the Gaussian-row reference value.
- **w1/w3:** 46.5–47.9 (h 72–74).
- **Head, collision Gram:** uniform rows 46.6 (h 72), target-weighted 74.3 (h 116), absent fraction 0.523.
- **Shared limit for the declared rows:** 35.8 (roe) / 39.6 (exact). Not 32.7.
- **Real-text B = 1 values:** 67.9 (projected), 100.2 (white), 76.4 (w1).
- **Embedding coverage, real windows:** 0.42 / 0.57 / 0.945 at B = 1 / 4 / 256.
- **wo uniform-id kernel:** c(1024) ≈ 18.8 (expected kernel), 16.5–18.4 realised. Drop the ln S approximations.
- **Monotonicity:** "For any r > 0, P_eff(P) tends to b_2/b_3-type limits below 1/π_2 and is eventually decreasing in P. For the real law at S = 1024 it decreases in B for every B ≥ 1. It is not monotone in general (P_eff(1) = 1; small r rises first)."
- **Local gate under premise F:** an aside, using T2's mapping and not T1's claim. Under that mapping, h = 62 / 72 / 87 / 116 gives a local drift at width 256 of 0.074 / 0.084 / ≈0.10 / 0.122 octaves per doubling, against τ = 0.083. Only the 256→2048 secant is under the gate for all kinds.

## Allowed into the final answer
- **[proved]:** Results 1–2; the roe three-share algebra; embedding has no crossover, with coverage as the held-out A²; the 1/max(p, q) kernel under independent logits; T1 roe ≡ T2 closed form.
- **[numerical]:** real-law demo values 40.2 (Gaussian rows), 46.5–47.9 (w1/w3), 54–58 (w2), head 46.6 / 74.3. Real-window exact values decrease in B at S = 1024. Exact/roe 1.03 (real, white), 1.11 (Zipf 1), 1.19 (Zipf 1.2).
- **[heuristic]:** wv 33–37 (roe; likely 36–41 exact); wo h ≲ 25; head "as constructed" 55; anything for deeper blocks under the engine's init.
- **Must not appear:** "w2 = 40.2"; "global ≡ per-token (exact)"; "limit 32.7" for declared rows; "real" B = 1/4 columns without the multinomial label; the e·ln S and (e²/2)·ln S approximations; embedding alignment presented as held-out.

## Open
1. A closed law for w2 (non-Gaussian SwiGLU-product inputs): the n-dependent backed-out P_eff (53.9 at n = 256, 57.7 at 1024) needs the P161 / heavy-tail correction worked out for the coherent term.
2. An exact estimand for structured, projected cotangents (global coherent plus correlated per-token parts) in place of independent per-token draws.
3. All numbers are for torch-default init. The demo's engine init (branch scale) is not covered, so deeper blocks and the backward Jacobian are open.
4. wv/wo exact values with within-sequence burstiness, and the 64-dimensional value noise.
5. Q/K, and wk in particular, are not derived.
6. wv exact, beyond the roe.
7. Steps after the first (T2's domain): the global unigram part of the shared signal, |u − p|², disappears once the unigram is learned. At step 1 the global part alone already gives about 41 (shuffled-target control), so the step-1 result does not depend on the bigram detail. Later steps depend on the bigram share (centred value 39.3 at step 1).
