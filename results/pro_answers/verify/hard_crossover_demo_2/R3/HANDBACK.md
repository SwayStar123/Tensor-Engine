# R3 hand-back: O2 and O3, exact step-1 estimands

Work dir: `<scratch>/work2/R3` (scripts and `.out` logs). `DETAILS.md` was not written: my harness instructions forbid report `.md` files, so this message is the write-up. Repo untouched. Scope: step 1, block 0, later blocks treated as identity.

**Init.** The Engine arm's rendered init at the proxy width has the torch-default stds (ratio 0.994–1.010 on every matrix, Gaussian entries, kurtosis 3.0; `engine_init.out`, built at vocab 4096, seq 128, trace check off). So every number below holds for both inits at width 256. A Gaussian redraw of the torch model matches on block 0; block 3 `wq`/`wv` read about 10% lower (3 seeds, `c_gauss.out`). Other widths' rendered inits were not built.

## A. Structured cotangents on a mixed Gram (replaces R15)

**A1 [proved].** For d ~ N(0, Γ), S ⪰ 0, ΓS ≠ 0:

E[dᵀS²d / dᵀSd] = ∫₀^∞ det(I+2tSΓ)^(−1/2) · tr(S²Γ(I+2tSΓ)⁻¹) dt = ∫₀^∞ Π_k(1+2tλ_k)^(−1/2) Σ_k a_k/(1+2tλ_k) dt,

with Γ^½SΓ^½ = W diag(λ) Wᵀ and a_k = (WᵀΓ^½S²Γ^½W)_kk; 1/P_eff = that / tr S.
- Proof: 1/D = ∫e^(−tD)dt, Tonelli (N ≥ 0), then the tilted Gaussian has covariance (I+2tM)⁻¹. The integrand is O(t^(−r/2−1)) at infinity.
- Check: random pair, K = 12, rank-5 S: quadrature 14.0922, MC 14.0940 ± 0.0030. The 2×2 case gives 0.566987 (P300's value).

**A2 [proved]. Factor reduction.** If S = WWᵀ, then with E = Wᵀd ~ N(0, WᵀΓW) the ratio is EᵀWᵀWE / EᵀE.
- Token-determined input (W = one-hot Z): D = Zᵀd ~ N(0, Σ), Σ = ZᵀΓZ, ratio = Σ_u c_u D_u² / Σ_u D_u², a_k = λ_k·u_kᵀ diag(c) u_k.
- Hidden rows: Γ = T − 11ᵀ/V exactly (T the target-collision matrix; uniform softmax; Gaussian over the head's rows). So Σ = N H Nᵀ, N the batch's (input, target) count matrix, H the centring. This is exact given the batch.
- Check, five small-V configurations: brute MC minus the per-batch quadrature is within 1 SE in each (`a_small.out`).

**A3. Declared-table form [proved as P → ∞; Gaussian closure at finite P, numerical].**
Σ(c) = C(K − 1/V)C + C(1 − β), C = diag(c), K_uv = Σ_y q(y|u)q(y|v).
- **The table required is the cross-token matrix K**, in practice its block on the frequent tokens. Tail tokens enter as independent Poissonised diagonal factors.
- Neither β_v, nor the power sums b_k, nor K's spectrum alone suffices: the estimand needs the pair (Σ, C), that is each eigenvector's count weight.
- Counterexample [numerical]: two target laws with identical β_v for every v (Zipf 1.1, V = 64, P = 65,536). Distinct successors give 0.15885 (MC 0.15847 ± 0.00079); one shared successor gives 0.18796 (MC 0.18875 ± 0.00034). P_eff 6.30 against 5.32; the b_k roe says 5.15 for both.
- Closure error, table minus per-batch exact: +0.07%, +0.04%, −0.61 ± 0.20%, +0.43 ± 0.38%, 0.00%. Worst seen: −1.5% (2.3σ) at P = 1024 on the shared-successor law.
- Direct sign step, Gaussian inputs, n = 256: 0.1531 ± 0.0037 against 0.1489; 0.1597 ± 0.0023 against 0.1568.

**A4. Demo shape, real tables** (K counted on the 134M shard for the top 8192 inputs, 87% of mass; `tables.py`, `a_real.py`).

| quantity | P_eff |
|---|---|
| table form, c = Pp, head block m = 1024 / 2048 / 4096 | 39.56 / 39.55 / 39.55 (h 61.1) |
| table form, sampled head counts (3 draws) | 39.51 ± 0.17 |
| MC, iid (input, target) pairs = the declared law | 39.42 [39.15, 39.69] |
| MC, real windows (mine; round 1 had 40.17 [39.77, 40.58]) | 39.21 [38.91, 39.51] |
| P → ∞ limit (round-1 referee MC: 39.6 ± 0.2) | 38.96 |
| roe (b₂/b₃ 35.76; head-block 35.8–36.0) | 9% low |

- So round 1's 40.2 is reproduced from tables alone, within 1σ of the real windows, with no per-token cancellation.
- **Context beyond the current token:** windows minus iid in 1/P_eff is +0.5 ± 1.0%, not resolved. The replica ρ² (40.84 against 66.5) only moves the noise weight 1/(1+ρ²) from 1.5% to 2.4%, about 0.6% on 1/P_eff. P_Ḡ 35.72 against the table's 35.76.
- **Scalar bounds [proved]:** p_max ≥ 1/P_eff ≥ (E N)²/(P·E[ND]), with E[ND] = tr(CΣ)trΣ + 2tr(CΣ²). At the demo: 24.65 ≤ P_eff ≤ 61.0. The roe is neither bound when Γ ≠ I.

**A5. Head rows.** The cotangent 1/V − 1[y_p = y] is deterministic given the batch, so A1 does not apply.
- [proved] With D_u = c_u/V − N_uy and Poissonised independent tokens: E R_y = ∫ Π_u φ_u(t) Σ_u ψ_u/φ_u dt, φ_u = E e^(−tD_u²), ψ_u = E c_u D_u² e^(−tD_u²). It needs column y of the joint table.
- Small-V check: 0.12923 against MC 0.12902 ± 0.00007 (P = 128, the Poissonisation's +0.16%); 0.12820 against 0.12819 ± 0.00008 (P = 512).
- Demo shape, **not evaluated by quadrature**; MC only:

| | uniform rows | target-weighted | absent fraction | absent rows | present rows |
|---|---|---|---|---|---|
| iid pairs | 49.35 | 73.31 | 0.4618 | 32.79 | 87.1 |
| real windows | 46.59 | 74.18 | 0.5254 | 32.77 | 87.4 |
| closed form | – | – | 0.46207 | 32.73 | – |

- **The 46.6 gap is the absent fraction only** (targets are burstier across windows than the declared law). Per-class values agree; putting the counted 0.524 into the iid classes gives 46.65. This is a declared-law miss; it needs a counted absent fraction.

**A6. What `inverse_positions(gram, gamma) -> (value, kind)` should compute.**
- Any PSD pair, dense or factored: A1/A2, kind **"exact"**. This also covers Γ = I, replacing the "lower" trace value.
- Collision Gram with a declared (p, β, K): A3, kind **"closure"**, exact as P → ∞, measured error ≤ 0.6% (1.5% worst).
- Only power sums declared: the roe as value, kind **"bounded"**, with A4's two bounds. It emits no crossover.
- Deterministic rows (head): A5, a separate entry point.
- Non-Gaussian coordinates: refuse unless a scale law is supplied (B).

## B. `w2`

**B1 [proved].** Premises: coordinates independent across the fan-in, and cotangents independent of them. Then A² = nD + n(n−1)C with D = ⟨x²⟩ and C = mean over positions and rows of μ_p², μ_p = E[x_p sign G]. P_eff = (2/π)D/C.

**B2 [proved].** For a symmetric coordinate law, iid across tokens, with characteristic function χ:
μ_w = −(1/π)∫₀^∞ χ′(κD_w) Π_{v≠w} χ(κD_v) dκ/κ.
SwiGLU is a Gaussian scale mixture, x_v = s_v b_v, s = silu(a), a, b ~ N(0, 1/3). Given the scales G is Gaussian, so
μ_w = √(2/π)σ_b D_w I_w, I_w = E_s[s_w²/√(Σ_v D_v²s_v²)] = π^(−½)∫ t^(−½) (ψ/φ)(tD_w²) Π_v φ(tD_v²) dt,
with φ(z) = E e^(−zs²), ψ = −φ′, and **1/P_eff = Σ_w c_w D_w² I_w² / (P·E s²)**, row mean. That is a 1-D quadrature per (row, token). The row average over D is MC over A's cotangent law.
- Limits: many comparable tokens give the Gaussian law times 1 + (3/8)(κ_s − 1)·IPR [heuristic expansion]. One dominant token gives the factor (E|s|)²/E s² = 0.532, so P_eff × 1.88.
- The coordinate's kurtosis is 18.3, not 9. The effect is large because the top two eigen-directions of Σ carry 44% and 31% of its trace.

**B3. Checks and value [numerical].**

| batch | law | direct sign MC |
|---|---|---|
| real windows, n = 1024 | 56.95 ± 0.44 | 54.4 [53.2, 55.8] |
| real windows, n = 256 | 57.23 ± 0.70 | 58.7 ± 2.4 |
| iid pairs, n = 1024 | 55.22 ± 0.87 | 54.9 ± 1.1 |

- Pooled paired difference in 1/P_eff: −2.0 ± 1.6%. The law has no n-dependence; round 1's apparent one (53.9 against 57.7) was noise.
- Shipped model, B = 4, 6 seeds: law 88.4, model 88.2 (z −0.2).
- **`w2` at the demo: P_eff 57.0 (h 88.5) on real windows, 55.2 (h 85.7) under the declared law.** The Gaussian-coordinate estimand on the same rows is 40.3.

## C. Attention, block 0

**Structure [proved, given the forward values].** Every read's sums are linear in the head's Gaussian rows, so each row is Gaussian and A1/A2 apply. T̃ = T − 11ᵀ/V; A^a is head a's causal attention; each kv head serves 4 query heads (one kv head in total at width 256).
- **wq, wk, wv:** input Gram is the token collision ZZᵀ.
- **wv:** Γ = Σ_{a in group} A^aᵀ T̃ A^a (four independent back-projections). The common target mean survives the causal sum.
- **wq:** dq_p = B_p ξ_p, with B_p ∝ Π_{q̂_p} R_p⁻¹ Cov_{s~a_p}(R_s k̂_s, v_s) and ξ_p the head's 64-dimensional cotangent. Γ = T̃ ∘ K^q, K^q_pp′ = ⟨B_p, B_p′⟩/d. **The q/k gradient is first order**, e_ps = a_ps ξ_p·(v_s − v̄_p). Its size is the spread of values under the attention, not the logits' spread. K^q carries RoPE's ρ(Δ) = mean_f cos θ_fΔ and the context collisions, so target signal survives across sequences.
- **wk:** dk_s = Σ_a Σ_{p≥s} e^a_ps Π R_{p−s} q̂^a_p. Same-token keys in one sequence are coherent through the shared query p.
- **wo:** S^a = W^aW^aᵀ, W^a = A^aZ (attention mass on each token), Γ = T̃. Pair term C ∝ |mean_a S^a d/√(dᵀS^a d)|². The 4 copies of a value coordinate add (g−1)χ to the n-linear term, 0 ≤ χ ≤ 1 [proved bound]: at most +7% on the backed-out P_eff at n = 256.
- [heuristic limit] P_eff(wo) → ⟨s⟩/π₂ = 1 + k̄(1−π₂)/π₂, k̄ the mean participation Σ_s a_ps². The target mean aligns with the Gram's all-positions direction of level π₂. iid: 0.0250/0.00773 = 3.25.

**Values at B = 256, S = 1024** [numerical evaluation of the proved conditional form; forward values drawn from the declared init law at kernel level, `c_kernel.py`]. Real windows, 5 batches; iid declared law, 3 batches; SE over batches.

| kind | windows P_eff | h | iid P_eff | round 1 |
|---|---|---|---|---|
| Gaussian-row reference | 39.7 [39.2, 40.2] | 61 | 39.3 | 40.2 |
| w1 | 47.5 [46.7, 48.3] | 74 | 46.6 | 46.5–47.9 |
| w3 | 45.9 [44.9, 47.0] | 71 | 47.3 | 46.9 |
| wq | 50.1 [48.9, 51.3] | 78 | 47.5 | "as w1" |
| wk | 43.7 [41.3, 46.4] | 68 | 38.7 [36.2, 41.7] | not derived |
| wv | 33.5 [33.1, 33.8] | 52 | 34.1 | 33–37 roe, "36–41 exact" |
| wo, pair term | 4.20 [4.14, 4.27] | 5.6 | 3.65 | ≲ 15.6 |
| wo, one head | 3.95 | 5.2 | 3.46 | |
| wo, white cotangents | 17.3 [15.5, 19.5] | 26 | 17.6 | 11.3–15.6 |

**Check on the shipped model** (`Llama(256, 4, 50304, 1024)`, direct A² of sign(G), no estimator; B = 4, six seeds, same windows; law / model block 0, z of the paired difference): wq 100.1 / 95.2 (−1.8); wk 77.3 / 81.5 (+0.9); wv 43.2 / 44.8 (+0.6); wo 4.63 / 5.10 (+1.2); w1 81.3 / 79.7 (−0.8); w3 85.4 / 81.4 (−2.0); w2 88.4 / 88.2 (−0.2). Blocks 1–3 as constructed: wq 96–102, wk 83–84, wv 48–52, wo 3.8–4.4, MLP within 5%. Their drift with depth (wv up, wo down, |z| up to 3) is not derived.

**Reconciling `wo`.** The two round-1 numbers answer different questions. ≲ 15.6 is the white-cotangent value (uniform targets); mine is 17.3. 3.6–4.2 is the true-target value; mine is 4.2, B-independent (4.35 at B = 2, 4.6 at B = 4). The answer file's `wo` row should read **P_eff ≈ 4.2, h ≈ 5.6**. T1's 2.9 used uniform-attention participation (k̄ = 0.0150); unit logit variance gives 0.0217 on windows.

**Corrections to round 1.** `wv` exact is 33.5: the "likely 36–41" guess was the wrong direction. `wq` is 50, close to `w1` but for a different reason. `wk` is 39–44, the lowest token-input reader.

## What failed, stays approximate or refused
- Table-form closure: ≤ 1.5% at small P, unresolved at the demo. Label "closure", not "exact".
- Head rows at the demo: exact form stated and checked at small V, not evaluated on real tables. Uniform-row value misses by the absent fraction.
- `wk`: batch SE 6% (64 rows share one forward draw).
- `wo` under the declared law (3.65) against windows (4.20): within-window repeats raise ⟨s⟩ from 0.0250 to 0.0295. Burstiness is not in the declared law.
- Attention kinds have no table-only quadrature. They need the attention draw: an MC over the init law with one outer average.
- Refuse: non-Gaussian inputs without a scale law, parameters whose cotangent depends on their own input coordinate beyond O(1/√n), blocks ≥ 1 once branches are not small, and anything trained.
- NUM's estimator values (QKV 53–60, w1 60–80 at B ≤ 16) are not directly comparable with direct A²; I did not reconcile the estimator itself.

## Minimal premises
1. Token embeddings orthogonal after the norm.
2. Uniform softmax at init (0.1% effect).
3. Later blocks identity for the cotangent (branches 0.2% / 1.1% as constructed; same stds in the Engine arm at width 256).
4. Cotangent independent of the read's own input coordinates.
5. For table forms: positions iid from (p, q(·|v)).

## Files (all in the work dir)
- A: `lap.py`, `a_small.py`, `a_counter.py`, `tables.py`, `a_real.py`, `a_mc.py`, `a_head.py`, `a_head_small.py`
- B: `b_w2.py`
- C: `c_kernel.py`, `c_torch.py`, `c_compare.py`, `summary.py`, `engine_init.py`
- Logs: the matching `.out` files; `summary.out` holds the demo-shape table, `c_compare_B4.out` the model comparison.