# Referee: PR #468 κ limit-direct recursion for the hybrid proxies (GDN, KDA)

Material: `results/pro_answers/kappa_limit_direct_hybrid.{md,d/}` at f670d4e. Engine: `present-ids` branch c44b4c9.
Scripts and logs: `results/pro_answers/kappa_limit_direct_hybrid_referee.d/` (`logs/`). Labels: **P** proved, **N** numerical (se), **H** heuristic,
**C** code reading. 2 threads, all heavy runs under the shared lock and a 5 GB guard.

## 1. Claims

| claim | verdict | evidence |
|---|---|---|
| Fresh-matrix NNGP recursion; normaliser exact (eps dropped) | SURVIVES (C) | Read against `llama.py` and `torch_ops.delta_rule`: every matrix is used once per forward; scan order (decay, erase with βk, write βk vᵀ, read q) is the module's; output RMSNorm eps 1e-6 kept; gate is a separate per-channel σ(g_proj z), independent of ô given z, so the Gram of gate∘ô factorises. |
| SwiGLU closed form | SURVIVES (P, C) | c₂c₃ C∘κ_silu(C) is the standard result; series as stated. |
| Gate factor: b₀² = 1/4, even b_k = 0 (k ≥ 2), E gate = 1/2 | SURVIVES (P; N check) | σ − ½ is odd, so even Hermite coefficients vanish and b₀ = ½. `gate_check.py`: b₀² = 0.250000000000000, max even b_k² ≤ 1e-31, E gate = 0.500000000000000; the 60-term series agrees with an independent 2-D Gauss–Hermite quadrature of E[σσ] to ≤ 1.7e-16 at ρ ∈ {−0.9 … 1} for every block's c_g (`logs/gate_check.log`). |
| KDA decay constant exp(−5σ(−4)) = 0.913994 | SURVIVES (P, and the engine does the same, N) | exp(−5σ(−4)) = 0.9139942031722. f_down (n → 64) has init exponent n^-1 (law.json), so f_down z has variance c_down·256/n → 0 and f_up(f_down z) variance c_up c_down 256/n = 0.110·256/n → 0: the logit is −4 in the limit. **The engine's limit does this:** in `LimitModel` the f_down and f_up outputs of all three KDA blocks carry an empty series at `fluctuations=False` (no r⁰ term; the r^-1/2 CLT part is what that flag drops; `logs/eng0_kda_V8_P8b.log`), so the decay reads bounded_decay(0 − 4). Caveat (H): at the proxy's own n = 256 the logit noise has variance 0.11, an O(1/n) effect the limit omits by definition. |
| Pair closure | SURVIVES entrywise (P; N check); NARROWED after re-review: the assembly is not a Gram (independent blocks; equal-prefix rows differ, can be indefinite) | Proof is simpler than stated: the real model acts on each sequence separately, so at every n the (a, b) block of the finite Gram is a function of sequences a, b and the weights only; its limit is the 2-sequence limit with a, b's id pattern. Code: `pattern`/`pair_classes` key on the joint id pattern, which is all K₀ depends on (C). Case built to break it (`pair_test.py`): 3 sequences, the third sharing ids with both others, one id in all three, a 0–1 cross coincidence and a within repeat; direct T = 96 recursion vs `proxy_gram_pairs`. R = 3 replicates × 1000 heads: within mean z² 2.03, cross 2.18 (null 2.0 for the 4-dof Welch t), mean diff −1.3e-4 / +2.3e-5 against entries ~0.025 / 0.013 (`logs/pair_test_gdn.log`). R = 8: within / cross mean z² 1.13 / 1.12 (null 1.17), max \|z\| 3.50 / 5.36 over 1488 / 3072, mean diff −1e-5 / +3e-5 (`logs/pair_test_gdn_R8.log`; R = 3's max \|z\| 18.7 did not recur: few-dof se). |
| Ω and attention by MC over the exact law | SURVIVES as an **estimate** (N) | The per-head law is exact (C). The MC is unbiased per layer at a fixed C, but the recursion plugs a noisy Ĉ into later layers, so the end-to-end result carries an O(1/N) nested-MC bias that replicate spread does not see (negligible next to the O(N^-1/2) se, but "se from replicates" is a variance, not an error bound). See §3. |
| Validation against real modules: error ∝ n^-1/2, bias at se | SURVIVES (N; independent rerun) | `indep_proxy.py`: the **whole** `llama.Llama` (not per-block `finite.py`), own init code from law.json and the rules' exponents, vocab cut to the batch's ids, fresh seeds; KDA 1 × 32, n = 2048, 16 seeds against 4 recursion replicates × 10⁴: rms 2.30e-2, fluct × √n 1.008 (author 1.026), bias rms 5.6e-3 (se rms 5.8e-3), mean z² 1.08 (t₁₅ null 1.15), max \|z\| 3.65 / 496 (`logs/indep_kda_2048.log`). My recursion replicates reproduce the author's off-diagonal means (GDN 0.02635, KDA 0.02670; same generator seed). |
| "No a-priori radius" (§4 open item) | SURVIVES; sharpened in §3 | |
| Init law = realised trace stds (H) | correctly labelled H | law.json equals the present-ids branch's `graph_model(cfg).base_init` exactly (60 / 63 entries, 0 diffs). |
| §2a "LimitModel forward does not finish" | NARROWED (the cause) | Not the blocks: on the present-ids branch a forward through all 4 blocks takes 13 s per block independent of V (1–8) and of P (8, 32). The 15+ min is the readout matmul `out.weight@0` (50304 × 256V, not compacted: `lookup_dims` covers the id input only), stuck in parity bookkeeping (`Layout.collapsed` / `_fold`, py-spy). Cutting the schedule before the readout op gives the readout input in ~80 s. Memory: 3.2 GB at V = 1, 4.6 GB at V = 8; V = 16 would exceed 5 GB (estimated, not run: SwiGLU particles + readout table drawn at construction). |

## 2. Engine comparison (N)

`engine_gram.py`: `LimitModel` (present-ids, ADAM, base_init = law, `present_ids` = the batch's ids), init forward with the
schedule cut before the readout matmul, r⁰ coefficient of the readout input, particle Gram over 256V coordinates.
`fluctuations=False` (the r⁰ Gram is bit-identical with it on: V = 1, P = 8, GDN, max \|diff\| 0). Same ids as the
recursion (`check_proxy.py`'s 1 × 32 with one repeat; 1 × 8 for P = 8). Recursion: 4 replicates × 10⁴ (P = 32) or
2·10⁴ (P = 8). se per entry from the seed spread plus the recursion's se; under agreement mean z² ≈ ν/(ν−2) for ν =
seeds − 1 (2.0 at 5 seeds, 1.29 at 10). `logs/compare_P32.log`, `logs/compare_P8.log`.

| variant | P | V (256V) | seeds | rms err | fluct × √(256V) | bias rms (se rms) | mean z² (null) | max \|z\| | off-diag mean diff (engine se only) |
|---|---|---|---|---|---|---|---|---|---|
| GDN | 32 | 4 (1024) | 5 | 3.19e-2 | 0.918 | 1.40e-2 (1.43e-2) | 2.11 (2.0) | 9.38 | +6.8e-4 ± 1.1e-3 |
| GDN | 32 | 8 (2048) | 10 | 2.34e-2 | 1.005 | 7.43e-3 (7.41e-3) | 1.20 (1.29) | 3.69 | −1.10e-3 ± 5.6e-4 |
| KDA | 32 | 4 (1024) | 4 | 3.17e-2 | 0.883 | 1.56e-2 (1.59e-2) | 3.03 (3.0) | 11.1 | +3.7e-4 ± 1.5e-3 |
| KDA | 32 | 8 (2048) | 5 | 2.36e-2 | 0.951 | 1.07e-2 (1.05e-2) | 1.83 (2.0) | 8.71 | −2.31e-3 ± 7.1e-4 |
| KDA | 8 | 8 (2048) | 5 | 2.61e-2 | 1.10 | 9.6e-3 (1.22e-2) | 1.02 (2.0) | 2.64 | +5.7e-4 ± 4.2e-3 |

**Off-diagonal mean with the recursion's se.** The column above (`compare_P32.log`, not regenerated: the engine
Grams are not on this VM) carries the engine's seed se only. A `limit_p.py` rerun at P = 32 (4 replicates × 10⁴
heads, `rec_P32_rerun.log`) gives the recursion's se of that mean: 1.7e-5 (GDN, mean 0.02635, as logged) and 3.2e-5
(KDA, mean 0.02661; the logged 0.02670 is 2.8 se away, so 3.2e-5 from 3 dof understates the run-to-run spread, and it
excludes §1's nested-MC bias). Either is negligible next to the engine's 5.6e-4 / 7.1e-4: the contrasts stay GDN V = 8
−1.10e-3 ± 5.6e-4 (2.0σ) and KDA V = 8 −2.31e-3 ± 7.1e-4 (3.3σ on a t₄; −2.22e-3, 3.1σ, against the rerun's mean).
`compare.py` now adds the recursion's se. **The KDA V = 8 off-diagonal mean is unresolved:** it rests on 5 engine
seeds shared with GDN's; a ~2e-3 common-mode miss (9% of 0.026) is neither excluded nor established.

Reading: the engine's particle Gram agrees with the recursion entrywise at the se (mean z²); the off-diagonal mean is
not established (above). Its fluctuation × √(256V) (0.88–1.01) matches
the real modules' (1.01–1.04 drawn embedding), i.e. the engine at V behaves like a width-256V network. **Particle bias:**
no 1/V trend: the off-diagonal mean moves +0.7e-3 (V = 4) → −1.1e-3 (V = 8, 10 seeds, 2.0σ) for GDN; a c/V bias
is bounded by \|c\|/V ≲ 2e-3 at V = 8 (2σ). The 5-seed KDA V = 8 line (−2.3e-3, 3.3σ on a t₄) uses seeds 0–4, the same
draws as the 5 GDN seeds that moved from −2.3e-3 to −1.1e-3 when seeds 200–204 were added: GDN and KDA lines with the
same seeds are not independent evidence. Per-entry resolution: bias se rms 7e-3 (GDN V = 8) against off-diagonal
entries ~0.01–0.06, so this checks the recursion and the engine agree to ~25% of a typical off-diagonal entry
per entry and to ~1e-3 on the off-diagonal mean (the hybrids' common mode, 0.026), not better. V = 16, 32 and more
seeds were not affordable (V = 16 estimated > 5 GB; ~85 s per seed; shared lock).

## 3. A-priori error radius (P where stated; conclusion: none available end to end)

Per layer a rigorous radius exists (computed here for GDN's first mixer layer). Both MC summands are bounded a priori: delta ψ_st = ô_s·ô_t/64 ∈ [−1, 1]
(\|ô\|²/64 = ms/(ms + eps) < 1, Cauchy–Schwarz), attention (¼ Σ_h A_h C A_hᵀ)_st ∈ [−1, 1] (rows of A stochastic,
\|C_uv\| ≤ 1). Two-sided Maurer–Pontil (Theorem 1 step 2) with range 2, union over 528 entries × 4 layers at total
δ = 0.05, first mixer layer, Gram units (c_o κ_gate included), N = 10⁶ heads (≈ 15 min per layer at the measured
~9 s per 10⁴ heads): **4.6e-4 rigorous**, from the a-priori bound sample variance ≤ N/(N−1) · range²/4 of summands in
[−1, 1] (`radius.py gdn 10000 bound`, `radius_gdn_bound.log`); **2.4e-4 projected**, the sample variance at 10⁴ heads
plugged in at 10⁶ (Maurer–Pontil needs the variance of the 10⁶-head sample itself; `radius_gdn.log`).

End to end it fails. The recursion is a composition: layer l+1's MC is drawn at Ĉ_l, not C_l. The Theorem-1 tube
(Cauchy–Schwarz + Gaussian χ²: \|E_C' f − E_C f\| ≤ √(E f²)·θ, θ² = exp(m α²/(2(1 − α²))) − 1, α = ‖e‖_F/λ_min(Ĉ),
m Gaussian rows with covariance ∝ C: 194 GDN delta (3·64 + b + a), 193 KDA, 320 attention; derived here, matches
Theorem 1's 160 = 320/2) multiplies the error by ~√(m/2)·T/λ_min per layer. λ_min of the mixer inputs (GDN, 1 × 32):
0 (block 0, the repeated id; exact input, harmless), 0.068, 0.125, 0.174. `radius.py` (normaliser box, gate and
SwiGLU Lipschitz, crude √(E f²) ≤ 1): α reaches ≥ 1 (no tube) by block 2 or 3 at every N up to 10¹²
(`logs/radius_gdn.log`: N = 10⁸ → α = 0.89 at block 2, θ ~ 1e84; N = 10¹² → α = 1.2 at block 3). Even replacing
√(E f²) ≤ 1 by its measured size (~0.1) leaves ~10³ amplification per layer. **No feasible a-priori radius for the
4-layer hybrid via this route.** The recursion is therefore an estimate; its error sources are (i) per-layer MC,
O(N^-1/2), propagated nonlinearly, measured by replicate spread (se), and (ii) the O(1/N) nested-MC bias of §1, not
measured by replicates (checked, `nbias.py`: GDN 1 × 8 at 500 heads × 16 replicates vs 2·10⁴ × 4 agree, mean z² 1.24, mean diff
−7e-5, so the bias at 500 heads is ≲ 5e-4 and, scaling as 1/N, ≲ 3e-5 at 10⁴; N). A certificate would need either a Lipschitz constant of Ω in C that beats the χ² tube (the
author's open "first-order constant through the output RMSNorm"), or exact (non-MC) Ω.

## 4. Summary

All mathematical claims survive (gate series, KDA constant, pair closure entrywise, factorisation). The engine's `LimitModel`
on the present-ids branch now runs on the hybrids if the readout matmul is cut, treats KDA's decay as the constant −4
exactly like the recursion, and agrees with the recursion entrywise at the se for GDN and KDA at V = 4, 8; the KDA
V = 8 off-diagonal mean (−2.3e-3, 3.3σ with the recursion's se) is unresolved. The PR's §2a ("not obtained") is superseded: the blocking cost is the
uncompacted readout, not the forward. The recursion has no a-priori radius and cannot get one through the Theorem-1
tube; it is an N-labelled estimate.
