# S1: block 0's token readers in training (round 3, Target 1)

Labels: [proved], [heuristic], [numerical]. Numerics check, never feed, a formula. "Probe" = the demo-shape probe
(`ref3/probe/.../probe_demo_fans`, widths 256/512/1024, 3 seeds, t ≤ 32 at 256 and t ≤ 16 at 512/1024: nothing is
measured at t = 128 or 512). "Harness" = shipped Engine arm through `num_common.py`, width 128, head dim 16, B 8,
S 128, lr 2^-8, the demo's 512-step schedule, 64 steps, seeds 1-3, 1 thread.

Notation. Token law p (counted unigram, V = 50,304, 49,774 seen), π_k = Σ p^k: π_2 = 0.0077317 (1/π_2 = 129.34),
π_2/π_3 = 32.73, p_max = 0.040565 (1/p_max = 24.65). P = B·S = 262,144. c_u the batch count of token u. λ_t = lr_t ×
fan_in = (base/2^-8)·sched_t at every width; Λ_t = Σ_{t'<t} sched_t' (3.6, 11.5, 27.5, 118.7, 281.2 at t = 8, 16, 32,
128, 512). h = πP_eff/2 − 1.

## 1. Why they do not collapse

**T1.1 [proved]** Block 0's `wq`/`wk`/`wv` read x_p = g ⊙ rmsnorm(E[v_p]) (g the norm gain). With K(u,v) = x_u·x_v/n the
input Gram over positions is S = Z K Zᵀ (Z the position × token incidence). The stream's position-mean cannot enter.
The mean share is s = pᵀKp / Σ p_u K_uu and the population collision sum is Σ p_u p_v K_uv² = tr C²/(tr C)²,
C = Σ p_u x_u x_uᵀ/n. At a Gaussian init E s = π_2 and E tr C²/(tr C)² = π_2 + (1 − π_2)/n.
Check (harness, table form over all V rows, t = 0): s = 0.00785, 0.00765, 0.00876; collision sum minus 1/n = 0.00781.

**T1.2 [proved]** Rate bound. AdamW moves an embedding coordinate by at most c_A·lr_t per step (round 2 T2.1,
c_A ≤ 1.165); decoupled decay multiplies every row by the same factor, which rmsnorm removes. With
a_t = c_A·base·Λ_t (relative displacement of a row of rms 1),
    √s_t ≤ (√s_0 + 2a_t)(1 + a_t)/(1 − a_t)
(the last factor covers the gain g, trained at the same lr). Proof: |v/|v| − w/|w|| ≤ 2|v − w|/|w| per row, then the
triangle inequality over the p-weighted mean. Numbers at base 2^-8: s ≤ 0.0096, 0.0156, 0.0457, 0.0695 at t = 4, 8, 16,
20. Round 2 T2.6 needs s ≥ 0.071 for h ≤ 128: no such collapse is possible before t = 21, whatever the gradients
(Λ ≥ 15.5·2^-8/base in general). Deeper reads collapse at k* = 4-5 because their writers move the stream at
lr × fan_in = Θ(1) per step; the embedding moves at lr × 1. The ratio is 256 at every width.
- Absent rows move only by momentum: at most lr·Σ_k (β_1/√β_2)^k = 13 lr after the last occurrence; inside the bound.
- Counterexample to "they can never collapse": the bound is vacuous from t ≈ 60 (a ≥ 0.25) and a coordinated sign
  drift of all rows reaches s → 1 at a = O(1). Smallness over the run is not a worst-case fact.

**T1.3 [heuristic]** A common drift needs a batch-mean stream cotangent at block 0. It persists only until the
unigram is fitted by the fast writers (k* steps). Then s_t ≤ π_2 + (F c_A base Λ_{k*})², F = Σ p_u erf(√(c_u r/2)) ≤ 1
the mass of tokens whose row gradient is coherent. Values: 0.0080 (k* = 8), 0.0086 (11), 0.0105 (16). After k* the
rows drift incoherently and add at most π_2·a_t² to s.
Check [numerical]: harness s_t peaks at t = 16-24 at +5.5%, +5.5%, +6.0% of its init value (0.00828, 0.00807, 0.00928)
and stays within +6% to t = 64; the table-form collision sum moves 0.00781 → 0.00790. Probe: unweighted P_x 122-132
and top eigen-share 0.042-0.053 at every t ≤ 32 and width (T1.1 predicts 129 and p_max + O(1/n)). Round 2: 0.008-0.009
to t = 40.

**`w1`/`w3` [numerical; not derived]** Their input is rmsnorm(e_u + a_p), a_p block 0's attention write. Harness,
seeds 2 and 3 (`prof_w128_s*.jsonl`):

| t | 0 | 8 | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|---|
| E‖a‖²/E‖e‖² | .009, .010 | .058, .068 | .33, .18 | .23, .14 | .17, .09 | .14, .08 | .11, .09 |
| mean share of a | .06, .11 | .63, .67 | .73, .71 | .62, .55 | .45, .30 | .26, .27 | .27, .35 |
| `w1` input mean share | .007, .010 | .049, .060 | .19, .12 | .13, .07 | .07, .03 | .03, .02 | .02, .02 |
| `w1` unweighted P_x | 134, 138 | 99, 87 | 19, 40 | 32, 69 | 57, 109 | 80, 117 | 108, 117 |
| attended count N_att | 36.9 | 36.6, 36.4 | 36.3 | 36.4, 36.3 | 36.3, 36.2 | 35.7, 35.9 | 35.5, 35.9 |

- The identity share(`w1` input) = r·σ_a/(1 + r), r = E‖a‖²/E‖e‖², σ_a the write's mean share, holds to 10% [algebra,
  cross terms dropped].
- The dip is the write's position-mean being pumped (round 2 T2.3) while the embedding stays fixed; the share is
  capped by r/(1 + r) because the embedding cannot be diluted in fewer than ~20 steps (T1.2).
- The rebound is the decay of that position-mean: ‖ā‖²/n = 0.24, 0.13 at t = 16 → 0.030, 0.030 at t = 64.
- False: "the rebound is attention sharpening". The attended count stays 36.9 → 35.5 and the self weight 0.014-0.019.
- Why the mean is unwound after the unigram is fitted is not derived (round 2 N3). The probe's `w1` rows (P_x
  unweighted 26-35 at t = 8 → 51-121 at t = 32, width 256) show the same course at the demo shape.

## 2. The fan as a function of step

**T2.1 [proved]** Token form of the in-batch ratio for one output row with per-position cotangents d_p,
D_u = Σ_{p: v_p = u} d_p, C = diag(c):
    R = g C_x gᵀ/(‖g‖² tr C_x) = Dᵀ K C K D / (P · Dᵀ K D).
For K = I: R = Σ_u (c_u/P) D_u² / Σ_u D_u². The in-batch inverse count is the mean token frequency under the row
gradient's energy weights. This is the probe's `P_eff_in` (its `corr` removes the 1/n of §3).

**T2.2 [proved as a ratio of expectations; the exact expectation is round 2 T3.1 on Σ = C M C + C diag(σ²)]** With
μ_u the token-conditional mean cotangent and σ_u² its per-occurrence variance, E D_u² = c_u² μ_u² + c_u σ_u² and
    1/P_in = (ρ²/P_Ḡ + 1/P_N)/(1 + ρ²),
    ρ² = P Σ p²μ² / Σ pσ²,   P_Ḡ = Σ p²μ² / Σ p³μ²,   P_N = Σ pσ² / Σ p²σ².
P_Ḡ is the inverse mean frequency of the signal's tokens, P_N of the noise's tokens. P_N is what the probe reports as
the cotangent-weighted `P_x`.
Check [numerical, `lawcheck.py`]: probe, block-0 `wq`/`wk`/`wv`/`w1`/`w3`, 195 cells with ρ² > 0, measured pooled
`P_eff_in` against the law on the measured (ρ², P_Ḡ, P_x^w): log2 ratio mean −0.005, sd 0.133 (sd 0.039 on the 140
cells with ρ² ≥ 10; sd 0.24 on the 55 with ρ² < 10, where ρ²'s own SE is 20-200%).
So the measured quantity is the in-batch fan; it sits at P_Ḡ when ρ² ≫ P_Ḡ/P_N and moves toward P_N when ρ² ≲ 1.

**T2.3 [closed forms on declared tables; premises stated per row]** `stage_tables.py`:

| premise | ρ² (P = 262,144) | P_Ḡ | P_N | P_in |
|---|---|---|---|---|
| token-blind mean cotangent (`wv`: the causal sum carries the common target mean) | 2163 | π_2/π_3 = 32.73 | 125.3 | 32.7 |
| stage 0, direct read, μ² = β_u − 1/V, σ² = 1 − β_u | 71.0 | 35.8 | 125.3 | 36.1 |
| stage 1, unigram fitted, μ² = β_u − 2Σ_y q(y|u)p_y + π_2 | 67.1 | 35.1 | 125.3 | 35.5 |
| stage 2, bigram rows fitted for the top k tokens, k = 3 / 10 / 30 / 100 / 1000 | 28 / 10.7 / 3.1 / 1.2 / 0.19 | 69 / 258 / 830 / 3186 / 17,900 | 125.3 | 70 / 237 / 352 / 259 / 150 |

Checks against the probe (medians over runs, range in brackets; `lawcheck.out`):
- `wv` P_Ḡ: 33, 32, 32, 33, 34, 38, 36 at t = 0, 1, 2, 4, 8, 16, 32 [29, 53]. Law 32.73 at every t. Passes.
- `w1` P_Ḡ at t ≤ 2: 39 [36, 41], 36 [34, 40], 40. Law 35.8. Passes at t ≤ 1 (+9% at t = 0, 2).
- P_N at t ≤ 2, all reads: 121-149. Law 125.3 (129.3 for token-blind noise). Passes.
- **Fails**: stage 1 says the unigram fit leaves P_Ḡ at 35.1. Measured `wq` P_Ḡ = 56 [56, 60] at t = 4, 54 [49, 66] at
  t = 8 (9 runs, three widths), `w1` 49 [49, 49] at t = 4, `wk` 28 [28, 29] at t = 4. No table here gives 54, 49 or 28.
- `wq` at t = 32: P_Ḡ 106, 126, 405. In stage 2 this is a front at k ≈ 4-15 tokens (p* ≈ 0.02-0.007). The front's law
  p*(t) is not derived.
- Under token-blind noise and the direct read's ρ² scale the in-batch count over all fronts is at most 352 (h 552),
  reached near k = 30, and returns to 125 as the signal vanishes [closed form, stage 2 row].

**The brief's proposed mechanism is false as stated.** "Rare, poorly fitted tokens carry larger residual energy": at
the logits the per-position cotangent energy is 1 − 2q̂(y) + ‖q̂‖²; for a unigram-level model it is 1 − 2p_y + π_2 ≥ 0.93 at every position, and it depends on the target, not the input token.
Measured (harness, t = 32-64): energy per occurrence by frequency bin is flat within ±30% for `wv` and `w1` outside
the transient. The profile comes from two other places (T2.4, T2.5).

**T2.4 Norm-growth profile for `wq`, `wk` [heuristic derivation; toy-verified; harness partly]**
Premises: (a) QK-norm: the output is rms-normalised per token and head, so the cotangent at token u is η/ν_u with
ν_u = ‖q_u‖/‖q_u(0)‖ and is orthogonal to q_u [proved: Jacobian of rms_norm]; (b) η's energy is token-blind;
(c) Gaussian token features, sign step: token u's output moves by λ√(2/π)·D_ui/‖D_i‖ per row plus white λ/√n
[proved, Bussgang, round 2 T1.5 form]; (d) fresh cotangent direction each step. Then with w_u = 1/ν_u²,
    ν_u²(t+1) = ν_u²(t) + 3λ_t² [ (2/π) p_u w_u / Σ_v p_v w_v + 1/n ]        (clock N)
(3 = 1/(n σ_w²) for std 1/√(3n)). Continuous form: ν_u⁴ = 1 + 2p_uΘ, w_u = (1 + 2Θp_u)^{-1/2}; saturation w ∝ p^{-1/2}:
P_N → π_{1/2}/π_{3/2} = 2203, P_Ḡ → π_{3/2}/π_{5/2} = 42.8. The token part is width-free; the uniform part 3Σλ²/n is
not. No constant is fitted. Values (`profile_law.out`), P_N / P_Ḡ(token-blind mean under w):

| n | t = 8 | 16 | 32 | 128 | 512 |
|---|---|---|---|---|---|
| 256 | 140 / 33.3 | 168 / 34.5 | 200 / 35.6 | 253 / 36.8 | 266 / 37.0 |
| 1024 | 140 / 33.3 | 171 / 34.7 | 212 / 36.0 | 310 / 37.9 | 354 / 38.5 |
| 2048 | 140 / 33.3 | 171 / 34.7 | 214 / 36.1 | 327 / 38.2 | 386 / 38.9 |

Checks:
- Toy with the premises built in (`toy_norm.py`: demo token counts, P = 262,144, 3 seeds): P_N 142(3), 171(8),
  202(11), 232(10) against 140, 168, 200, 231 at t = 8, 16, 32, 64 (n = 256); 263(9) against 261 at n = 1024, t = 64.
- Harness, uniform part ν²(rare) − 1: 0.040, 0.208, 0.542, 0.961 against 0.048, 0.231, 0.604, 1.334 (t = 8, 16, 32, 64).
- Harness, premise (a)+(b): energy(top-frequency bin)/energy(rare bins) for `wk` 0.54, 0.43, 0.44 at t = 32, 48, 64
  against the norm ratio 0.48, 0.45, 0.44; for `wq` 0.45, 0.60 at t = 48, 64 against 0.44 (seed scatter ±0.3; at
  t ≤ 32 `wq` is not resolved).
- Harness, table-form P_N from the measured norms, increase over t = 0: +25(3), +68(6), +90(10), +108(10) against
  clock N's +10, +36, +60, +79. The clock is low by 0.4-0.75x in the increment (14% in the level).
- **Failed**: a persistent-signal clock (linear accumulation, "clock S") gives P_N 2434 at t = 32; the toy with a
  persistent token-blind mean gives 265(27) (n = 256), 258(9) (n = 1024). Growth along the mean removes the projected
  mean. Clock S is withdrawn; the toy's persistent regime is 1.3-1.6x clock N.
- Consequence: norm growth explains P_N up to about 200-370 and P_Ḡ up to about 37-49. It does not explain the
  probe's `wq` P_N ≈ 1700-2100 at t = 32 or P_Ḡ > 100.

**T2.5 The excursions [numerical; mechanism heuristic]** `outlier.py` (harness, seed 1, 6144 held-out positions):

| t | participation count of cotangent energy over positions (`wq`/`wk`/`wv`/`w1`) | energy share on sequence positions < 4 | P_N all positions | P_N positions ≥ 16 |
|---|---|---|---|---|
| 2 | 2956 / 1050 / 394 / 5682 | .10 / .30 / .53 / .04 | 132 / 165 / 130 / 128 | 127 / 161 / 139 / 128 |
| 8 | 5 / 6 / 2 / 3 | .78 / .98 / 1.00 / .98 | 1325 / 1825 / 3121 / 2082 | 126 / 88 / 119 / 94 |
| 12 | 1 / 2 / 2 / 1 | 1.00 each | 1.6e5-1.9e5 | 99 / 81 / 127 / 78 |
| 16 | 104 / 207 / 3 / 3 | .15 / .35 / .89 / .79 | 121 / 141 / 601 / 356 | 119 / 114 / 141 / 84 |
| 32 | 310 / 251 / 101 / 478 | .13 / .38 / .53 / .08 | 242 / 148 / 131 / 121 | 297 / 145 / 154 / 122 |

- During the unigram-fit transient (t ≈ 6-16) a handful of positions at the start of a window carry the cotangent
  energy of all four reads. Without them P_N is the token collision count again (78-141).
- Mechanism [heuristic]: positions with no context do not receive the pumped position-mean, so their stream norm
  stays small while every other position's grows 10²-10³x (final-stream mean square 1.1 → 88 → 880 → 3900 at
  t = 0, 8, 12, 24); the norm Jacobians scale their cotangent by 1/‖h‖.
- Probe: at t = 8 the cotangent-weighted P_x is 215-6436 in all 27 `wq`/`wk`/`wv` cells while the unweighted one is
  127-132, ρ² has median 1.5 (from 15-130 at t ≤ 4), and `w1` shows the same (133-331 against 26-35). The jackknife SE
  of ρ² is 20-200% from t = 8 on: the half-batch gradients are dominated by few positions.
- So an excursion is a noise-dominated step (ρ² ≲ 1) whose noise energy sits on a few sequence-start positions with
  rare tokens: P_in → P_N = 1/(their mean frequency). The probe's 2576 (width 1024, seed 2, t = 16) is the band top of
  h_1/h_acc at ρ² = 0.14 ± 0.30, P_x^w = 2845: ρ² is at its noise floor there, and the in-batch count of that step is
  842-890. It is a real property of that step's batch gradient, not of the population gradient.
- Whether sequence starts still dominate at the demo shape at t = 32 (`wq` P_x^w 1673-2083) is not measured.

**Which observable.** The probe's fan band is [min, max] of h_in (in-batch), h_1 (fresh, step-1 form) and h_acc
(accumulated, T_eff 370) at the ends of P_Ḡ's band. h_in is T2.2 at the batch's ρ². h_1 uses ρ² with the fresh
P_Ḡ, P_x^w. h_acc weights the signal by T_eff, so it reads P_Ḡ unless ρ² ≲ 1/T_eff. For Adam's own step the signal
is averaged over 1/(1 − β_1) steps: ρ²_eff ≈ ρ²(1 + β_1)/(1 − β_1) = 19ρ² if the mean persists that long
[heuristic], so its fan is nearer P_Ḡ than the single-batch h_in.

**Predictions against the probe** (P counts; probe medians over runs and widths, range in brackets):

| t | `wv` P_Ḡ law | probe | `wq`/`wk` P_Ḡ law (T2.3 + clock N) | probe `wq` | probe `wk` | P_N law (`wq`,`wk`; `wv`) | probe P_N `wq` / `wk` / `wv` |
|---|---|---|---|---|---|---|---|
| 0 | 32.7 | 33 [32, 37] | 32.7-35.8 | 34 [34, 40] | 38 [33, 42] | 125-129 | 125 / 144 / 131 |
| 8 | 32.7 | 34 [31, 41] | 33.3-36.4 | 54 [49, 66] **fails** | 30 [27, 33] | 140; 125-129 (excursion not predicted) | 1244 / 709 / 5386 **fails** |
| 16 | 32.7 | 38 [29, 48] | 34.5-37.7 | 58 [27, 277] **fails** | 41 [32, 68] | 168; 125-129 | 404 / 219 / 206 |
| 32 (256 only) | 32.7 | 36 [35, 53] | 35.6-39.0 | 126 [106, 405] **fails** | 43 [41, 54] | 200; 125-129 | 1775 / 427 / 235 |
| 128, 512 | 32.7 | not measured | 36.8-40.3; 37.0-40.5 (n = 256) | - | - | 253; 266 (n = 256) | - |

In-batch P_in: between the row's P_Ḡ and P_N by T2.2; probe row means 34-57 (t ≤ 4), 43-196 (t = 8), 29-842 (t = 16),
41-681 (t = 32).

## 3. Floor and width

**T3.1 [proved]** For K = I and any cotangents, at any step: c_min⁺/P ≤ R ≤ c_max/P, so P_eff ≥ P/c_max → 1/p_max =
24.65 and h ≥ 37.7. The same bound holds for P_Ḡ and P_N separately. For general K: R ≤ λ_1(S)/tr S, the top
eigen-share of the input Gram (any read, any cotangent; Rayleigh quotient of C^½KC^½). Probe: eigen-share 0.042-0.053,
so raw P ≥ 19-24 at every measured step. Check: the smallest of the probe's 603 in-batch `wq`/`wk`/`wv` cells (every update, 9 runs) is 25.98; the largest 1952.
Upper bound [proved, ratio of expectations]: if σ_u² ∈ [σ_lo², σ_hi²] then P_N ≤ (σ_hi²/σ_lo²)/π_2.

**T3.2 [proved to first order in 1/n for Gaussian rows independent of the cotangents; MC]** With K = I + Δ,
E Δ_uv² = 1/n: R_raw = R_tok + (1 − R_tok)/n + O(n^{-3/2}). The off-diagonal collisions of the embedding Gram are the
"1" of 1 + h/n and nothing else: there is no separate N_loaded/n term in a step's fan. MC (`ke_width.py`, P = 65,536,
6 seeds): n·(R_raw − R_tok) = 0.96(3), 0.97(3), 0.97(6), 1.06(9) for white cotangents at n = 256, 512, 1024, 2048;
0.99(2), 0.98(1), 0.99(3), 1.01(4) for a rare-token-weighted profile (P_tok ≈ 750). A token-blind mean cotangent gives
0.4(3), 0.5(3), 2.1(5), 1.2(8): consistent, less precise.
Round 2's resolved count n_res(n) concerns the lr optimum (the sample Gram's spectrum against the residual), not the
step fan. In training the trained embedding's off-diagonals move the table-form collision sum by +1.2% to t = 64
(harness), so T3.2 holds along the run to that order.

**Width.** The token-level count is width-free to leading order: the tables of T2.3 have no n; clock N's token part
is width-free and its uniform part 3Σλ²/n lowers the profile at small n (P_N at t = 512: 266, 311, 354, 386 at
n = 256, 512, 1024, 2048). So h/n falls with width, as 1/n for the signal count and as n^-0.82 for the noise count at
t = 512. Probe: P_Ḡ medians of `wq`/`wk`/`wv` 33, 37, 34 (t = 8) and 44, 38, 36 (t = 16) at widths 256, 512, 1024: no
trend [numerical].

## 4. Consequences

Own-output step ratio √(1 + h/n):

| fan | P | h | n = 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| floor (T3.1) | 24.65 | 37.7 | 1.071 | 1.036 | 1.018 | 1.009 |
| signal, token-blind mean (`wv`) | 32.73 | 50.4 | 1.094 | 1.048 | 1.024 | 1.012 |
| signal, direct stage 0 | 35.8 | 55.2 | 1.103 | 1.053 | 1.027 | 1.013 |
| noise, token-blind | 129.3 | 202 | 1.338 | 1.181 | 1.094 | 1.048 |
| noise, clock N at t = 512 | 266 / 311 / 354 / 386 | 417-606 | 1.622 | 1.398 | 1.242 | 1.138 |
| stage-2 envelope | 352 | 552 | 1.776 | 1.442 | 1.241 | 1.127 |

Probe, `wq`/`wk`/`wv` (`lawcheck.out`): at the median P_Ḡ the ratio is 1.093 / 1.055 / 1.025 (t = 8) and 1.126 / 1.056 /
1.027 (t = 16) at 256 / 512 / 1024; at the median in-batch row count 1.159 / 1.131 / 1.055 and 1.131 / 1.064 / 1.037;
at the largest in-batch count 1.48 / 1.23 / 1.09 (t = 8) and 1.36 / 1.30 / 1.51 (t = 16).
So across a doubling the signal-side ratio falls by 4% (256 → 512), 2.3%, 1.2%; the noise-side by 12-14%, 7-11%,
4-8%.

Minimal premises: token-determined input (exact for `wq`/`wk`/`wv`); near-orthogonal token features (T1.2-T1.3);
for a value, the per-token signal and noise profiles (μ_u², σ_u²) and ρ².

Undetermined:
- U1 ρ²(t) past the transient, hence where between P_Ḡ and P_N a step sits. Minimal premise: the per-occurrence
  signal-to-noise of the read's cotangent after the unigram fit.
- U2 The signal profile of `wq` (P_Ḡ 54 from t = 4, 106-405 at t = 32) and `w1` (49 at t = 4). Minimal premise: the
  fitting front p*(t), or the token profile of the query cotangent's mean.
- U3 The size and duration of the sequence-start noise at the demo shape past t = 16.
- U4 Why the block-0 attention write's position-mean decays (the `w1`/`w3` rebound).
- U5 A bound on s_t for the whole run: T1.2 is vacuous from t ≈ 60; T1.3 rests on the mean cotangent not persisting.
- U6 The weight of these reads in the lr optimum (round 2 N2) is untouched here.

## Files

`tables.py`, `stage_tables.py` (declared-table constants), `lawcheck.py` (T2.2 against the probe), `profile_law.py`
(clocks), `toy_norm.py` (toy for the clocks), `ke_width.py` (T3.2 MC), `prof.py` + `show.py` (harness per-token
profiles; `prof_w128_s{1,2,3}.jsonl`, seed 1 without the `w1`/attention block), `outlier.py`, `quoted.py`; each with
its `.out`.
