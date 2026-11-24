# NUM (round 3): per-class lr sensitivity and block-0 reader statistics — all [numerical]

Harness: round 2's shipped path (`num_common.py` copy; `plan.config("dense","engine",…)` → `arms.build`, AdamW on the
engine's groups, release `_schedule` / `_ema_update`), FineWeb-Edu tokens, T = 128, B = 8 × S = 128, head dim 16,
EMA half-life 8, 256 fixed validation windows (rng 4242), data order = rng(seed), init = cfg seed. 2 threads.
Reproduction: all 5 centre runs (w64 s1–3, w256 s1–2, log2 lr −8) are bit-identical (EMA and raw) to round 2's
`work2/NUM2/C/C.jsonl`, so round 2's quarter-octave shared-lr points are reused as paired points.

## Task A
Classes: E = tok.weight; Q0 = b0 wq,wk,wv; M0 = b0 w1,w3; R = all other matrices; H = out.weight; G = all norm gains
(attn_norm, mlp_norm, final norm; QK-norm has no trained gain). Every engine group holds one parameter, so each group
is in exactly one class (asserted). Run (e, c, a): base log2 lr = −8 + e via `plan.config`, then lr of every group of
class c *= 2^a (same multiplication as `arms.apply_group_lr`). Weight decay scales with the group lr (torch AdamW).

Estimators (step h octaves, per seed, then mean ± s.e. over seeds):
- r_c = [L(+h,+h) − L(+h,−h) − L(−h,+h) + L(−h,−h)] / (4h²)   (corners: (e, a))
- g_c = [L(0,+h) − L(0,−h)] / (2h);  d_c = [L(0,+h) + L(0,−h) − 2L(0,0)] / h²
- κ: quadratic fit to all shared-lr points with |e| ≤ 1 (round 2 grid −0.75…+0.75 plus new e = ±1); also the
  3-point κ at h = ½ and h = 1.  w_c = mean r_c / mean κ_fit, s.e. by leave-one-seed-out jackknife.

Noise: per-run jitter of the final EMA loss around a smooth lr curve is σ ≈ 0.007–0.021 (quadratic-fit residual sd),
the same at both widths, and not removed by common random numbers (trajectories decorrelate). At h = ½ the mixed
difference has noise ≈ 2σ ≈ 0.02–0.04 against a signal ≈ 0.01: unresolvable (Q0 at h = ½: r = 0.056 ± 0.027, seed
values 0.017, 0.043, 0.106; seed 3's 3-point κ at h = ½ is −0.30). Switched to h = 1 for Q0, M0, E (4× signal).

### Width 64 (3 seeds), EMA loss (raw loss within 0.01 of every number below)
| class | r_c (h=1) | w_c = r̄/κ̄_fit | g_c (h=1) | d_c (h=1) | aligned-gain share |
|---|---|---|---|---|---|
| Q0 | +0.0223 ± 0.0124 | +0.28 ± 0.19 | +0.0101 ± 0.0050 | +0.041 ± 0.012 | 0.017 ± 0.001 |
| M0 | −0.0238 ± 0.0095 | −0.30 ± 0.27 | −0.0498 ± 0.0031 | +0.005 ± 0.053 | 0.039 ± 0.001 |
| E  | −0.0051 ± 0.0026 | −0.065 ± 0.016 | −0.0035 ± 0.0008 | −0.020 ± 0.024 | 0.005 |
| R  | not run | | | | 0.28 ± 0.015 |
| H  | not run | | | | 0.65 ± 0.015 |
| G  | not run | | | | 0.005 |
κ_fit = 0.079 ± 0.038 (seeds 0.096, 0.135, 0.007); 3-point κ(h=1) = 0.072 ± 0.056; shared slope at −8:
−0.035 ± 0.005 per octave (optimum above 2^−8 at width 64 in this pairing). Q0 at h = ½: r = 0.056 ± 0.027.
Σ_c w_c: not checkable (R, H, G not run). Partial Σ (Q0+M0+E) r = −0.007 ± 0.017.
Additivity hint: Σ g over Q0, M0, E = −0.043 vs shared slope −0.035 (R+H+G would carry +0.008; not measured).

### Width 256 (2 seeds), Q0 only, h = 1
r_Q0 = +0.030 ± 0.010 (seeds 0.041, 0.020); κ_fit = 0.158 ± 0.014 (3-point h=1: 0.1436 ± 0.0003);
w_Q0 = +0.19 (per-seed r/κ 0.21 ± 0.07). Shared slope +0.027 ± 0.020. Aligned-gain shares (2 seeds):
E 0.006, Q0 0.033 / 0.077, M0 0.053 / 0.079, R 0.30, H 0.53–0.61, G 0.003.

### Aligned gain (centre runs): Σ_t −⟨grad_g, Δθ_g⟩ (actual AdamW step incl. decay), per class
Totals ≈ 27–30 nats over 128 steps against an actual loss drop of ≈ 3.5–4: first-order gains are mostly cancelled
by curvature, so shares are a group-local proxy only. Shares by window at w64 (steps 0–8 / 8–32 / 32–128): Q0
0.016–0.025 / 0.008–0.026 / 0.015; M0 0.036–0.040 / 0.023–0.045 / 0.035–0.050; H 0.58–0.61 / 0.51–0.70 / 0.72–0.76.
The proxy does not track w_c: it is positive by construction, while w_M0 and w_E come out negative (r_M0 at 2.5σ, r_E
at 2σ), and Q0's share 0.017 is an order below w_Q0 ≈ 0.2–0.3.

### Reading
- Q0: r > 0 at both widths; pooled (5 seed-width cells) r_Q0 = +0.026 ± 0.008 (≈ 3σ). w_Q0 ≈ 0.2–0.3 with
  s.e. ≈ 0.1–0.2; width trend unresolved (0.28 ± 0.19 vs 0.19, 2 seeds). Own optimum: g_Q0 > 0 (Q0 over its own
  optimum by ≈ g/d = 0.25 octave, 2σ).
- M0: g_M0 = −0.050 ± 0.003 (16σ): raising block-0 w1/w3's lr alone lowers the loss strongly; M0 sits below its own
  optimum. r_M0 < 0 (2.5σ): w_M0 negative; |w_M0| vs the PSD bound sqrt(d/κ) = 0.26 is marginal because d_M0 is
  unresolved.
- E: w_E = −0.065 ± 0.016; d_E < 0 (unresolved) — the Hessian is not resolvably PSD in E around this point.

## Task B
S1: no NEEDS.md at either check. S2 (NEEDS.md, wq+wk+wv of block 0, a = b = 1 octave): items 1–3 done at width 64
(3 seeds) and width 256 (2 seeds) = the Q0 h=1 rows above; item 4 own curvature H_gg done at w64 (d_Q0 = 0.041 ±
0.012, PSD bound |w| ≤ 0.72), embedding corners done at w64, head corners not run; item 5 = width 256 above.
Skipped: the split g_qk / g_v (cost), head corners.

## Task C (width 64 and 256, seed 1, lr 2^-8, one run each; `C.jsonl`, `C_table.out`)
P_eff in-batch = probe `stats.inbatch` + `corr` (row mean / pooled) on the training batch of step t (gradient before
update t; t = 128 uses one further stream batch, no update). P_x, mean share: round 2's `input_stats` on two held-out
halves of 16 × 128 positions.
| w | t | wq in: share, P_x | w1 in: share, P_x | P_eff row/pool wq, wk, wv, w1 | emb share, offdiag·n |
|---|---|---|---|---|---|
| 64 | 0 | .0075, 136 | .0098, 137 | 114/107, 104/97, 93/83, 123/103 | .0077, .970 |
| 64 | 8 | .0078, 135 | .159, 28 | 44/37, 48/40, 59/46, 20/11 | .0079, .970 |
| 64 | 16 | .0079, 134 | .166, 23 | 126/134, 66/49, 62/56, 18/13 | .0079, .970 |
| 64 | 32 | .0078, 134 | .027, 72 | 250/215, 111/100, 72/75, 50/36 | .0080, .973 |
| 64 | 64 | .0079, 134 | .010, 138 | 211/205, 145/134, 97/95, 124/131 | .0081, .977 |
| 64 | 128 | .0079, 134 | .011, 139 | 205/185, 156/157, 85/85, 116/118 | .0081, .978 |
| 256 | 0 | .0079, 133 | .0082, 135 | 129/121, 105/96, 78/70, 121/106 | .0077, .954 |
| 256 | 8 | .0082, 133 | .097, 57 | 95/80, 76/64, 54/52, 31/20 | .0080, .954 |
| 256 | 16 | .0083, 133 | .097, 57 | 115/110, 83/72, 71/63, 19/11 | .0081, .955 |
| 256 | 32 | .0081, 133 | .020, 118 | 320/324, 116/105, 101/89, 100/81 | .0080, .957 |
| 256 | 64 | .0079, 133 | .011, 132 | 432/414, 143/128, 82/77, 263/298 | .0079, .958 |
| 256 | 128 | .0079, 134 | .0086, 134 | 435/430, 136/125, 89/83, 243/270 | .0079, .958 |
Check: Σ_u p_u² = 0.007732 (unigram.npy), 1/Σp² = 129.3: the wq input's mean share (0.0075–0.0083) and held-out P_x
(133–136) match the unigram collision mass at both widths and all t (embedding rows barely move: unigram-mean row
norm falls 2.5 % at w64, 2.6 % at w256 over 128 steps). Off-diagonal Gram energy·n ≈ 0.95–0.98 ≈ 1 = random
directions. w1 input collapses at t = 8–16 (P_x 23–28 at w64, 57 at w256) and recovers to the unigram value by t = 64,
qualitatively as at the demo shape (block-0 w1/w3 rebound). wq in-batch P_eff grows 114 → 205 (w64), 129 → 435 (w256).
One seed only: no s.e.

## Deviations from the demo protocol / the request
- CPU shape (T 128, B 8, S 128, head dim 16, EMA half-life 8), as round 2. η* = 2^−8 at both widths (paired);
  at w64 the shared slope there is −0.035 ± 0.005/octave, i.e. not exactly at the optimum.
- h = 1 octave for Q0, M0, E (h = ½ only for Q0: noise-dominated). R, H, G never run, so Σ w_c = 1 is unchecked.
- Width 256: Q0 only, 2 seeds, no diagonal. Width 128 not run.
- κ uses round 2's C rows (bit-identical harness) plus new e = ±1 points; quadratic fit over |e| ≤ 1.
- Box contention: runs took 90–230 s instead of 65–90 s.

## Files
`lrsens.py` (runs), `runA.sh`, `queue3.sh`, `queue4.sh` (queues), `A.jsonl` (all task-A rows, incl. per-step gain
series on centre rows), `analyzeA.py` → `analyzeA.out`, `creaders.py` → `C.jsonl`, `C_table.out`.
