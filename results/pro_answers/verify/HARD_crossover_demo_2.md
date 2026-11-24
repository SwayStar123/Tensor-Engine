# HARD_crossover_demo_2: referee

Referee of `results/pro_answers/HARD_crossover_demo_2-claude.txt` (branch `claude/modest-planck-s9gabm`, 689970e)
against the brief and addendum (`pro-answers`, 594675c), round 1's referee (`cl-ref-crossover-demo`, 4b33185), the
demo-shape probe (`cl-probe-demo-fans`, af2bec1) and PR #418 (96933f3). Independent of the authors: every number below
is re-derived by hand or produced by the scripts in `HARD_crossover_demo_2.d/` (README there). None imports the
authors' code; the pair's parameters are read from their `R1b/g3.py`, as the object under test. Their referee notes are
not used. Nothing is fitted.

**Bottom line.** The answer's conclusion stands and is stronger than PR #418's rule: no width drift of the lr optimum
is derivable for any sign-stepped arm, on or off the crossover's plateau. Its counterexample, rate bound, integral,
collapse laws and non-additivity all reproduce. Six things do not stand as written:

1. The pair is a counterexample for frozen-feature reads only. On the engine's own rendering of the same graph (embedding
   trained) one member has no resolvable optimum, so the contrast does not transfer to the shipped arm.
2. T3.1 is not new: it is P300 (9), shipped in PR #418 as `effective_positions.gaussian` (equal to 7 digits). There is
   no R15 to replace.
3. The cross-token matrix K is not needed at the demo batch. PR #418's unigram-target law reads 40.4 against 39.4 ± 0.5
   on real windows; K moves the count by 4.5%. Requiring it, and refusing a value without it, is unjustified.
4. "+20% per doubling toward later collapse" (T2.4) is not reproduced: the collapse step has no width trend.
5. k* = 3-11 contains a measured bias correction. From declared inputs alone it is 3-9; the probe measures 4 at 2⁻⁸.
6. The remedy "a width grid at a small vocabulary (n > V) would test the exponents" needs n ≥ 16 V. At n = 4-8 V a
   wrong exponent passes τ and the engine's fails it.

## How it was checked

- **Hand**: T2.1, T3.1, T3.2-T3.3's covariance, T3.6's one-token factor, T4.0 (below).
- **Executed, engine path**: toys traced and rendered by `trace` / `derive_for` / `parameterize` and stepped by
  `EngineOptimizer(ADAM)`, float64, 6-8 seeds (`pair_engine.py`, `plateau.py`; the latter on PR #418's checkout).
- **Executed, shipped arm**: `experiments.release.arms.build` on `plan.config("dense", "engine", ...)`,
  `torch.optim.AdamW` on the engine's groups as `release/train.py`, float64, real text, 3 seeds per cell
  (`collapse.py`, `joint_rows.py`, `fans.py`). The trace check is on at 8 × 128 and off at 256 × 1024 (memory), as in
  round 1.
- **numpy**: `adam_bound.py`, `estimand.py`, `token_level.py`, `collapse_laws.py`, `w2_constants.py`, `separate.py`.
- **Corpus**: a third shard (FineWeb-Edu `sample/100BT/005_00000`, 24M tokens, the release tokeniser and split; the
  authors used 000, round 1's referee 007). π₂ 0.007796, 1/π₂ 128.3.
- **Controls**: one per central claim; each is named beside its result and each fired.
- **Not run**: no lr sweep on the Llama arm, nothing trained at 256 × 1024 (the probe's JSON is read instead), no
  hybrids, no softmax toys.

## Verdicts

| # | Claim | Verdict | Basis |
|---|---|---|---|
| V1, §1.4 | a fixed-task pair matched in ρ², P_x, P_Ḡ, h(1) drifts differently | CORRECT in its class; "≤ 2%" NARROWED | §1: A − B = +0.185(32), +0.130(24) per doubling (Adam, EngineOptimizer, 8 seeds). On my target draw the match is 3-6%, not ≤ 2%. Control: same split, fresh targets: 0.00(3), −0.02(2) |
| V1 | "the drift is not a function of round 1's step-1 statistics" | CORRECT for those four scalars; NARROWED as a statement about step-1 statistics | the answer's own §1.3 makes the drift a functional of the init joint measure, also a step-1 quantity |
| V1 | relevance to the shipped arm | NARROWED | §1: with the embedding trained, member A's loss is flat to 1% over three octaves of lr: no optimum to compare |
| V3, §1.5 | trained embedding: drift ≤ 0; decays like V/n once n > V; does not decay at n < V | CORRECT | §5: −0.78 −0.42 −0.17 −0.11 −0.05 (V = 128, n 128 → 4096); −0.09 −0.35 −0.52 (V = 2048, n 64 → 512) |
| T2.1 | per-step rate bound, c_A ≤ 1.165, width-free under the rendered lr | CORRECT (proved) | §2: Cauchy-Schwarz, equal to a direct maximisation to 5 digits; executed max 0.99999-1.00000 of the bound, 19 runs; lr × fan-in = 256·base·fan-in/n at widths 64, 128, 256 |
| V4 | "the collapse rate is width-free" | CORRECT as measured; the bound proves only the upper side | §2: step at s = ½ is 4.9, 5.0, 4.8 at widths 64, 128, 256; probe: step 4 at 256, 512, 1024 in 9 of 9 runs |
| T2.4 | "+20% per doubling toward later collapse" | REJECTED | §2: Λ at s = ½: 1.46, 1.52, 1.42 at 64, 128, 256 (3 seeds each, sd 0.08-0.26) |
| T2.3, §2.4 | k* ≈ 3-11 at the demo shape for base lr 2⁻⁷..2⁻¹⁰ | CORRECT at 2⁻⁸ (measured 4); other lrs UNVERIFIED at demo shape; "heuristic" NARROWED to numerical | §2 |
| T2.6, T2.7 | step-1 count with a shared direction; ceiling h ≤ 21.3, 8.1, 4.6, 1.0 | CORRECT | §2: MC within 1.5% of T2.6; control: centred cotangents read 135-4100 against the ceiling 116-1.3 |
| T3.1 | the one-dimensional integral | CORRECT (proved); not new | §3: = PR #418 `gaussian` to 7 digits on 12 PSD pairs; MC \|z\| ≤ 1.2; a direct sign step \|z\| ≤ 2.4 |
| V5 | "it replaces refusal R15" | REJECTED | R15 is a refusal of round 1's own §6; PR #418 has the integral at any Γ |
| T3.3 | β_v does not determine P_eff (pair 6.29 / 5.30) | CORRECT | §3: 6.29 / 5.31, 3 seeds each |
| V5, §5.2 | "it needs the cross-token target-collision matrix"; refuse a value without it | NARROWED | §3: at 256 × 1024, windows 39.4 ± 0.5, i.i.d. pairs 38.6 ± 0.1, independent targets 40.3 ± 0.2, PR #418 40.36 |
| §3.1 | table form 39.55, windows 39.21 | CORRECT | §3: 39.43 ± 0.52 on another shard |
| §3.4 | demo-shape table: w2 57.0, wq 50.1, wk 43.7, wv 33.5, wo 4.2 | CORRECT within seed scatter; its intervals NARROWED | §3: probe 47.7, 45.8, 35.1, 4.8 (wq, wk, wv, wo; sd 4-17% over 9 runs); executed here 46.7, 52.0, 33.3, 4.4 and `w2` 55.7; the probe's `w2` (41) is the Gaussian-coordinate estimand |
| T3.6-T3.7 | `w2` scale-mixture law; kurtosis 18.3; one-token factor 0.532 | constants CORRECT; the law UNVERIFIED beyond its level | §3: 18.35, 0.5317 (quadrature), 0.531-0.533 (sign step) |
| T3.5 | head rows by a deterministic-row integral | UNVERIFIED | not evaluated by the answer either; its head counts (46.6-49.4) are below the measured 49-61 |
| T4.0, V6 | joint row not additive: cross-group terms 72-89%, 3.6-9× | CORRECT | §4: 0.70-0.83, 3.3-5.8× (widths 64, 128, 256; 3 seeds); control: random signs −0.006 to +0.016 |
| T4.2, §4.2-4.3 | conditional theorem, closed slopes −0.37 / −0.035, hybrids | UNVERIFIED | the answer predicts no demo row from them |
| V7 | `predictions.py` should always report undetermined | CORRECT; PR #418's "none on the plateau" REJECTED | §5: where `predictions.plateau` says "none" the engine-rendered toy drifts −0.27(4), −0.17(2) per doubling |
| V7 | the demo's drift test cannot separate an exponent error from finite-size effects | CORRECT | §5: at n < V a −0.25 error reads +0.01 over the grid, the engine's rule −0.32 |
| §5.1 | "a width grid at a small vocabulary (n > V) would" | NARROWED to n ≥ 16 V | §5 |
| §5.2 | engine rule changes | NARROWED: written against round 1's §6, not PR #418 | §6 |

## 1. The O1 counterexample (focus 1)

`pair_engine.py`. The toy is rendered by the engine: embedding init 1, lr 1; read init n⁻¹, lr n⁻¹ (`format_table`).
The answer's class is this graph with the embedding frozen.

- **Matched statistics.** Hand: with W = 0 the four statistics read the split only through Σ w_l p_l^k, k = 0, 1, 2, and
  the two splits agree in those to 1e-16. On one realised task (my target draw, 6 feature seeds), A − B:

  | n | ρ² | P_x | P_Ḡ | h(1) |
  |---|---|---|---|---|
  | 128 | −0.036(4) on 0.55 | 0 on 34.1 | −0.80(18) on 16.5 | −1.3(4) on 49 |
  | 256 | −0.034(3) | 0 on 34.7 | −0.90(10) on 16.8 | −1.4(1) on 50 |
  | 512 | −0.031(3) | 0 on 35.0 | −0.98(4) on 16.9 | −1.7(2) on 50 |

  3-6%, not ≤ 2%: the 2- and 8-token levels carry 21-51% of the energy on ten targets per row, so one draw's level
  energies are off their means. Under F or Q a 3% change of h moves the drift by under 0.01, so the match is good
  enough.
- **Drift, embedding frozen** (EngineOptimizer(ADAM), 8 paired seeds, widths 128 → 256 → 512):
  A −0.115(32), −0.150(20); B −0.300(17), −0.279(9); A − B paired +0.185(32), +0.130(24), secant +0.157(21). Optima
  1.0-1.3 octaves apart. The answer's Adam row (−0.08, −0.11 against −0.32, −0.29) reproduces.
- **Control.** A2 (A's split, fresh targets): −0.119(24), −0.132(15). A − A2: 0.00(3), −0.02(2). The detector does
  not fire on equal joint measures.
- **What it shows.** F and Q map a fan to a drift; the pair has one fan and two drifts 2τ apart, so neither can be
  registered. Both members are ≤ 0: the pair bounds nothing in sign. "No functional of the step-1 statistics" is too
  wide: the init joint measure (λ_k(n), e_k(0)) is a step-1 quantity and the answer's §1.3 says it does determine the
  drift in this class.
- **Relevance to the shipped arm.** The read is the engine's rule; the frozen embedding is not. With the embedding
  trained (the engine's rendering of the same graph, trace base 8): B −0.270(6), −0.153(7). A's final loss stays
  within 1% of its minimum from 2⁻⁵·⁵ to 2⁻²·⁵ at every width (0.240-0.247; floor 0.238, its unlearnable tail), and 11
  of 16 fits at widths 256 and 512 sit on the grid edge (`out/pair_curves_trained_A.out`). No optimum is resolved, so
  the pair is not a counterexample there. What transfers is the logic (no map from these four scalars exists in
  general) and a second point the answer makes only for the Llama: where the bowl is flat the drift is not an
  observable.

## 2. The collapse: rate bound and k* (focus 2)

- **T2.1, hand.** m_t = (1 − β₁) Σ β₁^k g_{t−k}, v_t = (1 − β₂) Σ β₂^k g²_{t−k}; Cauchy-Schwarz gives
  |m̂_t| / √v̂_t ≤ c_A(t) = (1 − β₁)/(1 − β₁ᵗ) · √((1 − β₂ᵗ)/(1 − β₂) · (1 − rᵗ)/(1 − r)), r = β₁²/β₂, attained at
  g_k ∝ (β₁/β₂)^k. It needs β₁² < β₂. At the demo's (0.9, 0.95): c_A(1..8) = 1, 1.0004, .., 1.0074, increasing to
  1.1650. A direct maximisation over g agrees to 5 digits at t = 2, 4, 8 (`adam_bound.py`). eps only lowers it.
  Controls: (0.9, 0.999) gives 7.27 and (0.9, 0.99) gives 2.35, so 1.165 is the demo's, not Adam's.
- **Executed** (`collapse.py`, 19 runs: widths 64, 128, 256 at 2⁻⁸; 2⁻⁷, 2⁻⁹, 2⁻¹⁰ at width 128; 3 seeds; 10-22 steps).
  max over nn.Linear, rows and positions of |(ΔW a)_i| / (lr c_A(t) ‖a‖₁), weight decay's part removed:
  0.99999-1.00000. Never above one, and attained (the head). lr × fan-in / base = 256 (704 for `w2`, fan-in 2.75 n) at
  widths 64, 128 and 256; betas (0.9, 0.95) on every group; embedding lr = base. Width-free: CORRECT.
- **It is an upper bound.** The collapse needs amplification, which is T2.3 (heuristic). "Proved in part" is the right
  label.
- **Collapse step, CPU shape (8 × 128)**: head-input mean share s crosses ½ at

  | base lr | 2⁻⁷ | 2⁻⁸ | 2⁻⁹ | 2⁻¹⁰ |
  |---|---|---|---|---|
  | step (width 128, seeds 1 / 2 / 3) | 3.6 / 3.7 / 3.4 | 5.0 / 5.3 / 4.8 | 7.4 / 7.6 / 7.0 | 10.4 / 10.6 / 9.9 |
  | Λ there | 1.64 / 1.72 / 1.53 | 1.51 / 1.66 / 1.40 | 1.55 / 1.62 / 1.42 | 1.48 / 1.52 / 1.36 |

  Steps and lr trade through Λ (k* ∝ lr^-½): CORRECT. At 2⁻⁸, Λ at s = ½ is 1.66 / 1.55 / 1.17 (width 64),
  1.51 / 1.66 / 1.40 (128), 1.51 / 1.35 / 1.39 (256): no width trend; T2.4's "+20% per doubling" was one pair.
  Block 0's `wq` input keeps s ≤ 0.01 in every run. Control: uniform ids and targets, 20 steps: no mean share, top
  eigen-share 0.56 at most (the answer's C1).
- **T2.3 from declared inputs only** (`collapse_laws.py`, my reading of its text): Λ*(s = ½) = 1.06 at 8 × 128 and
  0.70 at 256 × 1024. Measured: 1.2-1.7 at CPU shape (early by 1.1-1.6×, inside the answer's stated 1.2-1.75×).
- **Demo shape, against the probe** (base lr 2⁻⁸, the only one it ran): the median in-batch P_eff of blocks 1-3 and the
  head first falls below 12 at update 4 in 9 of 9 runs (widths 256, 512, 1024); the head input's top eigen-share is
  0.05 at t = 2, 0.54-0.62 at t = 4, 0.96-0.98 at t = 8. So Λ at s = ½ is just under Λ₄ = 1.0, the recursion is early by
  about 1.3×, and k* = 4.
  - Declared-only k* (s = 0.4 / 0.5 / 0.8): 3 / 3 / 3 at 2⁻⁷, 4 / 4 / 4 at 2⁻⁸, 5 / 5 / 6 at 2⁻⁹, 7 / 7 / 9 at 2⁻¹⁰.
  - The answer's 3-4, 4-5, 6-7, 9-11 multiplies Λ* by its CPU-shape bias. That is a measurement used as an input:
    label it numerical. Both versions give 4-5 at 2⁻⁸ and the probe reads 4. The rows at 2⁻⁷, 2⁻⁹, 2⁻¹⁰ are not
    measured at the demo shape. The probe's "4-7" is one lr: 4 is the onset, 7 is s ≥ 0.9.
- **T2.6 / T2.7** (real unigram counts, 1024 uses): MC 59.2, 12.75, 5.62, 3.54, 2.21, 1.28 at s = 0.1, 0.31, 0.5,
  0.64, 0.8, 0.97; T2.6 58.4, 12.85, 5.62, 3.53, 2.21, 1.28; ceiling 116, 14.2, 5.81, 3.59, 2.22, 1.28 (h 21.3, 8.1,
  4.6, 1.0 as quoted). Control: batch-centred cotangents read 135-4100, far above the ceiling, so the white-cotangent
  premise is load-bearing. At the demo batch the cotangents share a mean (ρ² 10-150 in the probe), so the ceiling's
  premise fails there; the measured counts (1-2) are below it anyway.

## 3. The estimand and the demo-shape table (focus 3)

- **T3.1, hand.** 1/D = ∫ e^{−tD} dt; E e^{−t dᵀSd} = det(I + 2tSΓ)^{−½}; under the tilt d ~ N(0, Γ(I + 2tSΓ)⁻¹). Proved.
  Conditional on d the coordinates are independent Gaussians, so A² = n⟨s⟩(1 + (2/π)(n − 1)/P_eff) with
  1/P_eff = E[dᵀS²d / dᵀSd] / tr S exactly, at any n.
- **Numerics** (`estimand.py A`, 4 seeds × {full, rank-3 S, rank-2 Γ}): my quadrature equals PR #418's
  `effective_positions.gaussian(gram, cotangent_covariance)` to 7 digits in all 12; MC over d: z in [−1.2, +0.9]; a
  direct sign step U = sign(dX) on 8 cases: z in [−2.4, +2.2]. Controls: the ratio of expectations misses by +43 to
  +285 σ, the same integral at Γ = I by 16-372 σ.
- **So T3.1 is P300 (9), already in PR #418.** Round 1's referee said so ("the estimand exists per batch; missing is
  its expectation over the token draw"). What round 2 adds is that expectation: T3.2's factor form and T3.3's closure.
- **β_v pair** (`estimand.py B`): shared successor law 5.31, rotated 6.29 (3 seeds each, ± 0.01); β_v equal to 6
  digits. CORRECT. PR #418's law, which reads only the targets' marginal, gives 5.33 and 5.64: exact where targets are
  independent of the ids, 10% low where they are not.
- **At the demo batch K is a 4.5% effect** (`token_level.py`, Gaussian rows, 8 batches of 256 × 1024):

  | law | P_eff | h |
  |---|---|---|
  | real windows | 39.43 ± 0.52 | 60.9 |
  | i.i.d. (input, next) pairs: the declared bigram law | 38.55 ± 0.14 | 59.6 |
  | i.i.d. inputs, independent unigram targets | 40.33 ± 0.18 | 62.3 |
  | PR #418 `collisions(256, 1024, tokens, targets=unigram)` | 40.36 | 62.4 |
  | control: uniform targets (PR #418 without targets: 131.7) | 134.5 ± 0.8 | 210 |

  The answer's 39.21 [38.91, 39.51] on windows reproduces on another shard. Real windows sit between the two laws: the
  bigram law reads 2.2% below them and the unigram law 2.4% above. "Power sums and β_v alone are refused as inputs to
  a value" would refuse a law that is already within 2.4% of the demo.
- **Demo-shape table against measurements at 256 × 1024.** Probe: in-batch P_eff at t = 0, mean (sd) over 9 runs.
  Executed: the sign count of the executed step, round 1's referee (seeds 1 / 2 / 3, shard 007) and mine (shard 005).

  | kind (block 0) | answer | probe | executed, round 1 | executed, mine (seeds 1 / 2 / 3) |
  |---|---|---|---|---|
  | wq | 50.1 [48.9, 51.3] | 47.7 (3.7) | 59 / 46 / 49 | 51 / 42 / 47 |
  | wk | 43.7 [41.3, 46.4] | 45.8 (2.5) | 50 / 46 / 50 | 65 / 42 / 49 |
  | wv | 33.5 [33.1, 33.8] | 35.1 (2.0) | 42 / 32 / 45 | 29 / 38 / 33 |
  | wo | 4.20 [4.14, 4.27] | 4.8 (0.8) | 5.7 / 3.5 / 6.4 | 3.8 / 5.2 / 4.2 |
  | w1, w3 | 47.5, 45.9 | 47.4, 47.1 (2.1) | 54 / 54 / 51 | 48 / 50 / 51, 47 / 48 / 51 |
  | w2 | 57.0 (Gaussian-coordinate 40.3) | 41.3 (3.8) | 61 / 69 / 63 | 51 / 56 / 61 |
  | head, uniform rows | 46.6-49.4 | 53.4 (2.7) | 58 / 52 / 61 | 49 / 52 / 50 |

  - `wq`, `w1`, `w3`: agree. `wk`, `wv`, `wo`: 5-13% below the probe's mean, inside the model-seed scatter
    (sd 5-17%) and outside the answer's own intervals, which are batch-to-batch only.
  - My executed means (46.7, 52.0, 33.3, 4.4 for wq, wk, wv, wo; 55.7 for `w2`) are within 7% of the answer except
    `wk`, where one seed reads 65. Round 1's referee read 5-24% higher on its shard; here the gap is not systematic.
  - `w2`: the probe's estimator assumes Gaussian coordinates, so its 41.3 checks the answer's 40.3, not its 57.0.
    The sign count that the step executes is 51-69 (blocks 1-3 here: 53-64): the scale-mixture law is the right one
    and its level is inside the scatter. Its constants check (`w2_constants.py`): kurtosis 18.35; one-token factor
    0.5317 by quadrature, 0.531-0.533 by a direct sign step.
  - Head: the answer is 0-20% low (0-10% on this shard).

## 4. Joint rows (focus 4)

T4.0 is an identity. `joint_rows.py`: the shipped arm at init, 8 × 128 real text, 39 groups; f_g = the logits'
derivative along −lr_g sign(G_g) (central difference, float64); cross share = 1 − Σ_g ‖f_g‖² / ‖Σ_g f_g‖².

| width | Frobenius, seeds 1 / 2 / 3 | × quadrature | Fisher | × | random signs | executed / first order, 2⁻⁸; 2⁻¹⁰ |
|---|---|---|---|---|---|---|
| 64 | 0.810 / 0.806 / 0.812 | 5.1-5.3 | 0.815 / 0.803 / 0.807 | 5.1-5.4 | −0.006 / 0.000 / +0.016 | 0.51-0.65; 0.88-0.96 |
| 128 | 0.779 / 0.774 / 0.768 | 4.3-4.5 | 0.808 / 0.819 / 0.801 | 5.0-5.5 | −0.005 / −0.005 / +0.009 | 0.56-0.71; 0.91-0.98 |
| 256 | 0.720 / 0.726 / 0.701 | 3.3-3.6 | 0.827 / 0.818 / 0.809 | 5.3-5.8 | −0.001 / +0.002 / −0.002 | 0.60-0.68; 0.96-0.97 |
| 128, uniform ids and targets | 0.657 | 2.9 | 0.673 | 3.1 | +0.002 | 0.86; 0.98 |

- CORRECT: 70-83% and 3.3-5.8× here against the answer's 72-89% and 3.6-9×. The mean pair cosine is +0.12 to +0.13.
- The Frobenius share falls with width (0.81, 0.77, 0.72) as the head's own row grows (0.24, 0.41, 0.58 of the
  quadrature sum); the Fisher share does not move.
- Control: independent random signs in place of sign(G_g) give −0.006 to +0.016. With uniform ids and targets the
  share is still 0.66: the non-additivity is not only the targets' shared mean.
- First order is not the executed row at 2⁻⁸ (executed / first-order energy 0.51-0.71; 0.88-0.98 at 2⁻¹⁰), as the
  answer says.
- T4.2 and the closed slopes are not checked: no demo row is predicted from them.

## 5. The registration (focus 5)

**"Always undetermined" is right, and PR #418's rule is not enough.** PR #418 registers "none" where every stepped sign
read's fan at the base build is past the slope onset of its hard-uses crossover (`predictions.plateau`: "off" empty).
`plateau.py` runs the engine-rendered toy (V = 128, Zipf; EngineOptimizer(ADAM) on PR #418's checkout; 6 seeds) at
widths past that onset, and prints `predictions.plateau` for its derivation:

| trace base (read lr = base lr · base/n) | uses per step | onset | PR #418 `plateau` | widths | drift per doubling |
|---|---|---|---|---|---|
| 512 | 64 | 498 | off: none of 1, so "none" | 512 → 1024 → 2048 | −0.266(37), −0.169(22) |
| 256 (the demo arm's base) | 8 | 58 | off: none of 1, so "none" | 128 → 256 → 512 → 1024 | −0.262(105), −0.259(66), −0.162(45) |
| 256 | 64 | 498 | off (base fan 256) | 512 → 1024 → 2048 | −0.207(35), −0.150(23) |
| 8 | 64 | 498 | off (base fan 8) | 512 → 1024 → 2048 | −0.040(10), −0.028(6) |
| 8 | 8 | 58 | off (base fan 8) | 128 → 256 → 512 → 1024 | −0.153(50), −0.043(46), −0.055(22) |

- Where the PR's rule says "none", with no exponent wrong, the optimum falls by 2-3 τ per doubling (row 1: 7 σ from
  zero and 4-5 σ beyond τ; row 2: 2.5-4 σ from zero). A "none" TOST there fails the engine for a finite-size effect.
- The size moves fivefold with the trace's base width, i.e. with the read's O(1) constants against the embedding's,
  which the engine leaves to the user. No interval can be derived from exponents alone.
- A sound "none" would need the plateau and n far above the loaded token count. Neither the answer nor the PR has that
  second condition as an input.

**"The drift test cannot separate an exponent error from finite-size effects" is right.** `separate.py` (the same toy
in numpy, base 256, 6 paired seeds) plants an error δ on the read's lr exponent, lr = base (256/n)^(1−δ):

| V | δ | drift per doubling |
|---|---|---|
| 128 (n 128 → 4096) | 0 | −0.777(20) −0.418(25) −0.171(15) −0.110(12) −0.051(6) |
| | +0.25 | −0.908(21) −0.623(26) −0.390(16) −0.345(9) −0.286(6) |
| | −0.25 | −0.649(21) −0.219(24) +0.038(14) +0.095(9) +0.156(4) |
| 2048 (n 64 → 512) | 0 | −0.087(57) −0.349(23) −0.515(30) |
| | +0.25 | −0.378(54) −0.576(21) −0.760(33) |
| | +0.5 | −0.561(44) −0.773(24) −1.041(37) |
| | −0.25 | +0.405(81) −0.082(28) −0.297(27) |

- n < V (the demo's side): the engine's own drift grows from −0.09 to −0.52 per doubling. It does not decay. Secants
  over 64 → 512: engine −0.32, δ = +0.25: −0.57, +0.5: −0.79, −0.25: +0.01. A slope test at τ passes the −0.25 error
  and fails the engine's rule.
- n = 4-8 V: the wrong exponent (δ = −0.25) reads +0.038(14), inside τ; the engine's reads −0.171(15), outside. The
  gate would pass the error and fail the rule.
- n ≥ 16 V: 0 reads −0.051(6); ±0.25 read −0.286(6) and +0.156(4). Only here does the absolute slope test an exponent.
  The answer's remedy holds from there, not from n > V.

**What the demo can test instead.**

1. **Arm differences, not absolute slopes.** A planted δ moves the slope by about −δ in both regimes. At V = 2048,
   per doubling: −0.29(8), −0.23(3), −0.25(4) for +0.25; −0.47(7), −0.42(3), −0.53(5) for +0.5; +0.49(10), +0.27(4),
   +0.22(4) for −0.25. At V = 128: ∓0.13 to ∓0.24 for ±0.25. So the registered prediction rule (an update mismatch
   δ_p moves the optimum) is testable as the SP − Engine and μP − Engine slope differences on shared widths and seeds.
   This tests the rule, not which arm's exponent is right.
2. **SP's "falls" is not conservative.** Round 1's referee called it conservative because the crossover term is
   nonnegative. The finite-size term is ≤ 0 and several τ in the toys, so the Engine arm itself may fall. Register SP
   against the Engine's slope, not against zero.
3. **The exponents themselves: the step, not the optimum.** Per read, the executed step's own-output change across
   widths at one base lr, against `finite_width.SignAction.delivered` at the measured in-batch P_eff. From update 8
   on, 24 of 29 reads have h ≤ 43 at every width (probe), so the predicted deficit is at most h/(2(n + h)) = 0.07 at
   width 256 and the derived exponent is measurable there. Block 0's token readers stay declared undetermined. Round
   1's referee did this at step one (0.93-1.00 against 0.93-0.95); it needs no lr sweep.
4. **Transfer regret in nats** where the bowl is flat (§1: three octaves at 1%; CPU shape: a 0.05-nat bowl), with the
   seed-noise null. The headline is zero-shot loss, and a flat bowl makes it pass whatever the optimum does.
5. **An absolute anchor** needs n ≥ 16 × the loaded token count: a width grid to 4096 at vocabulary ≤ 128 on the same
   architecture. In the toy it separates ±0.25 by more than 20 σ.

## 6. Engine work items for PR #418 (focus 6)

The answer's §5.2 is written against round 1's §6 (`use_kernels`, `Meeting`, R15-R18, `meeting_drift`,
`step1_interval`), none of which exists in PR #418. Mapped onto the PR:

1. **No R15 replacement.** `effective_positions.gaussian(gram, cotangent_covariance)` is T3.1. Input: the uses' input
   Gram S and cotangent covariance Γ, T × T dense. At T = 262,144 that is not computable, so it serves small traces only.
2. **The demo-batch value is `collisions(batch, seq_len, tokens, targets)`**, already in the PR. Inputs: two unigram
   tables (`DataLaw.tokens`, `DataLaw.targets`; the PR's `DataLaw` has no `cross_target_collision` or `absent_rows`).
   Acceptance on this shard: 40.36 against 39.43 ± 0.52 (windows). Keep its Stated remainder ("about 5%": measured
   4.5% between the independent and bigram laws).
3. **Optional `successors` input** (the answer's T3.3): a sparse conditional table q(y|u) on a head block of ids, tail
   by per-token collision; covariance C(K − 1/V)C + C(1 − β), kind "closure". Not required, and unigram-only is not
   refused. Acceptance: 38.55 ± 0.14 at the demo batch; the Zipf-64 pair 5.31 / 6.29 (today 5.33 / 5.64); with
   targets independent of ids it must return `collisions`' value.
4. **`predictions._undetermined` unconditional** for a sign-stepped arm whose update exponents equal the Engine's;
   `plateau` stays as a reported necessary condition. The gate's "none" mechanics tests are unaffected, and nothing
   changes for the six registered cells.
5. **Stated.** Add to `FIRST_STEP_SIGN_LAW` (or beside it): P_eff and the meeting fan do not determine the width drift
   of the loss-optimal lr (frozen-feature pair, §1). The rate sentence is sound with its condition β₁² < β₂ and
   "decoupled weight decay excluded". The shared-direction ceiling must carry "white cotangents" (§2's control), which
   fails at the demo batch.
6. **Per-read laws** (`w2` scale law, attention kinds by MC over the attention draw): "approximate", with the
   model-seed scatter (5-17%) as the band, not the batch interval. The head's T3.5 and `absent_rows` are unverified.
7. **PROTOCOL.md**: SP's test against the Engine's slope (item 2 above); the answer's sentence "at widths below the
   vocabulary's loaded token count this test does not test the engine's exponents" is right and should go in, with
   n ≥ 16 V as the toy's onset, labelled numerical.

## Limits

- Toys for foci 1 and 5 are two-parameter-group models; the Llama's optimum was not swept. "Always undetermined" rests
  on a counterexample to "none", which is enough; the sizes (−0.04 to −0.5) are toy sizes.
- The collapse at the demo shape is read from the probe's JSON, one base lr. My own runs are 8 × 128.
- Executed demo-shape counts: width 256 only, step one only, three seeds.
- T2.2's κ, T2.5, T2.8, T3.5, T4.2-T4.3, §1.6 (softmax) and §6.2 (the CPU-shape optimum) are not checked.
- One shard, 24M tokens.

## Files (`HARD_crossover_demo_2.d/`)

`README.md` lists every script by focus; `out/` holds each run's raw output; `summarize.py [probe out dir]` prints the
tables above.
