# Pre-registration: engine rules × κ_model, replication on new variants

Written and committed before any κ reading or training run of this replication. Nothing below changes afterwards;
anything decided later is labelled post hoc in `REPORT.md`. Validation only: no engine change.

The first test (`research/rules_model_kappa/REPORT.md`) passed 11/12 pairs with rules × κ_loss. Its weaknesses: the
κ definition was picked after seeing results, the negative control barely moved κ, and κ alone did as well.

## 1. Fixed setup (inherited, unchanged)

- `research/absolute_lr_adam` skeleton: Llama width 128, depth 4, head dim 32, T = 32, char TinyShakespeare, AdamW
  (0.9, 0.95), ε 1e−8, wd 0.1, batch 16, 400 steps, 2% warmup then cosine to 10%, val CE on 256 fixed windows, CPU.
- Arms: *global* (PyTorch init, one lr; kind `true`), *engine* (engine init and per-group rules at the variant's
  sizes, one base c; kind `ER`).
- Optimum: parabola vertex of the 3-seed (seeds 1, 2, 3) mean curve (`absolute_lr_adam/analyze.py`, `sweep.py`).
- Reference sweeps for `dense` and `gdn` are the first test's rows (`absolute_lr_adam/results/{true,ER}.jsonl`). The
  edited code reproduces them bit for bit (checked before this commit on true dense, ER dense and ER gdn at 2⁻⁸, seed 1).

## 2. κ_model (exact definition)

κ_B(c) = E_b [L(θ₀) − L(θ₀ + Δ_b(c))] / c, where
- θ₀: the arm's init for the variant, seed s;
- Δ_b(c): **one step** of the variant's optimizer (torch AdamW; the bias-correction-free AdamW for `dense_nobc`) from
  θ₀ on training minibatch b, per-group lr c·r_g (r_g: the arm's per-group lr factor, × the spec's `lr_unit`),
  the arm's betas, ε and weight decay, at the **peak base c** (no warmup factor);
- b: K = 8 minibatches of the **variant's training batch size**, generator 20000 + s;
- L: mean CE on the **held-out probe**: the first 64 of the 256 validation windows (`val_set`, generator 12345);
- float64 throughout (`absolute_lr_adam/kappa.py`, `--grid replication`).

**Step size.** κ is read at c = c_op, the *source's* measured optimum (vertex) in that arm, log-linearly interpolated
on the half-octave grid 2⁻¹¹ … 2⁻⁵. If a c_op falls outside the grid, the grid is extended by half octaves (no other
change). Per pair, the κ ratio is taken per seed and averaged over seeds 1–3.

## 3. Predictors (error = measured shift − predicted shift, in log₂ of each predictor's own lr parameter)

| predictor | arm | predicted shift of the optimum (variant − source) |
|---|---|---|
| one global lr | global | 0 |
| engine rules | engine | 0 (in the base c; the rules carry the exponents) |
| κ alone | global | −log₂(κ_B / κ_A), κ_B read on B as it trains (its own batch, optimizer) |
| rules × κ | engine | −log₂(κ̃_B / κ_A) |

- **κ̃_B (one-step geometry; the engine's SDE factors on top).** B's graph, init and rules at B's width and depth,
  with batch and token ratios at the source's values and the source's minibatch size. κ is a one-step statistic and
  cannot see horizon or noise averaging; those are the engine's batch / duration rules (CLAUDE.md recipe 7).
  - For every variant except `dense_b64` and `dense_s1600`, κ̃_B = κ_B.
  - For those two, B's graph, init and source-ratio rules are A's, so κ̃_B ≡ κ_A and **rules × κ ≡ rules**: on the
    batch and duration axes the test of rules × κ is the test of the engine's exponents.
  - Secondary, not in the verdict: rules × κ_naive, with κ_B read at B's own batch and full rules.
- **Feature-curvature correction (§6).** κ alone × (1 + f_A)/(1 + f_B) and rules × κ × (1 + f_A)/(1 + f_B), i.e.
  predicted shift −log₂(κ_B/κ_A) + log₂((1 + f_A)/(1 + f_B)).
  - f = (K − K_GN)/K_GN at init: K = uᵀHu is the total curvature of the probe loss along the first-step direction
    u (per unit c); K_GN = (Ju)ᵀ H_z (Ju) is its Gauss–Newton part. Both are means over the same 8 minibatches, then
    the per-seed ratio, then the mean over seeds (`kappa.py --curvature`).
  - Dense-family variants only. The double backward through the delta-rule scan is not attempted.
  - **Primary for `dense_out2` and `dense_out4`**; secondary (reported, not in the verdict) for the other dense pairs.
    `dense_out8` is reported as a retro check, **not pre-registered** (its result was seen).

## 4. Pass criterion

- Pass: |error| ≤ ½ octave on the point estimate.
- ±: root-sum-square of the per-seed-vertex SEs of both optima and of the κ ratio's SE over seeds. This is the first
  test's method, and the SE is reported, not used to pass.
- Summary per predictor: the pass count over the 9 test pairs and the rms error.
- Shuffled-prediction null: predictions permuted across the 9 test pairs, 20 000 shuffles, seed 0, as `predict.py`.

## 5. Variants (none appeared in the first test)

| # | pair (variant vs source) | change |
|---|---|---|
| 1 | `dense_d8` vs `dense_d2` | depth 2 → 8 blocks. The engine arm traces a depth axis (base 1) |
| 2 | `dense_b64` vs `dense` | batch 16 → 64 at 400 steps (tokens ×4) |
| 3 | `dense_s1600` vs `dense` | 400 → 1600 steps (tokens ×4). The warmup stays 2% |
| 4 | `dense_h8` vs `dense` | heads 4 → 8 at width 128 (head dim 32 → 16; kv heads 1 → 2) |
| 5 | `dense_gelu` vs `dense` | SwiGLU (hidden 11w/4) → GELU MLP (hidden 4w) |
| 6 | `dense_tied` vs `dense` | embedding tied to the head (one tensor; the head's init) |
| 7 | `dense_out2` vs `dense` | logits ×½ |
| 8 | `dense_out4` vs `dense` | logits ×¼ |
| 9 | `gdn_r11` vs `gdn` | hybrid attention ratio 3:1 → 1:1 (gdn, attention, gdn, attention) |
| C1 | `dense_unit4` vs `dense` | **exact negative control** (§7): every lr factor ×4, schedule ÷4 |
| C2 | `dense_nobc` vs `dense` | **approximate negative control** (§7): Adam without bias correction |

- "Logits ×2 and ×4" in the brief is read as the out8 family's divisors 2 and 4, i.e. multipliers ½ and ¼. The aim
  is to map where out8's failure starts between multipliers 1 and ⅛.
- Engine rules at the variants, from the engine before this commit; at width 128 every other factor is 1:
  - **depth**: wo and w2 have lr and init ∝ L⁻¹ and weight decay ∝ L; the other block matrices and norms have ε ∝ L⁻¹.
    d8 / d2 is ×¼ on these.
  - **batch ×4** (tokens ×4): lr ×1, ε ×½.
  - **duration ×4**: lr ×½, weight decay ×½, 1 − β₁ and 1 − β₂ ×¼.
  - **h8, gelu, tied, out2, out4, r11, unit4, nobc**: every factor 1 (fixed-width changes; base constants are the
    user's).
  - No refusals.

## 6. Theory: why output-space κ misses a logit multiplier, and the correction

- **Adam calculus.** Adam's update is invariant to the gradient's scale, so the first-step direction per unit c, u,
  is the same for z and m·z (sign(∇(m·z)) = sign(∇z) when z₀ ≈ 0; measured directly anyway). Every internal feature
  therefore moves by the same amount per unit c whatever m is; only the logits see m.
- **Second-order expansion.** Along u, z(c) = z₀ + c·a + ½c²·b + …, with a = Ju and b = uᵀ∇²z u.
  - b is the logit change from feature learning: products of two parameter moves, which a linear (output-space)
    picture lacks.
  - With g = ∇_zℓ and H_z = ∇²_zℓ: L(c) = L₀ − c·κ + ½c²·K, where κ = −g·a, K = K_GN + K_F, K_GN = aᵀH_z a and
    K_F = g·b.
- **What a multiplier m does.** a → m·a and b → m·b, so κ ∝ m, K_GN ∝ m², K_F ∝ m.
  - Any output-space statistic (κ_loss, logit rms, K_GN) moves by exactly m. This is Theorem S's "common Jacobian
    factor", predicting log₂(1/m).
  - The feature curvature moves only by m, so (Q)'s linear response is wrong at order c².
- **Correction.** Keep Theorem S in the Gauss–Newton geometry: κ²/K_GN is the fixed data statistic, i.e. ρ* in
  output space. Count the feature curvature as extra stiffness.
  - This gives c* ∝ (1/κ)·1/(1 + f), with f = K_F/K_GN.
  - For a pure multiplier: shift = log₂((1 + f₁)/(m + f₁)), with f₁ the reference's f. This lies strictly between 0
    and log₂(1/m) when f₁ > 0, which is the bound the first test saw.
  - It reduces to the first test's predictor whenever f is unchanged.
- **The second statistic is f**, the feature-to-Gauss–Newton ratio of the first-step curvature. It is read at init
  on the variant itself, not through the scaling form.
- **Stated assumption (not derived):** the optimum's dependence on the step is captured at second order along u, and
  κ²/K_GN is the invariant. If f ≤ −1 the correction is undetermined and reported as such.

## 7. Negative controls

**Why an exact abc reparameterisation cannot serve.**
- Claim: if a transformation of (model, optimizer) leaves the function trajectory unchanged for every base c (an
  exact symmetry: abc with the matching lr, ε and wd, permutations, sign flips), it leaves κ unchanged.
- Proof: κ is a functional of the one-step function map at base c, which the symmetry preserves.
- So the brief's example cannot move κ. An exact control must use something κ reads differently from training, and
  the one such thing is the schedule: κ reads the peak base with no schedule.

**C1 `dense_unit4` (exact).**
- Every lr factor is ×4 (`lr_unit`), and the schedule is ÷4. Power-of-two scalings are exact in floating point, so
  every per-step lr, and hence every training run, is bit-identical to `dense`.
- **True shift = 0 by construction, in both arms.**
- κ_unit4(c) = 4·κ_dense(4c), so the predicted shift is ≈ −2 (exactly −2 − log₂(κ_dense(4c_op)/κ_dense(c_op))).
- **Pre-registered: κ alone and rules × κ fail C1 with error ≈ +2.** The sweeps are run and must reproduce `dense`'s
  values exactly.

**C2 `dense_nobc` (approximate).**
- Without bias correction the first step is (1 − β₁)/√(1 − β₂) ≈ 0.447 of the corrected one, so κ moves by
  ≈ −1.16 octaves and the predicted shift is ≈ +1.16.
- In training the factor (1 − β₁ᵗ)/√(1 − β₂ᵗ) is 0.45 to 1 over the 8 warmup steps, within [0.86, 1.10] for
  t ≥ 5, and → 1 by t ≈ 100 of 400. Its effect on the optimum is argued to be ≤ ¼ octave, not proven.
- **Pre-registered: κ alone and rules × κ fail C2 with error ≈ −1** (truth ≈ 0 ± ¼).

## 8. Pre-registered hypotheses (verdicts in REPORT.md)

- **H1 (replication).** Uncorrected rules × κ passes ≥ 7 of the 9 test pairs.
- **H2 (the exponents add value).**
  - On pairs 1–3, rules × κ passes ≥ 2 and κ alone passes ≤ 1.
  - Expected:
    - κ alone predicts 0 for duration (its first step is identical);
    - for batch it predicts a lower lr, since its sign step aligns better at batch 64;
    - the engine predicts 0 in c for batch and −1 octave of lr for duration.
- **H3 (controls fire).** C1: κ alone and rules × κ fail, error +2 ± 0.25. C2: both fail, error ≈ −1.
- **H4 (logit multiplier).**
  - Uncorrected: out2 passes and out4 fails, by undershooting the truth (error < 0, as out8).
  - Corrected: passes both, with truth between 0 and log₂(1/m) in both arms.
- **H5 (null).** rules × κ's pass rate exceeds the shuffled-prediction rate, p < 0.05.

**Numerical predictions.**
- Every predicted shift comes from init readings only (κ on both arms × 3 seeds, f for the dense family).
  `research/model_kappa_replication/predict.py` computes them, and they are committed in `PREDICTIONS.md`
  **before the first training sweep** of this replication.
- For pair 1 the source optimum (d2) is unknown until its sweep. `PREDICTIONS.md` therefore gives d8's predicted
  shift at every grid point, to be read at d2's measured vertex, as the first test read its sources.

## 9. Budget and drop order

- Estimate: about 6.5 CPU-hours (sweeps about 5.1, κ and curvature about 1.2), within the 10 CPU-hour cap.
- If it does not fit, variants are dropped in this order: C2 `dense_nobc`, 5 `dense_gelu`, 6 `dense_tied`,
  4 `dense_h8`, 9 `gdn_r11`, 7 `dense_out2`.
- Pairs 1–3, 8 and C1 are never dropped.
