# Theory fuzzer: where the engine's rules disagree with the executed network (task 69)

The fuzzer lives in `experiments/fuzz/`:
- `graphs`: random recipes over every primitive kind;
- `shrink`: ddmin;
- `gate`: the calibrated slope gate;
- `mutants`: planted rule errors;
- `tp_check`: the TP-limit adapter;
- `optim`: the optimizer-chain fuzzer;
- `run`: the sweep driver.

It validates and is never an input: nothing here feeds an engine constant or exponent. Bugs are listed, not fixed.
Raw outputs are gitignored under `results/fuzz/{arch,gate,optim,graphs}`. The one exception is the sweep summary
`results/fuzz/arch/summary_v1_shrinks.txt`, committed with this report: every mismatch group, its first-pass
shrink (4-field keys) and its minimal recipe. Reproduce with:
- `python -m experiments.fuzz.run run --seeds 0:40 --optimizers sgd,adam,muon,lion --out results/fuzz/arch`, then
  `summarize`;
- `python -m experiments.fuzz.optim ...`;
- `python -m experiments.fuzz.mutants`.

## What ran

**Architecture sweep:** 40 recipe seeds × SGD/Adam/Muon/Lion, along width (33 runs per optimizer), depth (24) and seq (8).
- All 42 primitive kinds (`KINDS`) were covered. The TP limit lacks only `score_bias`.
- 33 of 40 recipes derive under all four optimizers. The 7 others are refused loudly (B1).
- Verdicts:

  | | agree | mismatch | unresolved | unobservable |
  |---|---|---|---|---|
  | calibrated axes | 3521 | 288 | 30959 | 908 |
  | seq (not calibrated) | 593 | 67 | 2836 | 64 |

- 123 mismatch groups. Every multi-seed group, and every single-seed group of the quantities below, was triaged by
  hand on its minimal recipe. The remaining single-seed groups are **unclassified**; they are listed in the committed
  summary file.

**TP limit (width):** 27 recipe × optimizer runs ran, 39 were rejected or skipped by the cost cap, and 42 were not
applicable. Lion has no limit rule, and score_bias has none either.

**Optimizer sweep:**
- Random chains from `executed_transforms()` and their nested and composed classes (coverage asserted by set equality).
- About 25% of constructions are refused loudly.
- The shipped `EngineOptimizer` runs on frozen quadratics across B and K.

## Calibration (item 4)

**Architecture gate** (`gate.CALIBRATED`, band 0.15, α = 0.05 per run, Bonferroni over the run's quantities):
- **Statistic:** a per-seed X that Richardson-extrapolates the last two ratio pairs, assuming 1/size finite-size decay.
  Under size^-1/2 decay it keeps 2/3 of the last pair's deviation (`gate.residual`).
- **Band selection:** the empirical 95% quantile of run excess on the calibration half of the primitives' conformance
  cases (stratified split, documented `expected` deviations removed, no run dropped).
  - The null is "conformance cases that pass the repo's tests", not random graphs.
- **Scope:** the rates in this list are measured on conformance cases. The random-graph false-positive rate is not
  measured: the sweep's mismatches mix real findings with artefacts (V1, V2, V7).
- **Calibration half:** 1/25 runs fire, CP [0.001, 0.204]. The one run is grouped/HyperP, finding A1.
- **Held-out half, fresh seeds 12–23:** 0/22 runs fire, CP [0, 0.154]; 0/10 kinds, CP [0, 0.308].
- **Resolved fraction:** 0.34 on the held-out conformance runs (agree or mismatch). In the sweep it is 0.11, at
  smaller base sizes. At 24 seeds it would be about 0.58 (2× the cost).
- **Power** (recovered = a fire at the mutant's footprint):

  | Planted offset | Recovered / observable | CI |
  |---|---|---|
  | ±1/2 | 158/171 | [0.874, 0.959] |
  | ±1/4 | 105/171 | [0.537, 0.687] |

  - At ±1/2 a further 21 mutants are refused by the engine and 6 are absorbed exactly.
  - Detection limit about 1/4. Most misses are attention backward/delta mutants, whose quantities are unresolved.
- **Seq axis:** not calibrated. Its fires are flagged as such.

**Optimizer gate** (`optim`):
- **Band:** 0.060 at K0 = 32 and 0.0098 at K0 = 128. It is the largest exact (closed-form heavy-ball) residual on the
  calibration quadratics, finite-size plus grid bias.
- **SD inflation:** 1.55, selected on calibration data.
- **Held-out:** FPR 0/96 comparisons, CP [0, 0.038]; CI coverage 191/192.
- **Power** (planted offsets 0.05 / 0.1 / 0.2 / 0.5):

  | Optimizer | 0.05 | 0.1 | 0.2 | 0.5 |
  |---|---|---|---|---|
  | SGD | 4/8 | 6–7/8 | 8/8 | 8/8 |
  | Adam | 0/8 | 3/8 | 8/8 | 8/8 |

- **Sweeps:** Holm at 0.05.

## Findings, ranked by real-world use affected

Class: **bug** = engine bug (follow-up PR); **pre** = missing precondition (the rule should refuse or state);
**gap** = theory gap (math question below); **art** = fuzzer, validator or data artefact.

### Engine coefficients and derivations

| # | Class | Finding | Minimal case | Root cause | Affects |
|---|---|---|---|---|---|
| A1 | pre | HyperP's hidden per-step changes grow like width^+0.5 (W_o pair slopes +0.23 → +0.51; Adam / Muon on the same graph ±0.06). The grouped conformance case passes only at its 0.25 tolerance. | `conformance_cases()['grouped']` under HYPERP, ratios (4, 8, 16) | A normalised sphere step of a flat transform has spectral norm ∝ R/√r. `Orthogonal(rank="full")` does not state `FULL_RANK_GRADIENT` (calculus.py:1343), and `Manifold.lr` (calculus.py:2280) reads the full rank. Here the rank is capped by vocab 64. `rank="one"/"auto"` conforms (+0.03). | HyperP / MOONLIGHT / DEEPSEEK_V41 on byte- or char-level vocabularies, few-class heads, small-batch fine-tunes |
| A2 | bug | Learned position table: parameter gradient ∝ seq^-1 (measured −1.02 under every optimizer), engine seq^0. | `input(pos, position_index)` → `linear(zero_init)` → add to the embedding → stream → tied unembed | A row read once per sequence gets one position's gradient under the mean loss. The rules read one use's gradient (rules.py:456-467, linear.py:92). The row-share law feeds only the coherence sum (linear.py:508-517). | GPT-2-style learned absolute positions along seq: the SGD lr is missing a factor of seq, Adam ε is off by T, and Muon's per-column change falls like T^-1/2 beyond ctx > d |
| A3 | bug | The slow / hybrid memory lr is returned for a `TrainingScale` with no iso-horizon family. With fixed mean force A the exact optimum is η* ∝ AΔ/(KA² + σ²/B): K^0 along K, B^1 at K = 1. The engine gives K^-1/2 and B^1/2 (SGD) or B^0 (Adam). | `schedule(Identity(), TrainingScale(Mono(), ...))`; optim case "p11 one step" | Only the fixed-memory branch checks `_has_joint_scaling` (sde.py:593, 617); the slow branch (sde.py:621-630) does not. `ISO_HORIZON` does not state that it needs a family. | Any user `TrainingScale` other than `weak_force` (silent) |
| A4 | bug | 0 positivity classifications (B1) refuse real models. | `linear(width)` → hardswish → norm → linear → loss | `positivity.ATTAINS` / recurrence `ATTAINS_ENTRIES` are keyed by positional role strings and are incomplete. The guard test (test_claims_positivity.py:547) covers only its fixture. | See B1 |
| A5 | pre | The lr exponent depends on the displacement scale Δ, which `TrainingScale` has no field for. On the "offset" quadratic (Δ ∝ D^-1/2) the exact answer is −2.0 along K, the engine's −3/2; same `TrainingScale` as the "force" quadratic, where the engine is right. | optim `exact_residuals` offset quadratic | sde.py:628 assumes Δ = Θ(1), unstated in `ISO_HORIZON` / `weak_force` | Every batch / duration rule; Δ is unknown for real losses |
| A6 | bug | A scalar gain feeding a norm has an identically zero gradient, but the engine assigns it an lr and weight decay. Decay then shrinks g geometrically until the norm's ε takes over. | `norm(gain(x, dims=()))` | The norm declares scale invariance (norm.py:153-155), but nothing applies it to a gain with no dims. | Any scalar gain before a norm (some adaLN / layer-scale variants) |
| A7 | pre | Experts axis at a fixed number of tokens per step: `delta gate` / `W_gate` / `W_up` decay (X −0.23). Members start getting no positions: empty fraction 20% at N = 32, P = 32, k = 2. | `conformance_cases()['route']`, Adam, experts | `BALANCED_EXPOSURE` (route.py) conditions on a member being selected. P·k/N ≳ 1 is not stated. | Fixed-batch experts-axis tests only; real MoE steps are not affected |
| A8 | pre | `Clipped(Identity())` keeps SGD's exponents where the clip binds: residual −0.75 along B, persistent. | optim `fuzz` chain `sgd_clipped` | `UPDATE_CLIPPING` (update_norms.py:191) admits it is exact only unbound. There is no base RMS / d input to tell when the clip binds. | Clips on non-normalised inners |
| A9 | pre | The `mean_noise_ratio` reading is undocumented: it is compared with σD^-1/2 at axis = 1 in absolute units. A base-relative reading gives −3/2 where the engine gives −2. Near the crossover neither holds (−1.86). The log relaxation factor is stated only under `regime_change`. | optim "input reading" case | sde.py:237-257 | Users of a custom `TrainingScale` |
| A10 | gap | Fixed-memory Lion and Muon are Undetermined in the engine, but measure the clean (B/D)^1/2 that fixed-β Adam derives. Lion: B^+0.48, K^-0.57. Muon (μ = 0.5): B^+0.51, K^-0.56. | optim named cases | No stationary response for sign / polar after a fixed filter (calculus.py:938-972, sde.py:612-615) | Batch / duration transfer for default (fixed-memory) Muon and for Lion. **Q1.** |
| A11 | gap | AttnRes: with a zero-init query the read's change grows with depth: `ln` +0.8…+1.3, W +0.77…+1.24 (48 seeds, all four 12-seed blocks agree). Matches the open AttnRes deviation (findings 2026-10-11). | depth_stack + zero-init depth_read + concat (seed 9) | The read starts as a mean of uncorrelated sources, scale L^-1/2. The engine reads its trained scale as Θ(1). | Attention-residual / depth-read stacks. **Q2.** |
| A12 | bug | Dead branch ending in a norm: KeyError in `solve._unattained_divisors`. | an unread `norm(linear(x))` next to `loss(linear(x))` | `ctx.divided` is collected over dead ops, and solve.py:558 reads `d.params[owner]` | Unused heads with a norm (MTP, pooler, projection + l2) on the library path |

B1. Refusal families:
- **`act_bounded_forward`:** hardswish, relu6.
- **`passthrough`:** hardsigmoid, which has no attainment key for `act_hardsigmoid_forward`.
- **`delta_rule_unroll`:**
  - β absent: roles are positional and shift;
  - q is k (aliasing);
  - a linear-output decay.
- **shortconv `zero_init`:** a `grown+x0` row is missing.

All trigger only with a divisor (norm) downstream. One root cause (A4). This blocks MobileNetV2/V3, EfficientNet-lite,
hardsigmoid SE gates, DeltaNet with β = 1 plus an output norm, shared-QK linear attention, and zero-init shortconv. The
hardswish / relu6 lower bound is a small missing claim.

### Validation and diagnostics (no shipped coefficient changes)

| # | Class | Finding | Root cause |
|---|---|---|---|
| V1 | art (validator bug) | The depth-axis `delta` group, about 160 rows (engine 0, measured ≈ −0.6 under α = 1 / nGPT), is dropout noise. It disappears with shared masks. | `validate.measure` draws fresh dropout masks for the after-step forward (validate.py:326-334). `dropout` has no conformance case, so nothing caught it. |
| V2 | art (validator convention) | keymask → softmax along seq: forward −0.51 vs engine 0. Over the visible keys it is −0.02. | `validate._rms` averages over masked exact zeros (validate.py:319). |
| V3 | bug (TP calculator) | TP `feature_reduce` gives 0 for the mean (engine −½, measured −0.41…−0.51) and −1 for the sum (measured −0.48). | feature_reduce.py:193-194 maps through the sample coordinates without the count factor or the zero-mean fluctuation. |
| V4 | bug (onset) | On a 1-layer transformer, TP is smaller at step 1 only for `delta scores0/probs0` (n^-1/2 vs onset's r^0); it agrees from step 2. | onset.py:393 reads the propagated Δq as aligned with k; it is the n^-3/2-update step. |
| V5 | art (comparison) | 188 Muon `update` rows: TP is smaller by r^-1/2. | The fixed-batch limit has low-rank updates, but `tp_check` derives Muon at rank "full". `tp/compare.py:224` does not check that the rank assumptions match. |
| V6 | bug (minor) | `check_forward_homogeneity` raises a bare RuntimeError. Some mutated derivations take more than 15 min (`desiderata.split` recursion) with no timeout. A `linalg.eigh` crash appears in Kronecker hybrid at diverging lr. | — |
| V7 | art (gate) | Readout `delta` at step 3 along width (documented "head approaches its limit from below"), and one noisy non-monotone attend group (seed 7). | The bias is not 1/size. The fuzzer flags it; the test lists already document it. |
| V8 | pre (data law) | Attention output along seq (seed 39): `value_independence` is violated by 16 one-hot tokens over 64 positions. | Already stated in `Assumptions`; the fuzzer's data violates it. |

### Pro-answer claims (`origin/pro-answers`; unverified until formalised; not yet recorded in `tests/references.py`)

| Claim | Engine | Measured | Verdict |
|---|---|---|---|
| p9: sign after a slow EMA needs lr ∝ K^-1 | −1 | −1.002 [−1.081, −0.923] | engine and claim agree. With unequal betas (0.9, 0.99) the residual is still −0.13 at K0 = 1024. |
| p11 Thm 5.1: one step, η* ∝ B^((d+1)/2), d the gradient homogeneity | ½ (SGD), 0 (Adam), Undetermined (Lion, Muon) | 1.008, 0.507, 0.507, 0.518 | the claim holds; the engine is wrong at fixed A (A3) |
| fixed-β classes | Adam (B/D)^½ | 0.50 / −0.53 | consistent. Lion and Muon measure the same power, but the engine has no rule (A10). |

## Math questions (theory gaps)

**Q1: fixed-filter sign and polar steps.**
- Let x_{k+1} = x_k − η T(c_k), where:
  - c_k = Σ_j w_j g_{k−j} is a fixed geometric filter, independent of B and D;
  - g_k = H(x_k − x*) + ξ_k/√B, with ξ_k iid N(0, σ²I);
  - T is odd and 0-homogeneous: entrywise sign, or polar(·) = UVᵀ on n×m matrices.
- Weak-force family indexed by D = BK: σ fixed, H = H₀D^-1/2, x₀ − x* fixed.
- Prove (i)–(iii):
  - (i) With η = c√(B/D) and K → ∞, t ↦ x_{⌊tK⌋} converges to an SDE. Its drift is −cJA/σ_c, where J is T's Gaussian
    linear susceptibility at the filter's stationary covariance. Its diffusion is c²Γ/K, where Γ = Σ_ℓ Cov(T(c₀), T(c_ℓ));
    for sign, (2/π) arcsin ρ_ℓ.
  - (ii) Hence η* ∝ (B/D)^½, with explicit bounds in A√B/σ and 1/K.
  - (iii) For polar on Gaussian matrices, J and Γ are finite and nonzero; check the integrability of the 1/(σ_i + σ_j)
    factors.
- Or give a counterexample: a heavy-tailed filter, or min(n, m) = 1.
- Measured: Lion B^+0.48±0.08, K^−0.57±0.10; Muon (μ = 0.5) B^+0.51±0.12, K^−0.56±0.10. Engine: Undetermined.

**Q2: depth read with a zero-init query.**
- Setting:
  - Sources v₀ = e and v_s = W2_s φ(W1_s u_s), s = 1…L.
  - Block l reads h_l = Σ_{s≤l} α_{l,s} v_s, with α = softmax_s(q_l · RMSNorm(v_s)) and q_l = 0 at init (α = 1/(l+1)).
  - u_l = RMSNorm(h_l). Train with Adam, block lr η·L^a.
- Measured (n = 8, L = 2…32, 24 seeds, step 1, a = 0): RMS h ~ L^-0.45, Δu ~ L^+0.8…1.0, Δv ~ L^+0.6. SGD is
  steeper (+1.3).
- Engine: every delta 0. It reads h's trained scale as Θ(1).
- Asked:
  - (i) the step-O(1) exponent of E‖Δu_l‖² in L per optimizer at a = 0;
  - (ii) whether the sources' trained parts correlate enough for h to reach Θ(1), or h keeps its (l+1)^-1/2 scale,
    which would make a = −½ the right block lr for sign-like steps;
  - (iii) the resulting maximal lr / ε exponents for the blocks and q.

Already closed-form (follow-ups, not questions):
- A2: per-row gradient (1/(BT)) Σ_b g_{b,t}. The Muon column RMS of polar(G) is √(min(d, BT, T)/T) · d^-1/2.
- A3 / A5: the SGD closed form above.
- A1: the spectral norm of a rank-r normalised step.

## Follow-up PRs (not here)

1. **A4 / B1 attainment coverage.** Coverage over the builders' configuration space; slot-named roles; alias
   canonicalisation; the missing rows; a hardswish / relu6 lower-bound claim.
2. **A2.** Row-share law in the parameter-gradient scale.
3. **A3 + A5 + A9 (sde).** Refuse a `TrainingScale` with no iso-horizon family on every memory class; a displacement
   exponent (or state Δ = Θ(1)); document `mean_noise_ratio`.
4. **A1.** State `FULL_RANK_GRADIENT` (or refuse) for normalised manifold steps of flat transforms; use a declared rank
   in HyperP-family presets.
5. **A6.** Apply scale invariance to dimensionless gains before a norm (zero gradient, so no lr / wd).
6. **A12.** Restrict divisors to the loss's ancestors.
7. **V1, V2 (validate).** Shared dropout masks across the step; RMS over visible keys; add a dropout conformance case.
8. **V3, V4, V5 (tp / onset).** The feature_reduce limit; onset's grown vs propagated change; rank-assumption check
   in compare.
9. **A7, A8.** State P·k/N ≳ 1 on the experts axis; take a base RMS / d input and refuse where the clip binds.

## Limits of this run

- **Power.** At fuzz sizes (widths 8–128, batch 2, 12 seeds) 87% of architecture verdicts are unresolved. Only
  deviations of about 1/4 or more surface, and attention backward rules are barely tested.
- **Calibration scope.** The calibration null is the conformance cases, not random graphs. Seq is uncalibrated.
- **Shrinks.** Mismatch shrinks used a 20-call budget and most ended "exhausted". Their minimal cases were finished by
  hand in triage.
- **TP coverage.** TP covers width only, and is too expensive for attention-heavy recipes beyond 1–3 steps.
