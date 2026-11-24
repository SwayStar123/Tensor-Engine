# S3 hand-back: a width-transfer test that can fail informatively

Work dir: `<scratch>/work3/S3`
Files: `DETAILS.md` (full write-up), `sim.py` / `sim.out` / `sim.jsonl` (4000 replications per cell, seed 20261124, 85 s), `calibrate.py` / `calibrate.out`.
No repo edits, no git, no pytest. One read-only call of `plan.cost_table` for costs.

## 1. The registered gate, exactly
- Statistic (`experiments/verdicts.py::optimum_drift`): θ = Σ a_k m*_k, a = (−.3, −.1, .1, .3), m*_k the argmin of the local cubic interpolant through expected losses on seed 1's finite block.
- Bounds: `argmin_reach` then `joint_reach`, level shares 0.006 / 0.024 / 0.015 / 0.005.
- Decision: Engine passes iff both bounds lie inside ±τ, τ = h/(2D) = 1/12. Looks 8/16/24/40 at 1/3/6/10 twentieths.
- Registered noise law: r = σ/(κh²) = 0.3.
- Cost [numerical]: a run is 0.0152 / 0.0354 / 0.0651 / 0.165 GPU-h at 256 / 512 / 1024 / 2048. Dense Engine at 40 seeds is 1,254 runs, 83.5 GPU-h. The whole plan is 558 GPU-h.

## 2. Model M and what each statistic reads
L_n(ℓ) = L* + ½(ℓ − ℓ*_n)ᵀH(ℓ − ℓ*_n), ℓ = per-class log2 lr, ℓ*_n = ℓ*_256 − δx − φ(n). δ is the exponent error, φ the finite-size shift, κ = 1ᵀH1, w = H1/κ.

- **T1 [proved]** Base drift θ = −w·δ − w·φ′. The gate reads one linear functional. Check: 200 random (H, δ), error 3e-16.
- **T2 [proved, counterexample]** H = [[1,−2],[−2,5]] gives w = (−½, 3/2). δ = (¼, 0) drifts +0.125 (wrong sign); δ = (0, ¼) drifts −0.375. So PROTOCOL's rule "slope within [−max δ_p, −min δ_p]" is false. True replacement: it holds iff H1 ≥ 0 componentwise.
- **T3 [proved]** Any δ with 1ᵀHδ = 0 has zero drift and zero base-lr regret, yet costs x²δᵀHδ/2. Example: δ = (¾, ¼) on that H costs 0.5625 at x = 3, which is 9Δ.
- **T4/T5 [proved]** The class gradient at the transferred point, g_c = ∂L/∂c_c, has width slope (Hδ)_c. The conditional class optimum −g_c/κ_c drifts by −δ_c − Σ_{g≠c} H_cg δ_g/H_cc: full size, not diluted by w_c. θ = −Σ_c slope(g_c)/κ, so class slopes can cancel in the gate. Checks: 6e-16, 5e-15.
- **T6 [proved]** A planted arm (exponent ±d on class S) at the zero-shot point is the scan with step a = d·x: D⁺ + D⁻ = (dx)²κ_S, D⁺ − D⁻ = 2dx·g_S. It equals the Engine arm at 256. Check: 1e-14.
- **T7 [proved]** Regret ≤ κh²/8 at width k iff |m*_k − m*_0| ≤ h/2, which is τ at the last width. Per class, own-lr regret ≤ κ_c h²/8 iff |δ_c| ≤ τ. So τ is also the margin in exponent units.
- **T8 [proved]** Under exact transfer every functional of L_n(m, c) is width-free, including finite differences at any step. The quadratic model is needed only to read a trend as an exponent.
- **T9 [proved]** (δ, φ) and (0, φ + δx) give identical data at 256–2048 on one corpus. Separation needs a second axis. Token-resolution finite size depends on V/n; an exponent error does not.

## 3. Noise model (assumption; replace with the proxy seeds)
- CPU shape [numerical]: κ = 0.18 / 0.13 nats/oct² at widths 64 / 256; σ = 0.010–0.018 nats; r = 0.21–0.57.
- Scaling [heuristic]: data-order sd scales by 1/32 (tokens ×256, steps ×4, independent) to 1/2 (Adam noise-dominated, only steps average). Validation noise is negligible. Init noise is unknown and carried as optimum jitter ν.
- Bracket: r from 0.003 to 0.28. Tables use 0.03, 0.1, 0.3 (the registered law, top of the bracket) and 0.6 as stress.
- Replacement: σ̂ from the residual of the 9×3 proxy table (14 df), κ̂ from its seed-mean quadratic.
- The demo-shape probe has no lr sweep, so it checks none of this.

## 4. Loaded token count [numerical, declared unigram]
V_step = #{v: B·S·p_v ≥ 1} = 20,519. Option (a) at full vocabulary needs n ≥ 32,768: not runnable. A top-K map leaves "other" mass 0.72 at K = 16 and 0.55 at K = 128.

## 5. Options, with power (simulation [closed form])
The idealised gate is a seed-mean quadratic fit plus TOST. It bounds the shipped gate's power from above.

**Current gate**, n = 40, P(pass) by true drift θ:

| r, block | θ = 0 | 0.04 | 0.0625 | τ | 0.10 |
|---|---|---|---|---|---|
| 0.1, 3-pt | 1.000 | 1.000 | 0.987 [0.993] | 0.062 [0.046] | 0.000 |
| 0.3, 3-pt | 0.999 | 0.929 [0.963] | 0.530 [0.553] | 0.051 [0.046] | 0.002 |
| 0.3, 7-pt | 1.000 | 1.000 | 1.000 | 0.053 [0.046] | 0.000 |

- A ¼ exponent error on classes of total weight below ⅓ passes with probability 0.53–1.0.
- Rules right with finite-size drift 0.10 fails with probability 1.
- The plain normal form failed on the 3-point fit (0.863 against 0.530); the refined form with curvature noise and grid offset is the one in brackets.

**(a) decay fit.** [proved] Fitting θx + A·2^−x on four widths inflates se(θ) 3.5× (12× the seeds); 2.4× on six widths. The halving law is toy-only: about −0.9·V/n per doubling, so K = 128 would still read −0.45, −0.22, −0.11 on the demo's doublings. K needs to be about 16.

**(b) class lr scan.** Per seed and width: class lr × 2^±a at the transferred base lr, plus the centre run.
- g = (L⁺ − L⁻)/2a, k = (L⁺ + L⁻ − 2L⁰)/a², b = OLS width slope of g, δ̂_c = mean(b)/mean(k̄).
- Trend test: t on b. Equivalence |δ_c| < τ by Fieller: one-sided t on b ∓ τk̄ (linear per seed, so exact).
- se(δ̂_c) = 0.079·r/(a·w_c·√n) [proved in M].
- Trend power at δ = ¼, a = 1, r = 0.3: n 8, w 0.1: 0.734 [0.725]; n 16, w 0.1: 0.973 [0.976]. Size 0.045–0.054. Equivalence size at δ = τ: 0.035–0.052.
- Least class weight for trend power 0.8 at δ = ¼ / equivalence power 0.9 at δ = 0:

| r | n = 8 | n = 16 |
|---|---|---|
| 0.03 | 0.011 / 0.038 | 0.007 / 0.025 |
| 0.1 | 0.037 / 0.125 | 0.024 / 0.086 |
| 0.3 | 0.111 / 0.379 | 0.072 / 0.255 |
| 0.6 | 0.222 / 0.758 | 0.144 / 0.509 |

- Cost: 0.56 GPU-h per class-seed. Three classes: 192 runs, 13.5 GPU-h at 8 seeds; 384 runs, 26.9 GPU-h at 16. New runs; `plan.arm_d_config`'s `group_lr` exists at the proxy only.

**(c) planted ±¼, drift version.** It measures w_S, the gate's sensitivity, not the engine's exponent.
- P(both arms separated): r 0.3, 3-pt, n 40: 0.23 / 0.82 / 0.98 at w = 0.1 / 0.2 / 0.3. r 0.3, n 8: 0.01 / 0.06 / 0.21. r 0.1, n 8: 0.42 / 0.93 / 1.00.
- Cost: 3.72 GPU-h per seed (149 GPU-h at 40 seeds).
- Per unit z², (b) is 2.2× (7-pt) to 52× (3-pt) cheaper and reads δ directly. Use (c) only in its scan form (T6).

**(d) regret.** With the protocol's Δ it is the gate reparametrised (T7); power matches to 0.01–0.07.
- [proved] Grid-min and cross-fit estimators read exactly 0 for offsets below h/2. Simulation: 0.02Δ against a true 0.25Δ; cross-fit −0.23 ± 0.85.
- Parabola estimator b²/4a is biased up by 4r²Δ/(28n) [0.0016Δ; sim 0.0016]; subtracting se(b)²/4a removes it.
- Keep it as a reported number in nats, not as a new test.

**(e)**
- Difference against μP tests no exponent: μP's update exponents equal the Engine's on dense.
- Against SP, finite-size terms do not cancel [heuristic; round 2 §1.5 sign flip].
- Useful: the same scan on a top-K corpus, as the vocabulary contrast T9 calls for.

## 6. Recommended registration
- **P1 (keep, relabel).** Gate 2.1 unchanged. Registered meaning: "the transferred base lr stays within grid tolerance over three doublings; not a test of exponents". Add regret in nats (corrected parabola) for Engine and SP.
- **P2 (new, the exponent test).** Class scan on the dense Engine arm.
  - Classes from `roles.role_writes`, pooled to three: token-id readers and gains, hidden matrices, logit writer.
  - Step 1 octave; ½ if a +1 pilot run diverges.
  - Seeds COMPARED[:8], then [:16], at shares ¼ and ¾.
  - Per class: Fieller equivalence at τ (0.05 a side × share) and a two-sided trend test at 0.05/3 × share.
- **P3 (new, separation).** P2 on a top-16 corpus, 8 seeds: 251 runs, about 16 GPU-h. Read δ̂_c^K and δ̂_c^V − δ̂_c^K.
- **P4.** Split a class by role only where its trend is shown (gatekeeping).
- New cost: 30–43 GPU-h, 5–8% of plan. Pseudocode for `verdicts.class_scan` and the `plan` phase is in `DETAILS.md` §5.

Power with looks:
- P2 equivalence at δ = 0: 1.00 / 0.96 / 0.18 at w = 0.2 / 0.1 / 0.05 (r 0.1); 1.00 / 0.56 / 0.02 at w = 0.5 / 0.2 / 0.1 (r 0.3).
- P2 trend at δ = ¼, 16 seeds: 1.00 for w ≥ 0.05 (r 0.1); 1.00 / 0.97 / 0.46 at w = 0.2 / 0.1 / 0.05 (r 0.3).
- P1, 3-pt, r 0.3: 1.00 / 0.98 / 0.49 / 0.035 at θ = 0 / 0.04 / 0.0625 / τ; mean seeds 15 / 23 / 35 / 40.

Interpretation:

| P1 | P2 | P3 | reading |
|---|---|---|---|
| pass | all within τ | – | lr exponents right to ±τ per class in this range, finite size included |
| pass | trend in c | same δ̂ | gate passed by dilution or cancellation; exponent error or non-token finite size in c |
| pass or fail | trend in c | shrinks | token-resolution finite size; exponent not contradicted |
| fail | all within τ | – | cross-curvature, or an init / multiplier / ε / wd rule; lr exponents not implicated |
| fail | trend in c | same δ̂ | exponent error or non-token finite size in c, size δ̂_c |
| any | flat κ_c | – | undetermined for c; an lr error there is cheap (T7) |

Simulated cases (n 16, r 0.1):
- Hidden +¼ at w 0.2: gate passes 0.986; scan reads +0.250 and shows the trend with probability 1.
- Emb −¼ with hidden +⅛: gate passes 1.000; scan reads −0.250 and +0.125.
- Rules right with a finite-size shift on one class: gate fails with probability 1; scan localises it but reads it as an exponent (T9).

## 7. Not separable at this budget
1. An exponent error from a vocabulary-independent finite-size effect that does not decay inside 256–2048. Examples: head count 4 → 32, the mean collapse.
2. Whether a trend that vanishes at K = 16 also vanishes at V = 50,304 for n ≫ 20,519.
3. Errors along H's null directions and on flat classes.
4. Init, multiplier, ε and weight-decay exponents: the scan moves lr only.
5. Errors below τ, and classes under the weight floor: w < 0.09 at r 0.1, w < 0.26 at r 0.3 (16 seeds).
6. The exponent reading of a trend at a = 1 octave outside the quadratic neighbourhood. The null (T8) is unaffected.

## 8. Open, minimal premises, flags
- Decides the power: r at the demo shape (phase P gives it) and the class curvatures κ_c (the first scan look gives them).
- Decides whether P3 transfers: the rendered rules must not read V. Not checked; render at K.
- H width-free is assumed. The scan measures κ_c per width, so its trend can be tested.
- `verdicts.py` is at `experiments/verdicts.py`, not under `demos/`.
- Round 2's n_res values are not reproduced by my literal reading of its formula; not used.
- The shipped gate itself was not simulated; its registered power table is taken as given.