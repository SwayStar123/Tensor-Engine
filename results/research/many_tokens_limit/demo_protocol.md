# 2(c): fixed Q or fixed Q/n in the width-transfer demos (worker DP)

Read-only; every number below is hand-computed (arithmetic shown) from repo files; no code was run. Notation: Q = B·T
tokens per step (the demos' PROTOCOL calls it "T = 256 × 1024" at `experiments/demos/PROTOCOL.md:200-207`; below T is
the sequence length 1024), n = width, k = steps, D = tokens, V = 50304.

## 1. Facts

Demos (dense Llama, depth 4): widths `plan.py:29`, depth `plan.py:31`, tokens 2^27 `plan.py:32`; each run is
`sweep.base_config("small", "W", ...)` (`plan.py:100`): batch 256 (`sweep.py:389-392`), seq 1024, head_dim 64
(`sweep.py:417-418`), steps = D/(B·T) (`sweep.py:405`). `PROTOCOL.md:46`: "Every run trains 2²⁷ tokens at batch
256 × 1024 (512 steps), at every width."

Parameters, from `llama.py:25-34, 94, 135-139`: untied embedding and head 2Vn = 100,608 n; per block attention
2n² + 2·n·(n/4) = 2.5 n² (kv heads = heads/4, kv width n/4), SwiGLU 3·n·(11n/4) = 8.25 n², two RMSNorm gains 2n
(QK-norm has no weight, `llama.py:42-43`); final norm n. Total P(n) = 4(10.75 n² + 2n) + n + 100,608 n
= **43 n² + 100,617 n**; non-embedding 43 n² + 9 n.

| n | heads / kv | B | T | Q = B·T | steps | D | Q/n | T/n | V/n | steps/n | Q/n² |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 | 4 / 1 | 256 | 1024 | 262,144 | 512 | 134,217,728 | 1024 | **4** | 196.5 | **2** | 4 |
| 512 | 8 / 2 | 256 | 1024 | 262,144 | 512 | 134,217,728 | 512 | **2** | 98.3 | **1** | 1 |
| 1024 | 16 / 4 | 256 | 1024 | 262,144 | 512 | 134,217,728 | 256 | **1** | 49.1 | 0.5 | 0.25 |
| 2048 | 32 / 8 | 256 | 1024 | 262,144 | 512 | 134,217,728 | 128 | **0.5** | 24.6 | 0.25 | 0.0625 |

| n | params P(n) (arithmetic) | D/P | non-emb. params | D/non-emb. | Q/P |
|---|---|---|---|---|---|
| 256 | 2,818,048 + 25,757,952 = 28,576,000 | 4.697 | 2,820,352 | 47.6 | 9.2e-3 |
| 512 | 11,272,192 + 51,515,904 = 62,788,096 | 2.138 | 11,276,800 | 11.9 | 4.2e-3 |
| 1024 | 45,088,768 + 103,031,808 = 148,120,576 | 0.906 | 45,097,984 | 2.98 | 1.8e-3 |
| 2048 | 180,355,072 + 206,063,616 = 386,418,688 | **0.347** | 180,373,504 | 0.744 | 6.8e-4 |

Ratios that stay on one side of 1: Q/n (128..1024), V/n (24.6..196.5). Ratios that **cross 1 inside the sweep**:
T/n (equal at d1024), steps/n (equal at d512), Q/n² (equal at d512), D/P (P(n) = D at n ≈ 949: 43n² + 100,617n =
1.342e8 → n = (−100,617 + √(1.0124e10 + 2.3085e10))/86 = 81,617/86 = 949; non-embedding crosses at
√(1.342e8/43) = 1,767). D/P = 0.35 at d2048 is far from 20 tokens per parameter. P(n) is not a power of n: local
exponent d ln P/d ln n = (2·43n² + 100,617n)/P = 1.10 (d256) → 1.47 (d2048).

Other cells registered or tested:

- **DeepSeek / K3**: `plan.VARIANTS` holds dense only (`plan.py:27`), so neither has demo runs; their registered
  configs share widths, data, tokens (`PROTOCOL.md:41-43`), hence the same Q, k, D, Q/n. Release DeepSeek: 8 experts
  (`sweep.py:384`), "k = 2 active experts of N" (`deepseek.py:6`): per-expert Q·k/N = 65,536, Q_e/n = 256 → 32. Not
  crossing 1. Parameter counts not computed (needs the meta build).
- **Release W stage** (`PROTOCOL.md:90-107`): same widths, B 256, Q 262,144, but D_W = 1.05e9 (`sweep.py:41`) and L 8:
  steps 4005; P = 86n² + 100,625n = 31.4M / 74.1M / 193.2M / 566.8M; D/P = 33.4 / 14.2 / 5.43 / 1.85 (never < 1);
  steps/n = 15.6 .. 1.96.
- **Release T stage** transfers P (d512, B128: Q/n = 131,072/512 = 256) to targets (1024, B256: 256), (2048, B512:
  524,288/2048 = 256), (2560, B512: 204.8) (`sweep.py:44,51,58, 41,48,55, 399-403`): the release's T stage is, by
  construction, a **matched-Q/n (≈ 256) transfer**; its W stage is fixed-Q. The demos are fixed-Q only.
- **Conformance shapes** (all Q ≤ 128): MLP width `batch=1, seq=1`, hidden 64-1024 (`test_conformance.py:203,60`):
  Q = 1; transformer width `d_model 32 × (1,2,4,8)`, `batch=1, seq=4` (`test_conformance.py:58,878-879`): Q = 4,
  Q/n = 0.125 → 0.0156; default measurement BATCH, SEQ = 4, 16 (`validate.py:618`): Q = 64; release-replica gate
  (`tests/coverage_replica.py:44`, `experiments/frontier_check.py:51`): ids (2, 64) = 128 tokens, width 64 ×
  DEFAULT_RATIOS (1,2,4) (`validate.py:615`) = 64/128/256, Q/n = 2, 1, 0.5 (plus its "past" sweep to wider builds).
  **No gate or conformance test measures Q/n > 2**; the demos run at Q/n = 128-1024, 2048× the largest Q measured.

## 2. What "transfer" means operationally

- **Statistic.** Per (architecture, arm, width): the argmin over the base lr of the final **EMA-weights validation
  loss** (`plan.LOSS`, `plan.py:43`), located by the interpolant of the seed-mean curve on a half-octave grid
  (`verdicts.point_optimum`, `verdicts.py:413`; h = `STEP` = 0.5, `verdicts.py:26`). Width-independence of that argmin
  of **log₂ lr** is the claim; the Engine's lr at width n is its derived rule times one base constant tuned at d256.
- **Drift test** (`plan.width_gate`, `plan.py:271-293`; `PROTOCOL.md:163-174`): OLS slope of the four argmins against
  log₂ width, `verdicts.optimum_drift` (`verdicts.py:527`), tolerance τ = h/(2D) = 0.5/6 = 1/12 octave per doubling
  (`verdicts.py:137-142`: a drift of τ over 3 doublings costs excess loss within Δ = κh²/8, `verdicts.py:32-37`).
  Predictions: SP "falls" ([-1,0]), **Engine and μP "undetermined"** (descriptive only), so the Engine's drift is
  never a pass/fail test; SP's is.
- **Headline** (`PROTOCOL.md:175-193`): the Engine at the d256 optimum, zero-shot at d512-2048, minus SP / μP tuned
  at that width (seed-1 argmin), paired over 8 seeds (μP 3), non-inferior if below Δ = κ_lcb h²/8 = κ_lcb/32. This
  is a **loss** comparison at fixed (Q, k); it accepts the Engine's lr being within about a quarter octave of each
  width's optimum.
- **"Finite-width sign crossover" / `predictions.plateau`** (`PROTOCOL.md:200-212`, `predictions.py:81-109`,
  `finite_width.py:1-12, 160-163`). For a sign / first-step Adam read with fan-in n over P_eff effective positions the
  step's action obeys A² ∝ (2/π)n²/P_eff + n (coherent + own term), the two equal at h = (π/2)P_eff − 1. In the form
  of section 3: A = A_coh · Φ, **Φ = √(1 + h/n)**, A_coh = n·√(2/(πP_eff)). The derived (coherent, LLN) width
  exponent holds from the **slope onset** n ≥ h(1/(2τ) − 1) = 5h (τ = 1/12; `finite_width.py:160-163`).
  `plateau` takes P_eff = the hard use count = tokens per step at the run's shape (uses_scale =
  batch·seq/traced_tokens, `predictions.py:124-125`): h = (π/2)·262,144 − 1 = 411,774; onset = 5h ≈ **2.059e6**; it
  is compared with each stepped read's **base fan-in** 256-704 (`predictions.py:107-108`; 704 = 11·256/4). All 29
  reads are "off plateau" (fan ≪ onset). So the comparison is a fan-in (n) against a Q-derived threshold: **it
  involves Q directly, and says the demo sits at n/Q ≈ 10⁻³, the opposite of the TP regime** for sign reads.
  `PROTOCOL.md:200-212` therefore registers no Engine / μP drift. Caveat in the same paragraph: T is a threshold, P_eff
  is not Q.
- **Measured P_eff is far below Q.** Lookup reads on FineWeb at 256 × 1024: P_eff = 41.6 ± 1.1 (collision law 42.12);
  at 1 / 16 / 64 / 256 sequences 107 / 68 / 51 / 42, "not a power of B" (`docs/findings_log.md:2014-2029`); across
  dense's normed matrices 41-93 at 128 tokens, and "at the proxy shape `wo` 11-48 against 700-3,900 for the others"
  (`docs/findings_log.md:2031-2045`; shape unstated, not reconciled here with the advisory meeting fans 61-122 at
  `PROTOCOL.md:211`, P_eff = 2(h+1)/π = 40 .. 78).

## 3. Analysis: which protocol tests what

**Model.** Read R(n, Q) = n^e Q^f Φ(x), x = Q/n (or r/n, D/P), Φ(0) = 1, Φ(x) ~ c x^β for x ≫ 1. TP gives (e, f) at
x → 0. The engine's own sign law has this form: R = A, e = 1, f = −1/2, Φ(x) = √(1 + (π/2)x), β = ½. The task's
"n^e Φ(Q/n)" is f = 0; with f ≠ 0 the statements below read "e + f" where fixed Q/n is used.

**Local slopes of ln R against ln n** (d ln x/d ln n = −1 at fixed Q):

| held fixed | slope | note |
|---|---|---|
| Q (and k, D): the demos | e − xΦ'/Φ → **e − β** for x ≫ 1; e for x ≪ 1 | sign-read example: 1 − ½ = ½ (check: at n = 256..2048, 1 − h/(2(n+h)) = 0.5003 → 0.5025 for h = 411,774) |
| Q/n = x (Q ∝ n) | **e + f**, for any Φ | sign-read example: Q = xn gives A² = n(2/(πx) + 1), slope ½, not the TP 1 (f = −½ is not cancelled) |
| D (and Q): same as the demos | e − β | k fixed too |
| D/P (D ∝ P(n) ~ n^{1.1-1.5}), Q fixed | e − β, plus steps k = D/Q ∝ n^{1.1-1.5} | adds the duration axis |
| D/P and Q/n both fixed | e + f, k = D/Q ∝ n^{0.1-0.5} (nearly fixed steps) | |

**Effect on the optimal base lr.** The engine's multipliers cancel n^e Q^f at x ≪ 1, leaving R_eff = Φ(Q/n). Matching
an update effect that moves as Φ requires η* ∝ 1/Φ, so at fixed Q in the power-law window **log₂η* drifts by
−β octaves per doubling** (sign depends on the read; the protocol notes the loss-optimal drift is not fixed by the
step-one action, `finite_width.py:34-40`, toy −0.27 / −0.17). Hand-computed step-one action excess Φ = √(1 + h/n) over
the sweep:

| P_eff | h = 1.5708 P_eff − 1 | Φ at d256 / 512 / 1024 / 2048 | octaves, d256 → d2048 | per doubling vs τ = 0.083 |
|---|---|---|---|---|
| 262,144 (hard uses) | 411,774 | 40.1 / 28.4 / 20.1 / 14.2 | 5.326 − 3.829 = 1.497 | 0.50 (6 τ) |
| 700 | 1,098 | 2.300 / 1.777 / 1.439 / 1.239 | 1.202 − 0.310 = 0.892 | **0.297** (3.6 τ) |
| 42 (measured lookup) | 64.97 | 1.120 / 1.062 / 1.031 / 1.016 | 0.163 − 0.022 = 0.141 | 0.047 (< τ) |

(P_eff = 700: √(1 + 1098/256) = √5.289 = 2.300; √(1 + 1098/2048) = √1.536 = 1.239; ln 2.300 = 0.833 → 1.202 octave;
ln 1.239 = 0.215 → 0.310 octave. P_eff = 42: √1.2538 = 1.120; √1.0317 = 1.016; ln 1.120 = 0.1131 → 0.163, ln 1.0157 =
0.0156 → 0.0225 octave. Hard uses: Φ = √(1 + 411,774/256) = √1609.5 = 40.1 at d256 and √202.1 = 14.2 at d2048: log₂ 40.1
= 5.33, log₂ 14.2 = 3.83, difference 1.50 octave: 0.5 per doubling.) The step-one action is only an upper-level
indicator, not the optimum's drift.

**What each protocol tests and confounds, for "is η*(n) width-independent?"**

- **Fixed Q** (demos; TP5's and Lingle's practice): tests the *effective* width exponent at the practitioner's batch,
  e − β over the window, and nothing else. It cannot identify e (the TP exponent) when x ≫ 1: a flat optimum means
  e = β locally; a drift of β ≠ 0 looks the same as a wrong engine exponent.
- **Fixed Q/n**: holds Φ constant, so it measures e + f: the engine's **joint (width × batch)** rule. It confounds
  width with batch (and with duration unless k is held): its flatness needs the engine's batch rule (√B at fixed D)
  and its premises (section 3 below) to be right. It does not test the practitioner's claim.
- **Fixed D**: with Q fixed it is the demos; with Q ∝ n steps fall as 1/n (d2048 would run 64 steps at Q = 2^21).
- **Fixed D/P**: confounds width with the duration axis (the engine's γ_D = −½ is asserted, `arms.py:456`,
  `sde.py:171-180`; the fitted lr-vs-D law `docs/papers/token_horizons.md` summary row is empirical, β ≈ 0.32).
- **Identifiability.** Write the optimum's deviation from the engine's rule as g(n, Q) = A(ln n) + G(ln Q − ln n) +
  H(ln Q). Fixed Q identifies A' − G'; a fixed-n batch scan identifies G' + H'; fixed Q/n gives A' + H'. G' (the Φ
  effect) is **never separable** from the width rule A' and the batch rule H' by slopes alone: a power-law Φ is a
  different width exponent. Only **curvature** of G (a crossover, x_c ~ 1 inside the sampled x range) is identifiable.
  The demos sample x ∈ [128, 1024]; the matched ray x = 128 adds no identification beyond fixed Q plus a batch scan.
  To see curvature, data at x ≲ 10 are needed (Q ≲ 2·10⁴ at n ≈ 2048).

**Which protocol matches practice.** Fixed Q (batch set by hardware / critical batch, not width): TP5 transfers
width at a fixed batch and reports the minimum scale for transfer as "width (e.g. 256), depth (e.g. 4), batch size
(e.g. 32), sequence length (e.g. 128), and training steps (e.g. 5000)" (`docs/papers/tp5.md:62`; the demos run 512
steps); Lingle's width sweep M ∈ {128, 512, 2048} at 2^18 tokens per batch = the demos' Q, x = 2048 .. 128, optimum
α = 2^-6 at every width (`docs/papers/mup_lr_empirical.md:82, 128-138`), and at 4× smaller / 4× larger batch the
optimum column is unchanged under the ×½ / ×2 batch rule (`mup_lr_empirical.md:61`) on a 4× lr grid (coarse; and D/P =
(125,000 · 262,144 = 3.28e10)/1.2e9 = 27 at M = 2048, steps 125K ≫ n, versus the demos' 0.35 and 512).
Prior work states the width limit at fixed batch ("for fixed training tokens, we would expect that the critical batch
size won't scale with model width beyond a point", `docs/papers/critical_batch.md:156`); that statement is exactly
the TP regime and says nothing about Q ≫ n.

**Which matches the engine's derivation.** Formally fixed Q (n → ∞ at fixed Q, k). The engine states "width and
depth rules hold at a fixed batch" (`assumptions.py:2245-2250`) and carries batch and tokens as separate monomial
axes (`sde.py:36-37`, `sde.py:420-427`): the only place Q and n meet is the finite-width sign law with P_eff
(`finite_width.py`). If Q scaled with n the engine would prescribe: lr × (Q/Q₀)^{1/2} at fixed D while B < B_simple
(`docs/findings.md:10`; consistent with Lingle's ×2 for 4× batch), a duration factor with γ_D = −½ asserted
(`arms.py:456`), β / ε clocks by the batch-to-duration ratio B/D (`sde.py` memory classes, CLAUDE.md step 7). At
**fixed steps (D ∝ Q)** the √B and γ_D = −½ factors cancel (my reading of the two stated exponents, not computed
through `parameterize`), leaving the width rule. Its premises are exactly where Q ≫ n could bite: "P_noise / B is
fixed along the scaled axes (not derived along width and depth)" (`sde.py:516`), noise dominance B < B_simple at
both ends, "asserted, not checked" (`sde.py:430-437`, `arms.py:456`), "the transferred run's side is asserted" at a
one-point axis range (`sde.py:507-509`).

## 4. Is fixed Q a problem for the demo's claims?

- **(ii) Practical claim: tuned base lr transfers at the practitioner's fixed batch.** Supported directly. The
  headline measures Engine-at-d256-optimum against baselines tuned per width at exactly Q = 262,144, k = 512; it
  needs no statement about Φ. Scope to state: n ≤ 2048, depth 4, Q/n ∈ [128, 1024], k = 512, D/P 4.7 → 0.35 (below 1
  from d≈949), 2^27 tokens. It does not cover Q growing with n, nor larger n at this Q (x keeps falling), nor D/P ≥ 20.
- **(i) "The engine's width exponents are the large-n truth at fixed Q."** Not adjudicable by this design, either way.
  With hard-use P_eff = Q the large-n limit is reached only at n ≳ 2.06e6 (section 2); with the measured P_eff ≈ 42 the
  meeting is at n ≈ 65, onset 5h ≈ 325, so lookups are past onset from d512 (and d256 sits in the tail, deficit 0.10
  vs τ = 0.083). Reads with P_eff ≈ 164-1,300 (700-3,900 reported at an unstated proxy shape) have their meeting
  inside n ∈ [256, 2048] and would drift 0.3 octave per doubling at step one. A flat optimum does not show e = TP's
  e (it shows e − β ≈ 0 locally); a drift does not refute (i) (it is e − β ≠ 0). The registered design already
  records this: Engine and μP drift are "undetermined" for sign-stepped arms (`PROTOCOL.md:200-212`); SP's "falls"
  is a mismatch prediction, not a statement about (i).
- **Q/n never crosses 1** in [128, 1024], so in the demo's *own* variable the TP regime is never entered; the real
  variable is r_eff/n. Because measured P_eff saturates in Q (107 → 42 from 1 to 256 sequences), for Q ≥ 256 sequences
  fixed Q and fixed Q/n see the same x_eff = P_eff/n: the two protocols differ only through the SDE side (batch noise,
  B_simple), not through Φ. That makes the Q-sensitivity question mostly a *batch-rule* question.
- Evidence strength for Φ-flatness in the window: step-one executed tests follow the collision-law P_eff prediction
  within slope 0.0035 at 128 tokens (`docs/findings_log.md:2042`); nothing executed past step one or at Q/n > 2.

## 5. Recommendation

**No change to the registered plan for claim (ii).** State (i) as not tested by the demos and say why (one line in
the verdict's scope: Q, n, k and D/P ranges above). Costs relative to the plan: dense = 2,611 runs, 202 GPU-h,
about $405 at $2 (`PROTOCOL.md:244-251`).

Tier 0 (no GPU, minutes of CPU in the lead's sandbox, no new runs): tabulate, for each of the 29 sign reads, the
declared P_eff at the run's shape (`finite_width.declare` with `collisions(targets=q)`, `docs/findings_log.md:2014-2029`;
the first-step premise runs already read the run's real first windows, `experiments/release/premises.py`,
`sweep.py:462-480`) against its fan-in at d256 .. d2048 and the meeting h = (π/2)P_eff − 1. Output: which reads have
their meeting inside the sweep (P_eff ≈ 164-1,300 for width-fan reads) and their step-one action shift in octaves per
doubling (table in section 3). If none does, (i) is vacuous in the window and the plan stands. Also run the executed
finite-width test at two batch sizes (Q = 128 and 2,048 tokens at seq 64) and check measured slope against the
declared-P_eff law: an executed check of Φ's Q-dependence at x ≤ 32, cheap on CPU.

Tier 1 (GPU; only if Tier 0 finds an in-sweep crossing, or if the owner wants (i) claimed): **Q-ladder arm**, Engine
only, dense, widths d256 and d2048 only, 7 half-octave points × 8 seeds each (the first look), at B = 16 (Q = 16,384,
x = 64 → 8, 8192 steps, same D) and B = 4 (Q = 4,096, x = 16 → 2, 32,768 steps), engine-prescribed batch lr (the √B
rule). Compare each Q's drift d2048 − d256 against the existing B = 256 drift (40 seeds from W2).
- **Falsifies**: |drift(Q small) − drift(Q = 2^18)| ≤ 1/4 octave (= τ·3 doublings = h/2). Failing it means Φ(x) or a
  width-dependent batch rule is non-flat for x between 2 and 1024, i.e. fixed-Q transfer does not extrapolate to Q or n
  outside the demo; passing it means no crossover down to x ≈ 2 (and says nothing about β ≠ 0 in the power-law
  window: identifiability).
- **Cost** (hand: 6P·D per run at 6·386.4e6·1.342e8 = 3.1e17 FLOP, MFU 0.40 at d2048 `sweep.py:318-320`, 989 TF/s:
  0.22 GPU-h; d256: 6·28.6e6·1.342e8 = 2.3e16 at MFU 0.25: 0.026 GPU-h). Per Q level: 56 d2048 runs 12.5 GPU-h +
  56 d256 runs 1.5 = 14, with 15% contingency 16 GPU-h ≈ $32 (≈ 8% of the dense plan); small batches lower MFU and the
  extra steps add optimizer overhead, so allow ×1.5-2 at B = 4: ≈ 30 GPU-h ≈ $60. Both levels ≈ $90, ≈ 22% of dense;
  one level (B = 16) is the minimum informative arm.
- **Not recommended**: a matched-Q/n ray (x = 128: B = 32 / 64 / 128 / 256 at d256 / 512 / 1024 / 2048): ≈ 6-8 GPU-h
  (cheap, small widths) but, by the identifiability argument, it tests the joint (width, batch) rule, which the
  release's T stage already does (matched Q/n ≈ 256), and adds no separation of Φ from the width rule. A fixed-D/P
  protocol: it adds the duration confound and 20 tokens/param at d2048 is 7.7e9 tokens, 57× the
  2^27 budget.
- Reaching x ≈ 1 on GPU needs Q ≤ 2,048 at d2048: B = 2, 65,536 steps at D = 2^27, overhead-bound and unpriced here;
  the CPU conformance route (Tier 0, replica sizes) covers it at step one.

## Verdict on 2(c)

1. At fixed Q = 262,144 the demos run Q/n 1024 → 128 and V/n 197 → 25: neither crosses 1; T/n (d1024), steps/n
   (d512), Q/n² (d512) and D/P (n ≈ 949; 0.35 at d2048) do.
2. No conformance gate measures Q/n > 2 (largest Q is 128); the demos are 2048× past that.
3. The engine's own step-one sign law is a Φ(Q/n) law, Φ = √(1 + h/n), h = (π/2)P_eff − 1; at hard-use P_eff = Q the
   demos are 3 orders short of the slope onset (2.06e6), which is why Engine/μP drift is registered "undetermined".
4. The relevant argument is r_eff/n; measured P_eff ≈ 42 (lookups) saturates in Q, so for Q ≥ 256 sequences fixed Q
   and fixed Q/n coincide in Φ; reads with P_eff ≈ 164-1,300 (700-3,900 reported) would cross in-window.
5. Slopes cannot separate a power-law Φ from the width exponent; only a crossover (x_c ~ 1) is identifiable, and
   x ∈ [128, 1024] cannot show one.
6. Claim (ii), tuned base lr transfers at a fixed batch of 2^18 tokens (n ≤ 2048, k = 512, D/P 4.7 → 0.35): supported.
7. Claim (i), engine exponents as the large-n truth at fixed Q: not adjudicated by flat or drifting optima.
8. Matches practice: fixed Q (TP5, Lingle at the same Q); matches the engine's derivation: fixed Q formally,
   separable batch/tokens monomials, Q ∝ n would invoke √B, γ_D and clock factors whose premises are stated, not derived.
9. Change: none to the plan; add the free P_eff-vs-n table; optional Q-ladder arm (d256, d2048 at B = 16 and 4),
   ≈ $32-90, falsified by a drift difference > ¼ octave.
10. Scope the headline text to Q, n, k, D/P and depth as above.
