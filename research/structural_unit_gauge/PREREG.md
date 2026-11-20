# Pre-registration: fixed-width structural variants under the unit-scaling gauge

Committed before any measurement run. Two runs preceded it, both functionality checks and neither used below:
- a 10-step loss on one repeated batch (dense);
- one 400-step `dense_tied` run at seed 9, c = 2⁻⁶, val 2.0205.

Validation only; no engine change.

## 1. Question

The workflow under test: tune one base scalar on the baseline, take every graph ratio from the engine, and transfer
across fixed-width structural changes.
- **Under the μP gauge (prior work)** the engine's lr factors are 1 for every fixed-width change, so it predicts a
  0 shift of the base lr. The measured shifts were not 0 (ER arm, 3 seeds, `results/mup_reference.json`):

  | variant | μP measured shift |
  |---|---|
  | out8 | +2.09 ± 0.22 |
  | res4 | +1.09 ± 0.12 |
  | ffn4 | −0.60 ± 0.17 |
  | noqk | −0.04 ± 0.17 |
  | tied | −0.57 ± 0.11 |
  | b64 | +0.85 ± 0.10 |
  | s1600 | +0.60 ± 0.07 |

- **Under the unit gauge** the engine also derives the O(1) constants. Does that gauge's tuned base scalar transfer?

## 2. Arms and what the engine predicts (computed before any run: `unit_arm.py`, `logs/coefficients.txt`)

**Engine.** PR #329's head `4f63a7f` (branch `cl-weak-force-premise`), with training factors from
`arms.engine_training`: `TrainingScale.noise_dominated(..., duration_exponent=-1/2)`, so **γ_D = −½ is asserted, not
derived**.

**Pipeline.** Each variant is traced at widths 128 / 256, then `derive_for(graph, ADAM)`, then
`parameterize(..., UnitInit(), training)`.

**Execution.** It runs on the engine's `GraphModel(unit=True, seq_len=32)`:
- unit stored entries;
- the forward multiplier = rule × the use's base gain (1/√fan-in; 1 for the one-hot embedding);
- the op constants of SiLU and attention from the engine's init-moment theory (`unit_op_scales`).

The traced-module path (`Traced.init_`, `parameter_multipliers`) evaluates every unit-gauge coefficient at the base
shape to 1. It is the μP arm there, so only `GraphModel` executes the derived constants.

**Graph equals module.** The μP-gauge `GraphModel` holding the torch module's weights reproduces its logits to
≤ 3·10⁻¹⁵ (float64) for all eight variants (`logs/coefficients.txt`).

**Harness.** Llama width 128, depth 4, T = 32, char TinyShakespeare. AdamW (0.9, 0.95), base eps 10⁻⁸, base wd 0.1,
batch 16, 400 steps, 2% warmup then cosine to 10%. The validation CE is on 256 fixed windows, as in
`research/absolute_lr_adam` and `research/model_kappa_replication`; their `common.py` is imported, at
`979dbb3` (`cl-model-kappa-replication`).

**Variants.** The prior `common.VARIANTS` entries:

| variant | change |
|---|---|
| dense | baseline |
| dense_out8 | logits ×⅛ |
| dense_res4 | every block's mixer and FFN output ×¼ |
| dense_ffn4 | FFN hidden ×4 |
| dense_noqk | QK-norm off |
| dense_tied | embedding tied to the head |
| dense_b64 | batch ×4, fixed steps |
| dense_s1600 | steps ×4 |

**Unit-gauge coefficients that differ from the baseline's:**

| variant | what changes |
|---|---|
| out8, noqk | nothing (multipliers, inits, lr / eps / wd / betas and op constants all equal) |
| res4 | attention op constants of layers 1–3: 2.08 / 2.01 / 1.95, against 1.75 / 1.58 / 1.50 |
| ffn4 | w2 multiplier 1/√1408 = 0.0267, against 1/√352 = 0.0533 |
| tied | one stored table, multipliers 1 (embedding use) and 1/√128 (head use); own-row head constant 0.905 |
| b64 | eps ×½ (B^−½); lr, wd and betas ×1 |
| s1600 | lr ×½, wd ×½, 1−β ×¼ |

Every lr factor is 1 except s1600's ½.

**Predictions** (in each arm's own base lr, octaves, variant optimum − baseline optimum):

| | prediction |
|---|---|
| unit gauge | Δ_U = 0 for every variant: its coefficients are its whole answer, and the tuned c transfers |
| μP-gauge null | 0 in the μP arm (already measured, §1; not rerun) |
| informative alternative, "the gauge absorbs nothing" | the unit arm repeats the μP shifts: Δ_U = Δ_μP |

**Mechanistic expectation (stated, not the engine's prediction).**
- For out8 and noqk the unit constants do not change, so nothing variant-specific can absorb a shift there.
- For b64 and s1600 the factors are gauge-independent.
- Absorption is possible only where the constants move: res4, ffn4 and tied.

## 3. Runs

**Scan.**
- One shared 8-point base-c scan at half-octave spacing, the same c values for every variant, seeds 1, 2, 3.
- Baseline also runs seeds 4, 5, 6 (the null, §5).
- Planted control `dense_plant` (§5): seeds 1–3.

**Placing the grid (pilot).**
- A one-seed baseline pilot (seed 1) at octave spacing, c = 2⁻¹² … 2⁻², is not used in any estimate.
- Its parabola vertex v_p is rounded to the nearest half octave. The grid is v_p − 1.5 … v_p + 2 (3 points below,
  4 above), because the μP shifts were mostly positive.
- The pilot and the resulting grid are added as a separate commit, with nothing else changed.

**Edge rule** (`analyze.py --edges`).
- When a variant's seed-mean best point, or any seed's best point, is the lowest or highest grid point, that side
  gets 2 more half-octave points for all its seeds.
- This repeats at most twice. A variant still at an edge is reported as "edge", with no vertex.

**Size.** 8 × 3 × 8 + 24 (null) + 24 (plant) = 240 runs plus extensions. Wall-clock is reported.

## 4. Estimator

This is the prior estimator (`analyze.py`):
- The optimum is the parabola vertex (log₂ c) through the best seed-mean grid point and its two neighbours.
- SE = sd of the per-seed vertices / √3.
- shift = vertex_v − vertex_dense (seeds 1–3), SE_shift = √(SE_v² + SE_dense²).

## 5. Pass / fail, calibrated null, planted control

**Null calibration.** The baseline's 6 seeds give 10 distinct 3-vs-3 splits, each a shift with true value 0.
- z = shift / SE_shift for each.
- k = max(1, rms z) inflates every SE below. If the SE is honest, k ≈ 1.
- Separately reported: the single pre-planned null replicate, seeds 4–6 vs 1–3.

**Verdict** for a prediction p: **pass** iff |Δ − p| ≤ 2.776 · k · SE_shift (two-sided 95% t, 4 df), else **FAIL**.
The series' earlier ½-octave criterion is reported next to it.

**Classes per variant:**
- unit test: Δ_U vs 0.
- alternative test: Δ_U vs Δ_μP, with SE √(SE_U² + SE_μP²).

| unit test | alternative test | class |
|---|---|---|
| pass | FAIL | **ABSORBED** (the unit gauge predicts the shift) |
| FAIL | pass | **NOT ABSORBED** |
| FAIL | FAIL | **PARTIAL** |
| pass | pass | **UNINFORMATIVE** |

noqk is expected UNINFORMATIVE, since the μP shift is about 0.

**Planted control** `dense_plant`: the baseline with every group's lr ×2^1.25, so the true shift is −1.25 exactly. It is
valid iff:
- the estimator recovers it (|Δ + 1.25| passes);
- the 0 prediction FAILs on it, i.e. the test can fire.

If it is invalid, every verdict is reported as unreliable.

**Hypotheses:**
- **H1** (the workflow works under the unit gauge): every structural variant (out8, res4, ffn4, noqk, tied) is
  ABSORBED or UNINFORMATIVE.
- **H2** (the derived constants do the work): res4, ffn4 and tied are ABSORBED. Under §2's mechanistic expectation,
  out8 is NOT ABSORBED.
- **H3, batch and duration under the asserted γ_D = −½:**
  - Δ_U = 0 passes for b64 and s1600.
  - Their implied exponent γ_D = −½ + Δ_U/2 is reported. For b64 this is via the fixed-step transfer B^(1−a+γ_D),
    with a = ½ derived.
  - A FAIL contradicts the asserted γ_D (or noise dominance) at this operating point, not a derived rule.

## 6. Outputs

**Report.** `REPORT.md` holds the table per variant:
- predicted vs measured shift ± SE, z and verdicts;
- the null splits, k and the plant;
- wall-clock;
- one paragraph on where the workflow works and where it fails.

Anything not listed here is labelled post hoc.

**Files:**
- `results/U.jsonl` and `results/mup_reference.json`: raw data, force-added;
- `logs/`: sweep logs and the analysis output.

## Amendment (mechanical, by §3's rule): the grid

- **Pilot** (`results/pilot.jsonl`, `logs/sweep_pilot.log`, 111 s wall):
  - best octave point 2⁻⁵ (val 1.9766), neighbours 2⁻⁶ (2.0207) and 2⁻⁴ (2.0020);
  - vertex v_p = −4.87, which rounds to −5.0.
- **Grid:** log₂ c ∈ {−6.5, −6, −5.5, −5, −4.5, −4, −3.5, −3}.
