# Gate 1a.1 seed counts: where the 60,316 comes from and how to remove it

Analysis only; no engine or protocol code changed. Read at PR #176 head `817100360` and PR #170 head `2ded70b78`.

## Summary

1. **The 54k pilot is spent on a structural fact, not on noise.** At DeepSeek's registered design the null family of
   `keymask_1` and `mix_5` contains n^-0.3-decayed members of itself. This is computable without any seed (table
   below). No statistic fixes that; only the design or the theory does.
2. **The cause is the measurement's fixed counts.** Every binding crossover is `sign_update_coherence` at
   uses per step = 8 × 128 = 1024, which crosses at width 1024·π/2 ≈ 1608 (3217 for the `wo` / `w_down` weights). The
   widths 128–2048 sit on and below the crossover, so the leading term the gate tests is an extrapolated asymptote.
3. **Best fix (rank 1): move the crossovers below the smallest width** (uses per step 16–128, vocabulary ≤ 64). The
   null wedge collapses to a ray, every decayed member is at least 0.018 away in section units, and the 5-reach and
   cyclic rows become powered too. The registered power rule then needs no change.
4. **Rank 2: test the decay directly** (reject "the mean is a decayed law" at level α) and run the gate
   group-sequentially. The pilot disappears (53,585 → 0; 44 → 0), and passing a decayed engine becomes a level-α
   error instead of a 0.95-power claim held with 0.95 confidence.
5. Variance reduction, joint tests and width choices give factors of 1.3–5 each, not orders of magnitude.
6. Estimated totals with ranks 1 + 2: Llama about 15–40 seeds, DeepSeek about 20–600 (range set by per-seed noise I
   could not read; see "What I could not determine").

## Where the count comes from

Structure from the shipped derivation (`coord.predicted`, `Derivation.crossover_reach("width")`, Engine arm, run
here on CPU):

| row (delta) | reaches | family (`coord.mix_atoms`, #176) |
|---|---|---|
| DeepSeek `keymask_1`, `mix_5` | 1: the indexer weight's sign coherence, ratio 12.57 | 1, (1+βu)^½, (1+βu), β ≤ 12.57 |
| DeepSeek `head.weight` | 2: sign coherence 12.57, vocabulary split 2.5 | same atoms at both ratios |
| DeepSeek `enc.stream`, `dec.stream` | 14 / 28, cycles through 2 / 4 `hc.fn` mixers, ratios 0.03–25.1 | exponents to 2 / 4, β ≤ 25.1 |
| Llama `blocks.stream` | 5: `wv`, `wo`, `w1`, `w3` at 12.57, `w2` at 4.57 | exponents ½, 1 |
| Llama `out.weight` | 2: 12.57 and 2.5 | exponents ½, 1 |

Every mixed row has one lack-of-fit coordinate R beside its amplitude A, and K is a wedge: R/A in an interval (the
"section"). The table gives each family's section and the section of its image under the registered decay
d = r^-0.6 (RMS² times n^-0.3 per RMS). It uses the shipped map (`low_side`: Q orthogonal to 1, u, …, u^order) and a
β grid. It reproduces #170's reported sections: (−0.0017, 0) for one reach and −3.00..+0.031 for the product family
(the sign of Q is arbitrary; mine is opposite).
μP's `keymask_1` and `mix_5` are unmixed two-term laws (K = {0}), whose decay is always identifiable.

| design | K | decayed family d⊙K | least distance d⊙K to K | y(128)/y(largest) at β̄ |
|---|---|---|---|---|
| DeepSeek one reach, registered (5 widths, uses 1024) | [0, 0.00599] | [−0.0142, 0.0262] | **overlap: K ⊂ d⊙K** | 7.6 |
| same, uses 256 | [0, 0.00057] | [0.0111, 0.0262] | 0.0105 | 3.5 |
| same, uses 128 | [0, 0.00010] | [0.0180, 0.0262] | 0.0179 | 2.3 |
| same, uses 16 | [0, 0.00000] | [0.0251, 0.0262] | 0.0251 | 1.2 |
| same, uses 1024, add width 4096 | [0, 0.00174] | [0.0019, 0.0226] | 0.0002 | 9.7 |
| same, uses 1024, widths 256–4096 | [0, 0.00224] | [0.0003, 0.0262] | overlap | 5.2 |
| DeepSeek `head.weight`, registered | [0, 0.00599] | [−0.0142, 0.0262] | overlap | 7.6 |
| same, uses 16, vocabulary 32 | [0, 0.00000] | [0.0248, 0.0262] | 0.0248 | 1.2 |
| DeepSeek `dec.stream`, registered | [−0.10, 18.3] | [−0.17, 163] | overlap | 10⁴ |
| same, uses 16 | [−0.00004, 0] | [0.0180, 0.0262] | 0.0180 | 3.4 |
| Llama rows, registered (6 widths, uses 1024) | [0, 0.00174] | [0.0019, 0.0226] | 0.0002 | 9.7 |
| same, uses 128 | [0, 0.00001] | [0.0192, 0.0226] | 0.0192 | 2.5 |

Readings:

- **DeepSeek, registered.** A decayed atom (1+βu)^½ with β in [8.5, 12.57], or (1+βu) with β in [4.5, 6.4], lies
  inside K. `keymask_1` (0.02 sd inside K) and its decoder twin `mix_5` (about 0.07–0.08 sd outside, from the count
  6731 at level ≈ 1e-4) are the same family on either side of that edge. Their position is set by their true β, and
  the pilot is locating it.
- **What 53,585 seeds buy.** They buy the label "decay unpowered" for `keymask_1`. After the pilot the gate still
  does not catch a decayed `keymask_1`. The cost is for a proof that the gate is blind on the row.
- **Llama.** K and d⊙K are disjoint, but by 0.0002 against a wedge 0.0017 wide. Its count is small because its
  truth happens to sit away from that corner.
- **Confidence overhead.** #176 reports gate counts 29 (Llama) and 161 (DeepSeek) if the pilot reproduced the
  selector's sample means. The 161 is not a fair "true need": a 6-seed mean has noise 0.4 sd against gaps below
  0.1 sd, which inflates the apparent distance. From 6731 at a 53,585-seed pilot, DeepSeek's true need at the
  registered design is about 4,000–5,000, set by `mix_5`.
- **Compute.** By PROTOCOL's FLOP model the 60k seeds are about 2 GPU-h. The count is absurd as a statistic and as
  803,775 launches, not as GPU time.

## Ranked mechanisms

Counts use n ≈ ((z_α + z_0.95) / g)², g the per-seed standardized gap; at the gate's level 1.15·10⁻⁴ this is
30.3 / g².

### 1. Put every crossover below the measured widths, and certify identifiability before any seed runs

**What changes.**
- `coord._config`: uses per step from 8 × 128 to 64–128 (for example 8 sequences × 16 positions) or 16; vocabulary
  from 320 to ≤ 64. Widths, steps, arms, levels, the decay 0.3 and every test stay.
- A design-time check, data-free: for each mixed row, certify that d⊙K and K are disjoint (the shipped
  `polar_support` on the family with its lead shifted by −0.3·q). A design that fails it is refused as undetermined
  before the pilot, in place of a pilot that discovers it.
- The selector pilot is re-run at the new design and the sizes re-registered by the existing rule.

**Why level and power hold.**
- No test, level, threshold or row changes. The engine derives the same leading exponents (its trace reads the
  run's uses), and those are what the gate compares.
- The power requirement is the registered one, computed by the unchanged `seeds.py`. Its regions now resolve at
  small pilots because every decayed member is ≥ 0.018 from K, whatever the true β.
- The claim tested is the one the theory makes: the leading exponent in the regime n ≫ n₀. At the registered design
  that regime is never reached for the `wo` / `w_down` weights (n₀ ≈ 3217 > 2048).
- The crossover law's form is still fitted and tested (lack of fit against the family), with a small dropped term.

**Estimated counts.**
- Displacement: at least 0.018 (uses 128) against at most 0.0002 guaranteed today (Llama) and none (DeepSeek).
- Noise leverage: y at width 128 over y at the largest width falls from 7.6–9.7 to 2.3–2.5, so the residual
  coordinate's noise in section units should fall too (not measured).
- DeepSeek, by per-seed sd σ of the section coordinate at the new design: σ 0.01 → 10 seeds; 0.02 → 38; 0.05 → 235;
  0.1 → 940. The reported numbers bound σ only from above (≤ 0.30 at the registered design, from `mix_5`), which
  gives ≈ 8,400 in the worst case with no leverage gain and ≈ 800 with the leverage gain. If `mix_5` sits near K's
  edge like its twin, σ is of order 0.01–0.03 and the count is tens.
- DeepSeek total with the registered rule: pilot about equal to the count, so roughly **40–1,600**, against 60,316.
  `dec.stream`'s decay becomes powered instead of recorded as unpowered.
- Llama: σ ≤ 0.031 from its count of 65, so at most ≈ 80, likely **20–50** plus a pilot of 10–20.

**Implementation cost.** Three constants in experiment code, a ~40-line certificate, a CPU selector pilot per
model, one change-log entry. One to two days with review. No engine change.

**Most likely way it is wrong.**
- Fewer tokens per step may raise per-seed noise more than the geometry gains. A 6-seed pilot shows it (`fit["cov"]`).
- The tighter family absorbs less: an unmodelled third finite-width term at width 128 now fails a correct engine.
  That is the registered behaviour, but it would show up as a spurious "engine finding".
- At very few uses other rules may switch (`Crossover.applies`, one-use steps). 64–128 uses avoids the degenerate
  end and loses little (0.018 against 0.025).
- The release runs live at uses ≫ width, the other side of this crossover. If the user wants that regime checked,
  it needs a second design with uses ≫ the largest width, which is also clean, and costs more per measurement.

### 2. Test the decay directly and run the gate sequentially (no pilot)

**What changes.**
- Today a row passes on "lack of fit not rejected" plus a pilot certificate that a decayed version of the truth
  would have been rejected with power 0.95.
- Proposed: keep the lack-of-fit test, and add per low-side row a **decay-exclusion test**: reject
  H_dec: E y ∈ d⊙K (the law family times n^-0.3). It is the shipped two-cone / exact-Hotelling test on the same
  family with every exponent shifted by −0.3·q, so the certified code path and P37's level theorem are reused.
  The row passes only if H_dec is rejected.
- The gate's 0.05 is split once, in the protocol: α_A for tests whose rejection fails the engine (lack of fit,
  slope bands, conformance; Bonferroni as now) and α_B for tests whose rejection is needed to pass (decay
  exclusion, a > 0), each run at the full α_B.
- Seeds come in registered looks n_k = n₀·2^(k/2) up to a registered cap. Look k uses α·2^-(k+1) of each share.
  The gate fails at the first α_A rejection, passes at the first look where every α_B test rejects and every slope
  margin is within 0.15, and fails as underpowered at the cap.
- `seeds.py`'s count, confidence regions, resolution and pilot-size search are deleted. A selector pilot remains
  only to choose n₀ and the cap, which affect cost, not validity.

**Why level and power hold.**
- *Passing a decayed engine.* If some row's mean lies in d⊙K, its exclusion test rejects at look k with
  probability ≤ α_B·2^-(k+1) at any covariance (P37 Theorems 8, 9; Gaussian seeds as now). Passing needs that
  rejection at some look, so P(pass) ≤ α_B. No multiplicity correction is needed across rows: passing needs every
  row's rejection, so one true null bounds it (intersection-union).
- This is stronger than the registered guarantee, which is 0.95 power, held with 0.95 confidence, against the
  decayed version of the realised truth only. Here every decayed member of the family is covered at level α_B, with
  no pilot and no plug-in.
- *Failing a correct engine by a rejection.* Union bound over looks and tests: ≤ α_A.
- *A correct engine failing as underpowered.* Possible at the cap. This is the status slope margins already have,
  and it replaces the count's coverage statement. It is a stricter gate, not a looser one.
- *The level statement changes form.* Today 0.05 is a family-wise rate over all tests. Here it bounds the gate's
  two wrong decisions (α_A + α_B). The user must accept that restatement.

**Estimated counts.**
- Pilot: 53,585 → 0 and 44 → 0.
- Gate: the true need, times ≈ 0.55 (z at α_B = 0.01 instead of 1.15·10⁻⁴), times ≈ 1.1–1.25 for the spending,
  times ≤ √2 for look spacing.
- Llama: true need about 30–45, so **about 20–40** in total (109 today).
- DeepSeek at the registered design: **cannot pass**. K ⊂ d⊙K, so no truth in K rejects H_dec. This is the same
  blindness, now a visible failure instead of an "unpowered" label; it needs mechanism 1.
- DeepSeek with mechanism 1: about 0.75 × its count there, and no pilot: **about 20–600**.

**Implementation cost.** About a week: a shifted-lead call of `lack_of_fit`, the look loop in `coord.py` and
`coord_chain.sh`, deleting most of `seeds.py` and `seed_options.py`, the PROTOCOL rewrite, and one Lean lemma (union
over looks) on top of `certified_rejection_level`.

**Most likely way it is wrong.**
- Optional stopping outside the registered looks (an extra look, a raised cap after seeing data) breaks both
  levels. `coord.py` must refuse it as it refuses seed-range overlaps today.
- The alternative class is exactly n^-0.3, as registered. Slower decays are not covered, now or then; faster ones
  rest on the a > 0 test, as now.
- The exclusion test's power at the truth is close to, but not equal to, the old test's power at the decayed
  truth (distance from μ to d⊙K, not from d⊙μ to K). The counts above assume they are of the same order.

### 3. A tighter null family from path composition

**What changes.** `PATH_MIX`'s atoms follow the graph: two reaches multiply only along a serial path, and parallel
residual writes add. With first-order writes, RMS² = Σ_ij ⟨V_i, V_j⟩ z_i z_j, so an atom has at most two factors,
or twice the longest serial chain. This is engine work: `crossover_reach` must return each reach's path.

**Why level holds.** The null stays a stated family that contains every law the theory allows, so P37's test keeps
level α at any covariance. The proof obligation is the containment: every path of the traced graph is in the
family. It needs the adversarial statement review.

**Estimated effect** (Llama `blocks.stream`, 5 reaches, registered design; chains read from the names as
`wv`→`wo`, `w1`→`w2`, `w3`→`w2`, my reading):

| family | atoms | K section |
|---|---|---|
| single factor (#176; excludes same-gap products) | 11 | [0, 0.00174] |
| full product (#170) | 243 | [−0.032, 3.07] |
| path composition | 41 | [−0.0018, 0.0017] |
| first-order sum only | 21 | [0, 0.00174] |

- The wedge is 880 times narrower than the product family's and stays 0.0002 clear of the decayed family. The
  5-reach rows get back the power #176's count assumed: Llama stays near 65 instead of having no powered test.
- It does **not** help `keymask_1` or `mix_5`: they have one reach and their family is already minimal.
- Reading "uses per step" as exact (β = β̄ instead of β ≤ β̄) does not help either: K's hull is spanned by the
  atoms at β̄ and stays [0, 0.00599].
- With mechanism 1 it matters little for the count: at uses 16 even the full product family's wedge is below 10⁻⁵
  wide. It still matters for certification time (#170: 136 s uncertified on a 5-reach row).

**Implementation cost.** One to two weeks: reach paths from the graph, the family, a certificate for two-factor
atoms (#170's interval Taylor model at lower degree), tests, Lean statement review.

**Most likely way it is wrong.** A path counted as parallel that composes serially at second order in the update
(ten cumulative steps), which puts a true law outside K and fails a correct engine.

### 4. Variance reduction

All of these leave every level intact, because the tests hold at any cross-width covariance. Each needs a small
variance-only pilot to size; none is estimable from the reported numbers.

- **Nested initialisation across widths** (width n's init is the leading block of width 2n's standard-normal
  draw, rescaled). The lack-of-fit contrast is orthogonal to the constant, so shared noise cancels. Gain: the
  contrast's variance times (1 − ρ) for the correlation gained; the registered design already shares the data.
- **Exact covariate adjustment.** Regress the row's coordinates on per-seed statistics whose means are known
  exactly by construction (initial weight norms, token multiplicities of the drawn batch) and test the adjusted
  mean (Rao's test; exact for jointly Gaussian seeds). Gain: 1 − R². Covariates whose mean is itself an engine
  claim, such as the forward RMS, are not allowed: their finite-width error would enter the level.
- **A lower-variance data law.** Draw batches with fixed token multiplicities. The theory's claim does not depend
  on the token law beyond the counts, so this is a design choice; it also makes the uses count exact.
- **Larger recording batch.** Averages the probe's sampling noise only; cheap.
- **Not useful.** Antithetic initialisations: RMS is even under a sign flip, so the pair is positively correlated
  and wastes a run. More steps per seed: same cost as more seeds, removes less noise, and moves the measurement
  further from the per-step law. Averaging m sub-seeds into one "seed": no saving.

Plausible combined gain 1.5–5× on the count; cost a few days. False saving: a covariate or coupling fitted on the
gate's own seeds, which breaks the exact law of the statistic; coefficients must be fixed by design or from
disjoint seeds.

### 5. Joint tests instead of Bonferroni

- Removing the correction entirely on a two-sided test at 1.15·10⁻⁴ gives n × 0.43–0.50. That is the ceiling.
- For tests whose rejection is needed to pass, the correction is unnecessary (mechanism 2 takes this: × 0.55).
- For tests whose rejection fails the engine, an exact joint test needs the cross-row covariance and more seeds
  than joint dimensions; a realistic gain is × 0.7. Not worth its certification cost now.

### 6. Widths and steps

- DeepSeek + 4096 at uses 1024: separation 0.0002, like Llama's; four times the cost per seed for a marginal,
  truth-dependent gain. Dropping 128 instead makes K and d⊙K overlap again.
- Shifting all widths up by 8× equals dividing the uses by 8 and costs far more. Mechanism 1 is the cheap form.
- More widths do not add lack-of-fit df for a mix: the law is read "to the highest order the widths identify", so
  the polynomial grows with the widths. Once the crossover is below the window the order could be fixed by theory,
  which would give more df; that is a follow-up.
- One step instead of ten matches the per-step law the crossovers are derived for and cuts cost per seed several
  times. It does not change the count.

### 7. A smaller DeepSeek model

- The gate already runs one block with small heads, groups and experts. A smaller instance lowers cost per
  measurement, not the seed count.
- It is sound only if the reduced graph has the same per-tensor rules, exponents and crossover set up to the fixed
  counts. That is checkable mechanically (compare the two `Derivation`s row by row) and must be part of the gate.
- Its one real lever is that smaller fixed counts move crossovers, which is mechanism 1.

## What cannot be made cheap without weakening the gate

- **Marking a row "decay unpowered" without proof** when its pilot region straddles K is the hole the 2026-11-07
  review closed (finite "bounds" of 3–6 seeds when the truth needed more than 2²⁴). It would remove the 54k seeds
  and lower the bar. Rejected.
- **At the registered DeepSeek design the decay is not identifiable** for one-reach mixes, for `head.weight` and
  for the streams. More seeds, better statistics or a joint test cannot change that. Only the design (mechanism 1)
  or more theory can.
- **A minimum-detectable-gap rule** ("powered unless the gap is below δ") needs a δ the theory does not give.

## Recommended order

1. Mechanism 1 with its design-time certificate. It removes the 54k pilot by itself and makes DeepSeek's rows
   testable at all.
2. Mechanism 2, which removes the pilot and its confidence machinery for both models and turns the decay guarantee
   into a level.
3. Mechanism 3 for the multi-reach rows and certification time; then the variance items if counts are still high.

| | today | 1 alone | 1 + 2 |
|---|---|---|---|
| Llama | 44 + 65 = 109 | about 40–110 | about 15–40 |
| DeepSeek | 53,585 + 6,731 = 60,316 | about 40–1,600 | about 20–600 |

## What I could not determine

- **Per-seed noise.** No pilot record is in the repository, so every count that depends on σ is a range. The
  selector pilots' JSON holds `cov` per fit and settles DeepSeek's range in minutes.
- **Noise at fewer uses per step.** Not measured; a 6-seed CPU pilot at the new design answers it.
- **DeepSeek's SP arm** stops at `solve.Unsettled`, as in #176; it is in none of these numbers.
- **The serial chains** in mechanism 3 are my reading of the weight names, not the graph's.

## Reproducing the geometry

Structure: `coord.predicted(coord._config(...))`, `held_reading`, `crossover_reach("width")`, `row_law`,
`mix_atoms` per gated row (Llama 2 s per arm, DeepSeek Engine about 9 min on 4 CPUs). Sections:

```python
import numpy as np

def sections(widths, atoms, decay=0.3):
    """atoms: [(exponent, beta bound)]. (K's section, the decayed family's), at the row's one lack-of-fit df."""
    r = np.array(widths, float) / widths[0]
    u, order = 1 / r, len(widths) - 2
    q = np.linalg.qr(np.stack([u ** k for k in range(order + 1)], axis=1), mode="complete")[0][:, -1]
    curves = np.array([np.ones_like(u)] + [(1 + b * u) ** e for e, bound in atoms for b in np.linspace(0, bound, 2001)])
    plain, decayed = curves @ q / curves[:, -1], (curves * r ** (-2 * decay)) @ q / (curves * r ** (-2 * decay))[:, -1]
    return (plain.min(), plain.max()), (decayed.min(), decayed.max())

k = 1024 * np.pi / 2 / 128        # sign_update_coherence's crossover ratio at 1024 uses per step
print(sections([128, 256, 512, 1024, 2048], [(0.5, k), (1.0, k)]))    # DeepSeek keymask_1 / mix_5
```
