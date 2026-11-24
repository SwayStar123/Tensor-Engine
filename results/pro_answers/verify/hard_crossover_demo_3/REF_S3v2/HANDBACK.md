## Referee report on S3 v2 (class-location test)

Work dir: `<scratch>/work3/REF_S3v2/`. It holds `ref.py` (my own reimplementation, about 100 lines), `ref.out`, `ref2.py` and `ref2.out`. Seeds 424242 and 7, 3000 reps per cell, numpy, 1 thread. I made no repo edits.

### 1. Statistic and must-fixes

Must-fixes 1, 2, 3 and 5 are resolved. Must-fix 4 is only partly resolved (see item 2).

My reimplementation agrees with theirs on every cell they report:

| case | mine (trend / within / shift) | theirs |
|---|---|---|
| (i) cubic law, n 16 | 0.017 / 1.000 / +0.000 | 0.014 |
| (i) cubic law, n 40 | 0.014 / 1.000 | 0.019 |
| (ii) curvature ×2^(−0.15x), offset 0.5 | 0.015 / 1.000 / 0.000 | 0.016 |
| (ii) same, offset 1.0 | 0.014 / 1.000 | 0.016 |
| power cell (r .1, n 16, s .05, d 1, loc ¼) | 0.984, θ̂ −0.249, sd 0.047 | 0.987, sd 0.050 |

**(iii) Shapes beyond cubic.** Size control fails. In every cell below the true optimum is fixed at 0 at every width, so any trend is a false rejection.

| shape (r 0.1, n 16 unless stated) | trend rate | reported shift |
|---|---|---|
| one-sided quartic, growing ×2^(0.5x), s 0.3 | 0.12–0.32 | +0.009 to +0.011 |
| exp wall on the high side, strength ×2^(0.5x), s 0.3 | 0.04–0.11 | about +0.008 |
| same wall, strength ×2^(1.0x), s 0.3 | 0.35–0.69 | about +0.017 |
| same wall, ×2^(1.0x), d = 2 (scan ±4) | 1.000 | +0.035 |
| s 0.05, d 2 | 0.05–0.30 | |
| low-side plateau | 0.02–0.03 | |

- The biases are small: at most 0.035 octaves per doubling, under τ. But where curvature is high the se is about 0.003–0.006, so the trend test rejects anyway.
- The two-sided "trend" claim at 0.05/C is therefore not size-controlled for H and R.
- Corrected rule: a class FAILs only on a minimum-effect test, |θ_c| > τ, one-sided at 0.05/C. The zero-trend test is descriptive only. The stopping rule must also stop only on "within" or "beyond τ". As written, "stop when trend holds" can halt at look 1 with a biased 0.017 shift reading "trend, not within".
- P4's trigger ("trend shown") needs the same fix.

**Edge behaviour under the null.**
- At s 0.02, r 0.3, n 16: located 0.003, and some width's fitted minimum falls outside the scan in 0.053 of runs.
- At s 0.05, r 0.3: located 0.857.
- Their table is right on this. But see item 2 on "beyond range".

### 2. Rules: problems

**a. Fisher divergence test.**
- It counts the two upper points per seed as 2n independent trials. Divergence at +1 and +2 for the same seed is strongly correlated, so the test is anticonservative.
- Fix: one indicator per seed (any upper point diverged), giving n trials.
- Power is low for gradual edge moves. At p 0.25 → 0.5: rejection 0.06 / 0.22 / 0.40 / 0.72 at n 8 / 16 / 24 / 40.
- An edge that moves down at finite width with every rule right (finite size) gives FAIL. That case is missing from the "not separable" list. Add it, or read the outcome as "edge moved: exponent error or finite size".
- The look at which the test runs is unspecified, and the design stops early. Fix it at the final look.

**b. Diverged runs.**
- "A diverged run is a missing value" contradicts "seeds with a diverged run are dropped".
- If +2 diverges for every seed (likely for H, item 3), all seeds are dropped.
- "Within needs every run finite" is then unreachable.
- Fix: per class, register the point set from the proxy pre-scan as the points finite for every PROXY_SEED. Divergence of one of those points at a wider width is the evidence. "Within" needs those points finite.

**c. "Beyond range" conflicts with the guard.**
- The guard makes an off-scan minimum "not located", which means no statement. Rule 5 makes it "beyond range", which means FAIL.
- A flat class (Q0 at low s) then FAILs from noise, and this rule has no level.
- Extending only at some widths also changes the cubic's design per width, which biases θ under beyond-cubic shape.
- Fix: "beyond range" needs curvature shown and a monotone slope significant at the edge. Use the same extended design at every width.

**d. Familywise error.** The claim "trend familywise 0.05" holds only in cubic M, and then at 0.017 against a worst simulated 0.033. False-FAIL sources:
- P1's gate
- the trend test, per class
- Fisher, 3 × 0.005 (anticonservative)
- beyond range (no level)
- the d = 2 misfit check

Corrected statement: false-FAIL ≤ about 0.10 at best, and uncontrolled under beyond-cubic shape change until the minimum-effect fix in item 1.

### 3. Feasibility

**Centring.**
- `sim_v2.py` never re-centres. It always scans around 0, and centring exists only in prose. `plan.arm_d_config` builds proxy-width configs only.
- The registered pseudocode must state the centre: centre_k(c) = base*_256 · rule_c(n_k) · 2^{c0_c}, with base* the phase-P proxy optimum (not width k's own optimum), and group_lr as a multiplier on the engine's rule at width k.
- With that centre, the transferred centres follow the engine's rule. Otherwise P1's drift leaks in.

**Interior minimum.**
- With the base optimum about 1–1.5 octaves below divergence and H carrying about 0.65 of the gain, a head-only ×4 is likely at or past divergence. A located interior minimum over ±2 is doubtful for H and plausible for R.
- d = 2 (×16 up) is implausible for H and R, and also doubtful for Q0. The rule's d = 2 escape will mostly fail, so at r = 0.3 Q0 is "not powered".
- Register an asymmetric scan per class (e.g. u ∈ {−3, −2, −1, 0, +1}) chosen from the pre-scan.

### 4. Cost

- Per-run costs sum to 0.2807 GPU-h. Four new points give 1.123 GPU-h per class-seed; R and H at 8 seeds give 17.96; Q0 gives 8.98–44.91; the pre-scan gives 0.547. Their figures check.
- But the centre at the class's proxy optimum, rounded to half an octave, generally does not coincide with a W2 run. That makes 5 points, 1.40 GPU-h per class-seed, and a total of **34.2–79.1 GPU-h (6–14% of 558)**.
- Extension rounds and the ±4 proxy check are not costed.

### 5. "No control at this budget separates"

The substance is justified. The wording should say what blocks each control: a premise, not only the budget.
- **Planted ±¼ on Q0:** tautological. The statistic locates the optimum in absolute lr, so planting only moves the scan points. It checks interpolation (do it in simulation, free) and separates nothing. Planted on R, it measures H_{Q0,R}/H_{Q0,Q0}, which is useful only for the "which class" question.
- **SP arm, same Q0 scan:** both hypotheses predict the same absolute optimum up to cross terms from SP's other classes. It does not separate.
- **Vocabulary subsample, two K values:** affordable. Q0 at s 0.05 costs about 40 GPU-h at r 0.1, d 1 (2 × 18 seeds), or about 85 GPU-h at r 0.3, d 2. But it rests on the premise that an exponent error does not depend on K. That premise was refuted for token readers in round 1's referee.
- **The missed one, analysis-only:** predict the finite-size curve from the given step factor √(1+h/n), i.e. c*_k = −½log2(1+h/n_k) [heuristic]. It costs no runs.
  - Predicted slope: 0.030 / 0.067 / 0.153 / 0.287 at h = 40 / 100 / 300 / 1000.
  - Its curvature contrast is ≤ 0.04, below the se, so the shape does not separate.
  - The demo-shape fans for block 0's q/k/v sit at 40–300 and do not settle, so the predicted magnitude spans τ.
- Corrected statement: "Separation needs either K-independence of the exponent error or h at the demo shape fixed to within a factor of about 2; neither is available, so finite size and an exponent error stay inseparable for Q0."

### Statements that must not appear
- "Trend claims hold familywise at 0.05" (without "in cubic M", and with divergence and beyond-range left out).
- "Invariance … higher-order shape biases it as it does the shipped gate" as a reassurance. The bias is small but significant at high s.
- "Total 27.5–63.5 GPU-h" (use 34.2–79.1 unless the centre is on the W2 grid).
- "Within needs every run finite" together with a ±2 or ±4 octave scan on H.
- "No control at this budget separates" without naming the blocking premise.
