## Referee report on S3 (width-transfer test design)

Work dir: `<scratch>/work3/REF_S3/` holds `ref.py` and `ref.out` (seed 31337, numpy, 1 thread). I made no repo edits. `plan.cost_table` was run read-only.

### Verdict per claim

| claim | verdict | my number / corrected statement |
|---|---|---|
| Gate description (a = (−.3,−.1,.1,.3); shares .006/.024/.015/.005; τ = 1/12; LOOKS 8/16/24/40; SPENDING 1/3/6/10 twentieths; r = 0.3 from `CALIBRATION_LAWS["cubic"]`, L = 1+2x²+cubic, sd 0.3, κh² = 1) | CONFIRMED | Flag: `verdicts.DRIFT_LOOKS = look_schedule(24, 96)` and `drift_look` are a second look schedule that plan does not use. Plan uses its own LOOKS. |
| Costs (0.0152/0.0354/0.0651/0.165 GPU-h; whole plan 558; dense 176) | CONFIRMED | 0.01515/0.03540/0.06514/0.16499. Scan: 0.561 GPU-h per class-seed, 192 runs = 13.5 GPU-h. |
| T1 | CONFIRMED, in M | 500 random H: error 1e-8 (numerical argmin) or exact. |
| T2 | CORRECTED (wording) | The maths holds: eigenvalues 0.17 and 5.83, w = (−½, 3/2), drifts +0.125 and −0.375. "Holds for all δ iff H1 ≥ 0" is right. But PROTOCOL l.209 labels the rule "the stated reading … not a theorem". So say "the stated reading fails in M unless H1 ≥ 0", not "is false". It also matters beyond the interval: SP's gated "falls" is predicted from the signs of δ_p, and with a negative w_c it can have the wrong sign. |
| T3 | CORRECTED | Cost x²δᵀHδ/2 holds only if the proxy's class lrs sit on the base line (e = 0). With e = (½, −½) on the same H, the increment at x = 3 is 1.31, not 0.5625. The cross term is x·eᵀHδ. |
| T4/T5 | CONFIRMED, in M; one claim CORRECTED | T4 error 1.7e-14; T5 error 2.7e-15. Corrected: δ̂_c reads (Hδ)_c/H_cc, not δ_c. On their H, δ = (0, ¼) reads −0.5 on class 1, which has no error. "δ̂ = δ_c whatever w_c" holds only for errors supported on c alone, or a block-diagonal H. |
| T6 | CONFIRMED, in M | error 8e-13. The equivalent step a = d·x varies with width. |
| T7 | CORRECTED | Base: R_k ≤ κh²/8 ⟺ \|m*_k − m*_0\| ≤ h/2 holds in M. It equals \|θ\| ≤ τ only for linear drift. It bounds regret against the exact proxy optimum, not against the transferred grid point, which is already up to h/2 off (up to 4Δ total). Per class: the own-optimum moves by (Hδ)_c/H_cc, not δ_c. "τ is also the margin in exponent units" is a definition (each class gets its own Δ_c = κ_c h²/8 on a grid nobody tuned), not a consequence. Label it as the chosen margin. |
| T8 | CORRECTED (material) | The proof is right, but its hypothesis is "L_n(m, c) − L*_n width-free everywhere". That is stronger than the null the gate tests (optimum location width-free). Counterexample from the protocol's own registered law: `_cubic(1)` has the optimum fixed at 0 at every width, but cubic coefficients (0.8, 0, −0.8, 0.4) by width. A full-weight class scanned at a = 1 reads b = −0.2, δ̂ = −0.05, t ≈ 8 at n = 16, so the trend test rejects with certainty under zero drift. Second counterexample (simulation): δ = 0, class curvature ×2^(−0.15x) (CPU data show 0.18 → 0.13 over two doublings), centre offset e_c = 1 octave. Trend rejected 1.000, within-τ 0.000, δ̂ = +0.104. At e = 0.5: trend 1.000, δ̂ = +0.052. |
| T9 | CONFIRMED as a tautology in M | Also, M's own condition φ → const makes the pair separable in principle; they are just not separable on 256–2048 without a rate. "Token-resolution finite size depends on V/n; an exponent error does not" is [heuristic], not part of a proof. |
| se(δ̂_c) = 0.079 r/(a w_c √n) | CORRECTED | This is the se of b̄/κ_c with κ_c known, at δ = 0. Correct form: se ≈ σ√(0.1/a² + 1.5δ²/a⁴)/(κ_c√n), and κ_c/κ = H_cc/κ, which is not w_c unless H is diagonal. Simulation at δ = ¼, a = 1: sd 0.097 against 0.059 predicted (n 16, w 0.1); 0.063 against 0.042 (n 8, w 0.2). At n 8, w 0.1 the ratio is heavy-tailed (sd 1.86). The Fieller tests are unaffected. |
| (i) Current gate, idealised, 3-pt, r 0.3, n 40, θ 0.0625 | CONFIRMED | Mine 0.532 ± 0.009 (theirs 0.530). Size at τ: 0.061 (theirs 0.051). θ = 0: 1.000. 7-pt: 1.000. "Upper bound on the shipped gate's power" is [heuristic]; the shipped gate was not simulated. |
| (ii) Trend power δ ¼, a 1, r 0.3, n 8, w 0.1 | CONFIRMED | Mine 0.724 (closed form 0.725; theirs 0.734). n 16: 0.978 (theirs 0.973). Size 0.047/0.051. |
| (iii) Fieller equivalence size at δ = ±τ | CONFIRMED with an addition | 0.044–0.054 where power is non-trivial (w ≥ 0.2–0.3). At w 0.1, n 8: 0.004–0.007, i.e. conservative because it has no power. |
| Noise bracket r ∈ [0.003, 0.28] | [heuristic], fragile | The arithmetic checks. The top end assumes σ falls at least ×½. Init × lr interaction is moved into ν, not σ. The CPU κ comes from 2 seeds whose curvatures differ 2.7× (0.097 vs 0.263), so r_CPU itself is ±2×. "No reduction" (r 0.2–0.6) is not excluded. |

### Attacks (item 4)
- **(a) Step = 1 octave.** NUM gain shares (CPU, w64, 3 seeds): H 0.62–0.67, R 0.26–0.31. So a +1 scan of the head or the hidden class is close to +1 octave of base lr, near the divergence side of an asymmetric curve. The central difference g carries an L'''a²/6 term, and that term trending with width breaks the null (T8 above). The pilot rule handles only seed 2. A divergence in a later seed becomes "undetermined", and that censoring is correlated with the alternative: a too-large exponent diverges more at width.
- **(b) P3, top-16 corpus.** Mapping 72% of the mass to one "other" token changes the input law. Block 0's wq/wk/wv read at most 17 distinct vectors, so their crossover fan is capped near 17. The rounds' suspect behaviour (non-collapse, fans 40–2600) cannot occur. What is "right" for token-input readers' exponents depends on token exposure, so an exponent error can itself depend on the task. A shrinking trend can also come from a vanishing H_cc (flat class) or changed cross terms (T5). "Same δ̂" is accepted from non-significance: no margin, no level. Conclusion: "trend shrinks at K = 16 ⇒ finite size" is not justified. At most "consistent with".
- **(c) Pooling.** Pooled δ̂ is the curvature-weighted mean of δ inside the class. In NUM (w64, 1 seed), Q0 (block-0 wq/wk/wv) has cross-curvature share 0.06 (EMA) / 0.044 (raw), against a hidden class around 0.35. A ¼ error on Q0 alone reads about 0.04 < τ, so it is invisible. Opposite-signed errors inside one class cancel, which is T3 at class level.
- **(d) Multiplicity.** The P4 claim "gatekeeping, no extra level" is wrong when several sub-classes are tested: split α among them. The stopping rule on "within" leaves the trend test at a ¼ share. The table has no row for "trend shown and within τ" (both can hold). The P3 contrast has no level.
- **(e) If proxy r̂ > 0.3:** the design has no rule. Register a pre-scan rule keyed on phase-P r̂ (seeds or step), decided before any scan loss is read.
- **(f) Weight floor.** NUM first-order gain shares: E 0.005, G 0.005, Q0 0.016–0.020, M0 0.036–0.041. The "token readers + gains" class (≈0.01) sits far below the equivalence floor (0.09–0.26) and near or below the trend floor (0.024–0.072). P2 will return "undetermined" for it. These are CPU-shape data only, not the demo shape.

### Must-fix before registration
1. Replace the trend-in-g statistic with a curvature-invariant location statistic. Read the conditional optimum c*_c per width from a symmetric scan of ≥ 5 points with a cubic term, or use a linear Fieller form of "g_k + c·k_k = 0 for a common c". Alternatively re-centre each class at its proxy optimum (the ARM_D_SCAN machinery exists). State the null as "class optimum location width-free".
2. Use H_cc/κ, not w_c, in every power and floor statement. Fix the se formula. State that δ̂_c reads (Hδ)_c/H_cc.
3. Give block-0 token-input readers their own class, from structure (`role_writes`), not names. Drop or flag the E+G class as below the floor.
4. Register how scan divergences enter (as evidence, not "undetermined"), the r̂ > 0.3 rule, α splitting for P4, and P3's contrast as a test with margin and level, or else as descriptive only.
5. Relabel T7's per-class margin as a chosen definition.

### Statements that must not appear
- "PROTOCOL's rule is false" (say: "the stated reading fails in M unless H1 ≥ 0").
- "[proved]" on T1–T7 and T9 without "in M"; "se(δ̂) = 0.079r/(a w_c√n) [proved]".
- "The null (T8) is unaffected" / "width-free regardless" for the g-trend test.
- "δ̂_c = δ_c whatever w_c".
- "Trend shrinks at K = 16 ⇒ token-resolution finite size".
- "τ is also the margin in exponent units, with no new constant" (as a derived fact).
- "The idealised gate bounds the shipped gate's power from above" (as proved).
- "P4 gatekeeping needs no extra level".
