# Referee re-review: fixes of the five must-fix items and the deliverable `kappa_enclosure_gap_2-swarm.md`

New evidence in this directory: `rereview_lean.log` (L3on, L5vec, L6 recompiled, one process), `r1_rope_check.py/.log`
(reference `ld.heads` against my own weights), `r2_cost_check.py/.log` (cost arithmetic of §5).

## 1. The five items

| # | item | status | what remains |
|---|---|---|---|
| 1 | `literal.md` Prop. P(iii) and what rests on it | **FIXED** | one stale citation (edit L1 below) |
| 2 | labelling of Lemma G2 / G2-B | **FIXED** in the deliverable (rows 13–15, §2 hypotheses, §3 OPEN) | two status cells overstate (edits S1, S2) |
| 3 | Lean L3 / L5 / scope | **FIXED** | none |
| 4 | Price display and Z1 | **FIXED** (§1 lines 33–39) | none |
| 5 | hypothesis (h1) in the recursion | **FIXED** (§2 "(in the recursion: check the computed centre)", row 15) | none |

**Item 1, checked.** The corrected (iii) is right. I recounted every bracket of Z: the 1/τ terms a_τ''(φ)⟨∇_aφ, ∇_bφ⟩ are
r_a³r_b³ (φ = γ, key pair), p_up_v r_a²r_b² (φ = γ, query pair), p_u³p_v³ and p_u²p_v² r_c r_d (φ = B), r_ar_br_cr_d
(φ = m, n), p_u²p_v r_c r_d (the norms |D_us|); the regular part has degree ≤ 4 with squares. So degree ≤ 6, cubes only
in the 1/τ part, moments uniform for p < 64/6 and p < 64/3 at a fixed nonsingular C; "E|k|⁻¹²" in (ii) is right and
(ii) still holds. Remaining occurrences of the old numbers: line 285 ("< 64/3, in particular < 16", correct), line 358
(Prop. U3(b): degree ≤ 4 and p < 16 are consequences of the HYPOTHESIS (SB), a different object, correct as a
conditional), line 376 (regular part of degree 4: correct, but it cites "proof of P(ii)", which now says degree ≤ 6).
Independent support for the regular zero that (iv) needs: `t10_literal_p3.log` has γ = 5.6e-17 with a nonzero 1/τ
term at norms² 20.2 and 10.9, inside G at D = 16 (norms² ≥ 4).

**Item 3, checked.** All nine files compile with propext, Classical.choice, Quot.sound; no sorry.
- `taylor_second_order_on`: `HasDerivWithinAt` on `Icc 0 1` for φ and φ', |φ''| ≤ M there; conclusion with the one-sided
  φ'(0). This is what Lemma P delivers (Φ(s) − Φ(0) = ∫₀ˢ of a continuous integrand on [0, 1]). No continuity of φ'' is
  assumed, which is weaker than needed, not stronger.
- `softmax_centered_l1_variance_vec`: real inner-product space, ‖t_j‖ ≤ c. Covers F2 (t = k̃_s, c = 8) and, after
  ‖P v‖ ≤ ‖v‖, F4.
- `L6`: k₃ = 1/4, t₄ = 63/64 give a₀ = 4317/64, a₁ = 1647/8; a₂ = 767/32, a₃ = 407/8; c_QQ ≤ 8.953003;
  `k_pathwise_on_G` is (★K) with R = R₂² ≤ 4 (on G, r ≤ 2, so R₂² = max r_x r_y ≤ 4: right) and gives 4573/4 ρ² + 3294 ρ³;
  `q_pathwise_on_G` is the per-head bracket of (★★) with p_u, p_v ≤ 2 and R = R*² ≤ 4 (right) and gives ρ²(2139/4 +
  3829/4 ρ); the head mean has the same bound; `total_on_G`: 1678 ρ² + 17005/4 ρ³ ≤ 4252 ρ²(1 + ρ). These are the
  constants and the on-G hypotheses of kcalc Theorem 6 and qcalc Q6. L6 is arithmetic only (the README says so).

## 2. The deliverable

### (a) Labels

Correct as they stand: rows 13, 14, 15, 20, 21, 22; §2 heading and proof chain; §3 transport form and U2; §3 OPEN with
U1/U3 UNREFEREED; §5 NUMERICAL; §8 UNREFEREED.

Not correct:
- **Row 19** says "every majorant here has finite moments below order 16 uniformly in C". False for Z2^τ (below 64/6
  only, the very correction of item 1). §4's "every majorant in §2" is right. Edit S1.
- **Rows 17 and 18** are labelled PROVED / REFUTED without the condition they rest on: "not ρ²" and the L^p blow-up
  need a regular zero of a bracket in G, which is NUMERICAL and certified at rows of 2, D = 16 only (literal's
  `singular.log`; my `t10` point independently); the exact surface formula is under H2. §3 says this; the table does
  not. Edit S2.
- **§2 "Sharpenings of θ (PROVED, small)"**: C2 and C5 are proved; "Gain ≤ ~13% on θ" is analysis' unrefereed numerics
  on synthetic matrices. Edit S4.

### (b) G2 / G2-B

Lemma G2 as displayed is OPEN (row 13, §3). G2-B is stated with (h1)–(h3), E2 under λ_min > 0 and α < 1, E3 with no
further hypothesis. Correct.

### (c) Numbers

- **V1\* = 300.32 ρ² + 759.82 ρ³ as a bound of sup_s E Z2: valid.** E(Z2^K + Z2^Q) = E Z2^K + E Z2^Q ≤ ‖Z2^K‖₂ + ‖Z2^Q‖₂
  under every correlation law (Lyapunov, both nonnegative), and the two L² bounds do not depend on the law;
  242.84 + 57.48 and 654.11 + 105.71. It is not the smallest closed form (L¹ norms would be smaller).
- c2 = 4252, a₀, a₁, a₂, a₃, c_QQ, 1678 / 4251.25: right (L6).
- Price display and Z1 (§1): right, and the smaller Z1' is valid.
- **Proof chain step 1 misquotes my statistics.** "pathwise d²/ds² against E h, PD and three singular C, rms z
  0.69–1.51": the pathwise d²/ds² test is on a PD segment only (rms z 0.76); at the three singular endpoints (and on a
  PD segment, rms 1.04) the test is the integrated identity of step 2. Edit S3.
- Step 3, 4, 5 figures (3.8e-14; 550 ascents, largest 1.0000000000; 0.585 / 0.634): as in `verdict.md`.
- §2 "How loose" and §5 excess table: every entry agrees with `refnum.md` §3, §6, §6a; I recomputed V1* (1.6216e-4,
  3.6513e-4, 8.7104e-4) and the closed-form excess (0.294 / 3.32, 0.277 / 4.91, 0.345 / 8.90). N thresholds agree
  with `costmodel_phase2.log` (1.99e7 / 2.40e7; 1.47e5 / 1.39e5; 5.75e6 / 5.83e9); 4.6e7 and α* = 7.886e-3 are right;
  21240 × 0.74 s = 4.37 h; 0.05 ρ / E Z1 (cross) = 1.50, 1.48, 1.74.
- **§5 (ii) is not consistent with its own formula** (`r2_cost_check.log`). With L = ln(4e7) = 17.50 and the proved
  range B = 1678 ρ² + 4251 ρ³, 7BL/(3(N − 1)) ≤ 0.1 E Z1 gives, layers 1–3: cross block N ≥ 1.5e4, 2.2e4, 4.1e4;
  within rows N ≥ 1.3e3, 1.3e3, 1.6e3. Counting the ½ with which Z2 enters z (refnum's convention): 7.6e3, 1.1e4,
  2.0e4 and 670, 630, 790. So "10⁴–10⁵" overstates the upper end and "within rows a few hundred suffice" is wrong
  (that was refnum's figure for a range of 300 ρ²). Edit S5.

### (d) The RoPE claim: CONFIRMED

`torch_ops.rope(x, lead)` takes T = x.shape[1] and broadcasts the angles as (1, T, 1, …, d/2). `ld.heads` passes
[g, row, pos, h, channel], so dim 1 is the row: row 0 is not rotated, row 1 is rotated by the angle of position 1 at
every position, the same for q and k, which cancels in the scores. `r1_rope_check.log`: max|A_ld − A(no RoPE)| =
5.0e-16, max|A_ld − A(RoPE by position)| = 0.46, cos of the applied angle = 1 on row 0 and cos 1 = 0.540302 on row 1 at
positions 0, 1, 5, 31. `ld.lipschitz_bound` rotates back by position (its reshape puts the position on dim 1), so the
reference Z was inconsistent with its own forward map. But the citation in §5 is wrong: `validate_zsampler.log` does
not show "equals the no-RoPE weights to 7e-16"; it shows A_ld differing from position-RoPE weights by 0.52 and the
patched `ld_rope.heads` agreeing to 5.0e-16. Edit S6. I did not rerun the recursion (the 1.5e-3–2.8e-3 shifts are
`rope_effect.log`, read only).

### (e) §7 and prose

§7 is fair but incomplete: add analysis' numerics (`toy_price`, the χ² size study behind "≤ 13%"), that my Monte Carlo
for step 1 is at T = 4, D = 12, H = 2, and that no regular zero in G was exhibited at D = 64. Edit S7.
§8.1 "which is exactly §2's Z2 with the closed-form V1\*": the scout says "D²Att over the tube = gap 2's Z2 in two
directions", i.e. after polarisation and the chain rule through N, not written out; and "the cross-block range terms
(62% of the radius)": 62% is all range terms, the cross block's are 58%. Edit S8. "Two corrections" lists three. Row 16
"constant ∝ λ_min^{-1/2}": proved is "at least" (U2); the pathwise constant on G_Λ grows faster. Edit S9.
Length is acceptable; no other overclaim found.

## 3. Required edits

Must (a false or misquoted statement in the deliverable):

- **S1**, swarm row 19: replace "every majorant here has finite moments below order 16 uniformly in C" by "every
  majorant of §2 has finite moments below order 16 uniformly in C (Z2^T below 64/3, the smoothed Z2^τ below 64/6)".
- **S2**, swarm rows 17 and 18: append to row 17 "; 'not ρ²' given a regular zero of a bracket in G (NUMERICAL, rows of
  2, D = 16)"; append to row 18 "; exact surface formula under H2, L^p blow-up given a regular zero in G (NUMERICAL at
  reduced size)".
- **S3**, swarm §2 proof chain 1: replace the referee sentence by "Referee (T = 4, D = 12, H = 2): pathwise d²/ds²
  against E h on a PD segment, rms z 0.76; the integrated identity of step 2 on a PD segment, rms z 1.04, and on
  three segments with a singular endpoint, rms z 1.51, 0.97, 0.69; wrong alternatives rejected at rms 2.4–96."
- **S5**, swarm §5 (ii): replace "so a Maurer–Pontil range term below 10% of the cross-block first order needs of order
  10⁴–10⁵ samples per layer (refnum's 3600 assumed a range of 300 ρ²). Within rows a few hundred suffice." by "so a
  Maurer–Pontil range term ½·7BL/(3(N−1)) below 10% of the first order needs N ≥ 7.6e3, 1.1e4, 2.0e4 samples in the
  cross block at layers 1–3 (45–68 h at layer 3) and 630–790 within rows (refnum's 3600 and 140 assumed a range of
  300 ρ²); without the ½, twice as many."
- **S6**, swarm §5 first correction: replace "(`validate_zsampler.log`: its A equals the no-RoPE weights to 7e-16)" by
  "(`referee/r1_rope_check.log`: its A equals the no-RoPE weights to 5.0e-16 and differs from position-RoPE weights by
  0.46; `refnum/validate_zsampler.log`: 0.52 against the position-RoPE sampler)"; and "Two corrections" → "Three
  remarks on the reference run" (or move the gap-1 bullet). The same sentence in `refnum.md` §0.3 needs the same fix.

Should:

- **S4**, swarm §2 Sharpenings: "Gain ≤ ~13% on θ" → "Gain ≤ ~13% on θ on synthetic C^ (NUMERICAL, not refereed)".
- **S7**, swarm §7: add "analysis' `toy_price` and χ² size study"; "the referee's Monte Carlo for step 1 is at T = 4,
  D = 12, H = 2"; "a regular zero of a bracket in G at D = 64".
- **S8**, swarm §8.1: "which is exactly §2's Z2 with the closed-form V1*" → "for which §2's Z2 with V1* is the
  ingredient (two directions by polarisation, chain rule through N; not written out)"; "the cross-block range terms
  (62% of the radius)" → "the range terms (62% of the radius, 58% from the cross block)".
- **S9**, swarm row 16: "constant ∝ λ_min^{-1/2}" → "constants grow at least like λ_min^{-1/2}".
- **L1**, `literal.md` line 376: "proof of P(ii)" → "proof of P(iii), regular part".

## 4. New must-fix

None beyond S1, S2, S3, S5, S6. No mathematical error was found in the fixes; G2-B, its constants and the Lean
statements stand.
