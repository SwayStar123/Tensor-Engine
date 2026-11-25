# Referee verdict: kappa enclosure gap 2 (final, after the proof audit)

Phase 1 (blind) is `verdict_blind.md`, written before any proof was read; its verdicts are repeated in the column
"blind". Phase 2 read `kcalc/kcalc.md` §2–4, `qcalc/qcalc.md` §2–4, `analysis/analysis.md` and `literal/literal.md` line
by line. Tags: [P] proved or re-derived by me, [N] numerical (script → log in this directory), [R] proof read and
found complete.

## Outcome

- **Theorem G2-B (Taylor form) stands**: split, exact formulas, second-order Price identity (singular correlation
  matrices included), majorants, norm-only bounds, moment constants and the assembled inequality all survive. No
  counterexample in 550 adversarial ascents; every constant I recomputed agrees.
- **Lemma G2 as posed is not proved by anyone** (and not refuted). G2-B replaces it for Theorem 1's purpose.
- **One false statement found**, in `literal.md` Prop. P(iii) (degree and moment order of the smoothed Price
  functional); it does not affect G2-B or Prop. P(ii).
- Two Lean statements do not match their use (L3, L5); nothing in Lean covers the analytic core.
- The bound is valid but loose by one to three orders of magnitude against the true remainder.

## Table

| # | claim | blind | final | what the proof audit added |
|---|---|---|---|---|
| 1 | split h = (1/H)Σ_h(h^K_h + h^Q_h); exact `h_K`, `h_Q` (kcalc Thm 4; qcalc Q0, Q3, Q4) | SURVIVES [N] | SURVIVES [N, R] | Lemma 1 (partition induction), Lemma 2, Prop. 3, Thm 4: steps check; printed c_a and the family signs match `kcalc._row`. Q0–Q4 check. The proof of record for the formulas is still the oracle agreement (3.8e-14) |
| 2 | j = L F(C) + F(δ) = Price form | SURVIVES with a reading [N] | same | only the k-same term carries its u↔v copy; the problem's display read literally (all four exchanged) is off by a relative 1.0 |
| A | Lemma M0, R, P, Cor. P2 (C² of Φ, Φ'' = E h; singular C allowed; 2 < d, 4 < d) | SURVIVES [N, P sketch] | SURVIVES [R, N] | Step 0 (Vitali), Step 1 (PD, then C_s + ηI), Step 2 (cut-off; domination by V with exponents m + 1_b + 1_b', sup_r E V < ∞ by M0 under (I)) are complete. PD is not used; unit diagonal is (marginals N(0, I_d)). Class H(𝓜₁) for L_ΔF follows from Lemma R. My Monte Carlo at three singular C₀ (pooled rms z 1.11 over 21 entries) is the only test at perfect correlation |
| T | Theorem T | SURVIVES [P] | SURVIVES [R] | — |
| C1 | χ² formula and transfer | SURVIVES [P, N] | SURVIVES [R] | — |
| C2 | α', β sharpening | SURVIVES [P] | SURVIVES [R] | my blind remark "needs β < 1" was unnecessary (β ≤ α' ≤ α < 1) |
| C3, C4 | packing bound, variance form (not in my blind list) | — | SURVIVES [R] (C3 by convexity of −ln(1−x), read only) | no numerics |
| C5 | Hölder form | SURVIVES [P] | SURVIVES [R] | KL ≤ (R/4)α'²/(1−β)² checked |
| D | moment table, D1–D3 | SURVIVES [N, P] | SURVIVES [R] | D2's explicit constant re-derived |
| D4 | orders 16 / 32 for majorants | SURVIVES [P] | SURVIVES [R] | kcalc Remark 7.1 (listed OPEN) is closed by the one-line argument of `verdict_blind.md` (at C = 11ᵀ, Z2^K ≥ one nonnegative term = \|k\|⁻⁴ × a(directions)) |
| K5 | kcalc Thm 5 (majorant) | SURVIVES [N] | SURVIVES [R, N] | proof = termwise absolute values of a sum-of-products form; `_row/_dir/_sym` with `absolute=True` is that form (every sign +, (2.3) → \|G\| + \|N\|\|N\|, tr → \|tr\|). Max ratio over 550 ascents 0.9957 |
| Q5 | qcalc Q5 (majorant, per head and family) | SURVIVES [N] | SURVIVES [R, N] | each term of (C) carries exactly one C-linear factor; F6, F8 give the widenings. Max ratios QQ 0.99992, QK 0.908, Qδ 1.0000000000 |
| K6 | (★K), a₀ = 4317/64, a₁ = 205.875; on G 1143.25ρ² + 3294ρ³ | SURVIVES [P, N] | SURVIVES [P, R, N] | their table (2c₄(1+2ρ) + (31 + 14k₃ + t₄)(1+4ρ)) is the count I made blind; (H1) proof (f ≤ (3/2)\|cos θ\| + (1 − ¾cos²θ)^{½} ≤ 2) is a different route to my k₃. Max Z2^K/bound 0.585 on all of Ω |
| Q6 | (★★), a₂ = 23.96875, a₃ = 50.875, c_QQ ≤ 8.953003; on G ρ²(534.75 + 957.25ρ) | SURVIVES [P, N] | SURVIVES [P, R, N] | their table equals my blind count line by line. Max Z2^Q/bound 0.634 |
| K7, Q7 | 242.84 / 654.11; 57.48 / 105.71 | SURVIVES [N, P] | SURVIVES [R] | 7(b) (Anderson) is correct |
| E1, E2 | assembled bounds | SURVIVES [P, N] | SURVIVES [R] | — |
| E3 | S ≤ V1*, no θ, no λ_min, no α | SURVIVES; (h1) to be certified | same | analysis states "for every Ĉ satisfying (h1)"; the recursion corollary should say that Ĉ PSD with unit diagonal is a checked property of the computed centre |
| G2 | "Lemma G2 settled" | NARROWED | NARROWED | analysis and literal both label the literal G2 OPEN; the summary handed to the referee ("Lemma G2 to settle", "Theorem G2-B") must not be reported as a proof of the lemma |
| Lean | L1–L5, L1m | compile; L3, L5 do not match the use | same | — |
| L-g | Lemma g, 2/√3 sharp | SURVIVES [P] | SURVIVES [P, R, N] | 1.154700538379 attained in dimension 2, 3, 8 |
| L-U2 | no Ĉ-independent constant for transport-type bounds | SURVIVES [P] | SURVIVES [P, R] | U2(b) (lower bound for any velocity field) is correct |
| L-T | Theorem T (transport form), Lemma C, C', M, D, constants on G | SURVIVES in structure; constants [N] pending | SURVIVES [R, P, N] | Prop. C' (a.e. path stays in U; Rademacher + Fubini) and Lemma D (all four terms, both roles) re-added line by line: 8 + 4c_g/κ + ρ(12 + 12c_g/κ) and 8 + 4/κ + ρ(12 + 12/κ) are right; on G 106.62 + 143.86ρ and 13.29 + 17.79ρ. [N] Lemma D ratio ≤ 0.145 on RANDOM draws only (no ascent) |
| L-P | Prop. P (smoothing) | UNVERIFIED (logic only) | **(i), (ii), (iv) SURVIVE [R]; (iii) FAILS as stated** | see must-fix 1 |
| L-open | literal G2 OPEN | not decided | not decided | U1 and U3 are correct conditional statements; I have no argument either way |

## Must-fix

1. **`literal.md` Prop. P(iii) is false as stated, and the sentences that rest on it.** Claimed: Z2^τ ≤
   ρ²(1+ρ)(c₁ + c₂/τ)Π with Π "of degree 4 in the inverse norms with at most the square of each", "so E(Z2^τ)^p < ∞
   for p < 16"; repeated in the status table ("< 16 (Price, fixed τ)") and in "Moment orders". The chain-rule term
   ½a_τ''(γ)ψ·2Δ_ab⟨∇_{k_a}γ, ∇_{k_b}γ⟩ has ∇_{k_a}γ ~ r_a²r_b and ∇_{k_b}γ ~ r_ar_b², i.e. r_a³r_b³/τ: degree 6 with the
   cube of each. Counterexample `t10_literal_p3.log` (rows of 2, D = 16, entry (1,1), a zero of γ): scaling
   k₀, k₁ by c = ½, ¼, ⅛ multiplies τ|L_ΔZ^τ| by 64.00, 4096.00, 262144.00 = c⁻⁶ exactly, for τ = 1e-3 and 1e-4; a
   degree-4 Π allows at most c⁻⁴. Corrected statement: Π of degree ≤ 6, at most the cube of each vector in the 1/τ
   part; moments finite uniformly in C for p < 64/6 (and for a fixed nonsingular C for p < 64/3). P(ii) is not
   affected (it needs order 2: 12 < 64, also in Lemma R's L² hypotheses, where "E|k|⁻⁸" should read "E|k|⁻¹²"); nor
   are the on-G statements (ρτ + ρ²/τ, exponent 3/2).
2. **Labelling.** The deliverable must say: Lemma G2 as displayed (left side E_{C_s}Z(e; X, Ĉ)) is OPEN; proved are
   (a) Theorem G2-B, which bounds |Att(C') − Att(Ĉ)| and sup_s|J(C_s)[Δ]| and is what Theorem 1 uses, and (b) the
   literal display with Z2 = Z2^T (contains Ĉ⁻¹X, no Ĉ-independent constant) or Z2 = gap_τ + Z2^τ (order ρ^{3/2}).
3. **Lean.** L3 (`taylor_second_order`) assumes `ContDiff ℝ 2 phi` on ℝ and uses `deriv phi 0`; Φ is defined only where
   C_s is PSD (in general only on [0, 1]; e.g. C' singular). Restate with `ContDiffOn ℝ 2 phi (Icc 0 1)` and
   `derivWithin`, or add the C² extension. L5 (`softmax_centered_l1_variance`) is scalar-valued while F2/F4 use
   vectors in R^D: state it for an inner-product space. The README's "nothing is open" should list what is not
   formalised: Price to second order, the exact formulas, K5/Q5, K6/Q6, the moments, the Gaussian χ² identity.
4. **Price display of the problem statement.** "+ the same with u and v exchanged" holds for the k-same term only
   (`t1_split.log`: relative error 1.0 if applied to all four). Say so wherever j or Z1 is defined. Z1 (both copies
   of all four terms) remains a valid majorant of |j|; Z1' = T1 + T2 + T3 + T4(u,v) + T4(v,u) is valid and smaller.
5. **Hypothesis (h1) in the recursion corollary.** "No λ_min" in E3 does not mean "no positivity": K6, Q6, F3 and the
   sampler need Ĉ PSD with unit diagonal. State it as a checked property of the computed centre.

Not errors, worth recording next to the result:
- Looseness (`t6_assembled_*.log`, T = 4, D = 12; entries where the remainder is resolved above its Monte Carlo
  error): S/2 is 250–2000 times the true remainder |Att(C') − Att(Ĉ) − J(Ĉ)[Δ]| for Z2[rho, fast] and 35–600 times for
  Z2[entry, tight] (ρ = 0.66 and ρ = 1.02); ½ sup_s E|h| is within 1.2–7 of it. S/2 relative to the first-order E Z1:
  7–18 % at ρ = 0.038, 18–44 % at ρ = 0.081 (constant radii), above 100 % at ρ ≥ 0.66. E Z2 is almost all Z2^K, and
  kcalc's own `slack.log` (not reproduced) attributes 76–86 % of it to the triangle bound of 2L^kF(Δ). With the
  claimed constants at D = 64, S/2 ≤ 150.2ρ² + 379.9ρ³, below gap 1's first-order 26ρ only for ρ < 0.13.
- `kcalc.path_consts` cites "Theorem 3" (it is Theorem 6); kcalc Cor. 7(a) says "integer p", the table uses real p.

## Evidence index (this directory)

| script → log | content |
|---|---|
| `ref_common.py` | referee's oracle (own RoPE, forward map, exact L_δ by nested jets) |
| `t1_split.py` → `.log` | oracle validation; split and exact formulas (11 cases); Price form of j |
| `t2_price2.py` → `_pdA, _pdB, _same, _cross, _anti.log` | second-order Price identity and Theorem T by Monte Carlo, PD and three singular C₀ |
| `t3_majorant.py` → `_s1, _s2, _s3, _s5.log`; `t3_artifact_check.py` → `.log` | adversarial search on the majorants; the saved candidate `t3_counter_Q_s1_n94.pt` is a rounding artefact (u first in its row: both sides vanish identically, 4.5e-17 against max|h_Q| = 3.0) |
| `t4_normonly.py` → `_s1, _s2, _s3.log` | lemma-level inequalities and Z2/norm-only bound on all of Ω |
| `t5_moments.py` → `.log` | moment table, 242.84/654.11, 57.48/105.71, P(χ²₆₄ < 16), χ² product formula, M0 |
| `t6_assembled.py` → `_far, _near, _sing, _const.log`; `t6_const_diag.py` → `.log` | assembled inequality and its slack. The first `const` run (`_const_run1.log`) printed "all entries: False": the only failing entry was (2,2), a first position of a row, where F_uu = 1 identically, the bound is exactly 0 and the computed increment is 1.1e-16; rerun with a 1e-12 rounding floor and per-entry report: all entries hold (`_const.log`) |
| `t8_lean_recompile.log` | six Lean files recompiled, standard axioms, no sorry |
| `t9_literal.py` → `.log` | L-g, L-U2, L-T (pointwise bound, transport identity, Lemma D, bound on G) |
| `t10_literal_p3.py` → `.log` | counterexample to the degree claimed in Prop. P(iii) |

## Not verified

- Everything at the reference size (T = 64, D = 64, H = 4): the majorants and exact formulas were tested for r ≤ 4,
  D ≤ 16, H ≤ 3; they are pointwise identities and termwise bounds in T and D, and the proofs do not use the size.
- Other workers' numerical tables (kcalc `sizes`, `slack`; qcalc `typical`, `cost`; literal §4.2–4.4, including the
  reference operating points and the λ_min → 0 evidence; analysis `toy_price`, `chi2_check` sizes): not reproduced.
- (A) at d ≤ 8: my tests use D = 12; the thresholds 2 < d, 4 < d are from the proof only.
- Lemma D of `literal.md`: proof read and re-added; numerics on random draws only.
- `literal.md` Prop. P(iii) constants c₁, c₂ (existence only), Lemma S(d) and hypothesis H2, Prop. U3's (SB).
- C3 (packing): read, no numerics. kcalc Cor. 7(b): no numerics.
- Whether |h| itself (not the majorant) loses its 16th moment at perfect correlation: open, not needed.
- The literal Lemma G2: neither proved nor refuted.

Note on process: all runs were sequential, one process at a time, after an early stretch (before the interruption) in
which two single-thread processes of mine overlapped; none exceeded 1 GB.
