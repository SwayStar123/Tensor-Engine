# Moment-calculus census 2 (slice2: 355 claims)

Census worker output. Source: `results/research/moment_calculus/slice2.json` (355 claims, master c2b094b). Classification is by hand (each claim's `lean` and `statement` read; the index is `scratch/cls2.py`); proof spans and line counts are measured by `scratch/spans2.py`, `scratch/build2.py`. Nothing in the repo outside `results/research/moment_calculus/` was touched; no Lean was built.

## 0. Conventions (read first)

- **KIND** is the TAXONOMY primary kind; secondary kinds are in the TSV. **MD** = MOMENT_DECIDABLE (YES / PART / NO) exactly as defined in TAXONOMY.md. **PROC** = smallest procedure for the decidable part.
- **PROC conventions (my reading of the fixed list).** WICK: exact polynomial-moment equalities, Gaussian (Isserlis) or, for degree <= 4, any law given its stated moments/independence (covariance and independent-atom expansion; this is the same expansion engine with atoms carrying declared 2nd/4th moments). DISTFREE-SOS: Cauchy-Schwarz / Jensen / Minkowski / Kantorovich / Chebyshev-type schemas. `none` for PART claims means the decidable conjunct needs a rule outside the seven (a symmetry-reflection rule for sign-symmetric / exchangeable laws, or a law-domain normaliser for Gaussian linear maps).
- **Pointwise (P1) claims are MD=NO** even when they are real algebra: they contain no expectation. POINTWISE-RCF is recorded only for the 3 fixed-variable real-algebra claims (66, 67, 331); finite sums of symbolic length (Cauchy-Schwarz over `Fin k`, recurrences) are not RCF-decidable and get `none`.
- **S1 (AbsInt obligations)**: PART where the Lean-quantified content has an exact second-moment identity or a moment inequality behind a certificate (E ms of orthogonal sums, Minkowski, Cauchy-Schwarz); but every such obligation is stated beyond N0 along a growing ray with constants hi/lo, so the uniformity half is not decided by moment calculus (compute_not_prove (U)). PART there is therefore an upper bound on what the calculus gives.
- **A1 (limits/rates) is MD=NO throughout.** A moment calculus can supply the finite-width ingredient (e.g. `first_layer_rate`, YES) but never the statement.
- `gaussian_stein` (PART) and `gaussian_regression` (PART) are *schemas over arbitrary f / g*: STEIN is the rule they justify, not a decision of them.
- Proof cost columns are **estimates by line count**: `identity_thm_lines` = lines of the `<name>_identity_holds` declaration (from its `theorem` line to the line before the next top-level declaration; measured by `scratch/spans2.py`); `direct_callee_lines_est` = summed lines of the unique-named theorems/lemmas its body mentions directly, one level only (ESTIMATE, may double count or miss tactic-level `exact?` calls). Shared helpers are NOT attributed, per instructions.

## 1. Per-KIND table (primary kind)

| KIND | claims | MD YES | MD PART | MD NO | PROCEDURE counts (all claims of the kind) |
|---|---:|---:|---:|---:|---|
| G1 | 7 | 4 | 3 | 0 | WICK 7 |
| G2 | 19 | 4 | 5 | 10 | HALFLINE 5, QUAD 4, none 10 |
| G3 | 2 | 1 | 1 | 0 | PAIRKERNEL 2 |
| G4 | 3 | 0 | 3 | 0 | STEIN 3 |
| G5 | 11 | 0 | 3 | 8 | STEIN 1, none 10 |
| N1 | 5 | 0 | 0 | 5 | none 5 |
| D1 | 35 | 11 | 13 | 11 | WICK 11, DISTFREE-SOS 6, QUAD 1, none 17 |
| P1 | 54 | 0 | 0 | 54 | POINTWISE-RCF 3, none 51 |
| A1 | 124 | 0 | 0 | 124 | none 124 |
| R1 | 11 | 0 | 0 | 11 | none 11 |
| S1 | 83 | 0 | 20 | 63 | WICK 9, DISTFREE-SOS 8, QUAD 2, HALFLINE 1, none 63 |
| X1 | 1 | 0 | 0 | 1 | none 1 |
| **all** | **355** | **20** | **48** | **287** | WICK 27, DISTFREE-SOS 14, QUAD 7, HALFLINE 6, STEIN 4, POINTWISE-RCF 3, PAIRKERNEL 2, none 292 |

Kind names: G1 POLY-GAUSS, G2 NONLIN-GAUSS, G3 PAIR-GAUSS, G4 STEIN, G5 GAUSS-STRUCT, N1 NUMERIC, D1 DIST-FREE, P1 POINTWISE, A1 ASYMPTOTIC, R1 RECURSION, S1 META, X1 OTHER (X1 = one claim: `coef_algebraic_analytic`, real-analyticity of coefficient expressions). No claim in this slice is PAIR-GAUSS-pure beyond 2 (`step_function_space_sign`, `step_function_space_coherent`).

**Headline.** 20 YES + 48 PART of 355 (5.6% / 13.5%). 124 A1 + 83 S1 + 54 P1 + 11 R1 + 11 G5 + 5 N1 + 1 X1 = 289 claims are outside a moment calculus by kind. The calculus-relevant mass is G1-G4 + D1 = 66 claims. Procedure mass among YES+PART (excluding `none`): WICK 27, DISTFREE-SOS 14, QUAD 7, HALFLINE 6, STEIN 4, PAIRKERNEL 2; `none` on PART: 8.

## 2. Per-area table

`py` = lines of `tensor_engine/claims/<module>.py` (`wc -l`). `proof` = `wc -l` of `formal/TensorEngine/Proofs/<proof_module>.lean` + `Proofs/<proof_module>/**/*.lean` (proof module from `claims.proof_module`). For wrapper areas the real machinery lives elsewhere (last column). `ident` = sum of identity-theorem lines over the area's claims in this slice (ESTIMATE of bespoke proof, see §0). Areas split across slices are only partly in slice2 (the proof/py totals are for the whole area).

| area | claims | dominant kinds | py lines | proof lines | ident lines (est) | YES | PART | YES+PART | machinery elsewhere (measured) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| Sums | 3 | D1 3 | 133 | 167 | 86 | 3 | 0 | 3 |  |
| Steps | 7 | D1 4, P1 2, G5 1 | 318 | 316 | 170 | 2 | 2 | 4 |  |
| Programs | 37 | A1 23, G5 5, P1 3 | 1908 | 103798 | 141 | 0 | 2 | 2 | Proofs/Programs/ 103556 (shared: Programs, ProgramsAS, MuonLimit, Universality, NormAdam, StableDegree, Rates*, AdamSde*) |
| RuleCheck | 8 | S1 8 | 658 | 21412 | 20 | 0 | 0 | 0 |  |
| Coefficients | 18 | S1 5, P1 5, G2 4 | 442 | 2831 | 85 | 1 | 7 | 8 |  |
| MuonLimit | 9 | A1 6, R1 2, P1 1 | 367 | 54 | 23 | 0 | 0 | 0 | Proofs/Programs/Muon/ 3707 |
| Rates | 11 | A1 6, G5 2, D1 2 | 640 | 4432 | 42 | 1 | 4 | 5 |  |
| NormAdam | 17 | A1 10, R1 4, P1 3 | 552 | 5450 | 69 | 0 | 0 | 0 |  |
| StableDegree | 9 | A1 9 | 337 | 2668 | 35 | 0 | 0 | 0 |  |
| RatesPair | 3 | A1 3 | 300 | 2817 | 21 | 0 | 0 | 0 |  |
| ErfBridge | 6 | N1 4, S1 2 | 181 | 1042 | 21 | 0 | 0 | 0 |  |
| AttentionHeads | 10 | A1 6, P1 3, R1 1 | 493 | 5000 | 53 | 0 | 0 | 0 |  |
| Routing | 12 | P1 9, D1 2, G1 1 | 552 | 994 | 263 | 2 | 1 | 3 |  |
| StepConstants | 11 | G2 3, D1 3, P1 2 | 555 | 1542 | 59 | 8 | 1 | 9 |  |
| Capture | 8 | P1 6, R1 1, D1 1 | 214 | 560 | 182 | 1 | 0 | 1 |  |
| Lipschitz | 4 | P1 3, A1 1 | 256 | 501 | 54 | 0 | 0 | 0 |  |
| ProgramsAS | 25 | A1 22, S1 3 | 1034 | 4875 | 66 | 0 | 0 | 0 | Proofs/Programs/Rate/ etc. (inside Programs/ above) |
| Universality | 16 | A1 11, D1 2, G2 2 | 473 | 63 | 36 | 0 | 3 | 3 | Proofs/Programs/Univ/ 12344 |
| RatesGeneral | 7 | A1 5, P1 1, D1 1 | 266 | 5587 | 17 | 0 | 1 | 1 |  |
| AdamSde | 22 | G2 10, P1 5, G1 4 | 516 | 3753 | 483 | 2 | 5 | 7 |  |
| UniformInTime | 4 | A1 4 | 102 | 7672 | 8 | 0 | 0 | 0 |  |
| AbsInt | 64 | S1 64 | 280 | 209 | 130 | 0 | 18 | 18 | formal/TensorEngine/AbsInt/ 18055 (+ Proofs/AbsInt/ if any) |
| SinkhornSensitivity | 1 | P1 1 | 58 | 5574 | 11 | 0 | 0 | 0 |  |
| HyperDepth | 5 | P1 5 | 185 | 910 | 86 | 0 | 0 | 0 |  |
| Readouts | 1 | A1 1 | 64 | 1331 | 3 | 0 | 0 | 0 |  |
| GateLevel | 14 | D1 10, P1 4 | 340 | 798 | 17 | 0 | 0 | 0 |  |
| RoutedCount | 2 | D1 2 | 59 | 269 | 3 | 0 | 2 | 2 |  |
| SignFlip | 3 | D1 2, P1 1 | 171 | 385 | 24 | 0 | 2 | 2 |  |
| TPRMT | 13 | A1 13 | 308 | 7930 | 31 | 0 | 0 | 0 | Proofs/TPCor/ 17164 (module TPCor.RMT) |
| VardimStretched | 5 | A1 4, G5 1 | 145 | 22 | 10 | 0 | 0 | 0 | Proofs/VardimRate/ 10403 |
| **total (slice2)** | **355** | | 11907 | | 2249 | 20 | 48 | 68 | |

Areas holding YES+PART: AbsInt 18, StepConstants 9, Coefficients 8, AdamSde 7, Rates 5, Steps 4, Sums 3, Routing 3, Universality 3, Programs 2, RoutedCount 2, SignFlip 2, Capture 1, RatesGeneral 1.

Proof-cost reading (estimate): the identity theorem is a 1-3 line wrapper for 276 of 355 claims (`identity_thm_lines` <= 5), because the proof sits in shared helper modules; total identity lines in slice2 = 2249 (median 3, max 63). Of that, YES+PART claims account for 623 lines; the same claims' one-level callees sum to ~3735 lines (ESTIMATE). The cheap-to-replace area proof mass is therefore Sums 167, Steps 316, StepConstants 1542, Routing 994 (whole-area totals), plus the AdamSde variance block; the big files (Programs 103k, TPRMT 8k + TPCor 17k, AbsInt 18k, VardimRate 10k) hold claims a moment calculus does not touch.

## 3. TSV

`results/research/moment_calculus/census2.tsv`: name, area, KIND, secondary_kinds, MOMENT_DECIDABLE, PROCEDURE, proof_file:line_span (relative to `formal/TensorEngine/`), one_line_reason (<=15 words), identity_thm_lines, direct_callee_lines_est, other_proof_theorems (the `_scaling_holds` / fact theorems of the claim, with spans).
