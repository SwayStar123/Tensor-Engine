# Census 4: slice4.json (355 claims, 30 areas)

Method: every claim's `lean` and `statement` was read and labelled by judgement (batches printed with `scratch/dump4.py`; labels in `scratch/cls_<Area>.txt`, assembled by `scratch/build4.py`; no keyword classifier). Proof spans MEASURED by `scratch/spans4.py`: regex for `theorem <name>_identity_holds` (and `_scaling_holds`) over every `formal/TensorEngine/**/*.lean` outside Generated/Axioms, span = theorem line to the line before the next top-level declaration (blank lines trimmed). Area proof lines MEASURED: `wc -l` of `Proofs/<proof_module>.lean` plus `Proofs/<proof_module>/**/*.lean` (proof module from `tensor_engine.claims.proof_module`; all 30 areas use the default library). Python lines MEASURED: `wc -l tensor_engine/claims/<module>.py`.

Headline (MEASURED from census4.tsv): **355 claims: MOMENT_DECIDABLE YES 46, PART 40, NO 269.** YES+PART = 86 (24%). The slice is dominated by width-limit theorems and program/meta claims (A1 135 + S1 38 + R1 10 = 183 claims), none of which a moment calculus decides; the decidable mass sits in Elementwise, Composition, Dropout, RuleBundles, Norm, Updates, Recurrence and a few single claims.

Conventions I applied (judgement; they move counts, so stated):

- HasDerivAt / adjoint-of-VJP claims have no moments and no taxonomy procedure for differentiation: NO, or PART when another conjunct is YES.
- Per-entry algebra lifted to a mean over a symbolic `n` (e.g. `ms(x+y) <= 2(ms x + ms y)`, RMSNorm output identities) counts as POINTWISE-RCF YES; combinatorial reindex / scatter / concat / top-k statements are NO.
- Pointwise bounds on tanh / sigmoid / silu / gelu / exp are NO (transcendental, not interval-decidable as a universal statement).
- Jensen / MGF-hypothesis statements: PART with DISTFREE-SOS (a convexity schema, not polynomial SOS).
- Statements about abstract functions (`F F' : R -> R` with Lipschitz hypotheses) or black-box executed ops (`Ops.orthogonalise`) are NO unless the moment part is explicit.
- Rule-semantics bundles (`Rules.*Claims` over `Omega N`) are S1.
- `witness` / `nonvacuous` claims (existence of a configuration meeting hypotheses) are S1.

## 1. Table per KIND

| KIND | name | claims | YES | PART | NO | PROCEDURE counts | identity-proof lines (sum / median) |
|---|---|---|---|---|---|---|---|
| G1 | POLY-GAUSS | 0 | 0 | 0 | 0 | - | - |
| G2 | NONLIN-GAUSS | 7 | 5 | 2 | 0 | HALFLINE 5, WICK 1, POINTWISE-RCF 1 (none 0) | 171 / 14 |
| G3 | PAIR-GAUSS | 2 | 1 | 1 | 0 | PAIRKERNEL 2 (none 0) | 87 / 43.5 |
| G4 | STEIN | 7 | 0 | 3 | 4 | STEIN 3 (none 4) | 162 / 8 |
| G5 | GAUSS-STRUCT | 5 | 0 | 0 | 5 | - (none 5) | 15 / 2 |
| N1 | NUMERIC | 7 | 0 | 6 | 1 | QUAD 6 (none 1) | 28 / 3 |
| D1 | DIST-FREE | 42 | 23 | 15 | 4 | DISTFREE-SOS 37, POINTWISE-RCF 1 (none 4) | 1014 / 8 |
| P1 | POINTWISE | 94 | 16 | 13 | 65 | POINTWISE-RCF 26, DISTFREE-SOS 3 (none 65) | 1462 / 9 |
| A1 | ASYMPTOTIC | 135 | 0 | 0 | 135 | - (none 135) | 672 / 3 |
| R1 | RECURSION | 10 | 1 | 0 | 9 | POINTWISE-RCF 1 (none 9) | 130 / 7 |
| S1 | META | 38 | 0 | 0 | 38 | - (none 38) | 179 / 3.5 |
| X1 | OTHER | 8 | 0 | 0 | 8 | - (none 8) | 69 / 4 |
| all | | 355 | 46 | 40 | 269 | DISTFREE-SOS 40, POINTWISE-RCF 29, QUAD 6, HALFLINE 5, STEIN 3, PAIRKERNEL 2, WICK 1 (none 269) | 3989 / 4 |

Secondary kinds attached (count of claims carrying each, MEASURED): R1 96, P1 34, A1 16, D1 14, G5 7, S1 5, G2 2, N1 1.

Reading the table: only 21 claims have a Gaussian primary kind (G2 7, G3 2, G4 7, G5 5, G1 0), and of those 6 are YES. Distribution-free second-moment algebra (D1: independence / orthogonality / symmetric law / Bernoulli masks) is the largest decidable class (23 YES + 15 PART), then pointwise real algebra (P1: 16 YES + 13 PART). No claim in this slice is an Isserlis/Wick moment (G1 = 0; WICK appears once, as a dominating-polynomial step inside `act_gaussian_moments`).

## 2. Table per AREA

`proof lines` = area proof module total (Proofs/<Area>.lean + Proofs/<Area>/**), shared helpers included; `identity lines` = sum of the claims' own `_identity_holds` spans. Many identity proofs are 2-line delegations into `Proofs/Programs/**` (103,556 lines, MEASURED `find Programs -name '*.lean' | xargs cat | wc -l`; all Proofs/ = 587,724), which no area total counts. Six Elementwise identity proofs live outside the area module, in `Proofs/ElementwiseClaims.lean` and one LrTransfer proof in `Proofs/LrTransferTwoStepCert.lean`; those two files are NOT in the area totals below (ElementwiseClaims.lean 142 lines, LrTransferTwoStepCert.lean 12 lines).

| Area | claims | dominant kinds | Python lines | proof lines (area) | identity lines | YES | PART | YES+PART share |
|---|---|---|---|---|---|---|---|---|
| Elementwise | 45 | P1 29, D1 12, G2 4 | 1405 | 1653 | 809 | 18 | 10 | 28/45 |
| Outer | 45 | A1 40, G5 3, P1 1 | 1211 | 151 | 96 | 0 | 0 | 0/45 |
| TrainedStack | 26 | A1 11, P1 8, S1 5 | 1010 | 5984 | 125 | 0 | 1 | 1/26 |
| NetLaw | 23 | A1 22, R1 1 | 673 | 3062 | 135 | 0 | 0 | 0/23 |
| AdamBatch | 20 | S1 8, X1 6, A1 5 | 632 | 7468 | 125 | 0 | 0 | 0/20 |
| VardimPL | 18 | A1 12, S1 3, D1 2 | 564 | 6280 | 55 | 0 | 0 | 0/18 |
| BatchLimit | 16 | A1 9, S1 5, P1 2 | 486 | 6349 | 61 | 0 | 0 | 0/16 |
| Recurrence | 15 | P1 10, D1 3, R1 2 | 863 | 2458 | 391 | 2 | 1 | 3/15 |
| RuleBundles | 13 | D1 5, S1 4, P1 2 | 546 | 3622 | 49 | 6 | 1 | 7/13 |
| TrainedDeep | 12 | A1 6, S1 5, D1 1 | 644 | 9196 | 72 | 0 | 1 | 1/12 |
| Norm | 11 | P1 11 | 377 | 575 | 347 | 4 | 3 | 7/11 |
| AttentionLimit | 11 | A1 6, P1 3, S1 1 | 501 | 5876 | 56 | 2 | 1 | 3/11 |
| AdamNet | 11 | A1 8, S1 1, D1 1 | 308 | 6741 | 44 | 0 | 1 | 1/11 |
| LrTransfer | 10 | N1 6, A1 4 | 352 | 59 | 39 | 0 | 6 | 6/10 |
| AdamRelu | 9 | A1 6, S1 3 | 251 | 1148 | 28 | 0 | 0 | 0/9 |
| PostFilter | 9 | P1 6, G2 1, D1 1 | 177 | 438 | 161 | 2 | 4 | 6/9 |
| PositionPairing | 8 | P1 3, G4 3, G2 1 | 142 | 303 | 223 | 2 | 3 | 5/8 |
| Composition | 7 | D1 7 | 510 | 1039 | 324 | 2 | 5 | 7/7 |
| ShiftExp | 7 | G4 3, P1 2, G2 1 | 201 | 689 | 21 | 1 | 0 | 1/7 |
| Updates | 6 | P1 3, D1 1, G3 1 | 246 | 311 | 205 | 2 | 1 | 3/6 |
| RouteFlips | 6 | P1 5, D1 1 | 365 | 1591 | 40 | 0 | 1 | 1/6 |
| VardimModes | 5 | A1 5 | 132 | 23 | 10 | 0 | 0 | 0/5 |
| Dropout | 4 | D1 4 | 182 | 473 | 103 | 4 | 0 | 4/4 |
| StreamTransport | 4 | G5 2, D1 1, P1 1 | 145 | 1427 | 12 | 0 | 0 | 0/4 |
| GrownMap | 4 | P1 4 | 134 | 301 | 29 | 0 | 0 | 0/4 |
| AdamSdeLimit | 3 | P1 2, A1 1 | 130 | 2092 | 187 | 0 | 0 | 0/3 |
| Precision | 2 | P1 1, D1 1 | 84 | 553 | 195 | 0 | 1 | 1/2 |
| FilterStates | 2 | R1 2 | 52 | 181 | 41 | 0 | 0 | 0/2 |
| TP4ClassCert | 2 | S1 2 | 51 | 13 | 5 | 0 | 0 | 0/2 |
| SignLaws | 1 | G3 1 | 33 | 388 | 1 | 1 | 0 | 1/1 |
| **total** | 355 | | 12407 | 70444 | 3989 | 46 | 40 | 86/355 |

Areas where at least half the claims are YES/PART (MEASURED from the table): Composition, Dropout, Elementwise, LrTransfer, Norm, PositionPairing, PostFilter, Precision, RuleBundles, SignLaws, Updates; their combined area proof lines 9414, Python lines 4054. Areas with zero YES/PART: AdamBatch, AdamRelu, AdamSdeLimit, BatchLimit, FilterStates, GrownMap, NetLaw, Outer, StreamTransport, TP4ClassCert, VardimModes, VardimPL (proof lines 28495). ESTIMATE: this is the proof mass a moment calculus could not touch.

Bespoke identity-proof lines by verdict (MEASURED, spans.json): YES 46 claims / 680 lines (median 8), PART 40 / 1168 (median 9.5), NO 269 / 2141 (median 4); `_scaling_holds` spans add 141 (YES) / 80 (PART) / 241 (NO) lines. The YES claims' own spans are 17% of all identity-proof lines in the slice; the shared helper lemmas they call are not attributed (per instructions).

## 3. TSV

`results/research/moment_calculus/census4.tsv`: columns name, area, KIND, secondary, MOMENT_DECIDABLE, PROCEDURE, proof file:line span (identity theorem, paths relative to formal/TensorEngine/), reason (<=15 words), then identity_proof_lines, scaling_proof_span, scaling_proof_lines (extras). 355 data rows (verified with `awk`, see end).

## 4. Ten representative YES claims

Lean statements are quoted from `Generated/<Area>.lean` at the `def <name>_identity` line (QUOTED, first lines only when long); constants appear inlined there (e.g. `1/2`), the `{k_...}` placeholders in claims.json are the engine constants.

**1. `act_relu_forward`** (Elementwise, G2, procedure HALFLINE; bespoke proof Proofs/ElementwiseClaims.lean:52-55, 4 lines). QUOTED `formal/TensorEngine/Generated/Elementwise.lean:32`:
```lean
def act_relu_forward_identity : Prop :=
  (∀ (c z : ℝ), 0 ≤ c → Ops.relu (c * z) = c * Ops.relu z) ∧
    ∀ (v : NNReal), ∫ z, (Ops.relu z) ^ 2 ∂(gaussianReal 0 v) = (v : ℝ) * ((1 : ℝ) / 2)
```
Decided by HALFLINE: E relu(z)^2 = v/2 is the half-line second moment; homogeneity is pointwise.

**2. `act_leaky_relu_forward`** (Elementwise, G2, procedure HALFLINE; bespoke proof Proofs/ElementwiseClaims.lean:61-108, 48 lines). QUOTED `formal/TensorEngine/Generated/Elementwise.lean:115`:
```lean
def act_leaky_relu_forward_identity : Prop :=
  (∀ s : ℝ, (∀ (c z : ℝ), 0 ≤ c → Ops.leakyRelu s (c * z) = c * Ops.leakyRelu s z) ∧
    ∀ (v : NNReal), ∫ z, (Ops.leakyRelu s z) ^ 2 ∂(gaussianReal 0 v) =
      (v : ℝ) * (((1 : ℝ) / 2) + ((1 : ℝ) / 2) * s ^ 2)) ∧
    ∀ s : ℝ, 0 ≤ s → s ≤ 1 → ∀ z : ℝ, s ^ 2 * z ^ 2 ≤ Ops.leakyRelu s z ^ 2 ∧ Ops.leakyRelu s z ^ 2 ≤ z ^ 2
```
Decided by HALFLINE: Same half-line table with slope s symbolic: v(1/2 + s^2/2); sandwich bound pointwise RCF.

**3. `shift_gaussian_moments`** (ShiftExp, G2, procedure HALFLINE; bespoke proof Proofs/ShiftExp.lean:12-15, 4 lines). QUOTED `formal/TensorEngine/Generated/ShiftExp.lean:24`:
```lean
def shift_gaussian_moments_identity : Prop :=
  ∀ τ : NNReal, τ ≠ 0 →
    (∫ u, u ^ 2 ∂(ProbabilityTheory.gaussianReal 0 (τ ^ 2))) = (τ : ℝ) ^ 2 ∧
    (∫ u, |u| ^ 3 ∂(ProbabilityTheory.gaussianReal 0 (τ ^ 2))) =
      2 * Real.sqrt (2 / Real.pi) * (τ : ℝ) ^ 3
```
Decided by HALFLINE: E u^2 and E|u|^3 of N(0, tau^2): absolute-moment table, closed form with sqrt(2/pi).

**4. `gaussian_row_abs_sum`** (PositionPairing, G2, procedure HALFLINE; bespoke proof Proofs/PositionPairing.lean:111-124, 14 lines). QUOTED `formal/TensorEngine/Generated/PositionPairing.lean:41`:
```lean
def gaussian_row_abs_sum_identity : Prop :=
  ∀ {Omega : Type} [MeasureSpace Omega] [IsProbabilityMeasure (volume : Measure Omega)]
    (n K : ℕ) (c : Fin K → ℝ) (Z : Fin n → Fin K → Omega → ℝ) (s : ℝ),
    (∀ r, AdamPositions.StdNoise (Z r)) → 0 < s → (∑ k, c k * c k) ≠ 0 →
    (∫ omega, ∑ r, |∑ k, c k * (s * Z r k omega)|) =
      n * Real.sqrt (2 / Real.pi) * s * Real.sqrt (∑ k, c k * c k)
```
Decided by HALFLINE: E|N(0, s^2 ||c||^2)| per row times n rows; linear Gaussian combination reduces to one half-line moment.

**5. `sign_product_arcsine`** (SignLaws, G3, procedure PAIRKERNEL; bespoke proof Proofs/SignLaws.lean:8-8, 1 lines). QUOTED `formal/TensorEngine/Generated/SignLaws.lean:12`:
```lean
def sign_product_arcsine_identity : Prop :=
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (Z1 Z2 : Ω → ℝ) (ρ : ℝ),
    IndepFun Z1 Z2 → HasLaw Z1 (gaussianReal 0 1) → HasLaw Z2 (gaussianReal 0 1) → |ρ| ≤ 1 →
    let Y : Ω → ℝ := fun ω => ρ * Z1 ω + Real.sqrt (1 - ρ ^ 2) * Z2 ω
    ∫ ω, Real.sign (Z1 ω) * Real.sign (Y ω) = 2 / Real.pi * Real.arcsin ρ ∧
      (volume {ω | 0 < Z1 ω ∧ 0 < Y ω}).toReal = 1 / 4 + Real.arcsin ρ / (2 * Real.pi))
```
Decided by PAIRKERNEL: Orthant/arcsine pair kernel: E[sign Z1 sign Y] = (2/pi) arcsin rho and the orthant probability.

**6. `mul_forward`** (Elementwise, D1, procedure DISTFREE-SOS; bespoke proof Proofs/Elementwise.lean:1072-1074, 3 lines). QUOTED `formal/TensorEngine/Generated/Elementwise.lean:417`:
```lean
def mul_forward_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (X Y : Ω → ℝ),
    MemLp X 2 →
    MemLp Y 2 →
    IndepFun X Y →
    ∫ ω, (Ops.mulElem (X ω) (Y ω)) ^ 2 = (∫ ω, (X ω) ^ 2) * ∫ ω, (Y ω) ^ 2
```
Decided by DISTFREE-SOS: Independent factorisation E[(XY)^2] = E X^2 E Y^2; pure independence rewriting.

**7. `residual_forward`** (Elementwise, D1, procedure DISTFREE-SOS; bespoke proof Proofs/Elementwise.lean:1310-1326, 17 lines). QUOTED `formal/TensorEngine/Generated/Elementwise.lean:623`:
```lean
def residual_forward_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (L : ℕ) (a x0 : ℝ) (b : Fin L → Ω → ℝ),
    (∀ l, MemLp (b l) 2) →
    (∀ l l', l ≠ l' → ∫ ω, b l ω * b l' ω = 0) →
    (∀ l, ∫ ω, b l ω = 0) →
    ∫ ω, (Ops.residualStack a x0 (fun l => b l ω)) ^ 2 = x0 ^ 2 + a ^ 2 * ∑ l, ∫ ω, (b l ω) ^ 2
```
Decided by DISTFREE-SOS: Variance of an orthogonal sum over L (symbolic) blocks: cross terms vanish by hypothesis.

**8. `mlp_init_forward`** (Composition, D1, procedure DISTFREE-SOS; bespoke proof Proofs/Composition.lean:39-79, 41 lines). QUOTED `formal/TensorEngine/Generated/Composition.lean:13`:
```lean
def mlp_init_forward_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (n m p : ℕ) (k1 k2 s1 s2 : ℝ) (W1 : Fin m → Fin n → Ω → ℝ) (W2 : Fin p → Fin m → Ω → ℝ)
    (x : Fin n → ℝ) (i : Fin p),
    (∀ j l, MemLp (W1 j l) 2) →
    (∀ j, iIndepFun (W1 j)) →
    (∀ j l, ∫ ω, W1 j l ω = 0) →
    (∀ j l, ∫ ω, (W1 j l ω) ^ 2 = s1 ^ 2) →
  ...
```
Decided by DISTFREE-SOS: relu(z)^2 + relu(-z)^2 = z^2 with symmetric laws, then orthogonal-weight second moment, twice; no Gaussianity.

**9. `dropout_forward`** (Dropout, D1, procedure DISTFREE-SOS; bespoke proof Proofs/Dropout.lean:19-39, 21 lines). QUOTED `formal/TensorEngine/Generated/Dropout.lean:12`:
```lean
def dropout_forward_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (q : ℝ) (m x : Ω → ℝ),
    0 < q → q ≤ 1 →
    Measurable m → Measurable x → MemLp x 2 →
    (∀ ω, m ω = 0 ∨ m ω = 1) →
    ∫ ω, m ω = q →
    IndepFun m x →
  ...
```
Decided by DISTFREE-SOS: Bernoulli mask with P(m=1)=q independent of x: unbiasedness and E y^2 = E x^2 / q.

**10. `rms_norm_output`** (Norm, P1, procedure POINTWISE-RCF; bespoke proof Proofs/Norm.lean:27-44, 18 lines). QUOTED `formal/TensorEngine/Generated/Norm.lean:11`:
```lean
def rms_norm_output_identity : Prop :=
  ∀ (n : ℕ) (eps g : ℝ) (x : Fin n → ℝ), 0 ≤ eps →
    Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x)
        = g ^ 2 * (Ops.meanSquare n x / (Ops.meanSquare n x + eps)) ∧
      Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x) ≤ g ^ 2
```
Decided by POINTWISE-RCF: Deterministic: ms(out) = g^2 ms/(ms+eps) <= g^2; real algebra with sqrt cleared.

## 4b. Five hard NO cases in Gaussian-looking territory

**1. `post_filter_muon_descent_mean`** (PostFilter, P1, NO; bespoke proof Proofs/PostFilter.lean:263-300, 38 lines). QUOTED `formal/TensorEngine/Generated/PostFilter.lean:83`:
```lean
def post_filter_muon_descent_mean_identity : Prop :=
  ∀ (m n steps : ℕ) (eps : ℝ) (v : NNReal), 0 < eps → v ≠ 0 → 0 < m → 0 < n →
    let μ : MeasureTheory.Measure (Fin m → Fin n → ℝ) :=
      MeasureTheory.Measure.pi fun _ => MeasureTheory.Measure.pi fun _ => ProbabilityTheory.gaussianReal 0 v
    let D : (Fin m → Fin n → ℝ) → ℝ := fun g =>
      (∑ i, ∑ j, g i j ^ 2) / (Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)
    let P : (Fin m → Fin n → ℝ) → ℝ := fun g => ∑ i, ∑ j, g i j * Ops.orthogonalise steps eps g i j
  ...
```
Why NO: Gaussian expectation of <G, orth(G)> for an iid N(0,v) matrix, bounded below by 17/25 E[|G|_F^2/(|G|_F+eps)]. Neither side has a closed form; the inequality is a pointwise fact about Newton-Schulz (`Capture.orthogonalise_descent`) and the Gaussian law only supplies integrability and positivity. A moment table has no row for a black-box matrix function.

**2. `shift_sgd_expectation`** (ShiftExp, G4, NO; bespoke proof Proofs/ShiftExp.lean:17-19, 3 lines). QUOTED `formal/TensorEngine/Generated/ShiftExp.lean:32`:
```lean
def shift_sgd_expectation_identity : Prop :=
  ∀ (F F' : ℝ → ℝ) (S2 B c : ℝ),
    (∀ x, HasDerivAt F (F' x) x) →
    (∀ x y, |F' x - F' y| ≤ S2 * |x - y|) →
    Measurable F' → (∀ x, |F' x| ≤ B) → 0 ≤ c →
    ∀ (v τ : NNReal), τ ≠ 0 →
      ((((c * τ) * τ) * (∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v))) * (1 - (((S2 * Real.sqrt (2 / Real.pi)) * c) * τ))) ≤
  ...
```
Why NO: Product-Gaussian Taylor lower bound for an ABSTRACT F with Lipschitz bounded F'. The integrand uses F itself on shifted arguments; with F universally quantified there is no explicit function to integrate, so no Gaussian-shift/Stein rewriting terminates in a closed form (the three sibling claims `shift_adam_expectation`, `shift_monotone_*` are the same shape).

**3. `gaussian_fixed_delta_pairing`** (PositionPairing, G4, NO; bespoke proof Proofs/PositionPairing.lean:167-279, 113 lines). QUOTED `formal/TensorEngine/Generated/PositionPairing.lean:59`:
```lean
def gaussian_fixed_delta_pairing_identity : Prop :=
  ∀ {Omega : Type} [MeasureSpace Omega] [IsProbabilityMeasure (volume : Measure Omega)]
    (n K : ℕ) (c : Fin K → ℝ) (Z : Fin n → Fin K → Omega → ℝ) (s eps : ℝ),
    (∀ r, AdamPositions.StdNoise (Z r)) → 0 < s → 0 ≤ eps → (∑ k, c k * c k) ≠ 0 →
    n ^ 2 * (max 0 (Real.sqrt (2 / Real.pi) * s - eps / Real.sqrt (∑ k, c k * c k))) ^ 2 ≤
      ∫ omega, ∑ k, (∑ r, ((∑ q, c q * (s * Z r q omega)) /
        (|∑ q, c q * (s * Z r q omega)| + eps)) * (s * Z r k omega)) ^ 2
```
Why NO: Looks like a Stein/Gaussian moment: n^2 max(0, sqrt(2/pi) s - eps/||c||)^2 <= E sum_k (sum_r S_r/(|S_r|+eps) s Z_rk)^2 with S_r Gaussian. The eps-damped sign has no closed-form orthant/Stein value; the bound needs Stein, a lower bound on E[1/(|S|+eps)^2]-type terms, then Jensen (mean-square >= square-of-mean) on the sum over rows. At eps = 0 (`gaussian_fixed_delta_pairing_zero`) it drops to PART/STEIN.

**4. `adam_sde_limit_classes`** (AdamSdeLimit, A1, NO; bespoke proof Proofs/AdamSdeLimit.lean:40-216, 177 lines). QUOTED `formal/TensorEngine/Generated/AdamSdeLimit.lean:22`:
```lean
def adam_sde_limit_classes_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (ξ : ℕ → Ω → ℝ) (b1 b2 s : ℕ → ℝ) (e φ bmin : ℝ),
    iIndepFun ξ → (∀ j, HasLaw (ξ j) (gaussianReal 0 1)) →
    0 < e → 0 ≤ φ → 0 < bmin →
    (∀ K, 0 ≤ b1 K ∧ b1 K < 1 ∧ bmin ≤ b2 K ∧ b2 K < 1 ∧ 0 < s K) →
    let S : ℕ → Ω → ℝ := fun K ω => ∑ t : Fin K,
  ...
```
Why NO: Gradients f + s xi_j with iid N(0,1) xi; mean/variance of the SUM of K Adam updates with explicit constants K1,K2,K3 uniform in K and in every beta2 >= bmin. Adam's update is a ratio of two exponential moving averages of the same Gaussian stream (negative moments of an EMA, `adam_sde_ema_neg_moment`); the statement is a bound uniform over a growing axis (compute-vs-prove U), not a value at one point, and the ratio law has no table entry.

**5. `nexort_ket_law`** (Outer, G5, NO; bespoke proof Proofs/Outer.lean:117-118, 2 lines). QUOTED `formal/TensorEngine/Generated/Outer.lean:420`:
```lean
def nexort_ket_law_identity : Prop :=
  ∀ {M V d : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d) (c : Fin d → ℝ) (K : ℕ),
    (∃ zHat : (Fin K → ℝ) →L[ℝ] (Fin K → ℝ),
      P.KetClauses c (Programs.stdPi K) zHat (fun ξ k => P.encoded.ketRow c K K ξ (Fin.castAdd K k))
        (fun ξ k => P.encoded.ketRow c K K ξ (Fin.natAdd K k)) ∧
      ∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] (zh Z H : Ω → Fin K → ℝ),
        P.KetClauses c μ zh Z H →
  ...
```
Why NO: The kets of a Gaussian NE x OR program are, by Def 2.6.5, jointly Gaussian "hat" variables with prescribed covariance plus register kets that are nonlinear functions of them. The statement is the existence of a CONTINUOUS LINEAR zHat with the pushforward of stdPi K equal to the ket law for an arbitrary primitive program P: a structural fact about an inductively defined program syntax (G5), not an evaluation of any expectation.

Other near-misses (also in census4.tsv): `act_gaussian_moments` (PART: bounds E tanh(z)^2 <= min(v,1) by pointwise domination, sigmoid identity not closed form), `tanh_*lr_transfer*` (PART/QUAD: certified at points, claimed on intervals and every horizon), `sp_tanh_no_uniform_transfer` (NO: argmin selector convergence).

## 5. Recurring patterns and families

All counts below MEASURED from `rows4.json` (names / `lean` text); the grouping is mine.

1. **`*_network_law` re-statements** (22 of the 23 NetLaw claims): the same sentence 'conclusions of `X_limit` under the iid NETWORK law `netLawD`' applied to each executed-limit theorem (SGD, Adam, norm, batch, Muon, relu, attention). 22 members, identity lines 128 (per member: netsor_mlp_t_steps_network_law 6, adam_mlp_t_steps_network_law 4, adam_net_avg_all_degrees_network_law 10, norm_mlp_adam_t_steps_network_law 4, norm_mlp_adam_eps0_network_law 10, norm_mlp_adam_relu_network_law 5, norm_mlp_adam_relu_eps0_network_law 9, norm_mlp_t_steps_network_law 3, norm_mlp_tanh_network_law 7, adam_relu_t_steps_network_law 10, batch_mlp_t_steps_network_law 7, batch_relu_mlp_t_steps_network_law 7, batch_relu_network_law_fresh 3, batch_relu_network_law_one_step 3, adam_batch_network_law 4, adam_batch_relu_network_law 6, adam_batch_relu_limit_network_law 6, muon_batch_network_law 4, muon_mlp_t_steps_network_law 7, muon_eps0_network_law 3, netsor_relu_mlp_t_steps_network_law 6, attention_adam_network_law 4). All A1 NO except one R1 invariance claim; proofs are 3-10 line transfers from the matsLaw version.

2. **Outer / TP4b program theorems**: 45 claims, 42 of them with an identity proof of exactly 2 lines (one `fun` / `exact` delegating into `Proofs/Programs/Outer*`), total 96 lines for the area's claims vs 151 area lines. Sub-grid: {gaussian, nongaussian} x {in-probability, complete, a.s.} x {scalar, vector} x {PL, Wasserstein, rate, partials} (e.g. `nongaussian_empirical_{probability,complete,ae}`, `gaussian_empirical_{probability,complete,ae}`, `nexort_{scalar,vector}_rate{,_as}`, `nexort_{scalar,vector}_partials{,_random}`). All A1/G5/X1, NO.

3. **HasDerivAt adjoint / gradient claims**: 38 claims whose `lean` contains `HasDerivAt` (29 NO, 9 PART), identity lines 491. Core family: `*_backward_adjoint` / `*_backward` for add, mul, gain, lerp, residual, broadcast, RMS/Layer/L2 norm (rms 23, layer 13, l2 21 lines), nGPT residual (19), `delta_rule_backward_{query 12, value 14, key 51, beta 24, decay 46}`, `adam_batch_gradient` 5, `batch_mlp_gradient` 4, `attention_backward_is_gradient` 3. They all assert 'the executed backward is the derivative of the executed forward'; none touches a moment.

4. **`act_exp_*`** (Elementwise): 9 members, identity lines 151 (per member: act_exp_forward 9, act_exp_lipschitz 8, act_exp_backward 7, act_exp_subgaussian_forward 8, act_exp_subgaussian_change 56, act_exp_subgaussian_backward 8, act_exp_nonpositive_forward 12, act_exp_nonpositive_change 8, act_exp_nonpositive_backward 35). Three variants x {forward, change, backward} over {bounded |x|<=R, sub-Gaussian MGF, nonpositive}: pointwise exp bounds (NO), MGF/Jensen (PART or NO).

5. **Second moment of an orthogonal / independent sum** (the D1-YES core): 23 claims, identity lines 411: act_hardsigmoid_forward 9, act_sqrt_forward 11, mul_forward 3, mul_backward 3, add_forward 21, broadcast_backward_sum 8, gain_param_gradient 9, residual_forward 17, lerp_forward 17, independent_update_action 41, mlp_init_forward 41, mlp_init_backward 66, dropout_forward 21, dropout_noise 28, dropout_noise_sum 49, dropout_fresh_pair 5, attend_random_weights 8, attend_linear_values 3, residual_depth_sums 5, residual_branch_orthogonal 3, residual_stack_forward_real 3, delta_rule_readout_moment 5, shortconv_window 35. The same fact, E(sum a_i)^2 = sum E a_i^2 under pairwise orthogonality, is re-proved with slightly different wrappers in `add_forward` 21, `broadcast_backward_sum` 8, `gain_param_gradient` 9, `residual_forward` 17, `delta_rule_readout_moment` 5, `shortconv_window` 35, `independent_update_action` 41, `dropout_noise*` 28/49, `residual_depth_sums` 5 and again inside `residual_stream_filtration` 190, `residual_mlp_stream`, `residual_attention_stream`, `deep_mlp_init`. A DISTFREE-SOS checker over (orthogonality hypotheses) decides all of them.

6. **relu-kink / freshness variants**: `batch_relu_*` 12 members, identity lines 47 (per member: batch_relu_mlp_t_steps 5, batch_relu_trained_averages 3, batch_relu_kinks_ok 4, batch_relu_mlp_t_steps_fresh 2, batch_relu_trained_averages_fresh 3, batch_relu_kinks_ok_one_step 2, batch_relu_mlp_t_steps_one_step 2, batch_relu_trained_averages_one_step 3, batch_relu_fresh_witness 10, batch_relu_mlp_t_steps_network_law 7, batch_relu_network_law_fresh 3, batch_relu_network_law_one_step 3); plus `adam_batch_relu_*`, `adam_relu_*`, `norm_mlp_adam_relu_*`: 31 claims in total contain `relu` in the five program-limit areas (identity lines 136). Each variant swaps the discharge of the no-atom hypothesis `KinksOK` (full, `_fresh`, `_one_step`) and re-states the same limit; per-member proofs are 2-10 lines.

7. **Witness / non-vacuity claims** (S1): 38 claims, identity lines 179 (median 3.5); areas: AdamBatch 8, BatchLimit 5, TrainedDeep 5, TrainedStack 5, RuleBundles 4, AdamRelu 3, VardimPL 3, TP4ClassCert 2, AttentionLimit 1, ShiftExp 1, AdamNet 1. Existence of a config satisfying a hypothesis bundle (`*_nonvacuous*`, `*_witness`, `*_hypotheses_satisfiable`).

8. **`prenorm_*_trained_*` grid** (TrainedStack + TrainedDeep): 29 members, identity lines 172 (per member: prenorm_prop_alpha 2, prenorm_adam_trained_alpha_one 4, prenorm_adam_trained_alpha_half 4, prenorm_stream_uniform_alpha_one 7, prenorm_stream_uniform_alpha_half 7, prenorm_trained_nonvacuous 7, prenorm_trained_nonvacuous_history 6, prenorm_hdepth_from_symmetry 7, prenorm_adam_trained_alpha_half_sym 5, prenorm_trained_nonvacuous_history_half 9, prenorm_adam_trained_alpha_half_gauss 4, prenorm_trained_nonvacuous_history_half_gauss 10, prenorm_muon_trained_alpha_one 4, prenorm_muon_trained_alpha_half 4, prenorm_muon_trained_alpha_half_sym 5, prenorm_muon_trained_nonvacuous 7, prenorm_gain_adam_trained_alpha_one 4, prenorm_gain_adam_trained_alpha_half 5, prenorm_gain_adam_trained_alpha_half_sym 5, prenorm_gain_muon_trained 13, prenorm_gain_trained_nonvacuous 12, prenorm_hdepth_trained_nonvacuous 14, prenorm_stream_init_part_one 11, prenorm_transformer_trained_alpha_one 2, prenorm_transformer_hypotheses_satisfiable 3, prenorm_transformer_alpha_half_reduction 2, prenorm_transformer_alpha_half_sym_prefix 3, prenorm_transformer_alpha_half_trained 2, prenorm_transformer_alpha_half_conditional_bound 4). Grid axes: optimizer {Adam, Muon, gain-Adam, gain-Muon, AdamW transformer} x alpha {1, 1/2, 1/2 sym, 1/2 gauss} x {theorem, nonvacuous witness}; same `trained_rules` semantic header repeated in every statement.

9. **AdamBatch pivot claims** (X1): 5 members, identity lines 60 (per member: adam_batch_pivots 4, adam_batch_diag_pivots 5, adam_batch_gram_pivots 4, adam_batch_sep_pivots 4, adam_batch_cancel_pivot_zero 43); `adam_batch_cancel_pivot_zero` (43 lines) is a six-part bundle; the others state nonzero Cholesky pivots under different input-geometry hypotheses (diagonal, Gram-nonsingular, ridge-separated, sign-distinct, generic).

10. **VarDim modes / initial-scalar rates**: 7 members, identity lines 20 (per member: vardim_initial_scalars_balanced_rate 2, vardim_initial_scalars_as_of_summable 3, vardim_initial_scalars_in_probability 4, vardim_initial_scalars_as 5, vardim_ratio_modes 2, vardim_ratio_modes_as 2, vardim_box_modes 2); the statements differ in (rate / a.s. / in probability / modes) quantifiers over one fixed variable-dimension program class.

11. **Dropout** (decidable block): 4 members, identity lines 103 (per member: dropout_forward 21, dropout_noise 28, dropout_noise_sum 49, dropout_fresh_pair 5); all D1 YES (Bernoulli-mask factorisation, pairwise-independent masks).

12. **Delta-rule** (`delta_rule_*`, Recurrence): 15 claims, 5 `_backward_*` HasDerivAt claims of 12-51 lines each (147 lines together), 2 D1-YES moment claims (`delta_rule_readout_moment` 5, `shortconv_window` 35), the rest recurrence algebra (R1/P1, NO).


## 6. Observations (CONJECTURE unless a count is quoted)

- CONJECTURE: a moment calculus replaces at most the 46 YES claims and the decidable conjunct of 40 PART claims; its payoff in this slice is bounded by the YES/PART identity-proof lines (1848 of 3989, MEASURED), not by the area totals, because 2-line delegations hide the real cost in `Proofs/Programs/**`.

- The decidable classes in this slice are mostly NOT Gaussian: DISTFREE-SOS (independence / orthogonality / symmetric-law / Bernoulli) has 40 claims vs HALFLINE 5, PAIRKERNEL 2, STEIN 3, WICK 1, QUAD 6. A distribution-free second-moment schema is the higher-leverage first procedure for this slice.

- Gaussian-looking claims that are NO are those whose expectation is of a black-box or abstract function (`Ops.orthogonalise`, abstract `F'`) or a ratio-type update (damped sign, Adam EMA ratio), or whose content is uniform over a growing axis (compute_not_prove (U)).

