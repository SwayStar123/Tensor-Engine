# Census 1: slice1.json (356 claims, 30 areas)

Method: each claim read (Lean Prop + statement) and classified by hand in a scratch file; the TSV is generated from it. Proof spans come from `grep`ping `theorem <name>_identity_holds` under `formal/TensorEngine/Proofs/` and `Rules/` (script `scratch/locate.py`: span = theorem line to the line before the next top-level declaration; every claim has exactly one match, none unlocated). Area totals: `wc -l` over `Proofs/<proof_module>.lean` plus `Proofs/<proof_module>/**/*.lean` (module from `tensor_engine.claims.proof_stem`/`LEAN_PROOF`; all slice1 claims are in the default library) and `wc -l tensor_engine/claims/<module>.py`. All numbers MEASURED unless marked (estimate).

Conventions (mine, judgment): MOMENT_DECIDABLE=YES only if the whole Lean statement is a moment statement the named procedure decides; PART = some conjunct is, the rest is structural/pointwise/needs symbolic-dimension algebra (`symN`: sums over `Fin n` with symbolic n) or a non-moment conjunct (integrability, law equality); pure deterministic claims (P1) have no expectation, so they are NO, but when real-closed-field arithmetic would decide them I give PROCEDURE=POINTWISE-RCF (separate column in the counts, because it is not a moment procedure). `none` = no procedure in the taxonomy list.

## Headline (MEASURED from the TSV)

- 356 claims: MOMENT_DECIDABLE YES 22, PART 30, NO 304. YES+PART = 52 (15%).
- The 22 YES split by procedure: DISTFREE-SOS 18, WICK 3, PAIRKERNEL 1; no YES needs HALFLINE, STEIN or QUAD. The slice is not Gaussian-expectation territory: it is dominated by program-limit theorems (A1: 166), deterministic claims (P1) and witnesses/meta (S1).
- The decidable part is mostly distribution-free (D1, DISTFREE-SOS: second/fourth-moment schemas, Paley-Zygmund/reverse-Markov) and Gaussian polynomial moments (WICK).
- Bespoke proof cost is tiny in the identity theorem itself (median 3 lines; most wrap shared helpers/engines), so per-claim spans understate cost; the area totals below carry the real size (estimate of attribution not attempted).

## 1. Per KIND

| KIND | name | n | YES | PART | NO | WICK | HALFLINE | STEIN | PAIRKERNEL | QUAD | DISTFREE-SOS | POINTWISE-RCF | none |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G1 | POLY-GAUSS | 7 | 3 | 4 | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| G2 | NONLIN-GAUSS | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 1 |
| G3 | PAIR-GAUSS | 2 | 1 | 1 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| G4 | STEIN | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| G5 | GAUSS-STRUCT | 20 | 0 | 5 | 15 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 16 |
| N1 | NUMERIC | 0 |  |  |  |  |  |  |  |  |  |  |  |
| D1 | DIST-FREE | 36 | 17 | 18 | 1 | 1 | 0 | 0 | 0 | 0 | 33 | 1 | 1 |
| P1 | POINTWISE | 66 | 0 | 1 | 65 | 0 | 0 | 0 | 0 | 0 | 1 | 14 | 51 |
| A1 | ASYMPTOTIC | 166 | 0 | 0 | 166 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 166 |
| R1 | RECURSION | 21 | 0 | 0 | 21 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 21 |
| S1 | META | 35 | 0 | 0 | 35 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 35 |
| X1 | OTHER | 0 |  |  |  |  |  |  |  |  |  |  |  |
| all | | 356 | 22 | 30 | 304 | 12 | 0 | 0 | 2 | 0 | 35 | 15 | 292 |

PROCEDURE column counts the smallest procedure for the decidable part (YES/PART) and, for P1, the RCF procedure that would decide the pointwise claim; `none` = nothing in the list applies (A1/R1/S1/G5 mostly).
Secondary kinds appear in the TSV (`secondary` column). Taxonomy gaps found: (a) claims about ratios of Gaussians (RMS-norm of a Gaussian vector, gaussian_rms_direction_moment, #141; inverse chi^2 in attention_query_backward_energy_upper, #147) need a sphere-law / Gamma schema that is not in the PROCEDURE list (marked PART, none); (b) Poincare/Lipschitz-class Gaussian inequalities (3 claims) are universal over function classes (G5/G4, NO).

## 2. Per AREA

Proof lines = whole area proof directory (Proofs/<Area>.lean + Proofs/<Area>/**); Py = tensor_engine/claims/<module>.py; `id` = sum of identity-theorem span lines of the slice claims; YES/PART from the TSV.

| area | claims | dominant kinds | Py lines | proof lines (area total, #files) | identity-theorem lines (sum) | YES | PART |
|---|---|---|---|---|---|---|---|
| Schedules | 16 | P1 12, D1 2, A1 1 | 508 | 437 (1) | 281 | 1 | 1 |
| Gaussian | 4 | G5 4 | 160 | 636 (3) | 219 | 0 | 0 |
| Limits | 3 | A1 2, G5 1 | 151 | 1698 (9) | 20 | 0 | 1 |
| Positivity | 20 | D1 13, P1 4, G5 2 | 1497 | 1571 (7) | 109 | 7 | 10 |
| NonSmooth | 8 | A1 7, G5 1 | 424 | 64 (1) | 33 | 0 | 0 |
| MuonBatch | 9 | R1 3, A1 3, P1 2 | 499 | 4883 (31) | 43 | 0 | 0 |
| AttentionAdam | 11 | R1 5, A1 5, P1 1 | 299 | 4893 (26) | 37 | 0 | 0 |
| TrainingNoAtom | 7 | A1 4, G5 2, R1 1 | 308 | 1694 (16) | 27 | 0 | 0 |
| UpdateActions | 13 | R1 8, P1 2, D1 1 | 455 | 3028 (17) | 72 | 2 | 0 |
| TrainedRules | 18 | A1 9, S1 4, P1 2 | 734 | 5694 (56) | 77 | 0 | 1 |
| UpdateNorms | 6 | P1 6 | 235 | 342 (1) | 124 | 0 | 0 |
| Compression | 9 | P1 7, D1 2 | 426 | 659 (1) | 369 | 1 | 1 |
| AttnBall | 24 | P1 10, D1 10, G1 2 | 571 | 2102 (7) | 750 | 6 | 8 |
| BPLikePlus | 4 | A1 3, S1 1 | 196 | 119 (1) | 73 | 0 | 0 |
| ProgramsMeasurable | 12 | A1 9, S1 3 | 455 | 101 (1) | 63 | 0 | 0 |
| ProgramsModes | 11 | A1 10, S1 1 | 273 | 5028 (21) | 23 | 0 | 0 |
| TransformerAdam | 10 | A1 5, S1 3, R1 2 | 357 | 47 (1) | 29 | 0 | 0 |
| CLT | 35 | A1 29, G1 2, S1 1 | 1079 | 9408 (61) | 81 | 2 | 2 |
| Vardim | 73 | A1 52, S1 15, G5 2 | 2094 | 351 (1) | 261 | 0 | 1 |
| VardimPoincare | 4 | G5 3, G1 1 | 92 | 20 (1) | 8 | 0 | 1 |
| HyperFeedback | 3 | P1 3 | 323 | 1215 (8) | 15 | 0 | 0 |
| FilterKernels | 2 | P1 1, D1 1 | 66 | 279 (1) | 44 | 0 | 1 |
| HeadScores | 2 | P1 1, A1 1 | 54 | 288 (3) | 6 | 0 | 0 |
| StepShare | 5 | P1 4, A1 1 | 156 | 376 (6) | 6 | 0 | 0 |
| SignStein | 8 | D1 5, P1 2, G3 1 | 263 | 1173 (7) | 14 | 3 | 3 |
| TransposeBounds | 7 | P1 4, G5 2, A1 1 | 365 | 3844 (16) | 26 | 0 | 0 |
| TP4bMu | 13 | A1 10, P1 2, S1 1 | 341 | 60 (1) | 39 | 0 | 0 |
| TPCor | 16 | A1 14, P1 1, S1 1 | 459 | 17218 (32) | 32 | 0 | 0 |
| VardimZdot | 2 | S1 2 | 116 | 15 (1) | 6 | 0 | 0 |
| CharSupport | 1 | S1 1 | 62 | 38 (1) | 28 | 0 | 0 |
| total | 356 | | 13018 | 67281 | 2915 | 22 | 30 |

YES+PART by area: Positivity 17, AttnBall 14, SignStein 6, CLT 4, Schedules 2, UpdateActions 2, Compression 2, Limits 1, TrainedRules 1, Vardim 1, VardimPoincare 1, FilterKernels 1 (all other areas have none). Whole-area proof sizes are not made decidable by a few decidable claims (e.g. Positivity 1571 proof lines, CLT 9408); the cost attributable to decidable claims is the family figure in section 5.

## 3. TSV

`results/research/moment_calculus/census1.tsv` (header + 356 rows; columns: name, area, KIND, secondary, MOMENT_DECIDABLE, PROCEDURE, proof_file:line_span, proof_lines, reason<=15 words). Proof file paths are relative to `formal/TensorEngine/`.


## 4. Ten representative YES claims and five hard NO cases

### 4a. YES (Lean quoted from the generated file; procedure and argument given, labelled)

**1. `sde_gradient_noise`** (area Schedules, kind D1, proof `Proofs/Schedules.lean:31-41`, 11 lines). Procedure: DISTFREE-SOS. Expand the square; cross terms vanish by independence and zero mean (E xi_i xi_j = E xi_i E xi_j = 0); diagonal gives n s^2 / n^2. Moment-polynomial identity under the stated hypotheses.

`formal/TensorEngine/Generated/Schedules.lean:21` (QUOTED)
```lean
def sde_gradient_noise_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (s : ℝ) (ξ : Fin n → Ω → ℝ), 0 < n →
    (∀ j, MemLp (ξ j) 2) →
    iIndepFun ξ →
    (∀ j, ∫ ω, ξ j ω = 0) →
    (∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) →
    ∫ ω, (((n : ℝ))⁻¹ * ∑ j, ξ j ω) ^ 2 = s ^ 2 / n
```

**2. `noncancel_correlated`** (area Positivity, kind D1, proof `Proofs/Positivity.lean:32-40`, 9 lines). Procedure: DISTFREE-SOS. With a=E X^2, b=E Y^2, c=E XY: E(X+Y)^2 = a+b+2c >= a+b-2 rho sqrt(ab) >= (1-rho)(a+b) because 2 sqrt(ab) <= a+b and rho >= 0 (PROVED by hand; the other two conjuncts follow the same way). Inequality over a moment triple with a sqrt: a fixed schema.

`formal/TensorEngine/Generated/Positivity.lean:16` (QUOTED)
```lean
def noncancel_correlated_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (X Y : Ω → ℝ) (ρ : ℝ),
    MemLp X 2 → MemLp Y 2 → 0 ≤ ρ →
    -(ρ * Real.sqrt ((∫ ω, (X ω) ^ 2) * ∫ ω, (Y ω) ^ 2)) ≤ ∫ ω, X ω * Y ω →
    (1 - ρ) * ((∫ ω, (X ω) ^ 2) + ∫ ω, (Y ω) ^ 2) ≤ ∫ ω, (Ops.biasAdd (X ω) (Y ω)) ^ 2 ∧
    (ρ ≤ 1 → (1 - ρ) * ∫ ω, (X ω) ^ 2 ≤ ∫ ω, (Ops.biasAdd (X ω) (Y ω)) ^ 2) ∧
    (ρ ≤ 1 → (1 - ρ) * ∫ ω, (Y ω) ^ 2 ≤ ∫ ω, (Ops.biasAdd (X ω) (Y ω)) ^ 2)
```

**3. `gaussian_layer_kurtosis`** (area Positivity, kind G1, proof `Proofs/Positivity.lean:330-335`, 6 lines). Procedure: WICK. For fixed a, Ops.linear k W a i is a centred Gaussian of variance k^2 |a|^2, so E z^4 = 3 (E z^2)^2 (the placeholder {k_kurtosis} is the engine constant 3, shown as (3 : R) in the generated file). The random-input conjuncts are Wick conditionally on x, then the lo/hi bound is a ratio inequality (DISTFREE-SOS leg). Needs the definition of Ops.linear unfolded to a linear form of iid N(0,1) entries.

`formal/TensorEngine/Generated/Positivity.lean:320` (QUOTED)
```lean
def gaussian_layer_kurtosis_identity : Prop :=
  (∀ (m d : ℕ) (k : ℝ) (a : Fin d → ℝ) (i : Fin m),
      ∫ W, (Ops.linear k W a i) ^ 4 ∂(Limits.weightLaw m d)
        = (3 : ℝ) * (∫ W, (Ops.linear k W a i) ^ 2 ∂(Limits.weightLaw m d)) ^ 2 ∧
      ∫ W, (Ops.linear k W a i) ^ 2 ∂(Limits.weightLaw m d) = k ^ 2 * ∑ j, a j ^ 2) ∧
    ∀ {Ω' : Type*} [MeasureSpace Ω'] [IsProbabilityMeasure (volume : Measure Ω')]
      (m d : ℕ) (k lo hi : ℝ) (x : Ω' → Fin d → ℝ) (i : Fin m),
      ∫ ω', ∫ W, (Ops.linear k W (x ω') i) ^ 4 ∂(Limits.weightLaw m d)
          = (3 : ℝ) * k ^ 4 * ∫ ω', (∑ j, x ω' j ^ 2) ^ 2 ∧
        ∫ ω', ∫ W, (Ops.linear k W (x ω') i) ^ 2 ∂(Limits.weightLaw m d) = k ^ 2 * ∫ ω', ∑ j, x ω' j ^ 2 ∧
        (MemLp (fun ω' => ∑ j, x ω' j ^ 2) 2 → 0 < lo → (∀ ω', lo ≤ ∑ j, x ω' j ^ 2) →
          (∀ ω', ∑ j, x ω' j ^ 2 ≤ hi) →
          ∫ ω', ∫ W, (Ops.linear k W (x ω') i) ^ 4 ∂(Limits.weightLaw m d)
            ≤ (3 : ℝ) * (hi / lo) * (∫ ω', ∫ W, (Ops.linear k W (x ω') i) ^ 2 ∂(Limits.weightLaw m d)) ^ 2)
```

**4. `gaussian_norm_moments`** (area AttnBall, kind G1, proof `Proofs/AttnBall.lean:247-253`, 7 lines). Procedure: WICK (chi^2). E sum g_i^2 = d; E (sum g_i^2)^2 = 3d + d(d-1) = d(d+2) (PROVED, arithmetic).

`formal/TensorEngine/Generated/AttnBall.lean:93` (QUOTED)
```lean
def gaussian_norm_moments_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (d : ℕ) (g : Fin d → Ω → ℝ), AdamPositions.StdNoise g →
    (∫ ω, ∑ i, g i ω ^ 2) = d ∧
    (∫ ω, (∑ i, g i ω ^ 2) ^ 2) = d * (d + 2)
```

**5. `paley_zygmund`** (area AttnBall, kind D1, proof `Proofs/AttnBall/SmallBall.lean:50-111`, 62 lines). Procedure: DISTFREE-SOS (the Paley-Zygmund schema: a lower bound on an event probability from first and second moments of a nonnegative variable).

`formal/TensorEngine/Generated/AttnBall.lean:112` (QUOTED)
```lean
def paley_zygmund_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (Y : Ω → ℝ) (theta : ℝ), StronglyMeasurable Y → MemLp Y 2 → (∀ ω, 0 ≤ Y ω) →
    0 < ∫ ω, Y ω → 0 ≤ theta → theta < 1 →
    (1 - theta) ^ 2 * (∫ ω, Y ω) ^ 2 / (∫ ω, Y ω ^ 2) ≤
      (volume {ω | theta * (∫ ω, Y ω) ≤ Y ω}).toReal
```

**6. `gaussian_norm_small_ball`** (area AttnBall, kind D1, proof `Proofs/AttnBall.lean:300-328`, 29 lines). Procedure: DISTFREE-SOS applied to Y = ||g||^2 with the WICK values E Y = d, E Y^2 = d(d+2): (1-theta)^2 d^2 / (d(d+2)) = (1-theta)^2 d/(d+2) (PROVED, arithmetic). Needs the PZ schema and Wick together.

`formal/TensorEngine/Generated/AttnBall.lean:121` (QUOTED)
```lean
def gaussian_norm_small_ball_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (d : ℕ) (g : Fin d → Ω → ℝ) (theta : ℝ), AdamPositions.StdNoise g →
    (∀ i, StronglyMeasurable (g i)) → 0 < d → 0 ≤ theta → theta < 1 →
    (1 - theta) ^ 2 * d / (d + 2) ≤
      (volume {ω | theta * d ≤ ∑ i, g i ω ^ 2}).toReal
```

**7. `sign_response_sum`** (area SignStein, kind D1, proof `Proofs/SignStein.lean:12-12`, 1 lines). Procedure: DISTFREE-SOS. E(sum_j Z_j)^2 = sum E Z_j^2 + sum_{i!=j} E Z_i E Z_j = n + n(n-1) mu^2, using E Z_j^2 = E X_j^2 (sign^2 = 1 a.s. since G != 0) and independence of pairs across j. sign is treated as a bounded function; no Gaussianity needed.

`formal/TensorEngine/Generated/SignStein.lean:11` (QUOTED)
```lean
def sign_response_sum_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} (X G : Fin n → Ω → ℝ) (μ : ℝ),
    (∀ j, MemLp (X j) 2) → (∀ j, AEMeasurable (G j)) →
    (∀ j k, j ≠ k → IndepFun (fun ω => (X j ω, G j ω)) (fun ω => (X k ω, G k ω))) →
    (∀ j, ∫ ω, X j ω ^ 2 = 1) → (∀ j, ∀ᵐ ω, G j ω ≠ 0) → (∀ j, ∫ ω, X j ω * Real.sign (G j ω) = μ) →
    ∫ ω, (∑ j, X j ω * Real.sign (G j ω)) ^ 2 = n + n * (n - 1) * μ ^ 2
```

**8. `sign_gaussian_model`** (area UpdateActions, kind G3, proof `Proofs/UpdateActions.lean:85-87`, 3 lines). Procedure: PAIRKERNEL (orthant/sign kernel). With Y = cX+R: E[X sign Y] = Cov(X,Y)/sd(Y) * E|N(0,1)| = c sqrt(2/pi)/sqrt(c^2+v), so mu^2 = 1/P with P = (pi/2)(c^2+v)/c^2, exactly the statement (PROVED, arithmetic consistency with the stated P). The rest is the sign_row_action schema (DISTFREE-SOS).

`formal/TensorEngine/Generated/UpdateActions.lean:127` (QUOTED)
```lean
def sign_gaussian_model_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} {c : ℝ}, c ≠ 0 → ∀ {v : NNReal}, v ≠ 0 → ∀ (X R : Fin n → Ω → ℝ),
    iIndepFun (fun j ω => (X j ω, R j ω)) → (∀ j, IndepFun (X j) (R j)) → (∀ j, HasLaw (X j) (gaussianReal 0 1)) →
    (∀ j, HasLaw (R j) (gaussianReal 0 v)) →
    ∫ ω, (∑ j, Real.sign (c * X j ω + R j ω) * X j ω) ^ 2
      ≤ 1 ^ 2 * (1 + n / (Real.pi / 2 * (c ^ 2 + v) / c ^ 2)) * ∑ j, ∫ ω, X j ω ^ 2
```

**9. `sign_sum_second_moment`** (area SignStein, kind D1, proof `Proofs/SignStein.lean:14-15`, 2 lines). Procedure: DISTFREE-SOS. Pairwise-independent sum: E(sum Z)^2 = sum E Z^2 + sum_{i!=j} E Z_i E Z_j, then the stated sandwiches are polynomial inequalities in (n, tau, a, b, rho); the last two conjuncts are real algebra on those polynomials.

`formal/TensorEngine/Generated/SignStein.lean:21` (QUOTED)
```lean
def sign_sum_second_moment_identity : Prop :=
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} (Z : Fin n → Ω → ℝ) (s τ a b ρ : ℝ),
    (∀ j, MemLp (Z j) 2) → (∀ j k, j ≠ k → IndepFun (Z j) (Z k)) → s ^ 2 = 1 → 0 ≤ a → 0 ≤ ρ →
    (∀ j, τ ≤ ∫ ω, Z j ω ^ 2 ∧ ∫ ω, Z j ω ^ 2 ≤ 1) →
    (∀ j, a * ρ ≤ s * ∫ ω, Z j ω ∧ s * ∫ ω, Z j ω ≤ b * ρ) →
    τ * n + a ^ 2 * (n * (n - 1)) * ρ ^ 2 ≤ ∫ ω, (∑ j, Z j ω) ^ 2 ∧
      ∫ ω, (∑ j, Z j ω) ^ 2 ≤ n + b ^ 2 * (n * (n - 1)) * ρ ^ 2) ∧
  (∀ (n : ℕ) (τ a b ρ H : ℝ), 0 ≤ τ → ρ ^ 2 ≤ 1 →
    τ * n + a ^ 2 * (n * (n - 1)) * ρ ^ 2 ≤ H → H ≤ n + b ^ 2 * (n * (n - 1)) * ρ ^ 2 →
    min (τ / 2) (a ^ 2) * (n + n ^ 2 * ρ ^ 2) ≤ H ∧ H ≤ max 1 (b ^ 2) * (n + n ^ 2 * ρ ^ 2)) ∧
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} (Z : Fin n → Ω → ℝ) (s a ρ : ℝ),
    (∀ j, MemLp (Z j) 2) → s ^ 2 = 1 → 0 ≤ a → 0 ≤ ρ →
  ... (truncated, remaining conjuncts in the file)
```

**10. `shared_matrix_readout_second_moment`** (area CLT, kind G1, proof `Proofs/CLT.lean:30-31`, 2 lines). Procedure: WICK. E sharedReadout^2 = 1 + (m+1)/n is a fourth-order Gaussian moment of the init arrays; CONJECTURE that Wick decides it once ReadoutL2.sharedReadout is unfolded to a polynomial in iid N(0,1) entries (the definition was not expanded here); has symbolic m, n.

`formal/TensorEngine/Generated/CLT.lean:503` (QUOTED)
```lean
def shared_matrix_readout_second_moment_identity : Prop :=
  ∀ {m n : ℕ}, 0 < m → 0 < n →
    (∫ ω, ReadoutL2.sharedReadout m n ω ∂((Limits.weightLaw m n).prod (ReadoutL2.uvLaw n)) = 0 ∧
      ∫ ω, ReadoutL2.sharedReadout m n ω ^ 2 ∂((Limits.weightLaw m n).prod (ReadoutL2.uvLaw n))
        = 1 + ((m : ℝ) + 1) / n) ∧
    (∫ ω, ReadoutL2.freshReadout m n ω
        ∂(((Limits.weightLaw m n).prod (Limits.weightLaw m n)).prod (ReadoutL2.uvLaw n)) = 0 ∧
      ∫ ω, ReadoutL2.freshReadout m n ω ^ 2
        ∂(((Limits.weightLaw m n).prod (Limits.weightLaw m n)).prod (ReadoutL2.uvLaw n)) = 1)
```

### 4b. Five hard NO cases in Gaussian-looking territory

**1. `netsor_first_layer_square_clt`** (area CLT, kind A1). The limit variance 2 is a Wick number (E z^4 - 1 = 2), but the Lean statement is TendstoInDistribution of sqrt(n)(mean square - 1) to N(0,2): a limit over the growing width axis (compute_not_prove (U)). A moment procedure would give the variance at one n, not the convergence in distribution.

`formal/TensorEngine/Generated/CLT.lean:34` (QUOTED)
```lean
def netsor_first_layer_square_clt_identity : Prop :=
  TendstoInDistribution
    (fun n (U : Fin n → Fin 2 → ℝ) => Real.sqrt n *
      ((∑ i, Programs.GenX.netH1 U ![1, 0] i ^ 2) / n - 1)) Filter.atTop id
    (fun n => Limits.weightLaw n 2) (gaussianReal 0 2)
```

**2. `relu_he_energy_clt`** (area CLT, kind A1). Variance 5l for the He-scaled ReLU MLP comes from iterating the arc-cosine pair kernel (PAIRKERNEL at each depth) but the statement is a CLT for every l with the layer-to-layer dependence; asymptotic in n and uniform over the depth recursion. CONJECTURE: the constant 5l is the closed-form output of a kernel-recursion schema; the convergence is not.

`formal/TensorEngine/Generated/CLT.lean:65` (QUOTED)
```lean
def relu_he_energy_clt_identity : Prop :=
  ∀ l : ℕ, TendstoInDistribution
    (fun n (ω : Limits.Space 1 n l) => Real.sqrt n *
      (Ops.meanSquare (Limits.fanIn 1 n l)
        (Limits.post 1 n (Real.sqrt 2) Ops.relu (fun _ => 1) l ω) - 1))
    Filter.atTop id (fun n => Limits.law 1 n l) (gaussianReal 0 (5 * (l : ℝ)).toNNReal)
```

**3. `gaussian_conditioning_rank_one`** (area Gaussian, kind G5). Looks Gaussian (iid N(0,v) matrix, one linear observation) but the claim is an equality of image measures: the pair (W x, W (1 - x x^T/|x|^2)) has the product law of a Gaussian vector and the projected matrix law. This is a structural law/independence statement (G5), not an expectation of an explicit function.

`formal/TensorEngine/Generated/Gaussian.lean:68` (QUOTED)
```lean
def gaussian_conditioning_rank_one_identity : Prop :=
  ∀ (n m : ℕ) (v : NNReal) (κ : ℝ) (x : Fin m → ℝ), x ≠ 0 →
    (GaussianCond.law n m v).map (fun W =>
        (Ops.linear κ W x, Matrix.of W * (1 - (∑ j, x j ^ 2)⁻¹ • Matrix.vecMulVec x x)))
      = (Measure.pi fun _ : Fin n => gaussianReal 0 (v * κ ^ 2 * ∑ j, x j ^ 2).toNNReal).prod
          ((GaussianCond.law n m v).map (fun W => Matrix.of W * (1 - (∑ j, x j ^ 2)⁻¹ • Matrix.vecMulVec x x)))
```

**4. `gaussian_poincare_lipschitz`** (area VardimPoincare, kind G5). Var f <= K^2 under the standard Gaussian for EVERY K-Lipschitz f on any finite-dimensional inner product space. Universal over a function class with no explicit integrand; it is a Gaussian IBP/semigroup theorem (G4 root), not an instance a Wick/Stein rewriter can decide.

`formal/TensorEngine/Generated/VardimPoincare.lean:11` (QUOTED)
```lean
def gaussian_poincare_lipschitz_identity : Prop :=
  ∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E]
    [BorelSpace E] {K : NNReal} {f : E → ℝ}, LipschitzWith K f → Var[f; stdGaussian E] ≤ K ^ 2
```

**5. `trained_gaussian_event`** (area TrainedRules, kind G5). Iid N(0,1) matrix Z: on an event Ev the operator norm satisfies |Zv|^2 <= 64(m+n)|v|^2, and P(Ev^c) <= (9 e^-8)^(n+m). This is a net/operator-norm concentration bound for a random matrix (spectral), not a polynomial or half-line Gaussian moment, and it is uniform in the sizes m, n.

`formal/TensorEngine/Generated/TrainedRules.lean:25` (QUOTED)
```lean
def trained_gaussian_event_identity : Prop :=
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (m nn : ℝ → ℕ) (Z : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ),
    (∀ N, iIndepFun (fun q : Fin (m N) × Fin (nn N) => Z N q.1 q.2)) →
    (∀ N i j, HasLaw (Z N i j) (gaussianReal 0 1)) →
    ∀ (sd N : ℝ),
      (∀ ω ∈ Rules.Trained.GaussEv Z N,
        Rules.Trained.OpBound (m N) (nn N) (64 * sd ^ 2) (fun i j => sd * Z N i j ω)) ∧
  ... (truncated, remaining conjuncts in the file)
```

Borderline PART (not NO) cases that expose taxonomy gaps: `gaussian_rms_direction_moment` (#141, E[rms(z)_c rms(z)_c'] = gamma^2 delta; ratio of Gaussians, needs a sphere-law schema), `attention_query_backward_energy_upper` (#147, needs E 1/chi^2_d = 1/(d-2) per unit variance; Gamma/inverse-moment schema).

## 5. Recurring patterns (families)

| family | members | count | per-member proof lines (identity theorem; MEASURED) |
|---|---|---|---|
| Second-moment-of-a-weighted-sum under uncorrelated/independent noise | sde_gradient_noise, convex_mean_plus_noise, attend_noise_lower, sde_frozen_filter_moments, sign_response_sum, sign_sum_second_moment, sign_sum_small_ball, sign_sum_coherent, sign_row_action, keymask_hidden_diagonal, mul_lower_glu | 11 | identity spans (lines): 11, 28, 8, 20, 1, 2, 2, 1, 3, 81, 3 (sum 160; name-prefix theorems incl. helpers 224). Same statement skeleton E(sum w_j X_j)^2 = ..., decided by one DISTFREE-SOS schema. MEASURED (script locate.py). |
| Paley-Zygmund / reverse-Markov / small-ball lower bounds on an event probability | paley_zygmund_finite, paley_zygmund, attention_reverse_markov, attention_spread_radius_event, gaussian_norm_small_ball, gaussian_matrix_small_ball, conditional_gaussian_matrix_small_ball, conditional_event_small_ball | 8 (all AttnBall) | 44, 62, 25, 75, 29, 47, 36, 39 (sum 357; with name-prefix helpers 401). The two PZ statements are the schema; the other six are instances that feed it moments (Wick for the Gaussian ones). Largest bespoke proofs among decidable claims, so the best deletion candidates. |
| Positivity "no cancellation / lower bound" per op | noncancel_correlated, noncancel_sum, noncancel_strict_dominance, centred_sum_noncancel, lerp_lower, offset_lower, contract_self_lower | 7 (Positivity) | 9, 7, 7, 3, 3, 3, 3 (sum 35; name-prefix 91). One-liner moment inequalities per primitive: same shape, a different op body. |
| Norm backward lower bound at init (same statement per normaliser) | rms_norm_backward_lower_init, layer_norm_backward_lower_init, l2_norm_backward_lower_init (plus softmax_backward_lower_init) | 3 (+1) | 3, 3, 3 identity lines each; 16 lines of name-prefix theorems each (48 total). Near-identical statement with a different Ops.*Vjp; one second-moment-through-a-linear-map schema plus the VJP Jacobian would cover them. |
| Per-activation CLT / limit instances | relu_he_energy_clt (variance 5l), linear_chain_energy_clt (2l), homogeneous_energy_clt, layered_energy_clt, shifted_tanh_mlp_readout_clt, shifted_tanh_cos_joint_clt, shifted_tanh_layered_cos_clt | 7 (CLT) | 2, 2, 3, 2, 2, 2, 2 identity lines (15); name-prefix 14, 20, 54, 27, 2, 2, 2. Same A1 statement, activation as data; the activation-specific content is the constant (variance), a moment-calculus output, while the convergence is the shared CLT engine (CLT area 9408 proof lines). |
| CLT/Gram/NETSOR witnesses with concrete variances | linear_mlp_gram_clt_witness, linear_netsor_clt_witness, duplicated_mlp_gram_clt_witness | 3 (CLT) | 2, 2, 2 lines (name-prefix 17, 29, 24). Concrete covariance values 1, 2, 4, 2: pure moment computations wrapped in A1/S1 shells. |
| Opaque Statement definitions (claim = a named `Rules.*Statement`/`LimitStatement`) | adam_actions, sign_coherent_actions, muon_actions, sgd_actions, update_gains_cover, transformer_adam_limit, transformer_adam_feature_learning, transformer_adam_qk_step1_law | 8 | 3, 2, 1, 1, 2, 2, 2, 2 lines. The Lean Prop is a single constant, so the claim body cannot be classified from `lean` alone; classification used the `statement` text (R1/A1, S1). |
| Optimizer x architecture instances of one trained-rule theorem | rule_model_mlp2_{trained, adam_trained, muon_trained} x {plain, _gaussian}; trained_nonvacuous, trained_nonvacuous_history, trained_nonvacuous_history_muon | 6 + 3 | 2, 4, 3, 3, 4, 4 lines (20) and 5, 6, 6 (17). The same skeleton instantiated per optimizer: Adam vs Muon statements are identical up to the optimizer hypothesis. |
| Program-limit families (A1) around one engine | vardim_borel_* (12; 79 lines), vardim_feedback_* (12; 34), cdc_* (21; 83), netsor_* (31; 187), muon_batch_* (8; 37), attention_adam_* (11; 37), transformer_adam_* (9; 26), training_* (8; 29), TP4bMu *_mu_limit (13; 39), TPCor NTK/GP (16; 32) | ~140 | Median 3 identity lines each: they are thin wrappers over shared engines (Proofs/CLT 9408, TPCor 17218, MuonBatch 4883, AttentionAdam 4893 lines). Out of scope for moment calculus (limit calculus swarm). |
| Witness / counterexample / non-vacuity claims | all `*_witness`, `*_nonvacuous*`, `*_counterexample*` names (36 claims, 233 identity lines); kind S1: 35 claims, 259 lines | 36 | Concrete configurations proving hypotheses satisfiable or a stated paper rule false (e.g. relu_positive_product_counterexample, sign_noncancellation_counterexamples). Several involve explicit finite laws or Gaussian moments (sign_stein_witness: E X sign(X+Y)=1/sqrt(pi), E Z^4=3) and would be one-line calls to the moment procedure. |
| SDE filter/schedule real algebra (P1, symbolic k) | sde_beta_clock, sde_beta_clock_kernel, sde_filtered_noise, sde_step_diffusion, sde_filter_partial_sum | 5 (Schedules, FilterKernels) | 52, 24, 83, 30, 65 identity lines (254; name-prefix 298). Not moment statements (deterministic geometric-weight sums); largest P1 proofs, but time-calculus territory (out of scope). |

Caveat on proof lines (MEASURED; interpretation labelled estimate): the identity theorem is often a 1-3 line wrapper around helpers in the same file or in shared libraries (median 3 lines, max 92; sum over all 356 claims 2915). Per-claim spans measure the surface only. For the 22 YES claims the identity spans sum to 387 lines (482 including theorems whose name starts with the claim name); for the 52 YES+PART claims 752 (1205). These are the upper-bound-by-name cost of what a decidable-moment procedure could replace for this slice (estimate: helper lemmas under other names are not attributed, per the instructions).

## Verification of the TSV (commands run)

See the final lines of the lead report; reproducible with `wc -l`, `cut -f5 | sort | uniq -c` on census1.tsv. Scripts: `scratch/locate.py`, `scratch/build.py`, `scratch/mkmd.py`, hand classification `scratch/cls_a.txt` (index|KIND|secondary|MD|PROCEDURE|reason, index = position in slice1.json).
