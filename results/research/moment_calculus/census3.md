# Census 3 (slice3.json, 355 claims)

Method: every claim's `lean` and `statement` read and classified by judgement (batches printed with scratch/show3.py, labels in scratch/census3_labels.txt; no keyword classifier). Proof spans measured by scratch/proofs3.py (index of every `theorem`/`lemma` under formal/TensorEngine, span = theorem line to next top-level declaration, theorem names from `Claim.theorems()` = identity, scaling, facts). Area proof lines: `wc -l` of Proofs/<proof_module>.lean plus Proofs/<proof_module>/**/*.lean (scratch/areas3.json). Python lines: `wc -l` of the claim module. All numbers MEASURED unless marked ESTIMATE.

Conventions used (my judgement, not in TAXONOMY): MOMENT_DECIDABLE is YES/PART only where there is a moment/expectation/law content; pure pointwise or finite-sum claims (P1) are NO (not moment statements) and carry PROCEDURE POINTWISE-RCF only when pointwise real algebra with finitely many scalars would decide them. A claim is YES only if all conjuncts are covered by listed procedures (a `+` is not used; the main one is named). Symbolic exponents in L^p norms, symbolic depth/width recurrences, tails of operator norms, limits and program semantics are NO. One procedure outside the fixed list was needed: GAUSSLAW (pushforward of Gaussian law by a linear map / orthogonal projection / conditioning), used for 1 claim (G5 structural facts).

## 1. Counts by KIND

| KIND | count | YES | PART | NO | PROCEDURE counts |
|---|---|---|---|---|---|
| G1 | 5 | 1 | 1 | 3 | none:3, QUAD:1, WICK:1 |
| G2 | 7 | 1 | 2 | 4 | none:4, HALFLINE:2, QUAD:1 |
| G3 | 1 | 1 | 0 | 0 | PAIRKERNEL:1 |
| G4 | 3 | 1 | 1 | 1 | STEIN:2, none:1 |
| G5 | 6 | 1 | 0 | 5 | none:5, GAUSSLAW:1 |
| N1 | 3 | 2 | 1 | 0 | QUAD:3 |
| D1 | 37 | 19 | 9 | 9 | DISTFREE-SOS:22, none:9, POINTWISE-RCF:5, HALFLINE:1 |
| P1 | 74 | 0 | 0 | 74 | none:70, POINTWISE-RCF:4 |
| A1 | 136 | 0 | 0 | 136 | none:136 |
| R1 | 21 | 0 | 1 | 20 | none:20, POINTWISE-RCF:1 |
| S1 | 43 | 0 | 1 | 42 | none:42, PAIRKERNEL:1 |
| X1 | 19 | 0 | 0 | 19 | none:19 |
| total | 355 | 26 | 16 | 313 | none:309, DISTFREE-SOS:22, POINTWISE-RCF:10, QUAD:5, HALFLINE:3, STEIN:2, PAIRKERNEL:2, WICK:1, GAUSSLAW:1 |

Taxonomy codes: G1 POLY-GAUSS, G2 NONLIN-GAUSS, G3 PAIR-GAUSS, G4 STEIN, G5 GAUSS-STRUCT, N1 NUMERIC, D1 DIST-FREE, P1 POINTWISE, A1 ASYMPTOTIC, R1 RECURSION, S1 META, X1 OTHER (here X1 = abc/abcd exponent-space classification: linear arithmetic and polyhedral geometry of parametrisation exponents, TP4Class/TP4bDich).

Headline: 26 YES + 16 PART of 355 (11.8%); 293 claims (83%) are limits, program semantics, exponent geometry, recurrences or deterministic algebra, outside any moment calculus.

## 2. Per-area table

proof lines = area total (Proofs/<module>.lean + subdirectory, includes shared helpers); identity span = sum of bespoke theorem spans of the area's claims (all parts: identity/scaling/facts).

hosting = distinct files that contain the area's claim theorems (count, total lines); differs from the proof-module total when proofs live in other-named files (e.g. TP4bDich, AdamLimit).

| area | claims | dominant kinds | Python lines | proof lines (area module) | hosting files (lines) | bespoke span lines (sum) | YES | PART | YES+PART |
|---|---|---|---|---|---|---|---|---|---|
| TP4Class | 46 | A1:23, X1:16, S1:5 | 748 | 22783 (22 files) | 1 (172) | 115 | 0 | 0 | 0 |
| Blocks | 44 | A1:29, S1:9, P1:3 | 1639 | 32193 (144 files) | 1 (242) | 178 | 0 | 0 | 0 |
| TP4bDich | 33 | A1:24, X1:3, P1:3 | 642 | 109 (1 files) | 1 (109) | 66 | 1 | 0 | 1 |
| DepthRay | 23 | A1:9, P1:7, G5:2 | 753 | 13939 (36 files) | 1 (109) | 77 | 1 | 0 | 1 |
| Calculus | 19 | P1:15, R1:4 | 1009 | 1756 (7 files) | 1 (746) | 581 | 0 | 0 | 0 |
| ActLower | 17 | D1:8, G2:4, N1:3 | 667 | 2041 (11 files) | 1 (283) | 188 | 5 | 9 | 14 |
| NoRank | 16 | A1:11, S1:5 | 735 | 2515 (8 files) | 1 (103) | 68 | 0 | 0 | 0 |
| Pairing | 14 | P1:8, R1:4, D1:2 | 452 | 920 (2 files) | 1 (599) | 498 | 2 | 0 | 2 |
| TrainedAttention | 13 | A1:6, S1:2, R1:1 | 583 | 8194 (55 files) | 1 (102) | 53 | 1 | 1 | 2 |
| PreNormLimit | 12 | A1:9, P1:2, S1:1 | 620 | 5250 (27 files) | 1 (133) | 106 | 0 | 0 | 0 |
| AdamLimit | 11 | A1:5, S1:4, P1:1 | 414 | 84 (1 files) | 1 (84) | 47 | 0 | 0 | 0 |
| StreamMix | 11 | P1:8, D1:2, A1:1 | 558 | 2121 (1 files) | 1 (2121) | 388 | 2 | 0 | 2 |
| Attention | 10 | D1:7, P1:3 | 561 | 293 (1 files) | 1 (293) | 182 | 6 | 1 | 7 |
| Linear | 9 | P1:5, D1:4 | 405 | 343 (1 files) | 2 (437) | 294 | 4 | 0 | 4 |
| NormLimit | 9 | A1:4, S1:3, P1:2 | 411 | 3001 (24 files) | 1 (83) | 54 | 0 | 0 | 0 |
| VardimUniform | 9 | D1:6, G5:2, P1:1 | 231 | 50 (1 files) | 1 (50) | 33 | 0 | 0 | 0 |
| BlockDepthTwo | 8 | A1:6, G1:2 | 253 | 9765 (55 files) | 1 (41) | 24 | 0 | 0 | 0 |
| ResidualLimit | 7 | A1:5, S1:1, P1:1 | 327 | 3031 (22 files) | 1 (65) | 42 | 0 | 0 | 0 |
| AdamSdeVariants | 7 | R1:4, G2:2, P1:1 | 187 | 416 (1 files) | 1 (416) | 272 | 0 | 0 | 0 |
| AdamPositions | 6 | G4:2, G3:1, G1:1 | 245 | 1226 (8 files) | 1 (63) | 38 | 3 | 2 | 5 |
| Decay | 5 | R1:3, P1:2 | 196 | 443 (1 files) | 1 (443) | 6 | 0 | 0 | 0 |
| Solver | 4 | S1:4 | 182 | 33845 (163 files) | 1 (1007) | 24 | 0 | 0 | 0 |
| Stability | 4 | A1:4 | 199 | 35 (1 files) | 1 (35) | 17 | 0 | 0 | 0 |
| Soundness | 4 | S1:4 | 103 | 25 (1 files) | 1 (25) | 10 | 0 | 0 | 0 |
| SpreadAttention | 4 | P1:4 | 171 | 500 (1 files) | 1 (500) | 156 | 0 | 0 | 0 |
| LoraOnset | 3 | R1:2, G5:1 | 84 | 172 (1 files) | 1 (172) | 161 | 1 | 0 | 1 |
| DepthMix | 2 | P1:2 | 143 | 131 (1 files) | 1 (131) | 100 | 0 | 0 | 0 |
| FilterWitnesses | 2 | R1:1, D1:1 | 58 | 312 (1 files) | 1 (312) | 52 | 0 | 2 | 2 |
| Fixpoint | 2 | S1:2 | 69 | 372 (2 files) | 1 (330) | 74 | 0 | 0 | 0 |
| AttentionScale | 1 | D1:1 | 97 | 1211 (5 files) | 1 (28) | 14 | 0 | 1 | 1 |
| total (30 areas) | 355 | | 12742 | 147076 | | 3918 | 26 | 16 | 42 |

Areas containing at least one YES/PART claim: 12 (ActLower, AdamPositions, Attention, AttentionScale, DepthRay, FilterWitnesses, Linear, LoraOnset, Pairing, StreamMix, TP4bDich, TrainedAttention); their Python lines 5105, area proof lines 30881. 
CAVEAT (measured): area proof totals are dominated by areas whose claims are NO (Blocks 32193, Solver 33845, TP4Class 22783, DepthRay 13939 lines); only a small part of the YES/PART areas' proof lines is the moment algebra itself, and bespoke spans are tiny because identity theorems delegate to shared lemmas (e.g. `linear_init_forward_identity_holds` is a 4-line wrapper over `linear_init_forward_pairwise`, Proofs/Linear.lean:52-56). So bespoke span lines UNDERSTATE the true per-claim cost; area totals OVERSTATE it. Truth for the YES set is between (ESTIMATE, not measured).

Bespoke spans of the YES claims: total 353 lines, median 10.0; PART: total 212, median 6.5; all claims: total 3918, median 4 (measured, scratch/rows3.json).

## 3. TSV

results/research/moment_calculus/census3.tsv (columns: name, area, KIND, secondary, MOMENT_DECIDABLE, PROCEDURE, proof file:line spans of identity then other theorem parts, summed span lines, reason). Spans are paths under formal/TensorEngine/.

## 4. Ten representative YES claims

**linear_init_forward** (Linear, D1, YES). Procedure: DISTFREE-SOS: expand the square, kill cross terms by the stated orthogonality, factor by independence. QUOTED formal/TensorEngine/Generated/Linear.lean:14
```lean
def linear_init_forward_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (m n : ℕ) (k s : ℝ) (W : Fin m → Fin n → Ω → ℝ) (x : Fin n → Ω → ℝ) (i : Fin m),
    (∀ j, MemLp (W i j) 2) →
    (∀ j, MemLp (x j) 2) →
    (∀ j j', j ≠ j' → ∫ ω, W i j ω * W i j' ω = 0) →
    (∀ j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) →
    IndepFun (fun ω j => W i j ω) (fun ω j => x j ω) →
    ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => x j ω) i) ^ 2
      = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (x j ω) ^ 2)
```

**contract_self_diagonal** (Attention, D1, YES). Procedure: DISTFREE-SOS: coherent mean, fourth-moment variance, Cauchy-Schwarz; hypotheses are explicit moments. QUOTED formal/TensorEngine/Generated/Attention.lean:82
```lean
def contract_self_diagonal_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (T d : ℕ) (factor s : ℝ) (x : Fin T → Fin d → Ω → ℝ) (q : Fin T),
    (∀ c, Integrable (fun ω => x q c ω ^ 2)) →
    (∀ c, ∫ ω, x q c ω ^ 2 = s ^ 2) →
    ∫ ω, Ops.contract factor (fun q' c => x q' c ω) (fun q' c => x q' c ω) q q = factor * ((d : ℝ) * s ^ 2) ∧
    (∀ (Tq Tk : ℕ) (a : Fin Tq → Fin d → Ω → ℝ) (b : Fin Tk → Fin d → Ω → ℝ) (q' : Fin Tq) (k : Fin Tk) (ρ : ℝ),
      (∀ c, Integrable (fun ω => a q' c ω * b k c ω)) →
      (∀ c, ∫ ω, a q' c ω * b k c ω = ρ) →
      ∫ ω, Ops.contract factor (fun i c => a i c ω) (fun j c => b j c ω) q' k = factor * ((d : ℝ) * ρ) ∧
      (MemLp (fun ω => Ops.contract factor (fun i c => a i c ω) (fun j c => b j c ω) q' k) 2 →
        (factor * ((d : ℝ) * ρ)) ^ 2 ≤ ∫ ω, (Ops.contract factor (fun i c => a i c ω) (fun j c => b j c ω) q' k) ^ 2)) ∧
    (∀ κ : ℝ, (∀ c c', Integrable (fun ω => x q c ω ^ 2 * x q c' ω ^ 2)) →
      (∀ c, ∫ ω, x q c ω ^ 4 = κ * s ^ 4) →
  ...
```

**batch_gradient_iid** (Pairing, D1, YES). Procedure: DISTFREE-SOS: second moment of a sum of pairwise-independent terms. QUOTED formal/TensorEngine/Generated/Pairing.lean:161
```lean
def batch_gradient_iid_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (P m n : ℕ) (δ : Fin P → Fin m → Ω → ℝ) (x : Fin P → Fin n → Ω → ℝ) (μ s : Fin m → Fin n → ℝ),
    (∀ p q, p ≠ q → IndepFun (fun ω => ((fun i => δ p i ω), (fun j => x p j ω)))
        (fun ω => ((fun i => δ q i ω), (fun j => x q j ω)))) →
    (∀ p i j, MemLp (fun ω => δ p i ω * x p j ω) 2) →
    (∀ p i j, ∫ ω, δ p i ω * x p j ω = μ i j) →
    (∀ p i j, ∫ ω, (δ p i ω * x p j ω) ^ 2 = s i j) →
    ∫ ω, ∑ i, ∑ j, (∑ p, δ p i ω * x p j ω) ^ 2
      = (P : ℝ) * ∑ i, ∑ j, s i j + (P : ℝ) * ((P : ℝ) - 1) * ∑ i, ∑ j, μ i j ^ 2
```

**positions_stein** (AdamPositions, G4, YES). Procedure: STEIN: E[X s(G)] = (<a,b>/|a|^2) E[G s(G)] for jointly Gaussian linear functionals, then sign case. QUOTED formal/TensorEngine/Generated/AdamPositions.lean:13
```lean
def positions_stein_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {R : ℕ} (Z : Fin R → Ω → ℝ), AdamPositions.StdNoise Z → ∀ (a b : Fin R → ℝ), ∑ l, a l * a l ≠ 0 →
      (∀ s : ℝ → ℝ, Measurable s → (∀ x, |s x| ≤ 1) →
        ∫ ω, AdamPositions.lin b Z ω * s (AdamPositions.lin a Z ω)
          = ((∑ l, a l * b l) / ∑ l, a l * a l) * ∫ ω, AdamPositions.lin a Z ω * s (AdamPositions.lin a Z ω)) ∧
      ∫ ω, AdamPositions.lin b Z ω * Real.sign (AdamPositions.lin a Z ω)
        = Real.sqrt (2 / Real.pi) * (∑ l, a l * b l) / Real.sqrt (∑ l, a l * a l)
```

**positions_sign_action** (AdamPositions, G3, YES). Procedure: PAIRKERNEL (arcsine/orthant for E[x sign G]) with STEIN for cross terms and independence across coordinates. QUOTED formal/TensorEngine/Generated/AdamPositions.lean:24
```lean
def positions_sign_action_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n R K : ℕ} (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K) (Z : Fin n → Fin R → Ω → ℝ),
    (∀ j, AdamPositions.StdNoise (Z j)) → iIndepFun (fun j ω l => Z j l ω) → AdamPositions.posVar A g ≠ 0 →
    (∫ ω, (∑ j, AdamPositions.lin (A q) (Z j) ω * Real.sign (∑ k, g k * AdamPositions.lin (A k) (Z j) ω)) ^ 2
        = n * (n - 1) * ((2 / Real.pi) * AdamPositions.posGamma A g q ^ 2 / AdamPositions.posVar A g) + n * AdamPositions.gram A q q) ∧
    (∀ j, (∫ ω, AdamPositions.lin (A q) (Z j) ω * Real.sign (∑ k, g k * AdamPositions.lin (A k) (Z j) ω)) ^ 2
        = (2 / Real.pi) * AdamPositions.posGamma A g q ^ 2 / AdamPositions.posVar A g) ∧
    (0 < n →
      ∫ ω, ((∑ j, AdamPositions.lin (A q) (Z j) ω * Real.sign (∑ k, g k * AdamPositions.lin (A k) (Z j) ω)) / n
          - Real.sqrt (2 / Real.pi) * AdamPositions.posGamma A g q / Real.sqrt (AdamPositions.posVar A g)) ^ 2
        = (AdamPositions.gram A q q - (2 / Real.pi) * AdamPositions.posGamma A g q ^ 2 / AdamPositions.posVar A g) / n)
```

**positions_linear_step** (AdamPositions, G1, YES). Procedure: WICK: moments of products of linear Gaussian functionals (G/eps). QUOTED formal/TensorEngine/Generated/AdamPositions.lean:60
```lean
def positions_linear_step_identity : Prop :=
  ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n R K : ℕ} (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K) (Z : Fin n → Fin R → Ω → ℝ),
    (∀ j, AdamPositions.StdNoise (Z j)) → iIndepFun (fun j ω l => Z j l ω) → ∀ ε : ℝ, ε ≠ 0 →
    (∀ j, ∫ ω, AdamPositions.lin (A q) (Z j) ω * AdamPositions.linearFirst ε
        (∑ k, g k * AdamPositions.lin (A k) (Z j) ω) = AdamPositions.posGamma A g q / ε) ∧
    (∀ j, ∫ ω, (AdamPositions.lin (A q) (Z j) ω * AdamPositions.linearFirst ε
        (∑ k, g k * AdamPositions.lin (A k) (Z j) ω)) ^ 2
      = (AdamPositions.gram A q q * AdamPositions.posVar A g + 2 * AdamPositions.posGamma A g q ^ 2) / ε ^ 2) ∧
    (∫ ω, (∑ j, AdamPositions.lin (A q) (Z j) ω * AdamPositions.linearFirst ε
        (∑ k, g k * AdamPositions.lin (A k) (Z j) ω)) ^ 2
      = (n * AdamPositions.gram A q q * AdamPositions.posVar A g + n * (n + 1) * AdamPositions.posGamma A g q ^ 2) / ε ^ 2) ∧
    (0 < n → ∫ ω, ((∑ j, AdamPositions.lin (A q) (Z j) ω * AdamPositions.linearFirst ε
        (∑ k, g k * AdamPositions.lin (A k) (Z j) ω)) / n - AdamPositions.posGamma A g q / ε) ^ 2
  ...
```

**act_abs_mean** (ActLower, G2, YES). Procedure: HALFLINE: pointwise pair identity |act(z)|+|act(-z)|=|z| plus symmetry plus closed-form E|z| (half-line moment). QUOTED formal/TensorEngine/Generated/ActLower.lean:201
```lean
def act_abs_mean_identity : Prop :=
  ∀ (v : NNReal),
    ∫ z, |Ops.silu z| ∂(gaussianReal 0 v) = (∫ z, |z| ∂(gaussianReal 0 v)) * ((1 : ℝ) / 2) ∧
      ∫ z, |Ops.gelu z| ∂(gaussianReal 0 v) = (∫ z, |z| ∂(gaussianReal 0 v)) * ((1 : ℝ) / 2)
```

**act_hardswish_lower** (ActLower, D1, YES). Procedure: POINTWISE-RCF on the symmetrised pair (hardswish(z)^2+hardswish(-z)^2 lies in [z^2/2, z^2], piecewise polynomial in z) then integrate against any symmetric law. QUOTED formal/TensorEngine/Generated/ActLower.lean:173
```lean
def act_hardswish_lower_identity : Prop :=
  ∀ (μ : Measure ℝ), μ.map (fun z => -z) = μ → Integrable (fun z : ℝ => z ^ 2) μ →
      ((1 : ℝ) / 4) * ∫ z, z ^ 2 ∂μ ≤ ∫ z, (Ops.hardswish z) ^ 2 ∂μ ∧
        ∫ z, (Ops.hardswish z) ^ 2 ∂μ ≤ ((1 : ℝ) / 2) * ∫ z, z ^ 2 ∂μ
```

**act_gaussian_brackets** (ActLower, N1, YES). Procedure: QUAD: certified rational bracketing of E phi(z)^2, E phi'(z)^2 over a variance box (the claim is the checker soundness statement). QUOTED formal/TensorEngine/Generated/ActLower.lean:222
```lean
def act_gaussian_brackets_identity : Prop :=
  ∀ (a b lo hi : ℚ) (v : ℝ), (a : ℝ) ≤ v → v ≤ b →
    (ActLower.bracketOk .tanhSq a b lo hi = true →
      (lo : ℝ) ≤ ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
        ∫ z, (Ops.tanhAct z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
    (ActLower.bracketOk .siluSq a b lo hi = true →
      (lo : ℝ) ≤ ∫ z, (Ops.silu z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
        ∫ z, (Ops.silu z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
    (ActLower.bracketOk .sigmoidSq a b lo hi = true →
      (lo : ℝ) ≤ ∫ z, (Ops.sigmoid z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
        ∫ z, (Ops.sigmoid z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
    (ActLower.bracketOk .reluD a b lo hi = true →
      (lo : ℝ) ≤ ∫ z, (Ops.reluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ∧
        ∫ z, (Ops.reluVjp 1 z) ^ 2 ∂(gaussianReal 0 v.toNNReal) ≤ hi) ∧
  ...
```

**lora_gaussian_projection_law** (LoraOnset, G5, YES). Procedure: GAUSSLAW (outside the fixed list): pushforward of an iid Gaussian matrix by x -> A x is a product Gaussian of variance v|x|^2. QUOTED formal/TensorEngine/Generated/LoraOnset.lean:13
```lean
def lora_gaussian_projection_law_identity : Prop :=
  ∀ {n r : ℕ} (v : NNReal) (x : Fin n → ℝ),
    let rowLaw := Measure.pi fun _ : Fin r => gaussianReal 0 (v * ∑ j, x j ^ 2).toNNReal
    ((GaussianCond.law r n v).map (fun A => Ops.linear 1 A x) = rowLaw) ∧
    ((GaussianCond.law r n v).map (fun A => ∑ k, (Ops.linear 1 A x k) ^ 2) =
      rowLaw.map (fun u => ∑ k, u k ^ 2))
```

## 4b. Five hard NO cases in Gaussian-looking territory

- **adam_sde_scaled_susceptibility_bounds** (AdamSdeVariants, G2; QUOTED formal/TensorEngine/Generated/AdamSdeVariants.lean:29): E[xi_k^2/(sqrt(sum_l c_l xi_l^2)+e)] for iid N(0,1) with symbolic n, weights a,c (sum c = 1): the integrand is a ratio with a square root of a random quadratic form; the claim is two-sided bounds uniform in n and c, proved by Jensen/concentration. No closed form, symbolic dimension rules out quadrature (CONJECTURE: Laplace/Fourier tier could handle fixed n only).
- **block_depth_two_correlation** (BlockDepthTwo, G1; QUOTED formal/TensorEngine/Generated/BlockDepthTwo.lean:114): Exact E[corr^2] = ms(u) ms(v)(1+c^2)^(L-1)/n at iid Gaussian blocks: Wick-computable for each fixed L, but the claim is for symbolic depth L (a recursion over the growing axis, compute_not_prove's U); needs an induction/transfer-matrix rule, not a moment evaluation.
- **trained_attention_gaussian_event** (TrainedAttention, G5; QUOTED formal/TensorEngine/Generated/TrainedAttention.lean:81): Probability that Gaussian init satisfies operator-norm and chi-square events with explicit (81 e^-8)^n tails: tail/net arguments (epsilon-nets, Chernoff), not moments of fixed polynomials; symbolic n.
- **block_zdot_stein** (Blocks, G4; QUOTED formal/TensorEngine/Generated/Blocks.lean:161): Stein form of the zdot coefficient of the embedded limit program: the left side is the engine's limit-program object (Programs.GenX.pg of thetaStarG) so deciding the equality requires the limit calculus; the right side is a Gaussian integral that Stein would handle.
- **act_kernel_pos** (ActLower, G2; QUOTED formal/TensorEngine/Generated/ActLower.lean:260): Positivity of q_{l+1} = sigma^2 E phi(sqrt(q_l) Z)^2 for ALL layers l and all continuous polynomially-bounded phi that is nonzero somewhere: each step is a Gaussian expectation, but the claim quantifies over phi and over l (induction), so no fixed-parameter evaluation decides it.

## 5. Recurring families

| family | members | kinds / YES / PART | bespoke span lines per member (min / median / max; total) | note |
|---|---|---|---|---|
| Second moment of a linear form with pairwise-orthogonal / uncorrelated (mean+noise) terms, E[(sum c_i u_i)^2] = ... | 13 | {'D1': 13}; YES 13, PART 0 | 2 / 11 / 18; 142 | all YES/DISTFREE-SOS; near-verbatim hypothesis list (MemLp 2, pairwise orthogonal, mean zero, second moment s^2) |
| Symmetric-law pointwise bracket E phi(z)^2 in [lo*m, hi*m] per activation | 4 | {'D1': 4}; YES 1, PART 3 | 5 / 5 / 6; 21 | identical statement up to the activation; only hardswish is YES (piecewise polynomial), the rest PART (transcendental pointwise bracket) |
| Independent-gradient factorisation E[(G phi'(X))^2] = E G^2 E phi'^2 plus Gaussian bounds | 3 | {'D1': 3}; YES 0, PART 3 | 10 / 12 / 41; 63 | PART/DISTFREE-SOS |
| Gaussian E phi(z)^2 bounds uniform in variance | 4 | {'N1': 2, 'G2': 2}; YES 1, PART 3 | 5 / 8 / 27; 48 | PART/QUAD; act_gaussian_brackets is the checker that discharges the others' interval cases |
| Leaky-ReLU / softmax / deterministic pointwise bounds (P1 with meanSquare or finite sums) | 10 | {'P1': 10}; YES 0, PART 0 | 2 / 19 / 84; 345 | P1, NO |
| Pairing claims per optimizer (first-step pairing <G,U> >= 0) | 9 | {'P1': 7, 'R1': 2}; YES 0, PART 0 | 7 / 48 / 69; 325 | P1/R1, NO; one per optimizer descriptor |
| Calculus: scale-invariance / damping homogeneity per optimizer | 6 | {'R1': 2, 'P1': 4}; YES 0, PART 0 | 7 / 11 / 32; 89 | P1/R1, NO |
| Residual vs pre-norm limit pairs (same statement, pre-norm adds eps, gamma) | 14 | {'A1': 10, 'S1': 2, 'P1': 2}; YES 0, PART 0 | 3 / 5 / 13; 98 | A1/S1/P1, NO; 7 of 14 are copies of the other 7 with the pre-norm stream |
| Norm/Adam/Residual/PreNorm MLP quadruple: executed / gradient_is_derivative / t_steps_limit / tanh_logistic | 11 | {'S1': 4, 'P1': 3, 'A1': 4}; YES 0, PART 0 | 3 / 5 / 9; 52 | same three-part template (exact executed = program semantics at every width; HasDerivAt gradients; Tendsto limit) instantiated per architecture; all NO |
| NETSOR master theorem variants (in probability, a.s., complete, vectors, all degrees) | 11 | {'A1': 11}; YES 0, PART 0 | 2 / 3 / 14; 44 | A1, NO |
| Block attention/MoE limit witnesses (same Tendsto template, different Spec) | 15 | {'A1': 15}; YES 0, PART 0 | 3 / 4 / 9; 64 | A1, NO; 15 claims, one template: Tendsto of the averaged statistic to blockLimit |
| TP4 abc polyhedron/facet claims (exponent geometry) | 16 | {'X1': 16}; YES 0, PART 0 | 2 / 2 / 2; 32 | X1, NO; linear arithmetic in exponent space, not moments |
| TP4 stability/feature-learning iff statements (same hypotheses `Pseudostable`, `paperActivations`, one conclusion each) | 23 | {'A1': 23}; YES 0, PART 0 | 2 / 2 / 13; 68 | A1, NO; each is a one-line iff on top of a shared master theorem |
| TP4b exponent-test dichotomy iff statements and clipped / NT limit family | 24 | {'A1': 24}; YES 0, PART 0 | 2 / 2 / 2; 48 | A1, NO |
| Solver certificate soundness (checker true -> semantic fact) | 4 | {'S1': 4}; YES 0, PART 0 | 2 / 6 / 10; 24 | S1, NO; already the verified-core pattern |
| AdEMAMix variants of Adam SDE bounds (same hypotheses b1,b2,b3,alpha,bmin,e, iid N(0,1)) | 5 | {'R1': 3, 'G2': 2}; YES 0, PART 0 | 18 / 53 / 72; 235 | R1/G2, NO |

Per-member proof lines (name: lines) for the first family (the one a moment calculus would replace): linear_init_forward: 7, linear_backward_random: 16, grouped_member_sum: 11, attend_mean_plus_noise: 9, contract_backward_keys: 18, contract_backward_queries: 18, attend_backward_values: 11, attend_backward_probs: 9, weighted_sum_orthogonal: 14, coefficient_gradient: 13, trained_attention_glin: 3, batch_gradient_iid: 11, prefix_l2: 2.

Per-member for the symmetric-law bracket family: act_silu_lower: 6, act_gelu_lower: 5, act_gelu_tanh_lower: 5, act_hardswish_lower: 5.

Reading the spans: members of the first family have 2-18 bespoke lines because each identity theorem is a thin wrapper (e.g. trained_attention_glin 3, prefix_l2 2) over shared helpers kept in the area file or Proofs/Common; the real moment algebra for that family is inside Proofs/Linear.lean (343 lines, 2 claim-hosting files 437), Proofs/Attention.lean (293), Proofs/Pairing.lean (920, 2 files), Proofs/StreamMix.lean (2121). One schema (expand square, cross terms vanish by orthogonality/independence) would replace the ~140 bespoke lines plus the per-area helper copies (ESTIMATE of helper share not measured).
