# Proof text duplication across per-case directories

Measurement only (read-only on `formal/`). Scripts: `/tmp/claude-0/s/139149184927/scratchpad/measure/{dup,shingle,report}.py`.

## Method

- Unit = top-level dir of `Proofs/`, except `Programs/<X>` which is its own unit (files at the top level of `Proofs/` are not per-case dirs and are excluded). 2595 `.lean` files, 587,724 lines in `Proofs/`; 2448 files / 461,458 non-blank, non-comment lines sit in units.
- Normalisation: strip `--` and `/- -/` comments, collapse whitespace, drop blank lines, replace the camel-case words of the file's own directory name (e.g. `Adam`, `Muon`, `Batch`, `Net`, `Clip`, `Mom`; excluding generic `Limit/Basic/Defs/Core`) by `@`. "Strict" keeps other identifiers; "loose" also maps numerals to 0 and identifiers of length <= 2 to `v`.
- Family = a basename occurring in >= 2 units. Pairwise: difflib ratio on normalised line lists (autojunk off), and share_X->Y = fraction of X's lines with an exactly equal normalised line in Y.
- Unit clustering: non-trivial lines (>= 25 chars, not `by/simp/intro/·/exact/...`) shared between units; plus a token 12-gram shingle measure (loose identifiers) that is robust to line breaking.
- Template-duplicate estimate: non-trivial line whose normalised form occurs in another unit (any file), or in another unit's same-basename file.

## 1. Families (basename in >= 2 units)

239 basenames occur in >= 2 units, holding 200116 lines (34% of Proofs/ lines, 587,724 total). Top 30 by lines; `mean` = mean over unit pairs of the average of the two directed line shares, `max pair` gives ratio / share a->b / share b->a.

| file | units | lines | mean share | most similar pair | ratio | a->b | b->a |
|---|---|---|---|---|---|---|---|
| Limit.lean | 25 | 9320 | 0.08 | PreNormLimit / ResidualLimit | 0.63 | 0.62 | 0.64 |
| Defs.lean | 37 | 5279 | 0.13 | AdamBatch / Programs/Adam | 0.44 | 0.47 | 0.42 |
| Witness.lean | 24 | 4666 | 0.07 | MuonBatch / PreNormLimit | 0.21 | 0.19 | 0.32 |
| Master.lean | 15 | 4423 | 0.06 | Programs/NonSmooth / Programs/Rate | 0.15 | 0.21 | 0.32 |
| Kernel.lean | 5 | 4237 | 0.07 | Programs / Programs/Degenerate | 0.15 | 0.15 | 0.33 |
| Program.lean | 8 | 3906 | 0.08 | Programs/Stability / Programs/Univ | 0.13 | 0.25 | 0.09 |
| FirstStep.lean | 2 | 3616 | 0.07 | AttentionHeads / TP4Class | 0.00 | 0.14 | 0.01 |
| Maximal.lean | 2 | 3592 | 0.06 | TP4Class / TP4bLimits | 0.01 | 0.07 | 0.06 |
| Concentration.lean | 5 | 3557 | 0.06 | Poincare / Programs/Measurable | 0.03 | 0.07 | 0.11 |
| Witnesses.lean | 3 | 3509 | 0.07 | Programs/Univ / TP4Class | 0.01 | 0.17 | 0.02 |
| Moments.lean | 16 | 3210 | 0.06 | AdamSde / Poincare | 0.05 | 0.21 | 0.07 |
| Stability.lean | 3 | 3073 | 0.05 | Programs/OuterAS / TPCor | 0.01 | 0.05 | 0.07 |
| Exec.lean | 10 | 2926 | 0.10 | NormAdam / Programs/Adam | 0.40 | 0.45 | 0.51 |
| Gaussian.lean | 11 | 2807 | 0.06 | ActLower / Gelu | 0.12 | 0.13 | 0.40 |
| Tangent.lean | 2 | 2397 | 0.06 | Calculus / TP4bLimits | 0.01 | 0.10 | 0.02 |
| Rows.lean | 9 | 2162 | 0.09 | PreNormLimit / ResidualLimit | 0.59 | 0.54 | 0.66 |
| Support.lean | 3 | 2018 | 0.03 | AdamNet / Core | 0.01 | 0.06 | 0.01 |
| Frozen.lean | 5 | 1956 | 0.09 | Programs/Outer / Programs/Univ | 0.13 | 0.19 | 0.12 |
| Pivots.lean | 5 | 1937 | 0.22 | NormAdam / Programs/Adam | 0.46 | 0.43 | 0.62 |
| Gauss.lean | 7 | 1907 | 0.05 | TrainedDeep / TrainedRules | 0.10 | 0.07 | 0.16 |
| Coupling.lean | 6 | 1890 | 0.03 | LearningRateTransfer / Programs/OuterRate | 0.02 | 0.07 | 0.04 |
| Init.lean | 7 | 1845 | 0.09 | AttentionHeads / AttentionLimit | 0.27 | 0.40 | 0.25 |
| Basic.lean | 9 | 1783 | 0.08 | BlockDepthTwo / DepthRay | 0.14 | 0.10 | 0.43 |
| Core.lean | 7 | 1686 | 0.04 | DepthRay / Programs/Muon | 0.06 | 0.06 | 0.10 |
| Net.lean | 13 | 1631 | 0.12 | PreNormLimit / ResidualLimit | 0.52 | 0.53 | 0.58 |
| OrderOne.lean | 2 | 1597 | 0.08 | LearningRateTransfer / UniformInTime | 0.03 | 0.07 | 0.09 |
| MLP.lean | 4 | 1567 | 0.04 | Limits / Rates | 0.05 | 0.12 | 0.09 |
| Congr.lean | 7 | 1529 | 0.15 | NormAdam / Programs/Adam | 0.51 | 0.47 | 0.66 |
| Transfer.lean | 7 | 1521 | 0.05 | Programs/Stability / StableDegree | 0.09 | 0.11 | 0.15 |
| Identify.lean | 3 | 1494 | 0.04 | NoRank / Programs/Measurable | 0.02 | 0.03 | 0.07 |

Units and line counts for the six largest families:

- **Limit.lean**: TP4bLimits 4128, TP4bLimits 382, AttentionAdam 382, TransposeBounds 371, DepthRay 339, Transformer 333, Programs/Training 329, MuonBatch 313, Blocks 303, Programs/Muon 295, Programs/Initial 256, AdamBatch 209, NormAdam 203, Programs/Adam 182, Programs/Measurable 166, AdamNet 158, Programs/Outer 146, AttentionHeads 144, Programs/Univ 128, AttentionLimit 125, TrainingNoAtom 88, LearningRateTransfer 86, BatchLimit 73, PreNormLimit 59, ResidualLimit 52, NormLimit 44
- **Defs.lean**: AdamNet 454, Programs/Training 326, Programs/Adam 304, RatesGeneral 290, AdamBatch 274, VardimPL 222, Programs/General 211, MuonBatch 195, Blocks 181, Programs/Muon 171, NormLimit 171, Programs/Univ 166, Programs/Univ 164, BatchLimit 162, Programs/Univ 153, Programs/Initial 117, Programs/OuterNG 117, RatesPair 117, Limits 114, Programs 105, Blocks 98, Programs/Transpose 95, Programs/NonSmooth 91, UniformInTime 90, Programs/Univ 82, NormAdam 77, Programs/General 71, Programs/Univ 64, Programs/Degenerate 56, StableDegree 53, AdamPositions 46, Programs/Stability 44, Programs/Rate 44, SinkhornSensitivity 44, NetLaw 43, Fixpoint 41, Rates 37, Programs/NoRank 30, LearningRateTransfer 30, Gaussian 25, VardimRate 23, Precision 19, Poincare 19
- **Witness.lean**: ProgramsAS 811, TrainedAttention 466, Blocks 347, Programs/NoRank 337, RatesGeneral 245, TrainedStack 190, Blocks 186, Programs/Univ 180, Programs/Outer 180, SignStein 171, Programs/OuterRate 158, VardimPL 152, UpdateActions 150, BlockDepthTwo 143, Transformer 143, HyperDepth 128, RuleCheck 112, AttentionScale 94, AdamPositions 94, ResidualLimit 86, TrainedRules 67, RatesPair 64, Programs/Measurable 58, MuonBatch 41, PreNormLimit 38
- **Master.lean**: Programs/OuterNG 659, Programs/NonSmooth 495, VardimPL 417, RatesGeneral 364, Programs/Rate 322, Programs 279, Programs/Univ 265, Programs/Univ 247, Programs/Univ 215, Programs/OuterAS 210, Programs/OuterRate 197, Programs/Outer 182, NoRank 172, VardimEpsFree 148, VardimReal 121, Programs/Measurable 71, Programs/NoRank 42
- **Exec.lean**: NormAdam 446, Blocks 382, AdamNet 378, Programs/Adam 344, AdamBatch 343, Programs/Muon 328, NormLimit 228, ProgramsAS 200, MuonBatch 177, AttentionAdam 90
- **Net.lean**: Transformer 296, AttentionHeads 224, TrainedDeep 204, Blocks 153, TrainedAttention 147, AttentionLimit 105, Programs/Stability 100, PreNormLimit 78, MuonBatch 78, BatchLimit 69, ResidualLimit 62, LearningRateTransfer 61, AdamBatch 41

## 2. Pairwise matrices (top families)

### Limit.lean: share of row-unit lines found in column-unit (strict); in brackets the SequenceMatcher ratio

| | TP4bLimits | TransposeBounds | AttentionAdam | DepthRay | Blocks | Programs/Training | MuonBatch | Transformer | Programs/Muon |
|---|---|---|---|---|---|---|---|---|---|
| **TP4bLimits** | - | 0.01 [0.01] | 0.01 [0.01] | 0.03 [0.01] | 0.01 [0.00] | 0.02 [0.01] | 0.01 [0.01] | 0.01 [0.01] | 0.01 [0.01] |
| **TransposeBounds** | 0.08 [0.01] | - | 0.05 [0.03] | 0.05 [0.03] | 0.03 [0.02] | 0.03 [0.03] | 0.05 [0.03] | 0.04 [0.05] | 0.05 [0.03] |
| **AttentionAdam** | 0.12 [0.01] | 0.07 [0.03] | - | 0.06 [0.03] | 0.04 [0.01] | 0.10 [0.03] | 0.06 [0.03] | 0.07 [0.04] | 0.04 [0.02] |
| **DepthRay** | 0.11 [0.01] | 0.04 [0.03] | 0.03 [0.03] | - | 0.04 [0.02] | 0.05 [0.04] | 0.02 [0.02] | 0.03 [0.03] | 0.02 [0.02] |
| **Blocks** | 0.05 [0.00] | 0.03 [0.02] | 0.01 [0.01] | 0.03 [0.02] | - | 0.05 [0.04] | 0.04 [0.04] | 0.02 [0.02] | 0.03 [0.04] |
| **Programs/Training** | 0.11 [0.01] | 0.04 [0.03] | 0.05 [0.03] | 0.06 [0.04] | 0.06 [0.04] | - | 0.05 [0.03] | 0.03 [0.03] | 0.03 [0.03] |
| **MuonBatch** | 0.06 [0.01] | 0.05 [0.03] | 0.03 [0.03] | 0.02 [0.02] | 0.05 [0.04] | 0.04 [0.03] | - | 0.03 [0.03] | 0.23 [0.22] |
| **Transformer** | 0.05 [0.01] | 0.05 [0.05] | 0.06 [0.04] | 0.06 [0.03] | 0.03 [0.02] | 0.03 [0.03] | 0.03 [0.03] | - | 0.03 [0.03] |
| **Programs/Muon** | 0.08 [0.01] | 0.05 [0.03] | 0.03 [0.02] | 0.03 [0.02] | 0.05 [0.04] | 0.03 [0.03] | 0.26 [0.22] | 0.03 [0.03] | - |

### Defs.lean: share of row-unit lines found in column-unit (strict); in brackets the SequenceMatcher ratio

| | Programs/Univ | AdamNet | Programs/Training | VardimPL | Programs/Adam | Programs/General | AdamBatch | Blocks | RatesGeneral |
|---|---|---|---|---|---|---|---|---|---|
| **Programs/Univ** | - | 0.11 [0.03] | 0.09 [0.04] | 0.09 [0.04] | 0.09 [0.04] | 0.11 [0.12] | 0.09 [0.04] | 0.09 [0.06] | 0.07 [0.03] |
| **AdamNet** | 0.02 [0.03] | - | 0.02 [0.02] | 0.03 [0.04] | 0.03 [0.04] | 0.02 [0.03] | 0.03 [0.04] | 0.02 [0.02] | 0.01 [0.01] |
| **Programs/Training** | 0.03 [0.04] | 0.03 [0.02] | - | 0.03 [0.03] | 0.06 [0.06] | 0.03 [0.06] | 0.07 [0.08] | 0.04 [0.05] | 0.03 [0.03] |
| **VardimPL** | 0.04 [0.04] | 0.06 [0.04] | 0.04 [0.03] | - | 0.04 [0.03] | 0.04 [0.05] | 0.04 [0.03] | 0.04 [0.03] | 0.02 [0.02] |
| **Programs/Adam** | 0.05 [0.04] | 0.07 [0.04] | 0.08 [0.06] | 0.05 [0.03] | - | 0.05 [0.06] | 0.42 [0.44] | 0.05 [0.04] | 0.04 [0.03] |
| **Programs/General** | 0.16 [0.12] | 0.13 [0.03] | 0.16 [0.06] | 0.13 [0.05] | 0.16 [0.06] | - | 0.16 [0.07] | 0.18 [0.10] | 0.11 [0.05] |
| **AdamBatch** | 0.04 [0.04] | 0.07 [0.04] | 0.10 [0.08] | 0.04 [0.03] | 0.47 [0.44] | 0.04 [0.07] | - | 0.05 [0.05] | 0.03 [0.03] |
| **Blocks** | 0.05 [0.06] | 0.07 [0.02] | 0.08 [0.05] | 0.05 [0.03] | 0.06 [0.04] | 0.07 [0.10] | 0.07 [0.05] | - | 0.05 [0.04] |
| **RatesGeneral** | 0.02 [0.03] | 0.02 [0.01] | 0.04 [0.03] | 0.02 [0.02] | 0.03 [0.03] | 0.03 [0.05] | 0.03 [0.03] | 0.03 [0.04] | - |

### Exec.lean: share of row-unit lines found in column-unit (strict); in brackets the SequenceMatcher ratio

| | NormAdam | Blocks | Programs/Muon | AdamBatch | Programs/Adam | AdamNet | NormLimit | ProgramsAS | MuonBatch |
|---|---|---|---|---|---|---|---|---|---|
| **NormAdam** | - | 0.08 [0.03] | 0.12 [0.04] | 0.31 [0.25] | 0.45 [0.40] | 0.04 [0.03] | 0.09 [0.05] | 0.03 [0.02] | 0.04 [0.05] |
| **Blocks** | 0.06 [0.03] | - | 0.07 [0.05] | 0.06 [0.03] | 0.06 [0.02] | 0.06 [0.02] | 0.07 [0.04] | 0.05 [0.02] | 0.04 [0.04] |
| **Programs/Muon** | 0.14 [0.04] | 0.11 [0.05] | - | 0.13 [0.06] | 0.16 [0.06] | 0.06 [0.02] | 0.18 [0.12] | 0.05 [0.03] | 0.19 [0.15] |
| **AdamBatch** | 0.32 [0.25] | 0.06 [0.03] | 0.08 [0.06] | - | 0.37 [0.36] | 0.04 [0.03] | 0.10 [0.06] | 0.04 [0.03] | 0.06 [0.06] |
| **Programs/Adam** | 0.51 [0.40] | 0.07 [0.02] | 0.10 [0.06] | 0.39 [0.36] | - | 0.06 [0.03] | 0.10 [0.07] | 0.05 [0.03] | 0.07 [0.07] |
| **AdamNet** | 0.07 [0.03] | 0.04 [0.02] | 0.03 [0.02] | 0.03 [0.03] | 0.07 [0.03] | - | 0.03 [0.03] | 0.03 [0.03] | 0.07 [0.05] |
| **NormLimit** | 0.12 [0.05] | 0.11 [0.04] | 0.19 [0.12] | 0.14 [0.06] | 0.15 [0.07] | 0.05 [0.03] | - | 0.05 [0.05] | 0.11 [0.08] |
| **ProgramsAS** | 0.05 [0.02] | 0.05 [0.02] | 0.05 [0.03] | 0.05 [0.03] | 0.05 [0.03] | 0.05 [0.03] | 0.06 [0.05] | - | 0.03 [0.04] |
| **MuonBatch** | 0.15 [0.05] | 0.13 [0.04] | 0.28 [0.15] | 0.15 [0.06] | 0.17 [0.07] | 0.12 [0.05] | 0.15 [0.08] | 0.08 [0.04] | - |

### Pivots.lean: share of row-unit lines found in column-unit (strict); in brackets the SequenceMatcher ratio

| | NormAdam | Programs/Muon | Programs/Adam | AdamBatch | MuonBatch |
|---|---|---|---|---|---|
| **NormAdam** | - | 0.11 [0.08] | 0.43 [0.46] | 0.18 [0.20] | 0.07 [0.06] |
| **Programs/Muon** | 0.14 [0.08] | - | 0.15 [0.10] | 0.11 [0.09] | 0.12 [0.14] |
| **Programs/Adam** | 0.62 [0.46] | 0.15 [0.10] | - | 0.28 [0.28] | 0.09 [0.08] |
| **AdamBatch** | 0.40 [0.20] | 0.18 [0.09] | 0.42 [0.28] | - | 0.15 [0.12] |
| **MuonBatch** | 0.16 [0.06] | 0.22 [0.14] | 0.16 [0.08] | 0.18 [0.12] | - |

## 3. Unit-level clustering

Largest 40 units (by normalised lines). `line%` = non-trivial lines shared with any other unit; `12g%` = token 12-grams shared with any other unit; best partner by 12-gram containment (share of this unit's 12-grams found in the partner).

| unit | tokens | nontriv. | line% any | 12g% any | best partner | 12g share | line share |
|---|---|---|---|---|---|---|---|
| TP4bLimits | 467732 | 21492 | 0.03 | 0.10 | TP4Class | 0.04 | 0.01 |
| Solver | 1119893 | 19161 | 0.00 | 0.07 | Programs/Adam | 0.05 | 0.00 |
| LearningRateTransfer | 407990 | 20014 | 0.02 | 0.08 | RatesGeneral | 0.03 | 0.00 |
| Blocks | 427296 | 17218 | 0.06 | 0.12 | TP4bLimits | 0.03 | 0.02 |
| TP4Class | 311895 | 15093 | 0.03 | 0.08 | TP4bLimits | 0.04 | 0.02 |
| RuleCheck | 308334 | 12088 | 0.09 | 0.15 | TrainedRules | 0.06 | 0.06 |
| TPCor | 228900 | 10819 | 0.04 | 0.11 | TP4bLimits | 0.03 | 0.02 |
| Programs/OuterNG | 212710 | 9224 | 0.04 | 0.12 | TP4bLimits | 0.04 | 0.01 |
| DepthRay | 228378 | 8334 | 0.06 | 0.16 | PreNormLimit | 0.04 | 0.01 |
| Core | 153388 | 6958 | 0.01 | 0.04 | LearningRateTransfer | 0.02 | 0.01 |
| Programs/Univ | 175748 | 7066 | 0.07 | 0.18 | Blocks | 0.05 | 0.02 |
| VardimRate | 149079 | 6604 | 0.05 | 0.16 | VardimPL | 0.05 | 0.01 |
| BlockDepthTwo | 144118 | 6310 | 0.03 | 0.13 | DepthRay | 0.06 | 0.01 |
| Programs/General | 143349 | 5643 | 0.23 | 0.42 | Programs/NonSmooth | 0.17 | 0.10 |
| CLT | 123828 | 5876 | 0.06 | 0.17 | Limits | 0.05 | 0.01 |
| TrainedDeep | 147460 | 5573 | 0.17 | 0.29 | TrainedStack | 0.21 | 0.14 |
| Programs/Measurable | 124361 | 4984 | 0.05 | 0.13 | Programs/Univ | 0.04 | 0.01 |
| VardimReal | 108354 | 4871 | 0.05 | 0.15 | VardimPL | 0.06 | 0.02 |
| UniformInTime | 108553 | 4721 | 0.04 | 0.10 | LearningRateTransfer | 0.02 | 0.01 |
| TrainedAttention | 119566 | 4586 | 0.14 | 0.18 | RuleCheck | 0.08 | 0.10 |
| Programs/Training | 137870 | 4671 | 0.10 | 0.24 | TrainingNoAtom | 0.14 | 0.06 |
| Programs/NonSmooth | 106587 | 4118 | 0.14 | 0.28 | Programs/General | 0.16 | 0.10 |
| AdamBatch | 98921 | 3531 | 0.16 | 0.32 | Programs/Adam | 0.21 | 0.12 |
| VardimPL | 96411 | 3963 | 0.06 | 0.21 | VardimReal | 0.08 | 0.02 |
| SinkhornSensitivity | 72741 | 3341 | 0.03 | 0.11 | Blocks | 0.04 | 0.01 |
| AdamNet | 82714 | 3185 | 0.05 | 0.10 | Blocks | 0.03 | 0.01 |
| BatchLimit | 81013 | 3171 | 0.08 | 0.17 | Programs/General | 0.07 | 0.05 |
| TrainedStack | 101377 | 3539 | 0.26 | 0.40 | TrainedDeep | 0.29 | 0.22 |
| Programs/Adam | 78641 | 2817 | 0.32 | 0.46 | NormAdam | 0.33 | 0.25 |
| RatesGeneral | 83172 | 3091 | 0.07 | 0.20 | Programs/General | 0.09 | 0.02 |
| AttentionLimit | 75849 | 2803 | 0.16 | 0.33 | AttentionHeads | 0.27 | 0.13 |
| ProgramsModes | 71603 | 3253 | 0.05 | 0.15 | VardimRate | 0.05 | 0.02 |
| TrainedRules | 75059 | 3052 | 0.22 | 0.31 | RuleCheck | 0.14 | 0.17 |
| NormAdam | 71867 | 2604 | 0.33 | 0.51 | Programs/Adam | 0.41 | 0.27 |
| PreNormLimit | 75175 | 2698 | 0.25 | 0.43 | ResidualLimit | 0.34 | 0.22 |
| MuonBatch | 65436 | 2627 | 0.16 | 0.35 | Programs/Muon | 0.27 | 0.10 |
| ProgramsAS | 70229 | 2737 | 0.09 | 0.27 | Programs/Degenerate | 0.08 | 0.02 |
| AttentionHeads | 68971 | 2531 | 0.17 | 0.36 | AttentionLimit | 0.32 | 0.16 |
| Programs/BPLikePlus | 61664 | 2729 | 0.07 | 0.21 | TPCor | 0.08 | 0.02 |
| Rates | 60963 | 2600 | 0.08 | 0.19 | RatesPair | 0.06 | 0.04 |

Clusters: edges where max(12g share a->b, b->a) >= 0.3 and min >= 0.15:

- NormAdam, Programs/Adam
- AttentionHeads, AttentionLimit
- PreNormLimit, ResidualLimit

Clusters: edges where max(12g share a->b, b->a) >= 0.2 and min >= 0.10:

- AdamBatch, AdamRelu, NormAdam, Programs/Adam
- TrainedDeep, TrainedStack
- Programs/Training, TrainingNoAtom
- AttentionHeads, AttentionLimit
- MuonBatch, Programs/Muon
- PreNormLimit, ResidualLimit
- Programs, Programs/Transpose

Strongest directed links (12-gram share of a found in b), top 30:

| a | b | share | line share |
|---|---|---|---|
| ResidualLimit | PreNormLimit | 0.47 | 0.34 |
| NormAdam | Programs/Adam | 0.41 | 0.27 |
| PreNormLimit | ResidualLimit | 0.34 | 0.22 |
| Programs/Adam | NormAdam | 0.33 | 0.25 |
| AttentionHeads | AttentionLimit | 0.32 | 0.16 |
| Programs/Muon | MuonBatch | 0.30 | 0.11 |
| TrainedStack | TrainedDeep | 0.29 | 0.22 |
| AttentionLimit | AttentionHeads | 0.27 | 0.13 |
| NormAdam | AdamBatch | 0.27 | 0.14 |
| MuonBatch | Programs/Muon | 0.27 | 0.10 |
| Programs/Adam | AdamBatch | 0.24 | 0.15 |
| TrainedDeep | TrainedStack | 0.21 | 0.14 |
| AdamBatch | Programs/Adam | 0.21 | 0.12 |
| Programs/Degenerate | Programs/General | 0.19 | 0.11 |
| AdamBatch | NormAdam | 0.18 | 0.10 |
| Programs/General | Programs/NonSmooth | 0.17 | 0.10 |
| Programs/Degenerate | Programs/NonSmooth | 0.16 | 0.08 |
| Programs/NonSmooth | Programs/General | 0.16 | 0.10 |
| Programs/Muon | Programs/General | 0.16 | 0.11 |
| TrainedRules | RuleCheck | 0.14 | 0.17 |
| Programs/Degenerate | ProgramsAS | 0.14 | 0.05 |
| UpdateActions | TrainedRules | 0.14 | 0.09 |
| Programs | Programs/General | 0.14 | 0.08 |
| Programs/Training | TrainingNoAtom | 0.14 | 0.06 |
| Programs | Programs/Transpose | 0.13 | 0.07 |
| NormLimit | Programs/General | 0.13 | 0.09 |
| Programs/Degenerate | Blocks | 0.13 | 0.06 |
| TrainedRules | TrainedDeep | 0.13 | 0.14 |
| Programs/General | Programs/Degenerate | 0.13 | 0.07 |
| RuleBundles | RuleCheck | 0.12 | 0.12 |

## 4. Total template-duplicate estimate

| measure | strict | loose |
|---|---|---|
| non-trivial lines in units | 325658 | 318607 |
| ... also in another unit (any file) | 26358 (8.1%) | 32963 (10.3%) |
| ... also in a same-basename file of another unit | 4373 (1.3%) | 5143 (1.6%) |
| token 12-grams in another unit | 17.6% (1495993 of 8501912) | |

Of the 461,458 normalised unit lines, the strict line measure marks 5.7% (about 26358 lines) as cross-unit duplicates of non-trivial lines; the loose measure 7.1%. The 12-gram measure, which is insensitive to line breaks, gives 17.6%.

## Caveats

- Exact-line matching understates duplication where a proof is the same up to renamed lemmas, argument order or reflowed lines; the loose and 12-gram variants bound this from above but still miss semantically parallel proofs with different tactic scripts (Adam vs Muon batch limits are the same induction over different step maps).
- It overstates where lines match only by tactic or statement boilerplate (`open ... in`, `namespace`, hypotheses lists of Lipschitz/bounded assumptions repeated in every theorem); the length >= 25 filter reduces but does not remove this. Cross-unit 12-gram hits also include shared library-style idioms, not only instantiable templates.
- Units that are the same mathematics at different generality (e.g. `Programs/Adam` vs `AdamBatch`) count as duplicates here although a generalisation may already exist.
- Directory names carry the case (Adam/Muon/...) only partly; units named by topic (`Rates`, `VardimRate`, `DepthRay`) are normalised by their own camel words only.
