# Census `rates` (group4.txt): finite-width rates, Vardim*, depth

Slice total 74154 lines (group4.txt). Paths are relative to `formal/TensorEngine/Proofs/` (P/) unless stated.
QUOTED = read from the file at path:line. "inferred" = from imports/names/structure, not from a proof read.
Split by file from the first doc comment + headline statement + imports. a/b/c/d/e/f as in the brief; "a" here includes
theorems general over a program class even when that class is a second, parallel one (VardimReal.Spec).
Engine column = `docs/formalization_map.md` area row (rule/executor/rule model/ops/TP/cited/extra/research bridge,
credited %), plus `used_by` of the claims module and greps of `tensor_engine/` outside `claims/`, `tp/`.

## 0. Answers to the key questions

**Is there a general finite-width rate theorem that the per-case dirs instantiate? No: there are five independent
rate frameworks, and none of the per-case rate dirs instantiates another.**
1. `RatesGeneral/Master.lean:309 netsor_master_rate` (QUOTED): non-asymptotic NETSOR⊤+ master theorem, square Gaussian
   matrices, `P(|X-x*|>=t) <= A/(n t^2)+B/n` (`RatesGeneral/Defs.lean:CvR`). Its proof is a replay of the GenX proof:
   `RatesGeneral/Param.lean` doc "the proof of `Programs.GenX.thetaHatGM_cvp` with every in-probability step replaced by
   its tail-constant version" (QUOTED), `RatesGeneral/Master.lean:1-5` "the law transfer of `Programs.GenX.netsorGenM_master`
   ... with every in-probability step replaced by its tail-constant version". Constants are astronomical (claims/rates_general.py:40 "no engine
   width reads it"). It is instantiated once: `RatesGeneral/Train.lean:46` `netsor_master_rate (tMat T) (tTr T) ...`
   (T-step MLP). Nothing in this slice besides `RatesGeneral/Train*` applies it; `Rates/*`, `RatesPair/*`, `VardimRate/*`
   do not import it (only `Rates/ResidualWindow.lean:157,164` and `Rates/UsedOnceStep.lean:3` use its `rms_wsum`,
   `rms_window_interval`, `Width` analytics). Outside the slice: `Programs/OuterRate/Shadow.lean:4`,
   `LearningRateTransfer/ZeroReadoutRate.lean:4-5`, `LearningRateTransferNet.lean:5`, `LearningRateTransferSPMoments.lean:2`
   import pieces.
2. `Programs/Rate/{Defs,Ideal,Master}.lean` (read only, other agent classifies): the same master theorem for an arbitrary
   rate ideal I (`Programs/Rate/Master.lean:208 netsorGenM_master_I`, ideals `ProbRate/SummableRate/InvSqRate/InvRate`,
   `Programs/Rate/Defs.lean:13`). `RatesGeneral/Tail.lean:3` says `CvR` "is `Rate.CvI` with the ideal `Rate.InvRate`", but
   `RatesGeneral/Master.lean` re-proves rather than instantiates it (explicit constants cannot be read off an ideal). In my slice only
   `NoRank/Initial/Uniform.lean:3` imports `Programs.Rate.*` (for `SummableRate`).
3. `Programs/Measurable/RateSucc.lean` + `Design.lean` (8666 lines in `Programs/Measurable/`, other agent): measurable
   induction giving `K (min n)^-s` rates. `VardimRate/BorelRate.lean:12` imports it and `:206` applies
   `(prefixInvariant_all D ... T).rate` inside `vardimDesign_rate` (QUOTED): the Borel branch of VardimRate (b).
4. `Rates/UsedOnce*` (1208 lines): `Rates/UsedOnceRate.lean:305 used_once_init_rate` general over used-once programs
   (`hlip : |φ k u - φ k u'| <= Lφ k * |Σ w k j (u j - u' j)|`), root-mean-square L² rate e_k/√n. Instantiated by
   `Rates/ResidualRate.lean:77` (QUOTED, residual MLP). The plain MLP/pair/K-input rates (`Rates/MLP`, `Rates/Pair`,
   `RatesPair/*`) are NOT derived from it although an MLP at init is a used-once program (inferred; no `used_once`
   occurrence in `Rates/MLP.lean`, `Rates/Hom.lean`, `RatesPair/*`).
5. `VardimPL/*` + `VardimRate/{Balanced*,LipschitzConcentration,Stretched*,SubWeibull}`: Lipschitz-program concentration
   (Poincaré/Efron–Stein from `Poincare/` via `VardimPL/Bridge.lean:1`, then clipping and Gaussian concentration,
   exp(-a ν ε²) tails, `VardimRate/LipschitzConcentration.lean:1-8`). Different tool, different program class
   (`VardimReal.Spec`, class dimensions), also not an instance of 1-3.

**Poincaré / Stein / CLT-rate redone per case?** Poincaré is proved once (`Poincare/`, 1873, class f) and consumed by
`VardimPL/Bridge.lean:1`, `VardimRate` (via VardimPL), `VardimPoincare.lean`. Each rate family chooses its own tail tool:
Chebyshev/4th-moment LLN (`RatesGeneral/Gauss.lean lln_rate`), exact conditional variance + Tonelli (`Rates/MLP.lean`,
`RatesPair/Layer.lean row_avg_exact`), martingale orthogonality (`Rates/UsedOnceOrtho.lean`), Poincaré+clipping
(VardimPL), Chernoff/Mills truncation (`VardimRate/SubWeibull.lean`). So the per-step argument (one layer given the previous
layers, then induction over depth/instructions) is redone in RatesGeneral, Rates, RatesPair, UsedOnce, VardimPL/Rate.

**Depth.** No general depth-limit theorem exists in this slice. `DepthRay/*` (13903) is per-architecture (single-matrix
pre-norm stack `Programs.PreNorm.netX`/`netDk`, `ResNet.netX` linear stack, `Ops.normResidual` nGPT stream, AdamW MLP stack)
× per-regime (α=1, α=½) × per-limit (init, one step, T steps, joint (n,L) ray). Headline (QUOTED claims/depth_ray.py `prenorm_sgd_t_steps_alpha_one`):
"on an init with ‖W_l/√n‖ <= R_l and Σ R_l <= R̄ L, at every step t <= T the executed stream moves ... by at most C". It
rests on `ResidualLimit`, `PreNormLimit`, `TrainedDeep`, `TrainedStack`, `TrainedRules` (other slices; imports counted:
ResidualLimit 4, PreNormLimit 4, TrainedStack 3, TrainedDeep 3, TrainedRules 2) and on Gronwall/Kolmogorov/Euler-ODE steps
rebuilt locally. HyperDepth/HDepth/DepthMix are not depth-limit theorems: HyperDepth is a contraction bound for a Sinkhorn
mixer stack, HDepth a linear-recurrence bound lemma, DepthMix softmax algebra.

## 1. Table

| entry | lines | split a/b/c/d/e/f | general theorem used (b) / argument redone (c) | engine bridge | evidence |
|---|---|---|---|---|---|
| DepthRay | 13903 | c 13143 / d 35 / f 725 | (c) per-architecture, per-regime depth limits; α=1: Kolmogorov-orthogonal stream (`StreamScale` 802, `Limit` 339), leave-one-out by sign flips (`Flip`, `LooA` 877, `OneStepLimit/*` 1461), Euler→ODE (`OneStepODE` 629, `InitLimit/Euler` 267), T-step Gronwall (`TStep` 929, `OpBounds` 370); α=½: operator-norm products (`SuffixBound` 765, `Suffix`), martingale ODE init limit (`InitLimit/*` 1524+326), linear-stack prefix bound (`DriftHalf` 1116, `Prefix` 341); nGPT (`Sphere` 575, `SphereInit` 447); Adam (`AdamMlp` 375). f = tools (`OpNorm` 144, `Flip` 177, `Trunc` 133, `ReluTail` 140, `AvgEvent` 311 counted c, glue `DepthRay.lean` 108, `Basic` 23, rest). d = `Exponents.lean` (35) | map: "extra", 0/23 credited, 0%. Only `depth_ray_sgd_exponents` has a rule reader: `used_by` "derive_for(prenorm_mlp_stack, SGD): the residual factor's and hidden matrices' lr depth exponents" (claims/depth_ray.py:25); no `tensor_engine/` reader of the name (grep empty). Other claims "operator-norm hypothesis of ..." (:48), "derive_for(... SGD) at alpha=1" (:100) | `DepthRay.lean:11-22`; `DepthRay/Limit.lean:1-8`; `DepthRay/TStep.lean:1-6` (invariant `Inv`, Gronwall); `DepthRay/InitLimit.lean:1-9` |
| VardimRate | 10403 | a 3492 / b 3381 / f 3530 | (b) Borel/forward/Gaussian-input rate: `VardimRate/BorelRate.lean:206` applies `prefixInvariant_all D … .rate` (`Programs/Measurable`); `Forward.lean:335` applies `netsor_master_vardim_real_pl`; `Initial` 654, `Resampling` 481, `Support` 325, `GaussianRow` 258, `Borel*` 1552. (a) new theorems over `VardimReal.Spec`: balanced-box tracking/concentration (`Balanced*` 870), `LipschitzConcentration` 486, `Stretched*` 314, `Shared*`+`Engine` 1311 (shared-innovation coupling), `Summability`, `TransposeExponent` 220. (f) witnesses/counterexamples 2985 (`StretchedWitness` 1067, `Witnesses` 467, `SlowMin*` 621, `BorelWitness` 337, `GaussianStepWitness` 259, ...) + `SubWeibull` 545 | map: no row for VardimRate itself; its claims are in `Vardim`/`VardimStretched`/`VardimModes` rows ("research", 0/39 credited, 0%) | `VardimRate/BorelRate.lean:187-206`; `VardimRate/Forward.lean:335`; `VardimRate/LipschitzConcentration.lean:1-8` |
| VardimReal | 8039 | a 5608 / b 906 / f 1525 | (b) `VardimReal/Master.lean:78` applies `netsor_master_vardim_commensurate` (Blocks/CDCMaster.lean:39) at rational profiles (`Bridge`, `Normalize`, `OneClass`, `Square`, `RealBridge` 424); (a) real-ratio extension: Cauchy of rational profiles, exchange/swap (`Exchange` 822, `Swap*` 678), `Coupled` 720, `Coupling` 442, real recursion (`RealRecursion*` 761), `Plus` 290 (feedback by freezing), `Propagate` 473; f = analysis helpers + `RealWitness` 403 | no row (shared with Vardim*, "research", 0%). Square.lean: GenX program = one-class `VardimReal.Spec` (`Square.lean:1-6`) | `VardimReal/Master.lean:1-8,70-104`; `VardimReal/Square.lean:1-6` |
| VardimPL | 6280 | a 4579 / b 496 / f 1205 | (b) `Master` 417 (Lipschitz master + O(1/K) clipping, `Master.lean:1-3`), `PlusMaster` 79 (applies real_pl at `:49`). (a) pseudo-Lipschitz feedback programs: uniform moments (`Moments`, `Energy`, `Scalars*`), clipping (`Clip`, `ClipError`, `Truncation`), executed-vs-frozen gap (`FrozenGap`), law stability (`LawStability` 689). f = witnesses 744, `LayerCake` 226, `PLCovariance` 104, `Bridge` 131 (Poincaré transport) | map: "extra", 0/14, 0%; claims `used_by` "No engine rule consumes it directly" (claims/vardim_pl.py:19-20) | `VardimPL/Master.lean:1-3,365`; `VardimPL/Bridge.lean:1-4` |
| RatesGeneral | 5587 | a 3991 / b 305 / f 1291 | (a) `netsor_master_rate` quantitative replay of GenX master (`Param*`, `Diag*`, `Reg*`, `RowReg`, `Tail*`, `Gauss`, `Master*`, `Bound`, `Defs`). (b) `Train.lean:46` applies it to `tMat T`; `TrainPL` 218 = constants of the T-step program. f = `Width` 263, witnesses `Witness`+`TrainWitness*` 990, glue 38 | map: "extra", 0/7, 0%; `used_by` "no engine width reads it" (claims/rates_general.py:40,117) | `RatesGeneral/Master.lean:1-5,309`; `RatesGeneral/Train.lean:46`; `RatesGeneral/Param.lean:1-4` |
| SinkhornSensitivity | 5574 | d 5574 | per-primitive analysis of `Ops.sinkhorn` (log-sensitivity, column sums; derivative/Hessian/Taylor/contraction files); not an instance of anything | map: "named", 0/1, 0%; `used_by` "the sinkhorn primitive's copy-defect assumptions (`sinkhorn._copy_defect`)" (claims/sinkhorn_sensitivity.py:42); `tensor_engine/primitives/sinkhorn.py` names `sinkhorn_column_sensitivity` | `SinkhornSensitivity.lean:1-12` |
| Rates | 4432 | c 2753 / a 1208 / b 275 / f 196 | (c) MLP-at-init O(1/n) MSE: one layer given previous layers (Tonelli over product weight law), induction over depth, then pre-activation/test/L¹ consequences (`MLP` 492, `Gaussian` 315, `Hom` 330, `L1`), K=2 pair via Cholesky (`Pair` 463, `PairLayer` 291, `Chol` 217, `Gauss2` 232, `Ortho` 184). (a) `UsedOnce*` 1208: `used_once_init_rate` for used-once programs. (b) `ResidualRate:77` (QUOTED, applies `used_once_init_rate`), `ResidualWindow` 166 (+ `RatesGen.rms_*`). f = `Embed`, `GaussWsum`, `MeasMs`, glue | map: "one-sided", 4/11 credited, 55% ops, bridge `min_width`; `tensor_engine/min_width.py` reads `mlp_init_rate` | `Rates.lean:1-14`; `Rates/UsedOnceRate.lean:305`; `Rates/ResidualRate.lean:1-8,77` |
| TransposeBounds | 3844 | a 3437 / b 71 / f 336 | (a) P51 Thm 1A on GenX: Gaussian-conditioning chronology (`Chronology` 440, `ProgramBound` 417, `Program` 378), χ²/net tails (`Chi`, `GramNet`, `ProjLaw`), ordered sandwich on `VardimReal.Spec.stage` (`Limit` 371, `Link`), `PerToken` 330. (b) `Width.lean:66` applies `netsor_master_vardim_real_pl`. f = `LimitWitness` 293, glue 43 | map: "extra", 0/6, 0%; `used_by` "read by no rule" (claims/transpose_bounds.py:44,76); `assumptions.py` names `transpose_sandwich` | `TransposeBounds/Width.lean:1-4,66`; `TransposeBounds/Program.lean:1-6` |
| RatesPair | 2817 | c 2711 / f 106 | (c) K-input MLP kernel rate: same template as `Rates/MLP`+`Rates/Pair` generalised to K inputs (`Layer` 280 `row_avg_exact`/`layer_entry`, `Depth` 330, `Final`, `Sqrt` 257 (Frobenius perturbation of √S), `Moments`, `Couple`, `Row`, `Pair` 240 = K=2 again); `Train*` 615: n^-1/2 rate for one μP SGD step of the 1-hidden-layer net (`Programs/Training`), by iid averages of explicit row functions | map: "extra", 0/3, 0%; `used_by` "validation (tests/test_claims_rates_pair.py)" (claims/rates_pair.py:54,159,226) | `RatesPair.lean:1-8`; `RatesPair/Depth.lean:1-5`; `RatesPair/Train.lean:1-4` |
| StableDegree | 2668 | a 1812 / b 502 / c 299 / f 55 | (a) degree-p upgrade by empirical UI (`Upgrade` 313, `Transfer`, `Clip`, `Domination`, `Moments/*` 878, `Stable`). `Stable.lean:37,71` apply `GenX.netsorGenM_master_frozen` / `netsorGenM_master_deg` (QUOTED) and `:85` the T-step MLP. (b) `Adam`, `AdamAll` apply `Programs.Adam.Limit` + upgrade (imports `Adam.lean:9`). (c) `AdamFree` 299: per-quantity TailUI from bounded Adam update | map: "research", 0/9, 0%; `used_by` internal ("`stable_master_degree`, `mlp_t_steps_degree`", claims/stable_degree.py:74) | `StableDegree/Stable.lean:3-8,37,71` |
| NoRank | 2507 | a 1008 / b 1312 / f 187 | (b) initial vectors/scalars encoded as extra instructions then `GenX.zdot_identification` applied (`Initial/Identify.lean:407,425,453,488`, `Encoding`, `Program`). (a) `Master` 172 (`master_initial_*`), `Uniform` 434 (complete/uniform convergence; imports `VardimPL.Master`), `ParameterMoment` 402. f = `DependentWitness`, glue 102. Note `Programs/Initial/*` (1295, other agent) also exists (imported `Encoding.lean:3-5`) | map: "research", 0/14, bridge tp; claims read by `tp.gaussian.*` (`used_by` claims/no_rank.py:106) | `NoRank/Initial/Identify.lean:1-8,407`; `NoRank/Initial/Master.lean:105` |
| Recurrence | 2458 | d 2187 / f 271 | closed-form/identity proofs about `Ops.deltaRuleScan` (unrolling, contraction, erasure energy, decay weights, shared projection moments, backward gradients). Per-primitive, not an instance | map: 10% rule, 2% executor, 11% rule model, 28% ops; bridge `primitives`; 13/15 credited (claims/recurrence.py `used_by` "the delta_rule primitive's ...") | `Recurrence.lean:1-9`; `Recurrence/Erasure.lean:1-6` |
| Poincare | 1873 | f 1873 | Gaussian Poincaré/Efron–Stein/Hoeffding/Lipschitz-moment library (`Concentration` 603), no engine object; consumed by `VardimPL/Bridge.lean:1`, `VardimPoincare.lean:4` | claims `vardim_poincare` ("research", 0/4, 0%) | `VardimPoincare.lean:1-4` |
| VardimEpsFree | 1406 | b 1076 / f 330 | (b) ε-free (RMS/LayerNorm) local regularity by moment projection then `netsor_master_vardim_real_pl` on the frozen program (`Vectors.lean:132`), `Master`, `Localization`, `Projection`, `Normalization`, `Identified`, `RatioBox`. f = `NormWitness` | covered by VardimPL/Vardim rows (0%) | `VardimEpsFree/Vectors.lean:132` |
| HyperDepth | 910 | c 564 / d 346 | (c) contraction recurrence `y_{l+1} <= (1-g)y_l+E` for the executed `hyperUpdate`+Sinkhorn stack (`Stack` 371, `StackSup`, `Consensus`); d = leakage/column-defect facts, witness, glue | map: "extra", 0/3, 0%; `used_by` "a special case of the Sinkhorn leakage over depth assumption ... no rule reads it" (claims/hyper_depth.py:16-17) | `HyperDepth.lean:1-4`; `HyperDepth/Stack.lean:1-6` |
| Fixpoint | 370 | e 370 | least fixed point of piecewise-linear max/min maps; the solver's `fixpoint.least_fixed_point` | map: 100% rule, "rule", 2/2 credited, bridge `fixpoint` (claims/fixpoint_rules.py:45,58) | `Fixpoint/Defs.lean:1-4` |
| Vardim | 351 | b 351 | claim proofs applying Blocks CDC master/witness theorems (`Vardim.lean:2-5` imports `Blocks.CDCExpansionCorrection`, ...) | map: "research", 0/39, 0% | `Vardim.lean:1-5` |
| HDepth | 322 | f 322 | `ForcedResponse`: exact forced-response norm and depth-uniform bound for near-identity linear recurrences (imported once, by DepthRay) | none (inferred) | `HDepth/ForcedResponse.lean:1` |
| Outer | 151 | f 151 | glue for `Programs/{Outer,OuterAS,OuterRate,OuterNG}` claim proofs (`Outer.lean:1-4`); content classified by the other agent | map: "research", 0/32, 0%; `used_by` "No rule reads it" (claims/outer.py:44,84) | `Outer.lean:1-6` |
| DepthMix | 130 | d 130 | softmax-mixture weight identities | map: 14% rule, 86% executor, "one-sided", 2/2; bridge `primitives`; read by `tensor_engine/primitives/depth_read.py` (names `depthmix_uniform_weights`, `depthmix_spread_weights`) | `DepthMix.lean:1-4` |
| VardimUniform/Modes/Stretched/Poincare/Zdot | 129 | f 129 | claim glue (49+23+22+20+15) | research, 0% | `VardimStretched.lean:1-3` |

## 2. Totals (slice 74154)

| class | lines | share |
|---|---|---|
| (a) general theory | 25135 | 33.9% |
| (b) instance of an existing general theorem | 8675 | 11.7% |
| (c) per-case, no general theorem behind | 19470 | 26.3% |
| (d) engine-read identities / per-primitive claims | 8272 | 11.2% |
| (e) solver machinery | 370 | 0.5% |
| (f) library, witnesses, glue | 12232 | 16.5% |

Caveats: (a) counts theorems general over a program class, so it includes ~5.6k VardimReal + 4.6k VardimPL + 3.5k VardimRate that are
a second master-theorem family (VardimReal.Spec) with new proof content, and RatesGeneral's 4.0k which is a quantitative
replay of an existing theorem (see template 1). Strictly "new content not already elsewhere", (a) is smaller. (c) is almost
entirely DepthRay (13143) plus the MLP/K-input rate chain (Rates 2753 + RatesPair 2711). Witness/counterexample files are
in (f): about 5.9k lines (VardimRate 2985, RatesGeneral 990, VardimPL 744, TransposeBounds 293, NormWitness 330, Recurrence 271, HyperDepth 128, ...).
Engine reads: only Fixpoint (e, 100% rule), DepthMix, Recurrence, SinkhornSensitivity (via `used_by` in primitives), `mlp_init_rate` (`min_width.py`) and the 35-line depth exponent identity are read by shipped code; everything else (>= 60k lines) is "extra"/"research" with 0% credit and `used_by` "no rule reads it".

## 3. Templates (parallel proof structures)

**T1. Master theorem replayed per tail notion / program class.** Directories: `Programs/GenX` (prob), `Programs/Rate`
(ideal I), `RatesGeneral` (explicit constants), `ProgramsAS` (a.s.), `Blocks/Block.lean:89` and `Blocks/CDC*` (block / variable dimension),
`Programs/OuterRate`/`OuterNG`, `VardimReal`→`VardimPL`→`VardimRate`. Shared steps (RatesGeneral names): tail/convergence calculus
(`Tail` 307: add, mul, inv, sqrt, union), regularity calculus (`Reg`+`RegQ`+`RowReg` 760 vs `LocPL` in `Programs/General/X`), parameter induction
(`Param`,`ParamStep`,`ParamMain`,`Diag*` ≈ 1.3k: Cholesky, pivots, Ż coefficient), law transfer with exact resampling (`Master.lean:95`
`resampleGen_law`, same identities as `Programs/Rate/Master.lean:228`), then a witness. Copy size RatesGeneral ≈ 4.0k
(+1.3k witnesses); `Programs/Rate/Master` 322 (+ `Rate/*` 1.4k). The Programs.Rate copy is parametric in the ideal and 1/3 the size.

**T2. Layer-conditional MSE induction over depth.** Directories: `Rates/{MLP,Hom,Pair,PairLayer}`, `RatesPair/{Layer,Depth,Final,Pair,Train*}`,
`Rates/UsedOnce*`, `RatesGeneral/Gauss`. Steps: (i) given the past, rows are iid N(0,G) (`Rates/Ortho.lean`, `RatesPair/Row.lean`), (ii) exact
Var/n + bias² of a row average (`row_avg_exact`, `RatesPair/Layer.lean:1-7`; `Rates/MLP.lean:1-6`), (iii) Lipschitz dependence of Gaussian
averages on the covariance (`Rates/Chol`, `Gauss2`; `RatesPair/Sqrt`), (iv) recursion of the constant `C_l(n)`, (v) consequences: pre-activation ms,
test functions, L¹ by Jensen (`Rates/L1`). Copies: K=1 (~1.2k with `Hom`), K=2 bounded (~1.4k), K=2 unbounded + K general (~2.1k), one SGD step
(~0.6k), used-once (~1.2k via ξ-space martingale) ≈ 6.5k lines for four overlapping statements of "MLP kernel concentrates at n^-1/2".

**T3. Variable-dimension stack: Master / Witness / Balanced / Stretched / Shared per theorem variant.** `Blocks/CDC*` (commensurate) →
`VardimReal` (real ratios) → `VardimPL` (PL by clipping) → `VardimEpsFree` (local regularity by moment projection) → `VardimRate`
(Borel rate; Lipschitz concentration; stretched exponential; shared innovations). Each variant has its own witness/counterexample files
(VardimRate 2985, VardimPL 744, VardimEpsFree 330 lines) and re-proves the same "stage induction over instructions carrying the moments"
(`VardimRate/SharedFeedback.lean:1-8` `stage_tendsto`, `VardimPL/Transfer.lean`, `VardimEpsFree/Vectors.lean`). Roughly 5 variants ≈ 3k lines each of statement-specific work.

**T4. Depth: per-(architecture, regime, limit) copies in `DepthRay`.** Shared tools rebuilt inside the dir: Kolmogorov/Doob for orthogonal stream increments
(`StreamScale`, `InitLimit/Moments`, `Limit`, `Prefix`), per-step Gronwall (`OpNorm` tools, `OpBounds`, `TStep`, `InitLimit/Euler`), Euler→ODE
(`OneStepODE`, `InitLimit/Euler`), operator-norm net event over L blocks (`AvgEvent`, `SuffixBound`), leave-one-out by sign flips (`Flip`, `LooA`,
`OneStepLimit/InitFwd`, `Step1Noise`). Regimes: α=1 ≈ 6.5k, α=½ ≈ 4.3k, nGPT ≈ 1.2k, Adam 0.4k. Each regime ends with its own
headline over one fixed architecture (single-matrix pre-norm; linear residual; `normResidual`; AdamW MLP stack). Inferred: other depth dirs
(`ResidualLimit`, `PreNormLimit`, `TrainedDeep`, `TrainedStack`; other slices) follow the same pattern.

**T5. Witness per theorem.** Every family ships a non-vacuity file (RatesGeneral 990, VardimRate 2985, VardimPL 744, ...): about 5.9k lines, each recomputing a concrete program's limit by hand.

## 4. Observations for "one general theorem"

1. A single quantitative master theorem would already subsume most of this slice: `netsor_master_rate` is the only one of the rate theorems that quantifies over programs, but it covers square NETSOR⊤+ with Gaussian weights only; VardimRate's `K (min n)^-s` and VardimPL's exp tails are over a different class (`VardimReal.Spec`), and `Rates/*`, `RatesPair/*` (explicit sharp constants) cover MLPs only.
2. `VardimReal/Square.lean:1-6` shows GenX square programs are the one-class `VardimReal.Spec`. So a master calculus parametrised by (class widths, tail ideal) would replace GenX/Rate/RatesGeneral/VardimReal's duplicated proofs; `Programs/Rate/Defs.lean:13` already has the tail parametrisation (ideal), and `Programs/Measurable/RateSucc` the Borel rate: they are the natural basis.
3. The explicit-constant MLP rates (Rates, RatesPair, ~7.2k) are the only ones the engine reads (`min_width.py`) and are not instances of anything; a used-once/ξ-space theorem (`used_once_init_rate`, 1.2k) is the natural generalisation (inferred: MLP is used-once) but has L² RMS constants, not the Gram/kernel K-input form.
4. Depth (DepthRay 13.9k, all (c)) needs an "L-block residual stream" theorem (Gronwall + orthogonal-increment martingale + operator-norm net) over a class of block maps; today each architecture × regime is proved separately and 0% is engine-credited (`formalization_map.md:101`).
5. Witness/counterexample volume (~5.9k) is structural: each new theorem family drags a witness file.
6. `Poincare/` is already general and shared; only VardimPL/Rate use it, so no duplication there.
7. `StableDegree` (a) is a genuine general layer (TailUI upgrade) on top of GenX master; its Adam files are one instance.
8. `NoRank/Initial` re-encodes initial vectors as instructions and applies GenX (b); `Programs/Initial` (other agent) looks parallel: check for duplication.
9. Direction of reduction between square GenX master and block master is unclear: `Blocks/Block.lean:89` applies `netsorGenM_master_deg`, while `Blocks/Square.lean:235` says the square master "is the block theorem at block size 1" (read-only, not resolved here).
10. Lines tied to an engine reader: Fixpoint 370, DepthMix 130, Recurrence 2458, SinkhornSensitivity 5574 (sum 8532) plus the Rates MLP chain (4432, `min_width.py`); the remaining ~60k has `used_by` "no rule" or research use only.
