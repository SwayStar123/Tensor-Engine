# Census `optim` (group2b.txt, 69 entries, 60,764 lines)

Method: headers + theorem statements + first proof lines read for all big directories (AdamBatch, AdamNet, BatchLimit,
MuonBatch, AdamSde, AdamSdeLimit, NetLaw, UpdateActions, AdamRelu, TrainingNoAtom, ActLower); the ~50 small entries are
classified from their header docstring and statement names only (labelled "inferred"). Line counts per file are `wc -l`;
class splits are sums of whole files (a file is put in one class). Paths are under `formal/TensorEngine/Proofs/`.
Engine bridge = `docs/formalization_map.md` per-area row (verifies engine / main bridge / claims read) plus `used_by`.

## 1. Table

Class letters a..f as in BRIEF. "tmpl-A" = closeness-induction template (section 3), "tmpl-B" = program-encoding + master
theorem template.

| entry | lines | split a/b/c/d/e/f | general theorem used (b) / argument redone (c) | engine bridge | evidence |
|---|---:|---|---|---|---|
| AdamBatch | 7468 | 0/568/6573/0/0/327 | (c) tmpl-A: headline `adam_pw_out_limit` (Limit.lean:119) "executed output on x_b converges to E[v*_t act(h2*_(t,b))]", proved by induction over steps of executed-vs-frozen-ideal closeness (CloseInd), with the outer-function recursion (Consistent) and Lipschitz existence (Exist) redone with a batch index; tools reused: `GenX.FrozenClose`, `RowsLLN`, `Stab.gvars_msClose`, `EventRec.star`. (c) pivots (2389): nonzero-pivot discharge per case via `GenX.pivot_ne_of_dep` (Pivots.lean:238), `GenX.limit_span_of_pivot_zero` (FwdRel.lean:129). (c) relu no-atom 894. (b) 568: wrappers (`AdamBatch.lean`), ReluLimit (applies act-generic `adam_pw_*` with e = step), Weighted/TanhBatch/DedupThm (apply `adam_net_avg_limit` to a reduced config). (f) Grad, Dedup. | map: 0% verifies engine, bridge "research", 0/20 claims read; `used_by` text cites "engine's μP Adam rules" but no engine code reads the claims | AdamBatch/Exist.lean:1-2 "batch copy of `Programs/Adam/Exist.lean`"; Defs.lean:1 "batch version of `Programs/Adam/Defs.lean`"; CloseBase.lean:2 "as `AdamMlp.CloseBase`"; Pivots.lean:2 "the argument of `Adam/Pivots.lean`"; CloseInd.lean:4 `Stab.gvars_msClose` |
| AdamNet | 6741 | 6322/62/0/0/0/357 | (a) one closeness induction (ContClose.lean, at lr sequence η_n→η0, constant η≡1 gives Limit.lean) for every net of the Adam IR (`Tag Mat Vec`, `net.WF`): statements `Net.mom_limit`, `Net.avg_limit`, `Net.exec_eq` quantify over the IR (AdamNet.lean:7-16). Remaining a-lines: own-update/zero-lr/parity/continuity/support theorems, also over the IR. (f) Align (adS₁ analysis), VecPos. (b) 62 wrappers. | map: 0%, "research", 0/11 read; `used_by` says maximal-update desideratum, shipped Adam scale invariance (adam_net.py:41,108,174) | AdamNet/Close.lean:2 "an instance of `GenX.rows_close` as `AttentionAdam.Close`"; Limit.lean:1-3 "for every network of the IR"; AdamNet.lean:7 |
| BatchLimit | 6349 | 0/2389/3579/0/0/381 | (b) tmpl-B: `Programs.GenX.netsorGenM_master_frozen` applied to the batch SGD program (Limit.lean:42), `master_frozen_avg` (Trained.lean:87), relu `netsorPW_master_frozen` (Relu.lean:74, :96); per-case lines are Defs/Idx/PL/Congr/Net/Prog/Inv/InvStep ("program IS T executed steps") and Stab (hypotheses). (c) 3579: no-atom (`KinksOK`) discharge for relu: Fubini along a fresh Gaussian coordinate (ReluNull/ReluOneStep/ReluWitness...), same argument as AdamBatch Relu*, AdamRelu, TrainingNoAtom. (f) Grad/GradMean/Dedup | map: 0%, "research", 0/16 read | BatchLimit/Limit.lean:1,42; Trained.lean:87; Relu.lean:44,74 |
| MuonBatch | 4883 | 0/2705/1715/236/0/227 | (b) tmpl-B for Muon: `netsorGenM_master` (Limit.lean:166), `netsorGenM_master_frozen_lt` (FrozenLimit.lean:87), `master_frozen_avg_lt` (Trained.lean:79); per-case: Defs/Layout/Rows/Exec*/PL/Stab plumbing and the clip argument (Limit.lean:3-8, "as in round 3 `Muon/Limit.lean`"). (c) 1715: pivots (Pivots, PivotsFwd/Mu/Rel, PivotGen, Shift), τ*>0 induction (Tau, Gram, FinalLimit), "round 3 with columns instead of steps" (Gram.lean:3). (d) RankCap: Newton-Schulz rank cap, engine reads `calculus.Orthogonal(rank=)` (muon_batch.py:340). (f) Grad, Dedup | map: 3618 area lines, 0% verifies engine, 5% undeclared (`step_constants`), 1/9 claims read | MuonBatch/Limit.lean:166; FrozenLimit.lean:87; Trained.lean:79; Gram.lean:3; Layout.lean:1 |
| AdamSde | 3753 | 0/0/0/3104/0/649 | (d) Adam step under iid N(0,1) innovations: Gaussian moment/negative-moment bounds, susceptibility J, response remainder, e-free bounds (Bounds, Efree, NegMoment, Response*, Shift, Line, Lambda, Tie, Early + AdamSde.lean). (f) Basic, Moments, Taylor, Fourth (analysis library) | `used_by`: "Elementwise.response_claims, read by sde.schedule" for most of 22 claims (adam_sde.py:28-143); map: bridge "named" (engine names it, computes nothing), 0/22 read; engine files naming it: `filter_transforms.py`, `calculus.py` | AdamSde.lean:1-3; adam_sde.py:28,110,143 |
| NetLaw | 3062 | 854/1964/0/0/0/244 | (a) Transport (`tendsto_of_map_eq`, `matsLaw_map_blockNetworkD`, `netLawD_tendsto_std` Transport.lean:170), Defs, Lemmas, Mix (non-Gaussian block). (b) 14 per-architecture adapters apply it: AdamBatch.lean:98, Batch.lean:66, MuonBatch.lean:95; the per-case lines are `init_eq`/`measurable_run`. (f) Sym, MuonEps0 (ε=0 counterexample probability layer) | map: 0%, "research", 0/23 read | NetLaw/Transport.lean:170; AdamBatch.lean:4,98; Batch.lean:6,66; MuonBatch.lean:4,95 |
| UpdateActions | 3028 | 0/0/0/2878/0/150 | (d) operator-norm / entry bounds of executed Adam, Lion, Muon (NS ≤1.21), SGD steps, move-β clocks (AdamClock 706, AdamHorizon, AdamSharp), sign coherence; feed `LinLayer.Claims.actions`, `sde.schedule`. (f) Witness | map: 37% one-sided, 0/13 claims read; used_by: `rules.update_gains`, `sde.schedule` (update_actions.py:123,158,339) | UpdateActions/Actions.lean:1-5; update_actions.py:158 |
| AdamSdeLimit | 2092 | 0/0/0/1867/0/225 | (d) Var S_K = Θ(K) e-free, covariance step, slope bounds (Efree, Slope, Step, TwoPoint, Coord, Columns, Classes) | `used_by` "Elementwise.response_claims, read by sde.schedule" (adam_sde_limit.py:52,70,109); map: "named", 0/3 read | AdamSdeLimit.lean:1-8 |
| ActLower | 2030 | 0/0/0/1680/350/0 | (d) Gaussian moments of activations (E φ², E φ'², lower bounds). (e) rational-bracket checker soundness (Check, CdfCheck, Brackets: `bracketOk` sound) | map: 15% verifies engine, "cited", 0/16 read | ActLower/Check.lean:1-4 |
| TrainingNoAtom | 1694 | 0/0/1556/0/0/138 | (c) no-atom-at-kink for relu-type batch SGD / Adam finite horizon (piecewise-linear pieces I − ηK_w, Contraction, AdamRows/Frozen/Lip/Coord); same `KinksOK` discharge as BatchLimit Relu*. (f) Measure | map: "extra", 0/7 read | TrainingNoAtom/SGD.lean:1-3; HLimit.lean:1-3 |
| Elementwise | 1653 | d 1653 | (d) forward/backward identities and bounds of activations, gain, reshape: rule constants | 58% verifies engine ("rule model"), 40/45 claims read (`constants, primitives`); used_by `rules.forward`, `constants.act_rms` (elementwise.py:28,82) | Elementwise.lean:1-3 |
| Positivity | 1571 | d 1571 | (d) non-cancellation lower bounds (norm, attention, GLU, normalised residual) | 8% verifies engine, "extra", 0/20 read | Positivity/Norm.lean:1-4 |
| SignStein | 1173 | d 1173 | (d) sign-update row action moments, Paley-Zygmund noncancellation | "cited", 0/8 read | SignStein/SumMoment.lean:1-3 |
| AdamRelu | 1148 | 0/282/866/0/0/0 | (b) Final/Momentum apply act-generic `adam_pw_out_limit` / `adam_pw_net_avg_limit` with e = step(var 0). (c) 866: relu pivots + no-atom for h1/h2 (PivRelu, NullRelu, NullMom, PivPos) | "research", 0/9 read | AdamRelu/Final.lean:100-101 |
| ErfBridge | 1042 | f 1042 | (f) Float erf algorithm vs true erf (continued-fraction error bound) | "research", 0/6 | ErfBridge/Alg.lean:1 |
| ShiftExp | 689 | d 689 (inferred) | (d-like) expectation of SGD/Adam shift bounds under product Gaussian | "research", 0/7 read | ShiftExp/Expectation.lean:1 |
| Gelu | 661 | f 661 | (f) normal CDF library | no row | Gelu/*.lean:1 |
| Compression | 659 | d 659 | (d) claims | conditional, 7/7 read (`primitives`) | Compression.lean:1 |
| ElementwiseBasic | 565 | d 565 | (d) part of Elementwise (no claim dependence) | in Elementwise map row | ElementwiseBasic.lean:1 |
| Precision | 553 | d 553 | (d) ulp / stochastic rounding facts | 61% verifies engine, "rule", 2/2 read | Precision.lean:1 |
| Lipschitz | 501 | d 501 | (d) Lipschitz-bound composition | undeclared 45%, 3/4 read | Lipschitz.lean:1 |
| Decay | 442 | d 442 | (d) decay equilibria | "cited", 0/5 | Decay.lean:1 |
| PostFilter | 438 | d 438 | (d) post-filter clock certificates | "research", 0/9 | PostFilter.lean:1 |
| Schedules | 437 | d 437 | (d) schedule claims | 32% verifies engine, 13/16 read (`calculus, sde`) | Schedules.lean:1 |
| AdamSdeVariants | 415 | d 415 | (d) AdamSde for AdEMAMix by rescaling/Minkowski; reuses AdamSde claims | "named", 0/7; used_by "AdEMAMix.response_claims, read by sde.schedule" | AdamSdeVariants.lean:1 |
| SignLaws | 388 | d 388 | (d) arcsine law of two signs | "cited", 0/1 | SignLaws.lean:1 |
| SchedulesWd | 387 | d 387 | (d) weight-decay equilibrium | with Schedules | SchedulesWd.lean:1 |
| SignFlip | 385 | d 385 | (d) slice-flip zero cross moment | no row | SignFlip.lean:1 |
| StepShare | 376 | d 376 | (d) step-one entry share, NS rank window | "cited", 0/5 | StepShare.lean:1 |
| LearningRateTransferOneStep | 371 | c 371 (inferred) | (c) one network (μP tanh / SP linear), one-step or two-step, no general theorem | LrTransfer "extra", 0/10 read | LearningRateTransferOneStep.lean:1 |
| UpdatesBasic | 356 | d 356 | (d) | part of Updates | UpdatesBasic.lean:1 |
| Linear | 342 | d 342 | (d) | 24% verifies engine, 7/8 read (`rules, rulelang`) | Linear.lean:1 |
| Steps | 316 | d 316 | (d) | "research", 0/7 | Steps.lean:1 |
| Updates | 311 | d 311 | (d) NS singular-value band | 46% verifies engine, 5/6 read | Updates.lean:1 |
| FilterWitnesses | 311 | d 311 | (d) counterexamples to response assumptions | "cited" | FilterWitnesses.lean:1 |
| GrownMap | 301 | d 301 | (d) | 41% verifies engine, 1/4 read | GrownMap/Core.lean |
| FilterKernels | 279 | d 279 | (d) EMA kernel distance | "cited" | FilterKernels.lean:1 |
| SchedulesNoise | 240 | d 240 | (d) gradient-noise-scale quadratic model | with Schedules | SchedulesNoise.lean:1 |
| CrossEntropyGradient | 220 | d 220 | (d) E p_y = 1/V | no row | CrossEntropyGradient.lean:1 |
| LearningRateTransferSPCubic | 213 | c 213 | (c) exact cubic after one SP step | extra | :1 |
| AbsInt | 209 | e 209 | (e) abstract-interpretation composition theorem | 100% undeclared, 0/64 | AbsInt.lean:1 |
| LearningRateTransferSPGaussian | 194 | c 194 | (c) | extra | :1 |
| LearningRateTransferNet | 194 | c 194 | (c) executed GenX output as function of lr | extra | :1 |
| FilterStates | 181 | d 181 | (d) | "cited" | :1 |
| LoraOnset | 171 | d 171 | (d, unread) | "research", 0/3 | :1 |
| Sums | 167 | d 167 | (d) | conditional, 3/3 | :1 |
| LearningRateTransferSPNoTransfer | 146 | c 146 | (c) | extra | :1 |
| ElementwiseClaims | 142 | d 142 | (d) | in Elementwise | :1 |
| SumsBasic | 122 | d 122 | (d) | in Sums | :1 |
| LearningRateTransferSP | 121 | c 121 | (c) | extra | :1 |
| BPLikePlus | 119 | b 119 | (b) wrapper: `ProgramsAS.netsor_bplike_plus_master_as` (BPLikePlus.lean:11) | research, 0/2 | BPLikePlus.lean:11 |
| LearningRateTransferSPSmallProbability | 112 | c 112 | (c) | extra | :1 |
| LearningRateTransferSPSmallRoot | 110 | c 110 | (c) | extra | :1 |
| LearningRateTransferSPInitMoments | 109 | c 109 | (c) | extra | :1 |
| Common | 95 | f 95 | (f) shared lemmas | rule model | Common.lean:1 |
| LinearRows | 93 | d 93 | (d) | with Linear | :1 |
| LearningRateTransferSPMoments | 87 | c 87 | (c) | extra | :1 |
| AdamLimit | 83 | b 83 | (b) wrappers of `AdamMlp.run_identity`, `adS_bound` (AdamLimit.lean:27,33) | research, 0/11 | AdamLimit.lean:27 |
| DecayBox | 77 | d 77 | (d) | with Decay | :1 |
| NonSmooth | 64 | b 64 | (b) wrappers of `Programs/NonSmooth` (NonSmooth.lean:22-39) | research, 0/7 | :22 |
| Universality | 63 | b 63 | (b) wrapper of `Programs/Univ` | research, 0/16 | :1 |
| LrTransfer | 59 | b 59 | (b) wrapper; work in `LearningRateTransfer/` (other slice) | extra | :1 |
| MuonLimit | 54 | b 54 | (b) wrapper: `muon_frozen_limit` (MuonLimit.lean:30) | research, 0/9 | MuonLimit.lean:30 |
| CharSupport | 38 | e 38 | (e) `check_sound` of `Core/Support` | named | :1 |
| Stability | 34 | b 34 | (b) wrapper of `Programs/Stability` | research | :1 |
| Soundness | 24 | e 24 | (e) wrapper of `Soundness/` | research | :1 |
| LinearAdjoint | 24 | d 24 | (d) | with Linear | :1 |
| GaussPi | 17 | f 17 | (f) N(0,I_k) law | - | :1 |
| LrTransferTwoStepCert | 12 | b 12 | (b) wrapper | extra | :1 |

## 2. Totals (slice 60,764 lines)

| class | lines | where |
|---|---:|---|
| (a) general theory | 7,176 | AdamNet 6,322 (Adam IR limit, one theorem for all IR nets), NetLaw transport 854 |
| (b) instance of existing general theorem | 8,458 | BatchLimit 2,389; MuonBatch 2,705; NetLaw adapters 1,964; AdamBatch 568; AdamRelu 282; wrappers 488; AdamNet 62 |
| (c) per-case proof, no general theorem | 15,946 | AdamBatch 6,573; BatchLimit relu no-atom 3,579; MuonBatch pivots/τ 1,715; TrainingNoAtom 1,556; LRT-SP files 1,657; AdamRelu 866 |
| (d) moment identities / claims engine reads | 24,050 | AdamSde 3,104; UpdateActions 2,878; AdamSdeLimit 1,867; ActLower 1,680; Elementwise 1,653; Positivity 1,571; SignStein 1,173; ~12k small claim files |
| (e) solver / checker | 621 | ActLower checker 350; AbsInt 209; CharSupport, Soundness |
| (f) other | 4,513 | analysis libraries (AdamSde Basic/Moments/Taylor/Fourth), ErfBridge, Gelu, dedup / gradient identities, Sym |

Caveat: class (d) is the claims whose `used_by` names an engine reader. The map says most are "named", "cited" or "research"
(engine does not compute from them): only Elementwise (58%), Precision (61%), Updates (46%), Schedules (32%), GrownMap (41%),
UpdateActions (37% one-sided) and Linear have a nonzero verified/one-sided bridge. The big limit areas (AdamBatch, AdamNet, BatchLimit, NetLaw, AdamRelu, TrainingNoAtom) all show 0% verifies-engine in the map
(MuonBatch 0% verifies, 5% undeclared).

## 3. Templates

**T-A: "trained limit by executed-vs-frozen-ideal closeness induction" (Adam family).** Same file names and, inside, the
same declaration names: `Defs, Layout, Congr, Exec (run IS executed program), IdealPL, OuterDefs, Consistent (limit outer
functions by event recursion `EventRec.star`), Exist (Lipschitz), IdealProg, RowPW, IdealPW, CloseBase, CloseInd (induction
over steps: h1, x1, fwd event, h2, v, f, δh2, bwd event, δx1 close), LimOut, Limit, Pivots`.
- Copies in the repo: `Programs/Adam` 6,055 (original, batch 1), `AdamBatch` (this slice), `NormAdam` 5,335 (same 15
  names: CloseBase CloseInd Congr Consistent Defs Exec Exist IdealPL IdealPW IdealProg LimOut Limit Pivots RowPW, measured by
  `ls`), `AttentionAdam` 4,838 (Close, CloseInd, Congr, Consistent, Exec, Layout, Limit, ...; not in this slice), `Programs/Muon`
  3,707 (Muon analogue, different step names: Exec/Final/FrozenLimit/Limit/Pivots/Stab). Outside this slice sizes are `wc -l`
  of the directory; the shared-name claim for NormAdam/AttentionAdam is from file names only (inferred for contents).
- Measured on AdamBatch vs `Programs/Adam` (15 same-named files, 3,389 AdamBatch lines): 76% of declaration lines belong to
  declarations whose name also exists in the same-named `Programs/Adam` file (script: declaration spans, `def/lemma/theorem`).
  Verbatim line match after renaming `AdamBatch/AdamMlp` and `c.B`->`B` is only 32% (the batch index changes most lines).
  So per copy: about 2/3 of lines are the same step with an added index `(t,b)` in place of `t`, ~1/3 case-specific
  (OuterDefs 302 is 97% new: the batch-mean gradient history form; LimOut 8% verbatim; IdealProg/IdealPL most similar).
- Genuinely case-specific content of AdamBatch (inferred from headers): batch-mean gradient history `P_(a,b)` (OuterDefs),
  slot layout p = tB + b (Layout), diagonal/Gram/ridge/dedup pivot theorems (2,389 lines, no `Programs/Adam` counterpart: not
  needed at B = 1), relu no-atom (894). Template lines in AdamBatch: 3,290 (c_tmpl files).
- Reused general tools (the part that already IS a general theorem): `GenX.FrozenClose` / `GenX.rows_close`, `RowsLLN`,
  `Stab.gvars_msClose`, `NonSmooth.rowClose_expr`, `Outer.outer_lln`. The step-by-step closeness induction itself is NOT
  general, it is redone per network. `AdamNet` (6,741) is exactly this template generalised to an IR (`AdamNet/Close.lean:2`),
  but no copy above is an instance of it (grep: AdamBatch/BatchLimit/MuonBatch do not import AdamNet).

**T-B: "encode as NETSOR⊤+ program, check hypotheses, apply frozen master theorem" (SGD / Muon family).**
BatchLimit and MuonBatch: `Defs/Layout (instruction layout) -> Rows/Prog (row functions, G-vars and moments in terms of
them) -> Congr (causality) -> PL (jointly pseudo-Lipschitz) -> Stab (mean-square stable inputs, stable averages) ->
Inv/Exec (program IS T executed steps, induction on steps) -> Limit (apply `netsorGenM_master_frozen`) -> Trained (apply
`master_frozen_avg`)`. Here (b) holds: BatchLimit/Limit.lean:42, MuonBatch/FrozenLimit.lean:87. Per copy, plumbing ≈ 2,300 (BatchLimit)
to ≈ 2,700 (MuonBatch) lines, almost all of it Defs/Layout/Exec/Stab, i.e. the lines a generic "program from an optimizer step"
frontend would generate. Muon adds the clip argument (non-Lipschitz normalisation) and τ*>0 induction (Tau, Gram), 1,715 case-specific.

**T-C: "no atom at the kinks" (relu) discharge.** Same argument (Fubini along one Gaussian coordinate with nonzero pivot slope,
`stdPi_zero_null_of_affine`, Gram-Schmidt residual > 0) redone in: BatchLimit Relu* (3,579), AdamBatch Relu{Null,Piv,Row} (894),
AdamRelu (866), TrainingNoAtom (1,556), plus `Programs/NonSmooth` (other slice). About 6,900 lines in this slice. Each proves
`KinksOK` / `NullTop` / `KinkFree` for one program; the general piecewise master theorem takes it as a hypothesis.

**T-D: "iid network law transport" (NetLaw).** One general transport theorem (`netLawD_tendsto_std`, Transport.lean:170) +
14 adapters at ~100-200 lines each, mostly `init_eq` and `measurable_run`.

**T-E: "dedup / expanded batch" and "pivot nonzero" families.** Dedup (AdamBatch 282+74+147, BatchLimit 179, MuonBatch 173+133):
exact identity that signed copies train like the distinct batch with aggregated loss derivatives; the same lemma
(`BatchLimit.netGrad*_smul`) used three times, each with its own run-equality proof. Pivot families (AdamBatch 2,389, MuonBatch
~1,100): both prove forward pivots nonzero by "a zero pivot forces a span relation, differentiate it" (`SpanDeriv` / `PivotsRel`:
same statement for Adam and Muon, MuonBatch imports AdamBatch.Ridge and AdamBatch.SpanDeriv).

## 4. Observations for a single general theorem

1. The expensive, repeated object is the T-A induction (≈ 3.3k lines/copy × ≥ 5 copies). Its inputs are always the same: a
   finite family of row functions, per-step outer averages with a Lipschitz outer function (gradient histories through the
   optimizer map `adS`), and a frozen ideal program. AdamNet already states it once for an IR; the gap is that the MLP/batch/
   norm/attention copies do not instantiate it (and AdamNet needs Adam: `adS` hard-coded via `AdamMlp.adS`, AdamNet/Defs.lean:370).
2. T-A vs T-B differ only in whether the optimizer's step depends on the whole gradient history through a non-finite-moment
   functional (Adam: needs outer functions `Fs/Gs` + consistency recursion) or on finitely many moments (SGD/Muon: `Stab` +
   master theorem). A calculus over "update = function of (gradient history rows, moments)" would cover both.
3. The no-atom hypothesis (T-C, ~6.9k lines here) is the main non-template cost: every relu result needs it per program.
   A criterion on graph structure (nonzero pivot + affine in a fresh coordinate) proved once would replace the per-program copies.
4. Pivot nonvanishing (AdamBatch 2.4k, MuonBatch ~1.1k) is a case-by-case hypothesis check (diagonal / Gram / ridge input
   conditions); `limit_span_of_pivot_zero` and `pivot_ne_of_dep` are the general lemmas, reused.
5. Class (d) is 40% of the slice but mostly not engine-read per the map (named/cited/research); only Elementwise, Precision,
   Updates, Schedules, GrownMap, Linear have a verified/one-sided bridge. These are closed-form moments, not limit calculus.
6. AdamSde/AdamSdeLimit/UpdateActions (7.9k) are the engine-facing optimizer facts (susceptibility J, step bounds,
   operator-norm gains); they are independent of the architecture and belong to the "optimizer descriptor" side, not the limit side.
