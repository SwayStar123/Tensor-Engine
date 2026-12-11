# Adversary report on design A (bottom-up from the Tensor Programs machinery)

Read-only study at the checkout. No `lake`/`lean` run. Import-graph numbers come from a script over the `import` lines of
`formal/TensorEngine/**/*.lean` (a file counts as "deleted" if it is under a family directory the §5.3 ledger names).
Labels: QUOTED (path:line), COUNT (my `wc -l`/import scan), ARG (argument given here).

## 1. Breaks

### B1 (MAJOR) `shipped_adam_mu_limit` does not prove AdamBatch's smooth case: different limit object, different executed object

The design (§0.2, §6.1) says `shipped_adam_mu_limit` "covers AdamBatch's smooth case, no further work today".

**What Mu concludes.** `Mu/Limit.lean:91` `MuLimit u o q := Nonempty (Encoding ..) ∧ ∀ C, ReadoutLaw u o q C`. `ReadoutLaw.inProb`
(`:72-90`) says `empirical u o q f (θ n ω) (X n ω)` tends to `C.limit f c`. `Encoding.limit` (`:27`) is
`C.prog.encoded.ketAvg (C.test f) c`, an integral over the ket of a *compiled primitive program* chosen by `encode_row`.
The docstring at `Mu/Limit.lean:355-356` says "Identification with the printed operator recursion is open". `MLP.lean:145`
repeats it "above depth one". Only the shallow M = 0 case is identified (`ShallowRecursion.lean:173`
`shallow_mu_recursion`).

**What AdamBatch concludes.** `Reg.adam_out_limit` (`AdamBatch/Limit.lean:191`) is `ToConst` of the executed output
`netOut c.act (run c (init c T Ws)).W ..` to `∫ vv c (uStar c T (Fstar c T) (Gstar c T) ξ) * c.act (h2 ..)`. The limit
is the explicit constructed consistent pair (`Fstar := pairF c (EventRec.star ..)`, `AdamBatch/Consistent.lean:296`;
`uStar` uses `GenX.thetaStarG` over `idealPhi c Fs Gs`, `:34-38`), not an `Encoding.limit`.

So the two limit objects are different Lean terms, and no theorem identifies them.

**Consumers of the AdamBatch limit object (not counted by the design).** `uStar` occurs in `NetLaw/{Adam,AdamBatch,
AdamBatchRelu,AdamDegree,AttentionAdam,NormAdam}`, `UniformInTime/Adam/Law.lean:20` (`adamLimit` is literally the `uStar`
integral), and `StableDegree/{Adam,AdamAll,AdamFree}` (COUNT). The "second stage" (§4: depth, time-uniform) is
exactly `UniformInTime` and it quotes `uStar`. Moving them onto Mu requires the open "ket = printed recursion" theorem
for depth > 1. TP4bLimits NT/Clip/Dichotomy only identify it for the MLP (census_general.md:80). It is not in X1-X7.

**Executed object.** Mu's `run` is defined with `coordinateGradient` = Lean `deriv` of `Row.eval` (`Training.lean:36-41`).
The bridge to the shipped/AdamMlp run is `adam_run_matches` (`Mu/Adam.lean:200`) for `Weights 1 3 0` (one hidden
matrix, d = 2), batch B = 1, the fixed input `AdamMlp.x0`. The claim's own `used_by`
(`claims/tp4b_mu.py:171-174`) says: "adam_run_matches identifies the AdamMlp run at two hidden layers and B = 1 on x0.
Other depths and batches share the entrywise AdamMlp.adS formula". So at B > 1 or depth ≠ 1 there is no theorem that Mu's
`run` is the executed `AdamBatch.run c (init c T Ws)`. The design's "≈250 lines once for all models" is
extrapolated from `adam_gradients_match` (`Adam.lean:83`), which compares `deriv` against the hand-written
`GenX.netGradW/U/V` of this one MLP; it is per model, not per optimizer.

**Hypotheses/modes (checked, fine).**
- `ReadoutLaw` has in-probability, a.s., shared-scalar clauses, and PL tests of any degree p; stronger than AdamBatch's
  degree-1 `ToConst`.
- ε > 0, 0 ≤ β₂ < 1 (`Adam.lean:37`) vs `RegA` 0 < β₂ < 1: Mu is not weaker there.
- `SmoothKernel` (`Expression.lean:67`, `Differentiable ℝ f ∧ ..`) excludes relu, so AdamBatch's `RegA`+`KinkFree` relu case
  is not covered (design says so, X1).

**Verdict: WEAKER.** Same family of theorem, not the same quantity.

**Fix.** Add to the plan: (a) a theorem identifying `Encoding.limit` with the explicit recursion, or restating
NetLaw/UniformInTime/StableDegree on `Encoding.limit`; (b) a model-independent `deriv`-vs-shipped-VJP bridge (design F1,
but for smooth ops too); (c) generalise `adam_run_matches` to B > 1. Estimated 3-8k, uncounted.

### B2 (MAJOR) The reuse target (Mu) is not tied to the engine either; compliance claim is hollow

COUNT/QUOTED: `docs/formalization_map.md:107-108` rows `TP4bMu | 5916 | 0% .. extra | 0 / 13` and `AdamBatch | 5458 | 0% ..
research | 0 / 20`; `claims/tp4b_mu.py` has `used_by=_NO_RULE` for every claim except `shipped_adam_mu_limit` (a prose
`used_by`, read by no code).

Design A therefore swaps 0%-engine research for 0%-engine research, and adds 14k. §8.5's verified-core hook
(`Row.kernelClass`) is a one-line sketch. There is no statement that the engine's graph compiles to a `Row` computing the
shipped forward/backward (X5 "eval = Ops.*" exists only for `Ops.linear` in `adam_output_matches`; the VJP side is `deriv`). Under
CLAUDE.md "Formal work verifies the engine" the design ties nothing to the shipped engine beyond what the deleted code
already did (AdamBatch executes `Ops.linear` too, `claims/adam_batch.py:68`).

### B3 (FATAL for the ≈70k / −73k headline) The deletion ledger is not closed under imports

COUNT, family directories the ledger names (Programs/{Adam,Muon,Training}, AdamBatch, NormAdam, MuonBatch, MuonLimit,
General/X/Mlp*, BatchLimit, NormLimit, PreNormLimit, ResidualLimit, Attention{Limit,Heads,Adam,Scale}, AttnBall/Calc/Cond,
AdamNet, Transformer, Blocks/Train*, AdamRelu, RatesGeneral): 477 files, 98,163 lines (an upper bound; the design keeps
≈ 25k of it).
- 114 files (40,748 lines) *outside* that set import files inside it. Biggest dependents: Programs 22 files/5.4k,
  TP4bLimits 5/7.3k (including `Mu/Adam` <- `Programs.Adam.Exec`, `Mu/Regularity` <- `Programs.Adam.Defs`), TP4Class 4/6.8k
  (`Analytic.Program` <- `MlpT`, `Classification` <- `Programs.Training.Defs`), TPCor 4/3.4k, DepthRay 8/2.9k,
  Blocks 9/2.7k, NetLaw 15/2.2k, UniformInTime 2/1.1k, StableDegree 4/1.0k, LearningRateTransfer* 11/1.9k.
- Transitively, 75,910 of the 98,163 lines are reachable from files that are not deleted. Only 22,253 lines (130 files)
  can be removed without first porting a kept dependent.
- The design's "General/X/Mlp* ≈ 15k with BatchLimit..." cannot be deleted: `MlpNet/MlpDefs/MlpStep/MlpT*` are imported by
  ≈ 50 files outside (Blocks/Embed, CLT, TP4Class, LearningRateTransfer, NonSmooth, Univ, UniformInTime, Mu via
  `Programs.Adam.Exec`). The design itself keeps `Adam.Exec` (§8.1) and `Adam.Exec` imports `GenX.MlpNet`.
- Specific self-contradictions: `Programs/Muon/TauPos` (kept as "premise lemma") derives τ*>0 from `mu_pivots`
  (`TauPos.lean:1-9`: "At nonzero pivots (`mu_pivots`) ...") in `Pivots.lean` (411), which is in the deletable 2.7k.
  `ResidualLimit.OneStep` is imported by kept proved-once layers `OuterNG/Staged/Pathwise` and `OuterRate/Transfer`,
  by `Rates/{GaussWsum,ResidualRate}` (engine-read `min_width` family) and by DepthRay (8 files, which §4 keeps).
  `PreNormLimit.{StepIncoherent,OneStepScaled}` are imported by DepthRay (Lower, OpBounds, StreamNet, TStep).

### B4 (MAJOR) Engine-read or rule-model files are inside the deleted set

- `Proofs/Calculus.lean:10-11` imports `AttnCalc.NewtonSchulz` and `AttnCalc.Rotated` (design deletes `AttnBall/Calc/Cond`).
  `Calculus` is 17/18 claims engine-read (`formalization_map.md:150`).
- `RuleCheck/LinkAttendOverlap.lean:3` imports `AttentionScale.Exact`. RuleCheck is 69% engine-verifying
  (`formalization_map.md`, per-area table).
- `MuonBatch`: `MUON_RANK_CAP` is read by `tensor_engine/step_constants.py:76,1164` (`muon_rank_cap_range`). The ledger
  keeps only "tau/rank-cap ≈ 1.2k"; the family's `Pivots*/Sums` are imported by `TPCor.RMT.MarchenkoPastur` (`MuonBatch.Sums`).
- `Rates.UsedOnceStep` imports `RatesGeneral.Width` (design keeps Width, fine).
- The claims layer (design F4: "≈ 1 claim file per family") also has tests: `tests/test_claims_{adam_batch,muon_batch,
  muon_limit,norm_adam,attention*,transformer_adam}.py`, `Generated/*` and `Axioms/*` per family, none counted in the
  ledger; `Generated/NetLaw` imports `AdamBatch.ReluLimit`.

### B5 (MAJOR) X1 (a.e.-PL kernels) is under-specified; the jump-kernel case needs a moment theorem the design omits

`Outer.momBdd_xO` takes `KernPLU` (`Outer/MomBdd.lean:186-190`: "(hψ : KernPLU r ψ)"), and its proof goes through
`clippable_xO` / `defect_le` which use the PL constant. A kernel with a jump is not PL, so closeness of executed and
frozen rows (the heart of X1's "fraction of indices near N") needs bounded moments of the *executed* G-vars for jump
kernels first. The existing per-case proof avoids it only because `RegA` requires **act' bounded** (docstring
`AdamBatch/Limit.lean:2-8` and "needed for the stability of the backward inputs", `claims/adam_batch.py` hypotheses text).
X1's estimate (2.5k, analogue = class 𝒜 of GenX `NonSmooth`) does not include a `momBdd` for piecewise kernels.

Further limits of X1:
- Only the in-probability conclusion survives: modulus ω(δ) and μ(N_δ) have no rate, so `nexort_complete`, a.s.
  clauses and `InvSqRate` fail for aePL kernels. The `theorem nexort_master_adm` sketch (§2.3) says "same conclusion
  as master_xO / nexort_in_probability"; the table in §4 does not say this.
- Order ≥ 1 is a CONJECTURE (design F2). This is exactly sign/Lion/Adam-ε→0, whose discontinuity set {m_ij = 0} is a
  condition on the pair (R_α, R_β). So the elementwise undamped row of §3.2 is not covered by what is PROVED, and the
  1,762 lines of `Programs/Adam` Eps0*/Sign* (kept) are the only existing proof.

### B6 (MAJOR as written, MINOR in effect) The Muon "PROVED" argument is wrong as stated and unnecessary

§3.2: "Let U ... G = A C Bᵀ with A, B ∈ ℝ^{n×K} of full column rank, K ≤ n − 2 ... **No pivot or rank hypothesis is
needed**." The equivariance argument gives the core form only under full column rank of A, B (and uses K ≤ n-2 and
`dim span(A)^⊥ ≥ 2`); the uniqueness of R and "R depends only on Grams" also use full rank (A' full rank to cancel).
Full column rank of A = [δ_s], B = [x_s] at the limit *is* the pivot/nondegeneracy condition the design says is
not needed. The true reason is Core.lean's direct algebra: each Newton-Schulz step `a X + (b XXᵀ + c (XXᵀ)²) X` maps A R Bᵀ to
A·nsCore(P,Q,R)·Bᵀ for any A, B (`Muon/Core.lean:26-28`), with P = AᵀA, Q = BᵀB; no equivariance and no rank are used.
So the conclusion for shipped NS Muon HOLDS, the argument given is WEAKER (hypotheses hidden), and the equivariance
lemma should be dropped. It does not extend to U = polar (design O1 says so).

Also: `orthogonalise_core` is for the shape where the momentum input is `A C Bᵀ` with A = [backward rows δ_s], B =
[forward rows x_s] of an n×n hidden matrix (`Core.lean:1-8`); the rank-cap/transpose branch and rectangular weights
are outside; and the τ*>0 premise at ε0 = 0 is today derived from pivots (B3), i.e. a (U)-type fact for a model, not an emitted
`Stated` scalar. With ε0 > 0 (`nzExec` smooth) Muon needs X3 `core` only, not X2.

### B7 (MINOR) X2 localisation argument: holds with a precondition the design does not state

The argument (f̃(c,x) = f(π(c),x), event "earlier scalars within ρ/2", induction as in `nexort_ae`) is sound if the
scalar coordinates of the kernel's argument are identifiable as constant-in-α registers. In `Outer` the row R_α is
a plain vector (`Outer/Lang.lean:1-10`); the distinction is only syntactic (order-1 registers ignoring R_α). The
kernel class must carry the set of scalar coordinates. Also it gives only in-probability/ae (no complete/rate unless the
scalar-history rate `gaussian_history_rate`, `OuterNG/Feedback.lean:204` is localised too). Verdict HOLDS. The 7 `P.regular` sites cited
should be re-counted by the designer, but the 0.8k estimate is plausible.

### B8 (MINOR) Rate claim (§6.3) HOLDS but is weaker in what it quotes

`nexort_deterministic` (`OuterAS/Master.lean:18-24`) is for a *deterministic* scalar sequence s_n → c₀. The trained
network's feedback scalars are random; the needed ingredient is the local rate used in `Mu/Limit.lean:~300-330`
(`ket_close_of_local_rate`) plus `gaussian_history_rate`. Mu's `ReadoutLaw` has no rate clause today. So "train_limit with
I := InvSqRate" is X7 (0.5k) of real work, not a respecialisation. The engine claim is exponent-only
(`rates_general.py:116-134`), so nothing is lost mathematically.

### B9 (MINOR) (L)/(U)

Mostly honest (O1, O2, O6 state it). Two overreaches: (a) §5.2 "witnesses are an instance of `Admissible`, provable once for
Gaussian init and smooth kernels (≈1k)": for the relu/X1 case the null-set premise `μ_k(N) = 0` fails for zero inputs
(`claims/adam_batch.py:190-193`) and for Muon ε0 = 0 the τ*>0 witness needs pivots; neither is a theorem for all batches.
(b) The ledger deletes 2.9k lines of AdamBatch pivot/cancel/weighted files and the closed-form
`adam_batch_tanh_weighted_limit` (expanded-batch limit) as "not needed by the limit theorem". They are
the engine's only (U) results about those degenerate classes; deleting them is a content loss, not a refactor.

### B10 (MINOR) CLAUDE.md compliance

- "No special cases / growing hooks": X3 adds `pointS`, `core`, `rowAvg`, `decay`, `rowScale`, each introduced for one
  optimizer family (core: Muon; rowAvg: factored Adam; rowScale: Sphere). The classes E/R/M/G in §3.2 are the per-family
  hook set the rule warns about.
- "Proofs replace tests": not addressed for the generators/tests (B4).
- "Derive everything": the optimizer table rows for Shampoo, SOAP, Grafted, Sphere, LARS are CONJECTURE/obstruction
  with no proof sketch; the design only proves (loosely) Adam and NS-Muon.

## 2. Instance-claim table

| claim | general theorem G | verdict | why |
|---|---|---|---|
| `shipped_adam_mu_limit` covers `adam_batch_limit` smooth (§6.1) | `architecture_mu_limit` | WEAKER | different limit object (compiled ket vs `uStar`), executed object bridged only for H=1,B=1,x0 (B1) |
| Mu is "the training functor", exact at every width | `assignments_correct` (`Correctness.lean:669`) | HOLDS (Mu's own `run`, smooth kernels) | `deriv`-defined gradient, not shipped VJPs |
| AdamBatch pivot files deletable | none needed for smooth case | HOLDS for Mu path; FALSE for relu/zero-input | NullTop atoms, B9 |
| AdamBatch relu via X1 | `master_xO` + X1 | WEAKER / unproved | needs bounded-jump moment theorem, in-prob only (B5) |
| Muon = A·R(Gram)·Bᵀ by equivariance | none (PROVED in doc) | WEAKER | argument needs full rank; direct algebra works (B6) |
| Newton-Schulz Muon needs no pivot (ε0 > 0) | `orthogonalise_core` + `master_xO` | HOLDS | polynomial core; X3 `core` + scalar registers as kernel args |
| Muon at ε0 = 0 | X2 + τ*>0 premise | WEAKER | τ*>0 proved from pivots today |
| X2 localisation | `nexort_ae` induction | HOLDS | identify scalar coordinates (B7) |
| X1 order-0 | class 𝒜 argument | WEAKER | moments, in-prob only (B5) |
| X1 order ≥ 1 (sign, Lion, Adam ε→0) | none | CONJECTURE (design agrees) | |
| rate `netsor_mlp_t_steps_rate` | `nexort_deterministic` | HOLDS (needs X7) | deterministic scalars only as stated (B8) |
| UniformInTime / DepthRay "second stage on LimitProg" | Mu ket | FALSE as "no extra work" | consumers use `uStar` (B1) |
| `ResidualLimit/PreNormLimit/General.X.Mlp*` deletable | | FALSE | imported by kept core (B3) |
| clipping = scalar register coefficient | `pointS` (X3) | UNPROVED | `TP4bLimits/Clip` 4.8k stays separate |
| weight decay | `decay` (X3) | UNPROVED, plausible | W_0 coefficient: matmul with a_t W_0 |
| TrainedAttention bounds ≠ instance | bound functor B | HOLDS (honest) | |

## 3. Optimizer and limit-kind coverage against `calculus.py`

- SGD, momentum (Identity): covered (Mu stationary Q).
- Adam ε > 0: covered by Mu for its own `run`; AdamBatch/NormAdam/Attention/Transformer limits need B1 fixes.
- sign, Lion, Adam ε→0: not covered (X1 order ≥ 1).
- Muon (fixed NS steps): conclusion plausible, needs X3 `core` (unbuilt) + B6 fix; batch B > 1 core C general OK;
  exact polar, spectral clip, Stiefel: outside (design O1/O8).
- clipping, weight decay, Sphere, Shampoo, SOAP, Grafted: hand-waved CONJECTURE rows.
- Limit kinds: init/trained/batch OK; depth and SDE explicitly deferred; rates need X7.

## 4. Corrected size estimates (COUNT, uncertain where marked)

| item | design | corrected |
|---|---|---|
| families named in ledger (wc over directories) | ≈ 98k incl. stays | 98.2k (477 files); counts for single families match within 3% |
| deletable now (closed under imports of non-deleted files) | ≈ 70k limits + 17k bound | ≈ 22k (130 files); 76k is reachable from kept files |
| ported-first dependents (114 files) | not counted | 40.7k lines to port or delete (TP4Class 6.8k, TPCor 3.4k, DepthRay 2.9k, NetLaw 2.2k, UniformInTime/StableDegree 2.1k, ...) |
| added, limits | ≈ 8.8k | 8.8k + identification theorem 1-3k + bridges 2-5k + port of dependents ≥ 5k: ≈ 17-22k (CONJECTURE) |
| net | −73k | **−10k to −30k** if the dependents are ported; −8k to −10k with only the safe 22k |

The qualitative claim (a general master theorem plus one training functor can carry the families) is unrefuted. The numbers
and the "10-line instance" claim are.
