# Adversary report on design B (limit calculus)

Read-only study at branch cl-limit-calculus. Nothing was built. Quotes are path:line under `formal/TensorEngine/Proofs/`
unless stated. `wc -l` counts are mine.

## Breaks

### 1. MAJOR. `master_xO` covers the Adam outer programs only for pseudo-Lipschitz kernels; the ReLU headline is not covered

- `master_xO (hψ : KernPL r ψ)` (`Programs/Outer/MomBdd.lean:198`). `KernPL` (`Programs/Outer/Limit.lean:23`) asks every
  line's kernel ψ_b to be `PLn` jointly in (outer row, summed rows). The conclusion is mean-square closeness of
  executed vs frozen rows plus `GenX.Good` (in-probability convergence of every PL average, `Degenerate/FrozenDefs.lean:33`).
  Mode and limit object match the Adam headlines. The hypothesis does not.
- A register that is `act'(h2)` with act' = relu' is an order-0 kernel `step(g_α)`, which is not PL. So relu Adam
  (`AdamBatch.adam_pw_avg_limit`, `AdamBatch/Limit.lean:137`; `NormAdam` relu; `AdamRelu`) is outside `master_xO`.
  The whole `Outer` chain is PL-specific: `frz_pl` ("every frozen register is pseudo-Lipschitz",
  `Outer/Limit.lean:7`), `frRows_good` via `coordPL_rowF`/`frz_pl` (`Outer/Master.lean:48-50`), `momBdd_xO`.
  A discontinuous register breaks `frz_pl`, so R2 is not "run `rows_close` with `RowsLLN`". It is a PW rebuild of
  `Outer/{Frozen,Moments,Master,MomBdd}`. The PL version is 3389 lines (`Programs/Outer/*.lean`). Design B says
  1.5-2.5k and marks it CONJECTURE. Expect 3k or more.
- `Consistent`+`Exist` unnecessary: HOLDS for PL kernels. The frozen registers are defined by recursion on the line
  index (`Outer/Limit.lean:1-9`), and the Adam copies' fixed point is the same staged recursion (`Adam/OuterRec.lean:1-6`:
  "defined by recursion over the events"). But `Exist` also proves Lipschitz Fs, Gs under PW rows
  (`Adam/Exist.lean:1-9`). For relu that content is needed again, in R2.
- None of the four Adam directories imports `Outer.Limit/Master/MomBdd` (grep of imports). They use `Outer.Regular` and
  `InProb.Outer`. `Outer.Regular` (bounded in the outer row, growth (1+‖w‖)², `Outer/Regular.lean:11-13`) is a different
  class from `KernPL`. No lemma `Regular → KernPL` was found. E1 (Adam MLP as an xO program) is unproved, not just
  "CONJECTURE: n-uniform". `PwExpr` (design §2.1) does not exist in the repo; the class is `PExpr`.
- Fix: scope R1 to PL/smooth-act' Adam; budget R2 as new mathematics; state `KernPLU` for Adam in E1 first.

### 2. MAJOR. AdamNet does not generalise to an `OptSpec` field by a refactor; Adam-specific facts are baked into about 2.7k lines

- `Net` hard-wires `β₁ β₂ mlr meps vlr veps` (`AdamNet/Defs.lean:54-66`) and `acfg` (`Defs.lean:369`).
- Adam-specific facts used by name (grep `adS`, `StepReg`): `Align.lean` (180, `StepReg`, `adS₁` positivity
  `E[adS₁(G)G] > 0`); `Parity.lean` (703, `adS_neg` oddness, `adS_zero_hist`); `Zero.lean` (335, zero history);
  `Cont.lean` (245, `adS_const_hist`, `adS₁_eq`); `Own.lean`, `ContRows.lean` (`adS_bound`, `adS_lip`, `adS_pl`);
  `Consistent.lean:35,55`. The `EntryOpt` of design §2.3 has only `upd, pl, causal, atomless`. It omits oddness,
  zero-history, step-1 alignment, boundedness. SGD is unbounded and `adS_bound` is used at `Own.lean:101`,
  `ContRows.lean:54,121,167`.
- `Ostar/zStar/Fstar/Gstar` occur about 150 times in `AdamNet` (Cont 26, Parity 31, Zero 24, Own 6, Support*, VecPos,
  Close, ContClose, Limit) and in 8 `Transformer/` files (FeatureLearning*, Init*). Replacing `Consistent` by
  `frz`/`ket` forces a bridge theorem and reproving the statements of about 3.5k downstream lines. The design counts
  AdamNet as "moved, not lost, ≈1.3k".
- `AdamNet` imports `AttentionAdam.MatrixInvariant`, `AttentionAdam.Step`, `AttentionLimit.LinProg` and `Init`
  (`Defs.lean:8-9`, import list). So "delete AttentionAdam 3.5k" is circular until AdamNet is re-based.
- `Reg` in AdamNet requires bounded Lipschitz `bmul` (`Proto/AdamBatchViaNet.lean:104` uses `hc.dactB`). Therefore
  `AdamNet` is not a base for the relu headline. The prototype `Proto/AdamBatchViaNet.lean` (256 lines, moment limit
  only) is not mentioned by the design.
- Fix: list the Adam facts as `EntryOpt` fields (`odd`, `zero`, `align`, `bdd`). Muon (not entrywise) and sign (not
  Lipschitz) then fail some of them, so the interface forks.

### 3. MAJOR. The deletion estimate (45-55k) is about 1.6x too high; the net saving is about 10k, not 30k

Recounts below (§Sizes). Own-prefix counts give 9.0k for SGD "template" files (design: 12-14k), 2.0k for
`Programs/Adam` (3.3k), 2.7k NormAdam (3k), 2.2k AttentionAdam (3.5k), 3.4k Muon (5k). The Trained* row (12-16k) is
inconsistent with the design's own §6.2 (≈4.5k) and my count of Local*/Claims*/Quant*/ModelHd*/Net/Det (3.6k). The
design says it did not read `TrainedStack/*Sub`. Many "deleted" files are imported from outside the family:
- `Programs/Adam`: `Defs` (AdamNet/Align, NetLaw/Defs, Transformer/Cfg, TP4bLimits/Mu/Regularity, NormAdam/Cfg),
  `Exec` (AttentionAdam/MatrixInvariant, TP4bLimits/Mu/Adam), `Limit` (AdamRelu/Final, NetLaw/Adam,
  StableDegree/Adam*, Proto), `IdealPL` (AdamRelu/Cfg, AttentionLimit/SoftmaxPlx, AdamNet/RowCalc), `Meas`, `AdamMap`,
  `ThetaCongr`, `TanhAdam`, `LimOut` (AdamRelu/Final), `IdealProg` (AdamBatch/Diag).
- 14 of 20 files in AdamBatch's "kept N-mass" import deleted files (Pivots, ReluPiv 656, Cancel, GramDefs, ReluNull, ...).
  They must be restated against `LimitData`. That cost is in no row of §5.
- `AttentionLimit/Grad` is imported by `Blocks/HeadGrad` and `Blocks/MoeTrainGrad`; `ResidualLimit/Net` by
  `DepthRay`; `ResidualLimit/OneStep` and `PreNormLimit/OneStepScaled` by DepthRay and OuterRate/OuterNG (these
  are not in the deletion list, but the Grad/Net next to them is).
- Engine-read statement layer: claims in `tensor_engine/claims/adam_batch.py` etc. quote `§Fstar`, `§Gstar`, `§uStar`,
  `§KinkFree`, `§RegA`, `AdamBatch.step/run/Xexec` (e.g. `adam_batch.py:151-220`). Files that mention them: 6 claim
  modules, `Generated/{AdamBatch,AdamLimit,AdamRelu,NetLaw,NormAdam,StableDegree}.lean`, 33 Proofs files. The 17
  in-scope claim modules total 7.8k Python lines, plus 1.9k generated Lean and `tests/test_claims_*`. All need rewriting
  when the limit object changes from `Fstar` to `LimitData`.

### 4. MAJOR. `atomless` is the wrong hypothesis for sign/Lion/ε=0 on ReLU networks

The sign kernel kinks at {history = 0}. For a ReLU net the entry gradient δ_i x_j has an atom at 0 (δ_i = ℓ' v_i relu'(h2_i)
is exactly 0 with probability about ½). The shipped `SgReg` (`Programs/Adam/Eps0SignProg.lean:20-26`) therefore assumes "act,
act' vanish only on Lebesgue-null sets" and covers one step only. So `EntryOpt.atomless : NullSet upd` (design §2.3) is
unsatisfiable for ReLU. It needs "executed and frozen are exactly zero together" (stability of atoms), a different
theorem.

### 5. MAJOR. Wrappers do not fit the `EntryOpt` type

`upd : (t) → (Fin (t+1) → ℝ) → ℝ` reads one entry's gradient history. Global-norm clip `c_t = min(1, τ/‖g‖_F)` and
decay-as-gradient-wrapper multiply histories by a scalar that depends on the whole matrix, so `clip τ o` is not an
`EntryOpt` of the same entries. It needs scalar side-registers, i.e. a third class. `Grafted`, `Kronecker`, `Rotated`,
`Chain` (calculus.py:3099, 2601, 2829, 3427) and any Manifold/`Constraint` (calculus.py:3588-3800) are not handled
(the design says "out" or "none" for Shampoo/SOAP/manifolds). That is the optimizer coverage of the engine's own
calculus: SGD, Adam, Muon only are really covered.

### 6. MAJOR. R2 and `Net.pw`/`KinkFree` still carry the Adam-specific analytic argument

`ReluNull.lean:6-14` proves no atom via "identity theorem for analytic functions, or strict monotonicity" along the
Adam trajectory (`Programs/Adam/Traj`, `FrzNull`, `AdamRelu/NullMom`). Design §7.3 admits this is Adam-specific and
does not transfer to Lion/Muon. So "KinkFree: derived per instance (U)" is per (optimizer × architecture) again.

### 7. MINOR. `LimitData` is not "computable"

`Outer/Limit.lean` (frz, `vlim`) defines the limit by nested Bochner integrals over Gaussians; `zRow` uses
`GenX.zG`/`thetaStarG`. These are real-analysis definitions, not decidable data. The (L) check "pivot ≠ 0 at constants"
needs a certified quadrature that does not exist in the repo. The design's phrase "computable, no randomness" is
false as a Lean object.

### 8. MINOR. Compliance

- "Fully general, no special cases": the design adds `KClass` with three routes, `OptSpec` with two classes plus two
  wrappers, and a separate `Scale` target. CLAUDE.md names "a growing set of base-class hooks for one family" as the
  warning sign.
- "Formal work verifies the engine": the `Scale` half (`evaluate_sound`, `RuleCheck`) is tied to the shipped rules. The
  limit half is tied to the engine only through the Python claim strings and the `Training.adamUpd` mirror
  (`Adam/Defs.lean:12-20`), which is also what the old directories do. `Net.eval ↔ Ops` is CONJECTURE.
- "Proofs replace tests": the design never says which of `tests/test_claims_*`, `tests/adam_programs.py`,
  `tests/test_batch_repeated.py` it deletes.
- (L)/(U): §7.1 states the lesson correctly. `rc` constants and "decided at witness" are consistent with it. No claim
  that computation settles (U) was found, except the unproved "`PivotOK` ... computable" in break 7.

## Instance claims

| claim | verdict | reason |
|---|---|---|
| Adam MLP/PL is an NE⊗OR⊤ program with `KernPL` (§2.1) | UNPROVED | `Outer.Regular` ≠ `KernPL`; E1 not done |
| `master_xO` gives the Adam limit, no Consistent/Exist | HOLDS for PL act'; FALSE for relu' | `KernPL` excludes the step register |
| R2 `master_xO_pw` | CONJECTURE, understated | new PW copy of 3.4k PL chain |
| R3 clipped core = `frozen_close` | HOLDS for Muon only | exists (`Muon/Limit`), clip event |
| AdamNet generalises to `OptSpec` | WEAKER | oddness/zero/align/bounded hard-wired (break 2) |
| AdamBatch headline is an instance of `Net.avg_limit_pw` (§6.1) | WEAKER | AdamNet has no `pw`; `Proto` uses `dactB` |
| T0 `exec_eq` replaces `Exec/Layout/Net` | HOLDS as shape, unproved | `AdamNet/ExecEq` exists for PL Adam only |
| T4 rate from `netsor_master_rate` via `rc` | WEAKER | pivot and 10^(6.4e7) constants, as design says |
| `OuterRate` covers `xO` of Adam | UNREAD, design admits | not checked here either |
| sign/Lion via `atomless` | FALSE for ReLU | atoms of δ_i x_j at 0 |
| clip as `OptSpec.clip` | WEAKER | not entrywise |
| SGD/momentum = `EntryOpt` linear | HOLDS | but `bdd` shortcuts unusable; no proof exists |
| Muon = class C | HOLDS (existing per-instance proofs) | the generic class C is new work, 3-4.5k |
| scale kind = `evaluate_sound` + `RealPrim` | UNVERIFIED | design did not read TrainedStack/Sub |
| N-mass (≈23k) stays | HOLDS | but needs restating against `LimitData` |

## Corrected size estimates (lines)

| directory | design "removed" | recount (own prefix list) | note |
|---|---|---|---|
| Programs/Adam | 3.3k | ≈2.0k | Defs, Exec, Limit, IdealPL, Meas, AdamMap, ThetaCongr, TanhAdam stay (outside users) |
| AdamBatch | 3.3k | 3.3k | exact, but 14 kept files need rewriting (≈1k) |
| NormAdam | 3k | 2.7k | |
| AttentionAdam | 3.5k | 2.2k | AdamNet imports it |
| AdamNet | 1.3k moved | ≈0 | Ostar used in ≈3.5k downstream lines |
| Muon (Programs+Batch) | 5k | 3.4k | needs new class C (3-4.5k) |
| SGD six dirs | 12-14k | 9.0k | Grad/Net partly used by Blocks, DepthRay |
| TrainedAttention/Stack/Deep/Rules | 12-16k | 4-8k | design's own §6.2: 4.5k |
| rates Train*/MlpT* | 2k | 2k | |
| **total removed** | 45-55k | **≈28-33k** | |
| new proved-once | 15-22k | R2 +1.5k, OptSpec fork +1k, restating N-mass +1k, claims/tests rewrite not counted | ≈19-27k |
| **net saving** | ≈30k | **≈5-12k** | |

Python claims (7.8k), generated Lean (1.9k) and tests are extra work either way; none of it is in the design's table.
