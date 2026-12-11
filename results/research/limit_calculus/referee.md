# Referee report on `RESULT.md` (limit calculus), cold read

Read: `CLAUDE.md`, `RESULT.md`, code, `docs/formalization_map.md`, census/measure files only to locate evidence. Not read: `design_*`, `adversary_*`, transcripts.
Branch `cl-limit-calculus`, merge-base `c2b094b5` (confirmed). The branch adds exactly the two `Proto/*.lean` files (874 lines).
Checked by me: both prototype files compile (`lake env lean`), `#print axioms` on a scratch copy gives `[propext, Classical.choice, Quot.sound]` for `adam_out_limit_via_net`, `out_limit`, `avg_limit`; no `sorry`/`axiom`/`native_decide` in `Proto/`.
Scratch artifacts: `/tmp/claude-0/s/139149184927/scratchpad/ref/` (`clos.py` import-closure script, `A.lean`, `A2.lean`, `M.lean`).

## Verdict in one paragraph

The census arithmetic and the prototype's Lean are sound. The conclusions drawn from them are not. The prototype replaces no existing file today. About 1.3k of the "3.2k bespoke closure" is still needed by the prototype itself. The other ~1.9k is the piecewise (relu-capable) closeness machinery that `adam_pw_out_limit` and `ReluLimit` still import. The net-shrink range is not derivable from the numbers given. The engine-value claim for stage 1 contradicts `formalization_map.md`. "Worth building" conflicts with `CLAUDE.md` unless it is restated as conditional. Several general theorems the per-case directories already use were missed.

## MUST-FIX

1. **"3.2k lines replaced" is wrong, and so is the stage-2 delete of ≈3.3k for AdamBatch.**
   - The 3,200 is MEASURED-OK as a count: 15 `AdamBatch/` files on `Limit.lean`'s import closure. 3,200 is the closure of `AdamBatch.Limit`, not what the prototype replaces.
   - The prototype itself needs part of it. I replaced `import AdamBatch.Limit` in a scratch copy with `Exec`, `Layout`, `IdealPL` (closure: `Net`, `Defs`, `Exec`, `IdealPL`, `Layout`, `Congr` = **1,310 lines**, plus `Programs/Fibers` and `BatchLimit/Sample` = 328). It compiles unchanged. Those files are the executed-run definitions and `Reg`, which every instance still needs.
   - The rest (~1.9k) is not dead. `AdamBatch/Limit.lean` is the PW-capable file: `adam_pw_out_limit` (:119), `adam_pw_avg_limit` (:137), `adam_pw_net_avg_limit` (:150). `Reg.adam_out_limit` is derived from the PW theorem via `kinkFree_fnE` (:74, :170-190). `AdamBatch/ReluLimit.lean:18` imports `AdamBatch.Limit`. So nothing in this closure can be deleted until X1 (stage 4) ports the relu headline.
   - Correct statement: instance 520 lines vs 0 lines replaced today; ≤1.9k replaceable after X1 lands. Stage 2's "delete ≈3.3k" for AdamBatch must be 0 at stage 2.

2. **The net-shrink range is not supported by its own inputs.**
   - §0.3: "22–33k removable against 17–27k new ⇒ net −5k to −30k". The arithmetic gives **+5k (growth) to −16k**.
   - §5: stages 2–6 give new 16–22k against deletes 44–54k (-22k to -38k). Without stage 6, stage 2+3+4+5 deletes of 29.3k against new 12–16k give **−13k to −17k**. The text says "−5k to −15k".
   - Three different ranges appear (−5..−30, −25..−35 / −5..−15, and the one derivable from the table). The reader cannot tell which is the claim.
   - Stage 6 (15–25k "mostly in `Programs/`") carries the whole "−25k to −35k" and has no measurement, no prototype and no instance. Presenting it in a total next to measured items is a CONJECTURE passed off as a range.

3. **Engine-value claims contradict `docs/formalization_map.md`.**
   - Stage 1 says restating `TrainedRules/Attention/Stack/Deep` headlines "moves the families from research/cited to the rule-model bridge". The map's `claim theorems about the model` table (~l.270-285) already shows TrainedDeep **11/12**, TrainedAttention **6/13**, TrainedStack **10/26**, TrainedRules 10/20 as about the rule model.
   - They are demoted not for lack of model statements but because they conclude only an upper bound (`one-sided`: TrainedDeep 85%, TrainedAttention 50%) or rest on hypotheses training breaks (`conditional`: TrainedDeep 13%, TrainedAttention 34%, TrainedStack 34%). The bound functor leaves both demotions in place. The engine payoff of stage 1 is therefore unsupported.
   - §1.3 lists as "engine-read":
     - `SinkhornSensitivity`: map row says 0%, `named`, 0/1 claims read.
     - `DepthRay`'s `depth_ray_sgd_exponents`: map says DepthRay is 0/23 read, 0%. The claim is checked only by `tests/test_claims_depth_ray.py` against `derive_for`; no `tensor_engine/` module reads it.
     - "TP4Class's 5 certificate claims": the map row is `TP4ClassCert | 5` **lines**, 0/2 claims read, `undeclared`.
     - `Rates` has 0% verification credit (55% one-sided); only `min_width.py` reads 4/11 claims.
   - §1.3 also says every directory in §1.2 except TrainedRules is "TP research only". TrainedDeep/Attention/Stack have model-statement credit (above); that is not "research".

4. **The verdict ignores `CLAUDE.md`'s focus.**
   - Rules: "Lean work serves coefficient correctness and must be tied to the shipped engine"; "Formal work verifies the engine"; "No dead code".
   - By RESULT's own §0.4, stages 2–6 (nearly all new Lean, 17–25k lines) have no engine value, and stage 1's is unsupported (item 3).
   - "Worth building as a consolidation" is therefore not what the evidence supports under the binding rules. It supports "worth building only if the research directories are kept". RESULT never weighs the alternative the rules point at: demote or delete research directories with 0% credit, with no new proofs. The honest verdict is conditional, or "defer".

5. **Staging order is inconsistent.**
   - Stage 2 routes AdamBatch/Programs-Adam/NormAdam/AttentionAdam through AdamNet and "restates claims (statements only)". G2 (limit-object identification) comes in stage 3.
   - The claim statements are explicit: `Generated/AdamBatch.lean`, `adam_batch_pw_limit_identity` (`:63-72`) states the limit as `∫ vv … act (h2 …) ∂stdPi`, with Fstar/Gstar. The docstring says "**No hypothesis on β₁**".
   - Downstream importers of the bespoke closure: `NetLaw/AdamBatch.lean`, `NetLaw/AdamBatchRelu.lean`, `MuonBatch/Witness.lean`, `MuonBatch/PivotsRel.lean`, `Generated/AdamBatch.lean`, `Axioms/AdamBatch.lean`.
   - Without G2 and a β₁-free `StepReg`, stage 2 cannot restate or delete anything. The prototype's constant `momR (mStar (Ostar))` and its added `0 ≤ β₁ < 1` both make it a different theorem from the claim.

6. **"The instance route works" is shown for one theorem on one of four copies.**
   - AdamMlp prototype: sample space `(mlpNet c).nMat T`, not the original's, so it replaces nothing. Its theorems are `out_limit` and `avg_limit`, not `adam_mlp_t_steps_limit`.
   - NormAdam and AttentionAdam: untried. §1.2's "AdamNet's statement covers their smooth case (proved here, §3)" is PROVED for AdamBatch only (under extra β₁, weaker constant). Label it CONJECTURE for the other three.
   - AdamNet is not independent of the "copies". Its closure includes **1,659 lines of `Programs/Adam/`** (`Defs`, `Exec`, `Congr`, `IdealPL`, `OuterDefs`, `OuterClose`, `OuterRec`, `ThetaCongr`, `AdamMap`) and **1,172 lines of `AttentionAdam/`** (`Step`, `Cols`, `Layout`, `Run`, `OuterExec`, `Congr`, `Rows`, `MatrixInvariant`). `AdamNet/Consistent.lean` imports `Programs.Adam.OuterClose/OuterRec/ThetaCongr`. These cannot be deleted.
   - Measured deletable upper bounds (own `Limit` closure minus AdamNet closure): AdamBatch ≤1.9k (after PW), Programs/Adam 1.3k, NormAdam 2.9k, AttentionAdam 2.5k = **≤8.6k, not ≈10k**, and none of it before X1.

7. **Missing general theorems the per-case directories already use** (RESULT §0.1 / §1.2 never mention them):
   - `Programs/Degenerate/FrozenClose.lean` (335 lines, `rows_close` :316): the header says it is the setting "for the Adam limits `AdamMlp`, `AdamBatch`, `NormAdamExec`, `AttentionAdam.Prog`"; imported by `AdamBatch/CloseBase`, `Programs/Adam/CloseBase`, `NormAdam/CloseBase`, `AttentionAdam/Close`, and `AdamNet/RowCalc`. So "the 4 copies re-prove the same closeness induction" is overstated: the induction already is a shared theorem; what repeats is its per-copy discharge (`CloseInd` 276 lines, `IdealPL`, `RowPW`, …).
   - `Programs/Training/RowProg.lean`: "the general limit theorem behind several training steps, batches, Adam and relu" for the one-hidden-layer family (Programs/Training 7.7k).
   - G1 prior art: `NetLaw/Transport.lean:87 map_matsLaw_sel`, `Programs/K4.lean:53 matsLaw_map_blk`, `:145 matsLaw_map_toPS`. The prototype's re-indexing is not shown to be new.

## SHOULD-FIX

1. §2.4 says the prototype's "space bridge 235 lines, most of it generic" (G1). My section count: `Index` 90 + `Res` 42 + `Transport` 66 = ~200. Only `Transport` (66) is generic. `Index` (`vecOf`, `Tag.equiv`, `card_tag`, `M_le`, `ι_injective`) and `Res` (`aA_init`, `init_res`) are layout-specific.
2. The "run bridge 175 (yes, G3)": `gradW_eq/gradU_eq/gradV_eq/toIR_step` are the three per-architecture gradient equalities. Generic only if a reverse-mode lemma exists (CONJECTURE ≈1k). The "0.1–0.3k per architecture" is therefore a conjecture on two unbuilt generators. §0.3 states it without a label. The one real data point, Transformer through AdamNet, is 4,233 lines, of which ~2.3k are class b plumbing (`census_arch`: executed run = AdamNet run ≈1.9k). RESULT does not weigh this.
3. Per-instance "0.5k today" omits the executed-run definitions the instance imports (Defs 274 + Exec 343 + Layout 130 + Net 41 + IdealPL 219 + Congr 303 ≈ 1.3k). Real cost today = 520 + ~1.3k.
4. Muon citations:
   - `Programs/Muon/Limit.lean:195` applies `netsorGenM_master` with `hND` (nondegeneracy), not `_frozen`.
   - `Programs/Muon/FrozenLimit.lean:94` is the frozen instance (`_frozen_lt`).
   - `MuonBatch/FrozenLimit.lean:87` uses `_frozen_lt` (Frozen.lean:289), a variant.
   - `Blocks/Block.lean:89` is inside `block_master` (:78) via `netsorGenM_master_deg`; `block_master_free/stat/pw` are at `Block.lean:152`, `Stat.lean:289`, `PwBlock.lean:268`.
5. "PROVED in outline in `design_A.md` §2.3" (X2) is not PROVED under RESULT's own definition. Downgrade to CONJECTURE, or have the lead check it.
6. The extra hypothesis: β₁ is used in `AdamNet/Zero.lean:66` and also `RowCalc.lean:74` (rebundling into another structure). "Can be dropped by weakening `StepReg`" is CONJECTURE, unlabelled.
7. §6.1's "about 23k lines of nondegeneracy" has no source in the census files (no sum is given). Label CONJECTURE or add the file list.
8. "≈36k abc/abcd duplication": 16.4k (Dichotomy) + 19.8k (Analytic) is the sum of the two, not a duplicated amount. `measure_dup` gives TP4Class↔TP4bLimits 12-gram share 0.04 and line share 0.01. Say "36k of two parallel classifications; textual overlap ~0".
9. §1.4's "exactly what an IR parameter absorbs" is conjecture presented as fact (no experiment shows the case index is the only difference).
10. Support-directory sizes (72k) are outside `Proofs/` (TensorEngine/Generated, Axioms, AbsInt, Soundness, Rules, Ops, OpsReal, Core). Say so: §1.1 lists them beside the 587,724 of `Proofs/`.
11. The §7/§8 placeholders must be filled in or removed. The Proto files sit in `Proofs/` and add 874 lines; state that the counts exclude them.
12. Numbers to correct (see size table): `AdamMlpViaNet` 354 lines (not 349); Outer family 22.8k (not ≈19k); four Adam dirs 23.9k (not "about 22k"); NormAdam 5.45k (§0.3 says 5.4k, §1.2 5.5k); AdamNet Adam-specific "≈2.7k" is 1.66k (Align+Parity+Zero+Cont+Own) or 2.42k with ContClose/ContRows; per-copy template "2–3.9k" measures 2.9–3.7k.
13. Claims sourced only to adversary files (76k of 98k reachable; "design A's equivariance proof needs full column rank"; adversary breaks) could not be verified by this referee. Quote the evidence in RESULT.

## Per-claim verdict table (RESULT §0, §1.2, §2, §3)

| claim | where | verdict | what I found |
|---|---|---|---|
| `AdamNet.Net.mom_limit` / `avg_limit` at `AdamNet/Limit.lean:64,89` | §0.1 | HOLDS | `theorem mom_limit` :64, `avg_limit` :89 (`own_limit` :103, `vown_limit` :138 in census) |
| `netsorGenM_master_frozen` at `Degenerate/Frozen.lean:214` | §0.1 | HOLDS | statement takes `hφS : MsStab …` `hψS : AvgStab …` side premises (the 2–3k "encoding plumbing") |
| `linprog_limit` `LinProg.lean:234` | §0.1 | HOLDS | "no rank or nondegeneracy hypothesis" |
| `Outer.master_xO` `Outer/MomBdd.lean:198` "no rank, moment or orientation hypothesis" | §0.1 | HOLDS | doc comment verbatim; but its conclusion is closeness plus `Good`, and it is used only by `Outer.lean` and `ClipMom/Netsor.lean`: no training or Adam instance |
| `Mu` `architecture_mu_limit` `Mu/Limit.lean:357`; identification open at :356 | §0.1, §2 | HOLDS | docstring "Identification with the printed operator recursion is open" |
| `Mu/Adam.lean:200` run bridge only for one hidden matrix, B=1 | §2 | HOLDS (path is `TP4bLimits/Mu/Adam.lean`) | `adam_run_matches` is about `AdamMlp.run` |
| `block_master_*` `Blocks/Block.lean:89` | §0.1 | WEAKER | :89 is inside `block_master`; the `_free/_stat/_pw` theorems are elsewhere |
| `used_once_init_rate` `Rates/UsedOnceRate.lean:305` | §0.1 | HOLDS | also wrapped by `Rates.lean:46` and applied `ResidualRate.lean:77` |
| Four Adam copies, "batch copy of Programs/Adam/Exist.lean" `AdamBatch/Exist.lean:1` | §0.1 | HOLDS | exact text |
| None of the four imports Proofs/`AdamNet` | §1.2 | HOLDS | grep of imports empty; but see MUST-FIX 6 (AdamNet imports their files) |
| none imports `Outer.master_xO`/`Mu` | §1.2 | HOLDS | only `Outer.Regular/Basic/Embed` definitions |
| ResidualLimit/PreNormLimit/NormLimit apply frozen master at :44/:51/:38 | §1.2 | HOLDS | each `have h := netsorGenM_master_frozen …` |
| AttentionLimit / AttentionHeads `linprog_limit` :45/:49 | §1.2 | HOLDS | verbatim |
| Transformer: `mom_limit/avg_limit/own_limit` :77,122,223-236 | §1.2 | HOLDS | `Net.mom_limit`, `Net.avg_limit`, `Net.own_limit`/`vown_limit` at those lines |
| BatchLimit :42 frozen master | §1.2 | HOLDS | `Programs.GenX.netsorGenM_master_frozen` |
| MuonBatch `FrozenLimit.lean:87` frozen master | §1.2 | WEAKER | it is `netsorGenM_master_frozen_lt` (:289) |
| Programs/Muon `Limit.lean:195` frozen master | §1.2 | FALSE | `netsorGenM_master … hND` (the nondegenerate master); the frozen one is `Muon/FrozenLimit.lean:94` |
| Blocks `Train.lean:239`, `MoeTrain.lean:507` block masters | §1.2 | HOLDS | `block_master_stat`, `block_master_pw` |
| `AdamBatch/Limit.lean:19-29` proof sketch | §1.2 | HOLDS | exact |
| "closeness induction redone" for four copies | §1.2, §0.1 | WEAKER | `FrozenClose.rows_close` already shared by all four; per-copy discharge repeats |
| `TrainedStack/CoreC.lean:1-5` re-proves TrainedDeep's core | §1.2 | HOLDS | "proofs are those of TrainedDeep/Core.lean … verbatim" |
| `BlockDepthTwo/GenXBridge.lean:1` | §1.2 | HOLDS | "does not invoke a training-program limit theorem" |
| `netsorGenM_master_I` `Programs/Rate/Master.lean:208` | §2.3 | HOLDS | |
| `Net` `AdamNet/Defs.lean:54`; RE constructors :72-80 | §2.1 | HOLDS | `row vpar cst sum scl lip bmul vmul` |
| `EpsZeroFrontier.lean:720 eps0_not_regularQ`, `:1283 second_trained_not_in_probability` | §6 | HOLDS | |
| "None of the cases is read by the engine" `formalization_map.md:93` | §0.4 | HOLDS | `Programs | 73603 | 0% … | research | 0 / 37` |
| engine reads `Calculus` 17/18; `StepConstants` 10/11; `RuleCheck` 69%; `TrainedRules` 30% | §0.4, §1.3 | HOLDS | map rows 150/156/99/120 |
| engine reads `SinkhornSensitivity` | §0.4, §1.3 | FALSE | map l.109: 0%, `named`, 0 / 1 read |
| engine reads DepthRay `depth_ray_sgd_exponents` | §1.3 | WEAKER | test-only tie; map: 0/23, 0% |
| engine reads TP4Class "5 certificate claims" | §1.3 | FALSE/UNSUPPORTED | `TP4ClassCert` 5 lines, 0/2 claims read |
| TrainedDeep/TrainedStack only prose in `assumptions.py:989-995` | §1.3 | WEAKER | :989-995 names TrainedDeep theorems; TrainedStack not there; map gives model credit |
| Map headlines "1% (2423 of 450765)", "6% (25561)" | §1.3 | HOLDS | map l.59-60 |
| Prototype Lean statement == executed sequence/sample space of `Reg.adam_out_limit` | §3 | HOLDS | same `run c (init c T Ws) t`, `netOut`, `M := K c.B d T + 1`, `Reg c`, `t ≤ T`, `b < c.B` |
| Hypotheses compared correctly | §3 | WEAKER | proto adds `0 ≤ β₁ < 1`; original claim has none ("No hypothesis on β₁"); disclosed |
| Limit value differs (IR moment vs `∫ v* act(h2*)`) | §3 | HOLDS (disclosed) | `momR (mStar (Ostar))` |
| Derived from `AdamNet.Net.mom_limit`, not bespoke proof | §3 | HOLDS | proof body = `toConst_transport … (AdamNet.Net.mom_limit (net_reg hc hβ₁) net_wf ht …)`; no `AdamBatch` closeness lemma used |
| Axioms only propext/Classical.choice/Quot.sound | §0.2, §3 | HOLDS | rechecked on scratch copy |
| AdamMlp proto: "checked clean, same axioms" | §3 | HOLDS | `out_limit`, `avg_limit` |
| AdamMlp proto: "349 lines … `adam_mlp_t_steps_limit`" | §3 | WRONG | 354 lines; theorems `out_limit`, `avg_limit` |
| "About 3.2k AdamBatch lines sit on the bespoke import closure" | §0.2, §3 | HOLDS as count | recount: 15 files, 3,200 |
| "Lines replaced ≈3.2k" / ratio 520 : 3,200 | §0.2, §3 | FALSE | see MUST-FIX 1 |
| "Wider count 11.5k outside AdamNet's closure, incl. ≈4.9k NonSmooth" | §3 | HOLDS | 11,471 (49 files); NonSmooth 4,935 |
| Prototype section line counts 85/32/175/235/25 | §3 | WEAKER | Net 82, discharge 27, Run+Init 174; Index+Res+Transport ~200; "generic" only for Transport |
| "AdamMlp bespoke closure 8.7k outside AdamNet" | §3 | HOLDS | 8,708 |

## Size and count check

| item | RESULT | measured | verdict |
|---|---|---|---|
| `Proofs/` lines, files | 587,724; 2,595 | 587,724 / 2,595 at master (588,598 / 2,597 with Proto) | MEASURED-OK |
| six census slices | sum "exactly" | 103,798+115,690+92,163+60,764+141,155+74,154 = 587,724; class sums 148,618 / 79,378 / 148,712 / 54,873 / 89,076 / 67,067 | MEASURED-OK (table 148.6/79.4/148.7/54.9/89.1/67.1k; shares 25/14/25/9/15/11) |
| largest contributors per class | as listed | each matches the per-slice class tables | MEASURED-OK |
| class splits | "±10–15%" | per-file assignments by agents | UNSUPPORTED precision (honestly labelled) |
| support dirs 72k (Generated 25.1k, Axioms 5.0k, AbsInt 18.1k, Soundness 13.3k, Rules 4.8k, Ops+OpsReal 1.7k, Core 4.2k) | | 25,053 / 4,968 / 18,055 / 13,271 / 4,807 / 1,708 / 4,155 = 72,017 | MEASURED-OK (outside `Proofs/`; say so) |
| AdamBatch / Programs/Adam / NormAdam / AttentionAdam | 7.5k / 6.1k / 5.5k (5.4k) / 4.9k | 7,468 / 6,055 / 5,450 / 4,893 | MEASURED-OK (fix 5.4k) |
| 4 copies total "about 22k with pivots" | 22k | 23,866 | WRONG (23.9k) |
| template per copy "2–3.9k" | | closure of each `Limit`: 3,200 / 2,984 / 2,899 / 3,661; shared-name template 2.6–2.8k (`census_programs`) | WEAKER (2.9–3.7k) |
| AdamNet | 6.7k; "≈2.7k Adam-specific (Align, Parity, Zero, Cont, Own)" | 6,741; Align+Parity+Zero+Cont+Own = 1,663; with ContClose+ContRows 2,424 | 6.7k OK; 2.7k WRONG (1.7k or 2.4k) |
| Outer + OuterAS/NG/Rate | ≈19k | 22,783 | WRONG |
| other dirs (Residual 3.0k, PreNorm 5.2k, Norm 3.0k, AttentionLimit 5.9k, Heads 5.0k, Transformer 4.2k, BatchLimit 6.3k, MuonBatch 4.9k, Muon 3.7k, Trained* 8.1/6.0/9.2/5.7, BlockDepthTwo 9.7k, DepthRay 13.9k, UniformInTime 7.7k, TP4bLimits NT/Clip/Dichotomy 25k) | | 3,009 / 5,223 / 2,977 / 5,876 / 5,000 / 4,233 / 6,349 / 4,883 / 3,707 / 8,139 / 5,984 / 9,196 / 5,694 / 9,710 / 13,903 / 7,672 / 25,444 | MEASURED-OK |
| Blocks instances 12.6k | | `census_rules` 12,571; Blocks 32,049 | MEASURED-OK |
| ≈36k abc/abcd duplication | | 16.4k + 19.8k = sum of two, not duplicate | UNSUPPORTED (see SHOULD-FIX 8) |
| (a) inflated, 6.2k subsumed | | 1,798+1,575+2,403+135+315 = 6,226 | MEASURED-OK |
| textual duplication 8.1%, 17.6%, NormAdam 51%, PreNorm/Residual 0.63 | | `measure_dup` lines 152, 216-218, 19 | MEASURED-OK (same file also gives 5.7%/7.1% of normalised lines; denominators differ) |
| bespoke AdamBatch closure in dir / wider | 3.2k / 11.5k | 3,200 / 11,471 | MEASURED-OK |
| AdamBatch dir "7.5k" vs smooth-template deletable | 3.3k | ≤1.9k after PW port; 0 today | WRONG (MUST-FIX 1) |
| stage-2 delete "≈3.3k+2.0k+2.7k+2.2k ≈ 10k" | 10k | ≤1.9+1.3+2.9+2.5 = ≤8.6k, none before X1 | WRONG/UNSUPPORTED |
| stage 1: 29k of Trained*; delete 4–8k; witnesses ≈7k stay | | Trained* sum 29,013 | 29k OK; 4–8k and 7k UNSUPPORTED CONJECTURE |
| "new ≈17–25k" (§2.4 table) | | item sums 15.7–23.3k (with B=4–8k) | CONJECTURE, roughly consistent |
| §5 stages 2–6 new 16–22k; deletable 45–55k | | arithmetic of the table: 16.1–22.1k; 44.3–54.3k | consistent; deletables UNSUPPORTED |
| net "−25k to −35k" (with stage 6) | | 44.3−22.1 … 54.3−16.1 = −22k … −38k | roughly arithmetic; stage 6 unmeasured |
| net "−5k to −15k" (without stage 6) | | table gives −13k … −17k | WRONG vs own table |
| §0.3 "−5k to −30k" from 22–33k vs 17–27k | | +5k … −16k | WRONG |
| "5–7k today vs 0.1–0.3k through the IR" | | proto 520 + ~1.3k shared defs; Transformer 4.2k | UNSUPPORTED CONJECTURE (partly unlabelled in §0.3) |
| G1 0.2–0.3k "MEASURED: space bridge 235" | | ~200, generic ≈66 | WRONG (generic part) |
| G2 1.5–2.5k, G3 ≈1k, G4 1–2k, X1 3k, X2 0.8k, X4 1.2k, C 3–4.5k, B ≈5k | | no measurement | CONJECTURE (labelled) |
| Stage 6 deletes 15–25k | | none | UNSUPPORTED CONJECTURE presented as part of a range |
| nondegeneracy ≈23k | | no source | UNSUPPORTED |
| `Outer` chain ≈19k, `AdamNet` closure | | AdamNet.Limit closure = 28.4k over 18+ directories | not stated in RESULT; say so |

## Engine-use sample (≥8 areas), against the map and `grep tensor_engine/` (outside `claims/`, `tp/`)

| area | RESULT | map | code reads | verdict |
|---|---|---|---|---|
| AdamBatch | research, 0 read | 5458 lines, 0%, research, 0/20 | no module outside `claims/` mentions `adam_batch` | HOLDS |
| AdamNet | research | 4796, 0%, research, 0/11 | none | HOLDS |
| NormAdam | research | 3918, 0%, research | only prose mention in `assumptions.py` | HOLDS |
| AttentionAdam | research | 3504, 0%, research | none | HOLDS |
| TransformerAdam | research | 3171, 0%, research | none | HOLDS |
| TrainedRules | 30%, 1/18 | 30%, 1/18, primitives+rules | `claims/trained_rules.py` only; map reader is rules | HOLDS |
| TrainedDeep / TrainedStack / TrainedAttention | 0 claims read, "research/cited" | 0/12, 0/26, 0/13 read, but model-statement credit 11/12, 10/26, 6/13 and `one-sided`/`conditional` demotion | `model_zoo/models.py:384` comment only | WEAKER (MUST-FIX 3) |
| RuleCheck | 69%, differential test | 69%, 0/8 claims read | | HOLDS |
| Rates | `min_width` chain engine-read | 0% verify, 55% one-sided, 4/11 read by `min_width` | `min_width.py:18` imports claims | HOLDS for reads, WEAKER for "engine verifies" |
| Calculus | 17 of 18 | 17/18 read, 0% verify, 61% undeclared | `calculus.py:44` | HOLDS (credit 0%) |
| Programs/Blocks/TP4Class/DepthRay | 0 read | 0/37, 0/44, 0/46, 0/23 | none | HOLDS (DepthRay claim is test-tied only) |
| SinkhornSensitivity | engine-read | 0/1, `named` | none | FALSE |

## Labelling gaps (QUOTED / PROVED / CONJECTURE)

- §0.2 "Lines replaced. About 3.2k": reads as measured replacement; it is a closure count (MUST-FIX 1).
- §0.3 "about 0.1–0.3k once the generic bridges exist": unlabelled conjecture.
- §0.3 "both adversaries recount …": labelled CONJECTURE, but the arithmetic derived from it is wrong.
- §2.1 X2 "PROVED in outline": not PROVED (SHOULD-FIX 5).
- §2.4 G1 "MEASURED … most of it generic": wrong.
- §3 "It can be dropped by weakening `StepReg` in AdamNet": unlabelled conjecture.
- §6.1 "about 23k lines": unlabelled, unsourced.
- §1.4 "That is exactly what an IR parameter absorbs": conjecture stated as fact.
- §0.1 "AdamNet's statement covers their smooth case (proved here)": only AdamBatch (weaker) is proved.
- Referee statement in header: "`referee.md` … saw this file and the code": fine. §8 is empty.

## Logic of the verdict

- **"Worth building as consolidation"**: the evidence is one proved prototype for one theorem on one copy, a possible-but-unmeasured shrink (−13k to −17k under the table's own numbers, +5k to −16k under §0.3's inputs, stage 6 unmeasured), and zero engine value outside an unsupported stage 1. Under `CLAUDE.md`, the supported statement is: "Stop-growth for new architecture × Adam theorems is plausible (proved once, 520 lines + shared defs); everything else is unmeasured; engine value ≈ none." That is not "worth building" without the user accepting TP-research value.
- **Staging order "engine value first"**: stage 1 is first, but its engine value is unsupported (MUST-FIX 3). Stage 2 cannot precede G2 and X1 (MUST-FIX 1, 5). A coherent order is G2/G4 → X1 → copies → stage 6; the cheapest first step is the Transformer-style path that already exists.
- **Obstruction list (§6)**: reasonable and consistent with code (eps0 frontier, relu atoms, Muon, growing softmax). Missing: (a) AdamNet's dependence on the very "copy" files (MUST-FIX 6); (b) the PW closure shared by the relu headline (MUST-FIX 1); (c) that the claim statements and downstream Lean (`NetLaw/AdamBatch*`, `MuonBatch/Witness`, `PivotsRel`) read the explicit limit objects, so G2 is a hard prerequisite for any deletion; (d) that the "target master" `Outer.master_xO` has no training instance and is not used by `AdamNet.mom_limit`, so stage 6's feasibility is untested.
- **Missed general theorems**: `FrozenClose.rows_close`, `Programs/Training/RowProg`, `NetLaw/Transport.map_matsLaw_sel` / `K4.matsLaw_map_blk` (MUST-FIX 7).
