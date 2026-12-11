# Prototype: AdamBatch output limit as an instance of `AdamNet.mom_limit`

File: `formal/TensorEngine/Proofs/Proto/AdamBatchViaNet.lean` (520 lines). Checked with
`cd formal && LEAN_NUM_THREADS=2 lake env lean TensorEngine/Proofs/Proto/AdamBatchViaNet.lean`: clean (no errors, no warnings,
no `sorry` / `axiom` / `native_decide`).

## (1) Target and what is proved

Target: `Programs.AdamBatch.Reg.adam_out_limit` (`Proofs/AdamBatch/Limit.lean:191`): for `hc : Reg c`, `t ≤ T`, `b < c.B`,
`ToConst (M := K c.B d T + 1) (fun _ Ws => netOut act (run c (init c T Ws) t).W .U .v (c.xs b)) (∫ ξ, vv* · act (h2*) ∂stdPi)`.

Proved (same executed sequence, same `M`, limit written in the IR's terms):

```lean
theorem adam_out_limit_via_net (hc : Reg c) (hβ₁ : 0 ≤ c.β₁ ∧ c.β₁ < 1) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B)
    (hmeas : ∀ n, Measurable fun Ws : Idx ((net c).nMat T) n → ℝ =>
      (net c).momW ((net c).exRun T Ws t).W ((net c).exRun T Ws t).w (.o ⟨b, hb⟩)) :
    InProb.ToConst (M := K c.B d T + 1) (fun _ Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W
        (run c (init c T Ws) t).U (run c (init c T Ws) t).v (c.xs b))
      ((net c).momR ((net c).mStar T ((net c).Ostar T)) t (.o ⟨b, hb⟩))
```

## (2) Comparison with the per-case theorem

* Conclusion: the same executed random variable and the same mode (`ToConst` over `matsLaw (K+1)`). The limit constant is
  `momR (mStar ..)` of the encoded IR, not the bespoke `∫ vv* act(h2*)`. By uniqueness of limits in probability the two
  constants are equal, but that equality is a consequence of both theorems; it is not derived here (identifying the two
  limit definitions is a further bridge, not attempted).
* Hypotheses, one by one: `Reg c` is used in full (act, dact Lipschitz, dact bounded, dl_b Lipschitz for b < B, β₂ ∈ (0,1),
  ε > 0). `actB` (act bounded) is not needed (AdamNet allows Lipschitz `lip`). Extra here: `0 ≤ β₁ < 1`
  (`AdamNet.Net.Reg`; bespoke `Reg c` has no β₁ condition). Extra here: `hmeas`, see (4). Bespoke `RegA` / `KinkFree` is not
  needed in this Lipschitz-act' form (AdamNet only has `bmul` with Lipschitz bounded g, i.e. the `Reg.adam_out_limit` case,
  not the piecewise `adam_pw_out_limit`). Only the output moment is derived, not `adam_net_avg_limit` (that would be
  `avg_limit` + the same bridge, `netQ` fields are `reW_h1/h2/dd/d1`, already proved).

## (3) Line counts (instance file, 520 lines)

* Net encoding (Tag, numbering, ins, mgrad, vgrad, `net`, `net_wf`): ~85 (lines 1-85).
* Hypothesis discharge (`pl_dl`, `net_reg`): ~32 (86-115).
* Run bridge (executed batch Adam step = IR step: `toIR`, field lemmas, 3 gradient equalities, `toIR_step`, `initB`,
  `run_toIR`, `netOut_run`): ~175 (116-291).
* Space bridge (the two executions live on different Gaussian arrays: `K+1` vs `nMat T`; injective re-indexing `ι`, `init_res`,
  `map_resI`, `toConst_transport`, `exists_ext`): ~235 (292-495).
* Final theorem: ~25.
  Total bridge (run + space) ~410; encoding + discharge ~115.

Bespoke proof replaced: transitive import closure of `AdamBatch/Limit.lean` (script over `import` lines, all of
`TensorEngine.*` under formal/): 151 modules, 33 819 lines. Modules not in the closure of `AdamNet/Limit.lean`: 11 471 lines
(of which `AdamBatch/*` 3 200, the rest `Programs/NonSmooth` piecewise machinery ~4 900 and extra `Programs/General`
etc.). Conversely the instance reuses `AdamNet` (3 630 lines in its own dir, 29 124 in its closure, shared with
Transformer etc.). The instance file additionally imports `AdamBatch.Limit` only for `Cfg`, `Reg`, `run`, `init`, `ToConst`
statement; the proof uses none of its theorems. So: ~11.5k bespoke lines (specific to this net) vs ~520 instance lines.

## (4) Blockers and what a calculus makes free

* Not built: `TensorEngine.Proofs.AdamNet.Meas` (needs `NetLaw.AttentionAdam`, absent from the cache). So measurability of the
  executed moment (`AdamNet.Net.measurable_exMom (net_reg hc hβ₁) T t a`, Meas.lean:221) is the hypothesis `hmeas`; the
  discharge is `fun n => AdamNet.Net.measurable_exMom (net_reg hc hβ₁) T t (.o ⟨b, hb⟩)` (not elaborated here).
  Measurability is used only to transport the bad set along the re-indexing.
* Missing in the library, written here: (a) the space bridge. Both executions read G-vars `(1/√n) W_k 1` of Gaussian matrices
  but index them differently (`aMat` vs `matIdx` / `freshIdx ∘ vslot`; array sizes `K+1` vs `card Mat + K_net + 1`).
  A calculus should state `ToConst` for any program array through an injective re-indexing (this file's
  `toConst_transport`), or fix a canonical array layout shared by the IR and executed models. (b) The run bridge is the
  per-net content (`reW_*` = executed forward/backward ops, gradient equalities, rates `η/√n`, `ε/(n√n)`, `ε/n`); a calculus
  generating the executed network from the IR (as the IR's `pass`) would make it free. (c) `card (Tag B) = 5B` needed an
  explicit equivalence; `Fintype` deriving gives no card.
* Not done: equality of the limit constants (IR `momR mStar` vs bespoke integral); the piecewise-act' (`adam_pw_out_limit`) and
  `avg` versions.

## Finisher

1. `hmeas` removed: discharged by `AdamNet.Net.measurable_exMom (net_reg hc hβ₁) T t (.o ⟨b, hb⟩)` (Meas.lean:221), with
   `import TensorEngine.Proofs.AdamNet.Meas`. File is now 520 lines; `lake env lean` clean. `#print axioms`
   (temporary copy in the scratchpad): `propext, Classical.choice, Quot.sound` only.
2. Final theorem (unchanged except `hmeas` gone):
   `adam_out_limit_via_net (hc : Reg c) (hβ₁ : 0 ≤ c.β₁ ∧ c.β₁ < 1) (ht : t ≤ T) (hb : b < c.B) :
   ToConst (M := K c.B d T + 1) (fun _ Ws => netOut act (run c (init c T Ws) t).W .U .v (c.xs b))
   ((net c).momR ((net c).mStar T ((net c).Ostar T)) t (.o ⟨b, hb⟩))`.
   Hypotheses vs `Reg.adam_out_limit`: `Reg c`, `t ≤ T`, `b < B` identical; one extra, `0 ≤ β₁ < 1`.
3. `0 ≤ β₁ < 1` cannot be dropped here: `AdamNet.Net.Reg` carries it and uses it only through `stepReg_acfg`
   (Zero.lean:66, the static/zero-gradient stage `run_static`, via `AdamMlp.StepReg`). The bespoke Adam bounds (`adS_bound`,
   `adS_lip`) do not need it (bias correction `1/(1-β₁^t)` is just a constant). Removing it means weakening `StepReg`
   users in AdamNet/Zero (or proving static rows without it): not an edit to this file.
4. Limit-value identification (bespoke `∫ vv* act(h2*)` = `momR (mStar (Ostar))`): NOT done. Findings:
   - No uniqueness lemma for consistent outer pairs exists in AdamNet/, AdamBatch/ or Programs/Adam/ (only `*_congr` /
     `star_fam` agreement of two families on a common prefix, within ONE program).
   - The two sides live on different programs: Gaussian dimension `K c.B d T` (bespoke) vs `net.K T = (d+1)+(T+1)*5B`
     (IR), different array layouts, different outer-function domains (`Fin (t*B)` vs `Fin (t*oP k)` via `pad`), and different
     limit-row indexing (`aA` columns vs `freshIdx`/`slot`).
   - Direct proof needs (a) a transport lemma for `GenX.thetaStarG` / `zG` / `idealZ` along an injective G-var/matrix
     re-indexing (covariance recursion equal; ξ pushed forward by a coordinate projection), est. 800-1500 lines in
     Programs/General; (b) uniqueness of consistent pairs by induction over `evIdx` (mirrors `star_fam`), est. 300 lines;
     (c) per-net matching of `Form`/`Fform`/`Gform` with `oQ`/`Form` of the IR (the limit-side analogue of the run
     bridge's `reW_*`/`gradW_eq`), est. 300-500 lines. Total ~1.5-2.5k lines, above the 75 min budget; (a) is the
     generic piece a calculus would provide.
