# Prototype adammlp: batch-1 MLP Adam limit via `AdamNet.mom_limit` / `avg_limit`

File: `formal/TensorEngine/Proofs/Proto/AdamMlpViaNet.lean` (353 lines). `lake env lean` output: empty (no errors, no
warnings, no `sorry`); `#print axioms` of `out_limit`, `avg_limit`: propext, Classical.choice, Quot.sound.

## (1) Target and what was proved
Target: `adam_mlp_t_steps_limit_identity` (`Generated/AdamLimit.lean:94`, proof `Proofs/AdamLimit.lean:45`, from
`Programs/Adam/Limit.lean` `adam_out_limit`, `adam_net_avg_limit`). Proved (`ToConst` = `ToZero (Y - c)` on `matsLaw`):

    theorem out_limit (hr : AdamMlp.RegA c) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (hd : Lip c.dact)
        (h1 : 0 ≤ c.β₁) (h1' : c.β₁ < 1) {t} (ht : t ≤ T) :
      InProb.ToConst (M := (mlpNet c).nMat T)
        (fun _ Ws => netOut c.act (AdamMlp.run c (AdamMlp.init c T (resW c T Ws)) t).W  .U  .v  AdamMlp.x0)
        ((mlpNet c).momR ((mlpNet c).mStar T ((mlpNet c).Ostar T)) t 1)

    theorem avg_limit (same hyps) {D} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T) {f L}
        (hf : PseudoLipschitz f L 1) :
      InProb.ToConst (M := (mlpNet c).nMat T)
        (fun n Ws => (∑ i, f fun d => AdamMlp.netQ c T (resW c T Ws) (sel d).1 (sel d).2 i) / n)
        (∫ ξ, f (fun d => (mlpNet c).reR (uStar ..) (zStar ..) (sel d).2 (qRE c (sel d).1)) ∂(stdPi ((mlpNet c).K T)))

The executed quantities are the per-case ones verbatim (`AdamMlp.run`, `init`, `netOut`, `netQ`). Supporting:
`mlpNet c : AdamNet.Net (Fin 3) Unit Bool`, `wf`, `reg`, `toMlp_step`, `toMlp_run`, `init_eq`, `run_eq`.

## (2) Verbatim or not
NOT verbatim: same shape, weaker in three ways.
- Limit value: AdamNet's `momR (mStar T (Ostar T)) t 1` / `reR (uStar..)(zStar..)` (AdamNet's limit rows) instead of
  the per-case `Fstar`/`Gstar` integral. Identifying them needs uniqueness of the limit in probability plus the
  per-case consistent pair equal to AdamNet's `Ostar` (not done; both are "the" limit but defined by different
  recursions).
- Sample space: `matsLaw (nMat T) n` (3T+7 matrices) not `matsLaw (K T + 1) n` (3T+5). The executed quantity is the
  per-case one evaluated at `resW Ws'` (reindexing of the larger family). Transfer to the smaller family needs the
  marginal equality `matsLaw M' S ≤ matsLaw M (restrict⁻¹ S)` for arbitrary S (reverse of `matsLaw_restrict_le`, which
  gives `≥`), plus injectivity of `ι` (`Fintype.equivFin` is choice-based, so `ι` is not a prefix). Not done.
- Hypotheses, one by one: per-case `RegA` (act, ℓ' Lipschitz; 0<β₂<1; ε>0) + dact bounded + `Lip dact`: all used.
  Extra here: `0 ≤ β₁ < 1` (AdamNet.Reg requires it; per-case needs none on β₁). Missing here: the per-case
  Lipschitz-act' route has no kink hypothesis either, so none dropped. The per-case claim also states `KinkFree` only
  for the piecewise variant, not this one.

## (3) Line counts (instance file 353 lines incl. header)
- Net encoding: ~25 (`mlpNet`, `delta2`, `dlσ`)
- Hypothesis discharge (WF, Reg): ~30
- Run bridge: ~140 (row evaluation `row0`/`out_eq`/`delta2_eq`/`row2`, gradients `gradW/U/V`, `toMlp_step`, `toMlp_run`)
- Weight map + initial state (`ι`, `resW`, `init_eq`, `run_eq`): ~95
- Final theorems (`out_limit`, `qRE`, `netQ_eq`, `avg_limit`): ~55
Bespoke replaced, by transitive imports of `Programs/Adam/Limit.lean` (script over `import` lines): 140 files, 31121
lines; those NOT in the closure of `AdamNet/Limit.lean`: 37 files, 8708 lines (Programs/Adam 1325 [CloseBase,
CloseInd, Consistent, Exist, IdealPW, IdealProg, Limit, RowPW], NonSmooth 4935, General/X 1116, ActLower 767, other
565). Programs/Adam files needed in total: 17 files, 2984 lines (the rest shared with AdamNet's closure: Defs, Exec,
Congr, AdamMap, IdealPL, ...). The AdamNet side costs 6711 lines not in the Adam closure (AdamNet dir 3630 total),
paid once for all networks. Note: the headline is the pw-limit instance, so NonSmooth is counted; the instance route
reproves only the Lipschitz-act' case.

## (4) What blocked / what a calculus needs
- Nothing blocked the instance itself. The cost is the run bridge: the per-case run is a differently-defined
  executed network (`AdamMlp.step` with explicit `netGradU/W/V`), so equality with `Net.step` needed row-evaluation
  lemmas and a state map (`toMlp`) with a zero second U column. A calculus that derives the executed gradients from the
  graph would make `gradW/U/V`, `toMlp_step` free (~100 lines).
- Weight-source mismatch: AdamNet draws one fresh matrix per vector init and per slot; the per-case program has fewer
  matrices and its own layout. Generic fix: state limits over an arbitrary injective weight family, with a marginal
  lemma for outer measures (or measurability of executed quantities so the event is measurable).
- Limit identification: AdamNet's limit is defined by its own `Ostar`; per-case by `Fstar/Gstar`. A calculus should
  expose the limit as one definition (the consistent outer-function family) shared by both.
- `β₁ ∈ [0,1)` is a hypothesis of AdamNet.Reg only because its alignment lemmas use it (Lean `x/0 = 0` otherwise).
