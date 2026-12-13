# Review: cl-136-p479-conv and cl-136-p479-tower (read-only, against origin/master)

Method: `git diff origin/master...`, `git show`, `git grep` on origin/master. Nothing built or run. Both branches are 8 commits
behind master. Tests, Lean build and the claims generator were not run (no soundness check beyond reading).

Checked clean on both: no `sorry` / `admit` / `axiom` / `native_decide` / `implemented_by` / `unsafe` / `set_option` (the only
grep hits are the generated Axioms header text); no line over 120 characters; no `;`-chained tactic lines; neither touches
`docs/formalization_map.md` or `tests/golden/execution.txt`.

## cl-136-p479-conv (8 Lean files, ~900 lines)

### Must-fix
1. `tools/release_files.txt` not updated. None of the 11 new files is listed
   (`Axioms/DyckConverse.lean`, `Generated/DyckConverse.lean`, `Proofs/DyckConverse.lean`, `Proofs/DyckConverse/{Converse,Cut,Floors,Signed,Stein,Variance,Walk,Wick}.lean`).
   `tests/test_release_tree.py::test_every_file_of_head_is_listed_or_excluded` fails. Master's DyckRegion commit
   (c22993d2ec) added its 9 lines.
2. Merge conflict with current master in `tensor_engine/claims/__init__.py` (rebase needed). The import is also inserted
   mid-list (`from . import dyck_converse` before `vardim_stretched`, `from .dyck_converse import *     # noqa` with
   odd spacing) and `dyck_converse` in `AREAS` is placed before `vardim_zdot`. Append at the end as the neighbours do.

### Should-fix
1. `Signed.lean:16-44` (`signed_moments`, `fourth_signed`) repeats the proof of master's `PosPoly.fourth`
   (`BorelFeedback/VarDim/GaussianFourth.lean:78`) with an added `c*g` term. `fourth` is the `c = 0` case. Replace `fourth`
   by the signed form (update callers) instead of keeping two proofs.
2. `Walk.lean:25` `abbrev law` duplicates `private abbrev law` in master `WickWalk.lean:20`. Export one. `Walk.lean:35`
   `Dyck.crop` re-wraps the `Fin.castLE (le_outerWidth ..)` that `WickWalk` inlines, and `VardimReal.crop` exists too
   (`VardimReal/Coupling.lean:19`, different type).
3. `Walk.lean:76-81` `monomial_pos` re-proves the positivity of the `√(n_in/n_out)` factors, which master's `WickWalk`
   has as `factor_pos` (private). Master `DyckRegion/PathSum.lean` already has `Usage.edgeRatio` and
   `Refocusing.monomial_eq`; state positivity once on `edgeRatio` there.
4. Generic `PosPoly` lemmas are scattered in the `PosPoly` namespace with very generic names (`cross`, `cut`, `miss`,
   `diff`, `lp`, `power`, `deriv`, `diagonal`). `power` overlaps master `PosPoly.sq` (`d+d` vs `d*2`). They belong next to
   `PositivePolynomial.lean`, with more specific names, so they do not collide later.
5. No tie to the shipped engine. The formalization_map reason is "no rule consumes them", and the claims say "No rule reads
   it". CLAUDE.md ("Formal work verifies the engine"; Current focus) wants each proof to say what engine computation it
   verifies. State the link (e.g. which `Derivation`/refocusing rule or assumption the obstruction bounds) or flag it as
   outside the focus.
6. Claim `bounds` are inconsistent: `vardim_stein_inner_variance` is `Bounds.LOWER`; the three converses omit `bounds`
   (no engine credit). Say why in the claim text. `EXTRA_THEOREMS = ()` is a no-op line (nit).
7. No non-vacuity witness for the hypotheses of `vardim_stein_inner_converse` (`hr`: root matrix unused in the interior,
   with `u ∈ chain`). The docs/formalization.md statement-quality bar asks for one.

### Nit
- `Variance.lean:2` imports `DepthRay.Flip` (a heavy chain) for one Cauchy–Schwarz (`DepthRay.integral_mul_le_sqrt`).
  `AbsInt/Moments.lean:135` has another `integral_mul_le_sqrt`, so there are already two.
- `docs/formalization.md` insertion splits the "Obstructions" sentence from "`vardim_counterexample_6a..`".
- `TensorEngine.lean` import of `Axioms.DyckConverse` is mid-list (not appended).
- Split is sensible (8 files, 60 to 160 lines, linear chain).

## cl-136-p479-tower (30 Lean modules, ~3,500 lines)

### Must-fix
1. `tools/release_files.txt` not updated: 33 new files unlisted (`Axioms/DyckTower.lean`, `Generated/DyckTower.lean`,
   `Proofs/DyckTower/*.lean` x 29...). Same test failure as above.
2. Merges with master conflict in `docs/formalization.md`, `formal/TensorEngine.lean` and
   `tensor_engine/claims/__init__.py` (rebase needed). `formal/TensorEngine.lean` is now an append conflict with the
   DyckRegion/WidthRegion/ZeroPivot lines.
3. Dead code: `Path.lean:86` `cap_chernoff` is used by nothing in Lean. It is kept alive only by
   `EXTRA_THEOREMS = ("...Tower.cap_chernoff",)` in `dyck_tower.py:12` and a `#print axioms` in
   `Axioms/DyckTower.lean:15`. CLAUDE.md "no dead code": delete it (with the EXTRA_THEOREMS line and the axiom print),
   or use it in `miss`/`rare`, so the `K` in `cap`/`rare` has a proved meaning.
4. `Chain.lean:103-126` `rootGain` re-proves, by induction on `Derivation`, that the gain equals the refocusing monomial.
   Master `DyckRegion/PathSum.lean` already has `Derivation.weight`, `weight_node` and `Refocusing.monomial_eq` with the
   same recursion. `Chain.lean:27` `ratioN m n := √(m/n)` is `Usage.edgeRatio` in other clothes. Reduce `rootGain` to
   `weight` (the point of the "calculus first" rule), or the same product law is proved twice.

### Should-fix
1. `Counts.lean` (`hits`, `markov`, `chernoff`, ~110 lines) vs master `RankFree/SpikeTails.lean:13,51`
   (`iid_hitFraction_small/large`, hit-fraction tails for iid) and `GateLevel/SignTail.lean` (binomial tail). `markov` is the
   iid case of `iid_hitFraction_large`; only the projected-Gaussian `ProdIneq` side and the exponential bound are new.
   Build on the existing lemma for the iid branch.
2. `Gates.lean:12-60` (`half`, `tailShift`, `absTail`) vs `SpikeTails.lean:170-185` (`gaussianReal_map_neg_std`,
   `gaussianAbsTail_up`, same symmetry, factor 2) and `Programs/Stability/Tail.lean:50` `gaussian_tail`. `absTail` is the
   factor-2-free refinement, but `half` repeats the neg symmetry. Share one symmetry lemma.
3. `Padding.lean:17-24` (`crop`, `pad`) vs `VardimReal/Coupling.lean:19,117` (`crop`, `pad`, `restrict`). Different
   carrier types (`Row` vs `Vec`/`WIdx`). Justify or unify. `Innovation.lean:23` `perp` vs `Gaussian/Defs.perp`,
   `AttnBall/Query/Perp.perp`, `Soundness/GaussLayer2.perp` (all differ in type).
4. Fragmentation: 29 modules forming a near-linear import chain (Counts -> Gates -> Path -> Chain -> Padding -> Route ->
   Population -> ...). Avg 115 lines is in line with master (WidthRegion 164, ZeroPivot 132). Small single-purpose
   modules could be merged without hurting the 1,200 s unit bound: `Moments`+`Regression`+`Population` (~300 lines, one
   population-recursion concept), `Margin`+`Converse` (~180), `Claims`+`Theorem`. No root file `Proofs/DyckTower.lean`
   (`Axioms/DyckTower.lean` imports `...DyckTower.Claims` directly), unlike DyckRegion/DyckConverse.
5. Same engine-tie gap as conv (reason "not a shipped rule"). CLAUDE.md wants the proof to say what engine computation or
   assumption it verifies.
6. No non-vacuity witness that a `Witness U k r` (structure of 6 fields incl. `simple`, `fresh`, `clean`) exists for any
   usage. The five claims are all `∀ W : Witness ..`, so vacuity would not be seen.

### Nit
- `Generated/Readings.lean` change (+1 line `("vardim_borel_pivot_floor", 0)` in `upperClaims`): generator output
  from `tensor_engine/claims/attainment.py` (`readings_lean`). `vardim_borel_pivot_floor` is the only tower claim with
  `Bounds.UPPER`; the others are `LOWER` and not listed. The change is expected, not a hand edit. It should still be
  regenerated after the rebase.
- `Path.lean:74-77` `cap`, `tailP` have no doc; `Sampling.lean`/`Route.lean` have none either.
- Tower and conv define separately named `crop`, `law`, `moment`, `energy` in `VarDim.Tower`/`VarDim.Dyck`. No clash today
  (different namespaces, no claim file opens both), but both would break any file opening both.

## Between the two branches
- No shared lemma was duplicated verbatim. Overlaps: both re-derive "chain execution" from scratch in different ways (conv
  reuses `walk`/`chainProgram`; tower builds `Forest.run` + `Witness.program`). Both rest on Gaussian variance lower bounds
  (conv `PosPoly.cross`/`two_crossings`, tower `Hermite.shifted_variance`) of different polynomial classes, so there is no
  shared lemma, but the two Gaussian-variance toolkits could be one `Gaussian polynomial variance` module.
- Both edit the same four shared files (`claims/__init__.py`, `tools/formalization_map.py`, `formal/TensorEngine.lean`,
  `docs/formalization.md`). Merge order matters: conv conflicts with master in `claims/__init__.py`; tower in three files.
  Merging conv first, then tower, adds a further conflict in `claims/__init__.py` and `formalization_map.py` (trivial).
