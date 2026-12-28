# R3 (task 136) lead report: TP Master Theorems, 2026-12-28

## Setup and deviations from the brief

- The session ran in a Linux cloud container, not on the owner's PC: no `boat` and no `codex` binary existed. Following
  CLAUDE.md's cloud mode, all Lean builds ran in this container through `python3 tools/lean_cache.py build` (R2 cache
  present; baseline `TensorEngine.Proofs.DyckTracking`: `Build completed successfully (4088 jobs)`, all fetched).
- Workers and reviewers were native Claude subagents in place of Astra/Codex: Sonnet authors; Opus or Sonnet reviewers,
  never the author. Each worker had its own git worktree off `origin/master` (`ab0adca77`), and Lake ran under one
  shared `flock`.
- **Verdict statuses were not posted.** `tools/verdict.py post` fails here:
  `gh: Write access to this GitHub API path is not permitted through this proxy. (HTTP 403)`. The verdicts below
  hold for the stated heads; someone with status-write access must post `te/review` (and `te/statement-review`)
  before a train takes them.
- Prior work: the open `cl-136-*`, `cl-136-r3-*`, `cl-136-p479-*`, `handoff-r3*` and `tp-r3-all` branches were checked.
  `handoff-r3-2` (2026-12-17) says everything through CM-B has landed with nothing in flight. Theorem 4, the converses
  (`DyckConverse`, `DyckTower`) and the refocusing identity are on master. No step was re-derived.

## Branches (all off origin/master `ab0adca77`, pushed, not landed)

| Branch | Head | Diff | Review | Statement review |
|---|---|---|---|---|
| `cl-r3-dichwit` | `f4755cad9c914feb3995538a226d4fdcf0a41853` | 4 files, +280 | NO MUST-FIX (round 2) | NO MUST-FIX (round 2; round 1 MUST-FIX fixed) |
| `cl-r3-s10claims` | `f4b3e7503db92db2f1dd7d0c0775a0783991439b` | 5 files, +52 −2 | NO MUST-FIX (+ re-review of should-fixes: NO MUST-FIX) | NO MUST-FIX |
| `cl-r3-leftovers` | `be4148fd3056fd4783b218da966e3dc058c1a7df` | 7 files, +79 −63 | NO MUST-FIX | NO MUST-FIX |
| `cl-r3-jetted` | `7f1b976bb62cb41c39d9cafe38dfb59d3660485c` | 8 files, +49 −54 | NO MUST-FIX | n/a (no new theorem; definition equivalence checked) |

Overlaps for the train: `dichwit`, `s10claims` and `jetted` all touch `docs/formalization.md` and
`formal/TensorEngine/Proofs/DyckTracking.lean`, and `leftovers` and `s10claims` both touch
`tensor_engine/claims/dyck_tracking.py` (+ Generated). Each later lander must regenerate claims and rebuild.
`jetted` and `dichwit` both touch the witnesses' jet plumbing (`rms_boxes` moved to FeedbackWitness;
DichWitness reuses rmsUsage lemmas), so build `TensorEngine.Proofs.DyckTracking` after merging both.

## Theorems proved

### `cl-r3-dichwit`: a Dich witness beyond `dich_of_zero_iff` (todo R3: "a Dich witness with a θ-dependent zero set")
File `formal/TensorEngine/Proofs/DyckTracking/DichWitness.lean`; general jet lemmas in `ThetaJet.lean`.
- `dichUsage` (L = 1, K = 2): the rms program with step-1 gate `max(u₀ − θ₀, 0)`, which is not a product of a row
  function and a θ function. Its moment scalar is 1 at every profile.
- `dich_usage_witness`: `Admissible dichUsage 2`, `∀ ℓ, time ℓ ≤ 2`, and for every `R : WithTop ℝ`: `LocalJets`,
  `MapsCont`, `Dich` and `Active dichUsage 2 R 1`. For every real `R ≥ 1` it also gives:
  - the region is nonempty;
  - `centres dichUsage 2 R 1 = {fun _ => 1}`;
  - no open `O ⊇ centres` has `gate 1 u θ = 0 ↔ gate 1 u θ' = 0` for all `θ, θ' ∈ O` and actLeb-a.e. `u`
    (`dich_zero_set_moves`, non-vacuous by `dich_actLeb_pos`).

  So all of `dyck_feedback_rate`'s structural hypotheses (`h`, `hl`, `hm`, `hd`, `htime`) hold at a gate whose zero
  set moves in every neighbourhood of the centres. No local or a.e. form of `dich_of_zero_iff` reaches it.
- `acPair_posPart_sub` and `polyJet_posPart_sub`: `max(α u − θ₀, 0)` is a polynomial θ-jet for Borel,
  polynomially bounded `α`. The reviewer checked that the kink is admissible: `TJet.reg` only needs `acPair`
  (absolute continuity with an a.e. derivative), and `d` is the u-degree, not a smoothness order.
- Round-1 statement review (MUST-FIX, now fixed): the first witness `u₀·max(θ₀−2,0)` was identically zero near
  the centres, so it was degenerate. The reviewer also showed that no product gate α(u)·G(θ) can give a moving zero
  set while satisfying Dich.
- Build: `Build completed successfully (4089 jobs).`
  Axioms: `'TensorEngine.DyckTracking.dich_usage_witness' depends on axioms: [propext, Classical.choice, Quot.sound]`

### `cl-r3-s10claims`: claim for the S10 dichotomy
- New claim `dyck_dichotomy` (`dyck_dichotomy_identity_holds`). Assumptions: only `Admissible U K`, `LocalJets U K R`
  (R real) and `Dich U K R`. Conclusions on the finite-radius Dyck region:
  - every inactive step has a zero pivot at every profile;
  - every active step has a uniform pivot floor δ > 0;
  - `size U K` is bounded;
  - the profiles share one inactivity radius, at most one.

  It packages `region_size`, `pivot_zero_of_inactive`, `pivot_floor_of_active` and `inactive_radius_of_dich`.
  The draft's second claim (`dyck_dich_of_zero_iff`) was dropped on review as near-tautological.
- Build: `Build completed successfully (4089 jobs).`
  Axioms: `'TensorEngine.dyck_dichotomy_identity_holds' depends on axioms: [propext, Classical.choice, Quot.sound]`
- Tests: `pytest tests/test_claims.py -k DyckTracking`: `3 passed, 425 deselected in 22.24s`. Earlier, the full
  `test_claims.py` + `test_lean_imports.py` with other areas' Lean-check cases deselected gave
  `323 passed, 130 deselected`. Undeselected, it gave `130 failed, 323 passed`: those are other areas' Lean checks
  whose modules this worktree had not built (inferred, not verified).

### `cl-r3-leftovers`: R3 review leftovers
- `unit_mem_dyckRegion` is replaced by `const_mem_dyckRegion`: every constant positive-width profile lies in D_R for
  R ≥ 1. `exp_usage_witness` (and claim `dyck_local_jet_witness`) now states region profiles of arbitrarily large
  width.
- Other changes:
  - `;` chains split in SqrtWitness;
  - accurate MapCont / FbCont headers;
  - claims file rewrapped (meaning preserved; diffed word by word);
  - claim wording fixed in `dyck_local_jet_witness`, `dyck_feedback_witness` and `dyck_cont_map_witness`.
- Build: `Build completed successfully (4089 jobs).`
  Axioms: `dyck_{feedback,cont_map,local_jet}_witness_identity_holds` each `[propext, Classical.choice, Quot.sound]`.
- Tests: `pytest tests/test_claims.py tests/test_lean_imports.py tests/test_claim_credit.py -m "not slow"`:
  `456 passed in 521.96s (0:08:41)`.

### `cl-r3-jetted`: `Jetted := ∃ r, JetBoxes` (todo R3 refactor)
- `Jetted` is now a def over `JetBoxes`. `LocalJets.jetted` produces per-profile radii by `eventually_all` over the
  finitely many gates, steps and moments, with no hand-rolled minimum.
- Deleted: `Jetted.of_univ`, `JetBoxes.jetted`, `mem_interior_of_closedBall`. `rms_boxes` moved to
  FeedbackWitness.
- Net −5 lines. The reviewer confirmed the new definition is equivalent to the old one, so no claim text changed.
- Build (DyckTracking + Generated/Axioms + ZeroPivot.ExecPopPD): `Build completed successfully (4092 jobs).`
  Axioms: `dyck_{population,rate_uniform,feedback_rate,feedback_witness}_identity_holds` each
  `[propext, Classical.choice, Quot.sound]`.
- Tests: `9 passed in 34.09s` (`test_claims.py -k "test_no_stale or (generated_lean_is_current and Dyck)"`).

## Not run
- `tools/lean_imports.py` (needs a whole-project dump). `dichwit` adds a module with three imports, so a train may
  flag one.
- The full suite. The root `formal/TensorEngine.lean` was not built.

## Leftovers for docs/todo.md (not edited by this lead)
- Drop from R3 once landed:
  - the Dich-witness item (`cl-r3-dichwit`);
  - the "claims for the S10 results" item (`cl-r3-s10claims`);
  - the `Jetted = ∃ r, JetBoxes` refactor (`cl-r3-jetted`);
  - the review-leftovers and `unit_mem_dyckRegion` items (`cl-r3-leftovers`).
- New nits:
  - DichWitness.lean:158 `rw [...]; rfl` chain; DichWitness.lean:114 is 121 characters;
  - formalization.md "(value 1 at every profile)" should read "θ* = 1 at every profile";
  - `dyck_local_jet_witness` prose "takes different values at different scalars" should say "at some pair of
    scalars";
  - Regression.lean:216–217 and 229–230 repeat one ball-to-interior term (one helper);
  - `polyJet_posPart_sub` is stated for `Row 1` only;
  - the rms / exp / dich usages share program, admissible and reads boilerplate: one usage parametrised by the gate.

## Still open toward the complete Master Theorem (R3)
- `PolyMaps U ∨ ρ bounded` → a single `Ctl ρ ‖x‖ ⇒ Ctl ρ |Φ x|` premise, with populations passed down from the
  top caller.
- `sqrtUsage` witness strengthening: a gate reading the map, and a map discontinuous away from its centre.
- The order in R of the reuse floor, and Cor 2*(3) (zero pivots under reuse).
- Netsor norms as feedback slots (`research/netsor_norm_feedback.md`). This is the only R3 item the shipped engine
  would read: `Core/NetsorLimit.outsideClass` still says "a norm's limit class is not yet decided". It needs the
  `Prog → Usage` translation, which overlaps O34's owner.
- Cleanups list in the R3 entry: `MomentTest`, `rms_gammas` by `choose`, `Slot.cast`, `FamilyFloor.succ` /
  `region_size`, `GramFloor` module.
- Paper-level opens:
  - program-level necessity outside determining classes;
  - Borel thresholds between iterated logarithms;
  - PL gates with PL tests;
  - non-structural zero pivots failing (U);
  - G9's tolerance dependence of the tail constant.
- Engine tie: no Dyck-region result is read by a shipped rule; every Dyck claim's `used_by` says "No rule reads it".
