# Fixes for cl-136-r3-localjets (one statement review + one code review)

Worktree /home/user/wt-thm3, branch cl-136-r3-localjets. Area formal/TensorEngine/Proofs/DyckTracking/; claims in
tensor_engine/claims/dyck_tracking.py (regenerate with `python -m tensor_engine.claims --write`).

## MUST
1. Claim `dyck_feedback_witness` (dyck_tracking.py ~396/403, FeedbackWitness.lean ~275): its text says the hypotheses
   of `dyck_population` and `dyck_rate_uniform` are non-vacuous, but those now need `Jetted` / `JetBoxes`. Add
   `Jetted rmsUsage 2 (fun n => n) ∧ JetBoxes rmsUsage 2 (fun n => n) (fun _ => 1)` to the statement and identity
   (from `rms_jetted` / `JetBoxes.of_univ`).
2. Local-jet witness is degenerate (LocalWitness.lean; claim `dyck_local_jet_witness`): the scalar is a constant map on
   `Row 0`, so θ̂ = θ* = 1 at every width and the gate is only evaluated at θ = 1. Replace with a witness whose scalar
   fluctuates: rmsUsage's moment scalar E u₀² with gate u₀·exp(θ) (in place of u₀·rmsScale(θ)); `polyJet_mul` with
   T = Iio(bound + 1) covers the local jet; keep `¬ PolyJet univ` for that gate. If you can, also prove that D_R is
   nonempty for some R for this witness (every hypothesis is vacuous on an empty region); if that is not cheap, say
   so and leave a todo line.
3. "C^(L+1)" misdescribes `PolyJet`/`TJet` (dyck_tracking.py ~284-287, docs/formalization.md ~1245, docs/done.md
   ~2946, docs/todo.md ~239): say what Lean asks, e.g. "regular mixed-derivative jets in θ (each coordinate
   differentiated at most once, absolutely continuous slices) with polynomial envelopes on every closed ball of radius
   ≤ 1 in a neighbourhood of the centres of steps k..K". Also fix "the gate's later steps" → "steps k..K".
4. Claim `vardim_dyck_moment_free_rate` (~318): `MomentFreeRegular` is only "measurable and polynomially bounded at
   θ = 0"; say exactly that. Claim `dyck_reuse_region` (~167): name the polynomial boundedness `FreeReusable` adds.
5. No `;`-chained lines (LocalWitness.lean:96-97 and any you add).

## SHOULD (do these unless one turns into a large refactor; then put it in todo and say so)
6. `Jetted` and `JetBoxes` (Regression.lean:44-57) are parallel structures with parallel `comap`/`of_univ`:
   define `Jetted` as `∃ r, JetBoxes …` (finitely many gates/moments/steps; min radius) or use `JetBoxes` throughout;
   delete the duplicates (`Jetted.comap`, an `of_univ`, `mem_interior_of_closedBall` if unused after).
7. `FreeReusable` (Regression:279-305): `Reusable U K` plus `∀ k<K, PolyBounded (gate₀ U k)`, `gate_osc₀` proved
   directly, no dummy profile.
8. `FrozenPoly` vs the raw `hg : ∀ j < K, PolyBounded (freeze …)`: one spelling everywhere.
9. Redundant fields: `FbSetup.jet` (Failure.lean:28) → a lemma from `fitted.jets.boxes`/`setup.site`; drop
   `Jets.rad` (FitCube:141) for `boxes.pos`.
10. Factor the shared ball setup of `PolyJet.bound`/`PolyJet.continuousAt` (ThetaJet:318-337) into one lemma; add
    `polyJet_const` and use it at FeedbackWitness:195-197 and in the witness.
11. `pivot_zero_of_inactive` (Dichotomy:32) takes `LocalJets` but uses only `frozenPoly`: take that.
    `DeadNull.of_inactive` (NullSet:54): one radius.
12. Docs: FbWitness.lean:95-96 stale `moment_jet`; ThetaJet.lean:290 "sets" → "set"; claim `dyck_population` text
    (~99-102) also states the moment-input interior condition; a one-line docstring on `LocalJets.gates` saying why
    steps k..K appear; `dyck_rate_uniform`'s "constants depend on" clause notes the inactivity radius is also the jet
    radius; tools/release_files.txt: sort `LocalWitness.lean` after `LocalGood.lean`.
13. Wrap new lines over 120 chars (Lean, claims, docs) listed by the review: Centres:116, ChkTheorem:273,
    Dichotomy:32,59, Failure:124, Feature:107, FeedbackWitness:195,203, FitAssemble:35,139,175,203, LocalWitness:28,110,
    Population:105,142, Regression:157,215, Skip:95, Theorem:84, Uniform:28,31,85,100; dyck_tracking.py lines you touch;
    done.md/formalization.md/todo.md new lines.
14. docs/todo.md Theorem 3 line: keep a short item for anything from 2 or 6-8 you could not do.
