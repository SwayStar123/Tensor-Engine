# Theorem 3 on D_R with local jets (stage CM-B)

Repo Tensor Engine, Lean area `formal/TensorEngine/Proofs/DyckTracking/`. Read `CLAUDE.md` (binding) and the refereed
maths on branch `origin/pro-answers`: `results/pro_answers/P484_smooth_feedback_dyck_tracking.md` (§0.1 corrected
hypotheses, §0.3 Theorem 3, §8 transition parameter stability: the enlarged rectangle, §12 tolerances chosen
backwards) and `results/pro_answers/P484-referee-opus.md` ("Surviving statements").

## Today (master, after CM-A, 56029630e9)
`dyck_feedback_rate` (`Theorem.lean`) assumes `Admissible U K`; its `Reusable` fields `gate_jet : ∀ k < K, PolyJet
(gate U k)` and `moment_jet` ask for GLOBAL polynomial jets in (u, θ) (all θ), and the test `F` needs
`PolyJetBy A q e` for every n in D_R. Scalar maps are already local (`MapsCont`, CM-A: continuity at each point of the
compact centre closure, plus `LocBdd`).

## Goal
Weaken the gate / moment (and, if the same argument covers it, test) jet hypotheses of `dyck_feedback_rate` to P484's
local form: C^{L+1} in θ with polynomial bounds in u that hold uniformly for θ in a neighbourhood of the compact
centre closure C_j = closure {θ*_{<j}(n) : n ∈ D_R} (one neighbourhood per instruction, independent of n; the
"enlarged rectangle" of P484 §8.1). Same conclusion: fixed ε, every order s, B uniform over D_R.

Route (P484): on D_R the centres are compact (`region_size` bounds θ*), so some r₀ > 0 makes the closed r₀-thickening
of C_j lie in the jet neighbourhood; the schedule's tolerances are already chosen below r₀ (`fb_rate_cont` forces the
final tolerance below r₀), so on the good event θ̂ stays in the thickening and every use of a jet bound is at a point
of it; the bad event is already counted. Implement this as a localisation of the existing jet predicate, not a
parallel copy of the chain: e.g. a `PolyJetOn S` (jets/bounds for θ ∈ S) with `PolyJet → PolyJetOn univ`, and thread
`S` = the thickening through the places that read `gate_jet`/`moment_jet` along the `fb_bad` / `fb_rate_cont` path.
Prefer generalising in place and deleting what the general form replaces (no duplication; CLAUDE.md "calculus first").
The polynomial-rate theorems (`dyck_rate_uniform`, `dyck_rate_subpoly`, `fb_rate_core`) may keep global jets if
localising them would need growing neighbourhoods; say so in their docs.

If a step of P484 needed for this does not transfer to the Lean objects (e.g. a jet bound used at a point that is not
near the centres, such as inside a Gaussian integral over u with θ̂ fixed), stop and report exactly which lemma and
why, rather than strengthening a hypothesis silently.

## Witness
Give one concrete usage whose gate is NOT globally `PolyJet` but satisfies the local hypothesis (e.g. a gate with a
factor like exp(θ²) or 1/θ away from a region that contains the centres), proving the new hypotheses and
`¬ (∀ k < K, PolyJet (gate U k))`, with a claim. Reuse existing witness machinery (`FeedbackWitness`, `SqrtWitness`).

## Claims, docs, gate
Update the claims in `tensor_engine/claims/dyck_tracking.py` (statement text must say exactly what Lean proves),
regenerate (`python -m tensor_engine.claims --write`), new files in `tools/release_files.txt`, `docs/formalization.md`
and the Theorem 3 line in `docs/todo.md`, a short `docs/done.md` entry (append at end).
