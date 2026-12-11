# Design brief (limit-calculus research)

Repo /home/user/Tensor-Engine (branch cl-limit-calculus = master c2b094b). Read CLAUDE.md (binding rules: "Formal work
verifies the engine", "Verified core, single source", "Proofs replace tests", "Fully general, no special cases").
Read-only: edit nothing except your output file. Do NOT run `lake`/`lean` (another job builds). Work independently:
do not read other `design_*.md` files in this directory.

**Problem.** `formal/TensorEngine/Proofs/` is ~588k lines; much of it is a cross product architecture × optimizer ×
limit kind, each proved from scratch. Examples: TrainedAttention, TrainedStack, TrainedDeep, AttentionLimit,
AttentionHeads, Transformer, BlockDepthTwo, PreNormLimit, NormLimit, ResidualLimit, Attn*; AdamBatch, AdamNet, AdamSde,
AdamRelu, AdamPositions, AttentionAdam, NormAdam, MuonBatch, Programs/Adam, Programs/Muon, Programs/ClipMom; per-case
rates Vardim*, Rates*, Programs/OuterRate. The owner wants a calculus, proved once, under which a new architecture or
optimizer is an instance (a program written down) rather than a new proof.

**Scope.** Only the per-(architecture × optimizer × limit) Lean proofs, finite-width rates included. OUT of scope (other
teams): the moment-claims layer; a time calculus (steps, batch, duration, β, ε, onset schedules); an assumption
calculus (premises, dispositions); an axis calculus (frontend shapes, layouts, roles). You may treat batch/SDE and depth
as *limit kinds* (functors on the program) but do not design step/β/ε schedules.

**Must read** (at least): `Proofs/Programs/MasterThm.lean`, `Proofs/Programs/Defs.lean`, `Proofs/Programs/General/`,
`Proofs/Programs/Training/` (skim), `Proofs/Programs/Adam/` vs `Proofs/AdamBatch/` vs `Proofs/MuonBatch/` vs
`Proofs/Programs/Muon/` (compare file lists and the headline statements), `Proofs/TP4Class*`, `Proofs/TrainedAttention.lean`
+ dir, `Proofs/TrainedDeep.lean`, `Proofs/RatesGeneral`, `Proofs/Programs/OuterRate`, the claims modules for these areas in
`tensor_engine/claims/` (e.g. `adam_batch.py`, `trained_attention.py`) to see the headline statements in prose, and
`tensor_engine/calculus.py` (optimizer transforms the engine ships). Precedent for format and rigour:
`git show origin/pro-answers:results/research/primitive_calculus/RESULT.md` and
`git show origin/pro-answers:results/research/compute_not_prove/RESULT.md` (the "compute decides only (L), not
uniformity (U)" lesson).

**Specify** (each item concrete enough that a Lean engineer could start; Lean-style signatures welcome):
(i) the program class and composition rules: blocks, residual and depth, attention and selection, normalisers. How is
an architecture written as a program (in the existing `Programs` GenX / netsor sense, or a new IR)? What closure
properties must the class have (outer nonlinearities, pseudo-Lipschitz, transposes, positions/batch slots, softmax over a
growing or fixed axis)?
(ii) optimizer transforms as program operations (SGD linear, Adam, sign, Lion, Muon, clipping, momentum, weight decay)
matching `tensor_engine/calculus.py`: one `Training` functor P ↦ Train(opt, T, P) producing a program, with which
per-optimizer obligation (e.g. "the update map is an entrywise / outer nonlinearity of the gradient history, pseudo-
Lipschitz away from a null set"; Muon's polar step is NOT entrywise — say what it needs).
(iii) limit kinds as functors or derived statements: init limit, trained limit, SDE/batch, depth, finite-width rate.
For each: the single theorem proved once, its hypotheses, and what is derived per instance.
(iv) what is proved once vs what an instance supplies; estimate Lean lines for each proved-once piece (justify from the
sizes of existing analogous files — count them) and per-instance lines.
(v) For 3 existing headlines (pick: one AdamBatch-family, one TrainedAttention/TrainedStack-family, one rate), show how
each becomes an instance: the exact general theorem it would be derived from, the hypotheses the instance discharges,
and what in today's directory would be deleted.
(vi) Genuine obstructions: where cases need different mathematics, not just different instances (e.g. Muon's polar map,
softmax over a growing axis, ReLU null sets/pivots, depth limits, rates needing Poincaré vs Stein, uniformity (U) that
computation cannot decide).
Label every claim QUOTED (path:line), PROVED (argument given), or CONJECTURE.

Output: `results/research/limit_calculus/design_<A|B>.md` (≤ 600 lines). Final message: ≤ 30 lines summary.
