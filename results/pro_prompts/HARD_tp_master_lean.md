# Hard problem: close the Tensor Programs Master Theorem gaps in Lean (roadmap R3)

**Repo:** SwayStar123/Tensor-Engine (private), master 3e44c256d. Read CLAUDE.md first; it is binding. Then read
`docs/cloud_leads/136.md`, the "Master Theorem coverage" section of `docs/formalization.md`, and
`docs/formalization.md`'s checklist.

## Goal
The engine's coefficients rest on Tensor Programs limit claims. Every gap closed here turns engine claims from "stated"
into machine-checked results. The maths for the open gaps is already refereed, so this is formalisation, not research.
The open gaps, in priority order:
1. **G9 beyond G9a.** The maths is refereed in P67–P76 (`results/pro_answers/verify/p67.md` … `p76.md` and their
   answers).
2. **Almost-sure and complete convergence, and the Õ(n^-1/2) rate** (P73–P74).
3. **The G1 and G6 remainders, and G10's random initial scalars.**
4. **The BP-like ⁺ / VarDim forms** (PL ψ), and VarDim Ż with moments.
5. **The single clipping proof.** Derive #270's square `MomBdd` (`SquareMom`, `VardimReal/Square`) from
   `ClipMom.momBdd_of_clippable` via the NETSOR⊤⁺ embedding, and fold VardimPL's clipping chain into `ClipMom`.

G5b is refuted (P70); don't attempt it.

## Rules
- **No `sorry`, no new axioms.** `#print axioms` on every new theorem must show only propext, Classical.choice and
  Quot.sound. Never derive False from a sorried lemma.
- **Statements must meet the "Statement quality bar"** in `docs/cloud_tasks.md`: non-vacuous, at the paper's
  generality, quantifiers faithful to the source.
- **Check every theorem against the source TeX.** It is anchored in `docs/formalization.md` ([L:…], [F:…], [N:…],
  [A:…], [X:…] tags). Never state a paper's theorem from memory.
- **Build tooling:** `formal/lean-toolchain`, plus the Mathlib cache.
  - Build: `python tools/lean_cache.py build <targets>`. Without the R2 keys it builds locally.
  - After moving declarations: `python tools/lean_imports.py --write`.
  - Generated files: `python -m tensor_engine.claims --write`. Tests: `pytest tests/test_claims*.py`.
- **One PR per gap**, against master, with the raw build lines and the axiom prints in the body.
- **Do not run anything on the owner's PC.** Use your own cloud machines.

## Deliverable
For each gap closed, a pushed branch and PR with:
- the theorem statements, each next to its source quote;
- the build line and the axiom prints;
- which engine claim (`tensor_engine/claims/`) it credits, and how `tools/formalization_map` would credit it.

Where a gap turns out harder than its refereed maths suggests, say exactly which step fails, and give the strongest
statement you can prove.
