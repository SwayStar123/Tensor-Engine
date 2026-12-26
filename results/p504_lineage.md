# P504 verification: finite lineage check and term-graph expansion

Input: the Codex answer `origin/pro-answers:pro_answers_codex/2026-12-26/P504.md` (unchecked Lean). Base:
`origin/cl-core-coherence-2` (691e1620).

## What is proved (Lean, no `sorry`, standard axioms only)

`formal/TensorEngine/Core/Lineage.lean` (executable, Lean core only) and `formal/TensorEngine/Proofs/Core/Lineage.lean`.

| theorem | statement |
|---|---|
| `strict_sound` | If the row check passes at `m = 0` and every admissible mask's flip preserves the law, then E(Σ X_j)² = Σ E X_j². |
| `diluted_sound` | With pools held fixed for parity (`0 < m`), E(Σ X_j)² ≤ 2nV + 4n²C/m. Premises: E X_j² ≤ V, and recomputing the pools after any passing flip moves each summand by a half change of mean square ≤ C/m. |
| `contract_sound`, `gaussian_halves` | The real `Ops.contract` on two disjoint halves of one standard Gaussian source has second moment exactly n·factor². |
| `tanhPool_diluted` | Non-vacuity of `diluted_sound` at the Gaussian law. Summand j is tanh(w_j)·z, with pool z = (1/n)Σ tanh w_k read by every summand. The premise holds pointwise with C = 1, m = n, giving a bound of 6n where the coherent bound is n². The bound is loose: the true value is O(1). |
| `expand_val` | A term-graph cell's expansion (substitution of earlier cells; keys are physical source entries) has the cell's value (`Graph.eval`) at every source assignment. |
| `graph_strict_sound`, `graph_diluted_sound` | The two results stated on the graph's own cell values. |
| `shared_refused` | Two summands that read one entry through a shared cell expand to one term, and the check refuses at every mode. The refusal is correct: the sum's second moment is 4×, not 2×. A copy that freshened the entry per summand would pass. |
| `fanned_ok` | A passing graph witness: entry 0 is read by both summands through a shared cell, and the summands separate by entries 1 and 2. |
| `own_ok`, `square_refused`, `twin_refused` | Checker lemmas: a width-generic acceptance, and refusals. |

## Corrections to the Codex draft

- **The mathematics holds.** I re-derived it:
  - mask orthogonality;
  - the projection identity E[A_i A_j] = E[(D_i D_j X_j)(D_j D_i X_i)] ≤ ρ;
  - the 2nV + 4n²ρ aggregate;
  - that the `Classical.choose` witness is covered by `hp_cut`.
- **Compile fixes** in `strict_sound`, `project`, `aggregate`, `masks` and the `if`-reduction steps. The proof structure is unchanged.
- **`cut_bound` dropped.** Its conclusion can hold through Lean's zero integral of a non-measurable `change` (`z` carries no measurability). Nothing used it.
- **Open part, finished as a substitution theorem.** `Graph` is cells over source keys and earlier cells, with `Graph.expand` / `Graph.eval`, and `expand_val` proves them equal at every source assignment.
  - Aliases are preserved for entries read through `key` leaves.
  - A pool's value and count are given, not computed: aliasing through pools is carried entirely by `diluted_sound`'s premise. The headers say so.
- **Review fix: the first alias example was replaced.** My first version was a one-summand tied read (`tied_refused`). It could not tell a preserved alias from a dropped one. `shared_refused` and `fanned_ok` replace it.

## Not wired into the engine; replay of the 39 gap sites: 0 closed

The brief conditions wiring on proving that "the term graph expands to the checked coordinates". `expand_val` proves this for the Lean `Graph`. Two links to the engine are not proved, so I made no engine change, no claim was re-credited, and no coefficient can move:

1. **Lowering.** Nothing lowers a traced op's cone (`Core.Term.Valued` per op, wired across ops) into a `Graph` with physical keys. Python lineage pieces (`lineage.Piece`) cannot stand in: they omit Gram/norm dependence, and `distinct_uses` is a width-limit fact (a counterexample is in P504.md §"Use separation").
2. **Width.** One finite width decides additivity at that width only. A CLT verdict along a growing dim needs a symbolic, width-generic check. `own_ok` and `halves_ok` are width-generic, but only for the row families they name.

Of the 39 replica sites (`results/core_coherence_stage2.md` §3), none closes on this branch.
- 8 `contract` and 12 `mix` sites are candidates once (1) and (2) exist.
- 18 `expand` sites concern the backward copy sum, not a forward row.
- The 1 `delta_rule` site needs a separating flip of its internal score.

## Follow-ups (for `docs/todo.md`)

1. **Symbolic row expansion.** For affine slice, permutation and fixed-block index maps, prove that every width's fibre passes the check (generalising `own_ok`). Start with packed projection plus rotate-half.
2. **Lowering.** Lower `Valued` terms into `Graph` cells, with a theorem tying `Graph.eval` to `TermEval.eval` at concrete extents. Then add the core request, and replace `apart_read` / `product_coherence` for `contract` and `mix`.
3. **Graph pools.** Make pools graph cells (an average over a cell range), so that `count` is checked and the dilution premise names the cut.
4. **`Term` expressiveness.** `anyFn` is unary. Multi-argument non-odd maps (`max`, `where`) need an n-ary form.
