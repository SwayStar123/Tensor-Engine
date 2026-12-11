# axis_calculus brief (2026-12-11, read-only research, master c2b094b52a)

Question: can a named-axis / dimension-type calculus make axis roles, extents and per-axis scaling exponents derived
types, checked by construction, instead of hand-maintained per torch op in `tensor_engine/frontend.py` (10,287 lines)?
How much of `frontend.py` is a per-torch-op table that a generic rule (trace the op's index map) would replace?

Scope: frontend torch op -> primitive table, graph-equals-model check, physical layouts (channels-first); `check_extents`,
extents and grids (unfold, conv, spatial ops); attachment of fan_in / fan_out and the width / heads / groups / experts
axes; role derivation (embedding, readout, hidden) from structure; reshape / expand / concat axis bookkeeping; scaling-axis
exponents in `graph.py`, `exponents.py`.

Given: primitive_calculus RESULT (origin/pro-answers), stage 1 Defn IR in flight on
origin/claude/stage-1-primitive-definitions-dfglea (`tensor_engine/defn/`, `Core/Term.lean`). Out of scope: limit,
moment, time, assumption calculi.

Swarm: census_trace (frontend 1-4534), census_builder (frontend 4535-end), census_axes (outside frontend + Lean),
archaeology (git log axis bugs), torch_prims (can every torch view / index op decompose into few index primitives),
design_A (index algebra), design_B (scaling units / dimensional analysis), worked_cases (unfold/conv, GQA, MoE, shipped
path), bug_hunt (current suspected axis bugs); then adversary_A, adversary_B, referee (cold).
