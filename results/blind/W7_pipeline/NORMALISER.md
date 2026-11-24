# W7 normaliser brief

You normalise ONE blind-differential case: put the engine's frozen answer and the blind solver's answer into one
cell table, and prepare the anonymised dispute list for a blind referee. You judge nothing: no opinion on who is
right. Binding: do not run pytest/lake/lean/builds/benchmarks/engine derivations, do not edit anything outside
`results/blind/W7_<case>/`, no subagents, no git state changes, never kill a process you did not start.

Inputs in `/home/user/Tensor-Engine/results/blind/W7_<case>/`: `case.md`, `model.py`, `author_notes.md` (the
engine-name / knob mapping), `engine/table.txt` (+ `names.json`, `rules.json`, `factors.txt`, `undetermined.txt`,
`issues.txt`, `lint.txt` when present), and the blind solver's answer `blind_answer.md` (if it is missing, fetch
it first: the lead gives you the solver's session id; call the `mcp__claude-code-remote__list_events` tool with
that session_id, kinds ["result"], limit 100, and write the final `result` text verbatim to `blind_answer.md`;
if the session has not finished, report that and stop).

Write:

1. `normalised.json`: `{"cells": [{"id", "param_or_knob", "coefficient", "axis", "engine", "blind", "status"}]}`
   with one cell per (parameter or knob) x coefficient (init_std, lr, eps_init, eps_trained, wd, plus
   one_minus_beta1 / one_minus_beta2 where the case lists them; knobs: value) x axis. The engine's table has ONE
   eps column: it is the `engine` value of both the eps_init and the eps_trained cell (the engine sizes eps at the
   smallest gradient of the run and states that it may sit below the trained one). An eps_trained cell where the
   blind eps_init equals the engine's eps and the blind eps_trained differs gets status `EPS_TRAINED_KNOWN` (not
   sent to the referee); every other eps cell is compared literally like any cell. Exponents as
   rational strings; engine values read from table.txt (multiplier column and factors mapped to the knobs as
   author_notes.md says; an envelope such as min(...)/max(...) is copied verbatim). `status`:
   `AGREE` (identical exponent), `DIFF`, `NA_BOTH`, `EPS_TRAINED_KNOWN`, or `ONE_SIDED` (one side says n/a, zero-gradient,
   undetermined or open and the other gives a number). Where the blind side declares an open family, compare its CHOSEN member:
   equal to the engine's value is `AGREE`; a different member is `DIFF` (it goes to the referee, with the
   declared family stated in one neutral sentence on that side), whether or not the family contains the
   engine's value. Compare literally: do not reinterpret either side to make cells agree, and do not apply
   gauge transformations yourself.
2. `referee_cells.md`: every DIFF and ONE_SIDED cell, as claims "A" and "B". Flip one fair coin for the whole case
   (python -c "import secrets; print(secrets.randbelow(2))") to decide whether A is the engine; keep that
   assignment for all cells of the case. Group cells that could be one underlying disagreement (same parameter's
   init/lr/eps/wd, a knob and the parameters it multiplies, q against k) under "linked group" headings, and
   for every group ALSO list each side's values for the agreeing cells of the same parameters/knobs, as context
   (the referee needs the whole row to check a symmetry). Include with each side only its exponents and, where a
   side declared something open / not applicable / untrained, that declaration in one neutral sentence. Never
   include derivation text, the words "engine", "blind", "solver", "tensor", file names, or any stylistic cue to
   who produced which claim. Cell ids must match normalised.json. If more than ~40 cells are disputed, still list
   them all, but mark at most 40 as "to be measured" (covering every linked group, both axes) and the rest as
   "judge by derivation and consistency with the measured cells".
3. `ab_key.json`: `{"A": "engine"|"blind", "B": ...}` (never shown to the referee).
4. `normaliser_notes.md` (short): counts per status, any place where the blind answer's schema or naming was
   ambiguous and how you read it, any parameter one side omitted, and assumptions the blind solver stated that
   differ from the engine's `engine/stated.txt` (names only).

Final message: the counts per status and the list of DIFF / ONE_SIDED cell ids (one line each).
