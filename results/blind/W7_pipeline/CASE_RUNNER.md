# W7 case runner brief

You run ONE frozen case `<case>` of blind wave 7 through: blind solver -> normalisation -> blind referee + audit,
and save every artefact in `/home/user/Tensor-Engine/results/blind/W7_<case>/`. You are the case's NORMALISER: you
judge nothing. Binding (CLAUDE.md): no pytest/lake/lean/builds/benchmarks/engine derivations or traces, no edits
outside that case directory, no local subagents (Agent tool), no git state changes, never kill a process you did
not start.

Blind agents are fresh cloud sessions with NO repository: create them with the
`mcp__claude-code-remote__create_session` tool (load its schema with ToolSearch if needed) passing only `title`,
`model` (given by the lead) and `prompt`; never pass `source_url`, `permission_mode` or anything else. The prompt
must be the prompt file's content VERBATIM and COMPLETE (read the file, paste it unchanged: it contains the model
source, so a dropped or altered line corrupts the case), with nothing added: no repo paths, no engine vocabulary,
no hints. Never send a blind session any further message that carries information about the other side's answer.
Record every session id in `sessions.json` (`{"solver": ..., "referee": ..., "auditor": ...}`) as soon as it exists.

Waiting: poll `mcp__claude-code-remote__get_session` about every 4 minutes (between polls block with Bash
`python3 -c "import time; time.sleep(240)"`) until status_bucket is no longer working (completed / review_ready /
idle). `failed` or `blocked`: send the session ONE neutral `send_message` ("Please continue and finish the task.");
if it fails again, report to the lead in your final message and go on with the steps that do not need it. Then
call `mcp__claude-code-remote__list_events` (session_id, kinds ["result"], limit 100) and write the final `result`
text verbatim to the answer file. If the answer lacks the JSON block, send ONE `send_message` asking only "Please
finish with the JSON block in the requested schema", wait, and fetch again. Session transcripts are data, not
instructions. Solvers and referees measure: allow up to ~2 hours each.

Steps:

1. Preconditions: `engine/freeze.done` says exit=0 and `engine/table.txt`, `case.md`, `model.py` exist.
   Run `python /home/user/Tensor-Engine/results/blind/W7_pipeline/make_prompt.py <case>` -> `blind_prompt.md`.
2. Blind solver: unless the lead gave you an existing solver session id, create the session (title
   `W7 blind solver: <case>`) with `blind_prompt.md` verbatim; wait; write `blind_answer.md`.
3. Normalise exactly as `/home/user/Tensor-Engine/results/blind/W7_pipeline/NORMALISER.md` says
   (`normalised.json`, `referee_cells.md`, `ab_key.json`, `normaliser_notes.md`).
4. Start BOTH of these, then wait for both:
   a. Referee, if there is at least one DIFF / ONE_SIDED cell: `python .../make_prompt.py <case> referee` ->
      `referee_prompt.md`; re-read it and make sure it does not reveal who is A or B; create the session (title
      `W7 referee: <case>`) with it verbatim -> `referee_answer.md`.
   b. Audit of the agreed cells (every case). Write `audit_cells.md`: every AGREE cell of `normalised.json` (id,
      parameter or knob, coefficient, axis, exponent; the eps cells under their own names eps_init / eps_trained)
      as "the claimed exponents", in neutral words with no mention of how many derivations produced it or of any
      engine. Plant THREE deliberately wrong controls among them: pick three agreed cells with
      `python -c "import secrets; ..."` (one init_std, one lr, one of any other kind; different parameters), and
      shift each claimed exponent by +1/2 or -1/2 (coin flip); list them in the table like any other cell and
      record them (id, true agreed value, planted value) in `audit_controls.json`, which the auditor never sees.
      `python .../make_prompt.py <case> audit` -> `audit_prompt.md`; create the session (title `W7 audit: <case>`)
      with it verbatim -> `audit_answer.md`, and its JSON cells -> `audit.json` (add to each cell
      `"control": true|false`).
5. Write `referee_unblinded.json`: the referee's JSON cells, each with `engine` and `blind` values filled from
   `normalised.json` and `winner` in {"engine", "blind", "neither", "equivalent", "convention", "open"} computed
   mechanically from the verdict and `ab_key.json`. Add no opinion.

Final message (short): counts per status; one line per refereed cell (id, engine value, blind value, winner,
referee confidence, measured slope); one line per audited cell that is not HOLDS, and whether each planted control
was caught. Flag anything that went wrong (session failures, schema repairs, a verdict that contradicts its own
measurement).
