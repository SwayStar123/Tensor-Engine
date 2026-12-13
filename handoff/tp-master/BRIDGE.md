# BRIDGE: put the two-use width region on the repo's VarDim program model

`two_use_width_region` (on master, `formal/TensorEngine/Proofs/WidthRegion/`, claim in
`tensor_engine/claims/width_region.py`) is stated on a flat iid matrix: g = A1/√b, y = Aᵀh(g)/√a. Its statement review
(R1) asks for the bridge to the repo's Convention II program model `BorelFeedback.VarDim` (`Usage` / `Program` /
`matsLaw` / `run` with `sourceScales`, `realLimit`; `vardim_stein_direct_necessity` in
`Proofs/BorelFeedback/VarDim/DirectNecessity.lean` already states this chain for h = id, via a private
`direct_rectangle` padded-draw argument). Target: (1) define the two-use program with a Borel gate h on that model;
(2) prove its execution under `matsLaw` equals (firstUse, secondUse) of the flat model in law (class averages of any
test agree in law at every profile); (3) prove its population limit at the profile ratio is the flat model's centre;
(4) state the TFAE of `two_use_width_region` (and its uniform rate) for that program's class averages against
`realLimit`, as a new claim `two_use_width_region_program`. Reuse `direct_rectangle`'s argument (make it non-private
in place if that is the cleanest route; it is a one-word change in a BorelFeedback file, which is allowed).
Add the new files to `tools/release_files.txt` (sorted) and one clause to the existing docs line for
`two_use_width_region` in `docs/formalization.md`.

## Binding rules (from the repo's CLAUDE.md; read it too)
- You run inside Boat box bx_wwmr7yhb. Work in your own worktree: `bash /home/user/lead/newwt.sh cl-136-twouse-bridge` creates
  `/home/user/wt/cl-136-twouse-bridge` on branch `cl-136-twouse-bridge` from origin/master. Edit only there; push with
  `git push origin cl-136-twouse-bridge`; never force-push; never touch master or other branches.
- The box is shared with other workers: NEVER kill or interrupt a process you did not start. Builds:
  `bash /home/user/lead/leanbuild.sh /home/user/wt/cl-136-twouse-bridge <targets>` (queues; at most 3 at once). Quick single file:
  `cd /home/user/wt/cl-136-twouse-bridge/formal && PATH=$HOME/.elan/bin:$PATH LEAN_NUM_THREADS=5 lake env lean <file>`.
  Python: `. /home/user/venv/bin/activate`.
- No `sorry`, no new axioms (only propext, Classical.choice, Quot.sound), no raised maxHeartbeats. Lean, readable code:
  no dead code, no duplication (git grep `formal/` before proving anything general), one-line docstrings, no
  `;`-chained lines, lines ≤ 120 chars. Statements say exactly what the paper says or more; never move a conclusion
  into a hypothesis. Do not edit `docs/formalization_map.md` or `tests/golden/execution.txt`.
- New Lean in `formal/TensorEngine/Proofs/WidthRegion/`. Register the result in the EXISTING claims file
  `tensor_engine/claims/width_region.py` (a new claim next to `two_use_width_region`) (pattern: how `vardim_stein_monomial_necessity` is registered), run `python -m tensor_engine.claims
  --write` and `python tools/lean_imports.py --write`, and add one line per result to `docs/formalization.md`'s G5 VarDim
  "Obstructions" bullet. Another worker writes `Proofs/DyckRegion/` + `dyck_region.py` (Lemma 1, the A15 fix, Lemma Z,
  `Usage.Simple`, a `Fintype` instance on `Derivation`): if you need those, take them from its branch
  `origin/cl-136-dyck` once pushed rather than reproving them, or prove only what you need in your folder.
- Commit and push green work as you go. Do not end your turn until the task is done or you hit a blocker you cannot
  route around.

## Final checks (on the box, at your final head)
Full build `bash /home/user/lead/leanbuild.sh /home/user/wt/cl-136-twouse-bridge TensorEngine TwoStepCert` (report the last lines),
`python -m tensor_engine.claims --write` leaves git status clean, `python tools/lean_imports.py` exits 0,
`python -m pytest -q -n 8 tests/test_claims.py tests/test_formalization_map.py --basetemp=/tmp/bt-cl-136-twouse-bridge` (report the
real summary line). Then write your report as the last message: branch head, each claim's Lean statement verbatim,
files with line counts, the raw check lines, and anything weaker than the target with the reason.
