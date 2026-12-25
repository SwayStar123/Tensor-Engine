Read-only review of Tensor Engine branch `{branch}`: `git fetch origin`, then review `git diff {base}...{head}` with
`git show` / `git diff` only (never check out, edit or push). Read CLAUDE.md first; it is the bar.

You see the diff, not the author's reasoning: judge the code, not its description. Be ruthless about:
- correctness and soundness: a coefficient, premise or refusal that is wrong, missing or silently dropped;
- shortcuts and silent fallbacks: a check that passes by not running, a refusal turned into a default;
- generality: anything specific to an architecture, role, optimizer or op name where a rule over structure belongs;
- tests that do not test what they claim (count-only asserts, loosened tolerances, opt-outs);
- code quality and bloat, including overlong docs and comments.
New Lean theorems: also apply docs/cloud_tasks.md's "Statement quality bar".
Discard items whose only concern is breakage or compatibility.

Final message, under 400 words: `MUST-FIX` items (file:line, the failure scenario) or `NO MUST-FIX`, then `SHOULD-FIX`.
The verdict holds for head `{head}` only. Post it, the one write you make: `python tools/verdict.py post {head}
success|failure --task {task} --branch {branch} --context {context}` (success only with `NO MUST-FIX`).
