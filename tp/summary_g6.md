Implemented G28 and G30.

- Fixed `Mono` routing uses the recorded count and scaling, validates bounds, and preserves growing-width refusals.
- Preflight checks transforms only when the rendered rule has `lr is not None`.
- Added value/VJP, frozen finite-execution, and reference-plumbing regressions.

AST parsing, `git diff --check`, and independent review passed. Pytest was not run locally, per `CLAUDE.md`. `TP_SCOPE.md` remains untouched.