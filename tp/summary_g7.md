Implemented G31:

- Disposable worker processes with parent-enforced deadlines.
- Simultaneous regroup-size solving that preserves declared extents.
- Resume identities and retries without duplicate summary rows.
- Regression and reference-plumbing tests.

Static parsing and `git diff --check` passed. Pytest remains unrun: `CLAUDE.md` requires cloud execution, and Git metadata permissions blocked staging and pushing.

`TP_SCOPE.md` is untouched. Changes remain uncommitted.