Reviewed `405b8996d` against #188’s head, excluding stacked changes. No earlier independent reviews were supplied. Read-only review; no tests or builds run. The isolated diff changes no engine assumptions, coefficient formulas, Lean proofs, or statistical thresholds.

## MUST-FIX

- **[experiments/regroup_bases.py:37](D:/MyStuff/Programming/Python/AI/projects/TE-rv191/experiments/regroup_bases.py:37): prime-wise optimization violates the promised minimum sizes.** Declare undeclared fixed dimensions `a`, then `b` (defaults 8), and `n` with `base_size=81`. Reshape a dense input of dimension `n` into `(b, a)`. The solver necessarily returns `a=1, b=81`: both lose all factors of 2, then the lexicographic objective assigns all factors of 3 to `b`. Yet `a=b=9` satisfies the regroup without shrinking either dimension. Add shipped LayerNorm over suffix `a`: the selected singleton dimension makes its output and input gradient identically zero, manufacturing a degenerate reference graph. Enforce the promised bounds on the reconstructed integer sizes and add this graph as a regression.

## SHOULD-FIX

- **[experiments/tp_reference.py:339](D:/MyStuff/Programming/Python/AI/projects/TE-rv191/experiments/tp_reference.py:339): unexecuted comparisons still become negative shrink decisions.** `out_of_reach` and `rejected` return `False`, allowing the shrinker to report `minimal` after candidates were refused rather than compared. The new `test_still_real_decides_from_a_completed_comparison` explicitly blesses both cases despite its name. Preserve uncertainty, or explicitly restrict and report minimality to the comparable domain.

- **[experiments/tp_reference.py:188](D:/MyStuff/Programming/Python/AI/projects/TE-rv191/experiments/tp_reference.py:188): dependency availability is absent from resume identity.** Run the corpus without `transformers`: its import failure becomes a final `crashed` record. Install the required package and resume: first-party files, torch version, and `pyproject.toml` remain identical, so the repaired tasks never run. Include relevant installed dependency versions or availability in the identity.

- **[tests/synthetic_worker.py:16](D:/MyStuff/Programming/Python/AI/projects/TE-rv191/tests/synthetic_worker.py:16): the native-hang control fails on Windows.** `ctypes.CDLL(None).sleep` has no Windows executable export. The worker raises `AttributeError` instead of hanging, breaking the timeout and retry tests on this host. Use a platform-appropriate native wait.

- **[tests/test_tp_reference_runner.py:475](D:/MyStuff/Programming/Python/AI/projects/TE-rv191/tests/test_tp_reference_runner.py:475): the hash-coverage test does not test its completeness claim.** It visits only six corpus cases, six zoo cases, and one fuzz seed, swallowing every build exception. Later corpus families and their import paths are never exercised. Cover every registered graph source and distinguish expected refusals from failures that prevented the intended import path.

CHANGES