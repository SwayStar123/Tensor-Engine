# P200 — Refusal inventory of tensor_engine/ (mechanical extraction, part b)

You have read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean, lake, derivations or training. Edit no file; never check out a branch. Grep and read only.
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.

## Task
List every refusal site in the files of part b (below): every `raise FirstStepRefused`, `LimitRefusal`, `refuse(`,
`refuse_gradient(`, `refuse_gradient_of(`, `Undetermined(` return, `UnsupportedError`/`NotDerived`-style raise and every
string-reason "undetermined (...)" the engine emits (find the refusal classes in `tensor_engine/errors.py` and grep for all of
them; include any refusal class there that the pattern above misses). For each site give one row:

| file:line | kind | trigger (the condition, one line, in theory terms) | what it refuses (which coefficient columns / output: init, lr, eps, wd, 1-beta, step constants, min width, TP limit, precision range, ...) | root cause (the missing theory, one phrase) | reach |

`reach` = does a release model reach it: Llama dense, Llama GDN hybrid, Llama KDA hybrid (`experiments/models/`), DeepSeek-V4.1
(`experiments/models/deepseek.py`), rendered as the demos render them (`experiments/release/arms.py`, `engine_training`: Adam with
`TrainingScale.weak_force`; also the Muon / Moonlight variants in `results/pro_answers/P157-*-engine.txt` and the V4.1 default
optimizer in `results/pro_answers/P156-engine-9ca8e43e5.txt`). Say `yes (evidence)`, `on a realistic variation (which: e.g.
declared batch/tokens axes with fixed betas, Muon, a first-step-constant request, bf16 precision)`, `no (why)` or `unknown`.
Golden data: `tests/golden/derivation/*.txt` (grep `undetermined (`). Engine renderings of the release models: the P156/P157 files above
(`unresolved:` lines).

Then cluster the rows by ROOT CAUSE (the missing theory class, not the file): e.g. "fixed-memory optimizer stationary response
along batch/duration", "first-step constant at an atom of the update law", "TP limit for a nonlinearity outside the program class",
"router under a scale-invariant optimizer", "user-declared input law missing". For each cluster: name, rows (file:line list),
number of sites, which release models / variations hit it, the number of coefficients it refuses on them (estimate from the
renderings and goldens; say how), and the existing todo / findings / results/pro_answers/verify references that already work on
it (grep docs/todo.md, docs/findings.md, results/pro_answers/verify/). Rank the clusters: release-hitting first, then by
refused coefficients.

Be exhaustive on the files of your part and terse per row. Do not attempt the theory.

## Part b files
Every tensor_engine/*.py file outside primitives/ and tp/ (sde.py, calculus.py, step_constants.py, min_width.py, compounding.py, latent.py, update_norms.py, physical_layout.py, seeded.py, relative.py, cross_arch.py, along.py, rules_data.py, errors.py, solve.py, parameterization.py, rules.py, ...), and tensor_engine/precision/.
