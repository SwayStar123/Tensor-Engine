# W7 case author brief (blind-test wave 7)

You author ONE blind-differential case for the Tensor Engine (repo root: /home/user/Tensor-Engine, checked out at
the frozen commit origin/master, 36fae2e31). A blind solver (who never sees the repo) will be given your plain-PyTorch
model source, the optimizer and the axes, and will derive scaling exponents; the engine's frozen answer is compared
with it. Your job: the model source, the engine hook, and the case description. You are NOT blind: read the repo
freely (README.md, tensor_engine/frontend.py, tensor_engine/geometry.py, tensor_engine/calculus.py,
tests/test_community_model_corpus.py, tests/test_frontend*.py, tests/test_unit_traced.py, tests/test_soap_spread.py,
experiments/frontend_probes.py ... show what traces and how).

## Binding rules (CLAUDE.md)

- Do NOT modify anything outside `results/blind/W7_<case>/`. The engine is frozen: never edit `tensor_engine/`.
- Do NOT run pytest, lake, lean, builds, benchmarks, or engine derivations/traces yourself, and do not spawn
  subagents. Engine jobs (anything importing `tensor_engine`) run ONLY through the lead's runner (below). You may
  run `python model.py` (a tiny forward/backward smoke test of your plain-torch model; no engine import) directly.
- Never kill a process you did not start. No git commands that change state (the lead commits).
- No special-casing to make a case "pass": the goal is to find engine bugs, so write the architecture faithfully.
- Published rules are references, not ground truth; never state a paper's rule from memory.

## Files to write in `results/blind/W7_<case>/`

1. `model.py` — self-contained plain PyTorch (imports: torch, math only). This exact file is shown to the blind
   solver, so: no engine imports, no comments that hint at scaling rules, explicit default init in the source
   (so "base init" is unambiguous), a constructor taking the axes as keyword arguments (e.g. `Model(width=64,
   depth=2)`), fixed sizes (vocab, seq len, heads or head dim ...) as module-level constants, and a
   `if __name__ == "__main__":` smoke test. Every scalar the engine is free to rescale must be a NAMED scalar
   in the source (see "knobs"). Faithful to the named architecture's distinguishing feature.
2. `engine_case.py` — defines `freeze()` returning `dict(traced=, derivation=, rules=, optimizer=, model=)`:
   trace `model.py`'s model with `tensor_engine.trace` (example input at the TRAINING step's shape: batch x
   positions are read as uses per step), derive with `derive_for(traced.graph, OPT)` (plus whatever geometry /
   assumptions the case needs, all stated in case.md), `parameterize`. `model` is a built base-size model.
   Depth axes need base 1 (`axes={"width": (32, 64), "depth": (1, 2)}`).
3. `case.md` — the case description appended to the blind prompt verbatim. Sections, in plain words with no engine
   vocabulary and no hint of the engine's answer:
   - **Optimizer**: the exact update rule (torch class or pseudo-code), which hyperparameters exist per parameter
     group (lr, eps, wd, ...), fixed betas. For exotic optimizers write the update equations out in full so a
     reader needs no reference. Any declared assumption the engine is given as an input (e.g. SOAP's declared
     spectral spread) must be stated here as a given fact of the task, in neutral words.
   - **Axes**: each axis, what grows with it and what stays fixed (head count vs head dim, expert count vs top-k,
     kv groups, batch size, sequence length, vocab), and the training step's shape used.
   - **Knobs**: the named scalars of model.py that may be rescaled (exactly the freedoms the engine exercised:
     `derivation.factors`, any non-unit `multiplier` column, any `free=` multiplier). If the engine's table has a
     non-unit multiplier on a parameter, expose that multiplier as a named scalar in model.py and list it here.
   - **Parameters**: every trainable tensor by torch name (blocks as `blocks.*.attn.q.weight`), shape in words.
   - **Training regime** (only when batch size or training length is an axis): what is held fixed as they move,
     and every assertion the engine was given as an input (`TrainingScale`, memory classes, duration exponent),
     as given facts of the task in neutral words. Then also list `one_minus_beta1` / `one_minus_beta2` (or the
     optimizer's equivalents) as coefficients of the case if the engine's table moves them.
4. `author_notes.md` — NOT shown to blind agents: engine-name mapping caveats, what you had to change to make it
   trace and why that keeps the architecture faithful, any engine refusal (verbatim error), lint findings worth
   noting, and how each knob maps to an engine factor/multiplier. If the engine refuses the architecture's
   distinguishing feature outright, do not water it down: record the refusal here (verbatim, with the smallest
   reproducing source) and report it; a refusal is a result.

A case whose brief names a second optimizer on the same architecture gets a second directory `W7_<case2>/`
with the same `model.py` (copied), its own `engine_case.py`, `case.md` and `author_notes.md`.

## Engine crashes and refusals

The faithful architecture comes first: try it as its reference implementation writes it. If the engine crashes
(a Python error that is not a clean `FrontendError` / `DerivationError` refusal) or refuses, do NOT silently
rewrite around it. For each distinct crash or refusal:
- reduce it to the smallest plain-torch module that reproduces it, as a standalone script
  `repro_<short_name>.py` in the case directory (it imports torch and tensor_engine, runs the trace / derivation,
  and lets the error propagate), run it through the runner's probe queue (below), and keep its log;
- record it in `author_notes.md` under "Crashes" (Python errors) or "Refusals" (clean engine errors where a
  derivation was expected), each with: the repro file, the verbatim last error line, what was expected, and the
  concession you then made (if any) to get a frozen answer.
Then make the SMALLEST concession that lets the case freeze, keeping the architecture's distinguishing features;
if no faithful reduction freezes, the case's result is the refusal (write `REFUSED.md`). Wave 6 met these (they
may be fixed or not; do not assume): `masked_fill` / `torch.where` masks on explicit scores, a product of two
broadcast operands, depthwise `nn.Conv1d` on a transposed token-layout tensor, fused-QKV `view` + `split`,
`torch.lerp`, tensor exponents and tensor division, `exp(dt * A)`, per-expert biases, `derivation.undetermined()`
raising, SOAP with a declared spread.

## Running the engine (lead's runner)

    touch /home/user/Tensor-Engine/results/blind/W7_pipeline/queue/<case>.req
    while [ ! -e /home/user/Tensor-Engine/results/blind/W7_<case>/engine/freeze.done ]; do sleep 5; done
    cat  /home/user/Tensor-Engine/results/blind/W7_<case>/engine/freeze.done   # exit=0 on success
    tail -40 /home/user/Tensor-Engine/results/blind/W7_<case>/engine/freeze.log

Probe scripts (repros, or a quick look at what traces): `touch .../W7_pipeline/queue/<case>@<script>.probe` runs
`python <script>.py` inside `W7_<case>/` (15 min timeout), log `engine/<script>.log`, marker `engine/<script>.done`.
Wait with a blocking loop such as `python -c "import time,os,sys; [time.sleep(5) for _ in iter(lambda: os.path.exists(sys.argv[1]), True)]" <marker>`.

(the runner deletes the marker when it picks the job up; jobs from all authors queue, three at a time, 25 min
timeout: keep traces small — widths like (32, 64), short sequences, tiny vocab — and do not resubmit needlessly.)
On success `engine/` holds `table.txt` (the frozen answer), `rules.json`, `stated.txt`, `lint.txt`, `names.json`
(torch name -> engine name), and `factors.txt` / `issues.txt` / `undetermined.txt` when non-empty.
Check that table.txt's rows cover every parameter of case.md and that every freedom it uses is a listed knob.

## Report back (your final message, short)

Status (frozen / refused / partially refused), the axes, the knobs, anything in the engine output that looks
suspicious to you (do not fix it), and any concession you made for traceability.
