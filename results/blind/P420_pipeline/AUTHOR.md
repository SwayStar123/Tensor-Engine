# P420 case author brief (blind-test wave 6)

You author ONE blind-differential case for the Tensor Engine (repo root: /home/user/Tensor-Engine, checked out at
the frozen commit origin/cl-train-v43). A blind solver (who never sees the repo) will be given your plain-PyTorch
model source, the optimizer and the axes, and will derive scaling exponents; the engine's frozen answer is compared
with it. Your job: the model source, the engine hook, and the case description. You are NOT blind: read the repo
freely (README.md, tensor_engine/frontend.py, tensor_engine/geometry.py, tensor_engine/calculus.py,
tests/test_community_model_corpus.py, tests/test_frontend*.py, tests/test_unit_traced.py, tests/test_soap_spread.py,
experiments/frontend_probes.py ... show what traces and how).

## Binding rules (CLAUDE.md)

- Do NOT modify anything outside `results/blind/P420_<case>/`. The engine is frozen: never edit `tensor_engine/`.
- Do NOT run pytest, lake, lean, builds, benchmarks, or engine derivations/traces yourself, and do not spawn
  subagents. Engine jobs run ONLY through the lead's serial runner (below). You may run `python model.py`
  (a tiny forward/backward smoke test of your plain-torch model; no engine import) directly.
- Never kill a process you did not start. No git commands that change state (the lead commits).
- No special-casing to make a case "pass": the goal is to find engine bugs, so write the architecture faithfully.
- Published rules are references, not ground truth; never state a paper's rule from memory.

## Files to write in `results/blind/P420_<case>/`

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
4. `author_notes.md` — NOT shown to blind agents: engine-name mapping caveats, what you had to change to make it
   trace and why that keeps the architecture faithful, any engine refusal (verbatim error), lint findings worth
   noting, and how each knob maps to an engine factor/multiplier. If the engine refuses the architecture's
   distinguishing feature outright, do not water it down: record the refusal here (verbatim, with the smallest
   reproducing source) and report it; a refusal is a result.

## Running the engine (lead's serial runner)

    touch /home/user/Tensor-Engine/results/blind/P420_pipeline/queue/<case>.req
    while [ ! -e /home/user/Tensor-Engine/results/blind/P420_<case>/engine/freeze.done ]; do sleep 5; done
    cat  /home/user/Tensor-Engine/results/blind/P420_<case>/engine/freeze.done   # exit=0 on success
    tail -40 /home/user/Tensor-Engine/results/blind/P420_<case>/engine/freeze.log

(the runner deletes freeze.done when it picks the job up; jobs from all authors queue, one at a time, 25 min
timeout: keep traces small — widths like (32, 64), short sequences, tiny vocab — and do not resubmit needlessly.)
On success `engine/` holds `table.txt` (the frozen answer), `rules.json`, `stated.txt`, `lint.txt`, `names.json`
(torch name -> engine name), and `factors.txt` / `issues.txt` / `undetermined.txt` when non-empty.
Check that table.txt's rows cover every parameter of case.md and that every freedom it uses is a listed knob.

## Report back (your final message, short)

Status (frozen / refused / partially refused), the axes, the knobs, anything in the engine output that looks
suspicious to you (do not fix it), and any concession you made for traceability.
