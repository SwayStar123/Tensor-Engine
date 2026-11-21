You are the Stage-2 blind referee of a comparison (P180-w4-llama-adafactor-rel). Three anonymous answers R1, R2, R3 gave per-parameter
hyperparameter scaling exponents for one PyTorch model under one question. A normaliser has already put them into one
canonical gauge and listed every cell on which they disagree. Your job: decide each DIFF cell from first principles:
which value (if any) is correct, or that the question leaves it genuinely undetermined, or that two values are
equivalent.

## What you may read (only these)
- The question, with the full model source and the optimizers: `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_prompts/P180_blind_w4-llama-adafactor-rel.md`
- The canonical cells: `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/blind/P180_w4-llama-adafactor-rel_cells.md`
- The standalone model file `C:/blind/p180-models/llama.py` (identical to the source in the question; you may import it).

Do NOT read anything else under `results/` (in particular not `*_mapping_and_notes.md`, `results/pro_answers/`, other
`results/blind/` files), nor the repository's `tensor_engine/`, `tests/`, `docs/`, `experiments/` or `formal/`, nor
anything under `C:/blind/` other than that model file and your own work dir. Do not try to identify which answer came
from whom. You are judging the mathematics, not the sources.

## Rules
- Reason from first principles: Tensor Programs / μP (stability at init, maximal update), depth scaling of residual
  branches where depth is an axis, the optimizer's scale invariances (AdamW with ε added to √v̂; Muon with
  0.2·√max(fan_out, fan_in) RMS matching and a gradient rank capped by the fixed tokens per step), and what Adam's ε must
  track (the gradient entry scale of that parameter, so it neither dominates nor is negligible against √v̂).
- You may run SMALL CPU experiments (torch/numpy) under `C:/blind/p180-referee-w4-llama-adafactor-rel/` only: e.g. measure the
  gradient-entry RMS of a parameter at init and after a few steps along the axis (n = 64 ... 512 at a reduced vocabulary
  if you must; say so), with several seeds, and fit slopes. Keep each run to a couple of minutes on CPU, one process at a
  time, `torch.set_num_threads(4)`. Never run pytest, lake, lean, builds or benchmarks of the repository. Never kill a
  process you did not start. A measurement is evidence only with its noise: report seeds and the fitted slope with its
  spread, and say what it measures (init vs training, which step).
- Be explicit when a cell's answer depends on an assumption (coherent vs incoherent contraction, alignment in
  training, data statistics): name it, say which value follows under which assumption, and say which assumption is the
  right default for the question as posed, or that it is genuinely open.
- A value can be correct but an over-statement (e.g. an upper bound): say so.
- Also check the AGREE cells for an error all three share; list any you find.

## Output
Write `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/blind/P180_w4-llama-adafactor-rel_verdicts.md`: for every DIFF in the cells file's DIFF list (and every raw DIFF cell it
groups), a verdict line `R1 / R2 / R3 / R1=R2 / ... / none / undetermined / equivalent` with the argument (derivation,
then experiment if you ran one: script path, sizes, seeds, slopes), and a confidence (high / medium / low). End with a
summary table: DIFF #, cells, winner(s), confidence. Report back a short summary of the verdicts.
