"""Write the normaliser and referee briefs for a blind case (P from $BLIND_P, default P157), with a fresh random label mapping kept apart from the cells.
python briefs.py CASE  ->  results/blind/pipeline/briefs/P157-CASE-{normaliser,referee}.md and the mapping file."""
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R = "D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results"
P = os.environ.get("BLIND_P", "P157")
p = P.lower()

NORMALISER = """You are the Stage-1 normaliser of a blind comparison ({tag}). Three sources each give per-parameter
hyperparameter scaling exponents for the same PyTorch model under the same question. Your job is to put all three into
ONE canonical gauge and convention, exactly, cell by cell, and to classify (not judge) every disagreement. A separate
blind referee will later decide the disagreements reading only the question and your cells file, so the cells file must
be self-contained, neutral, and must not reveal which source is which.

Read-only work: no pytest, lake, lean, builds, benchmarks or derivations. Small numpy/torch CPU scripts (at most 4
threads, a couple of minutes each) are allowed only under C:/blind/{p}-normaliser-{case}/ if you need to check an
equivalence numerically; the model file is `C:/blind/{p}-models/{file}.py`. Never kill a process you did not start.
Do not commit anything. Do not read the repository's code (`tensor_engine/`, `tests/`, `experiments/`, `docs/`,
`formal/`).

## Inputs
- The question: `{R}/pro_prompts/{P}_blind_{case}.md` (the full model source, the scaling axes and the optimizers).
- The three answers: `{R}/pro_answers/{P}-{case}-engine.txt`, `{R}/pro_answers/{P}-{case}-astra.txt`,
  `{R}/pro_answers/{P}-{case}-sol.txt`.
- Precedent for structure and rigour (another model, ε then inside the root; here it is outside):
  `{R}/blind/P155_cells.md` and `{R}/blind/P155_mapping_and_notes.md`.

## Label mapping (fixed; use it, never print it in the cells file)
{mapping}

## The `engine` file's format (an automated tool)
- `format_table` columns per parameter: multiplier, init std, lr, eps, wd, 1−β1, 1−β2, as monomials in the axes
  ({axis_words}); entries may be envelopes (max/min of monomials) or "undetermined" with a reason. Parameter names equal
  the model's `named_parameters()`; repeated blocks are printed per index.
- Its Adam ε is ADDED TO √v̂ (`m̂ / (√v̂ + ε)`), the question's convention: no conversion. Its weight decay is
  decoupled with ηλ the per-step shrink, as the question. Its lr multiplies exactly the update U the question defines
  for that parameter (for Muon: 0.2·√max(fan_out, fan_in)·polar(D)).
- For parameters on Muon its "eps" is the Newton–Schulz normaliser ε in `D/(‖D‖_F + ε)` (Frobenius-norm units). Keep it
  raw, labelled `NS:`.
- Init "1" for a constant-init gain (RMSNorm weights, constant biases) means an order-one deterministic init with
  exponent 0; zero init is printed "0". An init "1" on a random tensor means order-one entries. Read carefully; record
  your reading.
- The "--- optimizer per parameter" block lists which update each parameter gets in that table.
- Its `stated:` / `unresolved:` lists are assumptions, not cells.

## Canonical gauge and conventions
- Every forward multiplier μ = 1, no residual-branch multiplier: the forward pass exactly as in the source.
- ε: the question's convention, added to √v̂. If a parameter's gradient entries have scale s, an ε tracking it scales
  as s. (A source reporting ε inside the root, s², must be halved, with the conversion stated.)
- Weight decay: decoupled, `W ← (1 − ηλ) W − η U`.
- Muon lr multiplies 0.2·√max(fan_out, fan_in)·polar(D); if a source uses an unscaled polar factor or another shape
  factor, convert with the exact shape exponent and show the argument.
- β: report 1−β1 and 1−β2 exponents; "fixed betas" → `1`.
- Every exact reparametrisation used (a multiplier on a single matrix's output, the ε convention, a shape factor) gets a
  written equivalence argument as in P155 §Conversion rules, including what happens to every other parameter (normally
  nothing, because the trajectory is identical) and to Adam's ε (it scales with the gradient). A multiplier that is NOT
  on a single matrix's output (on a residual sum, inside a nonlinearity) is converted only if you can prove the map
  exact; otherwise mark those cells `not convertible` and explain.
- Notation: monomials like `n^-1/2 L^-1`, `1` for no scaling, `0` for zero init, `const Θ(1)` for a deterministic
  order-one init, `N/A`, `undetermined (reason)`, envelopes `max(...)` kept as given.

## Rows
Every `named_parameters()` row, with block-index wildcards where every source gives every index the same value (split a
row where any source distinguishes an index). One table per optimizer of the question (Table 1 = AdamW, Table 2 = the
Muon recipe: add an "optimizer" column and check each source used the question's assignment; a source that deviated is
a scope DIFF, not a value DIFF). Quantities per table: init σ, μ, lr η, ε, λ, 1−β1, 1−β2.

## Output (write exactly these two files)
1. `{R}/blind/{P}_{case}_cells.md`: title, canonical conventions, conversion rules with equivalence arguments, a DIFF
   list (classified: substantive / convention / scope / extraction; NOT judged), AGREE counts per table × quantity, a
   "Raw DIFF cells" table, and the full canonical cell tables (R1 | R2 | R3 | AGREE/DIFF/n/c). Neutral wording: no source
   names, no hint which source is the tool (do not copy tool jargon like "Stated(...)", "envelope", "onset", "regime",
   axis names {axis_words}; rewrite to {axes}). Where a source gave a reason for a value, you may quote its reason in
   neutral words in the DIFF list, for all three sources alike.
2. `{R}/blind/{P}_{case}_mapping_and_notes.md`: the mapping, every conversion applied per source, extraction
   ambiguities and your readings, cells not convertible or not comparable.

Be exact: a wrong conversion silently changes the result. When a source's table and prose disagree, record both and use
the table unless the prose is explicitly a correction. Report back a short summary: counts, the DIFF list headlines, and
anything you could not convert.
"""

REFEREE = """You are the Stage-2 blind referee of a comparison ({tag}). Three anonymous answers R1, R2, R3 gave per-parameter
hyperparameter scaling exponents for one PyTorch model under one question. A normaliser has already put them into one
canonical gauge and listed every cell on which they disagree. Your job: decide each DIFF cell from first principles:
which value (if any) is correct, or that the question leaves it genuinely undetermined, or that two values are
equivalent.

## What you may read (only these)
- The question, with the full model source and the optimizers: `{R}/pro_prompts/{P}_blind_{case}.md`
- The canonical cells: `{R}/blind/{P}_{case}_cells.md`
- The standalone model file `C:/blind/{p}-models/{file}.py` (identical to the source in the question; you may import it).

Do NOT read anything else under `results/` (in particular not `*_mapping_and_notes.md`, `results/pro_answers/`, other
`results/blind/` files), nor the repository's `tensor_engine/`, `tests/`, `docs/`, `experiments/` or `formal/`, nor
anything under `C:/blind/` other than that model file and your own work dir. Do not try to identify which answer came
from whom. You are judging the mathematics, not the sources.

## Rules
- Reason from first principles: Tensor Programs / μP (stability at init, maximal update), depth scaling of residual
  branches where depth is an axis, the optimizer's scale invariances (AdamW with ε added to √v̂; Muon with
  0.2·√max(fan_out, fan_in) RMS matching and a gradient rank capped by the fixed tokens per step), and what Adam's ε must
  track (the gradient entry scale of that parameter, so it neither dominates nor is negligible against √v̂).
- You may run SMALL CPU experiments (torch/numpy) under `C:/blind/{p}-referee-{case}/` only: e.g. measure the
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
Write `{R}/blind/{P}_{case}_verdicts.md`: for every DIFF in the cells file's DIFF list (and every raw DIFF cell it
groups), a verdict line `R1 / R2 / R3 / R1=R2 / ... / none / undetermined / equivalent` with the argument (derivation,
then experiment if you ran one: script path, sizes, seeds, slopes), and a confidence (high / medium / low). End with a
summary table: DIFF #, cells, winner(s), confidence. Report back a short summary of the verdicts.
"""


def main(case, file, axes, axis_words):
    sources = ["engine", "astra", "sol"]
    random.SystemRandom().shuffle(sources)
    mapping = "\n".join(f"- R{i + 1} = {s}: `{R}/pro_answers/{P}-{case}-{s}.txt`" for i, s in enumerate(sources))
    out = Path(__file__).parent / "briefs"
    out.mkdir(exist_ok=True)
    tag = f"{P}-{case}"
    (out / f"{tag}-mapping.txt").write_text(mapping + "\n", encoding="utf-8")
    (out / f"{tag}-normaliser.md").write_text(NORMALISER.format(tag=tag, case=case, file=file, R=R, mapping=mapping,
                                                                axes=axes, axis_words=axis_words, P=P, p=p), encoding="utf-8")
    (out / f"{tag}-referee.md").write_text(REFEREE.format(tag=tag, case=case, file=file, R=R, P=P, p=p), encoding="utf-8")
    print(mapping)


if __name__ == "__main__":
    main(*sys.argv[1:5])
