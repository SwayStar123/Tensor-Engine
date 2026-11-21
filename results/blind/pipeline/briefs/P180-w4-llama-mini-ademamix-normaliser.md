You are the Stage-1 normaliser of a blind comparison (P180-w4-llama-mini-ademamix). Three sources each give per-parameter
hyperparameter scaling exponents for the same PyTorch model under the same question. Your job is to put all three into
ONE canonical gauge and convention, exactly, cell by cell, and to classify (not judge) every disagreement. A separate
blind referee will later decide the disagreements reading only the question and your cells file, so the cells file must
be self-contained, neutral, and must not reveal which source is which.

Read-only work: no pytest, lake, lean, builds, benchmarks or derivations. Small numpy/torch CPU scripts (at most 4
threads, a couple of minutes each) are allowed only under C:/blind/p180-normaliser-w4-llama-mini-ademamix/ if you need to check an
equivalence numerically; the model file is `C:/blind/p180-models/llama.py`. Never kill a process you did not start.
Do not commit anything. Do not read the repository's code (`tensor_engine/`, `tests/`, `experiments/`, `docs/`,
`formal/`).

## Inputs
- The question: `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_prompts/P180_blind_w4-llama-mini-ademamix.md` (the full model source, the scaling axes and the optimizers).
- The three answers: `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P180-w4-llama-mini-ademamix-engine.txt`, `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P180-w4-llama-mini-ademamix-astra.txt`,
  `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P180-w4-llama-mini-ademamix-sol.txt`.
- Precedent for structure and rigour (another model, ε then inside the root; here it is outside):
  `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/blind/P155_cells.md` and `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/blind/P155_mapping_and_notes.md`.

## Label mapping (fixed; use it, never print it in the cells file)
- R1 = astra: `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P180-w4-llama-mini-ademamix-astra.txt`
- R2 = engine: `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P180-w4-llama-mini-ademamix-engine.txt`
- R3 = sol: `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers/P180-w4-llama-mini-ademamix-sol.txt`

## The `engine` file's format (an automated tool)
- `format_table` columns per parameter: multiplier, init std, lr, eps, wd, 1−β1, 1−β2, as monomials in the axes
  (the engine's axis names (width, depth, batch, tokens, experts, granularity, rank)); entries may be envelopes (max/min of monomials) or "undetermined" with a reason. Parameter names equal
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
1. `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/blind/P180_w4-llama-mini-ademamix_cells.md`: title, canonical conventions, conversion rules with equivalence arguments, a DIFF
   list (classified: substantive / convention / scope / extraction; NOT judged), AGREE counts per table × quantity, a
   "Raw DIFF cells" table, and the full canonical cell tables (R1 | R2 | R3 | AGREE/DIFF/n/c). Neutral wording: no source
   names, no hint which source is the tool (do not copy tool jargon like "Stated(...)", "envelope", "onset", "regime",
   axis names the engine's axis names (width, depth, batch, tokens, experts, granularity, rank); rewrite to n and L). Where a source gave a reason for a value, you may quote its reason in
   neutral words in the DIFF list, for all three sources alike.
2. `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/blind/P180_w4-llama-mini-ademamix_mapping_and_notes.md`: the mapping, every conversion applied per source, extraction
   ambiguities and your readings, cells not convertible or not comparable.

Be exact: a wrong conversion silently changes the result. When a source's table and prose disagree, record both and use
the table unless the prose is explicitly a correction. Report back a short summary: counts, the DIFF list headlines, and
anything you could not convert.

## Additional notes for this wave-4 comparison
- Tables follow the question's optimizers (Table 1, Table 2 as the question defines them); the Muon guidance above
  applies only where the question has a Muon update. Where the question assigns updates per parameter, add an
  "update" column and check each source used the question's assignment (a deviation is a scope DIFF).
- Where the question asks for exponents of extra axes (batch B, duration D, experts, granularity, rank, ...), keep
  every axis in every cell; the `engine` file writes them as monomials in its axis names (B = batch, D = tokens; the
  others by the question's names). Rewrite to the question's letters in the cells file.
- The `engine` file's eps for a non-Adam update is the ε of that update as the question defines it (e.g. Adafactor's
  ε1 added to G², Shampoo/SOAP eigenvalue ε, the normalisation ε of a Muon-type step): read the question to see which
  ε each column means, and convert units only with a written argument.
