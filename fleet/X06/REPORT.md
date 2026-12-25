# F200-X06: AutoP cells with no engine comparison yet

F200-X06 | DONE | 10 new AutoP cells derived: the engine equals AutoP on all 10 (after gauge conversion); no differing cell, so no measurement decides between them; weight norm is an engine refusal.

Master bbf02df, torch 2.16.0, verified core built (`tools/build_core.py`; without it every SGD and batch cell is
refused or undetermined, so nothing below is from the fallback path).

## Premise correction

Master has no AutoP material (`git grep -i autop` is empty). The transcription, records and earlier comparisons are on
unmerged branches: `cl-autop` (`docs/papers/autop.md`, the `AUTOP_*` records in `tests/references.py`),
`cl-autop-differential` / `cl-research-beat-autop` (`experiments/autop_differential`). AutoP's rules below are quoted
from `cl-autop:docs/papers/autop.md` (fd063af), sections 4.1-4.4, with its anchors; the TeX / repository itself was
not fetched. "Not yet compared" = in neither the `AUTOP_*` records nor the differential cases (those cover: MLP width
under SGD / Adam / Lion / Muon, transformer width and attention, AdamW decay, LoRA over width, soft MoE, depth, heads
at fixed head dim, batch for Adam / Lion / Muon / LAMB / LARS / SGD-momentum, steps).

## Cells

Exponents of the growing size. Engine gauge: multipliers at one. Slope = log-log slope of the measured quantity, 3 seeds.

| # | Cell (op x optimizer x axis) | AutoP | Engine | Measured | Verdict |
|---|---|---|---|---|---|
| 1 | LoRA branch, Adam, rank r: alpha and lr | alpha/r, lr_A, lr_B r^0 [R:351-355] | alpha r^0, lr_A r^0, lr_B r^-1 | branch RMS after 4 steps: slope -0.10 under both (identical numbers); alpha/sqrt r: +0.40 | same (B is zero-initialised, so the multiplier trades with lr_B under Adam); both right, rsLoRA's alpha/sqrt r grows |
| 2 | LoRA, Adam eps, rank | r^-1 [R:351-355] | eps_A r^-1, eps_B r^0 | not measured (the runs use eps 1e-30) | same: with alpha/r absorbed B's gradient is r^-1, so eps_B r^-1 in AutoP's gauge |
| 3 | LoRA, SGD, rank | alpha/r, lr_A and lr_B r^1 [R:351-355] | alpha r^0, lr_A r^1, lr_B r^-1 | slope -0.09 under both (identical); alpha/r with lr r^0: -1.10 | same (lr_B' = alpha^2 lr_B); both right |
| 4 | 3-layer MLP, LAMB, width | lr n^0, n^-1/2, n^0 [F:223-224] | lr 0, -1/2, 0 (eps -1, -1, 0) | not measured (agree) | same |
| 5 | 3-layer MLP, LARS, width | lr n^0, n^-1/2, n^0 [F:223-224] | lr 0, -1/2, 0 | not measured (agree) | same |
| 6 | 3-layer MLP, NorMuon, width | "Adam's muP" on hidden matrices [R:166, R:181-186] | lr 0, -1, -1 (Adam's muP) | not measured (agree) | same |
| 7 | First layer, input dimension d (Adam and SGD) | first-layer lr 1/d [R:172-173] (the note does not record the optimizer) | lr_W0 d^-1 under both, init d^-1/2 | not measured (agree) | same on lr; AutoP's init not in the note |
| 8 | Plain SGD, batch at fixed examples | lr B [R:202-203] | lr B D^-1/2 (matched horizon) | not measured (agree) | same |
| 9 | AdEMAMix, batch | SDE: lr B^1/2, 1-beta B, eps B^-1/2 [R:298-302, R:315] | lr B^1/2, eps B^-1/2, 1-beta B | not measured (agree) | same |
| 10 | RMSprop (eps inside the root), batch | lr B^1/2, eps ~ v ~ 1/B [R:264-265] | lr B^1/2, eps B^-1 | not measured (agree) | same |

Also tried, no engine answer: weight norm over width (AutoP: V lr n^-1/2 Adam, n^1 SGD [F:220-222]); the engine
refuses `torch.nn.utils.parametrizations.weight_norm` at trace (`FrontendError: torch parametrizations ... are not
traced`). NorMuon over batch is `undetermined` (fixed-beta response underived); AutoP gives no NorMuon batch rule.

## What was and was not shown

- No cell differs, so the task's "decide by measurement" step had nothing to decide. The only measurements
  (`measure_lora_rank.py`, width 512, ranks 4-128, float64, 3 seeds) check the answer both share on cells 1 and 3.
- Cells 2 and 4-10 are agreement of derived exponents only; nothing was trained.
- Cell 1 vs AutoP's own remark that its coordinate check favours alpha/sqrt r [R:351-355]: here alpha/sqrt r at fixed
  lr grows as r^0.40 under Adam (predicted 1/2), and is flat under SGD (-0.10), where it is gauge-equal to alpha/r
  with lr r. Its remark may be about SGD or a different measured quantity; unresolved.
- Not reached: heads at a fixed width (AutoP H^0, its own sweep H^1/2 [G:255-260]), the most likely differing cell;
  set / graph size and context axes (the engine renders none, `beat_autop.md` gap 9); clipping threshold; SAM.

## Files

- `engine_cells.py` / `.out`: cells 1-7 and the weight-norm refusal. `engine_batch.py` / `.out`: cells 8-10.
- `measure_lora_rank.py` / `.out`: the 3-seed measurement.
