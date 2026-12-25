# F200-V32 report (master bbf02df; PREREG.md committed first, e84a9352)

## Result against the frozen gates
| gate | verdict | evidence (`results.txt`, 3 seeds, widths 64-4096) |
|---|---|---|
| G1 zero-init readout change | **FAIL at 64 and 128**, pass from 256 | measured / predicted 1.21, 1.19, 1.05, 1.02, 1.02, 1.04, 0.99; fitted slope -0.286 (band [-0.29, -0.19]) |
| G2 upstream weight | PASS | step-one dW_up exactly 0; step-two own change 0.408-0.430 eta against 0.4198, slope +0.002 |
| G3 control (non-zero W_down) | PASS | slope -0.062; rms 0.920 eta at 4096 against 0.925 |

Components (zero-init): grown branch 0.056-0.069 against 0.0563 (n^0, slope -0.05); own 0.0993 at 64 and 0.0124 at
4096 against 0.0997 and 0.0125 (slope -0.501); stream 0.0101 at 4096 against 0.0100 but 0.115 at 64 against 0.080
(slope -0.58): the stream term carries an underived 1/n correction, which is what fails G1 at the two smallest widths.

## Reading
- O22's engine exponent (0) is right asymptotically. The first-step readout change is A + (B, C) n^-1/2: the grown
  branch's constant A = 1/pi is small against the own-update and stream constants (sqrt(2/pi), chi sqrt(2/pi) with
  chi ~ sqrt(2 in/pi)), so the local slope is still -0.11 at 4096 and passes -0.05 only near n ~ 2.6e4 (predicted).
  The todo's "reads its input at init, n^-1/2" is two of three terms, not the leading order.
- The step-one zero cotangent of W_up and its step-two onset (Adam factor sqrt(1.999)/1.9) hold as derived.
- Constants depend on fixed counts (in, out) and base constants; they are derived here for this fixture only, by hand,
  not by an engine rule.

## Xfails converted: none
- O22 (`test_a_readout_of_a_zero_init_weights_grown_part_changes_as_derived_at_its_first_step`): explained, not
  converted. Conversion needs a crossover-aware first-step reading in the referee (an engine change; this task makes
  no edits). It could not be run here: the suite refuses without the verified core (not built, no Lean in budget).
- O23: its two xfails and `tests/test_archfuzz_fixtures.py` were deleted with `experiments/archfuzz` in #750; nothing
  on master to convert. `docs/todo.md` O23 (and line 1711) still cite the deleted file. The up / down crossover
  constant of that fixture (width 16-64 at fixed hidden) was not derived or measured; only the control above was.

## Limits
Standalone torch, not the shipped `validate` path; batch 1, one input per seed; sign regime (eps 1e-30), eta 1e-3;
uniform-softmax and Gaussian-preactivation approximations; the control's n^-1/2 corrections are not derived.

Files: `PREREG.md`, `predict.py`, `rules.py` / `rules.txt` (engine rules), `measure.py`, `results.txt`, `results.json`.
