# vae normaliser notes

Written from the existing `normalised.json`, `referee_cells.md` and `ab_key.json` (normalisation and coin flip not
redone).

## Counts

728 cells: AGREE 714, DIFF 12, EPS_TRAINED_KNOWN 2, ONE_SIDED 0, NA_BOTH 0. No knobs on either side.

- DIFF (all `eps_init|width`): the ten encoder stream-level / block parameters (`encoder.inp.*`,
  `encoder.blocks.*.{norm,fc1,fc2}.*`, `encoder.norm.*`): engine -1, blind -3/2; `encoder.logvar.{weight,bias}`:
  engine 0, blind -1/2.
- EPS_TRAINED_KNOWN: `encoder.mu.{weight,bias}|eps_trained|width`: engine -1/2 (= blind eps_init), blind 0.

## Reading of the blind answer

- Schema followed; the blind side added `one_minus_beta1` / `one_minus_beta2` per parameter (the case lists them);
  compared against the engine's 1-beta1 / 1-beta2 columns.
- `init_std` strings: blind `zero` (biases) and `const` (LayerNorm gains) matched to the engine's init std 0 and 1
  (unit, size-free) for those parameters; batch / duration init cells read as 0 on both sides.
- Engine weight init std `1` read as exponent 0 on every axis; the single engine eps column used for both eps_init and
  eps_trained.
- Open families declared by the blind side: head init (chosen -1, equals the engine: AGREE), ReLU fc1/fc2 homogeneity
  (chosen a = 0, AGREE), residual-stream scale (chosen s = 1, AGREE), wd on gains / biases (reading stated, AGREE),
  lr D exponent (chosen -1/2, AGREE), and eps_init for encoder parameters ("read at initialisation exactly; a reader
  taking first steps as after alignment would use the eps_trained values"). The last one bears on all 12 DIFF cells;
  its chosen member differs from the engine. `referee_cells.md` does not carry it as a separate one-sentence family
  note on side A (it states only the general eps_init / eps_trained definition); left as written.
- No parameter omitted by either side (26 parameter groups on both).

## Blind assumptions that differ from `engine/stated.txt` (names only)

- Blind "tanh bound inactive to leading order" vs engine "bounded input range at exp" / "bounded input range at exp_1".
- Blind "eps_init uses gradient scales at initialisation" vs engine "eps below the trained gradient" and "attainment
  step undetermined".
- Blind "worst-case alignment (updates and backward signals aligned)" vs engine "backward alignment", "random backward
  independence", "trained random backward independence", "summed backward noncancellation".
- Engine "correlated operands do not cancel" (pow_2, sub_2, sum_1, pow_1, mean) has no blind counterpart; the blind
  side treats the logvar KL gradient like mu's (n^-1/2 at init).
- Blind "Adam sign-like regime" vs engine "declared P_eff", "conditionally Gaussian update coherence", "attained step
  magnitude".
- Blind "noise-dominated regime as given" matches the case's training regime (no engine stated line; engine input
  `TrainingScale.noise_dominated`).
