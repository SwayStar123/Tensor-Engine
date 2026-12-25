# F200-V23b: ConvNeXt width exponents, hand vs engine (master bbf02df)

Blind derivation: `blind.md` (committed first, abfe0e3). Engine: `derive.py` → `engine_output.txt` (verified core built,
GMP 6.3; without the core the engine refuses this graph: "cannot rule out a refuted affine premise at movedim").
Model: `model.py` (stem 4x4/4 + LN, block = dw7x7, LN, 4x MLP, layer scale 1e-6, no drop path; LN + 2x2/2 downsample;
second block; pool, LN, head). Coordinate checks: `coord_check.py`, rules `rules_blind.json` / `rules_engine.json`,
logs `results/` (layer-output Δ, widths 32–512) and `results2/` (each layer's own update on its init input, widths
32–256; in `results2` the "delta" column is overwritten by "own", a hook bug: read only "own").

All multipliers are 1 in both; exponents of init std / lr (SGD, Adam, Muon, sign=LION):

| tensor | init | SGD | Adam | Muon | sign | agree? |
|---|---|---|---|---|---|---|
| stem conv | 0 | 1 | 0 | 1/2 | 0 | yes |
| dw 7x7 weight | 0 | 1 | 0 | blind 1/2 (C×49 reshape) / engine 0 | 0 | Muon: different update |
| width-sized biases, LN, γ | 0 | 1 | 0 | 0 | 0 | yes |
| pwconv1/2, downsample | −1/2 | 0 | −1 | 0 | −1 | yes |
| head weight | −1 | −1 | −1 | −1/2 | −1 | yes |
| head bias (size 10) | 0 | blind 1 / engine 0 | 0 | 0 | 0 | **blind wrong** |

Adam ε also agrees (n^-1 everywhere but head, n^0). Engine extras not in blind: wd exponents, Muon ε.

Verdicts (3 seeds):
1. Muon depthwise: engine runs one 1×49 matrix per channel (`member_shape (C,1)`), so lr n^0: own-update slopes
   +0.02/+0.01/−0.01 (ok). On the C×49 reshape, n^0 shrinks (−0.12/−0.13/−0.16) and blind n^1/2 holds (+0.08/+0.07/+0.06).
   Both right for their own update; no engine bug.
2. SGD head bias: engine right by algebra (its grad p−y is width-free, so lr n moves logits ∝ n); the 5-step check
   at n ≤ 512 cannot separate them (head slopes −0.02..+0.11 vs −0.05..0). Blind error: lumped a fixed-size bias in
   with the width-sized ones.
3. Shared, not a disagreement: under SGD with γ=1e-6 the block MLP own-updates shrink (pwconv1 ≈ −0.37) in both rule
   sets; under Adam/sign block0.pwconv2 is at −0.11..−0.16. Not resolved here (likely γ≈0 transient at 5 steps).
