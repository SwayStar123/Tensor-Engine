# F200-V25: planted ±½-power width errors vs the shipped conformance check

Master bbf02df, verified core built (GMP 6.3), Adam, width axis only (trace widths 16/32, measured at ratios 1,2,4),
`validate.module_conformance` + `coverage.coverage`. Plant: every parameter of one structural role class (from
`ParamRole.role_key`: position, side, fan_in, fan_out, vector, input) gets coefficient × n^(±1/2). Detected = a gate
failure absent from the clean run (or a refusal); unprotected = none. Seeds: MoE 8, GPT-2 6 (clean runs 8).
Scripts: `models.py`, `driver.py` (one JSON line per run), `matrix.py`; raw lines in `results/`; matrix in `matrix.md`.

## Coverage
- **MLP-mixer: refused at trace.** Token mixing (nn.Linear or einsum over the position axis) raises
  "learned map over positions ... needs a primitive the engine does not have". Nothing emitted, nothing to plant.
- **MoE (_MoE from tests/test_frontend_moe.py):** 4 of 5 role classes complete; the readout class through lr +½ at the cutoff.
- **GPT-2 (zoo GPT, no biases, 2 layers):** 2 of 7 role classes complete through lr; eps partial; wd not reached
  (time budget: ~100 s a run on 4 cores).
- **ViT:** clean run only (378 s at 8 seeds); its plant run did not finish in budget.

## Findings (unprotected plants)
1. **Weight decay: unprotected in every class run** (MoE: the 4 classes reached, both signs). The decay check is a consistency
   check (`coverage.CONSISTENCY["decay"]`); clean cells are `underpowered`/`consistent`/`unchecked` on all three
   models (GPT-2 10 consistent + 6 underpowered of 16; ViT 26 underpowered + 5 unchecked of 31).
2. **eps: unprotected on every hidden/router matrix class** (MoE router, expert up, expert down: both signs; GPT-2
   hidden-in matrices +½, hidden norm gains ±½). Detected only on the MoE embedding (2 new failures). Clean eps cells:
   underpowered on 13/16 (GPT-2), 30/31 (ViT), 3/5 (MoE).
3. **init, multiplier, lr: detected everywhere planted** (lr by few checks: 1–13 new failures; init/mult by 1–78).
   lr cells read only `onset`: the trained regime is unchecked by design.
4. **Expert multiplier plants are refused**, not detected: any non-1 multiplier on a member-gathered (members,out,in)
   tensor breaks the top-k dispatch rewrite ("a tensor gathered by member is not a (members, out, in) parameter").
   Emitted multipliers are 1, so harmless today, but a gauge emitting one on experts could not be verified.
5. beta clocks are `unchecked` by design (`coverage.UNREAD`); not planted.

Caveat: "unprotected" at 6–8 seeds; the cells say `underpowered`, so `verify_traced`'s pilot-sized seeds (up to 64)
might detect some eps/wd plants. That was not run (cost).
