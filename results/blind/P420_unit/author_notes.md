# P420 `unit`: author notes (not shown to blind agents)

Engine at `origin/cl-train-v43` (10bb50f). Gauge `PRESETS["unit"]` (`UnitInit`), optimizer `PRESETS["unit"].optimizer`
(= ADAM). Trace: `axes={"width": (32, 64), "depth": (1, 2)}` (third width build 128), input `(2, 16)` token ids,
layout `{"idx": "BT"}`. No free factors (`derivation.factors` is empty: no `factors.txt`), no issues, no undetermined.

## How the engine sees model.py

`engine_case.py` traces `bare(Model(...))`: every knob `m_*` set to 1.0, so the traced graph is the bare network
(fx bakes each knob as a literal; at 1.0 it fuses into the linear / adds a unit scale). The unit gauge then executes
the network as stored-unit weights times, per weight use, `rule.multiplier(ratios) * unit_factor`, where the unit
factor is the use's base gain (1/sqrt(base fan-in), 1 for lookups and gains) times the op constants moved into it
(`rescaling.absorbed`: GELU's constant lands on `fc2`, the attention average's on `o`). model.py writes exactly that
product as the knob, so model.py at base with N(0,1) weights *is* the engine-executed network (`engine/knobs.txt`:
logits gap ~5e-7 at width 32/64/128, depth 1; the written base knobs are compared there too).

## Knob <-> engine mapping (one to one, for the normaliser)

Knob `<path>.m_<x>` <-> the **multiplier column** of table.txt row `<path>.<x>.weight` (blocks: row `blocks.0.*`).
Its exponent is that column; its written base value `M_<X>` is the engine's unit factor at the base (the column is 1
at the base), not asked.

| knob | table row | engine multiplier exponent | base value M_* |
|---|---|---|---|
| m_wte | wte.weight | 1 | 1.0 |
| m_wpe | wpe.weight | 1 | 1.0 |
| blocks.*.m_ln_1 | blocks.0.ln_1.weight | 1 | 1.0 |
| blocks.*.attn.m_q / m_k / m_v | blocks.0.attn.{q,k,v}.weight | n^(-1/2) | 1/sqrt(32) |
| blocks.*.attn.m_o | blocks.0.attn.o.weight | L^-1 n^(-1/2) | 0.31482 (1/sqrt(32) x attention-average constant) |
| blocks.*.m_ln_2 | blocks.0.ln_2.weight | 1 | 1.0 |
| blocks.*.mlp.m_fc1 | blocks.0.mlp.fc1.weight | n^(-1/2) | 1/sqrt(32) |
| blocks.*.mlp.m_fc2 | blocks.0.mlp.fc2.weight | L^-1 n^(-1/2) | 0.13555 (1/sqrt(128) x GELU constant) |
| m_ln_f | ln_f.weight | 1 | 1.0 |
| m_head | head.weight | n^-1 | 1/sqrt(32) |

`1` in a cell = exponent 0; `n^a L^b` = width exponent a, depth exponent b. init std column is `1` everywhere
(exponent 0): case.md tells the solver to answer `"0"` for every init_std, gains included, so those cells are
literal. lr / eps / wd columns are per stored tensor, as case.md defines them.

## Choices and concessions

- **No separate residual-branch knob, attention logit scale fixed.** The engine has no free factor for this graph:
  its depth factor L^-1 sits in the multipliers of `o` / `fc2`, and the logit scale is a fixed op attribute (head
  dim fixed). Separate residual / logit-scale knobs would add exact symmetries (residual knob x m_o; ATTN_SCALE x
  m_q x m_k) absent from the engine's output and make cells non-comparable; case.md pins them as fixed.
- Separate q / k / v projections (not nanoGPT's fused `c_attn`) so each use has one knob. RMSNorm without bias,
  bias-free linears, GELU (erf), learned positions with 16 rows = sequence length (every row used).
- Knob placed on the layer's output (`m * layer(x)`) in model.py; the engine places it on the weight
  (parametrization). Identical for linear, lookup and norm-gain uses.

## Engine output worth noting

- **Unit factors of `o` vary by layer and with depth** (`knobs.txt`): base 0.31482; at L = 2 block 1 gets 0.29595;
  at L = 4 blocks 1..3 get 0.30908, 0.30382, 0.29901. The attention-average constant is recomputed per layer at the
  target size, so model.py's knobs at base x ratio^exponent differ from the executed module by up to ~6% (logit gap
  ~2% at depth 2). O(1), not an exponent; fc2's constant is depth-stable to 1e-8.
- `freeze.py`'s `export_rules` renders with the default gauge and fails (`rules.json.error`: "rules do not match the
  derivation and rendering options"): a harness limitation, not an engine bug. `engine_case.py` exports with
  `gauge=UnitInit()` and `base_dims` into `engine/rules_unit.json`.
- lint: three `[gauge]` findings (exact rescaling symmetries: v/o, q/k, q/v/ln_1, stream writes; ln_2/fc1; ln_f/head),
  each fixed by weight decay. Expected for this architecture.
- Under the unit gauge the stored-unit lr of hidden matrices is n^(-1/2) and their eps n^(-3/2) L^-1 (stored-gradient
  units), wd n^(1/2); `o` / `fc2` lr carries no L (the L^-1 is in the multiplier). Head: multiplier n^-1, lr 1.
