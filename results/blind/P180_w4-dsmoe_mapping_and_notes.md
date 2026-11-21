# P180 w4-dsmoe blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P180-w4-dsmoe-sol.txt` |
| R2 | astra | `results/pro_answers/P180-w4-dsmoe-astra.txt` |
| R3 | engine | `results/pro_answers/P180-w4-dsmoe-engine.txt` |

## Conversions applied

- **R1 (sol):** 1/L multiplier on the attention output and on the MoE sum (routed + shared; the 2.5 stays inside).
  Converted only the three exit roles `attn.wo.weight`, `moe.w_down`, `moe.shared_down.weight`: σ × L^-1, η × L^-1,
  ε × L (ε added to √v̂), λ × L. Exact reparametrisation W = L^-1 W_B (the MoE-sum multiplier distributes exactly onto
  `w_down` and `shared_down` because `route` is linear in `values` and its selection/weights depend on the router only);
  argument in `P180_w4-dsmoe_cells.md`, checked numerically by
  `C:/blind/p180-normaliser-w4-dsmoe/check_gauge.py` (n = 64, L = 3, float64, 20 AdamW steps, active ε: worst relative
  parameter difference 4.4e-16; negative control `check_gauge_negctl.py` without the ε conversion: 8e-2). No other row
  changes. ε already in the question's convention (R1: "Because ε is outside the square root, its matching scale is S").
- **R2 (astra):** the same 1/L placement (its forward-operation table: `x + self.attn(...) / L`,
  `x + self.moe(...) / L`, "the factor applies to the sum of routed and shared outputs"); the same conversion on the
  same three roles. ε already outside the root (its item 7). Its listed 1/√16 SDPA scale and 2.5·s_e/Σs expert mixing
  are the source's own constants, not introduced multipliers.
- **R3 (engine):** none. Already μ = 1 with no branch multiplier, ε added to √v̂, decoupled ηλ. Axis names rewritten
  (width → n, depth → L).

Per-source raw cells were transcribed into `C:/blind/p180-normaliser-w4-dsmoe/check_cells.py` as exponent pairs and
compared after conversion: all 16 rows agree on σ, η, ε, λ (μ and β are 1 everywhere).

## Extraction ambiguities and readings

- R3 prints only `blocks.0.*` (its base depth is 1, traced at depths 1 and 2); its rules are per block structure, read
  as applying to every index, so `blocks.*`. R1 and R2 give `blocks.*` directly.
- R3 init "1": on `tok.weight` (random `nn.Embedding`, N(0,1)) read as order-one random entries → `1`; on
  `attn_norm`, `moe_norm`, `norm` (RMSNorm gains, constant 1) read as a deterministic order-one init → `const Θ(1)`,
  matching R1/R2's "Zero std, gain initialized to 1".
- R3's file has no "--- optimizer per parameter" block; its single table is headed AdamW, so every parameter is on
  AdamW, as the question assigns. R1 and R2 also use AdamW throughout. Update column: all AGREE.
- R2 groups rows (`wq`/`wk`/`wv`, the three routed expert tensors, the three shared tensors, the two block gains);
  expanded to one row per parameter with the group's values.
- R1 marks the router ε "(−1/2, −1) for a fixed ε matched at init" and in prose says a single monomial cannot track both
  the init scale n^-1/2 L^-1 and the aligned trained scale L^-1 (history-dependent schedule as the exact alternative).
  R2's prose (item 6) says the same. The table value is used for both; recorded as a qualification, not a DIFF.
- R1 and R2 both say `out.weight` and the router need σ ∝ 1/n instead of the source default (R2's line 19 phrases the
  implementation as multiplying by √(64/n), which is the n^-1/2 → n^-1 change relative to the default fan-in init). R3's
  σ = n^-1 for both. All three agree.
- β: R1 "Keep β1 = 0.9 and β2 = 0.95 fixed"; R2 "(0,0)"; R3 columns `1`. Recorded `1`.
- R1/R2 non-degeneracy caveats (dormant experts, repeated-token sequences, k/N = 1/4 exposure at init) and R3's
  balanced-exposure / route assumptions are assumptions, not cells.
- Row order: the true `named_parameters()` order (MoE's own `w_gate`, `w_up`, `w_down` before `router.weight`),
  printed by `check_gauge.py`; R1/R2/R3 list the router first. No value depends on order.

## Not convertible / not comparable

None. Every cell of every answer mapped to the canonical gauge; no DIFF cells.
