# P180 w4-vit-muon blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P180-w4-vit-muon-astra.txt` |
| R2 | sol | `results/pro_answers/P180-w4-vit-muon-sol.txt` |
| R3 | engine | `results/pro_answers/P180-w4-vit-muon-engine.txt` |

## Conversions applied

- **R1 (astra):** residual multiplier s = L^-1 on `self.proj(y)` and `self.fc2(...)` before each residual add (bias included,
  since the multiplier is on the affine output). Converted only `blocks.*.{proj,fc2}.{weight,bias}`: σ × L^-1, η × L^-1,
  Adam ε × L (outside root), NS ε × L, λ × L. Exact reparametrisation W = s W_B, b = s b_B (argument in `P180_w4-vit-muon_cells.md`
  §Conversion rules 1). Everything else unchanged.
- **R2 (sol):** the same multiplier ("each complete residual branch by 1/L ... scales both the weight and bias contributions of
  `proj` and `fc2`"); the same conversion on the same eight rows×quantities.
- **R3 (engine):** none. Already μ = 1 with no branch multiplier, ε added to √v̂ (no conversion, per the brief), decoupled decay
  with ηλ the shrink, lr on the question's U (its per-parameter block: `muon_rms / UnitRMS(... gamma=0.2, by='shape')`, Nesterov,
  momentum 0.95, Newton–Schulz, on exactly the four `blocks.0.{qkv,proj,fc1,fc2}.weight`; `adam` on the other 15).
- Numerical check of rule 1: `C:/blind/p180-normaliser-w4-vit-muon/check_branch_map.py` (numpy, Python 3.14; torch is not
  installed on this machine, so a toy residual block rather than the ViT). Max differences 0.0 for the interior Muon matrix,
  the exit Muon matrix and the exit AdamW bias over 6 steps at s = 1/4 with ε large enough to matter; negative control (ε not
  rescaled) differs (1.1e-4, 1.4e-2).
- No shape-factor conversion: R1 ("gains a factor √n from Muon's explicit multiplier") and R2 ("The specified
  0.2√max(fan_out, fan_in) contributes another √n") both use the question's U.

## Extraction ambiguities and readings

- R3 prints only `blocks.0.*` (reference L = 1); read as the rule for every block index (`blocks.*`), consistent with R1/R2's
  wildcard rows.
- R3 init "1" read per the brief: on LayerNorm weights → `const Θ(1)`; on random tensors (`patch_embed.*`, `pos_embed.weight`,
  `blocks.*.qkv.bias`, `blocks.*.fc1.bias`, `head.bias`) → order-one entries, std exponent 0. Its `proj.bias` / `fc2.bias`
  init `L^-1` read as std ∝ L^-1 with no width exponent. "0" on LayerNorm biases → zero init. The DIFF on the five block/head
  biases is exactly R3's width exponent 0 vs R1/R2's −1/2 (source default 1/√fan_in kept); R1/R2 explicitly say the bias
  exponent is a non-unique choice.
- R1/R2 give no σ for LayerNorm parameters beyond "0 std, value 1/0" ("starts at 1/0"); mapped to `const Θ(1)` / `0`.
- R1's table has no μ column; its text says every parameter μ = 1 plus the branch multiplier. After conversion μ = 1 for all.
- β: R1 "Keep ... all optimizer β values ... fixed"; R2 "(β1, β2) = (0.9, 0.95) and Muon's ... 0.95 fixed. All momentum
  exponents are (0,0)"; R3 prints `1` in both β columns for every row, including Muon rows. Muon rows' 1 − β2 set to `N/A` for
  all three (no second moment in the question's Muon); R3's printed `1` there is read as "nothing to scale". 1 − β1 on Muon
  rows = Muon momentum, `1` for all.
- Muon-row ε: R1's and R2's ε column for the Muon rows is the Newton–Schulz normaliser (R1: "ε_Muon ∝ 1/L preserves the
  normalized singular-value scales"; R2: "its input normalization floor is O(1/L)"); R3's per the brief. All labelled `NS:`.
- R1/R2 both state λ is undetermined by stability/feature learning and give ηλ-fixed values; recorded as given (agreeing
  cells, qualifier noted in the cells file).
- R1/R2's key-slice remark on `qkv.bias` (zero gradient) does not change any cell; the row is not split since every answer gives
  the whole tensor one rule.
- R3's `stated:` list is assumptions, not cells; not compared. Its "inits held on joint rays" entry names the bias tensors among
  others but gives no bias-specific reason, so the cells file says R3 gives no reason specific to the bias-init cells.

## Not convertible / not comparable

None. Every cell of every answer mapped to the canonical gauge; no `n/c` cells. The four Muon-row 1 − β2 cells are `N/A` for all
three answers (quantity absent), counted separately from AGREE.
