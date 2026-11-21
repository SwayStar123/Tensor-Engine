# P180 w4-lora blind scoring: mapping and extraction notes (not for the blind referee)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P180-w4-lora-sol.txt` |
| R2 | astra | `results/pro_answers/P180-w4-lora-astra.txt` |
| R3 | engine | `results/pro_answers/P180-w4-lora-engine.txt` |

## Conversions applied

None, for any source. Checked per source:

- **R1 (sol):** μ = 1 stated ("Use μ = 1 for every parameter"); depth factor s = 1/L put into the stored base `c_proj` /
  `c_out` weights and biases at pretraining, and into the terminal `B` lr in fine-tuning (no forward multiplier). ε
  "outside the square root" (table caption). λ = −η exponent in every row. Pairs (p, q) = n^p L^q relative to n = 64,
  L = 1. Its 1/L vs 1/(2L) remark is a constant.
- **R2 (astra):** μ = 1 ("There is no additional multiplier in `forward`"); "stored-weight gauge", s absorbed into the
  stored `c_proj` / `c_out` and biases. ε "outside the square root" (assumptions). λ = −η exponent. Pairs (a, b) =
  (n/64)^a L^b.
- **R3 (engine):** multiplier column all `1`; ε added to √v̂ by its format (question's convention); decoupled λ with ηλ;
  λ = −η exponent in every row. Its "L^-1 n^(-3/2)" rewritten `n^-3/2 L^-1`. Only the AdamW table (`ADAMW_ADAPTERS`);
  `axes: None` = width and depth only, matching the question.

## Extraction ambiguities and readings

- **Rows.** The question asks for rows only for the adapters; scored tables have the 8 adapter matrices. R3 also prints
  the 17 frozen rows (init and multiplier only, `-` for every step quantity); R1/R2 describe the pretraining run in
  prose. Those inits went to the unscored context table.
- **R3 block index.** R3's base build is L = 1, so it prints only `h.0.*`; its rules are monomials in L, read as `h.*`.
  R1/R2 use `h.*` wildcards.
- **R3 `A.weight` init `n^-1`.** A random tensor (source: Kaiming uniform, std 1/√(3 d_in) ∝ n^-1/2); read as an
  independent random init rescaled to entry std n^-1. R3 gives no data-dependent init.
- **R1 `A.weight` init.** R1's table uses its "activation-based rule" (A rows = calibration activations h_k / d_in, "up
  to a fixed reference-scale constant"), entry std Θ(1/n). Recorded `n^-1 (data-dependent)`. Its iid n^-1 alternative is
  prose only, with the stated consequence that ε_B be smaller by n^-1/2 (then R1 = R2 = R3 on every cell).
- **R2 `A.weight` init.** Table: independent centred uniform, n^-1 (Kaiming × √(64/n)). Its data-dependent alternative
  (A_0 = C X / d_in) is prose only, with ε_B (−1,−1) inner and (−1,0) terminal (then R2 = R1 on every cell). Table used,
  as the prose is an alternative, not a correction.
- **Init σ DIFF classification.** The std exponent agrees (n^-1) in all three; the 4 `A` init cells are marked DIFF
  because the question asks what the init should be and the laws differ (data-aligned vs independent), which is also
  what drives the ε_B DIFF. A referee who scores exponents only would count them AGREE.
- **β.** R1 table (0,0) "for both β1 and β2"; R2 "Keep β1 = 0.9 and β2 = 0.95 for every group"; R3 columns `1`. All `1`.
- **R2's "Table 2"** is a table of gradient scales (at init vs once both factors are active), not an optimizer table; not
  a cell source. Used only to confirm its ε_B reading (ε at the init-step gradient scale).
- **Context table readings.**
  - R3 `c_attn` / `c_fc` `base.bias` init `1`: the source's default bias init is random (uniform ±1/√d_in), so per the
    brief's rule `1` on a random tensor = order-one entries (n^0). R3 `c_proj` / `c_out` `base.bias` `L^-1` likewise.
  - R1 biases: "The default linear bias initialization can be retained with the terminal depth factor applied" read as
    n^-1/2 (inner) and n^-1/2 L^-1 (terminal), stated as sufficient rather than required. Hence the 4 context DIFFs
    (n^-1/2 vs 1); R2 only says s is absorbed into the terminal biases.
  - R1 `lm_head`: "stored initialization ... independent initial contribution to the logits is O(n^-1/2)" read as entry
    std n^-1 (√n · σ = n^-1/2 with order-one inputs); "O" is an upper bound, so this is an inference.
  - R2 `lm_head`: "The untied μP readout has entry scale 1/n" read as init std n^-1.
  - R1 embeddings "Unit-scale" → 1; LayerNorm "default" → weight const Θ(1), bias 0. R2 states none of these (only
    "residual and normalized features have order-one RMS").
  - R3 LayerNorm weights `1` (constant init) → const Θ(1); biases `0`.

## Not convertible / not comparable

- Nothing was not convertible. No scored cell is n/c.
- R3's assumption list (`stated:`) has no counterpart cells; two of its entries ("exact zero products", "eps below the
  trained gradient") were paraphrased neutrally in DIFF #1 and #2 of the cells file, alongside R1's and R2's own reasons.
- R1/R2's pretraining step-size prose (base AdamW lr 1/n hidden, s/n terminal, etc.) is not asked for and not tabulated.
