# P180 w4-llama-ngpt blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P180-w4-llama-ngpt-sol.txt` |
| R2 | astra | `results/pro_answers/P180-w4-llama-ngpt-astra.txt` |
| R3 | engine | `results/pro_answers/P180-w4-llama-ngpt-engine.txt` |

## Conversions applied

- **R1 (sol):** residual multiplier α_L = 1/L on both branch outputs (= the outputs of `wo` and `w2`). Converted only those
  two rows: σ × L^-1, η × L^-1, ε × L (ε added to √v̂). Raw (σ n^-1/2, η n^-1, ε n^-1 L^-1) → canonical (σ n^-1/2 L^-1,
  η n^-1 L^-1, ε n^-1). Exact reparametrisation W = L^-1 W_B, column renorm included (argument in `P180_w4-llama-ngpt_cells.md`
  §1; numerical check `C:/blind/p180-normaliser-w4-llama-ngpt/check_exit_mult.py`, max diff 0.0). No other row changes.
- **R2 (astra):** the same multiplier r_L = 1/L, the same placement, the same conversion, the same raw and canonical values.
- **R3 (engine):** none. Gauge μ = 1 with no multiplier, ε added to √v̂, lr on the raw step before renorm.
- Canonical cells were produced by a script that holds each source's raw table separately and applies the conversion
  (`gen_p180_ngpt.py` in this session's scratchpad), so the AGREE flags compare independently transcribed values.

## Extraction ambiguities and readings

- R3 prints only `blocks.0.*` (its base build has L = 1, one block). Read as the rule for every block index (`blocks.*`);
  R1 and R2 give `blocks.*` directly.
- R3's init `1` on `tok.weight` (a random table) = order-one entries, the source's N(0,1); on the three RMSNorm gains = their
  constant ones init (`const Θ(1)`).
- R3 prints `tok.weight` as `n256 x f50304` (its own orientation; PyTorch shape is (50304, n)). Its "row sphere ... side out"
  for `tok.weight`, `wo`, `w2` is read as the length-n output vector per token / per input unit, i.e. the rows of
  `tok.weight` and the columns of `wo`, `w2`; "side in" for `wq`, `wk`, `wv`, `w1`, `w3`, `out.weight` = rows of length n.
  This matches the question's assignment. All 2-D weights are listed as Adam on a sphere with raw steps; the three gains as
  plain Adam(W).
- R3's `wd` `-` on the sphere weights and `1` on the gains; R1's "0 fixed", R2's "Off" on the sphere weights → `N/A (no decay)`.
  R1 adds: a tuned zero gain decay stays zero; for nonzero decay, constant λ (ηλ fixed at a constant gain lr). R2: constant
  λ, and zero decay also admissible.
- R1 and R2 give β exponents (0,0) for every tensor; R3 `1` in both 1 − β columns. All → `1`.
- R1 and R2 tables merge rows (R2: `wq`/`wk`, `w1`/`w3`, the two block gains); expanded with the same values.
- R1 and R2 give `out.weight` σ (−1, 0) as a change to the source init (R1: σ = 1/√(3·256) · 256/n; R2: multiply the
  default head by √(256/n)). R3 also gives n^-1. All three keep the source init elsewhere (in R1/R2's own gauge for `wo`/`w2`).

## Qualifications in prose (not cells; recorded for completeness)

- R2: if only an order-one aggregate learned response is required, depth is underdetermined: r_L = L^-α with ½ ≤ α < 1 is
  also admissible, with vanishing local feature steps. Its table commits to α = 1 (order-one local branch learning).
  R1 derives α_L ≍ 1/L from the same local-learning criterion and gives no alternative.
- R1 and R2: ε is not unique; any ε = o(gradient scale) has the same leading behaviour, and a fixed absolute ε gives a
  non-monomial lr crossover η ≍ η_table(1 + ε/g). Tables use ε ∝ gradient scale.
- R1 and R2: larger raw lrs on `tok.weight` / `out.weight` can still give order-one feature changes by saturating the
  renorm, at the cost of lr sensitivity; tables keep a finite rotation (η/σ = Θ(1)).
- R1 and R2: zero query/key gradient at the first causal position and for constant-token batches (nondegeneracy caveat).
- R3's `stated:` list (assumptions) is not converted to cells.

## Not convertible / not comparable

None. Every cell of every answer mapped to the canonical gauge; all 96 cells (12 rows × 8 columns) AGREE.
