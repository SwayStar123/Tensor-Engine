# P180 w4-llama-hyperp blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P180-w4-llama-hyperp-astra.txt` |
| R2 | engine | `results/pro_answers/P180-w4-llama-hyperp-engine.txt` |
| R3 | sol | `results/pro_answers/P180-w4-llama-hyperp-sol.txt` |

## Conversions applied

- **R1 (astra):** residual-branch multiplier 1/L "immediately before its addition" on both branches. Converted only
  `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight` (the matrices whose outputs are the branch outputs): σ × L^-1,
  NS ε × L (L^-1 → 1), η unchanged (relative sphere step), λ unchanged (N/A). Exact reparametrisation W = L^-1 W_B
  (argument in `P180_w4-llama-hyperp_cells.md` §1). No other row changes.
- **R3 (sol):** the same 1/L branch multiplier, the same conversion on the same two rows. Its table groups rows
  (`wq`+`wk`, `wv`+`wo`, `w1`+`w3`); expanded to one row each.
- **R2 (engine):** none. μ = 1, no branch multiplier; ε added to √v̂ (question convention); NS ε kept raw (`NS:`);
  axis names rewritten (width → n, depth → L).

## Extraction ambiguities and readings

- R2 prints only `blocks.0.*` (the trace's base depth is L = 1, with depth traced at 1 and 2). Read as the rule for every
  block index (its depth exponents are explicit in the cells), so all `blocks.*` wildcards hold for all three answers.
- R2 init `1`: on the RMSNorm gains (constant ones init) read as `const Θ(1)`; on `tok.weight` (random normal init) read
  as order-one random entries, `1`. R1 "ones" and R3 "1 fixed" (both stating std exactly zero) → `const Θ(1)`.
- R2 prints a `1-beta2` value `1` on the seven Muon rows, whose update has a single momentum β and no β2. Read as `N/A`;
  R1 ("all momentum and Adam β coefficients (0,0)") and R3 ("0.95 fixed") likewise give one coefficient. Its `1-beta1`
  on those rows is read as 1 − momentum β.
- R2 decay `-` on the eight sphere parameters, R1 "none", R3 "None" → `N/A` (the question gives them no decay).
- R3 decay "(0,0) if retained" on tok/gains → `1`; R3's prose adds that feature maximality leaves the decay strength
  undetermined (λ = 0 included) and keeps ηλ if a decay is kept. R1: "keeping the tuned λ fixed transfers that shrink.
  Zero decay also transfers." R2: `1`. Agree on the cell.
- Muon normalisation ε: R1 and R3 both give (0,−1) in their gauge with the caveat "irrelevant for an exact polar factor;
  (0,−1) for the finite Newton–Schulz iteration" (R1 adds that zero also works on nonzero gradients; R3 that a negligible
  ε is irrelevant and a dominant one keeps the step powers). Taken as their value; comparable to R2's `NS:` column, which
  is the same quantity (ε added to ‖N‖_F). Not marked n/c.
- R3 describes its Adam ε as "preserving its ratio to the second-moment scale"; its values (readout 1, embedding n^-1,
  block gains n^-1 L^-1 against stated gradient entries 1, n^-1, (nL)^-1) are at the gradient-entry scale, i.e. added to
  √v̂. Read as the question's convention; no halving.
- R2's per-parameter update list labels `wk`, `wv` with rank "full" and the other five Muon matrices with rank "one";
  read as "rank growing with n" vs "rank of order one". This is the reason quoted for DIFF #1 (with its `rank reading`
  and `full_rank_gradient` stated assumptions). R2's gain rows are labelled `fixed_adam` (a fixed-memory class); the update
  is still (c) AdamW with decay, matching the question.
- R1's "finite-width correction" remark (rank, singular values and projections change between reference and wider
  models; not a universal monomial) is a caveat on the asymptotic table, not a cell; quoted in DIFF #1.
- R3's general remark (branch multiplier L^-α gives a raw-update depth budget L^(α−1)) does not change its table (α = 1).
- R1/R3 init of `wo`/`w2` in their gauge is the source fan-in default (std ∝ n^-1/2); canonical n^-1/2 L^-1 after §1.
- Both R1 and R3 state the out.weight init should change to std ∝ 1/n (anchored at the reference); R2 gives n^-1. Agree.

## Not convertible / not comparable

- None. Every cell of every answer mapped to the canonical gauge; the only reparametrisation needed (R1, R3) is a
  multiplier on a single matrix's output, exact for the sphere-Muon update.
- R2's assumption list (`stated:`) and R1/R3's assumption lists are not cells and are not compared.

## Counts

12 rows × 8 quantities = 96 cells: 94 AGREE, 2 DIFF (η of `wk`, `wv`), 0 n/c. R1 and R3 agree on every cell.
