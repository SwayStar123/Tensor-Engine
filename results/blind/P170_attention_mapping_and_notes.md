# P170-attention blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P170-attention-astra.txt` |
| R2 | engine | `results/pro_answers/P170-attention-engine.txt` |
| R3 | sol | `results/pro_answers/P170-attention-sol.txt` |

Cells were parsed mechanically from each file's tables (markdown exponents for R1/R3, printed monomials and the AdamW
`--- tensor scales` block for R2) by `C:/blind/p170-normaliser-attention/gen.py`, normalised there and compared: 294
cells, 0 DIFF. The script asserts every source lists exactly the six parameters and the tags in source order.

## Conversions applied

- **R1 (astra):** none. μ exponent 0 everywhere, ε outside the root ("√v̂ has the units and width exponent of G"), λ = −η
  (ηλ fixed). AdamW table has no β column: prose "Both Adam coefficients have exponent 0 throughout" → `1`. SGD table has
  no ε column: "ε is irrelevant for every row" → `N/A`; "Momentum has exponent 0 throughout" → `1`.
- **R2 (engine):** none. ε added to √v̂ (per brief), multiplier column all `1`, decoupled decay. No "optimizer per
  parameter" block is printed; every parameter is on its table's optimizer, as the question assigns.
- **R3 (sol):** none. Same conventions as R1 (ε scaled by the gradient's scale; λ = −η). Its single "β1, β2" column (0) →
  `1` for both 1 − β1 and 1 − β2; SGD ε "Irrelevant" → `N/A`, momentum 0 → `1`.

## Extraction ambiguities and readings

- R2 init `1` on `tok.weight` (N(0, 1) default, random): order-one entries, σ exponent 0; matches R1/R3 (0, "keep the
  embedding at its source default"). No constant-init or zero-init parameter exists in these networks.
- `out.weight` init: R1/R3 tables −1, prose "uniform on [−16/n, 16/n]" (std 16/(√3 n)); R2 `n^-1`. Consistent.
- SGD 1 − β2: R2 prints `1` in its `1-beta2` column of the SGD table (SGD has no second coefficient); R1/R3 give none.
  Recorded `N/A` for all three (a literal `1` would also agree). R2's SGD `1-beta1` read as 1 − β for heavy-ball β.
- R3's non-monomial η formula for a fixed ε is an alternative in prose, not a correction; its monomial table was used.
- R1 and R3 both say ProbeCausal/ProbeWindow query 0 has an exactly zero [t1] gradient; the tables still give the typical
  RMS exponent −1 (on data with active gradients). Recorded as a qualification, not a cell. R2's trace gives typical RMS
  as well.
- R2 `stated:` lists summarised neutrally in the cells file. Left out as identifying: "traced power laws along width"
  (exponents read from builds at several widths), internal claim / proof names, references to sign-like optimizers and to
  other prompts. The neutral summary keeps only content that bears on this model (head averaging, spread attention,
  readout coherence, dense support, use-sum noncancellation, CLT backward, alignment, contraction moments).

## Table T tag → traced tensor (R2, AdamW `--- tensor scales` block)

| network | tag | expression | traced op line | traced tensor | forward / gradient / change |
|---|---|---|---|---|---|
| ProbeAttention | [t1] | `q = self.split(self.q(x))` | `reshape: q.weight -> view` | `view` | 1 / n^-1 / 1 |
| ProbeAttention | [t2] | `k = self.split(self.k(x))` | `reshape: k.weight -> view_1` | `view_1` | 1 / n^-1 / 1 |
| ProbeAttention | [t3] | `v = self.split(self.v(x))` | `reshape: v.weight -> view_2` | `view_2` | 1 / n^-1 / 1 |
| ProbeAttention | [t4] | `scores = q @ k.transpose(-2, -1) / math.sqrt(HEAD)` | `contract: view, view_1 -> matmul` | `matmul` | 1 / n^-1 / 1 |
| ProbeAttention | [t5] | `probs = scores.softmax(dim=-1)` | `softmax: matmul -> softmax` | `softmax` | 1 / n^-1 / 1 |
| ProbeAttention | [t6] | `y = probs @ v` | `attend: softmax, view_2 -> matmul_1` | `matmul_1` | 1 / n^-1 / 1 |
| ProbeCausal | [t1]–[t3] | q, k, v splits | as ProbeAttention | `view`, `view_1`, `view_2` | 1 / n^-1 / 1 each |
| ProbeCausal | [t4] | `y = F.scaled_dot_product_attention(q, k, v, is_causal=True)` | `attend: ..._probs, view_2 -> scaled_dot_product_attention` | `scaled_dot_product_attention` | 1 / n^-1 / 1 |
| ProbeWindow | [t1]–[t3] | q, k, v splits | as ProbeAttention | `view`, `view_1`, `view_2` | 1 / n^-1 / 1 each |
| ProbeWindow | [t4] | `y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.visible)` | `attend: ..._probs, view_2 -> scaled_dot_product_attention` | `scaled_dot_product_attention` | 1 / n^-1 / 1 |

- [t1]–[t3] mark the split (`view`) tensors, not the pre-split linear outputs; both have identical exponents in R2's trace.
- ProbeAttention [t4]: R2's trace has no separate division op; the `contract` output `matmul`, consumed directly by the
  softmax, is read as the scaled scores. The fixed 1/√32 carries no n exponent, so either reading gives the same cells.
- The fused-kernel tags ([t4] of ProbeCausal / ProbeWindow) mark the kernel's output, which R2 traces as the `attend`
  output; its internal scores / mask / probs tensors have no tag. No Table T cell is `n/c`.
- R2's SGD tensor blocks (identical numbers) were not used, per brief.

## Not convertible / not comparable

None.
