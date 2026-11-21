# P170-scores blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P170-scores-astra.txt` |
| R2 | sol | `results/pro_answers/P170-scores-sol.txt` |
| R3 | engine | `results/pro_answers/P170-scores-engine.txt` |

## Conversions applied

None beyond notation, for any source.

- **R1 (astra):** tables give exponents; p → n^p. μ = 1 everywhere, no branch multiplier, ε added to √v̂ ("Scaling
  outside-the-root ε like √v̂"), ηλ fixed. Betas not in the tables; prose "Both betas have exponent 0" → `1`; SGD "momentum
  coefficient stays 0.9, exponent 0" → `1`. No ε column in Table 2 ("SGD has no ε") → `N/A`. `sink` "Exactly zero" → `0`.
- **R2 (sol):** same notation; β column "0, 0" split into 1−β1 = `1`, 1−β2 = `1`; SGD momentum exponent 0 → `1`; ε "—" → `N/A`.
  ε convention: ε(n) = r^g ε(256), added to √v̂ (its denominator formula `C + ε/r^g` compares ε with √v̂), so no conversion.
- **R3 (engine):** `n^(-1/2)` → `n^-1/2`. ε added to √v̂ (brief; consistent with ε = 1 on `out.weight`, gradient Θ(1)). Its
  SGD table's `1-beta2` column prints `1`; the question's SGD has no β2, so read `N/A` (same treatment as its `-` ε). Its
  `1-beta1` column in the SGD table is read as the heavy-ball momentum β (fixed, `1`).

## Extraction ambiguities and readings

- R3 init `1` on `tok.weight` and `rel.weight`: both are random N(0, 1) embeddings, so read as order-one random entries
  (exponent 0), matching R1/R2's `0` exponent. R3 init `0` on `sink`: zero init, matching "Exactly zero".
- R3 prints `rel.weight` / `sink` before `o.weight` (op order); rows were re-ordered to `named_parameters()` order
  (`tok, q, k, v, o, out, rel|sink`).
- R3 has no "--- optimizer per parameter" block; every parameter is on the table's optimizer in all three sources, as the
  question assigns (no scope deviation).
- R2's prose admits alternatives not in its table: a smaller positive readout init under Adam; other ε laws with η exponent
  u + max(0, e − g); zero or vanishing decay. The table values were used (prose is not a correction). R1 similarly notes zero
  ε / decay are stability-compatible; table used.
- R1's prose rules (SGD hidden lr 1, Adam n^-1; tok lr n SGD, 1 Adam; readout n^-1) and R2's formula (SGD η exponent u − g)
  reproduce their tables exactly; no table/prose conflict in either.
- R3's `stated:` lists are assumptions, not cells (summarised neutrally as DIFF-list item 3).

## Table T tag → R3 traced tensor (Table 1 / AdamW block; forward | gradient | change)

| network | tag | expression | R3 traced tensor | R3 values |
|---|---|---|---|---|
| ProbeScoreBias | [t1] | q (split, transposed) | `view` (reshape of `q.weight` output) | 1 \| n^-1 \| 1 |
| ProbeScoreBias | [t2] | k | `view_1` | 1 \| n^-1 \| 1 |
| ProbeScoreBias | [t3] | v | `view_2` | 1 \| n^-1 \| 1 |
| ProbeScoreBias | [t4] | scores = q k^T / √32 | `matmul` (contract; the 1/√32 constant is absorbed) | 1 \| n^-1 \| 1 |
| ProbeScoreBias | [t5] | biased = scores + bias | `add` (score_bias [rel.weight]) | 1 \| n^-1 \| 1 |
| ProbeScoreBias | [t6] | y = softmax(biased) @ v | `matmul_1` (attend) | 1 \| n^-1 \| 1 |
| ProbeSink | [t1]–[t3] | q, k, v | `view`, `view_1`, `view_2` | 1 \| n^-1 \| 1 each |
| ProbeSink | [t4] | scores | `matmul` | 1 \| n^-1 \| 1 |
| ProbeSink | [t5] | probs = sink_softmax(...) | `sink_softmax` | 1 \| n^-1 \| 1 |
| ProbeSink | [t6] | y = probs @ v | `matmul_1` | 1 \| n^-1 \| 1 |
| ProbeRope | [t1], [t2] | q, k before rotary | `view`, `view_1` | 1 \| n^-1 \| 1 each |
| ProbeRope | [t3], [t4] | rotary(q), rotary(k) | `rotary`, `rotary_1` | 1 \| n^-1 \| 1 each |
| ProbeRope | [t5] | attention output before merge | `scaled_dot_product_attention` (attend output; the next `reshape` is the merge) | 1 \| n^-1 \| 1 |

The transposes `.transpose(1, 2)` are not separate traced ops; a transpose does not change entry RMS, so `view*` stands for the
transposed tensors. R3 also traces the fused SDPA's internal scores/probs (`scaled_dot_product_attention_scores` / `_probs`,
both 1 | n^-1 | 1), which carry no tag. Every tag has a traced tensor: no Table T cell is `n/c`.

## Not convertible / not comparable

Nothing. All 331 cells (Table 1: 140, Table 2: 140, Table T: 51) are comparable and agree.
