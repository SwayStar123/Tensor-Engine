F200-C09 | DONE | one over-sized eps (stated, not refused) on shipped GPT-2; BERT refused; respellings agree or refuse

Master bbf02df, torch 2.14.1+cpu, transformers 5.20.2, verified core built (`tools/build_core.py`, elan v4.34.1).
Path: `trace -> derive_for(ADAM) -> parameterize`, widths (8, 16), CROSS_ENTROPY. Wall: ~20 min.
Without the core every model is refused (`verified core unavailable`), as documented.

## Outcomes (`probe.py`, `logs/`)

| model | shipped config (default dropout) | dropout 0 |
|---|---|---|
| BERT (classification, MLM) | refused: `buffered_token_type_ids_1: gather reads a fixed table selected by runtime extents` | same |
| BERT, token types passed | refused: `embeddings: a parameter table read at a fixed index table ... enters the network only added to attention scores` (the reason misdescribes an absolute position table added to the stream; over-refusal, sound) | same |
| GPT-2 | answered (F1) | answered |
| T5 | refused: `graph check output differs (max abs difference 1.17)` | answered |
| ViT | answered (default dropout is 0) | answered |
| Llama | answered (default dropout is 0) | answered |

Attention-probability dropout alone (`dropout.py`: GPT-2 `attn_pdrop`, Llama `attention_dropout`, ViT
`attention_probs_dropout_prob` = 0.1) is refused by the graph check (difference ~1e-2); GPT-2 with all three default
dropouts passes it. Over-refusal with an unhelpful reason, not a soundness issue.

## Respellings (`compare.py`): no wrong coefficient

Each checked equal to the shipped model on the example first. Same table (0 differences): GPT-2 Conv1D and
nn.Linear as matmul, manual LayerNorm (GPT-2, ViT), ViT eager attention, Llama `x * sigmoid(x)` SiLU and matmul
linears. Refused: eager attention with an additive causal mask (GPT-2, Llama), erf-spelled GELU, unfold + matmul
patch embedding, einsum linear. Residual and hidden dropout change no coefficient (GPT-2, ViT).

## F1: eps sized above certified slice gradients once one reading is underived (GPT-2 as shipped)

    python fleet/C09/probe.py shipped gpt2      # c_attn.weight eps n^(-3/4)
    python fleet/C09/probe.py nodrop gpt2       # c_attn.weight eps n^(-5/4)
    python fleet/C09/eps_readings.py            # the readings behind both
    python fleet/C09/slice_gradients.py shipped # 3 seeds, widths 32..512

- Got: with GPT-2's default dropouts (0.1, fixed rate: an O(1) change) the fused `c_attn.weight` renders eps
  n^(-3/4); every other coefficient is unchanged. The derivation's own readings still hold the query / key slices'
  gradient at n^(-5/4), certified (`upper=False`). Only the generic `eps-damped onset` premise is added.
- Expected: n^(-5/4), the dropout-free table's value and the smallest reading (`size_eps`'s own rule).
- Measured (engine setup, first step, 3 seeds): query third -1.32 +- 0.02, key third -1.31 +- 0.03, value third
  -0.72 +- 0.04 (dropout-free: -1.28, -1.28, -0.72). The rendered eps outgrows the query / key gradient by n^(1/2),
  so their Adam step is damped by that factor along width.
- Cause: the attention dropout leaves a read unknown, so the whole-parameter `proven_grad` reading is None
  (`solve.py:4133`); `eps_readings` then derives no size (`solve.py:4194-4195`) and the transform reads
  `eps_gradient=None` as the whole-matrix gradient, the largest reading (`calculus.py:3639`).
- General fix: where a reading is None, size eps at the smallest derived reading (keeping the premise), or render
  eps undetermined; never above a certified reading. Separately, a fixed-rate dropout on a softmax's rows should pass
  position reads through unchanged (`unproven_edges`, `solve.py:1569`).
- Severity: stated, not silent: `ln_1.weight`, `ln_1.bias` take the same fallback with no change of value.

## Not done

`validate.verify` was not run (time); the width row above is a direct first-step measurement on the engine's setup.
The suite was not run (no engine edits).
