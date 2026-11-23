# Referee cells: case t5

Exponents are per axis: width n (base 32) and depth L (base 1, the block count of each stack). Coefficients: init_std, lr, eps, wd (AdamW, `P <- P*(1 - lr*wd)`). Cells to judge are marked **DISPUTED**; the other rows are context where both claims coincide or are each other's listed alternatives.

## Linked group 1: width exponents of the tied embedding/head, the final decoder norm gain, and every residual-writing matrix (o, ff.wo)

- A states that shared.weight's width init exponent has no alternative given the fixed head_scale.
- B states that on the width axis the exponents of shared.weight and decoder.final_norm.weight (the family also involves the o / ff.wo inits) lie in a one-parameter exchange family, and gives one member of it.

| cell id | A | B | |
|---|---|---|---|
| `shared.weight:init_std:width` | -1/2 | 0 | **DISPUTED** |
| `shared.weight:init_std:depth` | 0 | 0 |  |
| `shared.weight:lr:width` | -1/2 | 0 | **DISPUTED** |
| `shared.weight:lr:depth` | 0 | 0 |  |
| `shared.weight:eps:width` | -1/2 | -1 | **DISPUTED** |
| `shared.weight:eps:depth` | 0 | 0 |  |
| `shared.weight:wd:width` | 1/2 | 0 | **DISPUTED** |
| `shared.weight:wd:depth` | 0 | 0 |  |
| `decoder.final_norm.weight:init_std:width` | 0 (constant init kept) | -1/2 | **DISPUTED** |
| `decoder.final_norm.weight:init_std:depth` | 0 (constant init kept) | 0 (constant init kept) |  |
| `decoder.final_norm.weight:lr:width` | 0 | -1/2 | **DISPUTED** |
| `decoder.final_norm.weight:lr:depth` | 0 | 0 |  |
| `decoder.final_norm.weight:eps:width` | -1 | -1/2 | **DISPUTED** |
| `decoder.final_norm.weight:eps:depth` | 0 | 0 |  |
| `decoder.final_norm.weight:wd:width` | 0 | 1/2 | **DISPUTED** |
| `decoder.final_norm.weight:wd:depth` | 0 | 0 |  |
| `encoder.blocks.*.attn.o.weight:init_std:width` | -1 | -1/2 | **DISPUTED** |
| `encoder.blocks.*.attn.o.weight:init_std:depth` | -1 | -1 |  |
| `encoder.blocks.*.attn.o.weight:lr:width` | -3/2 | -1 | **DISPUTED** |
| `encoder.blocks.*.attn.o.weight:lr:depth` | -1 | -1 |  |
| `encoder.blocks.*.attn.o.weight:eps:width` | -1/2 | -1 | **DISPUTED** |
| `encoder.blocks.*.attn.o.weight:eps:depth` | 0 | -1/2 |  |
| `encoder.blocks.*.attn.o.weight:wd:width` | 3/2 | 1 | **DISPUTED** |
| `encoder.blocks.*.attn.o.weight:wd:depth` | 1 | 1 |  |
| `encoder.blocks.*.ff.wo.weight:init_std:width` | -1 | -1/2 | **DISPUTED** |
| `encoder.blocks.*.ff.wo.weight:init_std:depth` | -1 | -1 |  |
| `encoder.blocks.*.ff.wo.weight:lr:width` | -3/2 | -1 | **DISPUTED** |
| `encoder.blocks.*.ff.wo.weight:lr:depth` | -1 | -1 |  |
| `encoder.blocks.*.ff.wo.weight:eps:width` | -1/2 | -1 | **DISPUTED** |
| `encoder.blocks.*.ff.wo.weight:eps:depth` | 0 | -1/2 |  |
| `encoder.blocks.*.ff.wo.weight:wd:width` | 3/2 | 1 | **DISPUTED** |
| `encoder.blocks.*.ff.wo.weight:wd:depth` | 1 | 1 |  |
| `decoder.blocks.*.self_attn.o.weight:init_std:width` | -1 | -1/2 | **DISPUTED** |
| `decoder.blocks.*.self_attn.o.weight:init_std:depth` | -1 | -1 |  |
| `decoder.blocks.*.self_attn.o.weight:lr:width` | -3/2 | -1 | **DISPUTED** |
| `decoder.blocks.*.self_attn.o.weight:lr:depth` | -1 | -1 |  |
| `decoder.blocks.*.self_attn.o.weight:eps:width` | -1/2 | -1 | **DISPUTED** |
| `decoder.blocks.*.self_attn.o.weight:eps:depth` | 0 | 0 |  |
| `decoder.blocks.*.self_attn.o.weight:wd:width` | 3/2 | 1 | **DISPUTED** |
| `decoder.blocks.*.self_attn.o.weight:wd:depth` | 1 | 1 |  |
| `decoder.blocks.*.cross_attn.o.weight:init_std:width` | -1 | -1/2 | **DISPUTED** |
| `decoder.blocks.*.cross_attn.o.weight:init_std:depth` | -1 | -1 |  |
| `decoder.blocks.*.cross_attn.o.weight:lr:width` | -3/2 | -1 | **DISPUTED** |
| `decoder.blocks.*.cross_attn.o.weight:lr:depth` | -1 | -1 |  |
| `decoder.blocks.*.cross_attn.o.weight:eps:width` | -1/2 | -1 | **DISPUTED** |
| `decoder.blocks.*.cross_attn.o.weight:eps:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn.o.weight:wd:width` | 3/2 | 1 | **DISPUTED** |
| `decoder.blocks.*.cross_attn.o.weight:wd:depth` | 1 | 1 |  |
| `decoder.blocks.*.ff.wo.weight:init_std:width` | -1 | -1/2 | **DISPUTED** |
| `decoder.blocks.*.ff.wo.weight:init_std:depth` | -1 | -1 |  |
| `decoder.blocks.*.ff.wo.weight:lr:width` | -3/2 | -1 | **DISPUTED** |
| `decoder.blocks.*.ff.wo.weight:lr:depth` | -1 | -1 |  |
| `decoder.blocks.*.ff.wo.weight:eps:width` | -1/2 | -1 | **DISPUTED** |
| `decoder.blocks.*.ff.wo.weight:eps:depth` | 0 | 0 |  |
| `decoder.blocks.*.ff.wo.weight:wd:width` | 3/2 | 1 | **DISPUTED** |
| `decoder.blocks.*.ff.wo.weight:wd:depth` | 1 | 1 |  |

## Linked group 2: width exponents of the decoder cross-attention norm gain and cross-attention q / k

- A states that the q / k width split is open (q coords n^-a, k coords n^-(1-a), a in [0,1]; q eps width a-1, k eps width -a, both eps depth -1) and gives the member a=1/2; it also states q / k eps width is -1 at initialisation and -1/2 after training, and gives -1/2.
- B states that on the width axis cross_attn_norm.weight trades off against cross_attn.q.weight, and cross_attn.q.weight against cross_attn.k.weight (exchange families), and gives one member.

| cell id | A | B | |
|---|---|---|---|
| `decoder.blocks.*.cross_attn_norm.weight:init_std:width` | 0 (constant init kept) | 0 (constant init kept) |  |
| `decoder.blocks.*.cross_attn_norm.weight:init_std:depth` | 0 (constant init kept) | 0 (constant init kept) |  |
| `decoder.blocks.*.cross_attn_norm.weight:lr:width` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn_norm.weight:lr:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn_norm.weight:eps:width` | -1 | -3/2 | **DISPUTED** |
| `decoder.blocks.*.cross_attn_norm.weight:eps:depth` | -1 | -1 |  |
| `decoder.blocks.*.cross_attn_norm.weight:wd:width` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn_norm.weight:wd:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn.q.weight:init_std:width` | -1 | -1/2 |  |
| `decoder.blocks.*.cross_attn.q.weight:init_std:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn.q.weight:lr:width` | -3/2 | -1 |  |
| `decoder.blocks.*.cross_attn.q.weight:lr:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn.q.weight:eps:width` | -1/2 | -3/2 | **DISPUTED** |
| `decoder.blocks.*.cross_attn.q.weight:eps:depth` | -1 | -1 |  |
| `decoder.blocks.*.cross_attn.q.weight:wd:width` | 3/2 | 1 |  |
| `decoder.blocks.*.cross_attn.q.weight:wd:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn.k.weight:init_std:width` | -1 | -3/2 |  |
| `decoder.blocks.*.cross_attn.k.weight:init_std:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn.k.weight:lr:width` | -3/2 | -2 |  |
| `decoder.blocks.*.cross_attn.k.weight:lr:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn.k.weight:eps:width` | -1/2 | -1/2 |  |
| `decoder.blocks.*.cross_attn.k.weight:eps:depth` | -1 | -1 |  |
| `decoder.blocks.*.cross_attn.k.weight:wd:width` | 3/2 | 2 |  |
| `decoder.blocks.*.cross_attn.k.weight:wd:depth` | 0 | 0 |  |

## Linked group 3: depth exponent of eps for the two position-bias tables

- A states that position-bias eps is n^-1/2 L^-1/2 at initialisation and n^0 L^0 after training, and gives the latter.

| cell id | A | B | |
|---|---|---|---|
| `encoder.relative_attention_bias.weight:init_std:width` | 0 | 0 |  |
| `encoder.relative_attention_bias.weight:init_std:depth` | 0 | 0 |  |
| `encoder.relative_attention_bias.weight:lr:width` | 0 | 0 |  |
| `encoder.relative_attention_bias.weight:lr:depth` | 0 | 0 |  |
| `encoder.relative_attention_bias.weight:eps:width` | 0 | -1/2 |  |
| `encoder.relative_attention_bias.weight:eps:depth` | 0 | -3/2 | **DISPUTED** |
| `encoder.relative_attention_bias.weight:wd:width` | 0 | 0 |  |
| `encoder.relative_attention_bias.weight:wd:depth` | 0 | 0 |  |
| `decoder.relative_attention_bias.weight:init_std:width` | 0 | 0 |  |
| `decoder.relative_attention_bias.weight:init_std:depth` | 0 | 0 |  |
| `decoder.relative_attention_bias.weight:lr:width` | 0 | 0 |  |
| `decoder.relative_attention_bias.weight:lr:depth` | 0 | 0 |  |
| `decoder.relative_attention_bias.weight:eps:width` | 0 | -1/2 |  |
| `decoder.relative_attention_bias.weight:eps:depth` | 0 | -1 | **DISPUTED** |
| `decoder.relative_attention_bias.weight:wd:width` | 0 | 0 |  |
| `decoder.relative_attention_bias.weight:wd:depth` | 0 | 0 |  |
