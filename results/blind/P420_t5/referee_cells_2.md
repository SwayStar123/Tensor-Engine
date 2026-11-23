# Referee cells: case t5, round 2

Exponents are per axis: width n (base 32) and depth L (base 1, the block count of each stack). Coefficients: init_std, lr, eps, wd (AdamW, `P <- P*(1 - lr*wd)`). Judge only the cells marked **DISPUTED**. Every other row is context: some of those rows also differ between A and B, but they are not in question in this round. The encoder rows are disputed; the decoder rows are given for contrast.

## Linked group 1: depth exponent of eps for every encoder block parameter and the encoder final norm gain

- A states that each encoder block parameter's eps depth exponent is its listed value minus 1/2 at initialisation and its listed value after training, and that encoder.final_norm's is -1/2 at initialisation and 0 after training; it gives the after-training values.

### Encoder rows

| cell id | A | B | |
|---|---|---|---|
| `encoder.blocks.*.attn_norm.weight:init_std:width` | 0 (constant init kept) | 0 (constant init kept) |  |
| `encoder.blocks.*.attn_norm.weight:init_std:depth` | 0 (constant init kept) | 0 (constant init kept) |  |
| `encoder.blocks.*.attn_norm.weight:lr:width` | 0 | 0 |  |
| `encoder.blocks.*.attn_norm.weight:lr:depth` | 0 | 0 |  |
| `encoder.blocks.*.attn_norm.weight:eps:width` | -1 | -1 |  |
| `encoder.blocks.*.attn_norm.weight:eps:depth` | -1 | -3/2 | **DISPUTED** |
| `encoder.blocks.*.attn_norm.weight:wd:width` | 0 | 0 |  |
| `encoder.blocks.*.attn_norm.weight:wd:depth` | 0 | 0 |  |
| `encoder.blocks.*.attn.q.weight:init_std:width` | -1 | -1 |  |
| `encoder.blocks.*.attn.q.weight:init_std:depth` | 0 | 0 |  |
| `encoder.blocks.*.attn.q.weight:lr:width` | -3/2 | -3/2 |  |
| `encoder.blocks.*.attn.q.weight:lr:depth` | 0 | 0 |  |
| `encoder.blocks.*.attn.q.weight:eps:width` | -1/2 | -1 |  |
| `encoder.blocks.*.attn.q.weight:eps:depth` | -1 | -3/2 | **DISPUTED** |
| `encoder.blocks.*.attn.q.weight:wd:width` | 3/2 | 3/2 |  |
| `encoder.blocks.*.attn.q.weight:wd:depth` | 0 | 0 |  |
| `encoder.blocks.*.attn.k.weight:init_std:width` | -1 | -1 |  |
| `encoder.blocks.*.attn.k.weight:init_std:depth` | 0 | 0 |  |
| `encoder.blocks.*.attn.k.weight:lr:width` | -3/2 | -3/2 |  |
| `encoder.blocks.*.attn.k.weight:lr:depth` | 0 | 0 |  |
| `encoder.blocks.*.attn.k.weight:eps:width` | -1/2 | -1 |  |
| `encoder.blocks.*.attn.k.weight:eps:depth` | -1 | -3/2 | **DISPUTED** |
| `encoder.blocks.*.attn.k.weight:wd:width` | 3/2 | 3/2 |  |
| `encoder.blocks.*.attn.k.weight:wd:depth` | 0 | 0 |  |
| `encoder.blocks.*.attn.v.weight:init_std:width` | -1/2 | -1/2 |  |
| `encoder.blocks.*.attn.v.weight:init_std:depth` | 0 | 0 |  |
| `encoder.blocks.*.attn.v.weight:lr:width` | -1 | -1 |  |
| `encoder.blocks.*.attn.v.weight:lr:depth` | 0 | 0 |  |
| `encoder.blocks.*.attn.v.weight:eps:width` | -1 | -1 |  |
| `encoder.blocks.*.attn.v.weight:eps:depth` | -1 | -3/2 | **DISPUTED** |
| `encoder.blocks.*.attn.v.weight:wd:width` | 1 | 1 |  |
| `encoder.blocks.*.attn.v.weight:wd:depth` | 0 | 0 |  |
| `encoder.blocks.*.attn.o.weight:init_std:width` | -1 | -1/2 |  |
| `encoder.blocks.*.attn.o.weight:init_std:depth` | -1 | -1 |  |
| `encoder.blocks.*.attn.o.weight:lr:width` | -3/2 | -1 |  |
| `encoder.blocks.*.attn.o.weight:lr:depth` | -1 | -1 |  |
| `encoder.blocks.*.attn.o.weight:eps:width` | -1/2 | -1 |  |
| `encoder.blocks.*.attn.o.weight:eps:depth` | 0 | -1/2 | **DISPUTED** |
| `encoder.blocks.*.attn.o.weight:wd:width` | 3/2 | 1 |  |
| `encoder.blocks.*.attn.o.weight:wd:depth` | 1 | 1 |  |
| `encoder.blocks.*.ff_norm.weight:init_std:width` | 0 (constant init kept) | 0 (constant init kept) |  |
| `encoder.blocks.*.ff_norm.weight:init_std:depth` | 0 (constant init kept) | 0 (constant init kept) |  |
| `encoder.blocks.*.ff_norm.weight:lr:width` | 0 | 0 |  |
| `encoder.blocks.*.ff_norm.weight:lr:depth` | 0 | 0 |  |
| `encoder.blocks.*.ff_norm.weight:eps:width` | -1 | -1 |  |
| `encoder.blocks.*.ff_norm.weight:eps:depth` | -1 | -3/2 | **DISPUTED** |
| `encoder.blocks.*.ff_norm.weight:wd:width` | 0 | 0 |  |
| `encoder.blocks.*.ff_norm.weight:wd:depth` | 0 | 0 |  |
| `encoder.blocks.*.ff.wi.weight:init_std:width` | -1/2 | -1/2 |  |
| `encoder.blocks.*.ff.wi.weight:init_std:depth` | 0 | 0 |  |
| `encoder.blocks.*.ff.wi.weight:lr:width` | -1 | -1 |  |
| `encoder.blocks.*.ff.wi.weight:lr:depth` | 0 | 0 |  |
| `encoder.blocks.*.ff.wi.weight:eps:width` | -1 | -1 |  |
| `encoder.blocks.*.ff.wi.weight:eps:depth` | -1 | -3/2 | **DISPUTED** |
| `encoder.blocks.*.ff.wi.weight:wd:width` | 1 | 1 |  |
| `encoder.blocks.*.ff.wi.weight:wd:depth` | 0 | 0 |  |
| `encoder.blocks.*.ff.wo.weight:init_std:width` | -1 | -1/2 |  |
| `encoder.blocks.*.ff.wo.weight:init_std:depth` | -1 | -1 |  |
| `encoder.blocks.*.ff.wo.weight:lr:width` | -3/2 | -1 |  |
| `encoder.blocks.*.ff.wo.weight:lr:depth` | -1 | -1 |  |
| `encoder.blocks.*.ff.wo.weight:eps:width` | -1/2 | -1 |  |
| `encoder.blocks.*.ff.wo.weight:eps:depth` | 0 | -1/2 | **DISPUTED** |
| `encoder.blocks.*.ff.wo.weight:wd:width` | 3/2 | 1 |  |
| `encoder.blocks.*.ff.wo.weight:wd:depth` | 1 | 1 |  |
| `encoder.final_norm.weight:init_std:width` | 0 (constant init kept) | 0 (constant init kept) |  |
| `encoder.final_norm.weight:init_std:depth` | 0 (constant init kept) | 0 (constant init kept) |  |
| `encoder.final_norm.weight:lr:width` | 0 | 0 |  |
| `encoder.final_norm.weight:lr:depth` | 0 | 0 |  |
| `encoder.final_norm.weight:eps:width` | -1 | -1 |  |
| `encoder.final_norm.weight:eps:depth` | 0 | -1/2 | **DISPUTED** |
| `encoder.final_norm.weight:wd:width` | 0 | 0 |  |
| `encoder.final_norm.weight:wd:depth` | 0 | 0 |  |

### Decoder rows (context)

| cell id | A | B | |
|---|---|---|---|
| `decoder.blocks.*.self_attn_norm.weight:init_std:width` | 0 (constant init kept) | 0 (constant init kept) |  |
| `decoder.blocks.*.self_attn_norm.weight:init_std:depth` | 0 (constant init kept) | 0 (constant init kept) |  |
| `decoder.blocks.*.self_attn_norm.weight:lr:width` | 0 | 0 |  |
| `decoder.blocks.*.self_attn_norm.weight:lr:depth` | 0 | 0 |  |
| `decoder.blocks.*.self_attn_norm.weight:eps:width` | -1 | -1 |  |
| `decoder.blocks.*.self_attn_norm.weight:eps:depth` | -1 | -1 |  |
| `decoder.blocks.*.self_attn_norm.weight:wd:width` | 0 | 0 |  |
| `decoder.blocks.*.self_attn_norm.weight:wd:depth` | 0 | 0 |  |
| `decoder.blocks.*.self_attn.q.weight:init_std:width` | -1 | -1 |  |
| `decoder.blocks.*.self_attn.q.weight:init_std:depth` | 0 | 0 |  |
| `decoder.blocks.*.self_attn.q.weight:lr:width` | -3/2 | -3/2 |  |
| `decoder.blocks.*.self_attn.q.weight:lr:depth` | 0 | 0 |  |
| `decoder.blocks.*.self_attn.q.weight:eps:width` | -1/2 | -1 |  |
| `decoder.blocks.*.self_attn.q.weight:eps:depth` | -1 | -1 |  |
| `decoder.blocks.*.self_attn.q.weight:wd:width` | 3/2 | 3/2 |  |
| `decoder.blocks.*.self_attn.q.weight:wd:depth` | 0 | 0 |  |
| `decoder.blocks.*.self_attn.k.weight:init_std:width` | -1 | -1 |  |
| `decoder.blocks.*.self_attn.k.weight:init_std:depth` | 0 | 0 |  |
| `decoder.blocks.*.self_attn.k.weight:lr:width` | -3/2 | -3/2 |  |
| `decoder.blocks.*.self_attn.k.weight:lr:depth` | 0 | 0 |  |
| `decoder.blocks.*.self_attn.k.weight:eps:width` | -1/2 | -1 |  |
| `decoder.blocks.*.self_attn.k.weight:eps:depth` | -1 | -1 |  |
| `decoder.blocks.*.self_attn.k.weight:wd:width` | 3/2 | 3/2 |  |
| `decoder.blocks.*.self_attn.k.weight:wd:depth` | 0 | 0 |  |
| `decoder.blocks.*.self_attn.v.weight:init_std:width` | -1/2 | -1/2 |  |
| `decoder.blocks.*.self_attn.v.weight:init_std:depth` | 0 | 0 |  |
| `decoder.blocks.*.self_attn.v.weight:lr:width` | -1 | -1 |  |
| `decoder.blocks.*.self_attn.v.weight:lr:depth` | 0 | 0 |  |
| `decoder.blocks.*.self_attn.v.weight:eps:width` | -1 | -1 |  |
| `decoder.blocks.*.self_attn.v.weight:eps:depth` | -1 | -1 |  |
| `decoder.blocks.*.self_attn.v.weight:wd:width` | 1 | 1 |  |
| `decoder.blocks.*.self_attn.v.weight:wd:depth` | 0 | 0 |  |
| `decoder.blocks.*.self_attn.o.weight:init_std:width` | -1 | -1/2 |  |
| `decoder.blocks.*.self_attn.o.weight:init_std:depth` | -1 | -1 |  |
| `decoder.blocks.*.self_attn.o.weight:lr:width` | -3/2 | -1 |  |
| `decoder.blocks.*.self_attn.o.weight:lr:depth` | -1 | -1 |  |
| `decoder.blocks.*.self_attn.o.weight:eps:width` | -1/2 | -1 |  |
| `decoder.blocks.*.self_attn.o.weight:eps:depth` | 0 | 0 |  |
| `decoder.blocks.*.self_attn.o.weight:wd:width` | 3/2 | 1 |  |
| `decoder.blocks.*.self_attn.o.weight:wd:depth` | 1 | 1 |  |
| `decoder.blocks.*.cross_attn_norm.weight:init_std:width` | 0 (constant init kept) | 0 (constant init kept) |  |
| `decoder.blocks.*.cross_attn_norm.weight:init_std:depth` | 0 (constant init kept) | 0 (constant init kept) |  |
| `decoder.blocks.*.cross_attn_norm.weight:lr:width` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn_norm.weight:lr:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn_norm.weight:eps:width` | -1 | -3/2 |  |
| `decoder.blocks.*.cross_attn_norm.weight:eps:depth` | -1 | -1 |  |
| `decoder.blocks.*.cross_attn_norm.weight:wd:width` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn_norm.weight:wd:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn.q.weight:init_std:width` | -1 | -1/2 |  |
| `decoder.blocks.*.cross_attn.q.weight:init_std:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn.q.weight:lr:width` | -3/2 | -1 |  |
| `decoder.blocks.*.cross_attn.q.weight:lr:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn.q.weight:eps:width` | -1/2 | -3/2 |  |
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
| `decoder.blocks.*.cross_attn.v.weight:init_std:width` | -1/2 | -1/2 |  |
| `decoder.blocks.*.cross_attn.v.weight:init_std:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn.v.weight:lr:width` | -1 | -1 |  |
| `decoder.blocks.*.cross_attn.v.weight:lr:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn.v.weight:eps:width` | -1 | -1 |  |
| `decoder.blocks.*.cross_attn.v.weight:eps:depth` | -1 | -1 |  |
| `decoder.blocks.*.cross_attn.v.weight:wd:width` | 1 | 1 |  |
| `decoder.blocks.*.cross_attn.v.weight:wd:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn.o.weight:init_std:width` | -1 | -1/2 |  |
| `decoder.blocks.*.cross_attn.o.weight:init_std:depth` | -1 | -1 |  |
| `decoder.blocks.*.cross_attn.o.weight:lr:width` | -3/2 | -1 |  |
| `decoder.blocks.*.cross_attn.o.weight:lr:depth` | -1 | -1 |  |
| `decoder.blocks.*.cross_attn.o.weight:eps:width` | -1/2 | -1 |  |
| `decoder.blocks.*.cross_attn.o.weight:eps:depth` | 0 | 0 |  |
| `decoder.blocks.*.cross_attn.o.weight:wd:width` | 3/2 | 1 |  |
| `decoder.blocks.*.cross_attn.o.weight:wd:depth` | 1 | 1 |  |
| `decoder.blocks.*.ff_norm.weight:init_std:width` | 0 (constant init kept) | 0 (constant init kept) |  |
| `decoder.blocks.*.ff_norm.weight:init_std:depth` | 0 (constant init kept) | 0 (constant init kept) |  |
| `decoder.blocks.*.ff_norm.weight:lr:width` | 0 | 0 |  |
| `decoder.blocks.*.ff_norm.weight:lr:depth` | 0 | 0 |  |
| `decoder.blocks.*.ff_norm.weight:eps:width` | -1 | -1 |  |
| `decoder.blocks.*.ff_norm.weight:eps:depth` | -1 | -1 |  |
| `decoder.blocks.*.ff_norm.weight:wd:width` | 0 | 0 |  |
| `decoder.blocks.*.ff_norm.weight:wd:depth` | 0 | 0 |  |
| `decoder.blocks.*.ff.wi.weight:init_std:width` | -1/2 | -1/2 |  |
| `decoder.blocks.*.ff.wi.weight:init_std:depth` | 0 | 0 |  |
| `decoder.blocks.*.ff.wi.weight:lr:width` | -1 | -1 |  |
| `decoder.blocks.*.ff.wi.weight:lr:depth` | 0 | 0 |  |
| `decoder.blocks.*.ff.wi.weight:eps:width` | -1 | -1 |  |
| `decoder.blocks.*.ff.wi.weight:eps:depth` | -1 | -1 |  |
| `decoder.blocks.*.ff.wi.weight:wd:width` | 1 | 1 |  |
| `decoder.blocks.*.ff.wi.weight:wd:depth` | 0 | 0 |  |
| `decoder.blocks.*.ff.wo.weight:init_std:width` | -1 | -1/2 |  |
| `decoder.blocks.*.ff.wo.weight:init_std:depth` | -1 | -1 |  |
| `decoder.blocks.*.ff.wo.weight:lr:width` | -3/2 | -1 |  |
| `decoder.blocks.*.ff.wo.weight:lr:depth` | -1 | -1 |  |
| `decoder.blocks.*.ff.wo.weight:eps:width` | -1/2 | -1 |  |
| `decoder.blocks.*.ff.wo.weight:eps:depth` | 0 | 0 |  |
| `decoder.blocks.*.ff.wo.weight:wd:width` | 3/2 | 1 |  |
| `decoder.blocks.*.ff.wo.weight:wd:depth` | 1 | 1 |  |
| `decoder.final_norm.weight:init_std:width` | 0 (constant init kept) | -1/2 |  |
| `decoder.final_norm.weight:init_std:depth` | 0 (constant init kept) | 0 (constant init kept) |  |
| `decoder.final_norm.weight:lr:width` | 0 | -1/2 |  |
| `decoder.final_norm.weight:lr:depth` | 0 | 0 |  |
| `decoder.final_norm.weight:eps:width` | -1 | -1/2 |  |
| `decoder.final_norm.weight:eps:depth` | 0 | 0 |  |
| `decoder.final_norm.weight:wd:width` | 0 | 1/2 |  |
| `decoder.final_norm.weight:wd:depth` | 0 | 0 |  |
