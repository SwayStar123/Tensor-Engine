# Disputed cells (bert)

Two independent answers, A and B, to the same scaling question. Each cell is (parameter, coefficient, axis) with the exponent each side gives; `*` is the repeated block index. Coefficients: init_std, lr, eps, wd (AdamW convention P <- P(1 - lr wd)). Axes: width n (base 32), depth L (base 1). No knobs.

## Linked group G1: tied token table, position / token-type tables, MLM-head LayerNorm

- Declaration: A states that the common init scale of the three embedding tables is not fixed by the forward pass alone (the embedding LayerNorm removes it) and picks the member given here from the tie to the decoder.
- Declaration: A states that weight decay on LayerNorm gains is an ambiguous criterion and reads the gain's magnitude as its init value 1.
- Declaration: B's head.norm.weight init entry rescales the constant init 1 by n^-1 (it is not kept at 1).

### Disputed cells

| id | A | B |
|---|---|---|
| `tok_emb.weight|init_std|width` | -1 | 0 |
| `tok_emb.weight|lr|width` | -1 | 0 |
| `tok_emb.weight|eps|width` | 0 | -1 |
| `tok_emb.weight|wd|width` | 1 | 0 |
| `pos_emb.weight|init_std|width` | -1 | 0 |
| `pos_emb.weight|lr|width` | -1 | 0 |
| `pos_emb.weight|eps|width` | 0 | -1 |
| `pos_emb.weight|wd|width` | 1 | 0 |
| `type_emb.weight|init_std|width` | -1 | 0 |
| `type_emb.weight|lr|width` | -1 | 0 |
| `type_emb.weight|eps|width` | 0 | -1 |
| `type_emb.weight|wd|width` | 1 | 0 |
| `head.norm.weight|init_std|width` | const (keeps its constant init; exponent 0) | -1 |
| `head.norm.weight|lr|width` | 0 | -1 |
| `head.norm.weight|eps|width` | -1 | 0 |
| `head.norm.weight|wd|width` | 0 | 1 |
| `head.norm.bias|lr|width` | 0 | -1 |
| `head.norm.bias|eps|width` | -1 | 0 |
| `head.norm.bias|wd|width` | 0 | 1 |

### Agreeing cells of the same parameters (context; A = B)

| id | A and B |
|---|---|
| `tok_emb.weight|init_std|depth` | 0 |
| `tok_emb.weight|lr|depth` | 0 |
| `tok_emb.weight|eps|depth` | 0 |
| `tok_emb.weight|wd|depth` | 0 |
| `pos_emb.weight|init_std|depth` | 0 |
| `pos_emb.weight|lr|depth` | 0 |
| `pos_emb.weight|eps|depth` | 0 |
| `pos_emb.weight|wd|depth` | 0 |
| `type_emb.weight|init_std|depth` | 0 |
| `type_emb.weight|lr|depth` | 0 |
| `type_emb.weight|eps|depth` | 0 |
| `type_emb.weight|wd|depth` | 0 |
| `emb_norm.weight|init_std|width` | const (keeps its constant init; exponent 0) |
| `emb_norm.weight|init_std|depth` | const (keeps its constant init; exponent 0) |
| `emb_norm.weight|lr|width` | 0 |
| `emb_norm.weight|lr|depth` | 0 |
| `emb_norm.weight|eps|width` | -1 |
| `emb_norm.weight|eps|depth` | 0 |
| `emb_norm.weight|wd|width` | 0 |
| `emb_norm.weight|wd|depth` | 0 |
| `emb_norm.bias|init_std|width` | zero (keeps its zero init) |
| `emb_norm.bias|init_std|depth` | zero (keeps its zero init) |
| `emb_norm.bias|lr|width` | 0 |
| `emb_norm.bias|lr|depth` | 0 |
| `emb_norm.bias|eps|width` | -1 |
| `emb_norm.bias|eps|depth` | 0 |
| `emb_norm.bias|wd|width` | 0 |
| `emb_norm.bias|wd|depth` | 0 |
| `head.dense.weight|init_std|width` | -1/2 |
| `head.dense.weight|init_std|depth` | 0 |
| `head.dense.weight|lr|width` | -1 |
| `head.dense.weight|lr|depth` | 0 |
| `head.dense.weight|eps|width` | -1 |
| `head.dense.weight|eps|depth` | 0 |
| `head.dense.weight|wd|width` | 1 |
| `head.dense.weight|wd|depth` | 0 |
| `head.dense.bias|init_std|width` | zero (keeps its zero init) |
| `head.dense.bias|init_std|depth` | zero (keeps its zero init) |
| `head.dense.bias|lr|width` | 0 |
| `head.dense.bias|lr|depth` | 0 |
| `head.dense.bias|eps|width` | -1 |
| `head.dense.bias|eps|depth` | 0 |
| `head.dense.bias|wd|width` | 0 |
| `head.dense.bias|wd|depth` | 0 |
| `head.norm.weight|init_std|depth` | const (keeps its constant init; exponent 0) |
| `head.norm.weight|lr|depth` | 0 |
| `head.norm.weight|eps|depth` | 0 |
| `head.norm.weight|wd|depth` | 0 |
| `head.norm.bias|init_std|width` | zero (keeps its zero init) |
| `head.norm.bias|init_std|depth` | zero (keeps its zero init) |
| `head.norm.bias|lr|depth` | 0 |
| `head.norm.bias|eps|depth` | 0 |
| `head.norm.bias|wd|depth` | 0 |
| `head.decoder.bias|init_std|width` | zero (keeps its zero init) |
| `head.decoder.bias|init_std|depth` | zero (keeps its zero init) |
| `head.decoder.bias|lr|width` | 0 |
| `head.decoder.bias|lr|depth` | 0 |
| `head.decoder.bias|eps|width` | 0 |
| `head.decoder.bias|eps|depth` | 0 |
| `head.decoder.bias|wd|width` | 0 |
| `head.decoder.bias|wd|depth` | 0 |

## Linked group G2: query / key (score scale fixed at 1/sqrt(head_dim))

- Declaration: A states that the split of the score suppression between q and k is a one-parameter family and picks the symmetric member.
- Declaration: B declares that blocks.*.attn.k.bias receives exactly zero gradient (the softmax over keys is invariant to it) and gives it no lr, eps or wd.

### Disputed cells

| id | A | B |
|---|---|---|
| `blocks.*.attn.q.weight|eps|width` | -3/4 | -5/4 |
| `blocks.*.attn.q.bias|eps|width` | -3/4 | -5/4 |
| `blocks.*.attn.k.weight|eps|width` | -3/4 | -5/4 |
| `blocks.*.attn.k.bias|lr|width` | -1/4 | none (no optimizer step) |
| `blocks.*.attn.k.bias|lr|depth` | 0 | none (no optimizer step) |
| `blocks.*.attn.k.bias|eps|width` | -3/4 | none (no optimizer step) |
| `blocks.*.attn.k.bias|eps|depth` | -1 | none (no optimizer step) |
| `blocks.*.attn.k.bias|wd|width` | 1/4 | none (no optimizer step) |
| `blocks.*.attn.k.bias|wd|depth` | 0 | none (no optimizer step) |

### Agreeing cells of the same parameters (context; A = B)

| id | A and B |
|---|---|
| `blocks.*.attn.q.weight|init_std|width` | -3/4 |
| `blocks.*.attn.q.weight|init_std|depth` | 0 |
| `blocks.*.attn.q.weight|lr|width` | -5/4 |
| `blocks.*.attn.q.weight|lr|depth` | 0 |
| `blocks.*.attn.q.weight|eps|depth` | -1 |
| `blocks.*.attn.q.weight|wd|width` | 5/4 |
| `blocks.*.attn.q.weight|wd|depth` | 0 |
| `blocks.*.attn.q.bias|init_std|width` | zero (keeps its zero init) |
| `blocks.*.attn.q.bias|init_std|depth` | zero (keeps its zero init) |
| `blocks.*.attn.q.bias|lr|width` | -1/4 |
| `blocks.*.attn.q.bias|lr|depth` | 0 |
| `blocks.*.attn.q.bias|eps|depth` | -1 |
| `blocks.*.attn.q.bias|wd|width` | 1/4 |
| `blocks.*.attn.q.bias|wd|depth` | 0 |
| `blocks.*.attn.k.weight|init_std|width` | -3/4 |
| `blocks.*.attn.k.weight|init_std|depth` | 0 |
| `blocks.*.attn.k.weight|lr|width` | -5/4 |
| `blocks.*.attn.k.weight|lr|depth` | 0 |
| `blocks.*.attn.k.weight|eps|depth` | -1 |
| `blocks.*.attn.k.weight|wd|width` | 5/4 |
| `blocks.*.attn.k.weight|wd|depth` | 0 |
| `blocks.*.attn.k.bias|init_std|width` | zero (keeps its zero init) |
| `blocks.*.attn.k.bias|init_std|depth` | zero (keeps its zero init) |

## Linked group G3: depth scaling inside the post-norm block

- Declaration: A states that the attention branch's 1/L factor can move between v and o (a one-parameter family) and places it on o.

### Disputed cells

| id | A | B |
|---|---|---|
| `blocks.*.attn_norm.weight|lr|depth` | -1 | 0 |
| `blocks.*.attn_norm.bias|lr|depth` | -1 | 0 |
| `blocks.*.attn_norm.bias|wd|depth` | 1 | 0 |
| `blocks.*.ffn.fc1.weight|eps|depth` | -1 | 0 |
| `blocks.*.ffn.fc1.bias|eps|depth` | -1 | 0 |
| `blocks.*.ffn.fc2.weight|init_std|depth` | -1 | 0 |
| `blocks.*.ffn.fc2.weight|lr|depth` | -1 | 0 |
| `blocks.*.ffn.fc2.weight|wd|depth` | 1 | 0 |
| `blocks.*.ffn.fc2.bias|lr|depth` | -1 | 0 |
| `blocks.*.ffn.fc2.bias|wd|depth` | 1 | 0 |
| `blocks.*.ffn_norm.weight|lr|depth` | -1 | 0 |
| `blocks.*.ffn_norm.bias|lr|depth` | -1 | 0 |
| `blocks.*.ffn_norm.bias|wd|depth` | 1 | 0 |

### Agreeing cells of the same parameters (context; A = B)

| id | A and B |
|---|---|
| `blocks.*.attn.v.weight|init_std|width` | -1/2 |
| `blocks.*.attn.v.weight|init_std|depth` | 0 |
| `blocks.*.attn.v.weight|lr|width` | -1 |
| `blocks.*.attn.v.weight|lr|depth` | 0 |
| `blocks.*.attn.v.weight|eps|width` | -1 |
| `blocks.*.attn.v.weight|eps|depth` | -1 |
| `blocks.*.attn.v.weight|wd|width` | 1 |
| `blocks.*.attn.v.weight|wd|depth` | 0 |
| `blocks.*.attn.v.bias|init_std|width` | zero (keeps its zero init) |
| `blocks.*.attn.v.bias|init_std|depth` | zero (keeps its zero init) |
| `blocks.*.attn.v.bias|lr|width` | 0 |
| `blocks.*.attn.v.bias|lr|depth` | 0 |
| `blocks.*.attn.v.bias|eps|width` | -1 |
| `blocks.*.attn.v.bias|eps|depth` | -1 |
| `blocks.*.attn.v.bias|wd|width` | 0 |
| `blocks.*.attn.v.bias|wd|depth` | 0 |
| `blocks.*.attn.o.weight|init_std|width` | -1/2 |
| `blocks.*.attn.o.weight|init_std|depth` | -1 |
| `blocks.*.attn.o.weight|lr|width` | -1 |
| `blocks.*.attn.o.weight|lr|depth` | -1 |
| `blocks.*.attn.o.weight|eps|width` | -1 |
| `blocks.*.attn.o.weight|eps|depth` | 0 |
| `blocks.*.attn.o.weight|wd|width` | 1 |
| `blocks.*.attn.o.weight|wd|depth` | 1 |
| `blocks.*.attn.o.bias|init_std|width` | zero (keeps its zero init) |
| `blocks.*.attn.o.bias|init_std|depth` | zero (keeps its zero init) |
| `blocks.*.attn.o.bias|lr|width` | 0 |
| `blocks.*.attn.o.bias|lr|depth` | -1 |
| `blocks.*.attn.o.bias|eps|width` | -1 |
| `blocks.*.attn.o.bias|eps|depth` | 0 |
| `blocks.*.attn.o.bias|wd|width` | 0 |
| `blocks.*.attn.o.bias|wd|depth` | 1 |
| `blocks.*.attn_norm.weight|init_std|width` | const (keeps its constant init; exponent 0) |
| `blocks.*.attn_norm.weight|init_std|depth` | const (keeps its constant init; exponent 0) |
| `blocks.*.attn_norm.weight|lr|width` | 0 |
| `blocks.*.attn_norm.weight|eps|width` | -1 |
| `blocks.*.attn_norm.weight|eps|depth` | 0 |
| `blocks.*.attn_norm.weight|wd|width` | 0 |
| `blocks.*.attn_norm.weight|wd|depth` | 0 |
| `blocks.*.attn_norm.bias|init_std|width` | zero (keeps its zero init) |
| `blocks.*.attn_norm.bias|init_std|depth` | zero (keeps its zero init) |
| `blocks.*.attn_norm.bias|lr|width` | 0 |
| `blocks.*.attn_norm.bias|eps|width` | -1 |
| `blocks.*.attn_norm.bias|eps|depth` | 0 |
| `blocks.*.attn_norm.bias|wd|width` | 0 |
| `blocks.*.ffn.fc1.weight|init_std|width` | -1/2 |
| `blocks.*.ffn.fc1.weight|init_std|depth` | 0 |
| `blocks.*.ffn.fc1.weight|lr|width` | -1 |
| `blocks.*.ffn.fc1.weight|lr|depth` | 0 |
| `blocks.*.ffn.fc1.weight|eps|width` | -1 |
| `blocks.*.ffn.fc1.weight|wd|width` | 1 |
| `blocks.*.ffn.fc1.weight|wd|depth` | 0 |
| `blocks.*.ffn.fc1.bias|init_std|width` | zero (keeps its zero init) |
| `blocks.*.ffn.fc1.bias|init_std|depth` | zero (keeps its zero init) |
| `blocks.*.ffn.fc1.bias|lr|width` | 0 |
| `blocks.*.ffn.fc1.bias|lr|depth` | 0 |
| `blocks.*.ffn.fc1.bias|eps|width` | -1 |
| `blocks.*.ffn.fc1.bias|wd|width` | 0 |
| `blocks.*.ffn.fc1.bias|wd|depth` | 0 |
| `blocks.*.ffn.fc2.weight|init_std|width` | -1/2 |
| `blocks.*.ffn.fc2.weight|lr|width` | -1 |
| `blocks.*.ffn.fc2.weight|eps|width` | -1 |
| `blocks.*.ffn.fc2.weight|eps|depth` | 0 |
| `blocks.*.ffn.fc2.weight|wd|width` | 1 |
| `blocks.*.ffn.fc2.bias|init_std|width` | zero (keeps its zero init) |
| `blocks.*.ffn.fc2.bias|init_std|depth` | zero (keeps its zero init) |
| `blocks.*.ffn.fc2.bias|lr|width` | 0 |
| `blocks.*.ffn.fc2.bias|eps|width` | -1 |
| `blocks.*.ffn.fc2.bias|eps|depth` | 0 |
| `blocks.*.ffn.fc2.bias|wd|width` | 0 |
| `blocks.*.ffn_norm.weight|init_std|width` | const (keeps its constant init; exponent 0) |
| `blocks.*.ffn_norm.weight|init_std|depth` | const (keeps its constant init; exponent 0) |
| `blocks.*.ffn_norm.weight|lr|width` | 0 |
| `blocks.*.ffn_norm.weight|eps|width` | -1 |
| `blocks.*.ffn_norm.weight|eps|depth` | 0 |
| `blocks.*.ffn_norm.weight|wd|width` | 0 |
| `blocks.*.ffn_norm.weight|wd|depth` | 0 |
| `blocks.*.ffn_norm.bias|init_std|width` | zero (keeps its zero init) |
| `blocks.*.ffn_norm.bias|init_std|depth` | zero (keeps its zero init) |
| `blocks.*.ffn_norm.bias|lr|width` | 0 |
| `blocks.*.ffn_norm.bias|eps|width` | -1 |
| `blocks.*.ffn_norm.bias|eps|depth` | 0 |
| `blocks.*.ffn_norm.bias|wd|width` | 0 |

## What to return

For every disputed cell id: which value satisfies the target regime (A, B, neither, equivalent, convention, or open), your confidence, and the measured slope if you measured one.
