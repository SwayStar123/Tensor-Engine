# P420 verdict: t5

Encoder-decoder with cross-attention and learned relative-position bias. Frontend: one crash and two gaps (author_notes.md). Round 2 (encoder eps:depth): the engine's extra L^-1/2 is the step-0 value (L decoder cross-attentions add incoherently into the encoder's gradient); only the L >= 16 fits (wi, wo, final_norm) reach the trained slope, the other six cells are pre-asymptotic. Not refereed: the q/k eps:width cells (round 1's question), the two position-bias eps:width cells (unjudged), and the cross q/k init/lr/wd cells (the exact q/k exchange: engine a = 0, blind a = 1/2; no recorded verdict).

Engine frozen at `10bb50fd5` (origin/cl-train-v43). Cells: 208 (AGREE 155, DIFF 53).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `shared.weight:init_std:width` | 0 | -1/2 | equivalent | high | source-init own-token logit slope 0.500 +- 0.011; A vs B logits agree to 4e-16 over 10 AdamW steps | G1 |
| `shared.weight:lr:width` | 0 | -1/2 | equivalent | high | A vs B trajectories identical to 4e-16 (control with crossed eps/wd differs 2.6e-2) | G1 |
| `shared.weight:eps:width` | -1 | -1/2 | equivalent | high | grad slope A gauge -0.491 +- 0.006 init, -0.576 +- 0.023 trained; B gauge -0.991 +- 0.006, -1.076 +- 0.023 | G1 |
| `shared.weight:wd:width` | 0 | 1/2 | equivalent | high | A vs B trajectories with wd active identical to 4e-16 | G1 |
| `decoder.final_norm.weight:init_std:width` | -1/2 | const | equivalent | high | A vs B logits agree to 4e-16 at init and through training | G1 |
| `decoder.final_norm.weight:lr:width` | -1/2 | 0 | equivalent | high | A vs B trajectories identical to 4e-16 | G1 |
| `decoder.final_norm.weight:eps:width` | -1/2 | -1 | equivalent | high | grad slope A gauge -0.958 +- 0.017 init, -1.026 +- 0.016 trained; B gauge -0.458 +- 0.017, -0.526 +- 0.016 | G1 |
| `decoder.final_norm.weight:wd:width` | 1/2 | 0 | equivalent | high | A vs B trajectories with wd active identical to 4e-16 | G1 |
| `encoder.blocks.*.attn.o.weight:init_std:width` | -1/2 | -1 | equivalent | high | A vs B logits agree to 4e-16 | G1 |
| `encoder.blocks.*.attn.o.weight:lr:width` | -1 | -3/2 | equivalent | high | A vs B trajectories identical to 4e-16 | G1 |
| `encoder.blocks.*.attn.o.weight:eps:width` | -1 | -1/2 | equivalent | high | grad slope A gauge -0.485 +- 0.020 init, -0.529 +- 0.029 trained; B gauge -0.985 +- 0.020, -1.029 +- 0.029 | G1 |
| `encoder.blocks.*.attn.o.weight:wd:width` | 1 | 3/2 | equivalent | high | A vs B trajectories with wd active identical to 4e-16 | G1 |
| `encoder.blocks.*.ff.wo.weight:init_std:width` | -1/2 | -1 | equivalent | high | A vs B logits agree to 4e-16 | G1 |
| `encoder.blocks.*.ff.wo.weight:lr:width` | -1 | -3/2 | equivalent | high | A vs B trajectories identical to 4e-16 | G1 |
| `encoder.blocks.*.ff.wo.weight:eps:width` | -1 | -1/2 | equivalent | high | grad slope A gauge -0.506 +- 0.016 init, -0.536 +- 0.025 trained; B gauge -1.006 +- 0.016, -1.036 +- 0.025 | G1 |
| `encoder.blocks.*.ff.wo.weight:wd:width` | 1 | 3/2 | equivalent | high | A vs B trajectories with wd active identical to 4e-16 | G1 |
| `decoder.blocks.*.self_attn.o.weight:init_std:width` | -1/2 | -1 | equivalent | high | A vs B logits agree to 4e-16 | G1 |
| `decoder.blocks.*.self_attn.o.weight:lr:width` | -1 | -3/2 | equivalent | high | A vs B trajectories identical to 4e-16 | G1 |
| `decoder.blocks.*.self_attn.o.weight:eps:width` | -1 | -1/2 | equivalent | high | grad slope A gauge -0.503 +- 0.011 init, -0.514 +- 0.024 trained; B gauge -1.003 +- 0.011, -1.014 +- 0.024 | G1 |
| `decoder.blocks.*.self_attn.o.weight:wd:width` | 1 | 3/2 | equivalent | high | A vs B trajectories with wd active identical to 4e-16 | G1 |
| `decoder.blocks.*.cross_attn.o.weight:init_std:width` | -1/2 | -1 | equivalent | high | A vs B logits agree to 4e-16 | G1 |
| `decoder.blocks.*.cross_attn.o.weight:lr:width` | -1 | -3/2 | equivalent | high | A vs B trajectories identical to 4e-16 | G1 |
| `decoder.blocks.*.cross_attn.o.weight:eps:width` | -1 | -1/2 | equivalent | high | grad slope A gauge -0.494 +- 0.014 init, -0.522 +- 0.026 trained; B gauge -0.994 +- 0.014, -1.022 +- 0.026 | G1 |
| `decoder.blocks.*.cross_attn.o.weight:wd:width` | 1 | 3/2 | equivalent | high | A vs B trajectories with wd active identical to 4e-16 | G1 |
| `decoder.blocks.*.ff.wo.weight:init_std:width` | -1/2 | -1 | equivalent | high | A vs B logits agree to 4e-16 | G1 |
| `decoder.blocks.*.ff.wo.weight:lr:width` | -1 | -3/2 | equivalent | high | A vs B trajectories identical to 4e-16 | G1 |
| `decoder.blocks.*.ff.wo.weight:eps:width` | -1 | -1/2 | equivalent | high | grad slope A gauge -0.487 +- 0.009 init, -0.506 +- 0.025 trained; B gauge -0.987 +- 0.009, -1.006 +- 0.025 | G1 |
| `decoder.blocks.*.ff.wo.weight:wd:width` | 1 | 3/2 | equivalent | high | A vs B trajectories with wd active identical to 4e-16 | G1 |
| `decoder.blocks.*.cross_attn_norm.weight:eps:width` | -3/2 | -1 | convention | medium | -1.42 +- 0.04 at init, drifting to -1.31 +- 0.04 (t=3), -1.22 +- 0.13 (t=10), -1.15 +- 0.16 (t=20) | B2 |
| `decoder.blocks.*.cross_attn.q.weight:eps:width` | -3/2 | -1/2 | convention | medium | a=1/2: -0.89 +- 0.04 init -> -0.64 +- 0.15 at t=20; a=0: -1.39 +- 0.04 init -> -1.14 +- 0.15 at t=20 | B2 |
| `encoder.relative_attention_bias.weight:eps:depth` | -3/2 | 0 | blind | low | init -0.99 +- 0.10 (L>=4), -0.74 +- 0.06 (all L); after training -0.63 to -0.83 (+- 0.05 to 0.37) | B3 |
| `decoder.relative_attention_bias.weight:eps:depth` | -1 | 0 | blind | medium | init -0.36 +- 0.07; after training -0.11 +- 0.08 (t=3), -0.29 +- 0.18 (t=10), -0.06 +- 0.32 (t=20) | B3 |
| `encoder.blocks.*.attn_norm.weight:eps:depth` | -3/2 | -1 | blind | medium | enc/dec grad slope -0.40+-0.03 at init; -0.16+-0.04 (step 3), -0.18+-0.08 (step 10), L<=32, pre-asymptotic | B2 |
| `encoder.blocks.*.attn.q.weight:eps:depth` | -3/2 | -1 | blind | medium | enc/dec grad slope -0.48+-0.06 at init; -0.11+-0.08 (step 3), -0.28+-0.21 (step 10), L<=32 | B2 |
| `encoder.blocks.*.attn.k.weight:eps:depth` | -3/2 | -1 | blind | medium | enc/dec grad slope -0.48+-0.05 at init; -0.11+-0.08 (step 3), -0.22+-0.20 (step 10), L<=32 | B2 |
| `encoder.blocks.*.attn.v.weight:eps:depth` | -3/2 | -1 | blind | medium | enc/dec grad slope -0.46+-0.03 at init; -0.14+-0.04 (step 3), -0.21+-0.05 (step 10), L<=32, pre-asymptotic | B2 |
| `encoder.blocks.*.attn.o.weight:eps:depth` | -1/2 | 0 | blind | medium | enc/dec grad slope -0.45+-0.03 at init; -0.14+-0.04 (step 3), -0.21+-0.06 (step 10), L<=32, pre-asymptotic | B2 |
| `encoder.blocks.*.ff_norm.weight:eps:depth` | -3/2 | -1 | blind | medium | enc/dec grad slope -0.45+-0.03 at init; -0.19+-0.04 (step 3), -0.13+-0.06 (step 10), L<=32, pre-asymptotic | B2 |
| `encoder.blocks.*.ff.wi.weight:eps:depth` | -3/2 | -1 | blind | high | enc/dec grad slope -0.48+-0.02 at init; L>=16: +0.02+-0.09 (step 5), -0.05+-0.07 (step 10), -0.05+-0.13 (step 20) | B2 |
| `encoder.blocks.*.ff.wo.weight:eps:depth` | -1/2 | 0 | blind | high | enc/dec grad slope -0.48+-0.02 at init; L>=16: +0.03+-0.10 (step 5), -0.05+-0.06 (step 10), +0.04+-0.12 (step 20) | B2 |
| `encoder.final_norm.weight:eps:depth` | -1/2 | 0 | blind | medium | enc/dec grad slope -0.59+-0.04 at init; L>=16: -0.14+-0.14 (step 5), +0.09+-0.15 (step 10), +0.14+-0.12 (step 20); memory-grad slope -0.02+-0.05 (step 5, L>=16) | B2 |

Not refereed (classed by reference, see the note above):

- `encoder.blocks.*.attn.q.weight:eps:width`: engine -1, blind -1/2 (B2)
- `encoder.blocks.*.attn.k.weight:eps:width`: engine -1, blind -1/2 (B2)
- `encoder.relative_attention_bias.weight:eps:width`: engine -1/2, blind 0 (unjudged)
- `decoder.blocks.*.self_attn.q.weight:eps:width`: engine -1, blind -1/2 (B2)
- `decoder.blocks.*.self_attn.k.weight:eps:width`: engine -1, blind -1/2 (B2)
- `decoder.relative_attention_bias.weight:eps:width`: engine -1/2, blind 0 (unjudged)
- `decoder.blocks.*.cross_attn.q.weight:init_std:width`: engine -1/2, blind -1 (EQ)
- `decoder.blocks.*.cross_attn.q.weight:lr:width`: engine -1, blind -3/2 (EQ)
- `decoder.blocks.*.cross_attn.q.weight:wd:width`: engine 1, blind 3/2 (EQ)
- `decoder.blocks.*.cross_attn.k.weight:init_std:width`: engine -3/2, blind -1 (EQ)
- `decoder.blocks.*.cross_attn.k.weight:lr:width`: engine -2, blind -3/2 (EQ)
- `decoder.blocks.*.cross_attn.k.weight:wd:width`: engine 2, blind 3/2 (EQ)

Classes: B1 = post-norm block: depth factor missing on the second branch and on the post-add norms; B2 = eps sized at the first step's gradient where training raises the gradient's scale; B3 = eps of a score-bias table shared by L blocks misses the sum over the blocks; G1 = exact width gauge (tied table / stream scale against the norm gain before the head); the engine's member rescales a constant-initialised gain; EQ = exact symmetry or zero-gradient parameter: same function; W = engine right, blind solver wrong.
