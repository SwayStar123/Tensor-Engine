# (b) eps_init along depth of a pre-stack parameter the loss reads only through the branches (engine 36fae2e31)

Case `W7_vit_ls_soap`; the same cells in `W7_vit_ls` (Muon) and `W7_vit_ls_shampoo`: optimizer-independent.

## Cells (depth exponent of eps)

| cell | SOAP | Muon | Shampoo | measured at init (referee) | trained (agreed) |
|---|---|---|---|---|---|
| `patch_embed.weight` eps | 0 | 0 | 0 | -0.459 +- 0.023 (n=32), -0.513 +- 0.015 (n=128) | 0 |
| `patch_embed.bias` eps (Adam) | 0 | 0 | 0 | -0.465 +- 0.043, -0.510 +- 0.025 | 0 |

`W7_gnn/engine/table.txt` keeps the factor on the analogous `edge_encoder.*` (eps L^-1/2 n^-1).

## Repro

`W7_findings/repro_prestack_depth_eps.py` (Linear embedding, class token prepended, L attention blocks with
LayerScale, head on the class token; control: head on the mean over positions; exit=1),
`W7_findings/engine/repro_prestack_depth_eps.log`:

    read=cls  engine ADAM     eps: emb.weight n^-1   emb.bias n^-1   cls n^-1
    read=cls  engine SOAP     eps: emb.weight n^(-1/2)   emb.bias n^-1   cls n^(-1/2)
    (MUON as SOAP, SHAMPOO as ADAM: no L in any; read=mean prints the same four lines)
    read=cls  emb.weight step-1 gradient rms depth slope: engine +0.000, measured -0.493 +- 0.030
    read=cls  emb.bias   step-1 gradient rms depth slope: engine +0.000, measured -0.526 +- 0.039
    read=cls  cls        step-1 gradient rms depth slope: engine +0.000, measured -0.043 +- 0.035
    read=mean emb.weight step-1 gradient rms depth slope: engine +0.000, measured -0.011 +- 0.026
    MISMATCH

## Root cause

- Verified by probe (`W7_findings/probe_depth_explore.py`, `engine/probe_depth_explore.log`): the engine's answer does
  not depend on the read (class token vs mean) or on the optimizer (Adam, SOAP, Muon, Shampoo), and the stream's
  gradient carries no depth at either gradient scale:

      concat    cat             n^-1 | n^-1  <- ['cls', 'emb.bias']
      stream    blocks.stream   n^-1 | n^-1  <- ['cat']
      emb.weight: grad[training]=n^-1 grad[init]=n^-1 eps_gradient=n^-1

- Hypothesis (code read, no counterfactual run): a tensor gradient is one scale for all positions. The position
  select's backward (`primitives/reshape.py:245`, `RESHAPE_BACKWARD_SCATTER`) is the RMS over the whole tensor, the
  stream passes the identity path's L^0 on, and the positions concat (`primitives/concat.py:89`, `SLICE`) hands every
  part that scale. The unread positions get nothing by the identity path: only the L branch terms (each gamma ~ 1/L,
  independent at init) reach them, L^-1/2.
- The incoherent depth sum exists only in `solve._repeated_reads` (`solve.py:8311`), for a non-stream tensor every
  block reads (the GNN's `edge_encoder`); its docstring leaves stream tensors out ("stands for the stream at one
  typical layer"). So the GNN keeps the factor and the ViT drops it.

## Should also affect

- Any stack whose loss reads a strict subset of positions while a parameter writes only the others: ViT / DeiT / CaiT
  patch and position embeddings with a class-token read, BERT-style [CLS] classifiers' token embeddings, a
  last-token read. `pos_embed` is mixed (row 0 has the identity path); `cls_token` is right (-0.043 +- 0.035).
- Not measured here: SOAP / Muon / Shampoo's damped quantities (singular values share the gradient's depth exponent
  at the fixed rank 16); the trained 0 (agreed by both sides, referee's derivation only).
