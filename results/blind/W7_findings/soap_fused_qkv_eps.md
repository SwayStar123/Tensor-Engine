# (a) SOAP sizes a fused matrix's eps on its smallest row block (engine 36fae2e31)

Case `W7_vit_ls_soap` (siblings `W7_vit_ls` Muon, `W7_vit_ls_shampoo`); paths relative to `results/blind/`.

## Cells (width exponent of eps)

| cell | SOAP | Muon | Shampoo | measured (referee; this repro) |
|---|---|---|---|---|
| `blocks.*.attn.qkv.weight` eps | **-1/4** | +1/4 | +1/2 (the square) | init +0.242 +- 0.027, trained +0.24 .. +0.31; +0.292 +- 0.030 (query rows alone -0.279 +- 0.054; -0.233 +- 0.034) |
| `blocks.*.attn.qkv.bias` eps (Adam in all three) | -5/4 | -5/4 | -5/4 | value rows -0.76 / -0.79, query rows -1.28 / -1.23; trained -0.66 .. -0.69 |

Only SOAP's weight cell is wrong. The bias cell is the per-entry smallest reading (referee: convention at init, -3/4
trained); the engine states `eps below the trained gradient` on it.

## Repro

`W7_findings/repro_soap_fused_qkv_eps.py` (one pre-norm attention block, fused qkv, head on token 0; exit=1),
`W7_findings/engine/repro_soap_fused_qkv_eps.log`:

    engine SOAP     qkv.weight eps = n^(-1/4)   qkv.bias eps = n^(-5/4)   qkv.weight init = n^(-3/4)   proj.weight eps = n^(-1/4)
    engine MUON     qkv.weight eps = n^(1/4)   qkv.bias eps = n^(-5/4)   qkv.weight init = n^(-3/4)   proj.weight eps = n^(-1/4)
    engine SHAMPOO  qkv.weight eps = n^(1/2)   qkv.bias eps = n^(-5/4)   qkv.weight init = n^(-3/4)   proj.weight eps = n^(-1/2)
      qkv.weight sqrt(v_hat), rms of its 20 entries        width slope +0.292 +- 0.030
      qkv.weight ||G||_F / sqrt(20), query rows            width slope -0.233 +- 0.034
    SOAP qkv.weight eps along width: engine -0.250, measured +0.292 +- 0.030
    MISMATCH

## Root cause (verified by probe: `W7_findings/probe_qkv_explore.py`, `engine/probe_qkv_explore.log`)

- `calculus.Rotated` declares no `row_blocks` (the `Transform` default None, `calculus.py:588`); `Orthogonal` declares
  `SPANNED_BAND` (`:2175`), unblocked `Kronecker` at e_l + e_r <= 1/2 `SPANNED` (`:2478`).
- `solve.eps_readings` (`solve.py:3088`) reads anything outside `WHOLE_MATRIX_EPS` (`:2987`), None included, as a
  per-entry eps and adds every row slice's gradient at both gradient scales to the readings it takes the minimum of.
  The q / k slices at init are n^-1/2 below the v slice, so SOAP's `eps_gradient` is the query rows':

      qkv.weight: transform Rotated row_blocks=None whole_matrix_eps=False
        grad[training]=n^(-3/4)  grad[other]=n^(-3/4)  eps_gradient=n^(-5/4)   slices at init: ['n^(-5/4)', 'n^(-5/4)', 'n^(-3/4)']
        transform.eps(whole n^(-3/4), fi=n, fo=n) = n^(1/4)
        transform.eps(eps_gradient n^(-5/4), fi=n, fo=n) = n^(-1/4)

  SOAP's sqrt(v) lives in the eigenbases of one L, R of the whole matrix: its entries are the stacked gradient's
  singular values, which the heaviest block sets, as `Rotated.eps` itself computes on the whole gradient (n^1/4).
- Counterfactual in the probe process only (`Rotated.row_blocks = SPANNED`): SOAP's qkv.weight eps becomes n^(1/4),
  every other cell unchanged. `parts.row_block_steps` stays silent (the slices agree at training scale) and
  `row-block spectra comparable` is stated for SOAP although no share is declared.

## Should also affect

- Verified: a fused qkv under SOAP (this block; the ViT). Hypothesis, not run: `nn.MultiheadAttention`'s `in_proj`
  and any fused projection whose slices differ only at init, under SOAP or any other None share (`SHAMPOO2` and
  `Kronecker` with e_l + e_r > 1/2 or blocked; an `Elementwise` moment outside ENTRY / ROWS / FACTORED / COLUMNS).
- Not reproduced here: the trained slopes (referee's only).
