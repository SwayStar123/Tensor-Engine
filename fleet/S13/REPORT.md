F200-S13 | DONE | 1 finding (P): init-scale gradient of a tensor every block reads is summed over depth as independent even when no per-block draw separates the copies (eps exponent off by L^1/2); rest of the stream/frontier read clean

# F200-S13: stream / frontier primitives, static soundness read

Master bbf02df. Setup: `pip install -e '.[torch,dev]'`, `apt libgmp-dev libuv1-dev cmake`, elan + `python tools/build_core.py`
(core built; without it every stream graph refuses, as designed). ~45 min, one session, no engine edits.

## F1 (P) Repeated reads of an out-of-block tensor are CLT-summed over depth at init, whatever lies between

- **Where:** `tensor_engine/solve.py:11356` (`_depth_sums`): under `GradientScale.INIT` every read of `_block_reads`
  that is not a built gate read takes `Coherence.INDEPENDENT`; the docstring's reason (`solve.py:11333`, "each
  block's own random weights") is not checked. The coherent (`depth_tied`) reading two lines above is ignored for
  the init scale.
- **What:** a tensor computed before the stream and read by every block's update with no per-block random draw on
  the path (a plain `residual`, or `hyper_residual` through a positive write `C`) receives
  `sum_l factor * g_l` with `g_l` the stream gradient, identical (plain residual: exactly) across layers. The sum
  is coherent: `L * L^-1 = L^0`. The engine reports `grad = n^-1` (right) but `eps_gradient = L^(-1/2) n^-1`, so the
  Adam eps of everything upstream of the read shrinks by `L^(1/2)` relative to the gradient it is added to.
- **Repro:** `python p2_residual_baseline.py` (got `U_down eps_gradient=L^(-1/2) n^-1`, `depth_tied=('res',)`;
  expected `n^-1`), `python f1_numeric.py` (the executed init gradient of the branch: 9.974e-05 at L = 4, 16, 64,
  256, three seeds: flat). Same exponent in the mHC variants, `python p1_tied.py` (log `p1.out`): branch outside
  (`U_down`), and the mixing's logits outside the stream (`W_res_out eps_gradient=L^(-1/2) n^-1`; one Sinkhorn
  matrix used by every block). The two mHC variants are read by argument only (positive `C`, slowly varying stream
  gradient), not measured.
- **General fix:** the init coherence of a repeated read is independent only where a per-block draw
  (`roles._per_block`) or a mean-zero block mean (`roles._block_means`) lies between the read and the stream;
  otherwise the update's own depth coherence (aligned for `identical_writes` / carried means). No case per primitive.
- **Refusal that makes it sound now:** report the init gradient of such reads as undetermined (no eps sizing)
  unless every path from the read to the stream passes a per-block mean-zero draw.

## Checked and clean

- `hyper_residual`: `FIXED_MIXING` stays stated when depth-tied (`own_stated` returns `assumes` whole; only the
  sum-rule premise drops it, where the coherent claim needs none); growing stream axis refused; mixing without a
  `mixing_bound` refused; backward `M g` bounded by the stream count (column-stochastic products), n fixed.
  An identical branch under per-block positive writes is read coherently through `write_means` (factor `L^-1`).
- `sinkhorn`: eps = 0 column sums exact for every `iters >= 1` (last step normalises columns); first-step moments
  refuse outside n = 4, `moments.premises(iters, eps, sigma)`; a declared iteration growth is stated as unchecked
  against the traced K.
- `mix`: targets with weights lacking a `mixing_bound` refused at first step; pair values refuse first step;
  coherent vs CLT sum decided by provenance, `ORTHOGONAL_TERMS` stated otherwise.
- `scan`: growing extents refused (three reasons); fixed-extent cumsum / cumprod leave exponents unchanged
  (`p3_scan.py`), `PREFIX_PRODUCT_ROWS` stated for products; first step and `predict` refuse.
- `stream`, `stream_map`, `depth_stack`, `depth_push`: identities / residual rules; `UNCORRELATED` stated unless tied.

## Not checked (time)

`delta_rule` (header only), `depth_read` beyond its rule expressions, the torch frontend's handling of
`torch_ops.sinkhorn(iters=...)` (the `Surface` lists only `eps` as numeric), positive-eps Sinkhorn with a mixing
shared across blocks, numeric confirmation of F1's two mHC variants.
