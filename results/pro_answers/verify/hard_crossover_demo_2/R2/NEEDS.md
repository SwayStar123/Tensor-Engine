# R2 (O5, trained Gram) requests to NUM2 — optional, I do not wait

Shipped Engine arm (round-1 `TRAIN/common.py` path), real text, S=128, held-out batch of >= 32 windows, raw weights.
Per step t = 0,1,2,...,16, 24, 32 (every step up to 16 matters most):

1. **Mean share** of the final-norm output h (input of `out`): s_t = |mean_p h_p|^2 / mean_p |h_p|^2 (mean over
   all held-out positions), and the same for the input of each block's `attn_norm`/`mlp_norm` output (i.e. the
   inputs of wq and w1 per block) and of `wo`, `w2`. Also the top-1 eigen-share of the uncentred covariance.
2. **Softmax**: KL(p_unigram || pibar_t) and 1/sum pibar_t^2, pibar = mean softmax over held-out positions.
3. **Common-mean cotangent share** gamma_t at the final stream: |mean_p delta_p|^2 / mean_p |delta_p|^2,
   delta_p = dLoss/d(final stream x_p) (before the last RMSNorm) on a held-out batch.
4. Grid: width 128, 256, 512 at lr 2^-8 (B=8); width 256 at lr 2^-9 and 2^-7; width 256 at B=32, lr 2^-8.
   Prediction to test: the step at which s_t first exceeds 0.5 is width-independent at fixed base lr, moves ~1/lr
   with base lr (minus warmup), and barely with B.
5. The per-group lr / init std / multipliers the engine renders at widths 128, 256, 512 (name, shape, lr, std of the
   initial weight), so the width exponents are on file.
