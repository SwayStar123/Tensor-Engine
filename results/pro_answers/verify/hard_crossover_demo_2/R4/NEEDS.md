# R4 (O7 joint rows) requests to NUM2 -- optional, R4 does not wait
None blocking. R4 computes its own kernels on the shipped Engine arm (stream-level JVPs, widths 64-256, P = 512).
If NUM2 has spare time: the joint first-step change of the final normed stream, rms(dh_L) per unit base lr, and the
head's own first-step logits RMS, at width 256 (head_dim 64), S = 1024, B = 4 and 16, real text, Engine init
(first-order, sign step, engine lr per group). R4's formula predicts both from kernels.
