# Width and the butterfly — preregistration, 2026-10-29

Written and committed before any run of `experiments/width_butterfly.py` (task 17 part 3). All outcomes are reported.

**Theory being tested.** Two runs a, b sharing init and data, differing only in rounding (precision or reduction
order). If both converge, at fixed step t, to the same limit conditional on the shared init's fixed-dimensional random
variables (`LimitModel(fluctuations=True)` keeps exactly these: zero-LLN fixed-dimension moments), with fluctuations
O(n^-1/2) around it, then |f_a - f_b| <= |f_a - f_inf| + |f_inf - f_b| + D_inf(u) = O(n^-1/2) + D_inf(u), where
D_inf(u) is the precision's effect on the limit itself (coherent fixed-dimension roundings, e.g. bf16 logits; O(u)).
Divergence grows from a seed s(n) ~ u n^-sigma at rate lambda, so D(t, n) ~ min(s(n) e^(lambda t), C n^-1/2) + D_inf.
t* = (ln(C/u) + (sigma - 1/2) ln n) / lambda: its sign in n is that of sigma - 1/2 (lambda width-independent assumed).
SP at a fixed lr has no limit; SP with lr ∝ 1/n has one conditional on its O(1) random init function, so its
same-seed null does not shrink with n while its precision divergence does.

**Setup.** `tensor_engine.model_zoo.torch_models.MLP` (32 -> n -> n -> 10, ReLU), widths n = 64, 128, 256, 512, 1024,
2048; teacher-labelled Gaussian inputs (fixed random 2-layer teacher, 10 classes), cross-entropy, Adam (0.9, 0.99),
base eps 1e-12, batch 64, 300 steps, linear warmup over 15 steps, one fixed data stream for every run, 1024 held-out
inputs. Threads 2. Arms:
- `engine`: `trace` at (64, 128), `derive`, `parameterize(.., ADAM)`, `Traced.init_`, `apply_multipliers`,
  `Traced.param_groups` (the shipped path, as `experiments/lr_transfer.py`);
- `sp`: PyTorch default init, one lr for all parameters, fixed across widths;
- `sp_inv`: as `sp` with lr = lr_sp * 64 / n.
Base lrs: best held-out loss at n = 64, seed 0, over 2^-12 .. 2^-5 (engine and sp separately).
Variants per (arm, n, seed in {0, 1, 2}): `ref` (fp32), `bf16` (`torch.autocast("cpu", bfloat16)`, fp32 master weights
and Adam state), `reorder` (fp32, each batch's rows permuted by a fixed per-step permutation: changes only the order of
the batch reductions, hence only rounding).

**Statistics.** At steps 1, 3, 10, 30, 100, 300: D_f = RMS(f_a - f_b) / RMS(f_ref) over held-out logits; for fc2 and
head, D_W = ||dW_a - dW_b||_F / ||dW_ref||_F with dW = W_t - W_0. Pairs: (ref, bf16), (ref, reorder), and the null
(ref seed s, ref seed s+1 mod 3: different init, same data). Sanity: a repeated `ref` run must be bitwise equal.
Width slope: per seed, least-squares slope of log D vs log n over all six widths; report mean and [min, max]. A
diverged run (non-finite loss) is reported as such and excluded from that slope.

**Predictions (final step, slopes vs n).**
- H1 engine, bf16 pair, D_f: slope in [-0.75, -0.15] (-1/2 plus a possible O(u) floor D_inf).
- H2 engine, reorder pair, D_f: slope in [-1.25, -0.25] (-1/2 if saturated; -sigma - d(lambda t)/d ln n before).
- H3 engine and sp_inv: precision D_f <= 1.2 x null D_f at every width (precision divergence never exceeds seed).
- H4 engine null D_f: slope in [-0.75, -0.25].
- H5 sp and sp_inv null D_f: slope in [-0.25, 0.25] (the SP init function is O(1) random).
- H6 sp_inv, bf16 pair, D_f: slope in [-0.75, -0.15].
- H7 sp (fixed lr), bf16 pair, D_f: slope > -0.25, or instability at large n (no width taming).
- H8 engine, bf16 pair, fc2 D_W: slope in [-0.25, 0.25], and D_W > 10 D_f at n = 2048 (weights not tamed).
- H9 (sign check, engine bf16): sigma = -(slope of D_f at step 1); t* (first checkpoint with precision D_f >= 0.5 x
  null D_f) is non-increasing in n if sigma < 1/2 and non-decreasing if sigma > 1/2. No band on t*'s size.
A prediction outside its band is recorded as refuted, with the numbers.
