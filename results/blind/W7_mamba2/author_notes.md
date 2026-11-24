# W7 mamba2: author notes (not shown to blind solvers)

Status: **frozen** (`engine/freeze.done` exit=0, commit 36fae2e31), with concessions. `derive_for(graph, ADAM)`,
`parameterize(..., ADAM)`, default assumptions and gauge, axes width (32, 64) and depth (1, 2), example input
2 x 8 x 3 (`{"x": "BTF"}`). The table covers all 22 parameter tensors (`names.json`: every torch name maps to itself).
No knobs: every multiplier is 1, `derivation.factors`, `issues` and `undetermined` are empty (no files written, no
`.error.txt`).

Kept from Mamba-2 (mamba_ssm `Mamba2Simple` / `ssd_minimal`): projections to z, x, B, C, dt from the normed input; a
depthwise causal conv (K = 4, with bias) + SiLU on x, B, C; per-head scalar decay exp(dt A) with A = -exp(A_log)
trainable; dt_bias with the log-uniform [1e-3, 0.1] dt init; the SSD recurrence over a (heads x headdim x N) state with
B, C shared over heads (ngroups = 1); D skip; gated RMSNorm(y * SiLU(z)) (norm_before_gate = False); out_proj; pre-norm
residual blocks; heads grow with width at fixed headdim 16. Task: per-position regression (MSE) on continuous inputs.

## Refusals and crashes (each with its repro, run through the probe queue; logs in `engine/<repro>.log`)

Faithful model first (both SSD forms), then one concession per refusal. Probe logs of each step: `engine/old/`.

1. `repro_block_shape_loop.py` (refusal): the recurrent form's loop `for i in range(1, x.shape[1])` in a depth-stacked
   block. `FrontendError: block Block: cannot compare executed graph: FX tracing failed ('AugmentedProxy' object cannot
   be interpreted as an integer); torch.export tracing also failed: missing a required argument: 'h'`. The depth-stack
   check traces the block symbolically without inputs, so any shape-dependent Python int in a block fails.
   Concession: loop over the constant `SEQ`.
2. `repro_block_shape_mask.py` (refusal, same cause): ssd_minimal's `torch.tril(torch.ones(T, T))` with T from the
   input shape. `... FX tracing failed (ones() takes 1 positional argument but 2 were given); torch.export tracing also
   failed: missing a required argument: 'h'`.
3. `repro_fused_in_proj.py` (refusal): Mamba-2's fused in_proj (one Linear to 2e n + 2N + H, split by sizes).
   `FrontendError: in_proj: (72, 136, 264) is not a power law along width (e.g. a logarithm of a size)` (model:
   `(148, 280, 544)`). Concession: five Linears z_proj, x_proj, B_proj, C_proj, dt_proj, the row blocks of in_proj
   (same function, separate parameter groups). The conv over the concatenated xBC (2n + 2N channels, same issue) is
   split likewise into conv_x, conv_B, conv_C (exact for a depthwise conv).
4. `repro_A_log_spread.py` (refusal, W6 #1 still open): `A_log = log(Uniform(1, 16))` per head.
   `FrontendError: exp: value-changing map exp of parameter 'A_log' requires a fixed O(1) initial constant`.
   Concession: A_log = log(4) in every head (`A_INIT`), still trainable.
5. `repro_exp_nonpositive.py` (refusal, W6 #2 still open): Mamba's decay exp(dt A), dt = softplus(.) >= 0, A < 0.
   Even exp(-softplus(W h)) with h an RMSNorm output (= sigmoid(-W h), in (0, 1]) is refused: `FrontendError: exp: exp:
   exp is Lipschitz and bounded only on a bounded input range, and the graph derives neither a bounded range nor a
   sub-Gaussian law at init for its input neg (...)`. The engine has no sign reading (softplus >= 0, -exp < 0). (With the
   gate on the raw Gaussian input instead of a normed one it traces.) `probe_decay.py` tried the exact alternatives:
   `sigmoid(-s) ** exp(A_log)` -> `pow_1: a power with a tensor exponent has no scale rule`; `exp(logsigmoid(-s) *
   exp(A_log))` -> `unsupported op log_sigmoid`; via `torch.log` -> `log has no scale rule`; clamp -> `unsupported op
   clamp`. Concession: **dt = sigmoid(logit + dt_bias)** in place of softplus, dt_bias initialised to the logit of the
   same log-uniform dt (so dt at init is exactly Mamba-2's; softplus(s) and sigmoid(s) agree to first order for s << 0,
   but dt is capped at 1). This keeps A_log trainable; the alternative (keep softplus, fix A = -1 so the decay is
   sigmoid(-s), W6's choice) would have dropped A_log.
6. `repro_einsum_multi.py` (refusal): ssd_minimal's multi-operand einsum. `FrontendError: einsum: einsum
   'bln,bsn,bsp->blp' is lowered for one or two operands`. Pairwise einsums work (quadratic probe).
7. `repro_masked_fill_layout.py` (refusal, W6 list): the segsum mask. `FrontendError: masked_fill: operation
   masked_fill does not handle non-token physical layout`. Multiplying by a 0/1 tril instead gets further.
8. `repro_constant_in_block.py` (refusal): a module-level constant mask tensor used in a depth-stacked block.
   `FrontendError: the builds trace differently at blocks_0__tensor_constant0`. A registered buffer gets further.
9. `repro_exp_cumsum.py` (refusal; ends the quadratic form): exp of a prefix sum of bounded decay logs (each in
   (-1, 0), fixed 8 positions). `FrontendError: exp: exp: exp is Lipschitz and bounded only on a bounded input range,
   and the graph derives neither a bounded range nor a sub-Gaussian law at init for its input cumsum (...)`. Same for
   exp(cs_l - cs_s) ("for its input sub") and exp(cs) * exp(-cs) products (`probe_quadratic.log`, `old/7_*`). The
   prefix-product form needs a tensor division (W6 #6). So the quadratic masked-kernel SSD form is refused outright;
   the case uses the recurrent form. `probe_quadratic.py` is kept as run against an earlier model.py.
10. `repro_double_unsqueeze.py` (refusal): the per-head state write `x.unsqueeze(-1) * B.unsqueeze(2).unsqueeze(2)`
    on (b, T, H, P) x. `FrontendError: mul: broadcast expansion along pos axis 2 is not modelled` (an inserted axis
    followed by another inserted axis is read as a position).
11. `repro_select_unsqueeze.py` (refusal, W6 #7): the per-step `dt[:, t].unsqueeze(-1) * x[:, t]` after a position
    select. `FrontendError: mul: broadcast expansion along pos axis 2 is not modelled`. Concession (10, 11): compute the
    write and the decay for all positions before the loop, select inside it (same arithmetic).
12. `repro_two_sided_broadcast.py` (**crash**, W6 #4 still open): `x.unsqueeze(-1) * B.unsqueeze(2)` with both sides
    broadcast. `FrontendError: mul: duplicate tensor 'mul_copies_source'` (a `ValueError` from `graph._tensor` via
    `expand_copies`, frontend.py:7125, wrapped by `visit`). Concession: `B.unsqueeze(2).expand(-1, -1, inner, -1)`.
13. `repro_conv1d_token_layout.py` (**crash** in the graph check, W6 #8 still open): Mamba's depthwise `nn.Conv1d` on the
    transposed token layout. `FrontendError: graph check could not run an engine op: Given groups=32, weight of size
    [32, 1, 4], expected input[2, 6, 32] to have 32 channels, but got 6 channels instead`. Concession: `CausalConv`,
    the same conv as pad + unfold windows (weight C x 4 = Conv1d's C x 1 x 4 squeezed; model.py's smoke test checks
    it against `F.conv1d` to 1e-6).
14. `repro_heads_after_unfold.py` (refusal): splitting x into (heads, headdim) after the unfold conv. `FrontendError:
    reshape: reshape changes the features of a tensor whose positions come from a conv or flatten (a recorded physical
    layout ['batch', 'pos', 'feat']); splitting its features needs a redistribution rule`. Concession: x stays
    (b, T, 2n); each head's dt and decay are copied to its 16 channels with `repeat_interleave(HEADDIM)` (the smoke test
    checks the scan against a per-head ssd_minimal reference).
15. `repro_param_repeat_interleave.py` (refusal): the per-head D copied to channels. `FrontendError:
    repeat_interleave: operation repeat_interleave on parameter 'D' is not an elementwise map`. Concession: D per
    channel (shape 2n), i.e. mamba_ssm's `D_has_hdim=True` option.
16. `repro_stack_full.py` (refusal in the derivation): the scan's 8 states collected with one `torch.stack` (the
    final model otherwise). `DerivationError: stack_1: concat forward term F[unsqueeze_6] has no positivity
    classification ([Key(op_kind='concat', direction='forward', source='concat_forward', index=0, role='x2')])`.
    `claims/positivity.py` lists concat roles x0 / x1 only. Smaller reductions (a stack of 3-8 states with fixed or
    data-dependent decay, with and without a depth stack) all derived, so the repro is the full model. Concession:
    pairwise `torch.cat` per step (same tensor).
17. `repro_export_rms_norm.py` (refusal, off the case's path; met in `probe_decay.py`): a forward FX cannot trace
    (`reshape(*h.shape[:2], -1)`) falls back to torch.export, whose graph holds `torch.rms_norm`. `FrontendError:
    unsupported op _VariableFunctionsClass.rms_norm at h in module L['self'].norm (RMSNorm)`.

Net concessions in model.py: separate projections and convs (exact), constant A_log init, **sigmoid dt** (the one
function change), per-channel D (a Mamba-2 option), loop over constant SEQ, unfold conv (exact), all-positions write /
decay with an explicit expand and per-step `torch.cat` (exact), recurrent form only. Also (choices, not refusals):
normal init std fan_in^-1/2 (mamba_ssm: kaiming-uniform), conv bias 0, no 1/sqrt(L) out_proj rescale, D = 1.

## Engine output worth a look (not fixed)

- B_proj / C_proj init n^-1 (readout init for the fixed 8 outputs), so B and C entries are n^-1/2 at init and the SSD
  term is ~n^-1 below D x (W6 saw the same). Mamba-2 practice keeps B, C at O(1).
- eps: conv_B.weight and conv_C.weight get L^-1 n^(-3/2) while their biases and conv_x.weight get L^-1 n^-1; dt_proj,
  dt_bias and A_log get L^-1 n^-2. Head eps 1, encoder eps n^-1, out_proj eps n^-1 (no L).
- dt_bias and A_log: init "1" (constant-init, read as fixed O(1) constants by "regular map of a constant parameter"),
  lr 1, wd 1. The exp's input dt A is read sub-Gaussian ("sub-Gaussian input at exp_1"), not bounded, although dt is
  a sigmoid and A a constant-init parameter.
- out_proj: init L^-1 n^(-1/2), lr L^-1 n^-1, wd L n; the depth factor sits only there.
- Lint: four gauge symmetries per block (C_proj x c / conv_C x c^-1, B_proj / conv_B, x_proj / conv_x, and the
  pre-norm gain against all five projections), plus norm gain / out_proj and stream / encoder; all genuine for this
  architecture. "correlated operands do not cancel" lists the whole scan (mul_6 ... add_11); six "common part of copy
  sum" statements at the expands and repeat_interleaves.
- Knob mapping: none (no multipliers, no factors).
