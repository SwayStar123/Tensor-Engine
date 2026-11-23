# P420 mamba: author notes (not shown to blind solvers)

Status: **partially refused**. The frozen model is Mamba with the state matrix fixed at A = -1 (no `A_log` parameter)
and the depthwise conv written as unfold windows. Everything else is Mamba: in_proj split x/z, causal depthwise conv
+ SiLU, input-dependent Δ (softplus of a low-rank dt projection with bias), B, C, ZOH recurrence over time, D skip,
SiLU(z) gate, out_proj, pre-norm residual, final RMSNorm, untied head. Frozen at origin/cl-train-v43 (10bb50f),
`derive_for(graph, ADAM)`, `parameterize(..., ADAM)`, default assumptions and gauge, axes width (32, 64) and
depth (1, 2), example batch 2 x 6 tokens. No knobs: `derivation.factors` is empty and every multiplier is 1.

## Refusals (verbatim; each probed through the queue)

1. **S4D-real init of A** (Mamba's `A_log = log(1..N)` per state), `A = -torch.exp(self.A_log)`:
   `exp: value-changing map exp of parameter 'blocks.0.mixer.A_log' requires a fixed O(1) initial constant`.
   Repro: `A_log = nn.Parameter(torch.log(torch.arange(1, 5.)).repeat(n, 1)); torch.exp(A_log)`. A constant
   `A_log` init passes this check.
2. **exp(Δ·A) with Δ = softplus(dt_proj(dt_in(x)))** (Mamba's decay, any A): `exp_1: exp is Lipschitz and bounded only
   on a bounded input range, and the graph derives neither a bounded range nor a sub-Gaussian law at init for its
   input getitem_5 (e.g. exp of an exp, of a random linear map or gain of an unbounded input (stacked linear maps
   W2 W1 x: ...), ... a product of two unbounded factors, ...), so no rule reads it; bound the input first (e.g.
   through a tanh or a sigmoid)`. The engine does not use Δ > 0, A < 0 (decay in (0, 1]).
3. **Bounded Δ but broadcast over the states**: with Δ = sigmoid(s), `torch.exp(delta.unsqueeze(-1).expand(-1, -1, -1,
   N) * A)` is refused the same way ("for its input mul"), and even `torch.exp(-sigmoid(s).unsqueeze(-1).expand(...))`
   ("for its input neg"). Engine gap: `primitives/expand.py` derives no entry tail (base `entry_tail` returns None
   unless `keeps_entries`), so a copy of a bounded tensor is not bounded. Without the expand,
   `torch.exp(sigmoid(s) * -torch.exp(A_log))` with a per-channel constant-init `A_log` traced (run 5).
4. **Two-sided broadcast product crashes** (engine bug, internal error):
   `(delta * x).unsqueeze(-1) * B.unsqueeze(2)` gives `mul_1: duplicate tensor 'mul_1_copies_source'`
   (`ValueError` from `graph._tensor`: both operands go through `expand_copies`, which names its reshape
   `n.name + "_copies_source"`, frontend.py:7125). Workaround: expand one side explicitly (`states(...)`).
5. **Exact decay as a power** `sigmoid(-s) ** exp(A_log)` (= exp(softplus(s) A)): `pow_1: a power with a tensor
   exponent has no scale rule`.
6. **Prefix-product form** `P = decay.cumprod(1); h = P * (drive / P).cumsum(1)`: `truediv: division of two tensors is
   not supported`.
7. **Per-step readout** `(h * C[:, t].unsqueeze(1)).sum(-1)` inside the loop: `mul_2: broadcast expansion along pos
   axis 1 is not modelled` (the inserted axis after a position select is read as a position). Workaround: concatenate
   the states over time, then contract with `C.unsqueeze(2)`.
8. **Depthwise `nn.Conv1d` on a transposed token-layout tensor** (Mamba's own layout; engine bug in the graph check):
   `graph check could not run an engine op: Given groups=64, weight of size [64, 1, 4], expected input[2, 6, 64] to
   have 64 channels, but got 6 channels instead`; also with `.transpose(1, 2).contiguous()`. Smallest repro:
   `Linear(3, w)(x).transpose(1, 2)` -> `Conv1d(w, w, 3, groups=w, padding=2)` -> crop `[:, :, :T]` -> transpose ->
   `Linear(w, 5)`, traced with `{"x": "BTF"}`: same error at `groups=8`. `convolution_module` (frontend.py:4271) checks
   the axis roles but not the physical layout, so the executor runs the conv on (B, T, C). Workaround: the unfold form
   (same function; model.py's smoke test asserts it equals `F.conv1d` to 1e-6).

## Concessions in model.py, and why they keep the architecture

- A = -1 fixed, no `A_log` (refusals 1-3, 5, 6): exp(-softplus(s)) = sigmoid(-s) exactly, so the forward pass is
  Mamba's at A_log = 0 for every channel and state. Lost: A's training and the per-state decay spread. The input-dependent
  forgetting (selection) is exact. Traceable alternative not frozen: per-channel trainable A with Δ = sigmoid(s).
- Conv as unfold windows; `conv_weight` (2n x 4) is Conv1d's (2n x 1 x 4) weight squeezed (refusal 8).
- Mamba's `x_proj` (inner -> dt_rank + 2N) is three Linears `dt_in`, `B_proj`, `C_proj`: its row blocks, the same
  function, separate parameter groups (chosen up front, untested: a split of an n/16 + 8 output dim is no single power law).
- dt_rank = n/16 grows with width (Mamba's ceil(d_model/16)).
- Explicit loop over 6 positions with `torch.cat` (refusal 7 shaped the readout).
- Init: normal std fan_in^-1/2 (Mamba: kaiming-uniform defaults), embedding std 1, no 1/sqrt(L) out_proj rescale,
  conv bias 0; dt_proj bias is Mamba's inverse-softplus of log-uniform dt in [1e-3, 0.1].
- Untied head (a tied one would add a free factor).

## Engine output worth a look

- `derivation.undetermined` crashes: `ValueError('cannot capture final desiderata: variables absent from solver call:
  Dlocal[blocks.0.mixer.in_proj.weight], Dprop[...], Dprop_grown[...], Dshared[...], mu[...], sigma[...]')`
  (`engine/undetermined.error.txt`); the table itself is complete.
- B_proj / C_proj get readout init n^-1 (4 fixed outputs), so the scan's output is about n^-1 below D·x at init.
  The step-size path then gets eps L^-1 n^-2 (dt_in, dt_proj weight and bias) against n^-1 elsewhere: consistent with
  B, C ~ n^-1/2 entries multiplying the gradient into Δ, but the most unusual entries in the table.
- `conv_weight` init 1, lr 1 (fixed fan-in 4); out_proj carries the depth factor (init and lr L^-1, wd L n).
- Lint: gauge symmetries B_proj x c / C_proj x c^-1 and dt_in x c / dt_proj x c^-1 (expected for this architecture).
- Many "correlated operands do not cancel" and "common part of copy sum" statements from the states broadcast.
