F200-S05 | DONE | 4 silent graph-vs-model differences in the fx trace and graph check (1 W, 2 P, 1 C); the per-op argument reads probed were clean

# F200-S05: static soundness read of `tensor_engine/frontend.py` 1-3500

Master bbf02df, torch 2.16.0, CPU. Read: the module head, `_Recorder`, `Traced.check_forward` and its folds, `trace`,
the stack-edge checks, `_canonical`, `_check_graph` and its helpers, `_fx_trace`, `_refold_convolutions`,
`_canonical_norms`. Lines 700-1620 and 2800-3360 (setup plumbing, state encoding) were skimmed, not audited.

**The verified core was not built**: `tools/build_core.py` failed in this VM (after installing elan, Lean's runtime
build refused the system GMP: it wants GMP >= 6.3.0, and I did not retry within the time box), so every
probe ran on the engine's conservative path. Refusals quoted as "verified core unavailable" may be accepted with the
core; the four findings do not go through the core.

Severity as used here (the task did not define the letters): W = coefficients derived for another function,
P = an unstated premise, C = the check cannot see it, coefficients unchanged, V = validation only.

Repros: `python fleet/S05/repro_f*.py` after `pip install -e '.[torch,dev]'`. Each prints got vs expected.

## Findings

### F1 (W) A forward that branches on plain Python state it mutates
`repro_f1_python_state.py`. `self.calls += 1; if self.calls > 200: h = h * 0.0`. Trace, `apply_multipliers` and
`init_` all accept; the graph is the first branch; from call 201 the module runs the other one (fc1 dead).
- Where: `_state_restored` (frontend.py:2050-2055) restores registered tensors only, by design ("Kept as the run left
  them: plain attributes"); `check_forward` (1113-1152) compares `_forward_state` between setup calls, never across a
  forward. The trace's own forwards (about ten on the base build) all took one branch.
- Same class: a list cache read on the next call, a schedule read from an attribute the forward advances.
- General check: the positive certificate "one forward leaves `_forward_state(model)` unchanged", taken on the
  isolated copy in `trace` and `check_forward`. It covers buffers, parameters and plain attributes with one digest.
- Refusal: "the forward changes its own forward state (<attribute path>): the graph is one of several functions".

### F2 (P) fx drops context managers; a zero gradient hides a dropped `torch.no_grad()` block
`repro_f2_no_grad_block.py`. `with torch.no_grad(): g = torch.tanh(h)` then `fc2(h + g)`. fx records the block's ops
as ordinary nodes (frontend.py:3407), so the graph has no `stop_gradient`. With a random head the gradient check
refuses (difference 0.27). With a zero-initialised head, accepted: every upstream gradient is zero in module and graph
alike (`_compare_one_projection_gradients`, 2398-2475, compares at the one init point).
- Narrower than it looks: a parameter used only inside the block is still refused (None against a zero gradient).
- Same mechanism, severity C: `with torch.autocast("cpu", dtype=torch.bfloat16)` around a linear is accepted and
  the graph is plain.
- General check: certify gradient structure, not gradient values: per recorded node, `requires_grad` in a
  grad-enabled record run of the module equals the graph's (a stop-gradient is exactly a node whose inputs require
  grad and whose output does not). Independent of the init point.
- Refusal: "node <n> carries no gradient in the module but does in the graph: write `.detach()`".

### F3 (P) `generator=` is unread: a reseeded draw is a fixed table, read as a fresh draw
`repro_f3_reseeded_generator.py`. `torch.randn(h.shape, generator=torch.Generator().manual_seed(0))` returns the
same values on every call and for every batch; the graph reads a per-call standard-normal data input `randn`.
- Where: the graph check cannot see it: `_ReplayedDraws` (2555-2571) hands the module the recorded draw whatever the
  call's keywords are. The builder's `random_draw` (past line 3500) accepts the keyword.
- General check: a draw is data only if it moves a global generator: replay the node twice under `_Draws` /
  `generator_states` and require `drew`; equivalently bind the call to `torch.randn`'s signature and accept
  `generator=None` only.
- Refusal: "randn with generator=: the draw's law across calls is the generator's state, which the trace does not
  read".

### F4 (P) A non-tensor forward argument the example omits is specialised to its default
`repro_f4_default_argument.py`. `forward(self, x, linear: bool = False)` with `if not linear: h = tanh(h)`.
fx fails on the branch, Dynamo export (3421) specialises `linear=False`, the trace is accepted and nothing in
`graph.stated` names the argument. A training loop passing `linear=True` runs a function the graph is not.
- Note: the example is the declared call, so this is a missing statement more than a wrong graph.
- General check: bind `inputs` to `inspect.signature(m.forward)`; every parameter not bound by the example and
  not a traced placeholder is a specialised constant.
- Refusal or statement: refuse, or record `Stated("fixed forward argument", "linear=False at every call")`.

## Checked and clean (probed through `trace`; refused or read correctly)
- Unread-flag probes: `F.softplus(threshold=)` refused; `F.gelu(approximate="tanh")` read as `gelu_tanh`;
  `F.normalize(p=1)` refused, `eps` read; `F.layer_norm` / `F.rms_norm` `eps` read; `F.dropout(training=False)` and
  `p=0` read as identity, `training=True` as dropout; `elu(alpha)`, `celu`, `rrelu` refused.
- Inactive-at-init value ops: `clamp`, `hardtanh`, `nan_to_num`, `where`, `masked_fill`, `threshold`, `round`,
  `floor`, `half()`, `long()` all refused (some only for want of the core: unverified with it).
- Random draws: `normal_(5, 3)`, `uniform_`, `bernoulli`, `rand_like`, literal-shape `randn` refused; a module-held
  generator with a literal shape refused by the graph check; Python and numpy RNG covered by `drew` (3404-3410).
- Grad modes: `no_grad` over the whole trunk, `set_grad_enabled`, `register_hook` refused; `.detach()` read as
  `stop_gradient`.
- Read only: `_Recorder` SDPA `enable_gqa` positional index 7 matches the signature; `_reduced_dims` /
  `_norm_statistic` refuse `var` without `unbiased=False` / `correction=0` and any extra keyword;
  `_refold_convolutions` compares bias identity, stride, padding, dilation, groups and padding mode before folding;
  `_check_stack_edges` refuses a block returning several stream-shaped tensors or called with another structure.

## Not covered
- Stack detection past line 3500 (`repeated_blocks`, `_check_stack_connections`) and all per-op argument handling
  in `_Builder`: only the probes above touched them.
- `nn.EmbeddingBag(max_norm=)`: `renormalised_table` (712-722) saves the table for `nn.Embedding` and the
  functional forms only, not the `EmbeddingBag` module. Unconfirmed: the probe was refused earlier ("lowered call
  reads ids"), so whether a build's table can be left renormalised was not reached.
- `_FloatDtype` (2509-2552) makes floating casts identities in the module's check run; `half()` was refused by the
  builder, other lossy casts were not probed.
