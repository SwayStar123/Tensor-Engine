# Frontend audit (fx / ATen tracing, graph-equals-model check)

Read-only audit of `tensor_engine/frontend.py` and `fx_rewrites.py` at origin/master `b7a039b1a9` (2026-12-30).
Nothing was run: every reproducer below is for a sandbox. Line numbers are origin/master's.

Count: soundness 1, wrong-coefficient 1 (suspected), over-refusal 2, quality 1.

## 5. A stop-gradient the fx trace cannot see passes the graph check behind a zero-initialised weight

Severity: soundness. Mechanism CONFIRMED-BY-READING for `torch.no_grad()`; SUSPECTED for a custom
`autograd.Function` (rests on `Function.apply` passing a Proxy through to `forward`, not read here).

`_fx_trace` (frontend.py:3407-3440) uses `fx.Tracer`, which records neither grad-mode changes nor a custom
`Function.backward` (only the Dynamo path does: comment at :1790). The graph then holds the region as ordinary
differentiable ops. The only thing that can catch it is `_check_graph`'s gradient comparison (:2354-2485), which
runs once, at init. A path that ends in a zero-initialised linear contributes exact zeros to every upstream
gradient in both module and graph, so the comparison passes.

```python
import torch, torch.nn as nn
from tensor_engine import trace

class M(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.inp, self.proj, self.out = nn.Linear(16, n), nn.Linear(n, n), nn.Linear(n, 4)
        nn.init.zeros_(self.proj.weight)      # a zero-init branch (DiT / ControlNet zero_module, LoRA B)
        nn.init.zeros_(self.proj.bias)
    def forward(self, x):
        h = torch.relu(self.inp(x))
        with torch.no_grad():
            t = torch.tanh(h)                 # the module never differentiates this
        return self.out(h + self.proj(t))

traced = trace(M, lambda m: (torch.randn(8, 16),), (32, 64), {"x": "BF"})
print([(op.kind, op.output.name) for op in traced.graph.ops])
```

- Expected: a `stop_gradient` op on `tanh` (as `.detach()` gives, frontend.py:7478), or a refusal.
- Actual (by reading): the trace succeeds with no stop-gradient; `inp`'s gradient is read through `proj`.
- Why the check passes: `inp.weight` has a non-None module gradient through `h`; the graph's extra path is
  multiplied by `proj.weight == 0`. `proj.weight`'s own gradient reads `t`'s value only, equal in both.
- Negative control: make `proj` a default-init `nn.Linear`. The check must then raise "parameter gradient differs".
- A parameter reached only under `no_grad` is caught (module gradient None, graph zeros: `missing`, :2446).
- Coefficient impact needs a parameter whose graph-only path dominates its real one; none shown here.
- `Traced.check_forward` (:1125) compares trace forms, so it has the same blind spot at the target.

Suggested general fix: compare forward and gradients a second time with every `("const", 0.0)` parameter set to a
seeded nonzero draw in both the module copy and the engine (no path is then annihilated). Separately, patch
`torch._C._set_grad_enabled` during `ModuleTracer.trace` to emit a node the builder lowers to `stop_gradient`, and
refuse a `torch.autograd.Function.apply` on a Proxy.

## 4. A scalar zero multiplier is traced as a live Θ(1) scale

Severity: wrong-coefficient. Frontend path CONFIRMED-BY-READING; the effect on coefficients is SUSPECTED (depends
on whether `onset` / the core read a `scale` with `base_factor` 0 as zero, not traced here).

`_Builder.multiply` (frontend.py:9123) turns a zero fixed table into `g.zero` (:9137-9145). A Python literal `0.0`,
or a one-element buffer (converted to floats at :9128-9131, before that branch), takes the scalar path (:9199-9225):
`probe_law` sees `pair == base == third` and returns an empty law (:4994), so the result is
`g.scale(x, Mono(), base_factor=0.0)`, or `base_factor *= 0` fused into the producing linear (:9219-9222).
`refuse_zero_gain` (:5518) refuses the same situation for a learned gain, saying the rules "would read as live".

```python
class M(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.inp, self.main, self.aux, self.out = (nn.Linear(16, n), nn.Linear(n, n), nn.Linear(n, n),
                                                   nn.Linear(n, 4))
    def forward(self, x):
        h = torch.relu(self.inp(x))
        return self.out(torch.relu(self.main(h)) + 0.0 * torch.relu(self.aux(h)))

traced = trace(M, lambda m: (torch.randn(8, 16),), (32, 64), {"x": "BF"})
print([(op.kind, op.attrs.get("base_factor")) for op in traced.graph.ops if op.kind in ("scale", "zero")])
```

- Expected: a `zero` op (as `x * self.zeros_buffer` of shape `(n,)` gives), so `aux` is read dead; or a refusal.
- Actual (by reading): `("scale", 0.0)`; `aux.weight` gets an ordinary hidden-layer rule although its gradient is
  identically zero. The graph check passes (both sides are zero).
- Also try `self.register_buffer("w", torch.zeros(()))` with `self.w * ...`: same scalar path.
- To see a coefficient move: share one weight between the dead branch and a live one (e.g. `aux` reads
  `self.main.weight` through `F.linear` twice) and compare `parameterize` with the dead branch deleted.

Suggested fix: on the scalar path, a factor zero in every build becomes `g.zero` (same broadcast guard as :9141),
zero in some builds only is refused.

## 3. `x.flatten(0, 1)` of (batch, positions, features) is refused; `x.reshape(-1, d)` traces

Severity: over-refusal. CONFIRMED-BY-READING.

`_Builder.reshape` builds a merged batch axis for batch x positions (frontend.py:9634-9642). `_Builder.flatten`
(:9860) has only an all-positions branch and a features branch, so a group starting at the batch axis goes to
`fold_positions` (:9883), which raises "flattening into features a batch axis ... is not modelled".

```python
class M(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.inp, self.out = nn.Linear(16, n), nn.Linear(n, 4)
    def forward(self, x):                       # x: (B, T, 16)
        return self.out(torch.relu(self.inp(x)).flatten(0, 1))

trace(M, lambda m: (torch.randn(4, 6, 16),), (32, 64), {"x": "BTF"})
```

- Expected: the graph `reshape(-1, n)` gives (control: replace `.flatten(0, 1)` by `.reshape(-1, h.shape[-1])`).
- Actual (by reading): FrontendError naming a flatten "into features", which this is not.
- `nn.Flatten(0, 1)` takes the same path (`_MODULE_RULES`, :10988).

Suggested fix: `flatten` builds the output axes and delegates to the reshape grouping, deleting its own branches.

## 2. `nn.MultiheadAttention` called with its defaults is refused even when the weights are discarded

Severity: over-refusal. CONFIRMED-BY-READING.

`multihead_attention` (frontend.py:7150-7154) refuses `need_weights=True` with `average_attn_weights=True`, torch's
defaults, before looking at whether the weights output is read. Every MHA case in `tests/` passes
`need_weights=False`.

```python
class M(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.inp, self.attn, self.out = nn.Linear(16, n), nn.MultiheadAttention(n, 4, batch_first=True), nn.Linear(n, 4)
    def forward(self, x):
        h = self.inp(x)
        return self.out(h + self.attn(h, h, h)[0])      # the usual idiom

trace(M, lambda m: (torch.randn(4, 6, 16),), (32, 64), {"x": "BTF"})
```

- Expected: the graph of `self.attn(h, h, h, need_weights=False)[0]` (the attended output is the same function).
- Actual (by reading): "averaged nn.MultiheadAttention weights require a feature-reduction output rule".

Suggested fix: return the averaged weights lazily (refuse only when a node reads tuple item 1), the general rule
for any unread output of a multi-output module.

## 1. `trace` never checks its builds for hooks: hook-based `weight_norm` fails with a raw or misleading error

Severity: quality. CONFIRMED-BY-READING that no check exists; the exact exception is SUSPECTED.

`trace` refuses `torch.nn.utils.parametrize` on its builds (frontend.py:1732-1736) but calls `_refuse_hooks` only
from `check_forward` on a target (:1130). `torch.nn.utils.weight_norm` / `spectral_norm` (hook-based: `weight` is
a plain attribute, the parameters are `weight_g`, `weight_v`) therefore reach the module rules:

- `nn.Linear`: `param_linear` -> `parameter_orientation` reads `self.params[0]["lin.weight"]` (:7323): a raw
  `KeyError`, which `visit` does not convert (:5746 catches `ValueError`, `DerivationError`).
- `nn.Conv*d`: `record_param` (:5529) raises "the base build under another seed has no such parameter: the build
  is not reproducible", which names the wrong cause.

```python
class M(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.lin, self.out = torch.nn.utils.weight_norm(nn.Linear(16, n)), nn.Linear(n, 4)
    def forward(self, x):
        return self.out(torch.relu(self.lin(x)))

trace(M, lambda m: (torch.randn(8, 16),), (32, 64), {"x": "BF"})
```

- Expected: a FrontendError naming the hook, as the parametrization refusal does.

Suggested fix: call `_refuse_hooks` on every build at the top of `trace`.

## Read and found covered (no finding)

- Train / eval mode: `training` is part of `_forward_state` and of the builder's logged reads, so a target in
  another mode than the trace is refused; BatchNorm's mode is held (`held_modes`).
- Tied weights by object and by storage (`_IDENTITIES`), equal sharing across builds, transposed reuse.
- Unused trainable parameters: skipped by the gradient check (:2435) but refused at setup (`_check_built_at`, :1100).
- In-place writes (`overwritten`, `slice_writes_as_cat`), augmented assignment, einsum / stack / narrow rewrites:
  any wrong rewrite changes values and is caught by the forward check.
- Rotary detection: tables are compared numerically to the law in every build.
- `.data` on a parameter classifies as a differentiable "layout" view (`_parameter_operation`, :4130): caught by
  the gradient check except behind an exact zero (finding 5's class).
- SDPA and MHA argument positions, mask polarity, dropout placement, GQA head checks.
- Not examined: `torch.compile` wrappers, autocast contexts inside `forward`, the Dynamo-export branch's
  grad-mode nodes, `aten_lowering.py`.
