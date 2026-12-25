# F200-D13: dynamic hunt on elementwise ops and gates

Master bbf02df, verified core built (`tools/build_core.py`), Adam, width axis. Two contexts (`harness.py`):
`net` puts the op on a Θ(1) hidden pre-activation; `post` puts it on the readout's output (n^-1/2 at init) before a
fixed 2 x 2 map, where an op's scale class shows in `out.weight`'s row. About 190 spellings in 30 groups (`p1.py` to
`p7.py`, raw output in `out/`), then one 3-width conformance row per op class (`conf.py`, `conf_post.py`).

Four findings: two wrong tables confirmed by conformance, one crash, one class of spelling-dependent refusals.
No pair of accepted equivalent spellings in the `net` context gave different tables.

## Findings

### 1. A centred activation of a vanishing input is read as Θ(1) (wrong table, conformance fails)

```python
out(torch.sigmoid(z) - 0.5)        # z = head(tanh(fc1 x)), n^-1/2 at init   (conf_post.py sigmoid_centred)
out(2 * torch.sigmoid(2 * z) - 1)  # == tanh(z)                              (tanh_as_sigmoid)
out(torch.exp(z) - 1)              # == expm1(z), which is refused           (exp_minus_1)
```

| spelling | `out.weight` eps | conformance (ratios 1, 4, 16 of width 64) |
|---|---|---|
| `torch.tanh(z)` | n^(-1/2) | passes |
| `2 * sigmoid(2z) - 1` | 1 | `own out.weight engine +0.00 measured -0.56 se 0.023` |
| `sigmoid(z) - 0.5` | 1 | `own ... -0.58 se 0.032`, `param ... -0.56`, `eps ... -0.56 se 0.052` |
| `exp(z) - 1` | 1 | `own out.weight engine +0.00 measured -0.62 se 0.035` |

Expected: tanh's table (eps n^(-1/2)) or a refusal. `torch.expm1(z)` is refused ("need a uniform-input onset
certificate"), so the engine knows the question exists for one spelling.
Where: `tensor_engine/primitives/offset.py:39-46` ("the output is max(x, 1), the constant dominating once x is
smaller") reads only x's exponent. Here x = phi(z) tends to the constant phi(0) = -c, so the sum is phi'(0) z.
General fix: the offset rule reads its input's limiting value (the activation's value at a vanishing input,
`Act.forward_value` / `zero_at_zero`); where that limit equals -c the output takes the input's change scale, and
where it cannot be decided the rule refuses. This is the cancellation premise the `sub` rule already refutes for
`h - h` ("correlated operands do not cancel").

### 2. `round` of a vanishing input is read as Θ(1) (wrong table, conformance fails)

```python
out(z + (torch.round(z) - z).detach())      # STE round on the readout's output   (conf_post.py ste_round)
```

Got the identity's table with `out.weight` eps 1 (forward read Θ(1)). Measured: the forward is exactly zero at width,
`forward out.weight RMS [0.086, 0.0019, 0.0]`, the steps of `fc1.weight` and `head.weight` `[0.008, 0, 0]`, and
`out.weight`'s gradient is rounding residue. Expected: a refusal or a vanishing read. The same STE in the `net`
context (Θ(1) input) is fine; `ste_sign` is fine in both (sign of a vanishing input is ±1).
Where: `tensor_engine/defn/rules.py:332-338` (`step()`: `value = Cat(X, ONE_)` under `STEP_ATTAINMENT`). The
attainment premise is refutable from the derivation's own exponents: a slope-1 leaf with residual range 1/2 (`steps.py:45`)
of an input whose exponent is below 0 is identically its value at 0.
General fix: the step rule decides attainment from the input's exponent and the leaf's first breakpoint (the core
already holds the leaf's range); below the breakpoint the value is the leaf's value at 0 (a structural zero for
round / trunc, read by `onset`), otherwise the stated premise stands.

### 3. `torch.lerp` with a constant endpoint crashes (AttributeError, not a refusal)

```python
torch.lerp(torch.zeros_like(h), h, torch.sigmoid(self.gate))    # lerp_tb.py
# AttributeError: 'NoneType' object has no attribute 'dims'
```

Expected: the table of `torch.sigmoid(self.gate) * h` (accepted) or a `FrontendError` naming the op.
Where: `tensor_engine/frontend.py:9214` (`lerp` passes its endpoints to `materialize_virtual_broadcast`) and `:8479`
(`value.tensor.dims` on a value-free endpoint, whose `tensor` is None).
General fix: `materialize_virtual_broadcast` materialises a constant operand as the binary arithmetic path does (or
refuses it by name); nothing specific to lerp.

### 4. A parameter map is checked leaf by leaf, so zero-crossing intermediates are refused

```python
h * torch.exp(self.lt)            # accepted (lt = 0)
h / torch.exp(-self.lt)           # refused: "value-changing map neg of parameter 'lt' requires finite, nonzero f and f'"
torch.tanh(z * torch.exp(-1.0 * self.gate))    # refused the same way at `mul`
```

The composite exp(-lt) is 1 with derivative -1 at init; only the intermediate -lt is 0. A refusal is allowed, but its
reason is false for the map the model computes. General fix: check f and f' of the composed parameter map once, at
the point it meets a tensor, not at each leaf.

## Equal-or-refuse, no finding

- Refused where an equivalent is accepted, each with a named reason: `exp(-h*h)` (accepted as
  `exp(neg(h.square()))`), `hardtanh` / `clamp(-1, 1)` (accepted as `relu(h+1) - relu(h-1) - 1`), `torch.maximum`,
  `sqrt(h*h)`, every fractional or negative `pow`, `rsqrt`, `reciprocal`, `log`, `log1p`, `exp2`, `erf` / `erfc` /
  `ndtr` GELU, `F.glu` and `expand_as` ("lowers to different Core ATen graphs in different builds"), tensor division,
  `h / t`, `torch.sign` / `round` / `floor` without an STE (graph check: gradient differs, "max abs difference inf").
- Equal tables: relu (9 spellings, 8 accepted), abs, leaky relu, square, cube, softcap (5), sigmoid (6), SiLU (5),
  tanh-GELU (3), GLU / SwiGLU / GeGLU by chunk, split, slice, narrow, unflatten and two linears, learned scalar,
  reciprocal and log temperature, sigmoid and softplus gates, STE sign and round on a Θ(1) input.
- `h + (h - h).detach()` marks every row "not derived" (cancelling `sub`), conservative.

## Conformance rows (3 widths, `conf.py`, `net` context)

| class | row | result |
|---|---|---|
| clamp | `relu(h+1) - relu(h-1) - 1` | no failed cell |
| pow | `h ** 3` | no failed cell |
| sqrt | `sqrt(h*h + 1)` | no failed cell |
| exp | `exp(neg(h.square()))` | no failed cell |
| softcap | `15 * tanh(h / 15)` | no failed cell |
| GLU, SwiGLU, GeGLU | chunked gate | no failed cell |
| temperature, log temperature, sigmoid gate | scalar parameter | no failed cell |
| where (relu, sign) | `torch.where(h > 0, ...)` | not measured: "FX nodes ['gt'] did not produce floating tensors" |
| abs | `h * sign(h)` | not measured: "delta sign: a seed's RMS is zero" |
| STE sign, STE round | detach form | not measured: a seed's RMS is zero at widths 8 to 32 |

"No failed cell" is not "passed": lr cells are `onset`, eps and decay `underpowered`, betas unchecked (2 pilot seeds,
at most 8). The three unmeasured rows are measurement refusals on boolean and step nodes, not checked further.

## Not done

SGD and other optimizers, depth, and the measurement refusals above. The task's 45 minutes were exceeded: the core
build took about 10 of them and the session was interrupted once.
