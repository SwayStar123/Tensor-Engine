# F200-D08: torch.optim reading, dynamic soundness hunt

master bbf02df, torch 2.16.0, verified core built. Target: `stock_reading.read_optimizer` (`tensor_engine/stock_reading.py`).

Method: `harness.py` runs a torch optimizer and the engine's reading of it (`read_optimizer` → `derive_for` →
`parameterize` → `torch_bridge.param_groups` at ratio 1 → `EngineOptimizer`) on identical gradients. `probe1.py`: 34
configurations of the step itself. `probe2.py` / `probe3.py`: configuration around the step. Outputs: `probe*.out`.

**Step semantics are read correctly.** Every configuration that derives matches torch to ≤ 2.4e-7 after 6 steps:
SGD (plain, heavy ball, Nesterov, coupled L2), Adam/AdamW (coupled, decoupled, amsgrad, fused, tensor lr/betas,
eps 0), per-group lr / wd / betas / eps / momentum / amsgrad, mixed coupled and decoupled groups, a mutated
`decoupled_weight_decay`. The rest refuse downstream (RMSprop lr underived, momentum-free coupled L2 undetermined,
beta1 = 0). No finding there.

**Six findings**, all the same shape: `read_optimizer` reads only `type(optimizer)` and the groups' current
settings, so state the optimizer object carries that changes the update is read through. Each is visible on the
object, and a sibling case is already refused.

| # | Configuration | Got | Expected | Where |
|---|---|---|---|---|
| 1 | Any `LRScheduler` attached (`LinearLR(start_factor=0.1)` on `AdamW(lr=0.01)`) | read, `base_lr=0.001`; cosine mid-run reads 0.005; OneCycleLR reads 0.004 | `base_lr=0.01` (`group["initial_lr"]`) plus the schedule stated, or a refusal: `sde.schedule` reads a constant lr, the reason Adagrad and ASGD `lambd` are refused | `stock_reading.py:134` (`_base` reads `group["lr"]`), `:162` (no check) |
| 2 | `OneCycleLR` / `CyclicLR` with `cycle_momentum` (default) | read, `base_betas=(0.95, 0.999)` for a user's 0.9: the scheduler overwrote beta1 at construction and cycles it 0.95 ↔ 0.85 each step | refusal, or the cycle read as a beta schedule (README: the stock mapping "is exact for fixed betas") | same |
| 3 | The trace froze `fc1.weight`; the optimizer trains it (unfreezing after trace) | read; the derivation holds it fixed while torch steps it | refusal, as the opposite direction is ("trained in the trace but not by this optimizer") | `stock_reading.py:179` |
| 4 | The model holds a trained module the trace does not (`adapter` in the forward, in the optimizer) | read; the adapter's parameters get no rule and no mention | refusal naming the parameter | `stock_reading.py:179` (`param is None` → `continue`) |
| 5 | `p.register_hook(torch.sign)` on the read model's parameters (per-parameter clipping as users write it), or `optimizer.register_step_post_hook(...)` rewriting weights (EMA, projection, clamp) | read as `sgd_no_momentum` (gradient degree 1); with the sign hook the step is signSGD (degree 0) | refusal: the trace refuses tensor hooks on the traced instance (`frontend.py:2917`), but `read_optimizer` takes another instance and checks neither `p._backward_hooks`, `p._post_accumulate_grad_hooks` nor `optimizer._optimizer_step_post_hooks` / the global post-hook registry | `stock_reading.py:153-166` |
| 6 | `optimizer.step` replaced on the instance; `group["lr"] = -0.1` | both read as stock SGD; negative lr reads `base_lr=-0.1` and executes ascent | refusal: a subclass is refused because "its step may differ", `maximize=True` because it ascends | `stock_reading.py:153-162` |

Notes
- 5's post-hook half is adjacent to the known step pre-hook item: one fix covers both registries. Its tensor-hook
  half is separate.
- 6's instance override matters beyond the contrived case: every `LRScheduler` installs one (`"step" in
  vars(optimizer)` is True after construction), so it doubles as a detector for 1.
- Gradient accumulation, `clip_grad_norm_` in the loop, `ReduceLROnPlateau` and `swa_utils.AveragedModel` leave no
  trace on the optimizer object. No reading can see them; they belong in the stated assumptions of a `Reading`.
- Not counted: a group at `lr=0` reads as trained at base 0 (a frozen parameter in effect); `momentum=1.5` is read
  but refused downstream by the filter's beta check.

General fix (one rule, not six cases): `read_optimizer` reads an optimizer only when the object is exactly its
class's step on exactly the trace's trained set, and refuses otherwise by name.
1. Instance check: `vars(optimizer)` holds no `step`, no step hooks (instance or global), and no group holds
   `initial_lr`. A scheduler then becomes a declared input (base = `initial_lr`, schedule stated) rather than a
   silent rescale.
2. Set equality at line 179: the optimizer's `requires_grad` parameters and the trace's trainable parameters must be
   the same set under `engine_name`; either difference refuses.
3. Group value domains: lr ≥ 0, as `EngineOptimizer._validate` already checks eps ≥ 0.
4. Parameter hooks on the read model: the frontend's existing check (`frontend.py:2917`) applied to `model`.

Repro: `cd fleet/D08 && python -W ignore probe2.py` (needs the core, `python tools/build_core.py`).
