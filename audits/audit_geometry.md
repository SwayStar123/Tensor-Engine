# Geometry audit (stream / manifold / gauge, unit-scaling constants)

Read-only audit of `origin/master` at `b7a039b1a9`. Nothing was run: every "actual" below is traced from the code, and
each reproducer still has to be executed in a sandbox. Line numbers are `origin/master`'s.

Counts: wrong-coefficient 1, quality 2, soundness 0, over-refusal 0.

## 1. A normalised per-matrix sphere step on a lookup-only table ignores that the step lives on the read columns

Severity: wrong-coefficient. CONFIRMED-BY-READING (rule and executed step both traced; printed exponents not run).

Reproducer:

```python
from tensor_engine import ADAM, CROSS_ENTROPY, Graph, Sphere, derive_for, parameterize

g = Graph()
vocab, d, out = g.dim("vocab", vocab=1), g.dim("d", width=1), g.dim("out")
h = g.linear(g.input("tokens", vocab), d, "embed")          # one-hot ids: a lookup-only table
h = g.act(g.linear(h, d, "W_h"), "relu", name="a")
g.loss(g.linear(h, out, "W_out"), CROSS_ENTROPY)
for opt in (Sphere(ADAM), Sphere(ADAM, per="row"), Sphere(ADAM, exclude_input=True)):
    rule = parameterize(derive_for(g, opt), opt)["embed"]
    print(opt.name, "init", rule.init_std, "lr", rule.lr)
```

Executed-step check, no model needed (group keys as `torch_optim.py:162-173` reads them):

```python
import torch
from tensor_engine import ADAM, EngineOptimizer, Sphere
for V in (64, 256, 1024):
    W = torch.nn.Parameter(torch.randn(16, V))
    opt = EngineOptimizer([{"params": [W], "lr": 0.1, "betas": (0.9, 0.99), "eps": 1e-12, "optimizer": Sphere(ADAM),
                            "direction": "adam", "sphere": True, "per": "matrix", "step": "normalized"}])
    before = W.detach().clone()
    W.grad = torch.zeros_like(W)
    W.grad[:, :4] = torch.randn(16, 4)                       # 4 tokens read this step
    opt.step()
    print(V, ((W - before)[:, :4].pow(2).mean() / before.pow(2).mean()).sqrt())   # theory: ~0.1 * sqrt(V / 4)
```

Expected vs actual:

- Engine: `Sphere(ADAM)` gives `embed` lr = mu - sigma, with no `vocab` exponent.
- Theory: the engine's mu for a lookup-only table is the entry scale on the columns a step reads
  (`read_fan_in = min(ids, uses per example)`, here `ONE`; `Chain._stored` passes it to every transform's `entry`).
  The executed step is zero off those columns and is rescaled so its whole-matrix Frobenius norm is `lr * ||W||_F`,
  with `||W||_F` taken over all `vocab` columns. The read entries therefore move by `lr * sigma * sqrt(fan_in /
  read_fan_in)`. Maximal update needs lr = mu - sigma - ½ (fan_in - read_fan_in), i.e. an extra `vocab^-1/2`.
- Consequence: the embedding's per-step change grows like `sqrt(vocab)` when the rule is transferred along a growing
  id axis.
- `Sphere(ADAM, per="row")` is correct on this graph: the table's unit vectors are the token columns (side "out"),
  each normalised to its own radius. A per-row sphere whose side runs across the ids has the same error.
- Affected: `Sphere(...)` without `exclude_input`, `PRESETS["synthesis"]` (`geometry.py:44`, its `(is_matrix, ADAM,
  SPHERE)` arm catches the table), and `Stiefel` normalised steps. `HYPERP` is not affected (its `fixed_fan_in` arm
  keeps the table off the sphere).

Cause:

- `tensor_engine/calculus.py:3788-3793` (`Manifold.step_entry`): `r.sigma - alpha` for a normalised step, reading no
  fan.
- `tensor_engine/torch_optim.py:479-480` with `:340-344` (`_direction`, `_norms`): whole stored matrix norm.
- `tensor_engine/param_geometry.py:354-358` (`read_fan_in`), `tensor_engine/calculus.py:3616-3619` (`_stored`).

Suggested general fix: a normalised step's entry is the radius spread over the operator the step lives on, `sigma -
alpha + ½ (norm block's fan - read fan)` for the sphere's `per` and side, derived from `ParamGeometry`, not a case for
embeddings. `_check_spectral_cap` (`calculus.py:3826-3842`) already reads `read_fan_in` for the update, so the two
would agree.

Same root cause, SUSPECTED (not traced to a rendered rule):

- `UnitRMS(by="actual")` (`update_norms.py:163-167`, `:181`): entry exponent 0, executed `scaled_l2(u, mean=True)`
  over the whole stored matrix, so the read columns get `gamma * sqrt(fan_in / read_fan_in)`.
- `UnitRMS(by="shape")` (`update_norms.py:180`): executes `_shape_rms(*g.shape)` at the stored shape, while `entry`
  takes the full-rank reference at `read_fan_in`. They differ once the id axis outgrows the width.
- Batch axis: the read columns grow with the batch until they reach the ids, and a normalised step has gradient
  degree 0 (`Manifold.noise_powers`), so I could not see where `sde` would carry that concentration. Not traced.

## 2. Gradient-coupled L2 declared inside a `SpectralBall` is silently run as decoupled decay

Severity: quality (silent fallback). CONFIRMED-BY-READING.

Reproducer:

```python
from tensor_engine import ADAM, CROSS_ENTROPY, Assignment, Chain, Elementwise, Graph, SpectralBall, derive_for, parameterize

g = Graph()
d_in, n, out = g.dim("in"), g.dim("n", width=1), g.dim("out")
h = g.act(g.linear(g.input("x", d_in, encoding="dense"), n, "W_in"), "relu", name="a")
h = g.act(g.linear(h, n, "W_h"), "relu", name="b")
g.loss(g.linear(h, out, "W_out"), CROSS_ENTROPY)
l2 = Chain(Elementwise(), "adam_l2", gradient_coupled_l2=True, coupled_decay=0.1)
free = Assignment([(lambda p, geo: True, l2, None)], "l2")
ball = Assignment([(lambda p, geo: True, l2, SpectralBall())], "l2_ball")
print(parameterize(derive_for(g, ball), ball)["W_h"].gradient_coupled_l2)   # False
parameterize(derive_for(g, free), free)                                     # refuses: coupled L2 needs training=
```

Expected vs actual:

- Actual: under the ball the rule has `gradient_coupled_l2=False` and a decoupled `weight_decay` exponent, the group
  executes `theta <- theta (1 - lr wd)`, and the declared `coupled_decay=0.1` is never checked against
  `base_weight_decay` (`coupled_l2_decay` returns None). The same `Chain` without the ball is treated as coupled and
  needs `training=`.
- Expected: `SpectralBall` says "lr, noise powers, damping and weight decay are the inner optimizer's"
  (`calculus.py:3862-3864`), so the inner coupled L2 should be kept, or the combination refused. The comment's reason
  ("the radius replaces decay") holds only for fixed-radius manifolds.

Cause: `tensor_engine/calculus.py:4031-4038` (`Assignment.gradient_coupled_l2_for`, `coupled_l2_decay`) test `manifold
is None` where `Assignment.weight_decay` (`:4053-4057`) correctly tests `manifold.fixed_radius`.

Suggested fix: test `manifold is None or not manifold.fixed_radius` in both, or raise for coupled L2 under a
non-fixed-radius constraint until its statistics are derived.

Related executor slip, reachable only by a hand-built group: `tensor_engine/torch_optim.py:449-451` sets a spectral
ball's radius to `||W||_2 / (1 - lr * wd)` assuming `step` already shrank the weight, but with `gradient_coupled_l2`
the shrink at `:382-390` is skipped, so the radius is inflated by `1 / (1 - lr wd)`. Divide only when the decoupled
shrink was applied.

## 3. `rescaling.moved_rule` moves a normalised sphere step's lr as if it were an absolute step

Severity: quality (a lint verdict, no coefficient). SUSPECTED: the formula is traced, no graph was found by reading
that reaches it.

- `tensor_engine/rescaling.py:317-332`: lr moves by `m * (1 + degree - relative)` with `relative =
  transform.weight_relative`. On a normalised manifold `noise_powers` gives degree 0 and the transform (Adam, Muon) is
  not weight-relative, so the expected lr moves by `m`. The rendered lr is `mu - sigma` (`calculus.py:3793`), which
  does not move when init and update move together.
- Effect: `placements` (`rescaling.py:302-313`, read by `linting.py:336-344`) would return `NoPlacement(decided=True)`
  "its lr do not move with its scale" for a sphere parameter whose scale differs between the fixed-multiplier and
  freed derivations, i.e. report that fixed multipliers change the parameterization when they do not. `_report`'s
  sweep also pins fixed-radius parameters (`rescaling.py:397-399`), which is right for gauge drift (`gauges`) but not
  for a placement: a sphere's radius is its init's, so its scale can carry a multiplier's difference.
- `exchange.certify` is not affected: `homogeneity_for` is None on a manifold, so it never certifies there.
- Reproducer to try: a tied matrix with a fixed whole-output multiplier on one use, derived under `Sphere(ADAM)`, then
  `linting`'s placement finding.
- Suggested fix: read the step's weight degree from the executed update (`Optimizer.records_for`, the manifold's
  `output`), not from the inner transform alone.

## Read without a finding

- abc-symmetry of lr, eps and weight decay between `MultiplierFree` and `UnitInit` for `Chain` (SGD, Adam,
  weight-relative steps) and for raw and normalised manifolds (`calculus.py:284-327`, `:3616-3653`, `:3788-3793`): lr
  * wd, the effective step and eps relative to the stored gradient are gauge-invariant in both decay radii. A clip's
  binding (`clip_binds`) is gauge-dependent, which is physical (an absolute threshold on the stored step).
- Sphere radius replacing decay: `Assignment.weight_decay` None, `param_groups` renders 0, `EngineOptimizer` raises on
  a nonzero value, `stock_class` None on a manifold. Consistent.
- GELU erf vs tanh: separate registry entries; module and functional traces select by non-default `approximate`
  (`frontend.py:6798-6806`, `:7387-7394`); erf uses its closed form, tanh the core's enclosure of its own program.
- Stiefel: the projected init keeps the forward scale for tall and wide matrices; radius, polar retraction and
  normalised step agree with the per-matrix sphere rules.
- `stream_sides` / transposed storage / stacked members for per-row spheres; `UnitInit` with an envelope sigma (init
  evaluates to 1).
- Not traced to the bottom: the normalised residual's depth sums and eigen learning rate scale
  (`primitives/residual.py:86-119`), `sde` schedules under each gauge, `unit_op_scales` / `rescaling.absorbed`
  numerics, the tangent step.
