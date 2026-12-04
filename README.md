# Tensor Engine

A compiler that **derives μP-family hyperparameter rules** for a network instead of hand-deriving them paper
by paper. The rules cover init scale, multipliers, learning rate, Adam ε, weight decay and residual factors,
across width, depth, batch size and training length. It works for any network built from its primitives and
any optimizer written in its optimizer calculus.

μP, Depth-μP, CompleteP, Complete(d)P, u-μP, HyperP, Scion and the rest each redo the same derivation by
hand, for one architecture and one optimizer. Change either and the table breaks. The engine automates that
derivation:

1. Give every tensor a scale exponent.
2. Require Θ(1) activations and gradients at init (CLT: a contraction with an independent weight grows like
   √fan_in).
3. Require that each update moves its layer's output by Θ(1), or Θ(1/L) per residual block (LLN: a
   correlated update grows like fan_in).
4. Let the optimizer's gradient transform decide how the update's size follows the gradient's size.

It then solves for the exponents with exact rational arithmetic.

The engine is **theory-only**. A rule comes from the graph, the per-primitive rules, the optimizer's
transform and stated assumptions, never from a training run or a fitted constant. Anything the theory leaves
open, such as the O(1) base lr, is reported as undetermined. Experiments only validate the rules.

## Install

```bash
pip install -e ".[torch]"       # from a clone; Python >= 3.11. Without [torch]: the IR, the solver, the rules
```

Licence: Apache-2.0 (`LICENSE`, `NOTICE`).

## Scaling rules in plain language

What the engine assumes (modelling choices are `Assumptions` fields; the stated assumptions a derivation read are in
`Derivation.stated`):

1. **At init, a weight and its input are independent.** A sum of n independent terms grows like √n (CLT).
2. **Training aligns.** A gradient is a sum of outer products of the backward signal with the layer's inputs, so an
   update acts on later inputs like n aligned terms and grows like n (LLN). This is the largest action any update of
   a given entry size can have (Cauchy–Schwarz). Declaring weaker coherence, such as an effective position count
   `Graph(positions=...)`, gives larger rates under `derive_for` (e.g. Adam's sign reading), valid only if the
   declaration is true.
3. **A change of a weight's input built through its own transpose acts coherently with the weight.**
   Backpropagation builds such changes along the weight's rows, so a weight is sized for that coherent action, not
   only for its variance at init (`Assumptions.propagation`).
4. **Every update moves its output by Θ(1), and each of L residual blocks by Θ(1/L).** The blocks' own updates add
   coherently over depth (`trained depth coherence`): the L ≫ L* limit. At a run's asserted horizon write coherence
   ρ_T (the accumulated writes' Gram ratio) the factor is Q(L)^-½, Q(L) = L(1 + (L − 1)ρ_T), split by the derivation
   (`depth_factors`; it replaces the depth part of a transfer). It rests on a depth-free stream makeup, an unproved
   premise; without it the factor is undetermined.
5. **How a step's size follows the gradient belongs to the optimizer** (`calculus.py`): linear for SGD, scale-free
   for Adam, Lion and Muon.

What they imply for the `model_zoo` graphs (derived, not looked up):

- **Width.** A hidden matrix starts at std n^-½. A readout to a fixed number of outputs starts at n^-1: it is sized
  for the aligned input of rule 3, so its output starts at n^-½ and grows in training. Under Adam, hidden and readout
  rates scale as n^-1 and the input layer's as 1 (μP); under Muon with its own update structure
  (`derive_for(graph, MUON)`) the hidden rate is width-independent.
- **Depth.** Each residual branch is multiplied by L^-1 (CompleteP's α = 1). Adam's block rates are then
  depth-independent and its ε scales as L^-1.
- **Attention.** When the head dimension grows, the logits are scaled by 1/d_head, not 1/√d_head: training aligns
  queries with keys (`Assumptions.activation_alignment`; declaring them independent gives 1/√d_head). When only the
  number of heads grows, no factor is needed. The rules also assume spread attention (Θ(keys) effective keys); sharp
  heads or sinks break it.

## Library workflow

The primary path is **trace → inspect/export coefficients → apply them → validate → transfer**. The engine derives
relative scaling laws; tune the remaining O(1) base constants on a small model, then reuse those constants at scale.

Only names in `tensor_engine.__all__` are public API; every other module is internal (importable by path for the
repository's tests, tools and experiments, with no stability promise). Every python block of this section runs
as a test (`tests/test_library_api.py`, fast tier).

### Quickstart

Trace a model at two widths, derive its coefficients and the assumptions they rest on, and train the target model:

```python
import torch
from torch import nn
from tensor_engine import ADAM, MSE, EngineOptimizer, derive_for, factor_branches, format_table, parameterize, trace

class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))

example = lambda model: (torch.randn(2, 8),)
traced = trace(MLP, example, widths=(4, 8), layouts={"x": "BF"}, objective=MSE)   # the loss below
derivation = derive_for(traced.graph, ADAM)
rules = parameterize(derivation, ADAM)
print(format_table(rules))                      # init std, multiplier, lr, eps, wd, betas per parameter
for assumption in derivation.stated:            # what the coefficients rest on
    print(f"{assumption.name}: {assumption.statement}")

model, scale = MLP(64), {"width": 64}           # the target, built at its scale
traced.init_(model, rules, scale)
traced.apply_multipliers(model, rules, scale, factors=derivation.factors,
                         branches=factor_branches(derivation))
optimizer = EngineOptimizer(traced.param_groups(model, rules, scale, base_lr=3e-3, base_eps=1e-8,
                                                base_betas=(0.9, 0.99), optimizer=ADAM, reference={"width": 8}))
x, y = torch.randn(32, 8), torch.randn(32, 2)
for _ in range(100):
    optimizer.zero_grad()
    (model(x) - y).square().mean().backward()
    optimizer.step()
```

The base constants (`base_lr`, `base_eps`, ...) are the O(1) numbers the theory leaves open: tune them on a small
model and reuse them at scale (section 3). Each value has one anchor:
- optimizer values (lr, eps, weight decay, betas) are the base constants at `reference`, the build they were tuned at:
  `param_groups` returns base × F(scale) / F(reference) (for a beta, its complement: 1 - beta = (1 - base beta) ×
  F(scale) / F(reference));
- init stds start from each parameter's init recorded at the traced build, numeric op constants from the op's
  traced attribute (e.g. an attention scale), gauge multipliers and derived factors from 1; each moves by
  F(scale) / F(traced build).

An envelope (a min or max of power laws) moves by one factor only where every branch does; elsewhere its factor
rests on the branches' relative constants, which the theory leaves open, and setup refuses it.

The first returned tensor is the loss boundary (`Graph.loss`). A module returning its loss has its law and reductions
traced (a mean or sum over every axis, the batch's included). An outside loss declares its `Objective`: its law
(`"cross_entropy"`, `"mse"`, or a supplied cotangent law) and its reduction over features, positions and batch, e.g.
`trace(..., objective=MSE)` or `CROSS_ENTROPY` (torch's defaults). A field a coefficient reads and nobody declared is
refused: under SGD a mean over n features needs an lr n / n0 times a sum's.

**Setup check.** `init_`, `apply_multipliers` and `param_groups` refuse, before changing anything, a target whose
forward is not the traced graph at its scale (`Traced.check_forward`), naming the reading and both values. The builder
reads module settings and FX arguments only through logged views (`read_log`) and tensor values through each build's
recorded run, so the check replays what the coefficients rest on; `Traced.reads` logs each reading with its law.

- Checked: module parameters' shapes, layouts, sharing (across blocks too) and trainability, buffers, attributes
  (private ones too) as the rules read them, and the primitive member a setting selects; FX-visible operations, their
  wiring (a later block reads the outputs a deeper probe's do) and arguments; every registered block run once; the
  globals the module's code names directly; the state of a callback's receiver, an unregistered module included.
- Refused: module and tensor hooks, tensors on the meta device, a reading with no power law over the probes, a
  rounded extent the target holds differently at two places the probes read it (unrelated places can coincide at
  tiny probe widths, a false refusal: trace wider probes).
- Premise, not checked: Python side effects the forward reaches transitively, state a fingerprint cannot encode,
  writes to storage a class shares (a strict-xfail plant in `tests/test_forward_check.py`), branches on parameter
  values or on input shapes other than the example's. A cached check is redone whenever a fresh one could differ
  (`tests/test_forward_fuzz.py`).
- Numeric op constants a derivation moves with the scale (`Derivation.numeric_scales`, e.g. Sinkhorn's eps ∝ 1/depth):
  the trace reads each one's law in the forward (over the width probes and the deeper build; a constant of the total
  depth is the same in every block of one build). Where the forward computes it at the derived law, nothing is done;
  where it holds it at the traced value in a module setting, `apply_multipliers` (and the generated file's) writes it
  into every block, found by writing the setting on a copy and tracing again; an inlined literal, or a forward law
  other than the derived one, is refused.

### 1. Export the coefficients

```python
import json
from tensor_engine import export_rules

rule_document = export_rules(derivation, rules, optimizer=ADAM, base_sizes=traced.bases,
                             include_provenance=True)
json.dumps(rule_document)  # versioned, JSON-safe coefficients for another trainer
```

Every coefficient is an exact rational monomial or min/max envelope, zero initialization, or not applicable. With
provenance enabled, entries record observed single-toggle sensitivities; failed alternatives are reported separately;
untoggleable primitive statements remain global. It intentionally omits O(1) constants
such as the base learning rate: theory does not determine them. Record the optimizer and gauge beside the document.
`load_rules` reconstructs the rules and their reference sizes. Every rule carries its graph-derived data exposure
(`Rule.exposure`, exported under `exposure`); a Muon rule also carries its input-capture certificate (`Rule.capture`,
exported under `capture`). The derivation's issues and unmet desiderata are exported under `diagnostics`.

Every coefficient says how it is verified (`Rule.verification`; exported as each entry's `level` beside its parameter's
`verification` links), its weakest link: `proved` (every claim it reads is Lean-credited, nothing stated), `derived`
(some claim it reads has no Lean credit), `stated` (it rests on named assumptions or the derivation's unresolved
issues), `conformance-failed` (an executed check misses: `validate.misses` of a conformance run, applied by
`verification.failed` or `lint(..., conformance=...)`) or `undetermined`. `verification.summary(rules)` prints the
counts per level and the parameters at each.

For a hand-built IR, the same path starts with a `Graph`:

<!-- package-check: no-torch hand-built-ir -->
```python
from tensor_engine import ADAM, CROSS_ENTROPY, Graph, derive_for, format_table, parameterize

graph = Graph()
d_in, width, d_out = graph.dim("in"), graph.dim("hidden", width=1), graph.dim("out")
hidden = graph.act(graph.linear(graph.input("x", d_in), width, "W_in"), "relu")
hidden = graph.act(graph.linear(hidden, width, "W_h"), "relu")
graph.loss(graph.linear(hidden, d_out, "W_out"), CROSS_ENTROPY)
print(format_table(parameterize(derive_for(graph, ADAM), ADAM)))
```

For this three-layer graph the table is:

```text
param  shape            multiplier  init std  lr    eps   wd  1-beta1  1-beta2
-----  ---------------  ----------  --------  ----  ----  --  -------  -------
W_in   hidden x in      1           1         1     n^-1  1   1        1
W_h    hidden x hidden  1           n^(-1/2)  n^-1  n^-1  n   1        1
W_out  out x hidden     1           n^-1      n^-1  1     n   1        1
```

This is μP for Adam, derived rather than looked up, including where ε must sit.

Swap ADAM for MUON, SGD or LION (derive with `derive_for(graph, OPT)`: the derivation depends on the optimizer) to change the update geometry, SOAP, SHAMPOO, ADAFACTOR or ADAM_MINI
for preconditioning, or LAMB / LARS for weight-relative steps, and the table changes the way the theory says it should.

### 2. Apply and validate the rules

```python
from tensor_engine import validate
from tensor_engine.verification import summary

model = MLP(16)
scale = {"width": 16}
traced.init_(model, rules, scale)
groups = traced.param_groups(model, rules, scale, base_lr=3e-3, base_eps=1e-8, base_betas=(0.9, 0.99),
                             base_weight_decay=0.01, reference={"width": 8}, stock=True)
traced.apply_multipliers(model, rules, scale, factors=derivation.factors,
                         branches=factor_branches(derivation))
optimizer = torch.optim.AdamW(groups)
verified = validate.verify(MLP, example, {"x": "BF"}, ADAM, {"width": (8, 16)})
print(summary(verified.rules))     # every coefficient not passed on this model, with what was measured and why
```

`verify` traces, derives, renders and measures the user's module: a pilot run sizes a confirmation run on fresh seeds
to the seeds each check needs for 80% power against an exponent off by `validate.DEPARTURE` (1/4) beyond the
finite-size allowance, and only the confirmation is judged, at the level and on the tests the pilot froze (5% split
over every axis's tests). Each coefficient gets a `verification.Outcome` per axis (`tensor_engine.coverage`): passed or
bounded only on the sides a check identifies (the coefficient's exponent off by `coverage.ALTERNATIVE`, 1/2, moves the
check's derived exponent by the allowance plus 1/4), consistent where only its execution or its law is checked (a
masked init, eps against its optimizer's law, decay within the whole step), underpowered, failed, refused or
unchecked, each with why. The checks: the forward size and change of its uses, its gradient, its executed init, its
own step's change of its uses (`own`) and of the loss inputs (`step`), its decay's, its eps, and whether its gradient
is above the float rounding the probe resolves (a loss-invariant class fails its lr, eps and decay). Gradients are
measured at the first step, so they are compared with the derivation's init reading (`gradient_scale`), which an onset
eps is sized at. Every check observes the init or the first step: an lr, eps or decay cell is at best `onset` (its
trained regime is unchecked), never passed.

`ratios` are ratios of the trace's base size. A stack is measured from 2 blocks (from base depth 1,
`ratios={"depth": (2, 4, 8)}`; other axes then run at its smallest size); fused SDPA internals are measured on a
reference path checked equal to the op, and top-k selections are held over the step. Each eps parameter also gets a
`damped` row: the slope of what its executed step adds eps to (recorded by the operation that adds it; the limiting
unit's: layer, member or row slice) against its eps exponent, two-sided where eps is sized on a reading the run makes.
`validate.SMALL_SIZES` is a stated finite-size allowance for these small sizes, not derived.

`scale` gives the absolute target value of every scaling axis used by the rules; ratios are computed against recorded
trace bases. Required axes (including stack, heads/groups/experts, batch, or tokens axes) must be present, and unknown
axes raise. Pass non-architecture base values when tracing, for example `scale_bases={"batch": 8, "tokens": 1e9}`.
The example's batch x positions are read as the training step's uses per step and cap gradient ranks (uses below a
width read rank one under HyperP, Shampoo and other full-rank rules), so trace with the training step's shape.
The model must be built at `scale` (each parameter's sizes, each stack's depth), or setup refuses it. `param_groups`
needs `base_betas` and, wherever a rule scales eps, `base_eps`. The base init std is read from the trace's base build under a fixed seed,
so `init_` is reproducible across processes (only torch's CPU and CUDA RNGs are seeded, and restored after).

`init_(..., init_law="orthogonal")` draws each random parameter orthogonal at the rule's entry scale instead of
Gaussian (`InitLaw`; a vector as one column, so a random direction at its exact norm); `"uniform"` draws iid uniform at
the same std. The derived rules are the same for every law (`tests/test_init_law.py`). `init_` returns the
assumptions the law's limits rest on (`init_law.stated`). Pass the same `init_law` to `validate.module_conformance` and
`codegen.generate`.
Under a unit gauge's rules (`PRESETS["unit"].gauge`) these execute unit scaling, as `GraphModel(unit=True)` does:
unit stored entries, and multipliers carrying each use's base gain and the op constants, which need
`apply_multipliers(..., derivation=derivation, seq_len=T)` (refused where a constant cannot move exactly into a
multiplier). The per-group base ratios this fixes are stated (`UNIT_BASE_RATIOS`), not derived.
Rules execute only under the optimizer contract their derivation recorded: `derive_for(graph, optimizer)` records,
per parameter, everything the coefficients read of the descriptor (transform, manifold, coupled L2, memory clocks,
orthogonaliser, stated premises), `export_rules` / `load_rules` keep it, and `parameterize` and `param_groups` refuse
another contract (a descriptor under another name with the same contract passes; one changed since does not). Rules
from `derive(graph)`, which reads no optimizer, render for display but `param_groups` refuses them. Each group carries a
copy of the descriptor taken when it is built. A stock `torch.optim` class runs the groups correctly only for the
optimizer they were derived for (Adam groups with `AdamW`); for any other descriptor use `EngineOptimizer`, which
refuses groups derived for different optimizers.

`init_`, `param_groups`, and `apply_multipliers` may be called in any order, but multipliers may be applied only
once. PyTorch parametrization changes state-dict keys (for example, `fc.weight` becomes
`fc.parametrizations.weight.original`), so save and load checkpoints in the same parametrization state. A pretrained
checkpoint parameter cannot receive a non-unit gauge multiplier. Unsupported operations and parameter applications
fail explicitly with the operation or parameter name; there are no silent skips.

`param_groups` renders for the target named: `optimizer=` (an engine descriptor) gives `EngineOptimizer`'s groups;
`stock=True` gives the groups of the `torch.optim` class that executes the update exactly (`group["stock"]`,
`Rule.stock`: SGD's heavy ball as `SGD` with its own `momentum`, Adam's step as `AdamW`), taken from the descriptor
where one is given (`calculus.stock_class`, which the rule's must match). An update no class executes exactly (Muon, a
sphere, Lion, SGD with decoupled decay, which `torch.optim.SGD` couples before its momentum) is refused: use
`EngineOptimizer`. The mapping is exact for fixed betas; under a beta schedule `EngineOptimizer` weights past gradients
by the product of each step's betas, a torch class by the current ones.
`tensor_engine.codegen.generate(traced, model, rules, ..., reference=..., base_betas=...,
premises=coefficient_premises(derivation))` renders the same setup plan (`setup_plan.SetupPlan`: initialization,
multipliers, numeric op constants, parameter groups) with the runtime `Traced` runs (`setup_runtime`, copied) as
standalone Python importing only torch, with `optimizer(model)` building the stock class and each coefficient's
premises (`QUALIFIED_BY`).
`validate.conformance` performs the corresponding checks on a
hand-built `Graph` and `GraphModel`.

The Tensor Programs infinite-width limit is a second reference: `limit_reference` trains the
derivation's graph in the limit under its own rules and gives each row's kind per step (`kinds`: agree, real, noise,
unresolved, onset, convention, or one of the open kinds nondegeneracy, bound, crossover and refused), the `real`
disagreements, the `open` rows (neither confirmed nor refuted), and in `out_of_reach` every op and trained parameter
the limit has no rule for, or whose rules read an update rank its fixed batch does not realise (full-rank Muon:
`derive_in_limit_regime` derives at the limit's counted rank), or the refusal its run raised (a `LimitRefusal`; other errors propagate, and `real` raises on a
refused reference).
The limit shares code with the engine (`provenance`, `onset`, `roles`, claims, `parameterization.rule_for`), so there
its comparison is a consistency check of two engine paths, not an independent derivation.

```python
from tensor_engine import limit_reference

reference = limit_reference(derive_for(graph, ADAM), {"in": 8, "hidden": 16, "out": 8}, lr=0.02,
                            steps=1, robust=0, virtual=32, sample=128)
assert reference.applicable and not reference.real
```

### 3. Tune small, then transfer

```python
train_x, train_y = torch.randn(8, 8), torch.randn(8, 2)
base_weight_decay = 0.01

proxy = {"width": 8}

def fit(width, base_lr):
    torch.manual_seed(0)  # every candidate starts from the same initialization
    candidate = MLP(width)
    traced.init_(candidate, rules, {"width": width})
    groups = traced.param_groups(candidate, rules, {"width": width}, base_lr=base_lr, base_eps=1e-8,
                                 base_betas=(0.9, 0.99), base_weight_decay=base_weight_decay, reference=proxy,
                                 stock=True)
    traced.apply_multipliers(candidate, rules, {"width": width}, factors=derivation.factors,
                             branches=factor_branches(derivation))
    candidate_optimizer = torch.optim.AdamW(groups)
    for _ in range(3):
        candidate_optimizer.zero_grad()
        loss = (candidate(train_x) - train_y).square().mean()
        loss.backward()
        candidate_optimizer.step()
    with torch.no_grad():
        objective = (candidate(train_x) - train_y).square().mean()
    return float(objective), candidate

# Tune only O(1) constants on the proxy.
base_lrs = (1e-3, 3e-3)
selected_base_lr = min(base_lrs, key=lambda lr: fit(proxy["width"], lr)[0])
# Reuse that constant; the engine changes every width-dependent coefficient.
target_loss, target = fit(16, selected_base_lr)
assert target_loss >= 0
```

The search objective and data belong to the user; training runs never feed the derivation. The width-dependent
coefficients transfer automatically. Batch and duration transfer are less strongly validated than width transfer and
should be checked for the target workload.

Public evidence on CPU (`experiments/hf_transfer.py`, pre-registered): on `transformers`' `LlamaForCausalLM` and
`timm`'s `VisionTransformer`, driven only through this API, the engine's optimal base lr stays within 0.75 octaves from
width 64 to 512 (Llama 0.19; ViT 0.74, noise-limited) while SP's falls 0.5-0.8 octaves per width doubling; along depth
(2 to 8) it stays within the thresholds, noise-limited. With no clipping and no 1-D decay in any arm, the transferred
engine's paired test-loss excess over tuned SP at width 512 is +0.016 (1.3% of tuned SP's loss) on Llama, one-sided 95%
bound +0.034 to +0.038 (2.8-3.1%; worse in 3/3 seeds), and +0.089 (5.5%) on ViT (3/3 seeds, bound not recorded). The
curvature-derived margin Δ, and with it the difference in units of Δ and a non-inferiority verdict, is not computable
from the stored data: apply your own budget to the bound. 400 steps, far below TP5's minimum scale. Numbers, confounds
and run commands (about 4.3 h plus 2.8 h for the matched follow-up on 4 CPU cores): `docs/findings_log.md` (2026-10-31)
and the module's docstring. A per-role lr diagnostic (`experiments/hf_pergroup.py`) puts ViT's gap in per-role base
constants (findings 2026-11-01).

Transformers, ViTs, ResNets, U-Nets, and LoRA use this same interface when composed of supported primitives. Pass
`axes={"width": (32, 64), "depth": (1, 2)}` for multiple axes; repeated residual stacks are discovered structurally.
Frozen parameters use `requires_grad=False`; `pretrained=...` declares a frozen base trained previously.

Across architectures, `architecture_part(source, target, optimizer, ...)` exports the architecture part of moving base
constants between two `GraphModel`s (`docs/research/cross_arch_conversion.md`, Theorem S): per target group, the
structurally matched source groups (or why none), each side's first-step κ = b / a (the loss's curvature over its
decrease along the step) and the ratio κ_g / κ_h where structure certifies a Jacobian-only rescale (else
undetermined), the exact exposure ratio, the groups sharing its output mode additively (`roles.shares`) and its
gates. It is theory only; the data part (α, residual shares) and the conversion stay with the user. Deep models with
non-identical layers lose per-layer matching: layers alike by structure pair only when each side's layers are
equivalent, first steps included.

### Architecture lint

`lint(model, optimizer)` (a `Graph` or a `Traced`; `scale=` the target's axis values, for the findings that depend on
it) ranks what the engine derives into findings, each with the affected parameters, the structural reason, the scaling
and the design change that removes it:

```python
from tensor_engine import lint

for finding in lint(traced, ADAM):
    print(finding)   # e.g. [dead] txt.weight: never reaches the loss (all of it): reshape 'getitem'@0 reads only ...
```

Most severe first: parameters, or slices of them along any dim (rows, heads, experts), whose every entry has an
exactly zero gradient by structure (`tensor_engine.liveness`: a backward pass of per-primitive index-dependence rules,
checked against autograd; a forward read the backward stops, e.g. `padding_idx`, is named as such), and a traced
module's parameters its forward never reads, or the derivation does not step; stated desiderata that stability makes
infeasible; reads that vanish along a ray (degenerate inputs, diagnostic regime reads such as head collapse);
per stream update, blocks whose summed writes vanish from the trained stream; tensors that do not learn; parameters
whose data exposure vanishes along a ray (routed experts as N grows with k fixed: `starved` unless a `training=` schedule
resolves their lr, eps and weight decay, then the informational `exposure`, ranked last); sign-like reads before
their finite-width coherence crossover at the target (`scale=`, `finite_width`); coefficients read from a gradient that is only an upper bound (`one_sided`:
no attained backward path, e.g. behind a zero-init readout); gauge directions,
rescalings of parameters the loss is exactly invariant to (a weight read through a norm, W_q against W_k, a pre-norm
stream's writers), which nothing restores without weight decay or a fixed-radius manifold (`tensor_engine.rescaling`,
from per-primitive rescaling rules checked on the executed ops); undetermined coefficients; then `redundant`
(harmless to the loss in exact arithmetic; its rounding residue may be stepped): entries whose every change the loss is
invariant to (the same pass carries, per tensor entry, the primitives' invariances: a key bias, or the key slice of a
fused one). A trace also warns (`size_scalar`) of a forward number that changes with a scaling axis (a norm eps, an
activation slope) while the graph holds its base value (`Traced.unscaled`).

`lint(..., limit=trace)` reports the saturated Gaussian bases of an already-run Tensor Programs limit
(`rank_saturation`, `Trace.rank_saturated`: its rows reading them are refused) with the `virtual` that clears them (none given for a run that stopped early) and the rows it refused; the
limit is never run by lint.

`lint(..., precision=Precision(weights=BF16, tensors=FP16, accumulator=BF16))` (formats from `tensor_engine.formats`)
adds the precision analyses' base-free findings: steps that stall against the weight, stored tensors drifting out of a
fixed scale or a shared loss scale, growing sums in a low-precision accumulator, stochastic-rounding noise growing
against the batch noise. They rank below every structural finding, and `Precision.gauge` must be the gauge the
user's code stores weights in. Crossing sizes need base values, in the analyses' own calls (`tensor_engine.precision`).

**Demo** (`python -m experiments.lint_demo`, asserted by `tests/test_lint_demo.py`; small CPU traces at the versions of
`tests/requirements-corpus.txt`):

- **HF Llama:** nothing dead, fading, lazy or conflicting; two gauge components (the final norm's gain against
  `lm_head`; the block's with the embedding, six rescalings), each exact at c = 2 on the unrolled model and broken when
  a stream-moving one hits a single layer.
- **timm ViT, JAX init** (zero head): every gradient upstream of the head is `one_sided` at init, cut at the head.
- **HF ViT, timm ViT:** `k_proj.bias` (timm: the key third of `qkv.bias`) is redundant in every layer
  (softmax over keys is shift-invariant), plus gauges; at a fixed head count, head collapse on q and k.
- **HF GPT-2:** the key third of the fused `c_attn.bias` is redundant; the tied head's final norm is a placement gauge.
- **MoE** (Mixtral, Qwen3-MoE, OLMoE with `batched_mm` experts): nothing dead but OLMoE's `padding_idx` row (read by pad
  tokens, its gradient stopped by `nn.Embedding`'s definition: deliberate); gauges as for Llama, the router moving with
  its norm's gain and `gate_up_proj`, Qwen3-MoE's / OLMoE's q and k each cancelled by their norm. The router's top-k
  margin is `vanishing` against its trained scale (n^-1/2 at init, Θ(1) per step: the first steps re-rank;
  `docs/findings.md`, routing). With the experts growing at k = 2 the experts'
  exposure falls as k/N (`starved`: the demo's `training=` leaves the duration exponent, so lr and weight decay, open); the router's too under
  normalised weights, not under the default raw softmax weights (checked on the real models; its routed write, ~k/N of
  an expert's, is `fading`; `docs/findings_log.md`, 2026-11-02). The router's init stays at its per-axis product, below
  its joint stable bound (`not_maximal`), because the joint-ray derivation's stream sweep does not settle.
  DeepSeek-V3 (MLA, a shared expert) and GLM-4-MoE route by sigmoid scores: same gauges and margin; with experts growing the router is `starved` under normalised and raw weights alike (a sigmoid is
  entrywise: unselected logits get no gradient, checked on the real model), and the raw routed write does not fade.
  What traces: a selection bias that is a buffer (loaded per target; dead parameters then go unchecked, its value per
  layer not held), a group mask only where it provably allows every member (fewer groups than there are: refused),
  MLA's rotary as table products, not `rope` (a stated limit).
- **SD3 MMDiT** (diffusers): the last block's text queries (`add_q_proj`) are dead, its joint attention keeping only
  the image tokens (zero gradient on the real model); gauges for the text stream (read through norms only: exact with
  eps-free LayerNorms, else up to their eps), q against k and v against `to_out` across both streams (each exact at
  c = 2 on the real model with the LayerNorms' eps at 0).
- **At a target** (`hf_llama_target`, `scale={"width": 1024}`; `timm_convnext_target`, a ConvNeXt): every linear
  whose fan-in grows with width is `finite_width`: the base may lie before its sign read's coherence crossover.

### Geometry

Geometry is three independent choices (`geometry.py`):

- **Stream:** pre-norm, or nGPT's normalised stream.
- **Weight manifold and optimizer:** for example HyperP's MuonH on hidden matrices and AdamH on the edge
  matrices.
- **Gauge:** μP-style or unit scaling.

The presets are data: `mup`, `unit`, `hyperp`, `ngpt`, `synthesis`. `EngineOptimizer` executes any of them:

```python
from tensor_engine import PRESETS, EngineOptimizer, derive_for

geometry = PRESETS["hyperp"]
rules = parameterize(derive_for(traced.graph, geometry.optimizer), geometry.optimizer, geometry.gauge)
groups = traced.param_groups(model, rules, scale, base_lr=1.0, base_eps=1e-8, base_betas=(0.9, 0.99),
                             optimizer=geometry.optimizer, reference={"width": 8})
opt = EngineOptimizer(groups)
```

Resuming from `EngineOptimizer.state_dict()` is exact given identical parameters and gradients under the same
deterministic execution conditions. Pass `base_weight_decay=` to `param_groups` to give each group the engine's
weight-decay rule; free groups decay as `θ ← θ (1 − lr·wd)` (as `torch.optim.AdamW`), and a sphere group refuses a
nonzero decay (its radius replaces it).

### Structural probes

`tensor_engine.probes` measures the structural inputs the theory takes as assumptions (gradient noise scale, `P_eff`,
position correlation, attention `K_eff`, Muon rank, SOAP spectral decay) from ordinary forward/backward passes,
like shapes and never fitted to losses. See [`docs/probes.md`](docs/probes.md).

### Lipschitz certificates

`lipschitz.certify(model, seq_len)` (or `lipschitz.certify_module(traced, module, scale, seq_len)`) bounds a model's
output and its Lipschitz constants in every input and every parameter, per position in RMS. Each primitive states
its own bound; the composition multiplies along paths and adds over branches (Lean-proved). Constants are functions
of the weights, each measured in the norm `DUAL` steps in (`param_geometry.ParamNorm`): evaluate them at
`lipschitz.weight_norms(...)`, or at `lipschitz.projected_norms(...)`, which bounds every matrix kept on a `Sphere`,
`Stiefel` manifold or `SpectralBall` by its radius for the whole run (when its matrices are the norm's blocks), and a
`max_norm` table's lookup use by the column RMS its radius implies, for the columns a forward pass reads. An
op without a finite bound (top-k routing) is reported unbounded with its reason. A norm's global constant is
1/sqrt(eps); stating a floor on its input RMS (`lipschitz.measured_floors` reads one off a batch) replaces it. Under
the derived rules with `Stiefel` weights an MLP's certified constants do not grow with width.
`lipschitz_growth.exponents(certificate, lipschitz_growth.weight_scales(certificate, derivation))` derives how every
constant grows along each scaling axis or joint ray (depth through the blocks' recurrence) and what it assumes. Its
default is the worst case; with `typical=True` it states attention's head-spread premise (measured at one shape by
`lipschitz.measured_spreads`, not derived from the rules; training can concentrate a head), which makes a
transformer's constants width-independent where the worst case grows with the head count.

### Minimum width

`min_width.min_widths(model, factor, delta, inputs=None)` (or `min_widths_module(traced, scale, factor, delta, rules)`)
returns, per parameter and coefficient, the width from which the predicted init RMS of the parameter's op output holds
within `factor` with probability at least `1 - delta`, or `Undetermined` with the reason. Each primitive's `netsor`
reads its op as an instruction; the least width over the proved certificates whose hypotheses the program meets is
reported (`MinWidth.claim`): a plain chain by `mlp_init_rate` (any Lipschitz nonlinearity), `mlp_init_rate_homogeneous`
(relu: linear, not geometric, growth in depth) and `first_layer_rate` (first layer, any activation); the residual MLP by
`residual_init_window` (the executed embedding and the window included). Any other shape, a tied matrix, and every
training coefficient are `Undetermined`. `inputs` lists a dense input's mean square per position; `min_widths_module`
certifies the engine's Gaussian re-draw at the module's sample std. The widths are sufficient, not tight, and the
numerical steps are in `MinWidth.approximations`. Factor 2, delta 0.25:

| network (4 layers / blocks) | widths |
|---|---|
| relu chain, layers 0 to 3 | 15, 52, 89, 127 |
| tanh chain, layers 0 to 3 | 15, 78, 7.1e3, 1.5e4 |
| residual MLP, largest over matrices (relu / tanh) | 624 / 157 |

### Finite-width sign crossover

A sign or first-step Adam step's action has two terms whose energies are equal at the fan-in h (πP_eff/2 − 1 in the
sign limit, where the action's slope is 3/4), P_eff the effective position count it reads (`effective_positions`:
token collisions, a declared value, init kernels, a Gaussian law; for a lookup read at init, `ceiling`'s
cotangent-free bracket [1/T, E c_max / T]). Step one's action follows the derived lr exponent
within a tolerance from that tolerance's onset (P300 (14), `SignAction.onsets`). P_eff and h do not determine the width
drift of the loss-optimal lr (a referee's two-group toy on its plateau has a drifting optimum). Predictions cover lookup
reads (the collision count, only where the read's input is an odd position-wise map of one token lookup, at the id
count and T it was computed for) and reads given a caller-supplied input law; every other sign read (no law declared
or derived for it, mixed inputs, a parameter with several uses) and every axis along which P_eff is not fixed has an
undetermined step-one crossover.
`finite_width.report(d, optimizer, positions, axis, ratios, damping=u)` gives each read's conditional step-one
prediction (side of h, lr drift, delivered step, onsets; intervals for a bracketed P_eff) or why it is undetermined
(an uncertified estimate of P_eff, such as one kernel draw or the Poissonized collision count, decides nothing and is
shown as advisory);
`finite_width.declare` reads step one's crossovers at that P_eff. Neither changes a rule or predicts an optimum.

### Saturated changes (a limitation)

A change read at its cap (a norm over a fixed-size head behind a wide projection, a route's flip share) holds its capped
exponent only past an unlocated meeting width (`crossover.SATURATED`): where the term-to-cap ratio is ∝ η^p n^gap, it
reaches 1 at n_c ∝ η^(-p/gap) (η²n capped at η: n_c ∝ 1/η). Past it the width exponent saturates at the cap's, while the
magnitude may still depend on η, so first-step transfer across n_c is not guaranteed. For a fixed normed head on a
trained stream the input's relative change is ∝ η √n: the head's first turn grows as √n below n_c ∝ 1/η² and is capped
past it. That growth rests on dense feedback, the input's change aligned with the gradient through the projection,
stated where the engine reads it ('readout coherence'), not derived. The change rows a saturation's forward path reaches
are undetermined, never failed or passed; near the crossover, a step, decay, gradient, parameter or eps reading behind a
saturated norm is compared at the capped exponent. Whether hyperparameters transfer through the first ~100 steps across
it is open.

## Ablation-transfer demos (pending)

Zero-shot lr transfer along width on one Llama skeleton, under three ablations in which only an engine-decided factor
changes:

- **QK-norm on vs off:** the registered null control; the engine predicts no rule change along width.
- **Gated DeltaNet vs Kimi Delta Attention:** the token mixer.
- **MoE granularity g:** N = 8g experts, k = 2g active, expert width ∝ 1/g.

Arms: Engine, SP and μP, with base constants tuned on a d = 256 proxy and reused at d up to 2048, plus a cross-variant
arm (variant A's tuned constants used on variant B). The predictions come from the engine's rule diffs between paired
variants, never hand-written. Planned interface: the models in `experiments/models/llama.py`, the protocol in
`experiments/demos/PROTOCOL.md`, a CPU dry run in `tests/test_demos_dryrun.py` (every variant traces, derives, builds
its groups and takes two steps) and the GPU bundle in `experiments/demos/vast/`. Not landed yet; no results.

## Cross-architecture transfer: the architecture part (pending)

`docs/research/cross_arch_conversion.md`'s Theorem S splits each role's optimal base constant into an architecture
part (the output step per unit constant κ_h and the data exposure e_h) and a data part (α and ρ_h, tuned on the
source model). A library function will export the architecture part for any pair of traced models (κ_h, e_h, the role
match and the groups sharing each output mode) and report what it cannot match. It is theory only: the data part
stays the user's. Not landed yet.

## What it covers

| | |
|---|---|
| **Axes** | Width (several independent widths allowed), depth (per residual stack), sequence length, batch size, token budget (two-moment scaling from stated mean-gradient/noise dominance; the batch power is derived, the lr's token power is an asserted exponent γ_D, `TrainingScale.noise_dominated(duration_exponent=...)`, undetermined without it), heads / groups, experts, any declared quantity. Rules that aren't a single power law come out as min/max envelopes over coupled axes, e.g. Adam's lr ~ min(n^-½, √P_eff / n) (step one's action, not the loss-optimal lr: "Finite-width sign crossover"). |
| **Primitives** (`tensor_engine/primitives/`, one class each) | linear / conv, bias, activations, norms (incl. QK-norm), RoPE, gated units, softmax (over attention keys or a feature dim such as a router's experts), learned score biases, attention (including SDPA grouped-query key/value broadcasting), residual and normalised streams, gains, lerp, concat / reshape, dropout, and the frontier primitives below. |
| **Optimizers** (`calculus.py`) | Each optimizer is a chain of gradient transforms: SGD, Adam, Lion, Adafactor (factored second moment, update clipping), Adam-mini (block second moments from the parameter's structure), Muon, NorMuon, AdaMuon, Shampoo, SOAP, AdEMAMix, MARS (approximate form), LAMB and LARS (weight-relative steps), plus blocking and grafting, update-RMS matching and QK-Clip. Momentum filters are taps plus geometric tails (`linear_filter.py`). `DUAL` (`dual.py`) takes steepest-descent steps in each parameter's norm read off the graph (spectral, unit-RMS columns, rows, sign): Muon for any architecture, the steepest-descent form of Modula's normalised updates (`docs/papers/modular_norm.md`) without per-layer choices. A tied or packed parameter takes its governing use's step rescaled into every use's ball (`max_norm`). `Sphere(...)` puts any of them on a hypersphere (`step="tangent"`: steepest descent on its tangent space, with a certified gap, for a transform whose direction is a norm ball's LMO; for a tied parameter within max(1, C) / (1 - gap) of it); `Stiefel` and `SpectralBall` hold a matrix's singular values equal to, or under, its init's. ε and momentum rules follow from the transform; weight decay follows from an equilibrium-radius claim (none on a sphere, where the radius replaces it). Batch/duration rules read each transform's declared memory class. |
| **Precision** (`formats.py`, `precision/`) | Number formats as spec constants (fp32, bf16, fp16, fp8 E4M3 / E5M2, MX block scaling) against each tensor's exponents: update stagnation, stochastic rounding against batch noise, overflow / underflow, per-group fp16 loss-scale windows, fixed-scale drift per gauge (any format; fp8 the main case), accumulation error from each primitive's declared sums. Crossing sizes are evaluated only at base values the caller supplies. |
| **Constants** (`constants.py`) | Unit-scaling constants (activation gains, attention averaging, cross-position correlation, dropout's 1/(1−p)) by closed form or quadrature, never fitted. |
| **Assumptions** (`assumptions.py`) | Alignment, coherence and propagation are typed, stated assumptions. Every rule lists the ones it reads, so a validation mismatch can be traced to one. |
| **Input capture** (`capture.py`) | Muon's lr assumes its update captures a Θ(1) share of the input energy. `Derivation.capture` gives each Muon parameter its own-input, population, persistence and depth obligations, each derived, conditional on stated premises or undetermined, from per-primitive input-law rules and the loss's position invariances. Conditional alternatives do not change coefficients. |

Defaults preserve slow-memory Adam and fixed-memory post-filter normalisers. Adam may instead be declared hybrid
(fixed beta1, slow beta2); under `TrainingScale.noise_dominated(duration_exponent=γ_D)` its lr scales as `B^1/2 D^γ_D`,
decay as its per-step `B/D` over lr and epsilon as `B^-1/2` (co-scaled with √v, a stated default; Complete(d)P's
`√(D/B)` is a recorded disagreement); γ_D = −½ is the matched horizon (D / B_simple fixed).

Adding a primitive or an optimizer means writing one small rule. Nothing in the engine is specific to an
architecture, a layer role or an optimizer. Roles such as "embedding" or "readout" are derived from the
graph's geometry, never from names.

### MoE and frontier architectures

DeepSeek-V4, DeepSeek-V4.1-Flash and Kimi K3 needed no architecture-specific code. Each mechanism is a general
primitive or transform with its own proved claim area:

| Mechanism | Primitives / transforms |
|---|---|
| MoE, grouped projections (Routing) | `route` (top-k routing), `grouped` (stacked independent matrices, per-member Muon / sphere) |
| mHC, manifold-constrained hyper-connections (StreamMix) | `mix`, `sinkhorn`, `hyper_residual` |
| Linear attention: KDA, DeltaNet, GLA (Recurrence) | `delta_rule`, `shortconv` |
| Compressed / sparse attention, sinks (Compression) | `pool`, `keymask`, `sink_softmax`, `stop_gradient` |
| Block attention residuals, cross-layer reuse (DepthMix) | `depth_stack`, `depth_push`, `depth_read` |
| Post-norm blocks: `x = N(x + f(x))` | `stream_map` (the stream continued at a per-block normaliser of it) |
| Muon variants (UpdateNorms) | `UnitRMS` (update-RMS matching), `Balanced`, `ScoreClip` (QK-Clip) |

Experts are a scaling axis. Each expert's data exposure k/N enters through the route's sparse gradient, so its
Adam ε scales as (k/N)^½ with no MoE rule of its own. The replicas (`experiments/models/`) derive under Adam, Muon,
DUAL, HyperP and the published optimizer assignments, with only the routers' known degenerate reads under orthogonalised
updates (findings 2026-10-14, "Router nondegeneracy is not coordinatewise").

The derived rules disagree with the published recipes in several places, recorded and not tuned. One example:
update-RMS-matched Muon with a single lr does not transfer across width on its own. The comparisons are in
[`docs/findings_log.md`](docs/findings_log.md) ("Frontier architectures").

## Status

**Reproduced from first principles:**
- μP (SGD and Adam) and u-μP;
- Muon, and Qiu et al. 2025's width, depth and blocking tables;
- CompleteP (α = 1 derived) and Complete(d)P;
- HyperP, μS's attention norm, and nGPT's α ~ 1/L.

**Disagreements with papers** are recorded and explained, never tuned away (`tests/references.py`,
`docs/findings.md`). One example: Complete(d)P gives the final norm gain a width-independent Adam ε, but its
gradient is Θ(1/n), so ε should scale as 1/n. CompleteP's reference code agrees.

**Geometry results** (3 seeds, test loss, baselines tuned per condition): tuned HyperP beats tuned SP / μP AdamW by
~0.2–0.3 on ViT and ResNet; LoRA is the exception (tuned SP 1.498 vs HyperP 1.593 at width 256). Tables and open
questions, such as the duration exponent γ, are in [`docs/findings.md`](docs/findings.md).

**Formal verification** ([`formal/`](formal), Lean 4 + Mathlib):
- **Single source:** every claim the rules compute from lives once in `tensor_engine/claims/` and is
  generated into Lean. A test fails if a rule stops computing from its claim, or if any proof uses `sorry`.
- **The rule model:** 44 of the 44 primitives write their rules once in a small rule language
  (`tensor_engine/rulelang`), run in Python and generated into the Lean model, checked differentially against the
  Python on every rule call of the behaviour-dump derivations. The solver's symbolic affine minimum and its LP
  constraints are Python-only; Lean's `Saturate` is the ordered choice (equal to Python's piecewise minimum on ordered
  scales, an upper bound otherwise).
- **Infinite-width limits:** proved for the ops the engine runs. These are Tensor Programs master-theorem
  instances: MLPs, batches, SGD / Adam / Muon, relu, RMS norm, residual streams and an attention head.
- **Trained networks:** the derived exponents are proved to bound a trained 2-layer relu MLP under Adam or
  Muon, with no gradient-independence assumption.

Every claim's proof uses only Lean's three standard axioms: no `sorry`, no `native_decide` (`tests/test_claims.py`).
Verify it with `python tools/lean_cache.py build --no-cache` (Lean 4.34.1, Mathlib v4.34.1; see "Running").

Checklist and gaps: [`docs/formalization.md`](docs/formalization.md). Status, what each Lean area verifies and through
which bridge: [`docs/formalization_map.md`](docs/formalization_map.md). It counts the claims the engine's rules
compute from (single source) and those credited (declared bounds, or a statement Lean finds total, covering the
reading; no undischarged premise), and separately reports hand-written Lean reachable from single-source claim roots
and from the sampled differential-test rule model; line volume is dominated by a few large files, so neither
percentage is a fraction of engine behavior proved.

## Layout

| Path | Contents |
|---|---|
| `tensor_engine/` | The engine. Main modules: `graph` (the IR), `primitives/` (per-op rules), `calculus` (optimizer transforms), `solve` (constraints → exponents), `parameterization` (gauge rendering), `sde` (batch / duration), `frontend` (torch.fx tracing), `codegen` (the rules as a standalone file), `torch_model` / `torch_optim` (execution), `claims/` (the formal claims). |
| `tensor_engine/` (analysis) | `roles` (residual streams and per-row sphere sides, read from graph structure), `provenance` (Tensor Programs bookkeeping: where each vector came from), `onset` (which tensors and updates are zero at which step), `capture` (Muon's input-capture obligations), `nondegeneracy` (when each rate switches on, and the LP rows that witness it), `uniqueness` (whether the derivation follows from the constraints or from the priority order), `param_geometry` (each parameter's operator geometry), `assumptions`, `constants`, `validate` (conformance checks), `lipschitz` (Lipschitz certificates of a model's maps), `lipschitz_growth` (how a certificate's constants grow along each axis). |
| `tensor_engine/tp/` | The Tensor Programs infinite-width limit of engine graphs: a validation of the engine, never an input to it. |
| `tensor_engine/` (optimizer execution) | `torch_optim` (`EngineOptimizer`, running each calculus transform's `execute`), `newton_schulz` (Muon's orthogonalisation), `unit_ball` (a norm's ball: value, LMO, projection, dual norm), `max_norm` (DUAL's step in a max of uses' norms), `tangent` (steepest descent on a manifold's tangent space), `update_norms` and `score_clip` (frontier optimizers' update normalisation and QK-Clip), `gradient_spectrum` (SOAP's spread), `step_correlation` (lag correlations of executed steps: the weight-decay equilibrium's correlation factor). |
| `tests/` | Unit, conformance and differential tests. Every primitive and transform gets a numerical conformance test that measures its scales in torch at several sizes. `tests/golden/` pins the engine's behaviour (see `tools/behaviour_dump.py`). A check, as `tests/test_plants.py` finds it in the source of `tensor_engine/` and `experiments/` (a def or lambda named check / checked / verify…, a def returning a verdict type or judging `Check`s, a bool in the validation layer, a raising renderer; a plain bool elsewhere counts as a predicate and is not found), registers in `tests/plants/` a planted fault and a clean case, both judged through the check's own call, or a named exclusion with its reason. |
| `tools/` | Scripts: the behaviour dump, the release package check (`package_check.py`), the Lean certificate generators (`solver_certificates.py`, `coefficient_certificates.py`), and the formalization map (`formalization_map.py`: which Lean verifies which engine computation). |
| `experiments/` | Validation experiments sized for one consumer GPU: coordinate checks, LR-transfer sweeps. Each module's docstring says what it tests. |
| `formal/` | Lean proofs (generated claims, proofs, executable ops, the rule model). |
| `docs/` | `findings.md` (current beliefs and an index) with `findings_log.md` (the dated entries), `todo.md` (priorities), `formalization.md` (checklist), `formalization_map.md` (what each Lean area verifies), `research/` (per-paper technical notes). |

## Running

```bash
pip install -e ".[dev,torch]"          # pytest, pytest-xdist, mpmath; torch
pip install -e ".[experiments]"        # also matplotlib, for the experiments that plot
```

Contributors: read `CONTRIBUTING.md` first.

`highspy` (the LP solver of the derivation) is a runtime dependency and comes with the base install.

```bash
python -m experiments.coord_check --axis depth
```

### Running the tests

`tools/bootstrap.sh [--lean]` sets up a fresh Linux VM and ends with `BOOTSTRAP OK`.
`tools/golden_diff.py` classifies a derivation-golden change.
`python -m tools.code_check --list` runs the source checker (`CONTRIBUTING.md`'s rules as AST invariants over resolved
names, plus pinned ruff); `tests/test_code_check.py` fails on a site beyond `tools/code_check_allow.py` (BENIGN / DEFECTS), on a
stale entry, and on an entry absent from the merge base's list (needs `origin/master` fetched). The only exemption is a
`# boundary: float — <reason>` comment on an exact-layer statement or `def` header.

```bash
python -m pytest -n 4 --dist loadfile --basetemp=<dir> -m "not slow and not lean"   # fast tier: after every change
python -m pytest -n 4 --dist loadfile --basetemp=<dir> -m "not slow and not lean" --replicas reduced  # task-PR tier
python -m pytest -n 4 --dist loadfile --basetemp=<dir>                              # full suite: the merge gate
python -m pytest                                                                    # serial
python -m pytest -m "not lean"                                                      # without the Lean toolchain
python -m pytest -n 4 --dist loadfile --shard 2/3                                   # machine 2 of 3
python -m pytest -n 4 --dist loadfile --changed-since master                        # dev loop: test / tool edits
# refresh tests/file_times.json and tests/file_memory.json from a complete Linux run (or the fast tier's class)
python -m pytest -n 4 --dist loadfile --write-file-times \
    --expect-failure tests/test_behaviour_dump_execution.py::test_execution_behaviour_matches_golden \
    "Failed: execution.txt dump differs from its golden"
```

The seed-design freshness test (`test_seed_designs_block_is_current`) is slow-tier: trains run it, and the train lead runs
`python -m experiments.demos.seed_design rekey` once per train (about 35 min per generation, the generating side cached in
`results/`). Task PRs never touch `experiments/demos/seed_designs.json`.

An integration train runs the full suite once, on its frozen merged head, as K cloud machines (`tools/shard_run.py`).
A full-tier `collect --write-times` records that run (sha, invocation, each failure's class from `--base`, which
`rerun` upgrades to `passed on rerun` and `rerun --at` to its base class) in `tests/full_tier.json` (the train commits
it). The record passes when every failure meets bar (a): same on base or passed on rerun. A train runs the full tier
at least every `FULL_EVERY` (30) first-parent commits: on a `cl-train-*` ref a fast-tier `prompts` is refused and
`collect` fails unless the record passed and is that recent, and any fast-tier `--write-times` is refused; on other
refs (a task PR's fast tier) both only print the note:

```bash
python tools/shard_run.py prompts --shards 12 --tier full --ref <branch>   # an invocation id, one prompt per session
python tools/shard_run.py run I/12 --tier full --invocation ID              # what each prompt runs: tests, upload
python tools/shard_run.py collect --sha SHA --ref <branch> --tier full --shards 12 --invocation ID --base MASTER_SHA MASTER_ID [--write-times]
python tools/shard_run.py rerun --sha SHA --tier full --shards 12 --invocation ID [--at origin/master]   # bar (b) / bar (a)
```

Bars: (a) every failure passes on rerun or fails identically on master (`rerun --at`: same phase, crash
`file:line: Type` and normalised message); (b) every failed id and the affected tests (every test in a failed id's file)
pass on rerun (`rerun`, which keeps pytest's exit code; an unrun or uncalled target fails, a skip passes only for a
listed id that did not fail; a failed id must pass, not xfail).

A shard expects only the failures in its own files. Each machine uploads its summary line, elapsed time, failures,
collected and ran ids and table rows (both tiers: the fast tier's `-m` selects one whole time class), and every train
commits `collect --write-times`' tables, so the shard weights follow the suite. `collect`
fails a shard where a collected id has no or more than one JUnit outcome, never ran its test function (an
`xfail(run=False)`: no `called` property) or skips an id not in `tests/expected_skips.txt`. It checks that the shards
together are the inventory (`--collect-only -q` without the ini `addopts`; `PYTEST_ADDOPTS` / `PYTEST_PLUGINS` are
refused), each test once. It classifies each failure against a complete
base run, and `--write-times` (refused unless the run is complete and every shard wrote tables; a file with an
unexcused failure on any shard keeps its old rows, so a file that keeps failing keeps stale ones) merges the rows.

A file above 300 s (`SPLIT_SECONDS`) is split into units for `--shard` and `--dist loadfile` (`split_units`): its
heaviest pieces (a `shares` group, a test function, each test of a function above 300 s) peel off until the rest is
below 300 s. A shard weighs each file by the classes its run executes (`run_classes`: the fast tier's `-m` its fast
class, release only under `--release`); `--write-file-times` rebuilds those classes' rows and keeps the others. A
machine still takes at least its longest unit and all readers of a shared build; memory-heavy files stay whole on one
worker. The machines must collect the same node ids and `shares` keys (`collect`'s partition check).

`--write-file-times` records such a file per test; machines' rows merge by the machine that collected the test, and a
split file's peak is the largest.

The suite is CPU-bound; the rulecheck attribute corpus is built once per run in a process pool (half the cores while
other files run, all of them otherwise) and shared by the workers through `tests/disk_cache.py`. A test that reads such
a shared build requests its fixture (`rulecheck_corpus`; `tests/prebuild.py`): the run builds it in the background from
the start, hands its light readers' files out last, and `--shard` keeps all its readers in one shard (a `per_machine`
build, which every machine reproduces bit-identically, lets them split). `--dist loadfile` keeps each file (or unit)
on one worker and schedules light ones by duration for the selected test classes (fast, slow and lean). `--write-file-times` records these durations in `tests/file_times.json` and Linux per-file peak RSS (GiB) in
`tests/file_memory.json`. Files above one worker's share of `--memory-budget GiB` run first on one worker, largest
first, and other workers start as their shares fit alongside the largest remaining file. The budget counts only test
workers, with the Linux default reserving 1.5 GiB of MemTotal for the prebuild pool and controller; elsewhere
`--dist loadfile` requires `--memory-budget`.
With a budget, the summary reports how many collected files have no recorded peak and are counted as light.
Each worker's intra-op threads default to its share of the cores (`OMP_NUM_THREADS`, `tests/conftest.py`). `--basetemp`
avoids a stale per-user temp directory. The markers only select tests; an unmarked run executes everything
(`tests/conftest.py` lists them): `lean` runs `lake`, `slow` takes more than about 10 s, `corpus` needs
`tests/requirements-corpus.txt` (aborts when missing). `--replicas full|reduced` (default `full`; the header prints it)
picks the frontier replicas the replica tests derive: task PRs run `reduced`
(every sublayer kind of a block once, `experiments.models.frontier.REDUCED`; the structural bug classes are listed in
`tests/frontier_replicas_shared.py`), integration trains `full`. `full_replica` tests assert the full replicas' exact
configuration and skip under `reduced`. `--changed-since REF` (`tools/test_select.py`) runs the test files whose static
import closure holds a file changed since REF, every file for a non-Python change: a dev-loop convenience, never a
substitute for the fast tier or suite (it cannot see state one test file leaves for another). It helps for edits to
tests, tools and experiments; an engine edit selects nearly every file (imports inside functions tie the engine's
modules together, and conftest reaches the corpus builder). `tools/test_select.py --train BASE` is a merge train's
preflight before committing an incoming squash (the working tree's changes): of the test files the incoming change
reaches, those it or the train since BASE touched (a doc or golden edit reaches every test, so then every touched one).

The dependency map (`tools/dep_map.py`, whose docstring has what it records, the selection rule and its assumptions):

```bash
PYTHONHASHSEED=0 TE_REQUIRE_LEAN=1 python tools/dep_map.py record --out MAP.json.gz -j N --workers 4   # lake on PATH
python tools/dep_map_store.py upload MAP.json.gz        # nightly, on master: the bucket's dep-maps/<commit>.json.gz
python tools/dep_map_store.py fetch --out MAP.json.gz   # the newest stored map at most 20 first-parent commits back
python tools/dep_map.py select MAP.json.gz --workers 4   # the files --select-from-map MAP.json.gz runs, with reasons
```

`--workers` is the train's `-n`; on K machines, `record --part I/K` each, then `merge PART... --out MAP`.
`--select-from-map MAP` is advisory (a dev loop, or a train comparing it with its full run), never a train's gate:
it is not yet shown sound and useful.
`tools/dep_map_mutation.py` checks the rule against injected faults.

The Lean proofs need Lean 4.34.1 and Mathlib v4.34.1. Build them with `cd formal && lake build`. The Lean tests run
when `lake` is on PATH and are skipped otherwise, and the summary prints `lean skips: N`. `TE_REQUIRE_LEAN=1` aborts
instead. A clean project build takes hours. The module cache on a private S3 bucket (Cloudflare R2; set
`R2_ENDPOINT`, `R2_BUCKET`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`) shares builds module by module, and Lake
itself checks each entry's input hash, so a stale entry costs a rebuild, never a wrong result, as long as an
artifact holds what its entry says (the upload checks that, below; the cached proofs
themselves are not kernel-rechecked):

```bash
python tools/lean_cache.py build [targets...]   # Mathlib cache + module fetch, `lake build`, upload what was built
python tools/lean_cache.py build --no-cache     # release verification: the targets' closure elaborated locally
python tools/lean_cache.py fetch                # only the download
python tools/lean_cache.py gc                   # delete objects not written for 30 days
# Drop entries and artifacts that no object names.
python tools/lean_cache.py evict --input-hash H # or use --module M for the current object
```

`lake build -o` records, under each module's input hash, the `.ltar` already lying in `formal/.lake/build`, or packs one
from the files there, and a consumer unpacks it unchecked. Build directories shared between checkouts (a hardlinked copy
from `cp -al`, or `formal/.lake/build` or `formal/.lake` a symlink or junction) share their traces, which Lake rewrites
in place: one tree's rebuild gives the other's older olean the new input hash, and the archive made from it reaches
every machine. So the tool unlinks a linked build directory (refusing a linked `formal/.lake`; `formal/.lake/packages`
may be linked), clears one whose traces another path links to, shares nothing from one linked during the build, and
checks each pair new to a module object before it is published: the archive must hash to its name, hold what its trace
records and be the files of this build directory (a pair whose stored artifact has no regular local file to check is
refused).

`evict` drops entries and deletes artifacts; always pass `--ban` for hashes known to be bad. Without it only a pair that
fails the check above gets a tombstone, so a self-consistent archive of an old olean, which passes it, can be published
again by a machine whose Lake cache holds it. Tombstones never expire; the machine must also delete its `LAKE_CACHE_DIR`
and `formal/.lake/build`. Not detected: one input hash with two different archives. Oleans embed the checkout's path, so
the same source built in two checkouts gives two sound archives, and rejecting the pair would make every machine with
another path evict the others' modules.

Trust: a cached output proves no more than its uploader is trusted, i.e. anyone holding the bucket's write key. Lake
verifies each download against its content hash (64-bit, not cryptographic: it catches corruption and truncation, not
a forger); a stronger digest would not help, since a writer can also write the mapping that names it. Release
verification therefore runs `build --no-cache`, which re-elaborates and kernel-checks the selected targets' closure
locally (~70 min on 4 cores). A `leanchecker` kernel replay of the cached oleans costs more than that
(~4.5 s per module), so it is not used.

Trust boundary of `lean_cache.py`: the bucket's writers (our agents) are trusted, so a forged artifact with a matching
mapping is out of scope; machines are single-user; toolchains are elan's and immutable (any other is refused before
building, also by `--no-cache`, as is one changed in place; a compiler replaced during a build fails it with exit 4).
Within it the tool never reports success for code that does not elaborate and never exposes credentials; outside it, it
refuses loudly.

After editing a claim, run
`python -m tensor_engine.claims --write` to regenerate the Lean statements.

## Release

The public repository is one squashed commit of the tree `tools/release_tree.py` exports: the files of HEAD on its
allowlist, each reference to a paper source rewritten into the paper's citation. It refuses while a shipped file holds
a secret-shaped string, a local path or a mention of a file the export drops; `tests/test_release_tree.py` keeps
secrets and local paths out of the tree at every commit.

1. Set the version in `tensor_engine/_version.py`.
2. `python tools/release_tree.py <empty dir>`: fix every blocker it lists, commit, rerun until it writes the tree.
   It also refuses while a release model has a known conformance miss (`tests/known_misses.py`).
3. In the exported tree (`git init`, one commit), on Linux:
   - the full suite: `pip install -r tests/requirements-corpus.txt`, then `python -m pytest -n auto --dist loadfile`;
   - the release tier, left out of that run, over ~8 VMs (each building its own pinned measurement of every release
     replica, one after another: DeepSeek-V4.1's ~2.5 h, Kimi K3's ~4.5 h at 12.7 GB, plus the second sweep). The
     VM's declared memory caps that sweep's widest build (`TENSOR_ENGINE_RUNNER_MEMORY_GB`, default 16: ratio 16;
     64 or more: uncapped), refused where the process's cgroup or physical memory is below the tier's need; a sweep
     capped below its widest meeting fails the gate and R9 stays open. VM I of 8
     runs `TENSOR_ENGINE_RUNNER_MEMORY_GB=64 python -m pytest --release -m release -n 3 --dist loadfile --shard I/8
     --junitxml=<file>`
     (`tools/shard_run.py` runs train tiers only);
   - `python tools/replica_digests.py --machines 8 <every VM's JUnit>` must find one digest per replica, the same on
     every VM that read it;
   - `python tools/package_check.py`: builds the sdist and wheel twice, checks they reproduce, installs each into fresh
     venvs with and without `[torch]` and runs this README's library workflow (active pip configuration; never uploads);
   - Lean: `python tools/lean_cache.py build --no-cache`, then `lake build TwoStepCert` in `formal/`;
   - `python -m tools.formalization_map --check` (the published map is current).
4. On the Windows reference machine: `python -m pytest tests/test_behaviour_dump_execution.py` (the execution golden).
5. Squash: the exported tree becomes the public repository's single commit, `Tensor Engine <version>`.

Owner actions:
- the licence: the tree ships Apache-2.0 (`LICENSE`, `NOTICE`, `pyproject.toml`) as a placeholder until confirmed;
- the papers' borderline licence rows (CC BY-SA, NC-ND, none stated), if any transcription is to ship;
- the PyPI upload of the checked artifacts;
- the public push of the squashed commit.
