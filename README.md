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

The verified core (a library compiled from `formal/TensorEngine/Core`, loaded by `tensor_engine/core.py`) computes the
scale orders the derivation relies on; its proofs cover its typed replies, not the text protocol or its decoding.
`python tools/build_core.py` builds it in a clone (elan with the toolchain in
`formal/lean-toolchain`; on Linux and macOS also git, network access, cmake, make, a C++ compiler and the gmp,
libuv and OpenSSL 3 headers); `pip install` from a clone builds it too when elan's `lake` is on PATH, and then fails if
the other prerequisites are missing. Without it each derivation warns (`CoreUnavailableWarning`) and states
`verified core unavailable`. Calls needing product comparisons or nontrivial exposure shifts are refused. Where conservative
fallbacks apply, coefficients can differ (every update structure is read as aligned, so a flat or sign-like
update's can).

Licence: Apache-2.0 (`LICENSE`, `NOTICE`).

## Scaling rules in plain language

What the engine assumes (modelling choices are `Assumptions` fields; the stated assumptions a derivation read are in
`Derivation.stated`):

1. **At init, a weight and its input are independent.** A sum of n independent terms grows like √n (CLT).
2. **Training aligns.** A weight's update is built from the inputs the layer has seen, so it acts on later inputs
   like n terms pointing the same way and grows like n, not √n (LLN). No update of the same size can do more. If you
   know your updates are less aligned, declare it (e.g. how many effectively independent positions a step sees,
   `Graph(positions=...)`): the engine then allows larger learning rates, which are right only if the declaration is.
3. **A weight meets the input changes it caused.** Backpropagation sends the gradient through a weight's transpose,
   so the changes upstream layers make to that weight's input line up with the weight. Weights are sized for that
   aligned effect, not only for their random size at init (`Assumptions.propagation`).
4. **Every update moves its output by Θ(1); a residual block's update by Θ(1/L).** By default the L blocks' updates
   are assumed to add up in the same direction, so each residual branch is scaled by 1/L (CompleteP's α = 1).
5. **How a step's size follows the gradient belongs to the optimizer** (`calculus.py`): linear for SGD, scale-free
   for Adam, Lion and Muon.

What they imply for plain MLPs and transformers (derived, not looked up):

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

## What is ready

- **Derivation and setup.** Coefficients, and the assumptions they rest on, for torch modules built from the
  supported primitives (MLPs, transformers, ViTs, ResNets, U-Nets, LoRA, MoE), applied by the library workflow below.
- **Verification: `stated` at best.** No coefficient is certified end to end yet. On every test graph each coefficient
  is `stated` or `undetermined`, none `proved` or `derived`, and the strict certificate checker certifies 71 of
  the 355 exponents it was run on (eight test graphs, Adam; `python -m tools.cert_whatif --strict`): it does not yet
  accept every fact the Python derivation decides (first blockers by family: `tools/derivation_certificate.py`).
  From a clone with the core built (`python
  tools/build_core.py`; without it every coefficient reads uncertified, core unavailable), `python
  tools/derivation_certificate.py <model>` prints each solve's `certified k/n` (`--help` lists the models). `stated`
  means the value follows from the derivation under the named assumptions in `Derivation.stated`; whether they hold for
  your model is yours to check. The Lean proofs (Status) cover claims the rules compute from, not whole coefficients.
- **Transfer evidence: small and mixed.** On CPU, at width 512 after 400 steps, the engine with its
  transferred base lr ends 1.3% (Llama) and 5.5% (ViT) above tuned SP's test loss ("Tune small, then transfer").
  The width-transfer demos have no results yet.
- **Frontier replicas.** The dense Llama replica passes its width-transfer readiness gate. DeepSeek-V4.1-Flash and
  Kimi K3 derive but are not ready for transfer: their width conformance gates fail (DeepSeek on listed misses and
  lost coverage, Kimi on lost coverage).

## Library workflow

The primary path is **trace → inspect/export coefficients → apply them → validate → transfer**. The engine derives
relative scaling laws; tune the remaining O(1) base constants on a small model, then reuse those constants at scale.

Only names in `tensor_engine.__all__` are public API; every other module is internal (importable by path for the
repository's tests, tools and experiments, with no stability promise). Every python block of this section runs
as a test (`tests/test_library_api.py`).

### Quickstart

Trace a model at two widths, derive its coefficients and the assumptions they rest on, and train the target model.
Later blocks of this section continue in this block's namespace; a decoder language model's quickstart closes the
section.

```python
import torch
from torch import nn
from tensor_engine import (ADAM, MSE, EngineOptimizer, derive_for, factor_branches, format_stated, format_table,
                           parameterize, trace)

class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))

x, y = torch.randn(32, 8), torch.randn(32, 2)  # the training batch
example = lambda model: (x,)                    # trace with the training step's shape
traced = trace(MLP, example, widths=(4, 8), layouts={"x": "BF"}, objective=MSE)   # the loss below
derivation = derive_for(traced.graph, ADAM)
rules = parameterize(derivation, ADAM)
print(format_table(rules))                      # init std, multiplier, lr, eps, wd, betas per parameter
print(format_stated(derivation.stated, derivation.unresolved))   # what the coefficients rest on, how to check
print(format_stated(derivation.conventions))    # the engine's conventions it read: no premises on the model

model, scale = MLP(64), {"width": 64}           # the target, built at its scale
traced.apply_multipliers(model, rules, scale, factors=derivation.factors,
                         branches=factor_branches(derivation))
traced.init_(model, rules, scale)
optimizer = EngineOptimizer(traced.param_groups(model, rules, scale, base_lr=3e-3, base_eps=1e-8,
                                                base_betas=(0.9, 0.99), optimizer=ADAM, reference={"width": 8}))
for _ in range(100):
    optimizer.zero_grad()
    (model(x) - y).square().mean().backward()
    optimizer.step()
```

`widths=(4, 8)` are the two builds the trace reads each dimension's width exponent from, plus a third at 8²/4 = 16 that
checks every exponent read; the smaller is the trace's base build. `reference={"width": 8}` is the build the base
constants were tuned at, which can be any build. The base constants (`base_lr`, `base_eps`, ...) are the O(1) numbers
the theory leaves open: tune them on a small model and reuse them at scale (section 3). Each value has one anchor:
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
reads module settings and FX arguments only through logged views and tensor values through each build's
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
  (`tests/test_forward_state.py`, `tests/test_setup_path.py`).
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
issues), `conformance-failed` (an executed check fails or is unresolved, i.e. underpowered, undetermined or unmeasured:
`validate.misses` of a conformance run, applied by
`verification.failed` or `lint(..., conformance=...)`) or `undetermined`. Today no coefficient is `proved` or
`derived` ("What is ready"). `verification.summary(rules)` prints the counts per level and the parameters at each.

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
from tensor_engine.assumptions import DataLaw
from tensor_engine.verification import summary

model = MLP(16)
scale = {"width": 16}
traced.apply_multipliers(model, rules, scale, factors=derivation.factors,
                         branches=factor_branches(derivation))
traced.init_(model, rules, scale)
groups = traced.param_groups(model, rules, scale, base_lr=3e-3, base_eps=1e-8, base_betas=(0.9, 0.99),
                             base_weight_decay=0.01, reference={"width": 8}, stock=True)
optimizer = torch.optim.AdamW(groups)
verified = validate.verify(MLP, example, {"x": "BF"}, ADAM, {"width": (8, 16)}, objective=MSE,
                          data_law=DataLaw(gaussian_target_rms=1.0))
print(summary(verified.rules))     # every coefficient not passed on this model, with what was measured and why
```

`verify` traces, derives, renders and measures the user's module: a pilot run sizes a confirmation run on fresh seeds
to the seeds each check needs for 80% power against an exponent off by `validate.DEPARTURE` (1/4) beyond the
finite-size allowance, and only the confirmation is judged, at the level and on the tests the pilot froze (5% split
over every axis's tests). Each coefficient gets a `verification.Outcome` per axis: passed or
bounded only on the sides a check identifies (the coefficient's exponent off by 1/2 moves the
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
assumptions the law's limits rest on. Pass the same `init_law` to `validate.module_conformance` and
`codegen.generate`.
Under a unit gauge's rules (`PRESETS["unit"].gauge`) these execute unit scaling:
unit stored entries, and multipliers carrying each use's base gain and the op constants, which need
`apply_multipliers(..., derivation=derivation, seq_len=T)` (refused where a constant cannot move exactly into a
multiplier). The per-group base ratios this fixes are stated, not derived.
Rules execute only under the optimizer contract their derivation recorded: `derive_for(graph, optimizer)` records,
per parameter, everything the coefficients read of the descriptor (transform, manifold, coupled L2, memory clocks,
orthogonaliser, stated premises), `export_rules` / `load_rules` keep it, and `parameterize` and `param_groups` refuse
another contract (a descriptor under another name with the same contract passes; one changed since does not). Rules
from `derive(graph)`, which reads no optimizer, render for display but `param_groups` refuses them. Each group carries a
copy of the descriptor taken when it is built. A stock `torch.optim` class runs the groups correctly only for the
optimizer they were derived for (Adam groups with `AdamW`); for any other descriptor use `EngineOptimizer`, which
refuses groups derived for different optimizers.

`apply_multipliers` comes first, and only once: it registers each parameter use's multiplier (a tied use's free
factor in it), writes numeric constants and scopes the `multiplier(...)` markers' values to that model's modules'
`forward` calls (also called directly), so one model's setup never moves another's; outside them a marker a live
set-up model declares is refused (another method, a closure: wrap it in `markers.marker_scope(model)`), as is a
checkpointed plain function's recompute (checkpoint module calls);
`init_` and `param_groups` refuse a model whose applied values are not what their rules make of its inputs, or that
lacks them where the plan has any. PyTorch parametrization changes state-dict keys (for example,
`fc.weight` becomes `fc.parametrizations.weight.original`), so save and load checkpoints in the same
parametrization state. A pretrained checkpoint parameter cannot receive a non-unit gauge multiplier. Unsupported
operations and parameter applications fail explicitly with the operation or parameter name; there are no silent skips.

`param_groups` renders for the target named: `optimizer=` (an engine descriptor) gives `EngineOptimizer`'s groups;
`stock=True` gives the groups of the `torch.optim` class that executes the update exactly (`group["stock"]`,
`Rule.stock`: SGD's heavy ball as `SGD` with its own `momentum`, Adam's step as `AdamW`), taken from the descriptor
where one is given (the rule's must match it). An update no class executes exactly (Muon, a
sphere, Lion, SGD with decoupled decay, which `torch.optim.SGD` couples before its momentum) is refused: use
`EngineOptimizer`. The mapping is exact for fixed betas; under a beta schedule `EngineOptimizer` weights past gradients
by the product of each step's betas, a torch class by the current ones.
`read_optimizer(torch_optimizer, traced, model)` reads a stock `torch.optim` optimizer as a `Reading`: the descriptor to
derive with (SGD: heavy ball, Nesterov, no momentum: no beta read, fixed memory; Adam, AdamW (`amsgrad` too: Adam's
exponents, its run max stated to track V); RMSprop (uncentred, no momentum: the gradient over its own uncorrected RMS,
alpha fixed); ASGD with `lambd=0`; `weight_decay` coupled as L2 where torch adds it to the gradient) and `bases`, each
group's lr, eps, betas and weight decay per engine name, the keywords `param_groups` and `generate` take
(`**reading.bases`): each parameter's coefficients scale its own group's base, so AdamW without decay on biases and
norms renders no decay there. Groups are matched to the trace's parameters (stacked blocks, tied and parametrized
weights; one engine name read with two descriptors or bases is refused), and every parameter the trace trains must be
in one. SGD's momentum is its `base_betas` (beta1; it reads no beta2), so the caller passes none; torch's RMSprop,
ASGD and momentum-free SGD hold and read none, so there the caller passes `base_betas`.
Every base value `param_groups` takes is one value or a mapping from engine name to its own, as are `parameterize`'s
`run` and `base`. Every other class (NAdam, RAdam, Adamax, Adagrad, Adadelta, Rprop, SparseAdam, LBFGS, Muon,
Adafactor) and setting (RMSprop's `centered` and `momentum`, `dampening`, `maximize`) is refused with the reason. A
Nesterov step has no first-step certificate (its first step is (1 + mu) lr G).
`tensor_engine.codegen.generate(traced, model, rules, ..., reference=..., base_betas=...,
premises=coefficient_premises(derivation))` renders the same setup plan (initialization,
multipliers, numeric op constants, parameter groups) as standalone Python importing only torch (and, for a model with
`multiplier` markers, `tensor_engine.markers`), with
`optimizer(model)` building the stock class and each coefficient's premises.
`validate.conformance` performs the corresponding checks on a hand-built `Graph`.

The Tensor Programs infinite-width limit is a second reference: `limit_reference` trains the derivation's graph in the
limit under its own rules and gives each row's kind per step (`kinds`: agree, real, noise, unresolved, onset,
convention, or one of the open kinds nondegeneracy, bound, crossover and refused), the `real` disagreements, the `open`
rows (neither confirmed nor refuted), and in `out_of_reach` every op and trained parameter the limit has no rule for, or
whose rules read an update rank its fixed batch does not realise (full-rank Muon: `derive_in_limit_regime` derives at
the limit's counted rank), or the refusal its run raised (other errors propagate, and `real` raises on a refused
reference). The limit shares code with the engine (its vector bookkeeping, onset and role analyses, claims and rule
rendering), so there its comparison is a consistency check of two engine paths, not an independent derivation.

```python
from tensor_engine import limit_reference

reference = limit_reference(derive_for(graph, ADAM), {"in": 8, "hidden": 16, "out": 8}, lr=0.02,
                            steps=1, robust=0, virtual=32, sample=128)
assert reference.applicable and not reference.real
```

### 3. Tune small, then transfer

```python
train_x, train_y = torch.randn(32, 8), torch.randn(32, 2)    # the traced batch shape
base_weight_decay = 0.01

proxy = {"width": 8}

def fit(width, base_lr):
    torch.manual_seed(0)  # every candidate starts from the same initialization
    candidate = MLP(width)
    traced.apply_multipliers(candidate, rules, {"width": width}, factors=derivation.factors,
                             branches=factor_branches(derivation))
    traced.init_(candidate, rules, {"width": width})
    groups = traced.param_groups(candidate, rules, {"width": width}, base_lr=base_lr, base_eps=1e-8,
                                 base_betas=(0.9, 0.99), base_weight_decay=base_weight_decay, reference=proxy,
                                 stock=True)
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
`timm`'s `VisionTransformer`, driven only through this API, the engine's optimal base lr ranged over 0.19 octaves
(Llama) and 0.74 (ViT) from width 64 to 512. It was called transferring along width and depth (2 to 8)
under a range rule since withdrawn; neither axis has been re-judged since.
With no clipping and no 1-D decay in any arm, the transferred
engine's paired test-loss excess over tuned SP at width 512 is +0.016 (1.3% of tuned SP's loss) on Llama, one-sided 95%
bound +0.034 to +0.038 (2.8-3.1%; worse in 3/3 seeds), and +0.089 (5.5%) on ViT (3/3 seeds, bound not recorded). The
curvature-derived margin Δ, and with it the difference in units of Δ and a non-inferiority verdict, is not computable
from the stored data: apply your own budget to the bound. 400 steps, far below TP5's minimum scale. These numbers are
unpublished measurements: the run data is not shipped. The run commands are in the module's docstring, the confounds
in `experiments/hf_transfer_preregistration.md` ("Known limits, stated now"). A per-role lr diagnostic
(`experiments/hf_pergroup.py`) puts ViT's gap in per-role base constants.

Transformers, ViTs, ResNets, U-Nets, and LoRA use this same interface when composed of supported primitives. Pass
`axes={"width": (32, 64), "depth": (1, 2)}` for multiple axes; repeated residual stacks are discovered structurally.
Frozen parameters use `requires_grad=False`; `pretrained=...` declares a frozen base trained previously.

### Architecture lint

`lint(model, optimizer)` (a `Graph` or a `Traced`; `scale=` the target's axis values, for the findings that depend on
it) ranks what the engine derives into findings, each with the affected parameters, the structural reason, the scaling
and the design change that removes it:

```python
from tensor_engine import lint

for finding in lint(traced, ADAM):
    print(finding)   # e.g. [dead] txt.weight: never reaches the loss (all of it): reshape 'getitem'@0 reads only ...
```

Sorted by `findings.KINDS`, most severe first. They cover (not in that order):
parameters, or slices of them along any dim (rows, heads, experts), whose every entry has an exactly
zero gradient by structure (a backward pass of per-primitive index-dependence rules, checked against autograd; a forward
read the backward stops, e.g. `padding_idx`, is named as such), and a traced module's parameters its forward never
reads, or the derivation does not step; stated desiderata that stability makes infeasible; reads that vanish along a ray
(degenerate inputs, diagnostic regime reads such as head collapse); per stream update, blocks whose summed writes vanish
from the trained stream; tensors that do not learn; parameters whose data exposure vanishes along a ray (routed experts
as N grows with k fixed: `starved` unless a `training=` schedule resolves their lr, eps and weight decay, then the
informational `exposure`, ranked last); sign-like reads before their finite-width coherence crossover at the target
(`scale=`, `finite_width`); coefficients read from a gradient that is only an upper bound (`one_sided`: no attained
backward path, e.g. behind a zero-init readout); gauge directions, rescalings of parameters the loss is exactly
invariant to (a weight read through a norm, W_q against W_k, a pre-norm stream's writers), which nothing restores
without weight decay or a fixed-radius manifold (from per-primitive rescaling rules checked on the executed ops);
undetermined coefficients; `redundant` (harmless to the loss in exact arithmetic; its rounding residue may be
stepped): entries whose every change the loss is invariant to (the same pass carries, per tensor entry, the primitives'
invariances: a key bias, or the key slice of a fused one). A trace also warns (`size_scalar`) of a forward number that
changes with a scaling axis (a norm eps, an activation slope) while the graph holds its base value (`Traced.unscaled`).

`lint(..., limit=trace)` reports the saturated Gaussian bases of an already-run Tensor Programs limit
(`rank_saturation`: its rows reading them are refused) with the `virtual` that clears them (none given for a run that
stopped early) and the rows it refused; the limit is never run by lint.

`lint(..., precision=Precision(weights=BF16, tensors=FP16, accumulator=BF16))` (formats from `tensor_engine.formats`)
adds the precision analyses' base-free findings: steps that stall against the weight, stored tensors drifting out of a
fixed scale or a shared loss scale (weights also in the format autocast reads them in), eps vanishing in the optimizer
state (`state=`, `eps=`), growing sums in a low-precision accumulator, stochastic-rounding noise growing against the
batch noise. They rank below every structural finding, and `Precision.gauge` must be the gauge the
user's code stores weights in. Crossing sizes need base values, which lint does not take.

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
  margin is `vanishing` against its trained scale (n^-1/2 at init, Θ(1) per step: the first steps re-rank).
  With the experts growing at k = 2 the experts'
  exposure falls as k/N (`starved`: the demo's `training=` leaves the duration exponent, so lr and weight decay, open); the router's too under
  normalised weights, not under the default raw softmax weights (checked on the real models; its routed write, ~k/N of
  an expert's, is `fading`). The router's init stays at its per-axis product, below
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
- **At a target** (HF Llama at `scale={"width": 1024}`; a timm ConvNeXt): every linear
  whose fan-in grows with width is `finite_width`: the base may lie before its sign read's coherence crossover.

### Geometry

Geometry is three independent choices (`geometry.py`):

- **Stream:** pre-norm, or nGPT's normalised stream. The graph carries it (`Graph.residual(normalized=...)`);
  `Geometry.stream` only labels a preset and the engine never reads it.
- **Weight manifold and optimizer:** for example HyperP's MuonH on hidden matrices and AdamH on the head (plain Adam
  on vectors and embeddings).
- **Gauge:** μP-style or unit scaling.

The presets are data: `mup`, `unit`, `block_unit_rms`, `hyperp`, `ngpt`, `synthesis`.
`EngineOptimizer` executes any of them:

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
weight-decay rule; free groups decay as `θ ← θ (1 − lr·wd)` (as `torch.optim.AdamW`; a chain declaring
`gradient_coupled_l2` adds `wd·θ` to the gradient instead), and a sphere group refuses a nonzero decay (its radius
replaces it).

### Lipschitz certificates

`lipschitz.certify(model, seq_len)` (or `lipschitz.certify_module(traced, module, scale, seq_len)`) bounds a model's
output and its Lipschitz constants in every input and every parameter, per position in RMS. Each primitive states
its own bound; the composition multiplies along paths and adds over branches (Lean-proved). Constants are functions
of the weights, each measured in the norm `DUAL` steps in: evaluate them at
`lipschitz.weight_norms(...)`, or at `lipschitz.projected_norms(...)`, which bounds every matrix kept on a `Sphere`,
`Stiefel` manifold or `SpectralBall` by its radius for the whole run (when its matrices are the norm's blocks), and a
`max_norm` table's lookup use by the column RMS its radius implies, for the columns a forward pass reads. An
op without a finite bound (top-k routing) is reported unbounded with its reason. A norm's global constant is
1/sqrt(eps); stating a floor on its input RMS (`lipschitz.measured_floors` reads one off a batch) replaces it.
`lipschitz_growth.exponents(certificate, lipschitz_growth.weight_scales(certificate, derivation))` derives how every
constant grows along each scaling axis or joint ray (depth through the blocks' recurrence) and what it assumes. Its
default is the worst case; with `typical=True` it states attention's head-spread premise (measured at one shape by
`lipschitz.measured_spreads`, not derived from the rules; training can concentrate a head), which makes a
transformer's constants width-independent where the worst case grows with the head count.

### Minimum width

`min_width.min_widths(model, factor, delta, inputs=None)` (or `min_widths_module(traced, scale, factor, delta, rules)`)
returns, per parameter and coefficient, the width from which the predicted init RMS of the parameter's op output holds
within `factor` with probability at least `1 - delta`, or `Undetermined` with the reason. Each primitive reads its op as a
Tensor Programs instruction; the least width over the proved certificates whose hypotheses the program meets is
reported (`MinWidth.claim`): a plain chain by `mlp_init_rate` (any Lipschitz nonlinearity), `mlp_init_rate_homogeneous`
(relu: linear, not geometric, growth in depth) and `first_layer_rate` (first layer, any activation); the residual MLP by
`residual_init_window` (the executed embedding and the window included; its constants are
`used_once_init_rate`'s). Any other shape, a tied matrix, and every
training coefficient are `Undetermined`. `inputs` lists a dense input's mean square per position; `min_widths_module`
certifies the engine's Gaussian re-draw at the module's sample std. The widths are sufficient, not tight, and the
numerical steps are in `MinWidth.approximations`. Factor 2, delta 0.25:

| network (4 layers / blocks) | widths |
|---|---|
| relu chain, layers 0 to 3 | 15, 52, 89, 127 |
| tanh chain, layers 0 to 3 | 15, 78, 7.1e3, 1.5e4 |
| residual MLP, largest over matrices (relu / tanh) | 624 / 157 |

### Finite-width sign crossover

A sign or first-step Adam step's action has two terms whose energies are equal at the fan-in h (πP_eff/2 − 1 in the sign
limit, where the action's slope is 3/4), P_eff the effective position count it reads (token collisions, a declared
value, init kernels, a Gaussian law; for a lookup read at init, a cotangent-free bracket [1/T, E c_max / T]). Step one's
action follows the derived lr exponent within a tolerance from that tolerance's onset
(`finite_width.SignAction.onsets`). P_eff and h do not determine the width drift of the loss-optimal lr (an independent
two-group toy model on its plateau has a drifting optimum). Predictions cover lookup reads (the collision count, only
where the read's input is an odd position-wise map of one token lookup, at the id count and T it was computed for) and
reads given a caller-supplied input law; every other sign read (no law declared or derived for it, mixed inputs, a
parameter with several uses) and every axis along which P_eff is not fixed has an undetermined step-one crossover.
`finite_width.report(d, optimizer, positions, axis, ratios, damping=u)` gives each read's conditional step-one
prediction (side of h, lr drift, delivered step, onsets; intervals for a bracketed P_eff) or why it is undetermined (an
uncertified estimate of P_eff, such as one kernel draw or the Poissonized collision count, decides nothing and is shown
as advisory); `finite_width.declare` reads step one's crossovers at that P_eff. Neither changes a rule or predicts an
optimum. Passed as `param_groups`' `moving=` (opt-in; the default refuses), `finite_width.moving` executes, for a
coefficient envelope whose branches move apart, the branch a declared P_eff decides.

### Quickstart: a decoder language model

A small pre-norm decoder (token ids, blocks of QK-normed attention and an MLP) traced along width and depth,
derived under a cross-entropy objective and set up at a wider, deeper target. This block is standalone:

```python
import torch
import torch.nn.functional as F
from torch import nn
from tensor_engine import (ADAM, CROSS_ENTROPY, EngineOptimizer, derive_for, factor_branches, parameterize, trace,
                           validate)

class Block(nn.Module):
    def __init__(self, width, heads=2):
        super().__init__()
        self.heads = heads
        self.attn_norm, self.mlp_norm = nn.RMSNorm(width), nn.RMSNorm(width)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.up, self.down = nn.Linear(width, 4 * width, bias=False), nn.Linear(4 * width, width, bias=False)

    def forward(self, x):
        batch, seq, _ = x.shape
        z = self.attn_norm(x)
        q, k, v = (proj(z).view(batch, seq, self.heads, -1).transpose(1, 2) for proj in (self.q, self.k, self.v))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)       # QK-norm
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(x.shape))
        return x + self.down(F.gelu(self.up(self.mlp_norm(x))))

class Decoder(nn.Module):
    def __init__(self, width, depth, vocab=32):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm, self.head = nn.RMSNorm(width), nn.Linear(width, vocab, bias=False)

    def forward(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

tokens = torch.randint(0, 32, (8, 17))          # a training batch: 8 sequences, 16 next-token targets each
example = lambda model: (tokens[:, :-1],)       # trace with the training step's shape; "BT": batch, positions
traced = trace(Decoder, example, None, {"ids": "BT"}, axes={"width": (16, 32), "depth": (1, 2)},
               objective=CROSS_ENTROPY)
derivation = derive_for(traced.graph, ADAM)
rules = parameterize(derivation, ADAM)

def read(at):    # the model at build `at` (None: the trace's base build), read on the training batch
    return validate.UserModule(Decoder, example, traced, derivation, rules, scale=at, inputs_are_data=True)

base = read(None)

def held(at):    # the premised sites read as holding at init on the build at `at` (and at the base build)
    return frozenset().union(*(reading.held for reading in validate.premise_readings(read(at), base).values()))

scale, reference = {"width": 64, "depth": 4}, {"width": 32, "depth": 2}
confirmed = held(scale)
model = Decoder(**scale)
traced.apply_multipliers(model, rules, scale, factors=derivation.factors, branches=factor_branches(derivation),
                         confirmed=confirmed)
traced.init_(model, rules, scale, confirmed=confirmed)
optimizer = EngineOptimizer(traced.param_groups(model, rules, scale, base_lr=3e-3, base_eps=1e-8,
                                                base_betas=(0.9, 0.99), optimizer=ADAM, reference=reference,
                                                confirmed=confirmed, reference_confirmed=held(reference)))
optimizer.zero_grad()
F.cross_entropy(model(tokens[:, :-1]).flatten(0, 1), tokens[:, 1:].flatten()).backward()
optimizer.step()
```

Some coefficients hold only on one side of a norm's eps crossover, and where that crossover lies can rest on a
premise about the model's activations. Here the QK-norms' crossover rests on the pre-norm's rows staying above its
eps (`validate.premised_locations(derivation)` lists such sites). Setup refuses those coefficients until
`confirmed=` (the target) and `reference_confirmed=` (the build the base constants were tuned at) name their sites.
Naming a site there is your claim that you read its premise on that build; `held` above reads it there and, for a
premise placed by a base value, also at the base build (`validate.premise_readings`). `inputs_are_data=True` declares
the example (here the training batch itself) your data; without it only data-independent readings count. Rules that read the run length (a `training=`
schedule) also need the reference run's steps, `base_steps=`.

## Width-transfer demos (pending)

Zero-shot lr transfer along width, per architecture: each architecture tunes its base lr at its own d = 256 proxy and
reuses it up to d = 2048 on its own engine rules, Engine against SP and μP seed-1 tuned per width. Dense Llama
first; DeepSeek-V4.1-Flash and Kimi K3 (reduced) after their readiness gates. The predictions are the engine's, frozen
before any run. Protocol: `experiments/demos/PROTOCOL.md`; CPU dry run: `tests/test_demos_dryrun.py`; GPU bundle:
`experiments/demos/vast/`. No results yet.

## What it covers

| | |
|---|---|
| **Axes** | Width (several independent widths allowed), depth (per residual stack), sequence length, batch size, token budget (two-moment scaling from stated mean-gradient/noise dominance; the batch power is derived, the lr's token power is an asserted exponent γ_D, `TrainingScale.noise_dominated(duration_exponent=...)`, undetermined without it), heads / groups, experts, any declared quantity. Rules that aren't a single power law come out as min/max envelopes over coupled axes, e.g. Adam's lr ~ min(n^-½, √P_eff / n) (step one's action, not the loss-optimal lr: "Finite-width sign crossover"). |
| **Primitives** (`tensor_engine/primitives/`, one class each) | linear / conv, bias, activations, norms (incl. QK-norm), RoPE, gated units, softmax (over attention keys or a feature dim such as a router's experts), learned score biases, attention (including SDPA grouped-query key/value broadcasting), residual and normalised streams, gains, lerp, concat / reshape, dropout, and the frontier primitives below. |
| **Optimizers** (`calculus.py`) | Each optimizer is a chain of gradient transforms: SGD, Adam, Lion, Adafactor (factored second moment, update clipping), Adam-mini (block second moments from the parameter's structure), Muon, NorMuon, AdaMuon, Shampoo, SOAP, AdEMAMix, MARS (approximate form), LAMB and LARS (weight-relative steps), plus blocking and grafting, update-RMS matching and QK-Clip. Momentum filters are taps plus geometric tails (`linear_filter.py`). `DUAL` (`dual.py`) takes steepest-descent steps in each parameter's norm read off the graph (spectral, unit-RMS columns, rows, sign): Muon for any architecture, the steepest-descent form of Modula's normalised updates (Scalable Optimization in the Modular Norm, arXiv:2405.14813) without per-layer choices. A tied or packed parameter takes its governing use's step rescaled into every use's ball (`max_norm`). `Sphere(...)` puts any of them on a hypersphere (`step="tangent"`: steepest descent on its tangent space, with a certified gap, for a transform whose direction is a norm ball's LMO; for a tied parameter within max(1, C) / (1 - gap) of it); `Stiefel` and `SpectralBall` hold a matrix's singular values equal to, or under, its init's. ε and momentum rules follow from the transform; weight decay follows from an equilibrium-radius claim (none on a sphere, where the radius replaces it). Batch/duration rules read each transform's declared memory class. |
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

The DeepSeek-V4, DeepSeek-V4.1-Flash and Kimi K3 replicas trace and derive with no architecture-specific code; they are
not yet ready for transfer ("What is ready"). Each mechanism is a general primitive or transform with its own claim
area:

| Mechanism | Primitives / transforms |
|---|---|
| MoE, grouped projections (Routing) | `route` (top-k routing), `grouped` (stacked independent matrices, per-member Muon / sphere) |
| mHC, manifold-constrained hyper-connections (StreamMix) | `mix`, `sinkhorn`, `hyper_residual` |
| Linear attention: KDA, DeltaNet, GLA (Recurrence) | `delta_rule`, `shortconv` |
| Compressed / sparse attention, sinks (Compression) | `pool`, `keymask`, `sink_softmax`, `stop_gradient` |
| Block attention residuals, cross-layer reuse (DepthMix) | `depth_stack`, `depth_push`, `depth_read` |
| Post-norm blocks: `x = N(x + f(x))` | `stream_map` (the stream continued at a per-block normaliser of it) |
| Muon variants (UpdateNorms) | `UnitRMS` (update-RMS matching), balanced update norms, QK-Clip score clipping |

Experts are a scaling axis. Each expert's data exposure k/N enters through the route's sparse gradient, so its
Adam ε scales as (k/N)^½ with no MoE rule of its own. The replicas (`experiments/models/`) derive under Adam, Muon,
DUAL, HyperP and the published optimizer assignments, with only the routers' known degenerate reads under orthogonalised
updates (a router's nondegeneracy is not coordinatewise).

The derived rules disagree with the published recipes in several places, recorded and not tuned. One example:
update-RMS-matched Muon with a single lr does not transfer across width on its own.

## Status

**Reproduced from first principles:**
- μP (SGD and Adam) and u-μP (but for its embedding lr, a recorded disagreement);
- Muon, and Qiu et al. 2025's width, depth and blocking tables;
- CompleteP (α = 1 derived; its unembedding gauge, decay and score factor are recorded disagreements) and Complete(d)P;
- HyperP and nGPT's α ~ 1/L.

**Disagreements with papers** are recorded and explained, never tuned away (`tests/references.py`). One example:
Complete(d)P gives the final norm gain a width-independent Adam ε, but its gradient is Θ(1/n), so ε should scale as 1/n.
CompleteP's reference code agrees.

**Geometry results** (3 seeds, test loss, baselines tuned per condition): tuned HyperP beats tuned SP / μP AdamW by
~0.2–0.3 on ViT and ResNet; LoRA is the exception (tuned SP 1.498 vs HyperP 1.593 at width 256).

**Formal verification** ([`formal/`](formal), Lean 4 + Mathlib). It verifies parts the coefficients are computed
from, not the coefficients themselves ("What is ready").
- **Single source:** every claim the rules compute from lives once in `tensor_engine/claims/` and is
  generated into Lean. A test fails if a rule stops computing from its claim, or if any proof uses `sorry`.
- **The rule model:** 47 of the 47 primitives write their rules once in a small rule language
  (`tensor_engine/rulelang`), run in Python and generated into the Lean model, checked differentially against the
  Python on every rule call of the test derivations. The solver's LP and its symbolic affine minimum are Python-only.
- **Infinite-width limits:** Tensor Programs master-theorem instances for MLPs, batches, SGD / Adam / Muon, relu, RMS
  norm, residual streams and an attention head. They are proved as separate theorems, not for each derivation.
- **Trained networks:** the derived exponents are proved to bound a trained 2-layer relu MLP under Adam or
  Muon, with no gradient-independence assumption.

Every claim's proof uses only Lean's three standard axioms: no `sorry`, no `native_decide` (`tests/test_claims.py`).
Building the proofs: `CONTRIBUTING.md`.

## Layout

| Path | Contents |
|---|---|
| `tensor_engine/` | The engine. Main modules: `graph` (the IR), `primitives/` (per-op rules), `calculus` (optimizer transforms), `solve` (constraints → exponents), `parameterization` (gauge rendering), `sde` (batch / duration), `frontend` (torch.fx tracing), `codegen` (the rules as a standalone file), `torch_model` / `torch_optim` (execution), `claims/` (the formal claims). |
| `tensor_engine/` (analysis) | `roles` (residual streams and per-row sphere sides, read from graph structure), `provenance` (Tensor Programs bookkeeping: where each vector came from), `onset` (which tensors and updates are zero at which step), `capture` (Muon's input-capture obligations), `nondegeneracy` (when each rate switches on, and the LP rows that witness it), `uniqueness` (whether the derivation follows from the constraints or from the priority order), `param_geometry` (each parameter's operator geometry), `assumptions`, `constants`, `validate` (conformance checks), `lipschitz` (Lipschitz certificates of a model's maps), `lipschitz_growth` (how a certificate's constants grow along each axis). |
| `tensor_engine/tp/` | The Tensor Programs infinite-width limit of engine graphs: a validation of the engine, never an input to it. |
| `tensor_engine/` (optimizer execution) | `torch_optim` (`EngineOptimizer`, running each calculus transform's `execute`), `newton_schulz` (Muon's orthogonalisation), `unit_ball` (a norm's ball: value, LMO, projection, dual norm), `max_norm` (DUAL's step in a max of uses' norms), `tangent` (steepest descent on a manifold's tangent space), `update_norms` and `score_clip` (frontier optimizers' update normalisation and QK-Clip), `gradient_spectrum` (SOAP's spread). |
| `tests/` | Unit, conformance and differential tests. Every primitive and transform gets a numerical conformance test that measures its scales in torch at several sizes. `tests/golden/` pins the engine's behaviour (see `tools/behaviour_dump.py`). A check, as `tests/test_plants.py` finds it in the source of `tensor_engine/` and `experiments/` (a def or lambda named check / checked / verify…, a def returning a verdict type or judging `Check`s, a bool in the validation layer, a raising renderer; a plain bool elsewhere counts as a predicate and is not found), registers in `tests/plants/` a planted fault and a clean case, both judged through the check's own call, or a named exclusion with its reason; a check the verified core decides (its verdict a reply of an op the core proves sound, `core.proved`) needs none. |
| `tools/` | Scripts: the behaviour dump, the release package check (`package_check.py`), the Lean certificate generator (`coefficient_certificates.py`), and the formalization map generator (`formalization_map.py`: which Lean verifies which engine computation; the map itself is a maintainer document). |
| `experiments/` | Validation experiments sized for one consumer GPU: coordinate checks, LR-transfer sweeps. Each module's docstring says what it tests. |
| `formal/` | Lean proofs (generated claims, proofs, executable ops, the rule model). |

## Contributing

`CONTRIBUTING.md`: design rules, running the tests, building the Lean proofs and the release steps.
