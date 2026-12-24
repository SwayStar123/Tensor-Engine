# AutoP against the engine: what to take

AutoP (Qiu et al., NeurIPS 2026) traces a whole JAX training program at sizes n and 2n and solves one principle,
"maximal balance", for an exponent per init and hyperparameter leaf by a float trust-region walk; source and its
errors: `docs/papers/autop.md`. Anchors `A:` are `references/papers/autop/` at 20c99344; engine anchors are master;
branch anchors are `<branch>:<path>:N`.

## Candidates

**(a) One requirement at every nonlinear instruction.** A: every term of a nonlinear instruction's input at its own
scale; where infeasible, terms of the network at init give way first (`A:docs/FORMULATION.md:17-24`); muP, CompleteP's
1/L, Adam's eps, weight decay ~ 1/T and the SDE batch rules are each that comparison at one site
(`A:docs/FORMULATION.md:190-235`). Engine: "scale <= 1" rows plus a lexicographic maximum (`solve.py:3299`), the
desiderata `non_lazy` / `nondegenerate` (`assumptions.py:2868-2874`, `solve.py:1752`), and separate mechanisms for eps
(`solve.py:4214` `size_eps`, `solve.py:4322` `eps_sized_for`, premise `sde.py:240-270`), weight decay
(`decay_reading.py:1-6`), depth (stated coherence, `assumptions.py:1178`, `1195-1202`) and batch / duration
(`sde.py:943`). **ADAPT.** Eps against the quantity it is added to is a two-sided row at that op, so it can be an LP
row instead of a post-pass, which removes `eps_sized_for`'s crossover sharing bug (`docs/todo.md:139-140`). Reject the
fixed order as a tie-break: AutoP's own coupled-L2-under-Adam case picks the init-gives-way answer and training prefers
the other one (`A:docs/MATH.md:1514-1523`), and one noise strength over two sites trained 30% worse
(`A:docs/GUIDE.md:241-245`). The engine's all-or-nothing desiderata that report conflicts (`assumptions.py:2868-2873`)
are the safer default. Its coherence over depth and steps is assumed, not derived (`A:docs/FORMULATION.md:342-344`),
where the engine states it (`TRAINED_DEPTH_COHERENCE`).

**(b) The optimizer step read by the model's calculus.** A: optimizers are read from their code (`A:README.md:37`):
Adam's eps compared with sqrt(v) at the division, a clip threshold with the gradient's norm, safeguards in their limit
(`A:docs/FORMULATION.md:76-79`, `382-400`); 12 Optax optimizers transfer under it (`A:docs/RESULTS.md:165`). Engine:
per-optimizer descriptors (`calculus.py:1379` `Elementwise`, `2301` `Orthogonal`, `2583` `Kronecker`, `3079`
`Grafted`), and torch.optim read class by class:
`cl-optim-coverage-3:tensor_engine/stock_reading.py:91-92` maps six classes and refuses subclasses (`:1-5`), RMSprop
with momentum because "no wrapper executes a filter after a normaliser" (`:73-77`), Adagrad, Adamax and torch's Muon
(`:93-120`). **ADAPT.** Lower the step (`torch.optim._functional`, `foreach=False`) to the same term constructors as
the model (`origin/claude/compositional-rules:docs/research/compositional_rules.md:9-25`, ATen lowering
`origin/cl-train-i3i4:docs/research/aten_lowering.md:14-34`): the degree reader gives the normalised step's degree 0
(`compositional_rules.md:47-51`), the transition reader gives each moment's memory min(T, H) (`:58-62`), and the
structure of a step decides composition order, which retires `READERS` and the composition refusals. Keep the
transform claims (step bounds, `adam_step_bound`) as what certifies the scale: structure gives the form, not the bound.

**(c) Decay clocks from carry structure.** A: a carry's factor near 1 compounds into exp(-rT), and rT = Theta(1) in
every loop (`A:docs/FORMULATION.md:53-59`, `332-339`), so every 1 - beta, average rate and weight decay ~ 1/T. Its own
sweeps disagree: best lr ~ T^-0.24 and T^-0.5, average rate ~ T^-0.8 and T^-0.6 against its T^-1
(`A:docs/GUIDE.md:207-216`, `A:docs/MATH.md:1756-1765`). Engine: `MemoryClass` slow / hybrid / fixed is declared
(`calculus.py:375-379`, "stays declared" `:383`, default clocks `:423-426`, read in `sde.py:962-963`), and the duration
power is left open, gamma_D in [-1, 0] (`sde.py:223-233`, `272-281`). **REJECT** the universal clock: AutoP's T^-1 is
the transport-limited end of the engine's interval, and its measurements land inside it, which is the engine's case
for declared classes: a blind derivation finds 1/T is the fixed-horizon criterion and 1 − β's power along D depends on
the memory class (findings 2026-12-24). Take only the structural half through (b): whether a state is a carry, and its rate leaf, come
from the transition reader; how H scales with T stays the user's declared schedule.

**(d) Terms keyed by origins.** A: a term is known by its factors' origins whatever path computed it, so a softmax's
max and exp, or a norm's square and division, count one term (`A:docs/FORMULATION.md:39-47`, `114-117`). It does not
make AutoP spelling-invariant: `where(z>0, z*z, 0)` against `relu(z)**2`, `c/|c|` against `c*rsqrt(mean c^2)`, and
autodiff's tanh derivative still read apart (`A:docs/MATH.md:1401-1403`, `1429-1434`, `1576-1581`). Engine: a
desideratum member is keyed by its slot, (tensor, op, input index) (`assumptions.py:2876`); the ATen lowering splits
one op into several and its probes test respellings (`aten_lowering.md:46-56`), so the member set moves with the
spelling. **ADAPT.** Key non-lazy and nondegenerate members by origin sets from `provenance` (init sources) plus
learned-change origins, so lowering cannot add or drop requirements; rule equality still goes through the canonical
form and the core's `equivalent` (`compositional_rules.md:64-70`).

**(e) Exact rescaling symmetries fixing the gauge.** A: the null space of the homogeneity equations over every value
(products add exponents, sums share one, transcendental inputs and nonzero literals dimensionless), projected on the
hyperparameter exponents (init, lr, eps, multipliers), gives the exact symmetries (`A:autop/symmetry.py:1-21`); the
gauge fixes them by first-use outputs at order one (`A:docs/FORMULATION.md:356-375`). Its null space is a float SVD
with a tolerance (`A:autop/symmetry.py:218-223`). Engine: `rescaling.gauges` already solves the same kind of system
exactly over the rationals, but over parameter value scales only (`rescaling.py:1-20`), for linting; the solver's
lex order picks among hyperparameter trades (`assumptions.py:2869-2873`, `solve.py:2652-2665`). **ADOPT**, exact:
add init, lr (through the transform's gradient degree) and eps coordinates to `rescaling`'s sweep and quotient the
directions before the lex solve. A rational null vector checks row by row against the primitives' homogeneity, so
it can be certified, which is what the open W_q/W_k exchange midpoint needs (`docs/todo.md:198-200`), and it detects
the abc trades the lex order now picks (`docs/todo.md:1619-1621`).

**(f) Axis exponents from shapes at two sizes.** A: an axis, loop length or literal changing by 2^e grows as n^e
(`A:docs/FORMULATION.md:266-267`); a random table drawn at trace time reads one draw's fluctuation as growth
(`:469-472`). Engine: the same reading at two widths, plus a third build that checks it (`frontend.py:1-6`), and depth by
building at depths 1 and 2 (`frontend.py:16-19`). **REJECT**: nothing to take; the engine's third build is
stricter. Batch and duration stay in `sde`, not in the trace (see (c)).

**(g) Diagnostics naming the term and the source line.** A: each violation gives its label, deficit, the term that
leads where it falls short, and the program's file:line (`A:docs/GUIDE.md:316-370`). Engine: `Violation` names a tensor
and quantity (`solve.py:335-344`), an infeasible LP a minimal conflict of rows (`solve.py:157-163`, `3707-3713`),
refusals the module path (`frontend.py:477-485`); fx stack traces are recorded only on request
(`frontend.py:3276-3279`) and never reach an op. **ADOPT.** Carry the innermost user frame of `stack_trace` onto each
op and print it in violations, conflicts and refusals; name the leading competitor of a non-lazy row.

## Where the engine is ahead, and where it is not

- Top-k MoE: AutoP refuses `top_k` with fixed k over a growing axis (`A:docs/GUIDE.md:271-274`); the engine's `route`
  derives it (`primitives/route.py:1-8`, `topk_dispatch.py:1-8`).
- Sliding windows: refused as a band (`A:docs/MATH.md:1375-1377`); the engine's `keymask` window mode
  (`primitives/keymask.py:5-7`).
- Post-norm over depth: refused (`A:docs/MATH.md:1360-1363`); the engine derives it as `stream_map`
  (`primitives/stream_map.py:1-10`, `tests/golden/derivation/post_norm.txt:98`), resting on stated trained depth
  coherence.
- Kronecker: AutoP refuses a Kronecker-factored layer (`A:docs/FORMULATION.md:464-465`). The engine has no such layer
  either; its `Kronecker` (`calculus.py:2583`) is Shampoo, which AutoP also reads. Not an advantage.
- Constants: AutoP outputs exponents only (`A:README.md:94`); the engine has the unit-scaling gauge
  (`parameterization.py:48`) with constants from quadrature (`constants.py:133`).
- Manifolds: for Hyperball "no exponents satisfy maximal balance exactly" (`A:docs/RESULTS.md:184-186`); the engine
  executes `Sphere` steps (`calculus.py:4038`, `torch_optim.py:136`), the radius replacing weight decay.
- Silent approximations: Newton-Schulz's outer-map products read as zero (`A:docs/MATH.md:1660-1665`), where the
  engine reads the executed quintic's singular-value map (`newton_schulz.py:1-9`); Adamax's heavy-tailed maximum read
  at Gaussian scale (`A:docs/FORMULATION.md:472-474`), which the engine refuses with the log factor named
  (`cl-optim-coverage-3:tensor_engine/stock_reading.py:98-102`). Sparse codes read as dense
  (`A:docs/GUIDE.md:286-294`): the engine does not handle them either; `DENSE_GRADIENT_SUPPORT`
  (`assumptions.py:1416-1422`) checks structural zeros at init only, so a code sparse after training is unseen.
- Certainty: AutoP's answer is the best end of at most 32 float walks with no certificate (`A:autop/search.py:1-7`,
  `:28-29`), and can stop short (optax.yogi, `A:docs/GUIDE.md:306-308`). The engine solves exact-rational LPs
  (`lp.py:1`) with certificates checked by the verified core (`certificate.py:1-8`), though only 15 of 355
  coefficients certify strictly today (`docs/todo.md:244`).
- Where AutoP is ahead: breadth of reading (any JAX program, 35 HF families, contexts, loops, SAM, LoRA, noise), and
  one principle that makes eps and decay readings fall out of the step's own code.

## Top adopt items

1. **(e) Hyperparameter-exponent symmetries, exact.** Extends `rescaling.py:1-20` with init / lr / eps coordinates.
   Closes the uncertified W_q/W_k exchange midpoint (`docs/todo.md:198-200`, 45/55 strict) and the abc trades the
   lex order picks silently (`docs/todo.md:1619-1621`, `assumptions.py:2869-2873`).
2. **(g) Source-line diagnostics.** Op names carry module paths only (`frontend.py:477-485`); stack traces stop at fx
   (`frontend.py:3276-3279`). Cheap, and pairs with the unattributed failed requirements item
   (`docs/todo.md:1818-1820`).
3. **(b) The step lowered to terms (ADAPT).** Retires the class registry and its composition refusals
   (`cl-optim-coverage-3:tensor_engine/stock_reading.py:1-5`, `:73-77`, `:91-92`) through readers already planned
   (`compositional_rules.md:47-62`), and puts eps as a row at its division ((a), `docs/todo.md:139-140`).
