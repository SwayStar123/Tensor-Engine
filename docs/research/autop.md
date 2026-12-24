# AutoP against the engine: what to take

AutoP (Qiu et al., NeurIPS 2026) traces a whole JAX training program at sizes n and 2n and solves one principle,
"maximal balance", for an exponent per init and hyperparameter leaf by a float trust-region walk; source and its
errors: `docs/papers/autop.md`. Anchors `A:` are `references/papers/autop/` at 20c99344; engine anchors are master;
branch anchors are `origin/<branch>:<path>:N`.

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
the other one (`A:docs/MATH.md:1514-1523`), and meeting every requirement can still train worse
(`A:docs/GUIDE.md:241-245`). The engine's all-or-nothing desiderata that report conflicts (`assumptions.py:2868-2873`)
are the safer default. Its coherence over depth and steps is assumed, not derived (`A:docs/FORMULATION.md:342-344`),
where the engine states it (`TRAINED_DEPTH_COHERENCE`).

**(b) The optimizer step read by the model's calculus.** A: optimizers are read from their code (`A:README.md:37`):
Adam's eps compared with sqrt(v) at the division, a clip threshold with the gradient's norm, safeguards in their limit
(`A:docs/FORMULATION.md:76-79`, `382-400`); 12 Optax optimizers transfer under it (`A:docs/RESULTS.md:165`). Engine:
per-optimizer descriptors (`calculus.py:1379` `Elementwise`, `2301` `Orthogonal`, `2583` `Kronecker`, `3079`
`Grafted`), and torch.optim read class by class on unmerged
`origin/cl-optim-coverage-3:tensor_engine/stock_reading.py:91-92`: six classes, subclasses refused (`:1-5`), RMSprop
with momentum because "no wrapper executes a filter after a normaliser" (`:73-77`), Adagrad, Adamax, torch's Muon
(`:93-120`). **ADAPT.** Lower the step (`torch.optim._functional`, `foreach=False`) to the model's term constructors
(`origin/claude/compositional-rules:docs/research/compositional_rules.md:9-25`, ATen lowering
`origin/cl-train-i3i4:docs/research/aten_lowering.md:14-34`): the degree reader gives the normalised step degree 0
(`compositional_rules.md:47-51`), the transition reader each moment's memory min(T, H) (`:58-62`), structure the
composition order. That retires `READERS` and the subclass and filter-after-normaliser refusals, not the substantive
ones (Adamax's log factor, Adagrad's t^-1/2, RMSprop momentum's duration reading, torch Muon's bfloat16): those need
claims. Structure gives the form; step bounds (`adam_step_bound`) the scale.

**(c) Decay clocks from carry structure.** A: a carry's factor near 1 compounds into exp(-rT), and rT = Theta(1) in
every loop (`A:docs/FORMULATION.md:53-59`, `332-339`), so every 1 - beta, average rate and weight decay ~ 1/T. Its own
sweeps disagree: best lr ~ T^-0.24 and T^-0.5, average rate ~ T^-0.8 and T^-0.6 against its T^-1
(`A:docs/GUIDE.md:207-216`, `A:docs/MATH.md:1756-1765`). Engine: `MemoryClass` slow / hybrid / fixed is declared
(`calculus.py:375-379`, "stays declared" `:383`, default clocks `:423-426`, read in `sde.py:962-963`), and the duration
power is left open, gamma_D in [-1, 0] (`sde.py:223-233`, `272-281`). **REJECT** the universal clock: AutoP's T^-1 is
the transport-limited end of the engine's interval and its measurements land inside it; 1/T is the fixed-horizon
criterion and 1 − β's power along D depends on the memory class (findings 2026-12-24). Take the structural half
through (b): whether a state is a carry, and its rate leaf, come from the transition reader; how H scales with T stays
the user's declared schedule.

**(d) Terms keyed by origins.** A: a term is known by its factors' origins whatever path computed it, so a softmax's
max and exp, or a norm's square and division, count one term (`A:docs/FORMULATION.md:39-47`, `114-117`), and
activation normalisations read alike in every spelling (`A:docs/MATH.md:1581`). Spellings still read apart: a
normalisation of parameters alone (`c/|c|` against `c*rsqrt(mean c^2)`, `:1576-1581`), `where(z>0, z*z, 0)` against
`relu(z)**2` over two growing axes (`:1429-1434`), autodiff's tanh derivative (`:1401-1403`). Engine: a desideratum
member is keyed by its slot, (tensor, op, input index) (`assumptions.py:2876`); the ATen lowering splits one op into
several and probes respellings (`aten_lowering.md:46-56`), so the member set moves with the spelling. **ADAPT.** Key
non-lazy and nondegenerate members by origin sets from `provenance` (init sources) plus learned-change origins, so
lowering cannot add or drop requirements; rule equality still goes through the canonical form and the core's
`equivalent` (`compositional_rules.md:64-70`).

**(e) Exact rescaling symmetries fixing the gauge.** A: the null space of the homogeneity equations over every value
of the traced step, projected on init, lr, eps and multiplier exponents (`A:autop/symmetry.py:1-21`), by float SVD
with a tolerance (`:218-223`); the gauge fixes it by first-use outputs at order one (`A:docs/FORMULATION.md:356-375`).
Engine: already exact and rational. `rescaling` solves it over parameter scales, multipliers as coordinates for
placements (`rescaling.py:1-20`); `_order_choices` fixes orders differing by an exact rescaling (`_is_exchange`,
`solve.py:2882-2885`) at their midpoint, else states `ORDER_SELECTION` (`solve.py:2789-2796`); `exchange.py:1-6`
certifies a midpoint, moving lr and eps by each transform's homogeneity (`rescaling.py:317-331`), the moves AutoP's
lr / eps coordinates find numerically. **REJECT** as a mechanism: the W_q/W_k midpoint is uncertified because its
orders' scales "do not move as one rescaling" (`exchange.py:77`, `docs/todo.md:198-200`), so no null space relates
them. One delta: `_rescaled` moves only sigma and mu (`solve.py:2888-2899`), so a multiplier traded against its
weight's init / lr is no exchange (`docs/todo.md:1619-1621`); give `_is_exchange` `rescaling`'s multiplier coordinates.

**(f) Axis exponents from shapes at two sizes.** A: an axis, loop length or literal changing by 2^e grows as n^e
(`A:docs/FORMULATION.md:266-267`); a random table drawn at trace time reads one draw's fluctuation as growth
(`:469-472`). Engine: the same reading at two widths, plus a third build that checks it (`frontend.py:1-6`), and
depth by building at depths 1 and 2 (`frontend.py:16-19`). **REJECT**: the third build is stricter. Batch and duration
stay in `sde` ((c)).

**(g) Diagnostics naming the term and the source line.** A: each violation gives its label, deficit, the term that
leads where it falls short, and the program's file:line (`A:docs/GUIDE.md:316-370`). Engine: `Violation` names a tensor
and quantity (`solve.py:335-344`), an infeasible LP a minimal conflict of rows (`solve.py:157-163`, `3707-3713`),
refusals the module path (`frontend.py:477-485`). `observed._traced_site` already reads a node's innermost user frame
(`observed.py:55-60`; Dynamo traces always record it, fx on request, `frontend.py:3274-3279`), but violations and
conflicts carry none. **ADOPT.** Reuse it to put that frame on each op and print it in violations, conflicts and
refusals; name the leading competitor of a non-lazy row.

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
  at Gaussian scale (`A:docs/FORMULATION.md:472-474`), which the engine refuses with the log factor named,
  on unmerged `origin/cl-optim-coverage-3:tensor_engine/stock_reading.py:98-102`. Sparse codes read as dense
  (`A:docs/GUIDE.md:286-294`): the engine does not handle them either; `DENSE_GRADIENT_SUPPORT`
  (`assumptions.py:1416-1422`) checks structural zeros at init only, so a code sparse after training is unseen.
- Certainty: AutoP's answer is the best end of at most 32 float walks with no certificate (`A:autop/search.py:1-7`,
  `:28-29`), and can stop short (optax.yogi, `A:docs/GUIDE.md:306-308`). The engine solves exact-rational LPs
  (`lp.py:1`) with certificates checked by the verified core (`certificate.py:1-8`), though only 15 of 355
  coefficients certify strictly today (`docs/todo.md:244`).
- Where AutoP is ahead: breadth of reading (any JAX program, 35 HF families, contexts, loops, SAM, LoRA, noise), and
  one principle that makes eps and decay readings fall out of the step's own code.

## Top adopt items

1. **(g) Source-line diagnostics.** The helper exists (`observed.py:55-60`); violations and conflicts lack a site
   (`solve.py:335-344`), and it pairs with the unattributed failed requirements item (`docs/todo.md:1818-1820`).
2. **(a) Eps as a row at its op (ADAPT).** Removes the post-pass whose crossover sharing is an open bug
   (`solve.py:4322`, `docs/todo.md:139-140`).
3. **(b) The step lowered to terms (ADAPT).** Retires the class registry and its subclass and composition refusals
   (`origin/cl-optim-coverage-3:tensor_engine/stock_reading.py:1-5`, `:73-77`, `:91-92`) through readers already
   planned (`compositional_rules.md:47-62`); the substantive refusals stay.
