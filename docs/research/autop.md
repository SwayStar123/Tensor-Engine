# AutoP against the engine: what to take

AutoP (Qiu et al., NeurIPS 2026) traces a JAX training program at sizes n and 2n and picks exponents by a float
trust-region walk; source and its errors: `docs/papers/autop.md`. `A:` anchors are `references/papers/autop/` at
20c99344, engine anchors master, `aten_lowering.md` and `stock_reading.py` on `cl-train-i3i4` (76d117bfe7) and
`cl-optim-coverage-3`, `compositional_rules.md` on `claude/compositional-rules`.

## Candidates

**(a) One requirement at every nonlinear instruction, with an order of what gives way.** A: every term of a nonlinear
instruction's input at the instruction's own scale; where infeasible, the network at init gives way first, then the
fewest and least shortfalls (`A:docs/FORMULATION.md:17-24`); muP, CompleteP's 1/L, Adam's eps, the SDE batch rules
and wd ~ 1/T are that comparison at one site each (`:190-215`). The order is a weighted deficit sum (`REQ` 100, `SOFT`
1, `GAUGE` 1e-3) walked locally from at most 32 starts in a box of 4 (`A:autop/search.py:3-7`, `22-29`). Engine: the
comparison exists as an op's `Read` of an input against its own O(1) scale (`desiderata.py:24-25`, declared
through `rules._regime`, `rules.py:522-527`), enforced as stability rows plus two all-or-nothing desiderata
(`assumptions.py:2868-2874`), beside separate mechanisms for eps, decay, depth and batch / duration.
**REJECT as the replacement; ADAPT eps.**
- Deleted if adopted (`wc -l`, function spans; upper bounds): `desiderata.py` 453; `solve._decide_desiderata`
  (`solve.py:1752-1777`, 26); the eps post-pass (`eps_readings`..`_at_other_scale`,
  `_state_eps_damped`..`eps_sized_for`, `eps_mismatch`: 162 of 4168-4380); `decay_reading.py` 199; the depth-coherence
  statements (`assumptions.py:1178-1209`, 32); `Core/Lazy.lean` 170. About 870 Python lines. `sde.py` (1040) stays: its
  duration and memory-clock machinery is what (c) keeps. Not deleted: `primitives/` (18,911) and `defn/` (14,709) are
  the scale calculus, which AutoP also needs (`A:autop/calculus/` 6,107); only the 13 `Regime(` declarations there
  (`grep -c`) would become one generic rule
  ("anything but a layout op, a sum or a product", `A:docs/FORMULATION.md:27`).
- Lost: (1) certificates: the walk re-reads its pieces at each point (`A:autop/search.py:3-7`), so its best end has no
  LP dual; `certificate.py` (738) and the core's `Lp`, `Chain`, `Cert`, `Lazy` checkers would certify nothing, where
  the engine's lexicographic LP is exact (`solve.py:3753`) and each final solve is checked (`certificate.py:1-8`).
  (2) Refusals and undetermined values: the engine keeps the stability solution and reports unmet members
  (`assumptions.py:2869-2870`), leaves c undetermined past the decay box edge (`decay_reading.py:1-6`) and gamma_D
  in [-1, 0] (`sde.py:279`). AutoP refuses unsupported programs, gives ranges for non-unique exponents and reports a
  conflict as `meets=False` (Fromage, optax's schedule-free AdamW: no exponents, `A:docs/RESULTS.md:304-320`), but has
  no undetermined value: it prints the best point found (`A:docs/GUIDE.md:304-308`). (3) Stated premises: AutoP judges every term at a steady state
  and reads products with trained inputs as coherent (`A:docs/FORMULATION.md:60`, `342-350`), which the engine states
  per coefficient (`TRAINED_DEPTH_COHERENCE`, `assumptions.py:1195-1202`; the declared `MemoryClass`,
  `calculus.py:375-383`). (4) Constants: an order over exponents gives none (`A:README.md:94`).
- What it cannot do: the order is one tie-break for every architecture, with two warrants. Empirical: fuzz programs
  that fail without it (`A:docs/FORMULATION.md:118-125`). Theoretical: feature learning makes the output at init
  vanish (TP4's dichotomy), so a term carrying learning, a gradient or a hyperparameter outranks one made of initial
  values alone, and maximal update is that order (`:122-125`). The theoretical one does not reach the order: it says
  that one quantity, the initial network's contribution to the output, vanishes in a feature-learning limit, not that
  an init-only term at any nonlinear input may be the one to fall short, and it says nothing on counting or sizing
  shortfalls. Its failures bear this out. Under coupled L2 with Adam the order shrinks
  the hidden init to keep lambda dw at the gradient's scale, where training prefers the reverse: each layer's lambda at
  its gradient's scale, the learned change's decay vanishing (`A:docs/MATH.md:1514-1523`). Meeting every
  requirement is not enough either: one noise strength shared by two places (AutoP advises one per place) meets all of
  them and trains 30% worse (`A:docs/GUIDE.md:241-245`), and label smoothing meets all at alpha ~ K and reaches chance
  (`A:docs/MATH.md:1524-1527`). The engine's own order (upstream-first, `solve.py:38-46`) only selects inside the
  feasible set, splits exact exchanges at the midpoint and states any other selection (`ORDER_SELECTION`,
  `solve.py:2789-2796`); it never trades a requirement away.
- ADAPT: Adam's eps against sqrt(v) is a two-sided row at the division (AutoP's comparison). Hypothesis, unshown: a
  certified LP row there replaces much of the 162-line post-pass and its crossover sharing bug
  (`docs/todo.md:139-140`). The post-pass also handles falling steps, damped onsets, envelopes and re-sizing for another
  optimizer, which one row does not. Decay, batch / duration and depth keep their stated mechanisms.

**(b) The optimizer step read by the model's calculus.** A: optimizers read from their code, eps against sqrt(v), a clip
threshold against the gradient's norm, safeguards in their limit (`A:docs/FORMULATION.md:76-79`, `382-400`). Engine:
per-optimizer descriptors (`calculus.py:1379` `Elementwise`, `2301` `Orthogonal`, `2583` `Kronecker`, `3079` `Grafted`);
torch.optim read class by class (unmerged `stock_reading.py:91-92`; subclasses refused, `:1-5`; RMSprop momentum as "no
wrapper executes a filter after a normaliser", `:73-77`). **ADAPT.** Lower the step (`torch.optim._functional`,
`foreach=False`) to term constructors (`compositional_rules.md:9-25`, `aten_lowering.md:14-34`): the degree reader gives
the normalised step degree 0 (`compositional_rules.md:47-51`), the transition reader each moment's memory min(T, H)
(`:58-62`). That retires `READERS` and the subclass and composition refusals; the substantive ones (Adamax's log factor,
Adagrad's t^-1/2, torch Muon's bfloat16) need claims.

**(c) Decay clocks from carry structure.** A: a carry's factor near 1 compounds into exp(-rT) with rT = Theta(1), so
every 1 - beta, average rate and weight decay ~ 1/T (`A:docs/FORMULATION.md:53-59`); its sweeps give best lr ~ T^-0.24
and T^-0.5 and average rate ~ T^-0.8 and T^-0.6 (`A:docs/GUIDE.md:207-216`, `A:docs/MATH.md:1756-1765`). Engine:
declared `MemoryClass` (`calculus.py:375-383`, read in `sde.py:962-963`), duration power open in [-1, 0]
(`sde.py:279`). **REJECT** the universal clock: T^-1 is one end of the engine's interval and AutoP's measurements
land inside it. The carry and its rate leaf come through (b); how H scales with T stays the declared schedule.

**(d) Terms keyed by origins against respellings.** A: a term is known by its factors' origins whatever path computed
it, so a softmax's max and exp, or a norm's square and division, are one term (`A:docs/FORMULATION.md:39-47`,
`114-117`). Its docs list spellings that still read apart: `c/|c|` against `c*rsqrt(mean c^2)`
(`A:docs/MATH.md:1576-1581`), `where(z>0, z*z, 0)` against `relu(z)**2`, a confident wrong answer (`:1427-1434`),
autodiff's tanh derivative (`:1401-1403`). Engine: a nondegenerate member is keyed by slot, (tensor, op, input)
(`assumptions.py:2876-2883`), a non-lazy one by tensor (`:2886`), the core's coverage by (op kind, slot)
(`Core/Cert.lean:40-47`). The ATen plan lists respellings (`aten_lowering.md:48-56`); its probes (`where(x>0,x,0)` /
`relu`, `F.elu` / its exp form, `var` / mean of squares; not yet `clamp` / `hardtanh`) assert that two spellings give
equal coefficients with no issues (`cl-train-i3i4` `tests/test_aten_lowering.py:22`, `192-197`, `218-246`); stated
members are not compared. Spelling is absorbed upstream of the members instead: a one-leaf scalar region is one
pointwise op (`compositional_rules.md:31`, AutoP's "a value times a function of itself", `A:docs/FORMULATION.md:31-34`),
the degree and shift readers take norm and softmax spellings (`compositional_rules.md:47-56`), and a non-identical
spelling enters only through the core's `equivalent`, equal value and VJP (`:66-70`, `defn/correspondence.py:192`).
**REJECT** origin keying as the mechanism; **ADAPT** the probes.
- Deleted if adopted: the equality check of `defn/correspondence.py` (`agrees`; the module stays, since program.py,
  rules.py, regions.py and normalise.py use its `labelled`, `placed`, `reduction_axes`, `_local`) and the planned degree
  / shift readers; `defn/canonical.py` (197)
  and `Core/Canonical.lean` (120) stay (regions, rules, normalise and program read them). Lost: the proof that two
  spellings compute the same function. Origin keying makes a respelling count the same terms, not read the same scale,
  which is why AutoP's three cases above read apart.
- SUSPECTED gap: equal coefficients with a different stated member list (names differ; whether the set differs is
  unprobed). Smallest change: the probes' `_rules` also compares desideratum members with each tensor name replaced by
  its operand's canonical structural key (`defn/canonical.py:85-88`); rekey members that way only if a probe fails.

**(e) Exact rescaling symmetries fixing the gauge.** A: the null space of the step's homogeneity equations by float SVD
with a tolerance (`A:autop/symmetry.py:1-21`, `218-223`). Engine: exact and rational already (`rescaling.py:1-20`);
`_order_choices` takes orders differing by an exact rescaling (`_is_exchange`, `solve.py:2882-2885`) at their midpoint,
else states `ORDER_SELECTION` (`solve.py:2789-2796`); `exchange.py:1-6` certifies a midpoint. **REJECT** as a
mechanism: the W_q/W_k midpoint's orders "do not move as one rescaling" (`exchange.py:77`, `docs/todo.md:197-199`), so
no null space relates them. One delta: `_rescaled` moves only sigma and mu (`solve.py:2888-2899`), so a multiplier
traded against its weight's init / lr is no exchange (`docs/todo.md:1618-1620`); give `_is_exchange` `rescaling`'s
multiplier coordinates.

**(f) Axis exponents from shapes at two sizes.** A: an extent changing by 2^e grows as n^e
(`A:docs/FORMULATION.md:266-267`); a table drawn at trace time reads one draw's fluctuation as growth (`:469-472`).
Engine: the same at two widths plus a third build that checks it (`frontend.py:1-6`), depth at 1 and 2
(`frontend.py:16-19`). **REJECT**: the third build is stricter.

**(g) Diagnostics naming the term and the source line.** A: each violation gives its deficit, leading term and the
program's file:line (`A:docs/GUIDE.md:316-370`). Engine: `Violation` names a tensor and quantity (`solve.py:335-344`),
an infeasible LP a minimal conflict (`solve.py:157-163`), refusals the module path (`frontend.py:477-485`);
`observed._traced_site` already reads a node's innermost user frame (`observed.py:55-60`). **ADOPT**: put that frame on
each op and print it in violations, conflicts and refusals; name the leading competitor of a non-lazy row.

## Where the engine is ahead, and where it is not

- Refused by AutoP, derived by the engine: top-k with fixed k over a growing axis (`A:docs/GUIDE.md:271-274`;
  `primitives/route.py:1-8`), sliding windows (`A:docs/MATH.md:1375-1377`; `primitives/keymask.py:5-7`), post-norm
  over depth (`A:docs/MATH.md:1360-1363`; `primitives/stream_map.py:1-10`, on stated trained depth coherence).
- Constants: AutoP outputs exponents only (`A:README.md:94`); the unit-scaling gauge (`parameterization.py:48`) takes
  constants from quadrature (`constants.py:133`).
- Manifolds: for Hyperball "no exponents satisfy maximal balance exactly" (`A:docs/RESULTS.md:184-186`); the engine
  executes `Sphere` steps (`calculus.py:4038`, `torch_optim.py:136`).
- Silent approximations: Newton-Schulz's outer-map products read as zero (`A:docs/MATH.md:1660-1665`) where the engine
  reads the quintic's singular-value map (`newton_schulz.py:1-9`); Adamax's maximum at Gaussian scale
  (`A:docs/FORMULATION.md:472-474`), refused with the log factor (`stock_reading.py:98-102`). Sparse codes read as
  dense (`A:docs/GUIDE.md:286-294`): the engine checks structural zeros at init only (`DENSE_GRADIENT_SUPPORT`,
  `assumptions.py:1416-1422`), so not ahead.
- Certainty: besides (a)'s missing dual, AutoP's walk can stop short (optax.yogi, `A:docs/GUIDE.md:306-308`); the
  engine's exact LPs certify strictly for only 15 of 355 coefficients today (`docs/todo.md:243-244`).
- AutoP is ahead on breadth: JAX programs outside its refusal list, 35 HF families, loops, SAM, LoRA, noise.

## Top adopt items

1. **(g) Source-line diagnostics.** The helper exists (`observed.py:55-60`); pairs with unattributed failed
   requirements (`docs/todo.md:1818-1820`).
2. **(a) Eps as a certified LP row at its op (ADAPT).** Hypothesis: shrinks the eps post-pass and removes its crossover
   sharing bug (`solve.py:4322`, `docs/todo.md:139-140`). The give-way order is rejected.
3. **(b) The step lowered to terms (ADAPT).** Retires the class registry and its subclass and composition refusals
   through readers already planned (`compositional_rules.md:47-62`).
4. **(d) Respelling probes compare stated members (ADAPT).** A test-side check, not origin keying.
