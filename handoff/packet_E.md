# E · Trace surfaces (first pass, 2e0665dd31)

Not switched. Keep unrelated surfaces and torch/module paths unchanged. Do **not** enable
this reader until the following boundaries are available.

1. Land L's actual-layout reader and a builder transaction. Supply role, Dim, physical
   order and extent at the actual build, not a dimension guessed from a base size.
   The fixture uses matched FX groups (same topology and identities, aligned records),
   direct parameters, module buffers and the builder's Dim table. Check again at
   every target; the domain is the supplied builds only. Do not treat agreement at
   probes as a theorem about a new target or an arbitrary scaling ray.
2. Stage *all* builder writes, committing only on normal exit: ops, tensors,
   params (including tie/init), pair and routing refresh attrs, losses, objective
   roles, dim/use counts, read logging, attached families, aliases and init metadata.
   Invalidate memo on rollback. Use a write journal, not the test snapshot.
3. Move Literal and Binding's fields into defn/surface.py Surface. Move SURFACES from the
   test fixture to the corresponding primitive declarations, in tuple order.
   In primitives/base.py delegate traced to surface_bindings.traced and trace to
   surface_bindings.trace with the transaction factory. Keep singleton legacy
   surfaces on the existing path; include their mutations in the transaction too.
   In primitives/__init__.py enumerate all functions before FX (never cache
   optional availability; retain the duplicate-key guard). In frontend.py's
   primitive call branch use the actual target and signature, not just positional
   arguments. In validate._configuration derive TRAINING targets from the same
   example/coordinate declarations, not the dropout registry key.
4. Register surface.match in Core/Queries (preserve empty fields; dispatch
   SurfaceMatch.parse then accepts), proved and Proofs/Core/Axioms; move the
   four prints there. Put _submit's core call behind core.verified, refusing by
   name on absence before staging and on each read. Unknown is not a protocol
   error. Delete the standalone test shim at the switch.
5. Delete **both** trace and traced methods and both corresponding
   tests/primitive_hooks.json entries for each of depth_push, depth_read,
   depth_stack, dropout, grouped, keymask, mix, pool, rope, route, sink_softmax.
   Migrate the old .trace guards from plants/refusals_{2,3,4,6,7,8,9}
   (depth_push has none); refresh dispatch counts, fallback registry, imports,
   release files and generators in the integration commit. Run V0 plus E stems.
   Do not retire correspondence or value/VJP tests: binding is not kernel equality.

| Consumed field | SurfaceMatch theorem | Required evidence | Consumer / unknown |
|---|---|---|---|
| External source, placement, output | accepts_sound.ports/reads/output, unique, evaluate_sound | faithful topological interface DAG including auxiliary reads; exact source identities and layouts, same instruction evaluator | staged builder / refuse |
| Hard uses | accepts_sound.uses | declared count port and build axes (logits for positional bias, output otherwise) | parameter use / refuse |
| Literal order, draw addresses, identity, rates, parity and exact powers | accepts_sound.guards, constant_sound | signature incl. defaults, typed atoms, declared effects, exact ratios with common denominator and all build points | FX binding / refuse |

The model substitutes source identities into any fixed evaluator; it does not
prove the torch implementation, its shape law, upstream FX matching, or that a
builder's renderer implements its declaration. Those remain differential and
integration obligations. No automatic objective or training inference.

## Differential ledger

* Equal on the direct FX cases (including both grouped modes, optional
  bias and partial, training and eval) and the reached corpus calls. Graph-only
  constructions have no FX arguments; compare registry discovery for those,
  not a fabricated inverse of Graph builders. Direct cases also compare the
  marker and emitted kernel's outputs and VJPs at each build with matched draws.
* Intentional conservative refusals reproduced after acceptance by the shipped
  hook: causal=True then signature default False (one mask cannot implement
  both); depth_read eps=1 rather than the term's 1e-12; a mapped grouped
  tied weight (no group reversal on the direct parameter slot); route buffer size 6 for
  five members in a later build. Odd late rotary width is refused by both.
  The trace path normalizes errors to FrontendError; migrate message plants.
* Additional restrictions: exact positive ratios (degree ≤64, lifted powers
  ≤1024), typed fixed literals, no inplace dropout, no nonempty route
  configuration/token/state options, direct live parameter views only and
  named last-axis buffers. Fixed frequencies are read from the target buffer
  rather than frozen from matching samples. An unused frequency buffer or
  unmatched placement is unsupported. Revalidate changed numerical laws at
  each build. These checks may reject a rounded law accepted by the frontend.
* Pre-existing audit blocker on this base: Norm.fixed_sums (norm.py:301)
  is absent from primitive_hooks.json. Not an E entry.
