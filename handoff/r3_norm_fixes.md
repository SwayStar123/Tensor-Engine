# Review fixes for `cl-136-r3-norms` (one round; then one re-review)

Context: the change adds general NETSOR forms (`Expr.lit/mom/map`, `ScalarMap.rsqrt`, `Instr.mom`, `Term.lit/smap`),
the `dt` cert field + `DTerm` (eval, vjp, generic adjoint), and compiles `kind norm` ops from `dt`. A new O34 lead is
writing a generic term compiler (`compileTerm`) that will reuse the general parts and replace per-kind cases: keep
names general, keep norm-specific code minimal.

## MUST-FIX
1. Gain law (code review). `certificate._law` reports `gaussian` for a norm gain that starts at ones
   (`provenance.drawn` ignores `constant_param`; compare `primitives/base.py:2771,2781` `sign_symmetric_draw`,
   `unknown_value`). Make `_law` primitive-aware: `zero`; `const` (init_law `const`, or None with `constant_param`);
   `gaussian` (an i.i.d. zero-mean draw: init_law `normal`, or None without `constant_param`); else `undrawn`. Update
   the `GOp`/`Netsor.lean` header docs of the trusted `law` field. The parameter row (`normGain`, renamed below):
   `zero ⇒ .lit 0`, `const ⇒ .c k`, `gaussian ⇒ .mul (.c k) (.v _)`, anything else refuses (an `undrawn` tensor is
   not one constant). Check no other Lean/Python reader of `law` relied on `undrawn` for constants (grep `"undrawn"`).
2. Docstrings (statement review): `Proofs/Core/NetsorSound.lean` header and `compile_sound` docstring must say that
   a norm's rows are its trusted `dt` term's value (`DTerm.eval`) and that term's VJP in the input (gain held fixed);
   name `dt` as trusted; "every op is plain" clashes with `Prog.plain`: say "guarded" (what the statement uses).
3. `tests/test_netsor_row.py:35-37` (`assert heads`): name the ops and assert both sides (QK head-dim norms give `-`,
   the width norms do not).

## SHOULD (taken; usage is short, so only these)
- Docstrings of `compile_shaped` (`NetsorShape.lean:363`), `compile_gauge` (`NetsorTrainGauge.lean:84`), the
  `sgd_val`/`sgd_out` section: "every plain compiled program (no norm)".
- `ScalarMap` docstring (`Core/Netsor.lean:26`): a coordinatewise map of a non-negative row or moment.
- `Prog.exprAt` (`Core/NetsorTrain.lean:109`) `.mom _ => .c 0`: use `.lit 0`.
- Refuse `g.param.isSome && !D.usesP` (a gain the term ignores).
- `netsor_row._width`: exactly one feature label, with size power `{width: 1}`, and no other feature labels; else `-`.
- `netsor_row`: a non-finite constant encodes `-` (`math.isfinite`).
- `NetsorTerm.number`: parse an optional sign then one body.
- Delete `test_certificate_carries_each_ops_row_term`; add one `needs_core` assertion on the compiled norm's gain
  handling (gained and ungained), protecting MUST-FIX 1.

## Deferred to `docs/todo.md` O34 (the lead writes it; do not do now)
- `Instr` as an inductive; the backward-adjoint corollary; `row_tie_marked`'s derivable `plain` premise; general
  names (`State.terms`, `TermEv`, `NetsorTermCompile.lean`, `paramRow`) and dropping "a row term without a mean is no
  norm"; `backwardNorm` re-parsing; a callable (default-eps) constant's `-`.

## From the merge's test run (head 542248a01f)
- `tests/test_plants.py::test_every_check_has_a_plant_and_every_plant_a_check` lists `tensor_engine.defn.netsor_row:_encode`
  (new). Read how that test classifies a check; if `_encode` is classified as a check because of its shape (e.g. a
  bool verdict or a raise), restructure it so it is plainly a translation (returning `None`/`-` for out-of-fragment),
  or give it a plant in `tests/plants/` with a clean case, as the rules require. Do not add an exemption list entry
  unless the test already has one for translations.
- `tests/test_core.py::test_every_core_function_falls_back_conservatively` fails: check whether it fails on
  origin/master (`git worktree add` a clean master in the scratchpad, reuse the built `libtecore.so` only if it is the
  same Lean source; otherwise report). If it is ours (e.g. a new core function without a conservative fallback),
  fix it.
