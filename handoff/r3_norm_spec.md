# Norms in `Core/Netsor`, derived from the op's Defn term (stage N1: RMSNorm; N2: LayerNorm)

Repo worktree: `/home/user/wt-l2s`, branch `cl-136-r3-norms` (based on `origin/claude/o34-train-pivot-pos` 51736b75f0,
owned by another lead who is actively changing the Netsor files: keep every edit to what norms need; no refactors,
renames or cleanups of their code). Read `CLAUDE.md` (binding) and `docs/research/netsor_norm_feedback.md` first.

## Goal

`Core/Netsor.compile` refuses `kind norm`. Make it compile RMSNorm (N1) and then LayerNorm (N2) ops, deriving each
op's forward and backward rows **from the op's Defn term** (`Primitive.defn`, `tensor_engine/primitives/norm.py:338`,
the term language `tensor_engine/defn/term.py`), never from a second, hand-written definition of a norm. The same
route must later serve any op whose term lies in the fragment below. `NetsorSound` must cover the new rows.

## Design (decided; ask the lead before deviating)

### Python: the op's row term as a trusted cert field
- New function (in `tensor_engine/defn/`, one module, e.g. `netsor_row.py`): `row_term(op) -> str`, the op's Defn
  term (`primitives.of(op).defn(op).out`) encoded in the **row fragment**, or `-` when outside it. Fragment, per
  coordinate of the op's one width feature label at one example and position:
  - `x`: `Input(labels, 0)` whose labels equal the output's.
  - `p`: `Param` whose labels are the output's width label (one gain per coordinate; anything else: `-`).
  - `k<num>/<den>`: `Const(())` with a fixed numeric value, as an exact rational (`Fraction(float)`).
  - `mul(a,b)`, `add(a,b)`, `sub(a,b)`, `sq(a)`, `rsqrt(a)`: `Co` with that `fn` (no `attr`).
  - `mean(a)`: `Red(how="mean")` over exactly the output's width label, `groups == 1`.
  Anything else (a `sum` reduction, `clamp`, `div`, groups, other labels) encodes as `-`.
  The width label: the output's one feature label whose dim's size grows with width; none or several: `-`.
- `certificate.graph_lines` emits it as field `dt=<encoding>` on every op (one line next to `law`/`square`), documented
  as trusted like `law` (the engine's translation of the Defn term; `tests/test_defn.py` already checks the term
  executes as the kernel). Keep the encoding free of spaces and `=`.

### Lean: expressions, maps, moments
- `Expr` gains `.m (b : Nat)` (instruction `b`'s moment), `.map (f : ScalarMap) (e : Expr)`, `.neg (e)`,
  `.lit (q : ℚ)`. `ScalarMap` is a catalogue like `Kernel`, one entry now: `rsqrt (ε : ℚ)`, meaning
  `x ↦ 1 / √(max x 0 + ε)`, emitted only with `ε > 0` (bounded and continuous: no `Kinked` case, trivial `Growth`).
- `Instr` gains `mom : Bool := false`. A moment instruction's value is `(1/n) Σ_i input_i`; it lowers to a tape
  `.mom` stage (on the readout moments' matrix, `p.mats.length + V`, whose rows are 0), so G-var and moment
  instructions share one index space and `gStage` needs no new arithmetic. `.m b` lowers to `.mom (p.gStage d b)`.
- `Term` (`Core/Tape.lean`) gains `.lit q` and `.smap f e`; `Term.eval`, `Term.Kinked` (passes through `smap`),
  `Term.regular`/`localRegAt` (`Proofs/Core/NetsorReg.lean`) get the cases.
- Every existing analysis that matches on `Expr`/`Instr` (unshared, gaussFwd, kinkFree, leaves, pre, gauss, atoms,
  gain forms, lift, row tie, training, seed, readout) treats the new constructors and moment instructions
  **conservatively** in N1: a program with a moment instruction is outside the limit class (`limitOf` reports a reason
  such as "a norm's limit class is not yet decided"), the training compile refuses it. Sound by refusal; no claim about
  the limit changes. (Extending the class, N3, is a later stage: a deterministic positive scalar factor keeps a
  Gaussian pre-activation's pivot positive.)

### Lean: compiling a row term (new module `Core/NetsorTerm.lean`, imported by `Core/Netsor.lean`'s compile)
- `DTerm` (inductive mirroring the fragment) and `DTerm.parse : String → Option DTerm`.
- `forward`: `kind == "norm"` ⇒ `forwardTerm c g`: refuse if `dt` is `-` or unparsable (say which). Translate:
  `x ↦ fwOf input`; `p ↦` the gain: gauge must be 0 (`gauge c g p`), law `undrawn` ⇒ `.c (← const p)`, `gaussian` ⇒
  `.mul (.c q) (.v (← vec p g.out))` (as `forwardBias`), `zero` ⇒ `.lit 0`; `mean(a) ↦` push a moment instruction
  of `a`'s expression, giving `.m b` (reuse an identical earlier moment); `rsqrt(add(S, k ε))` with `ε > 0` and `S`
  syntactically non-negative (a `mean` of `sq`, plus non-negative terms) ↦ `.map (.rsqrt ε) S'`; any other `rsqrt`
  refuses ("rsqrt without a positive floor: ε = 0 needs a certified pivot", the user's rule); `sq a ↦ .mul a a`,
  `sub a b ↦ .add a (.neg b)`, `k q ↦ .lit q`.
- `backward`: `kind == "norm"` ⇒ `backwardTerm`: reverse mode over the `DTerm`, adjoints row-valued. Seed: the output
  gradient `d`. `mul`: `A·b` to `a`, `A·a` to `b`; `add`: `A` to both; `sub`: `A`, `.neg A`; `sq a`: `A·a + A·a` to
  `a`; `map rsqrt ε` at `S`: `A · lit(-1/2) · r·r·r` to `S` (`r` the forward `.map`); `mean a` with row adjoint `A`:
  push a backward moment instruction `mean(A)` giving `.m b'`, pass `.m b'` (broadcast) to `a` (correct for the O(1)
  gradient convention: the map is linear in `d`); `x`: `addBw input`; `p`, `k`: nothing. Program order: each moment
  instruction is pushed where its inputs exist (forward: after the instruction producing `x`; backward: in the backward
  pass at this op).

### Soundness (`Proofs/Core/NetsorSound.lean`, `NetsorCompile.lean` invariants)
- Define `DTerm.eval` over a width-`n` row `x : Fin n → ℝ` and gain row `w` (mean = `(1/n) Σ`), real-valued; a norm
  op's `Prog.Forward` case says its output row is `DTerm.eval dt (input row) (gain row)`, and its VJP case is the
  adjoint of the derivative of `x ↦ DTerm.eval dt x w` (state it with `fderiv`/`HasFDerivAt`, at every `x` where the
  `rsqrt` arguments are positive, which the compile's non-negativity check guarantees).
- Prove generically (induction on `DTerm`) that the compiled forward rows equal `DTerm.eval`, and that the reverse-mode
  rows equal that adjoint. Then two per-op lemmas tie the shapes to the torch-checked ops: the RMSNorm term
  (`mul(mul(x, rsqrt(add(mean(sq(x)), k ε))), p)`, and without `p`) evaluates to `Ops.rmsnorm`/`rmsnormGain` and its
  adjoint to `Ops.rmsnormVjp`/`rmsnormGainVjp` (`formal/TensorEngine/Ops/Norm.lean`); N2 likewise for `layernorm*`.
  Check the exact torch term shape by printing `row_term` for a grid norm (`tests/derivation_grid.py` GRAPHS, e.g.
  `transformer`), and match the lemma to it.
- If the generic adjoint proof proves too hard, stop and report what blocks it (do not substitute per-op-only
  soundness silently).

## Stages and gates
- N1 (RMSNorm) end to end first, committed; then N2 (LayerNorm: the centring `mean(x)` moment and `sub`, two slots).
- After each stage: `export PATH=/root/.elan/bin:$PATH LEAN_NUM_THREADS=3`, `source /home/user/venv/bin/activate`, in
  the worktree `flock /tmp/claude-0/s/233208687311/scratchpad/lake.lock python tools/lean_cache.py build TwoStepCert
  TensorEngine` (report the raw `Build completed` line, any `error:` and every `sorryAx`; never edit the worktree while
  it builds), then `TMPDIR=/tmp/claude-0/s/233208687311/scratchpad/tmp-norms python tools/lean_imports.py --write` and
  `git checkout -- formal/TensorEngine/EndToEnd.lean` if that is the only file it changed, `python tools/build_core.py`,
  `python -m tensor_engine.claims --write`, and `python -m pytest -q -n 3 -p no:cacheprovider
  --basetemp=/tmp/claude-0/s/233208687311/scratchpad/bt-norms tests/test_derivation_certificate.py tests/test_defn.py
  tests/test_lean_differential*.py` plus any test file reading `certificate.py`. Report raw pytest summary lines.
- A test protecting the new behaviour: a grid graph's norm op compiles (its rows present) where it is the first
  refused op today, or a small Lean `example`/`#eval` on a `DTerm` parse and compile; and the `dt` field's encoding for
  the RMSNorm and LayerNorm terms. No count-only asserts. A planted fault for any new shipped check (`tests/plants/`).
- Every new Lean file: a `tools/release_files.txt` line; new Lean area: a `RESEARCH_AREA_REASONS` entry if the area is
  new (check `tests/test_release_tree.py`). Never regenerate the execution golden. No `sorry`, no new axioms
  (`#print axioms` on the new theorems: only propext, Classical.choice, Quot.sound).
- Commit with explicit paths (`git commit -- <paths>`), messages without model names, trailer:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_01KNvKbYdNeW7XKXgqaYwbcr`. Push `cl-136-r3-norms` (never force).
- Final report: per stage, the declarations added (name, file:line), the raw build/test lines, what the term route
  could not express (if anything), and how many grid graphs' first refusal moved past their norms (and to what).

## Status after the first worker (branch `cl-136-r3-norms` = `cl-136-r3-norms-wip` = 4956add920, build green)
Done: Python `dt` field (`tensor_engine/defn/netsor_row.py`, `tests/test_netsor_row.py`); `Core/NetsorTerm.lean`
(`DTerm`, `nonneg`, `parse`); `Proofs/Core/NetsorTermEval.lean` (`DTerm.eval`, `DTerm.vjp`, `DTerm.Pos`,
`DTerm.hasFDerivAt_vjp` generic adjoint, RMS/LayerNorm ties `rms*_vjp`, `layer*_vjp`, `*Vjp_adjoint`); `Instr.mom`
(5-arg `Instr.mk`), `Expr.lit/mom/map`, `ScalarMap.rsqrt ε (pos)`, `Term.lit/smap`, threaded through all Netsor files;
`Expr.plain`/`Prog.plain` (`Core/Netsor.lean:405,412`) as a conjunct of `Prog.unshared`, `outsideClass p` reason
"a norm's limit class is not yet decided", `trainCheck` refuses it; `Prog.Good.plain`, `compile_good`/`compile_sound`/
`network_at`/`NetsorTrainGauge` take `hpl : p.plain = true` (callers via `Prog.unshared_plain`, `trainCheck_plain`).
`DTerm.tr` (`Core/Netsor.lean:62`) and `DTerm.bw` (:94) exist, unused and unproved; `State.norms`.
Accepted deviations: constructor `Expr.mom` (not `.m`); `rsqrt` carries `0 < ε`; no `Expr.neg` (sub = add + mul(lit -1));
backward recomputes the forward from `State.norms` (no moment dedup; LayerNorm pushes 3 moments).
Known non-blocking: 4 `test_lean_differential_{order_one,two_step}` setup errors reproduce on the base branch.

## Step 3 (this worker)
Wire `kind norm` in `forward`/`backward` (parse `dt`, gain row as specified, `DTerm.tr`/`DTerm.bw`, push moment
instructions, record `State.norms`) and prove soundness:
- `compile_sound` must cover norms: generalise `InvF.instrs`, `InvB.binstrs`, `Prog.Good.instr` (they assume
  `mom = false`); `Done.norm`, InvF/InvB steps; `ModelB` clauses for `lit`/`mom`/`map`; `Prog.ev_mom` (from
  `Tape.mom_at`, `Prog.stage_mom`); `Prog.Forward`/`Prog.vjp` norm cases stated with `DTerm.eval`/`DTerm.vjp`;
  correctness of `DTerm.tr`/`DTerm.bw` against the evaluator (then the generic adjoint theorem makes the backward row
  the true VJP, and the ties make RMSNorm/LayerNorm rows equal `Ops`).
- `compile_sound`'s `plain` premise must go (norm programs compile and are sound); keep `plain` only where a limit/
  class theorem needs it (`compile_gauge`, `compile_weighs`, RowTie `compiled`, `compile_readout_gauge`, training).
- Gain: gauge 0 required; law `undrawn` ⇒ `.c q`, `gaussian` ⇒ `.mul (.c q) (.v _)`, `zero` ⇒ `.lit 0`; no param ⇒ no
  gain factor. If `gauge` throws for an undrawn gain without a sigma variable, refuse with that reason (do not invent
  a default).
- Tests: on grid graphs (`tests/derivation_grid.py`), compile reaches past the norm ops (the refusal names the next
  op, e.g. `add`/`contract`), checked through the native core the way `tests/test_derivation_certificate.py` reads
  `limit` reasons; a small graph with input → square linear → RMSNorm → readout compiles and its limit line states
  the norm-class reason. Then N2 (LayerNorm) likewise.
