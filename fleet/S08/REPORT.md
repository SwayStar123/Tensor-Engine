# F200-S08: static soundness read of the linear-like primitive rules

Master bbf02df, verified core built (`tools/build_core.py`, exit 0). Scope: `primitives/{base,linear,bias,gain,scale,
offset,add,mul,residual,lerp}.py`, their `defn/rules.py` rule sets, and the readers of `Primitive.dependence`
(`provenance.correlated_operands`, `measurable.offset_mean`, `affine_lineage.identically_zero`). About 45 min, 16 probe
graphs through the public API (`Graph`, `derive_for`, `parameterize`). No engine, test or doc edits.

Severity as used here: **C** a coefficient is wrong and nothing stated, issued or marked covers it; **P** a builder
precondition the docstring names is unchecked; **W** the premise that fails is stated, but the graph decides it and the
engine leaves it merely stated; **V** verified-core. No V finding.

Headline: the hunted class (an *unstated* independence or zero-mean premise) was found once, at `offset` with a zero
constant, and once more as a premise the engine itself decides failed without the failure reaching the coefficients.
Everything else in scope is checked, derived or stated.

## Findings

### 1. `Graph.offset(value=0.0)` is read as a Theta(1) constant (C, via P)

`x + 0.0` is the identity, but the rule reads its output as `max(x, 1)` and nothing is stated or refused.

- Repro: `python fleet/S08/repro_offset_zero.py` (output in `repro_offset_zero.out`). With `x = n^-1 * W1 x`:

  | | forward into W_out | W1 eps | W_out init | W_out lr | W_out eps | W_out wd |
  |---|---|---|---|---|---|---|
  | got (offset 0.0) | 1 | n^(-3/2) | n^(-1/2) | n^-1 | 1 | n |
  | expected (no offset) | n^-1 | n^-1 | 1 | 1 | n^-1 | 1 |

  `Derivation.issues == []`; no offset or addend premise in `Derivation.stated`.
- Where: `primitives/offset.py:39` (the builder accepts any float; its docstring says "a fixed nonzero constant");
  `primitives/offset.py:22` (the rule set is built from `term.Const((), 1.)`, so the recorded value never reaches the
  exponents); `measurable.py:419` (`offset_mean` returns True for `c == 0`: the inequality
  `E[(x+c)^2] >= E[x^2] + c^2` holds, the reading "c attained at Theta(1)" does not).
- The frontend is clean: `frontend.py:8725` (`add_constant`) drops a zero. Only the hand-built IR (README section 1)
  and `defn/program.py:278` reach it.
- General fix: the offset's constant carries its own size fact, exactly as `scale`'s multiplier does
  (`multiplier scale bounds` is already decided "a fixed nonzero finite multiplier per entry" and stated for a zero or
  non-finite factor). One premise "offset constant nonzero and finite", decided from the recorded value or table, read
  by the offset rule's `c` term; a failed decision reads the output at `x`.
- Sound today: refuse `value == 0` or non-finite in `Graph.offset` (`ValueError`), as the docstring already requires.

### 2. `(s + 1) - 1`: the premise is decided failed and the coefficients ship unmarked (C)

`offset(offset(s, 1), -1)` with `s = Theta(n^-1)`, mean zero. `Derivation.decided` holds
`offset mean not cancelled | failed | fails from the graph at m: the entries resting on it read unattained`, but:
forward of `m` is still 1 (true `n^-1`), `Derivation.issues == []`, the table has no `!` row, the premise is absent
from `Derivation.stated` and from every `Rule.verification` (`stated`, `issues`). Only `unattained_delta['W_out']`
moves. Compare `h - h`, whose refuted premise withholds the rules ("not derived, not to be applied").

- Repro: `python fleet/S08/repro_stated_but_decidable.py`, case `offsets_cancel`. Got `W_out` init `n^(-1/2)`, lr
  `n^-1`, `W1` eps `n^(-3/2)`; expected (the function is `s`) init 1, lr 1, eps `n^-1` as in finding 1's control.
- Where: `measurable.py:410` (the decision), `solve.py:4763` (`refute_premise`, used by `_cancelled_sums` at
  `solve.py:4784` but not by this decision). The second offset's `orthogonal addends` (`E[X] = 0`, false: `E[X] = 1`)
  stays stated, which is the only trace a user sees.
- General fix: one path for every premise decided FAILED from the graph: `refute_premise` (issue plus withheld
  coefficients), or re-solve with the refuted term read at its lower reading. No per-premise handling.
- Sound today: route `OFFSET_MEAN_KEPT`'s FAILED outcome through `refute_premise`.

### 3. Exactly cancelling means across an `add` of independent operands stay stated (W)

`(1 + s1) - (1 + s2)`, `s1`, `s2` from different weights. Forward read 1, true `n^-1`; same wrong table as finding 2.
`init sum separation` (`E[XY] >= -rho RMS RMS`, `rho < 1`) is stated and false (`rho -> 1`); `orthogonal addends` is
reported derived for the two offsets only. The engine derives both operands' means (`conditional_mean`, used by
`offset_mean`) and could decide it.

- Repro: same script, case `constants_cancel`. Where: `primitives/add.py:58` (`Dependence(((0, 1),), sum=True)`: "needs
  only their cross moments to vanish"), `defn/rules.py:727` (the statement), `provenance.py:1017` (the pair check reads
  lineage, never means).
- General fix: the sum rule's pair check reads each operand's derived mean beside its lineage: `E[XY] = E[X]E[Y] +
  cov`; opposite derived means of the leading size decide the separation failed (then as finding 2).
- Sound today: stated, so not silent. Note `affine_lineage.identically_zero` (`affine_lineage.py:36`) already tracks
  constants "summing to 0"; this is the same cancellation with a non-zero remainder.

### 4. `relu(u) * relu(-u)` is identically zero and only stated (W)

Forward read 1, true 0; `correlated operands do not cancel` stated, not refuted (`identically_zero` covers fixed linear
combinations only). Repro: same script, case `disjoint_supports`. Where: `primitives/mul.py:78`,
`provenance.py:1054`. General fix: a support fact per operand (the sign region of a scalar map of one source, which
`scalar_maps` already has) and a product rule that reads disjoint supports as zero. Sound today: stated.

## Checked and clean

Each line: what the rule assumes, and where it is checked (K), derived (D) or stated (S).

- `add`, `residual`, `lerp` forward: operand pair independent or orthogonal. K `provenance.correlated_operands`
  (shared source, coupled or undetermined lineage); S `correlated operands do not cancel`, `init sum separation`,
  `signed sum separation`; D refuted for `h - h` (probe: rules withheld with the core, stated without it).
- `tanh(s) - s`, `sigmoid(s1) - sigmoid(s2)` with vanishing `s`: issue `degenerate: act ... reads its input below its
  own O(1) scale`, plus the statements above.
- `sigmoid(u) - 0.5`: S `offset mean not cancelled` (named in its text).
- Shared random bias `(s1 + b) - (s2 + b)`, same and disjoint graph inputs: K the reread draw is a lineage source
  (`bias.py` `_reread_draw`), S `correlated operands do not cancel`. Product of the two: same.
- `lerp(a, a)`, `lerp(a, a + small)` (weight gradient reads `b - a`): S `correlated operands do not cancel`,
  `broadcast gradient mean`, `non-lazy tensor at lerp`.
- `scale`: zero or negative `base_factor`: D/S `multiplier scale bounds` (decided "fixed nonzero finite multiplier",
  stated for zero). Sign: no rule in scope reads a factor's sign.
- `gain`: parameter independent of its input: init `Start.ONES` (deterministic), S `multiplier scale bounds` for
  learned gains.
- `linear`: weight independent of input, zero-mean rows: D `random forward independence`, `vanishing Z-dot`
  (`measurable.independent_where_read`); S elsewhere. Two graph inputs: S `independent data coordinates`.
- `bias`, `offset` with zero-mean input: D `orthogonal addends` (`Cert.moment`).
- Deterministic operands skipped by the pair check (`provenance.py`, "meets nothing at init"): `(1 + 0) + (-1 + 0)` of
  zero-init maps still states `offset mean not cancelled` and `correlated operands do not cancel`.
- Without the core: every probe above is stated at least as strongly (`verified core unavailable` plus the same list).

Not covered in the time: `scale` / `offset` tables and buffers (frontend-only attributes), normalised residual
(`sum_rule`), `linear` transposed reuse, depth axes, optimizers other than Adam.

## Setup notes

`apt-get install libgmp-dev libuv1-dev` needs `apt-get update` first on this image; elan is not preinstalled;
`build_core.py` took about 15 min on 4 vCPU.
