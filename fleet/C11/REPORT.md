F200-C11 | DONE | step calculus survives the kill test: 18 of 200 attribute cells (9%) need non-structural input; 9 of 34 attributes have at least one such cell, 3 have it for most optimizers

Paper exercise on master bbf02df: no engine edits, no tests run. Declared values were read off the shipped instances
(`Identity()`, `Elementwise()`, `Elementwise(damped=False)`, `Orthogonal()`, `update_norms.ADAFACTOR.transform`); the
derivations are by hand, not machine-checked.

## Language (13 ops)

Inputs: `g`, group hyperparameters `b1 b2 eps`, literal constants, step `t`.

| class | ops |
|---|---|
| filter | `ema(x; beta, gain)` (s <- beta s + gain x), `debias(s; beta)` (s / (1 - beta^t)) |
| entrywise | `lin` (linear combination, hyperparameter or literal coefficients), `mul`, `div`, `pow(x, p)`, `sign`, `add_eps(x)`, `max(x, y)` |
| reduction | `sum(x; axes)` (mean, RMS, Frobenius norm are `sum` + `pow`) |
| matrix | `matmul`, `transpose`, `orthogonalise(x)` (primitive with its own rule; its definition is a `matmul`/`lin` polynomial unrolled K times) |
| dtype | `cast(x; dtype)` |

## Programs

```
SGD        m = ema(g; b1, 1)                       out = m
AdamW      m = ema(g; b1, 1-b1)   v = ema(pow(g,2); b2, 1-b2)
           out = div(debias(m; b1), add_eps(pow(debias(v; b2), 1/2)))        # decay is Chain's, not the transform's
Lion       a = lin(b1 m, (1-b1) g)   m = ema(g; b2, 1-b2)                    out = sign(a)
Muon       m = ema(g; 0.95, 1)   a = cast(lin(g, 0.95 m); f32)
           out = orthogonalise(div(a, add_eps(pow(sum(pow(a,2); all), 1/2))))
Adafactor  m = ema(g; b1, 1-b1)   s = add_eps(pow(g,2))
           r = ema(sum(s; cols); b2, 1-b2)   c = ema(sum(s; rows); b2, 1-b2)
           V = div(mul(debias(r), debias(c)^T), sum(debias(r); rows))
           u = div(debias(m; b1), pow(V, 1/2))
           out = div(u, max(1, pow(mean(pow(u,2); all), 1/2)))               # the descriptor's clip, d = 1
```

## Analyses the attributes are read by

A1 homogeneity grade in `g` (at eps -> 0 and at eps dominant); A2 eps site = `add_eps` node, its operand, its dtype;
A3 dependency (which entries / rows of the history an output entry reads); A4 linearity; A5 filter impulse response and
support; A6 free symbols; A7 comparison-with-constant nodes; A8 symbolic first step on a rank-one `g`; A9 `x f(x^T x)`
form; A10 match against a table of reference programs; OP = a rule carried by one op (`sign`, `max`, `orthogonalise`).

## Attribute table

Columns: SGD, AdamW, Lion, Muon, Adafactor. `=` derived structurally and equal to declared; `r` equal, through a per-op
rule or the reference table; `!` derived differs from declared; `X` needs non-structural input.

| attribute | declared (S / A / L / M / Af) | S | A | L | M | Af | by |
|---|---|---|---|---|---|---|---|
| descriptor | plain / elementwise / elementwise / spectral _ / elementwise | = | = | = | r | r | A1, A4, OP |
| executable | T all | = | = | = | = | = | a program runs |
| assumes | () / coherence / coherence, nonzero sign / flat spectrum, saturated branch, capture / coherence, factored tracks g^2, clip | = | X | X | X | X | statistical premises |
| cap | None all | = | = | = | X | = | rank setting |
| input_law | None all | = | = | = | r | = | OP |
| uses | () all | = | = | = | = | = | no dual-norm op |
| entrywise | T T T F F | = | = | = | = | = | A3 |
| second_moment_entrywise | F T T F F | = | = | ! | = | = | A3 (Lion keeps none: derived F) |
| bias_corrected | F T F F T | = | = | = | = | = | `debias` on the first-moment path |
| second_moment_bias_corrected | F T F F T | = | = | = | = | = | same, second moment |
| plain_step | T T T F F | = | = | = | = | = | A6 (Adafactor only through the clip constant) |
| stock | SGD / AdamW / None / None / None | r | r | r | r | r | A10 |
| normalises_after_filter | F F T T F | = | = | = | = | = | degree-0 node fed by one filter |
| weight_relative | F all | = | = | = | = | = | reads no weight |
| clip_premise | None x4 / clip | = | = | = | = | r | OP (`max` with a constant) |
| step_size_fixed | F F F F T | = | = | ! | ! | = | bounded output: derived T for sign and polar |
| keeps_second_moment | F T F F T | = | = | = | = | = | an `ema` of a grade-2 operand |
| second_moment_sized | F T F F T | = | = | = | = | = | it divides the output |
| covariant | T T T T F | = | = | = | = | = | A7 |
| memory_class | slow / slow / fixed / fixed / slow | X | X | X | = | X | a setting; Muon's follows from its literal mu |
| linear | T F F F F | = | = | = | = | = | A4 |
| damped_quantities | None / sqrt(V), state / None / norm of M, f32 / V's g^2, state | = | = | = | = | = | A2 |
| separate_damping | F all | = | = | = | = | = | A2 |
| also_reads | () / 2 claims / () / () / () | = | X | = | = | = | claim registry |
| centred_response | T T F F T | = | X | X | X | X | theory status |
| monotonicity | None / None / monotone / not monotone / None | ! | = | r | r | = | OP (linear is monotone: derived, undeclared) |
| centring_claims | () / 2 / () / () / () | = | X | = | = | = | proof registry |
| response_claims | () / 18 / () / () / () | = | X | = | = | = | proof registry |
| response_scope | None / Adam's / None x3 | = | X | = | = | = | proof registry |
| keeps_row_space | T F F T F | = | = | = | = | = | A9 |
| step_form | sgd / adam / None / muon / None | r | r | r | r | r | A10 |
| one_use_direction | gradient / sign / sign / gradient / sign | = | = | = | r | = | A8 |
| row_blocks | own / own / own / spanned_band / None | = | = | = | X | = | A3; the band is the quintic's analysis |
| spectral | F F F T F | = | = | = | = | = | a matrix op |
| degree (`entry`) | 1 / 0 / 0 / 0 / 0 | = | = | = | r | = | A1 (Muon's fan factor: OP) |
| eps exponent | None / g / None / Frobenius / g^2 | = | = | = | = | = | A1 at A2's operand |
| below_damping_degree | None / 1 / None / 1 / 1 | = | = | = | = | = | A1, eps dominant |
| beta domain | {} / b1, b2 in [0,1), b2 > 0 or b1 = 0 / {} / {} / Adam's | = | = | = | = | = | `debias` denominators, A5 support inclusion |
| momentum_filter | geometric / ema / Lion's / Nesterov / ema | = | = | = | = | = | A5 |
| sign_type | F / at vanishing eps / T / F / at vanishing eps | = | = | = | = | = | A1, A3 |

## Count

40 rows x 5 = 200 cells: 160 `=`, 18 `r`, 4 `!`, 18 `X` (9%).

By attribute, over the 34 class attributes (the base class declares 33, plus `spectral`; the brief says 32): 9 have at
least one `X` (26%), 3 have it for at least four optimizers (`assumes`, `memory_class`, `centred_response`).

What the 18 `X` are:

- **Settings (5):** `memory_class` and `cap` are dataclass fields already. They parameterise the program.
- **Proof pointers (4, all AdamW):** `also_reads`, `centring_claims`, `response_claims`, `response_scope` name Lean
  claims about one pattern. The fact behind centring (the program is odd in the history) is derivable for all five.
- **Real premises (9):** `assumes` (4), `centred_response` (4), Muon's `row_blocks` band (1).

## Findings

- The four attributes the brief names (degree, eps sites, memory class, beta domains) derive for all five, except that
  the memory class is a choice the program constrains (hybrid needs a second-moment `ema`; a literal mu forces fixed)
  and does not fix.
- `orthogonalise` only works as a primitive. Unrolled, the grade analysis sees a degree-0 polynomial and nothing about
  the saturated branch, the spectrum or the band. Its rule carries 5 of Muon's cells, so for spectral optimizers the
  calculus moves declarations onto the op and does not remove them.
- Derived and declared differ in 4 cells, each a declaration narrower than its comment: Lion's
  `second_moment_entrywise` (aliased to `entrywise`), `step_size_fixed` for Lion and Muon, SGD's `monotonicity`.
- `plain_step` is fragile: the free-symbol reading gives T for the unclipped `Elementwise(power=2, moment="factored")`,
  where the engine declares F.
- A8 and A9 need symbolic algebra (the factored V on a rank-one gradient, the polynomial's `x f(x^T x)` form). They are
  the costly analyses; the rest are one abstract-interpretation pass each.

## Verdict

Not killed on the per-cell reading (9%) or the mostly-undetermined-attribute reading (3 of 34). The any-cell reading
(9 of 34) sits at the threshold, and 6 of those 9 are settings or proof pointers.

Wall: 4 min.
