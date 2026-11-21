# P170-elementwise blind scoring: mapping and extraction notes (not for the blind judges)

## Mapping

| label | source | file |
|---|---|---|
| R1 | astra | `results/pro_answers/P170-elementwise-astra.txt` |
| R2 | engine | `results/pro_answers/P170-elementwise-engine.txt` |
| R3 | sol | `results/pro_answers/P170-elementwise-sol.txt` |

## Conversions applied

- **R1 (astra):** none. μ = 1 stated, no multipliers, ε outside the root ("the ε exponents track g directly because ε is
  outside the square root"), ηλ kept fixed. Bare exponents rewritten as monomials.
- **R2 (engine):** none. ε is added to √v̂ (the question's convention, per the brief); decoupled decay; μ column all `1`.
- **R3 (sol):** none. μ = 1 stated; its Adam direction is written `G/(|G| + ε)` (outside the root); ηλ kept fixed.

No cell needed a gauge, ε-convention or shape conversion; nothing is not convertible.

## Row order and names

`named_parameters()` checked by instantiating the model file `C:/blind/p170-models/prim_elementwise.py` (identical to the
question's source; CPU torch under Python 3.14, n = 256, script at `C:/blind/p170-normaliser-elementwise/order.py`). `ProbeLerp` yields `w`
first (root-module parameters precede submodules); R2's table prints `w` between `c.weight` and `b.weight`, R1 prints it first,
R3 last. Same name, so no mapping issue.

## Extraction readings

- **Init "1"/"0" exponent on `tok.weight`:** R2's `1` (random N(0,1) tensor) and R1/R3's exponent 0 read as order-one random
  entries, cell `1`.
- **`w` init:** R2 `1` (constant-init scalar), R1 "Exactly zero, value 1/2", R3 "det. 1/2" → `const Θ(1)`.
- **β:** R1 gives no β column; its text says "Both Adam coefficients keep their stated values for every tensor" and, for SGD,
  "Every row uses β = 0.9, exponent 0" → `1`. R3 `(0,0)` per row and "β = 0.9 has exponent 0 in every row" → `1`.
- **SGD 1 − β2:** R2 prints `1` in its SGD `1-beta2` column for a β2 the question's SGD does not have; R1/R3 give nothing.
  Canonicalised to `N/A` for all three (AGREE), like ε.
- **SGD ε:** R2 `-`, R1/R3 "SGD has no ε" → `N/A`, AGREE.
- **R3 SGD `w` η and λ:** table says "+1/2 initially, 0 once momentum is order one" and "−1/2 initially, 0 once momentum is
  order one"; prose adds a state-dependent rule F_t(r) and says a fixed-rate reading gives exponent 0 once the gradient is Θ(1).
  The table is used (the prose is not a correction of it); both are recorded in the DIFF list. If a referee reads R3 as
  "fixed-rate exponent 0", this DIFF would vanish.
- **R1 SGD `w`:** table `0`/`0`; prose explains it as the stable rule with first gradient-driven displacement Θ(n^-1/2).
- **R2 SGD `w`:** `1`/`1`; its stated list carries "sgd sized by its largest gradient" and "broadcast gradient mean at lerp ...
  read at its largest order, an upper bound", quoted neutrally in the cells file.
- **`w` Adam ε:** all `n^-1/2`; R2's stated list has "eps below the trained gradient" (the ε sized at the init gradient falls
  relative to the later gradient), matching R1/R3's prose. Not a DIFF.
- R2's `stated:` / `unresolved:` lists are assumptions, not cells (`unresolved: []` everywhere).

## Table T tag → R2 traced tensor (Table 1 / AdamW block)

| network | tag | expression | R2 traced line |
|---|---|---|---|
| ProbeAct | [t1] | `F.silu(self.a_silu(x))` | `act: a_silu.weight -> silu` |
| ProbeAct | [t2] | `F.gelu(self.a_gelu(x))` | `act: a_gelu.weight -> gelu` |
| ProbeAct | [t3] | `F.relu(self.a_relu(x))` | `act: a_relu.weight -> relu` |
| ProbeAct | [t4] | `torch.tanh(self.a_tanh(x))` | `act: a_tanh.weight -> tanh` |
| ProbeAct | [t5] | sum of the four `b_*` outputs | `add: add_1, b_tanh.weight -> add_2` (the final of three pairwise adds) |
| ProbeMul | [t1] | `g = self.a(x)` | `linear [a.weight]` output `a.weight` |
| ProbeMul | [t2] | `u = self.c(x)` | `linear [c.weight]` output `c.weight` |
| ProbeMul | [t3] | `p = g * u` | `mul: a.weight, c.weight -> mul` |
| ProbeAdd | [t1] | `s = self.a(x) + self.c(x)` | `add: a.weight, c.weight -> add` |
| ProbeLerp | [t1] | `u = self.a(x)` | `linear [a.weight]` output `a.weight` |
| ProbeLerp | [t2] | `v = self.c(x)` | `linear [c.weight]` output `c.weight` |
| ProbeLerp | [t3] | `m = torch.lerp(u, v, self.w)` | `lerp [w]: a.weight, c.weight -> lerp` |

Every tag has a traced tensor (no fused-kernel gaps); all read `1 | n^-1 | 1`. R2's SGD tensor blocks are identical but unused.
Untagged traced lines (`tok.weight`, `b_*` outputs, intermediate `add`/`add_1`, `b.weight`, `out.weight` outputs) are not cells.

## Not convertible / not comparable

None.
