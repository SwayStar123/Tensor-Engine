# F200-G08: breaking the '@' path-law calculus

**Verdict: survives only with a restriction that excludes the engine's operating point.** As a calculus of O(1)
constants it fails; what survives is the homogeneity degree of an output in constants that rescale every tied term
alike (the abc-symmetries).

Proposal as read: add an axis '@' whose coordinate is β = log c, of rate 0 against every size; solve the exponent LP
with β in the right-hand side; the finitely many dual vertices are the "law" (output constant as a monomial in the
input constants, per piece). Master bbf02df. Script: `python -m fleet.G08.path_law_breaks --engine` (exact
`Fraction`s; output in `output.txt`, all 14 checks hold).

## Failures

**B (fatal). A tie is a sum, and a sum's law has infinitely many pieces.** `Mono.max` is "the scale of a sum of the
two: their max on every ray" (`exponents.py:382`). That is exact to Θ(1), and Θ(1) is the whole of a constant.
LP: min y, y ≥ ρ + β₁, y ≥ ρ + β₂. Dual vertices (1,0), (0,1): law slope in c₁ ∈ {0, 1}. The true n(c₁ + c₂) has
slope c₁/(c₁ + c₂) = 1/2, 2/3, ..., 40/41 at c₁ = 1..40, c₂ = 1: 40 distinct values, none in the dual's set; at
c₁ = c₂ = 1 the constant is 2, the LP says 1. Same for a CLT sum (c₁²/(c₁² + c₂²)) and Adam's g/(|g| + ε)
(ε/(g + ε)). Engine sites that are tropical sums: the damped root `root.max((eps + terms) / 2)` (`calculus.py:579`),
the stream's `mono_max([x, branch])` (`primitives/residual.py:105`), the decay ratio `(mu - sigma).min(ONE)`
(`calculus.py:326`, standing for r*² = step²/(1 − a²)). Ties are not a corner case: maximal update saturates its
rows, so the solved point sits on them. The parametric LP itself stays finite; it is the law it returns that is wrong.
Exact only where every tied row has the same β-gradient (checked: c₁ = c₂ = c gives slope 1 on every optimal dual).

**A (fixable). β is signed; the engine's cones are nonnegative.** `_cone_family` (`solve.py:7508`) reads a family
linearly off the unit rays of `comp` after testing `interior == sum(faces)`. Hand model of that test on
x ≤ ρ/2, x ≤ ρ/2 + β: faces (1/2, 0), interior 1/2, test passes, family x = ρ/2. At β = −1 (c < 1) the LP gives −1/2.
Splitting β = β⁺ − β⁻ makes the same test refuse (faces 1/2, 0, −1; interior 1/2). On the shipped `Mono`:
`max(n, n/@) = n` and `(n/@).le(n)` is True, i.e. `le`, `witness`, `_violation` quantify over nonnegative rays only
("reciprocals of values below 1").

**C (no consistent rate). Rate 0 erases real pieces; a positive rate changes answers.** y = max(n^½ c₁, c₂): pieces
in θ = β₂/ρ break at θ = ½, so rate 0 keeps piece 1 only. With c₂ = 8, n = 16: 4 < 8, crossover n* = 64; the base
build is on the erased piece. This is what `crossover.py` exists for, and it reads such constants at 1 as a stated
convention (`UNIT_CROSSOVER_CONSTANT`). Treating '@' as an ordinary axis instead is not invariant either: on the
shipped code `@.strictly_below(n)` is False and `max(n, n@) = @ n`, so every tie gains a piece and
`witness(growth, ONE)` in `_cone_exclusion` would gain the pure-'@' ray.

## Restriction under which it holds

Signed β (2 half-axes per constant), rows whose leading monomial is strictly dominant or whose tied rows share one
β-gradient, primitives homogeneous in the constant (no ε, saturation, softmax, quadrature gains), sizes past every
crossover. Then the law is the dominant monomial, which the abc-symmetry already gives.

## Not done

`_cone_family` was modelled by hand, not run with an '@' axis through `derive`; `defn/` was listed, not read. The
"law = optimal dual's β-part" reading is mine; the task text did not fix it.
