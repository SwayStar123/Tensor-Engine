# engine_change: the width-certificate premise that replaces `KAPPA_PARTICLE_BIAS` (target 4)

Files (prototype, not merged; imports the shipped `tensor_engine` read-only):
`/home/user/Tensor-Engine/results/pro_answers/HARD_kappa_certificate.d/engine_change/`
- `width_certificate.py`: the patch-ready module (in the PR: `tensor_engine/tp/width.py`).
- `test_width_certificate.py`: 48 tests (negative controls included), runnable alone.
- `engine_change.diff`: unified diff against master `36fae2e` (applies: `git apply --check` passes) for
  `tensor_engine/assumptions.py` (+35/-), `tensor_engine/tp/kappa.py` (229 lines changed, net -), `tensor_engine/cross_arch.py`
  (its caller; 42 lines changed) and the new `tensor_engine/tp/width.py`. Built from a scratch copy of `tensor_engine/` and
  smoke-run there (below); the checkout was not modified.
- `pytest.log`: the run's summary line.

Labels: **proved** = the formula is a theorem of `abstract` (cited) and the code evaluates it; **numerical** = a
test's evaluation; **design** = a choice.

## 1. Design

### 1.1 The premise object: a certificate per mean, one small rule each (design; formulas proved in `abstract`)

A certificate is a frozen dataclass with `source` (the derivation that supplies it) and five members:
`nodes` (how many of the finest covered widths its rule reads), `covers(w)` (the widths its premise speaks about),
`contrasts(t)` (the linear contrasts of node means its identified set reads, on the rule's window, t = 1/w),
`bounds(t, c)` (the identified set of L given exact contrast values c), `checks(t)` (linear contrasts over all
covered widths with the range the premise forces: its observable consequences), and `premise()` (its `Stated`).
Nothing else; no kind is special-cased in the engine function. `None` (no certificate) refuses.

| kind | premise (derived input) | rule / identified set | checks (refutation) | source |
|---|---|---|---|---|
| `Remainder(M, min_width)` | X = L + c1/w + c2/w^2 + r, \|r(w)\| <= M/w^3 at covered widths | T ± M Σ\|a_i\| t_i^3 (= 5M/V^3 at V/2, V, 2V) | every 4-width window: \|[t_0..t_3]X\| <= M Σ\|d_i\| t_i^3 (exact consistency of the nodewise premise) | P411; abstract A.1 |
| `Derivative(k, lower, upper, min_width)` | lower <= F^(k) <= upper on t <= 1/min_width | T_k - L = (-1)^(k+1) F^(k)(ξ) Π t_i / k!: exact identified set (k = 1, 2, 3, 4 alike) | every (k+1)-window: [t_0..t_k]F ∈ [lower, upper]/k! | A1, A4's sound radius, A3 |
| `Majorant(C, width)` | 1/w series converges for \|w\| > width, \|c_m\| <= C width^m (m >= 3) | T ± C Π t_i/(R - t_i), R = 1/width; covers w > width only | 4-window: \|[t_0..t_3]F\| <= C R / Π(R - t_i) | A5 (sharp) |
| `Signs(((j, s_j), ...), min_width)` | sign F^(j) = s_j | T_j - L has sign (-1)^(j+1) s_j; bracket = intersection; one-sided → refused | every (j+1)-window: sign of [..]F = s_j (already at 3 widths for j = 2) | A7 |
| `CurvatureVariation(sign, kappa, min_width)` | F'' of one sign, sup/inf <= kappa | L - Q1 ∈ (D0/3)[l(κ), u(κ)] (sharp; dyadic nodes only, else ValueError) | every 3-window: sign·DD2 >= 0; every ordered pair: sign·(κ DD2_a - DD2_b) >= 0 | B1 |
| `Exact(min_width)` | mean width-independent (e.g. a proved constant) | finest node value | every pair of adjacent widths: change = 0 | — |
| `Limit(lower, upper)` | limit derived directly (limit-direct, C.2 / forward_dense F3, F10) | [lower, upper]; reads no width | none | C3, forward_dense |

`l(κ), u(κ)` are computed from B1's closed forms by a bounded 1-D optimisation (values reproduce abstract's table:
κ = 2 → [0.56873, 1.73205]). Each certificate's `premise()` is a `Stated` built by `width_certificate(claim, source)`,
so `FirstStep.stated` reports exactly the claim, its covered widths and where it came from.

### 1.2 The engine function `bounded(rows, widths, certificate, tail, slack=None)` (A.7: proved)

Inputs and nothing else: the paired replica matrix of one mean (R x n, one row per replica, columns = widths,
already step-extrapolated), the widths (V/2, V, 2V, optionally a 4th), the certificate, the per-side miss `tail`
(engine: `TAIL` = 0.00135), and optional per-width deterministic slack (the engine passes each width's removed h^2
step term bounded by `_step_bound`).
1. No certificate → refuse. Covered widths fewer than `nodes` → refuse.
2. Rule window = the `nodes` finest covered widths. Contrasts and checks are linear weight vectors over the widths.
3. **Paired contrasts**: each contrast's se is the std of the per-replica contrast rows / sqrt(R) (not the sum of
   per-width radii; the test asserts the paired radius is smaller when replicas share draws across widths). One
   Student-t quantile z = t_{R-1}(1 - tail/m), m = number of contrasts + checks (Bonferroni split of the mean's
   two-sided miss 2·tail); box radius = z·se + Σ|w_i| slack_i.
4. Checks: refused when a check's box interval misses its forced range entirely (a sound refutation: false alarm
   <= the miss).
5. Interval = min/max of `bounds` over the 2^m corners of the contrast box. Exact for every kind above (each
   endpoint is linear, or a min/max of linear functions, of the contrasts: abstract A.7's corner rule).
6. Reported **value** = the centre of the identified set at the observed contrast means (design). For the symmetric
   kinds this is T = X(V/2)/3 - 2X(V) + 8X(2V)/3 (map F2: master reports X(2V) and uses T only in the error term;
   PR #435 reports a finite-2V estimate; here the value is the certified set's centre, T when the certificate is
   symmetric, the bias-corrected centre when it is signed).
7. One-sided or crossing bounds → refuse. A wide interval is reported, never refused (the quarter-octave gate is
   arm (d)'s).

### 1.3 kappa and the paired ratio: the box projection (proved: monotone map)

`ratio(numerators, denominators)` takes per-mean `Bounded`s, refuses unless every lower endpoint > 0, and returns
[Π L_num/Π U_den, Π U_num/Π L_den] (for kappa_g/kappa_h: [L_Bg L_Ah/(U_Ag U_Bh), U_Bg U_Ah/(L_Ag L_Bh)]),
value Π v_num/Π v_den, coverage by the union bound (miss = Σ). kappa = `ratio((b,), (a,))`.
Why per mean and not the three-point rule on the ratio itself: every certificate the derivations supply bounds a
**mean** (an expectation of a particle functional: forward_dense Theorem C, forward_hybrid §7, sol's Taylor route);
the ratio's width function has derivatives that mix all four means' derivatives divided by powers of the
denominators, so a constant for it would need lower bounds on the denominators at every unobserved width — not
derived anywhere. The box projection is exact for positive intervals and needs no delta method (master's O(1/R)
delta-method bias term and its Fieller-style refusals disappear). Cost: the cross-model common-random-number pairing
of master's `ratio` is not used (each mean is certified on its own model's replicas); a joint paired contrast for
the ratio would need a certificate for the ratio, which is exactly what is not derived.

## 2. The Stated text (replaces `KAPPA_PARTICLE_BIAS`, assumptions.py:691-701)

`KAPPA_PARTICLE_BIAS` is deleted. Its role is taken by a factory next to `buffer_law`, one `Stated` per supplied
certificate:

```python
def width_certificate(claim: str, source: str) -> Stated:
    """The premise of a mean's width certificate (`tp.width`): ``claim`` about its width function, from ``source``."""
    return Stated("width certificate", f"`tp.width`: a mean's width limit lies in the identified set of its "
                  f"certificate, {claim} ({source}); the widths only refute it. The set is exact for exact means and "
                  "widened to the sampling box of the contrasts it reads (`KAPPA_SAMPLING_NORMAL`). Supplied, not "
                  "inferred from the widths.")
```

What is derived: the identified sets, the refutation ranges and the box projection (theorems of `abstract`
A1, A3, A5, A7, B1, A.7). What stays assumed: the certificate's claim itself (its truth is its source's
derivation), and sampling normality, `KAPPA_SAMPLING_NORMAL`, reworded to the paired contrasts (diff):
"each paired contrast of the replica means of a and b over the widths that a width certificate reads (`tp.width`)
is within a Student-t quantile (two-sided 0.27% split over the contrasts) times its standard error of its
expectation, as if the replicas were normal. [rest unchanged]". `KAPPA_STEP_EXPANSION` is reworded to the per-mean,
per-width step series (its paired-ratio clause goes: the ratio is no longer stepped). `KAPPA_AT_INIT` cites
`FirstStep.kappa`'s interval instead of `FirstStep.error`. The old premise's "deterministic limit" clause (KDA's
f_down) moves to `kappa.py`'s module docstring (it describes what kappa averages, not a width premise;
forward_hybrid R2: vacuous for the forward-only roles).

## 3. Refusal conditions (exact messages, from `width_certificate.py`)

| condition | message (`Undetermined.reason`) |
|---|---|
| no certificate | `no derived width certificate: three widths do not identify the limit (P411)` (`kappa._group` prefixes `E[a]: ` / `E[b]: `) |
| certificate does not cover the rule's widths | `its certificate covers widths [64, 128]; its rule reads 3 (<premise statement>)` |
| contradicted by the widths (a check's box misses its range) | `its certificate is contradicted by the widths: the order-3 divided difference over widths (16.0, 32.0, 64.0, 128.0) is <x> +- <r>, outside [<lo>, <hi>] (<premise statement>)` (the check's label names the contrast: order-j divided difference, `... against ... (ratio within kappa)`, `change over widths ...`) |
| bounds cross (signs) | `its certificate is contradicted by the widths: its bounds cross (<lo> > <hi>; <premise statement>)` |
| one-sided (signs) | `its certificate bounds the limit on one side only (<premise statement>)` |
| nonpositive mean in a ratio / kappa | `a mean's interval [<lo>, <hi>] does not exclude 0: the ratio's projection needs positive means` |
| interval wider than a tolerance | not a refusal: `Bounded.bounds` is reported |

Unchanged refusals that remain upstream (`_averaged` reworded: a sign-like step on particle averages "is not smooth
in 1/V, as every width certificate presumes"; `_quadratic`; `_step_bound`'s rho^2 >= 3/7; `_doubling`).

## 4. Tests (`test_width_certificate.py`; numerical)

Real run: `OMP_NUM_THREADS=1 python -m pytest results/pro_answers/HARD_kappa_certificate.d/engine_change/test_width_certificate.py -q`
→ **`48 passed in 5.91s`**.

Limits are computed from each test function's formula (numpy `Polynomial` evaluated at t = 0, derivatives by
`deriv`), never hard-coded.
- (i) cubic control F = 1 + ε(x-2)(x-1)(x-1/2), x = V t, ε = 0.2:
  - shipped `tp.kappa._particle` on the three node values (1, 1, 1) (+1e-12 noise) returns a bound < 1e-10
    against a true gap F(2V) - L = 0.2 (asserted: gap > 1e9 × bound) — the old path's negative control fires;
    `bounded(..., None, ...)` refuses with `NO_CERTIFICATE`;
  - with the cubic's own F''' (signed, l = u): the interval collapses to L = 1 - ε exactly (both signs of ε);
    with |F'''| <= M_3 (M_3 = its true value) L sits at an endpoint, the other at 2|ε| (sharp; A1's extremal);
    with M_X = |c3| (r = c3/w^3 exactly) the interval contains L and has width 2·5M/V^3;
  - M_3 a tenth of the truth: three widths report a wrong interval (not covering L: the honest non-identification),
    a 4th width (V/4 or 4V) refutes it by the order-3 divided difference;
  - false signs F'', F''' >= 0 and B1 (κ = 2): at three widths the zero-width bracket {1} (D0 = 0), at 4V refuted
    by the order-2 divided difference.
- (ii) Cauchy majorant, F = 1/(1 - t·pole), pole 24.25 (sol's inverse-Gram toy) and 10: L at the endpoint (sharp),
  half-width = x^3/((1-2x)(1-x)(1-x/2)) (A5); two other class members strictly inside; pole 40 > V/2 refused
  (radius does not exceed the coarsest node).
- (iii) P411's family F_s = 1 + (s - 1) ω(t)/ω(0) (node values (1, 1, 1), limit s), s ∈ {0.2, 0.7, 0.89, 0.91,
  0.97, 1, 1.02, 1.09, 1.11, 1.5, 3}, fixed certificate |F'''| <= that of F_0.9 (members: |s - 1| <= 0.1): at three
  widths the same interval [0.9, 1.1] for every s (covers iff member); with a 4th width (V/4 or 4V) every member is
  covered and every non-member refused, including 0.89 and 1.11 (the Derivative check is tight). For `Remainder` and
  `Majorant` at 4V: members covered; non-members refused exactly when their order-3 check is violated (asserted
  both ways). **Honest gap (numerical):** the nodewise remainder's 4-width consistency range is 45/7 M against the
  interval's 5 M, the majorant's C R/Π_4(R - t_i) against C/Π_3(R - t_i); between them a non-member's data are
  consistent with some member, so it is neither refused nor covered (observed: majorant at s = 0.7). No procedure can
  refuse there; the test asserts precisely "covered, or refused, or not refutable".
- (iv) noisy: quadratic + extremal cubic (F''' = -M, the limit at the bias interval's edge), replicas with a draw
  shared across widths (sd 0.05) plus particle noise 0.05 sqrt(V/w), R = 12, 4000 sets, two-sided miss 5%:
  **103 misses** (nominal <= 200; the binomial p-value of exceeding 5% is asserted > 1e-3). Negative control with
  the sampling radius dropped (tail 1/2, z = 0): 203 of 400 miss (asserted > 30%). The paired-contrast radius is
  below the sum of the three separate radii.
- (v) ratio: four polynomial means with known limits and their true |F'''|: the projection equals
  [L L/(U U), U U/(L L)] and contains B_g A_h/(A_g B_h); miss = 4 × 0.27%; a mean whose interval reaches 0 refuses.
- Others: `Exact` (constant passes, a moving mean refuted by "change over widths"), `Limit` (reads no width),
  `Signs` on 1/(1 - 20t) gives exactly [Q1, T] containing L, F''' >= 0 alone refuses as one-sided, `CurvatureVariation`
  with the derived κ = (1 - 2·20/V)^-3 contains L inside (D0/3)[1/κ, κ] around Q1.

Smoke of the diff (scratch copy of the package, `tests.tp_kappa_helpers.mlp`, SGD, group `W_h`, 8 replicas):
`first_steps` without certificates → `E[a]: no derived width certificate: ...`; with `Remainder(100, 4)` for a and b
→ `FirstStep` with kappa 0.888 in [0.408, 1.489], stated = (kappa limit readout, kappa step expansion, width
certificate, kappa sampling normal); with `Remainder(1e9)` → refused (`a mean's interval [-19073.4, 19073.7] does not
exclude 0`); `kappa.ratio(f, f)` = 1 in [0.274, 3.652].

## 5. What a real PR changes (the diff does the first five)

- `tp/width.py` (new, the module above); `assumptions.py`: `KAPPA_PARTICLE_BIAS` out, `width_certificate` in,
  `KAPPA_SAMPLING_NORMAL` / `KAPPA_STEP_EXPANSION` / `KAPPA_AT_INIT` reworded.
- `kappa._group`: takes `certificates` ({"a": ..., "b": ...}); `_bounded` + `_particle` → `_limit` (per width
  Richardson nodes, each width's step term as slack, then `width.bounded`); kappa = `width.ratio((b,), (a,))`; P115 (92)
  and the delta-method kappa go; `_step` goes. Returns `Undetermined` (no `Unbounded`: the ratio no longer needs a
  refused side's replicas).
- `FirstStep`: `kappa`, `a`, `b` become `width.Bounded` (value, bounds, miss, stated); `se`, `a_se`, `a_error`,
  `b_se`, `b_error`, `bias`, `step_error`, `error` go.
- `kappa.ratio`: four-mean box projection (`width.ratio((B_s, A_t), (A_s, B_t))`); class `Ratio` and `Unbounded` go.
  `first_steps(..., certificates=None)`: per group; absent → refuse.
- `_doubling`: unchanged code (a sampling screen); docstring drops the particle-bias series reference.
- `cross_arch`: `_first_steps`/`architecture_part(..., certificates=(source's, target's))`; `_kappa_ratio` returns
  (value, bounds); `SourceMatch.ratio_se` goes.
- Not in the diff: `experiments/demos/architecture_part.py:_kappa` (reads `first_step.error` → `kappa.bounds`),
  `kappa_check.py`, `kappa_ratios.py` (read `se`, `bias`, `error`, `Unbounded.estimate`), `arm_d` export fields
  ("error" → "bounds"), and where certificates come from: arm (d) needs a per-group table of supplied certificates
  (today only forward_dense's `norm.weight` E[b] = `Limit(0.999419 η² (1 ∓ 0.0033))` qualifies; `out.weight`,
  `tok.weight` and every hybrid mean have none → undetermined, which is the honest state).
- Tests: `tests/test_tp_kappa.py::test_a_ratio_pairs_kappas_unbounded_by_their_own_bounds` (replace by the box
  projection tests), the doubling test's `_doubling_replicas` docstring, every `limit(...)` helper call in
  `tp_kappa_helpers` (must pass certificates; the existing finite-width-vs-limit tests need an `Exact`/`Derivative`
  certificate derived for their toy models, or assert the refusal); `tests/test_demos_dryrun.py:1132`
  (asserts `` `KAPPA_PARTICLE_BIAS` `` in the stale export's route); a conformance-style test file = the prototype's.
- Docs: `docs/formalization_map.md:489` (train-only regeneration), `docs/research/cross_arch_conversion.md:146`,
  `docs/todo.md:32` (open gap 1 becomes "derive certificates"), a `docs/findings_log.md` entry (P410/P411 and the
  cubic control), PROTOCOL.md:284-285 regenerated with the export.

## 6. Open / caveats

- The rule reads the finest `nodes` covered widths; with a 4th width the exact identified set is an LP over all
  widths (A3); the finest window loses <= 3% under M_3 (abstract A.2) but more under the nodewise M_X. Not done.
- Remainder/Majorant refutation is not tight (§4 (iii)); Derivative's is.
- The step slack contains a t-quantile se of the step term (as master's `_step_bound` input does): its miss is not
  inside the Bonferroni budget of `bounded` (one more `TAIL` per width, as on master).
- Bonferroni over contrasts and checks is conservative; a check that cannot fail (e.g. a [-∞, ∞] side) still costs
  budget.
- No derivation in the repo supplies a certificate today; the prototype makes the missing premise an explicit
  refusal instead of an unverifiable Stated.
