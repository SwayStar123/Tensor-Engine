F200-LB4 | DONE | all 57 rows are one link (gpt's attention residual add); decider + lemmas stated; with it the 57 move to `decided premise` (same root), both accepted certify 57/57

Built and run on master bbf02df (cloud VM, verified core compiled): `cert_whatif --strict` gives 355 coefficients,
71 certified, 57 desideratum coverage. Nothing in the tree was edited; no Lean was built beyond the core package.

## What the 57 rows are (measured, not static)

All 57 are `gpt` (one solve), one rejection text:
`ln2_0's non-lazy row: the non-lazy desideratum covers ln2_0 through call 109 without exact divisor inputs`.
Call 109 is `ln2_0`'s shared delta; it divides by `F[res_attn0]`, and `res_attn0 = add(embed, b_o0)` has no exact scale.
Dump of `Cert.exacts` on the emitted certificate (a `lake env lean --run` script over `Core.Chain`):

- `embed` (wte + wpe): exact, 2 forms `{sigma[wte], sigma[wpe]}`. The norm over it (`ln1_0`) is exact. This shape
  already works: `exactOf`'s uncorrelated-sum branch.
- every op up to `b_o0` is exact, attention included (`coreAverage = some true`), biases by `GOp.passes`.
- `res_attn0`: `addends = true`, `uncorrelatedSum = true`, both inputs exact, yet `none`; every later op is `none`.

Cause: `exactOf` replays `add_forward` and asks `unstated` for its `orthogonal addends` premise. `Cert.discharged`
shows it only through `Cert.orthogonal`, which requires `g.out` outside `Dependence.zeros` (the closure of zero-init
parameters). `ln1_b0`'s bias is zero at init, so everything after it is in the closure. `c.uncorr` (the bit `exactOf`
already trusts against cancellation) has no such guard. The two disagree at every add below a zero-init bias.

The other shapes the task lists (a bias's unattained trained forward term, inherited-only and carried terms,
`mul`'s partial `Ashared`) block no coefficient on the eight models at this head: no row reaches `noChange` or
`uncovered` as a first blocker. The bias shape is the next blocker, under `decided premise` (below).

## Decider: exact scale through add = max of terms at the dominant point

An exact scale is an init statement, and at init a zero-init parameter is exactly zero (`GOp.passes` already reads
this). So an uncorrelated sum's exact scale needs no replay and no claim premise:

```lean
/-- An uncorrelated sum's exact scale: its addends' exact forms together (the largest at each point). No replay,
    so no claim premise; a parameter addend only where it is zero at init. -/
def exactAdd (c : Cert) (known : List (String × Exact)) (j : Nat) (g : GOp) : Exact := do
  if !c.uncorrelatedSum j g || g.split || (g.node c).zero || g.stream == some g.out then return none
  if g.param.isSome && !g.paramZero then return none
  let some inputs := (← g.ins.mapM (exactInput known)).mapM id | return none
  pure (some ((inputs.flatMap (·.1)).eraseDups, (inputs.flatMap (·.2)).eraseDups))
```

`exactOf` calls it after the `passes` and `coreAverage` branches and before `inputExacts`; the existing sum case of the
replay branch (`g.addends || terms.length > 1`) then only serves non-add rules and can lose its `g.addends` arm.
"At the dominant point": consumers already evaluate a form list as its largest at `x*` (`regimeAssessment`,
`Divisor.exactScale`), and `lazyData` imposes every choice's rows, so no point is fixed inside the decider.

## Lean statements (text, sorry'd; `Proofs/Core/ExactAdd.lean`)

```lean
/-- Analytic core: pairwise uncorrelated square-integrable addends have RMS² additive, so the sum's scale exponent
    is the largest addend's. -/
theorem rms_sq_sum_of_uncorrelated {ι : Type} [Fintype ι] {Ω : Type} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (X : ι → Ω → ℝ) (hX : ∀ i, MemLp (X i) 2) (h : ∀ i j, i ≠ j → ∫ ω, X i ω * X j ω = 0) :
    ∫ ω, (∑ i, X i ω) ^ 2 = ∑ i, ∫ ω, X i ω ^ 2 := by sorry

/-- Exponent form: if each addend's RMS is Θ(n^{e i}) then the sum's is Θ(n^{max e}). -/
theorem scale_sum_eq_max {ι : Type} [Fintype ι] [Nonempty ι] (r : ι → ℕ → ℝ) (s : ℕ → ℝ) (e : ι → ℚ)
    (hs : ∀ n, s n ^ 2 = ∑ i, r i n ^ 2) (hr : ∀ i, (r i) =Θ[atTop] fun n => (n : ℝ) ^ (e i : ℝ)) (hs0 : ∀ n, 0 ≤ s n) :
    s =Θ[atTop] fun n => (n : ℝ) ^ ((Finset.univ.sup' Finset.univ_nonempty e : ℚ) : ℝ) := by sorry

/-- The bit is an init fact regardless of zero-init parameters upstream: at init a zero parameter is 0, so the
    slice facts (`Slices.facts_sound`) hold of the init tensors without the `Dependence.zeros` guard. -/
theorem uncorrelated_sound_at_init (h : Slices.uncorrelated (analyse ns cs) (facts ns cs (analyse ns cs)) n = true)
    (hn : n ∈ ns) (m : InitModel ns cs) : ∀ i j, i ≠ j → m.cross n i j = 0 := by sorry

/-- Coverage: where `exactAdd` answers, the op's true init scale at any point x is the largest of its forms there,
    given the same of each input (the induction step of `Cert.exacts`). -/
theorem exactAdd_covers (h : exactAdd c known j g = .ok (some (forms, ps))) (hk : ExactsHold c m known x) :
    m.scale g.out x = (forms.map (Exp.eval x)).max? := by sorry

/-- Monotone use: replacing an upper-bound `F` divisor by an exact form list keeps a covered op's non-lazy row implied
    by the true desideratum (what `changeTerms`' refusal at Cert.lean:387 protects). -/
theorem lazyRow_of_exact_divisor (h : exactAdd c known j g = .ok (some (forms, ps))) … : RowImplied c row := by sorry
```

`InitModel`, `ExactsHold`, `m.scale`, `m.cross` do not exist: the third and fourth statements need the semantic model
`Proofs/Core/Slices.lean` already uses (`Inv`), extended with init second moments. The first two are pure Mathlib.

## Rows accepted

- Strict today: 0 of 57.
- Measured what-ifs on the built core: accepting `desideratum coverage` alone certifies 0; every row then stops at
  `call 21: add_forward rests on orthogonal addends, decided by the engine (Cert.moment), and listed stated`
  (`ln1_b0`, the bias's forward row with its trained term: 38 listed LP rows at 19 add/bias calls). Accepting
  `decided premise` alone also certifies 0 (still `ln2_0`). Accepting both certifies **57 / 57**.
- So `exactAdd` alone moves all 57 from `desideratum coverage` to `decided premise`; it certifies them only together
  with a core decision of `orthogonal addends` at ops in the zero closure. That second step is not measured here as a
  code change (no edits): it is inferred from the two what-ifs.

## Open risk for the reviewer

`Cert.orthogonal`'s zero-closure guard is right for the listed forward rows if they are read at trained scales (the
bias's row carries `mu`/`grown` terms: a grown bias is no longer a fresh sign-symmetric draw). Whether the premise as
stated (`assumptions.ORTHOGONAL_ADDENDS`: "at init") may drop the guard there is a theory question, not decided here.
`exactAdd` does not need it: it is init-only. `uncorrelated_sound_at_init` is the statement to referee first.
