# Per-coefficient premise narrowing

Research note (2026-12-25, master bbf02df). Nothing shipped changes. Prototype: `experiments/premise_narrowing.py`.
Not refereed, not formalised.

## Result

- A coefficient's value is its solve's lexicographic maximum. It keeps that value in a world where some premises fail
  iff two things survive there (the squeeze lemma): **(U)** the bounds of every step up to its own, and **(L)** one
  feasible point with those steps' values. Duals give (U) only. Every dual-read rule drops (L).
- **Design 1 is sound with no modelling premise**: charge a coefficient with the reads of every row, every matched
  disjunction and the solve premises of every solve its exponent is solved in, plus its product pins' charges; and
  only when every step up to its own is certified. It is the charge that frees the most without saying how a failed
  premise changes a row. Refining it to the LP's connected components is sound and frees nothing: mlp and transformer
  are one component each (the forward scale variables chain the ops).
- **Design 2 is sound only under a stated perturbation class.** If a failed premise moves only the bounds of the rows
  that read it, the certificate is the prefix's duals plus one absorber per moved row (below). On mlp and transformer
  it frees at most one more premise than design 1.
- What design 1 frees is the premises no row reads: 20 of 32 on mlp, 62 of 86 on transformer. They are read outside
  the LP (gradient scales, eps, rendering), so they stay on the coefficients that read a gradient scale (eps).
- Release: nothing moves today. The strict check certifies 0 of 78 exponents on llama dense, and the replicas'
  chains were not emitted in the time available (numbers below).

## Setting

One solve: rows `a_r · x ≤ b_r`, disjunctions, pins, targets `t_1 … t_m`, feasible set `S`, certified point `x*`.
`z` is the lexmax of a set `T` when `z ∈ T` and, for every `j` and `x ∈ T` agreeing with `z` on `t_1 … t_{j-1}`,
`x_{t_j} ≤ z_{t_j}`. A world is a set `S_w` (the rows as they truly are when some premises fail) with a lexmax `z`.
A charge set `C` for target `t_k` is sound when `z_{t_k} = x*_{t_k}` in every world where the premises of `C` hold.

## The squeeze lemma

For `k ≤ m`, `z_{t_j} = x*_{t_j}` for all `j ≤ k` iff

- (U) for every `j ≤ k` and `x ∈ S_w` agreeing with `x*` on `t_1 … t_{j-1}`: `x_{t_j} ≤ x*_{t_j}`;
- (L) some `x' ∈ S_w` agrees with `x*` on `t_1 … t_k`.

Proof. If: induct on `j`. With `z = x*` on the earlier targets, (U) at `z` gives `z_{t_j} ≤ x*_{t_j}`; `x'` agrees
with `z` there, so the lexmax gives `x*_{t_j} = x'_{t_j} ≤ z_{t_j}`. Only if: (L) with `x' = z`, (U) is the lexmax's
definition. ∎

(U) holds in any world that keeps the rows the duals of steps `1 … k` weigh (and the disjunctions their proofs split
on). (L) is not a statement about duals.

## Why dual-read rules fail

Maximise `W0`, then `W2`.

- Closure (the report's `readsOf`): rows `W2 ≤ 0`, `P: W0 ≤ 0`, `W0 + W2 ≤ 0`. `W2`'s closure is its own step; `P`
  loosened to `W0 ≤ 5` gives `(5, -5)`. (U) fails at `j = 1`: the closure is not the prefix. So a step certified while
  an earlier step of its solve is not (`verdict_none_lexMax`: the closure's sub-order) is a conditional maximum, not
  the lexmax's value.
- Prefix (the duals of every step up to `k`): rows `W0 ≤ 0`, `W2 ≤ 0`, `P: W0 + W2 ≤ 1`. No dual weighs `P`; `P`
  tightened to `≤ -1` gives `(0, -1)`. (U) holds, (L) fails for `W2`.

The prefix rule is sound exactly when a failed premise can only loosen or remove its rows (`x' = x*`). A CLT bound
that becomes an LLN bound tightens its row, so that class is not the engine's.

## Design 1 (no class)

If the charge holds every row's reads, the solve premises and the pins' charges, then `S_w = S` whenever the charge
holds, and `x*` is its lexmax by the checked certificate (`checkP_sound` on the full order). Necessity without a class:
if a row `d` reading an uncharged premise may be replaced by any constraint on its variables `Y`, the value is kept
iff the lexmax of every slice `{x ∈ K : x_Y = y}` (`K`: the other rows) has it; a connected LP fails this.
A rejected row reads nothing: no premise justifies it, and the certificate already holds with it present or absent
(`lexMaxU_append`).

## Design 2 (bound shifts)

Class: a failed premise moves only the bounds of the rows that read it, by any amounts `δ`. This is a modelling
premise (a claim enters its row as an additive exponent); it is not derived here.

An **absorber** of row `d` for step `k` is a direction `u` with `a_d · u < 0`, `a_r · u ≤ 0` for every other row and
for the alternative `x*` satisfies of every disjunction, and `u = 0` on the pins and `t_1 … t_k`.

Theorem. Let `D` be the rows reading a premise outside `C`. If the duals of steps `1 … k` weigh no row of `D` and
each `d ∈ D` has an absorber `u_d` for `k`, then every shifted world with a lexmax has `z = x*` on `t_1 … t_k`.

Proof. (U): the duals read unshifted rows. (L): `x' = x* + Σ_{δ_d < 0} (δ_d / a_d · u_d) u_d`. A row outside `D` and
a loosened row only fall; a tightened `d` falls by at least `|δ_d|` from its own term and no other term raises it;
the pins and `t_1 … t_k` do not move. Squeeze. ∎

So `C(k) = reads of steps 1 … k ∪ reads of every row with no absorber for k`. It is sufficient, not exact: the exact
criterion is a multiparametric lexicographic LP (`pl_scales_parametric_lp.md`). In the prefix counterexample `P` has
the absorber `(0, -1)` for `W0` and none for `W2`.

## Lean sketch

```lean
def IsLexMax (S : Set (ℕ → ℝ)) (order : List ℕ) (z : ℕ → ℝ) : Prop :=
  z ∈ S ∧ ∀ (j : ℕ) (hj : j < order.length), ∀ x ∈ S,
    (∀ i ∈ order.take j, x i = z i) → x order[j] ≤ z order[j]

theorem lexMax_squeeze {S order z xs} {k : ℕ} (hk : k ≤ order.length) (hz : IsLexMax S order z)
    (hU : ∀ (j : ℕ) (hj : j < k), ∀ x ∈ S, (∀ i ∈ order.take j, x i = xs i) → x order[j] ≤ xs order[j])
    (hL : ∃ x' ∈ S, ∀ i ∈ order.take k, x' i = xs i) :
    ∀ i ∈ order.take k, z i = xs i

-- design 1 (Core/Cert.lean): one more report field per solve
def solveReads (c : Cert) (rs : List Replay) (solve : List Source) (ds := splitsOf c rs) : Read :=
  readsFrom c rs solve (List.range c.lp.rows.length) (List.range ds.length)
-- a step reports it only if every step up to it is certified; soundness is `checkP_sound` on the full order

-- design 2 (Core/Verdict.lean)
def absorbs (rows selected : List Row) (fixed : List Nat) (d : Nat) (u : Nat → Rat) : Bool :=
  decide (eval (row rows d).form u < 0) &&
    (rows.zipIdx.all fun (r, i) => i == d || decide (eval r.form u ≤ 0)) &&
    selected.all (fun r => decide (eval r.form u ≤ 0)) && fixed.all (u · == 0)

def narrowOk (c : Cert) (ds : List (List Row)) (selected : List Row) (moved : List Nat)
    (us : List (Nat × (Nat → Rat))) (k : Nat) : Bool :=
  (List.range (k + 1)).all (fun j => (c.proofAt j).isNone && (c.stepRows ds j).all (!moved.contains ·)) &&
    moved.all fun d => (us.lookup d).any (absorbs c.lp.rows selected (c.lp.pins ++ c.lp.order.take (k + 1)) d)

theorem narrowOk_sound (h : narrowOk c ds selected moved us k = true) (hc : check c.lp = true)
    (hsel : ∀ alts ∈ ds, ∃ r ∈ alts, r ∈ selected ∧ Feasible [r] xs) (δ : ℕ → ℝ)
    (hδ : ∀ i ∉ moved, δ i = 0)
    (hz : IsLexMax {x | Feasible (shifted c.lp.rows δ) x ∧ DisjOk ds x ∧ ∀ p ∈ c.lp.pins, x p = xs p}
      c.lp.order z) :
    ∀ i ∈ c.lp.order.take (k + 1), z i = xs i
```

`moved`: the rows whose `checkRow` reads hold a premise outside the charge. Absorbers are untrusted data in the
certificate, found by an LP and checked by sign.

## Prototype numbers

Adam. A row's reads: the premises whose knock rejects it. `solve` = design 1, `shift` = design 2, `closure` = today's
report (unsound for the value), `prefix` = loosen-only.

| model | stated | read by a row | exponents certified | closure | prefix | shift | solve |
|---|---:|---:|---:|---:|---:|---:|---:|
| mlp | 32 | 12 | 9 / 9 | 9.4 | 10.3 | 12.0 | 12.0 |
| transformer | 86 | 24 | 40 / 40 | 23.3 | 23.9 | 24.0 | 24.0 |

Columns 5-8: mean premises charged per solved exponent. Without the alternatives' reads `shift` would be 11.7 and
23.9. On mlp the absorber test is tight row by row: of 233 (row, step) pairs with no absorber, a unit shift of the
row moves the step's prefix in all 233; 360 random shifts of the absorbed rows moved no prefix value.

| model | coefficients | sigma / mu only | gradient (eps) | no exponent | today | design 1 |
|---|---:|---:|---:|---:|---|---|
| mlp | 39 | 15 | 6 | 18 | 34 each | 15 at 14 (12 + 2 rendering), 6 at 34 |
| transformer | 133 | 57 | 19 | 57 | 88 each | 57 at 26 (24 + 2 rendering), 19 at 88 |

Release models (`tools/formalization_map.release_rules`: 1,253 coefficients, not 3,858; the other count's source was
not found):

| model | coefficients | sigma / mu only | gradient (eps) | no exponent | stated | exponents certified |
|---|---:|---:|---:|---:|---:|---|
| llama dense | 273 | 117 | 39 | 117 | 185 | 0 / 78 |
| deepseek_v41 | 565 | 229 | 83 | 253 | 440 | emission not finished |
| kimi_k3 | 415 | 171 | 53 | 191 | 248 | emission not finished |

- llama dense: 900 of 969 rows justified, no step certified; first blocker `across overlap` on all 78, then
  `update attained`, then `other`, which no what-if accepts. Every rule here needs certified steps, so **no release
  coefficient moves today** on it. Ceiling once its steps certify: its 117 sigma / mu coefficients.
- The replicas' certificate emission (`certificate.graph_lines`, once per solve) did not finish on 4 cores: deepseek_v41
  over 48 min inside its first solve's, kimi_k3 about 15 min per solve. Ceiling: 229 and 171 coefficients.
- So the release count is bounded by 517 of 1,253 (the sigma / mu coefficients) and is 0 on the one chain checked;
  the 175 eps coefficients need the gradient scale certified first (todo: `backward` / `param_activation` are never
  replayed).


On mlp and transformer the coefficients that read only sigma or mu (init_std, lr, weight_decay) move to the
smaller set. eps reads a gradient
scale, no solved exponent: it keeps the whole list. multiplier and the betas read no exponent; the prototype leaves
them only the rendering's premises, which is not proved here. No coefficient reaches derived: every solve reads some
premise.

## Limits

- The knock sees a disjunction's reads only through changed verdicts or reads; `solveReads` would give them exactly.
- Design 1 rests on the certificate's trusted boundary (`derivation_certificates.md`): a premise read only by a
  trusted Python analysis of the bound lines is not seen.
- Rendering premises (`Rule.assumes`) and `Derivation.param_stated` are still charged to every coefficient.
