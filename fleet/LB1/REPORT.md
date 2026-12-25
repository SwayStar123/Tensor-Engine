F200-LB1 | DONE | Read-overlap calculus designed; it clears all 4 rejected 'across overlap' rows (78 Llama coefficients' first blocker) but certifies 0 alone: 'update attained' is next for all 78

Master bbf02df, core built (GMP 6.3.0), `tools/cert_whatif.py --strict` run: 355 coefficients, 71 certified; 78 first-blocked
by `across overlap`, all llama-dense, from 4 rows (the 4 attends' forward rows). Accepting the family: 0 newly certified,
all 78 then stop at `update attained`. The calculus drops the head-split reshape, GQA expand, QK-norm and RoPE refusals
structurally; P36's exponent under QK-norm and RoPE is a claim-level premise that stays open (section 5). No source edits.

# Read-overlap calculus (design)

## 1. Why the rows are rejected (measured)

`Var.decided` (`Core/Linear.lean:252`) charges `acrossOverlap` unless `Overlap.decide` returns a decision, i.e. unless
`Overlap.shared` matches: softmax rows of `queries . keys` of two maps **directly** over one norm, values a third map.
Carries between come from `defn/queries.carries` (Python, role letters). Chains behind each Llama attend
(`ov` tokens, `_` = undeclared):

    q: rope[_]   <- norm[N:1] <- reshape[_] <- linear[M] (wq) <- norm[N:0] <- H
    k: expand[_] <- rope[_] <- norm[N:1] <- reshape[_] <- linear[M] (wk) <- norm[N:0] <- H
    v: expand[_] <- reshape[_] <- linear[M] (wv) <- norm[N:0] <- H

Four refusals, none about correlation: the head-split reshape (a `radix` index action), the GQA expand (a `gather`),
the per-head QK norm between map and scores, and RoPE. `deep_transformer` has the same QK-norm shape (decided: None)
but its rule does not read the overlap variable there (0 rows). `transformer`, `gpt`, `attention_block`: decided today.

## 2. The calculus

A **read** of tensor `t` is its dependence on fresh draws and a source, composed from each op's term indices
(`Core/Term.lean:361`, `indices := ls.map fun l => (l, substitute h.indices l (e.action l))`):

    structure Read where
      source : String                      -- the tensor reached once the draws are stripped
      draws  : List (String × Indices)     -- each fresh draw the read is odd in, with the entries it indexes
      index  : Indices                     -- t's labels as TermIndex.Expr over the source's labels
      value  : List Value                  -- value-level steps: radial (positive rescale), isometry (orthogonal mix)

Per op, one rule (no roles): compose `index` with the op's `Action`s (`TermIndex.substitute`); a parametrised op whose
output is odd in its parameter slot (`Dependence.Node.odd`) and whose draw is `Analysis.fresh` adds the draw; a norm
adds `radial` over its axes; an orthogonal per-position mix adds `isometry`. `Expr.unknown` anywhere gives top.

Entries of one draw, decided on the composed index expressions:

    def apartIdx : Expr → Expr → Bool     -- images provably disjoint
      pick k / pick k' (k ≠ k'); slice ranges disjoint; gather id lists disjoint; part of one radix, i ≠ j;
      apply l a e / apply l a e' with a injective (copy, earlier, roll, slice, part, radix, distinct-id gather) → recurse

    inductive Verdict | apart (draw : String) | meet (source : String) (rel : Indices) | top

    def overlapOf (a : Analysis) (r s : Read) : Verdict :=
      1. some draw d in exactly one of r.draws, s.draws, the other side `a.fresh` of d  → apart d   (sign flip)
      2. a shared draw d whose entry indices are apartIdx on some axis                 → apart d   (distinct iid entries)
      3. r.source == s.source, no unknown                                              → meet source (r.index vs s.index)
      4. otherwise                                                                     → top

`radial` and `isometry` never change a verdict: both commute with the sign flip (odd stays odd, even stays even).
Reindexing (reshape, expand, roll, slice) changes only `index`.

`Overlap.shared` becomes an instance, the role pattern deleted: for average `o` with reads `q`, `k` (the pairwise
contraction's operands) and `v`: `overlapOf` is `apart` for all three pairs, the three `meet` on one normed source `H`
through position labels only (`rel` relates no feature label), and `over` is the size of the draws' contracted axes.
`pairShared`, `lookupBuilt`, `ledBy` read the same `Read` (their `mapBehind` / `normBehind` walks go).
`defn/queries.carries` and the `ov` field go with it (verified core, single source): the core reads the term lines.

## 3. Lean statements (sorry'd)

    /-- The decision: reads built from the bound graph's term indices, compared pairwise. -/
    def Overlap.readOf (a : Analysis) (ops : List Op) (cs : List Carry) (t : String) : Option Read := sorry
    def Overlap.overlapOf (a : Analysis) (r s : Read) : Verdict := sorry

    /-- Structural: every draw and index in a read is in the bound graph (extends `Proofs/Core/Overlap.lean`). -/
    theorem readOf_present (h : readOf a ops cs t = some r) :
        (∀ d ∈ r.draws, ∃ o ∈ ops, o.node.param = some d.1 ∧ a.fresh o.node d.1 = true) ∧
        Reaches ops cs r.source t := sorry

## 4. Soundness statement

    /-- No overlap decided: the two contributions are uncorrelated under the draw facts. `Model` realises the graph;
        `DrawFacts` are `Core/Dependence.lean`'s trusted ones: fresh draws are independent of each other and the data,
        with a law symmetric under negation and iid over entries. -/
    theorem overlapOf_apart_uncorrelated (M : Model ops cs) (hd : DrawFacts M)
        (hr : readOf a ops cs t = some r) (hs : readOf a ops cs u = some s)
        (h : overlapOf a r s = .apart d) (i : M.Index t) (j : M.Index u)
        (hi : Integrable (fun ω => M.value t ω i * M.value u ω j) M.μ) :
        ∫ ω, M.value t ω i * M.value u ω j ∂M.μ = 0 := sorry

Proof sketch. Case 1: `t` is odd in `d` (induction over the path, each op's `odd` slot; radial and isometry preserve
it), `u` does not depend on `d` (`Proofs/Core/Dependence.lean`'s invariance to changing a draw), `d ↦ -d` preserves
the measure: the integral equals its negative. Case 2: condition on everything but the two disjoint entry sets, which
are independent and zero-mean. The theorem is about second moments only; it does not claim independence.

    /-- The instance P36 reads: scores and values meet only through H across positions. -/
    theorem shared_meets_across (h : shared a ops cs o = some s) :
        ∀ p ∈ [(q, k), (q, v), (k, v)], ∃ d, overlapOf a p.1 p.2 = .apart d := sorry

## 5. What it accepts, and what stays open

- Accepts (structurally): the 4 rejected llama-dense rows, and `deep_transformer`'s attends (no row there).
  Effect: 78 coefficients lose `across overlap` as first blocker; none certifies, `update attained` blocks all 78.
- Not covered by the soundness statement: that the value read is P^1/2 of H's Gram. That is P36's law
  (`claims.attention_score_scale_moment`), already trusted. Under QK-norm the scores are not Gaussian given H, and
  under RoPE the score covariance carries tr(R_Δ^T R_Δ')/d, at most the unrotated one: an upper bound, exact only for
  equal offsets. The claim's premises must be restated for radial and isometry steps before those rows are credited;
  until then `readOf` should refuse a read whose `value` is non-empty on the scores side, which leaves the 4 Llama rows
  rejected for a stated reason (reshape and expand alone are not enough: every Llama attend has QK-norm and RoPE).
- Llama's `overlap` value stays none either way: block 0's source is `linear[_]` over `tok.weight` (no lookup carry),
  later blocks a sum of a lookup and maps. The rule then takes the absent-overlap arm.
- `expand` copies positions/groups: `meet` must report the copy (a `gather` with repeated ids) so the counts
  (`ovs`) are read after the copy; not designed in detail.

## 6. Reproduce

    apt-get update && apt-get install -y libgmp-dev libuv1-dev && pip install -e '.[torch,dev]'
    python tools/build_core.py && python -m tools.cert_whatif --strict

Strict output: `across overlap` 78, `depth tying` 74, certified 71, `desideratum coverage` 57, `depth` 38,
`unstated premise` 29, `credit init_coherent=#averaged` 5, given 2, other 1.
