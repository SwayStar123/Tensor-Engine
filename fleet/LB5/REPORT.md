F200-LB5 | DONE | All 29 `unstated premise` rows are one missing member premise (`attained divisors at attn`); stating it certifies 28 (measured); the task's other four premise kinds block 0 rows today and are soundness tightenings

Master bbf02df, strict check of the 8 `cert_whatif` models under Adam (run here: core built, `certificate.check` on
`tools.cert_whatif.emit`): 355 coefficients, certified 71, across overlap 78, depth tying 74, desideratum coverage 57,
depth 38, **unstated premise 29**, credit `init_coherent=#averaged` 5, given 2, other 1. No source edits; design only.
`cert_whatif`'s family search was not run (the family is refused by every what-if); the fix was measured by re-binding
the certificates with the premise stated (`certificate.rebound`). Muon / polar / declared-cap rows: static analysis only.

## What the 29 rows are

All 29 are `attention_block`, solves 0 (`seq`, 14 rows) and 2 (ray `seq:1,width:1`, 15 rows), one rejection:
`call 48: divisor rests on attained divisors at attn, not stated` (`Divisor.forwardTerms` -> `forwardRests` ->
`unstated`). Call 48 is `attend`'s forward (`xs` three unknowns, `reads=scores`). On `seq` the core's replay has no
attainment witness (`rp.attained = false`) and `exactScale` does not decide attend, so `F[attn]` needs the member
premise. The engine never states it: `solve._unattained_divisors` (Python, `locally_attained`) reads attn as attained.
So the premise's statedness is decided by a Python twin the core disagrees with. On `width` (solve 1) nothing is
blocked.

Measured: adding `stated attained divisors at attn` (scoped to attn) to the three certificates gives
`attention_block` unstated premise 29 -> 0, certified 16 -> 44, credit `init_coherent=#averaged` 5 -> 6
(28 certify, 1 moves to the credit family). Strict total 71 -> 99 of 355.

None of the 29 is a rank premise, polar Muon's, a capped-rank gradient or a lookup's forward independence:
- Adam's descriptor is `elementwise` (structure `sign`, `Desc.rank = none`): no row here reads the core's rank cap.
- Lookups of graph inputs are already discharged: `indep` lists `embed` (and every drawn linear) in all three solves.
Those are the todo's open soundness gap (`docs/todo.md` l.308): rows that certify today without the premise.

## Change list

1. **Member premises: the core decides, the engine states the rest (fixes the 29).**
   `Core/Divisor.lean`: `undecidedDivisors c rs ex : List String` = outputs `g.out` in a divisor's cone
   (`divisorPremises`' roots, closed over `g.ins`) with `exactScale = none` and a forward call with
   `!rp.attained || (g.node c).zero`. Exposed as a core op; `certificate.emit` states
   `attained_divisors(t)` for exactly those tensors (scoped `stated ... <op>`), and `Derivation.stated` takes them
   from the same call. `solve._unattained_divisors`' statement role is deleted (no Python twin); its
   `attained_forward` envelopes stay only if another reader needs them. Derivation goldens change where the two
   disagree (at least attention_block: one more stated premise). Same shape for `non_lazy` / `nondegenerate`
   members: `fallback` already requires `statedMember`; the engine states the members `lazyAssessment` /
   `regimeAssessment` fall back on. Derived already and kept: a regime read of a graph input (`regimeScale`:
   `!produced` -> 0) and of a drawn weight (`sigma` at x*).
   Follow-up that removes the statement instead: attend's exact scale along seq (todo "exact scales past attention").
2. **Rank premise in `restsOn` (0 rows today; unsound certification under Muon / SOAP / Shampoo otherwise).**
   `Core/Rank.lean`: `Desc.rankPremise : Desc -> Option String` (flat only: cap none -> `full_rank_gradient`; a
   mono cap or a declared `ExactRank` -> `capped_rank_gradient`; cap one or a read `ExactRank` -> none), generated
   from `calculus.flat_rank_premise` (a `Generated.rankRests` table, not literals). `Cap.exact` gains `read : Bool`
   (descriptor token `exact` / `exact-read`), since `flat_rank_premise` separates them.
   `Core/Cert.lean` `replay`: a call whose taken expression holds `.updateGains .. (.var .rank) ..` with
   `c.coreRank n` adds the reading `update_rank` to `claims` / `used`; `claimRests` maps it to
   `d.rankPremise` (param-scoped: `statedFor` already reads `param_stated` scopes).
3. **Polar Muon.** `Orthogonal.assumes` states `FULL_RANK_GRADIENT` only on the linear branch, so after (2) polar's
   flat rows read the cap with nothing stated. The descriptor (`spectral cap`) does not carry the branch, so the core
   cannot exempt polar, and should not: the flat action reads `rank` whatever the lr does. Engine change: `assumes`
   states the `flat_rank_premise(cap)` whenever the step is flat (theory check needed that
   `EXACT_POLAR_SPECTRUM` does not already imply it: it names r = rank G, not R >= fans). Not run.
4. **Declared cap.** `_rank_source` already forces a descriptor's rank into `update_ranks`; with (2) a declared cap
   requires `capped_rank_gradient` stated for that parameter. The engine states it via `flat_rank_premise`
   (`counted_rank` / `declared_rank` discharge it where counts are declared: emitted as `decided`, and a core fact
   checker for the declared counts is then needed, else it reads `decided premise`).
5. **Forward independence on lookups of graph inputs.** Already derived by `Dependence.independentAt`; add the
   scoped lemma (below) so the discharge is a theorem at graph-input uses, and no `stated` line is needed there.
6. Tests: one plant per new requirement (`tests/plants/`: drop the rank premise under Muon -> `unstated premise`;
   drop `attained divisors at attn` -> the 29 rows), clean case asserting certified verdicts. Delete
   `_unattained_divisors`' statement tests. todo l.303-309 shrink accordingly.

## Lean statements (sorry'd; names as on master where they exist)

```lean
namespace TensorEngine.Core.Structure
/-- The premise a flat row reading the descriptor's rank rests on (`calculus.flat_rank_premise`). -/
def Desc.rankPremise (d : Desc) : Option String :=
  if d.decide != .flat then none else (Generated.rankRests.lookup d.cap.cls)

theorem rankPremise_none_of_not_flat (d : Desc) (h : d.decide ≠ .flat) : d.rankPremise = none := by sorry
end TensorEngine.Core.Structure

namespace TensorEngine.Core.Cert
/-- A replay that reads the core's rank for a flat step rests on its rank premise. -/
theorem restsOn_rank (c : Cert) (rs : List Replay) (k : Nat) (rp : Replayed) (n p : String) (d : Structure.Desc)
    (pass : Pass) (hk : rs[k]? = some (.ok rp)) (hparam : (c.ops[rp.op]?).bind (·.param) = some n)
    (hxf : c.xfOf n = some d) (hcore : c.coreRank n = true) (hread : "update_rank" ∈ rp.used)
    (hp : d.rankPremise = some p) :
    ("update_rank", p) ∈ restsOn c rp.op pass rp.used := by sorry

/-- No premise is discharged for the rank reading: it is stated or the row is refused. -/
theorem unstated_rank (c : Cert) (op : Nat) (p : String) (rests : List (String × String))
    (hmem : ("update_rank", p) ∈ rests) (hok : unstated c op rests = none) :
    c.statedFor (((c.ops[op]?).map (·.out)).getD "") p = true ∧ (c.decided.lookup p).isNone = true := by sorry

/-- An unattained forward scale the core does not decide rests on its member premise. -/
theorem forwardRests_divisor (c : Cert) (g : GOp) (rp : Replayed)
    (h : (!rp.attained || (g.node c).zero) = true)
    (hnd : c.discharged rp.op (memberName "divisor" g.out) = false)
    (hout : (c.ops[rp.op]?).map (·.out) = some g.out) :
    ("divisor", memberName "divisor" g.out) ∈ forwardRests c g rp := by sorry

/-- The engine states exactly what the core cannot decide: with each `undecidedDivisors` member stated and not
    decided, no forward scale is refused as an unstated divisor premise. -/
theorem forwardTerms_no_unstated_divisor (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (j : Nat)
    (g : GOp) (hg : c.ops[j]? = some g)
    (hst : ∀ t ∈ undecidedDivisors c rs ex, statedMember c (memberName "divisor" t) = true) (e : Rejection)
    (herr : forwardTerms c rs j g = .error e) :
    ¬ (e.family = "unstated premise" ∧ ∃ k, e.text = s!"call {k}: divisor rests on {memberName "divisor" g.out}, not stated") := by sorry
end TensorEngine.Core.Cert

namespace TensorEngine.Core.Dependence
/-- Scoped decider: a drawn weight read at graph inputs only is forward independent. -/
theorem independentAt_graph_inputs (ns : List Node) (cs : List Carry) (j : Nat) (n : Node) (p : String)
    (hj : ns[j]? = some n) (hp : n.param = some p) (hwf : wellFormed ns cs = true)
    (hdraw : ∀ m ∈ ns, m.param = some p → m.draw = true ∧ m.zero = false)
    (hin : ∀ t ∈ n.ins, ∀ m ∈ ns, m.out ≠ t)
    (hdep : (dependents ns cs p).isSome = true) (hz : (zeros ns cs).isSome = true) :
    independentAt ns (analyse ns cs) j = true := by sorry
end TensorEngine.Core.Dependence
```

`forwardRests_divisor` and `independentAt_graph_inputs` are stated against master's definitions;
`restsOn_rank`, `unstated_rank` (true of master's `unstated` for any pair), `forwardTerms_no_unstated_divisor` need
change (1)/(2)'s definitions (`update_rank` reading, `Cap.cls`, `Generated.rankRests`, `undecidedDivisors`). None was
compiled.

## Rows fixed

- Change 1: the 29 leave the family; 28 certify, `attention_block` solve 2's remaining one ends in
  `credit init_coherent=#averaged` (measured with the premise stated by hand; the proposed core op itself not built).
- Changes 2-5: 0 of the 29; they make currently-certifiable flat rows require a stated premise (not measured: no
  Muon / polar / declared-cap certificate was run).

## Open

- Which side is right on attn's seq attainment (engine `locally_attained` vs the core's missing witness) is not
  resolved; stating is the conservative reading.
- Fresh-VM note: `tools/build_core.py` needs `apt-get update && apt-get install libgmp-dev libuv1-dev cmake g++`.
