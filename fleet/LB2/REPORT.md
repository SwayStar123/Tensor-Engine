F200-LB2 | DONE | Depth tying is decidable from the certificate with no new wire fields: three verdicts (orthogonal / identical / coherent-bound) from `Dependence.Carry` + `GOp.odd`; row counts are static (core not buildable here)

Design only, master bbf02df, no source edits. `cert_whatif --strict` was **not run**: `tools/build_core.py` failed in this VM
(Lean runtime cmake: `Could NOT find GMP >= 6.3.0`), so every acceptance below is a static reading of the rules, not a
measured count. The "~74 rows" figure is the task's; I did not reproduce it.

## What the blocker is

`Core/Linear.lean` charges two reads to "depth tying (Assumptions.depth_tied)": `Flag.depthTied` and `StrVar.depthHow`.
Readers: `fold.summed_forward` (residual forward `Require`), `hyper_residual.DEPTH_BOUND`, and
`SumGains(depth, Str("depth_how"))` in the residual / `depth_push` / hyper delta rules.

- `depthTied = true` selects the coherent row (L): `residual_depth_sums` (2), Cauchy-Schwarz, **no hypothesis**.
- `depthTied = false` selects the CLT row (sqrt L): `residual_depth_bound`, which needs pairwise-uncorrelated
  mean-zero writes (`residual_depth_sums` (3)).
- `depthHow`: own channels read `aligned` when tied else the stated `depthCoherence`; `prop` reads `aligned` when tied
  else `independent` (`Rules/Read.lean`).

So the two directions are not symmetric: coherent is always a sound upper bound; orthogonal is the claim that needs a fact.
But the certificate proves maximality over the recipe's rows, so an unverified `true` cannot be silently accepted
either: it would certify the optimum of a stricter LP than the recipe's.

## Decision procedure (per stream-update op `g`, carry `c` of its stream)

Inputs already in the certificate: `op` lines (`draw`, `zero`, `param`, `ins`, `odd` from `GOp.decideOdd`, `passes`),
`stream` lines (`Carry.start/output/own/block`), `Dependence.analyse`. No `depth_tied` bit is needed: `Carry.own` is
exactly the per-layer copies (`provenance.local_sources`: not depth-tied, not read outside).

For a write slot `w` of `g` (every input but the stream slot), `t = g.ins[w]`:

1. **Odd set** `O(p)` for `p ∈ c.own` with `a.draws` holding `p` and exactly one node `n_p` using it:
   seed `n_p.out` if `none ∈ n_p.odd` and `a.fresh n_p p`; close under: node `m` in `c.block`, some `k` with
   `some k ∈ m.odd`, `m.ins[k] ∈ O`, every other input of `m` outside `dependents ns cs p`, and `m.param ≠ p`.
2. **`orthogonal g`** := `a.valid` ∧ every write slot's `t ∈ O(p)` for some `p` ∧ `g` adds its writes with constant
   weights (`addends`) ∧ no write is in `a.grown` … *(grown zeros stay out: `independentAt`'s clause)*.
3. **`identical g`** := `a.valid` ∧ no write `t` is in `closure ns cs seed (fun _ => true)` with
   `seed n := n.out == c.start ∨ n.param.any c.own.contains ∨ n.stream.isSome`. (No per-block source reaches the write.
   Buffers and noise channels are not on the wire: an op carrying either must be refused until a `varies` bit is
   emitted — the one wire gap found.)
4. Verdict → what the core does with the engine's `dt` value `v`:

| engine `v` | core fact | forward row | credit |
|---|---|---|---|
| false | `orthogonal` | CLT row, read not charged | `residual_depth_bound` (exact) |
| true | `identical` | coherent row, read not charged | `residual_depth_sums` (2)+(attained), exact |
| true | neither | coherent row kept as **bound only** | `residual_depth_sums` (2); coefficient reported bound-kind, premise "depth-tied blocks" must be `stated` |
| false | not `orthogonal` | **refused** (blocker stays) | — |
| true | `orthogonal` | **refused**: engine contradicts the core | — |

`depthHow`: value `aligned` → accepted as bound (2) with no fact (own channels: exact only under the stated
`trained depth coherence`). Value `independent` in `prop` → accepted iff `orthogonal g` **and** "depth coherence
policy" is `stated` (the fact gives HORTH at init only; HDEPTH and the trained network stay premised, as
`DEPTH_COHERENCE` already says). A beta / asserted value → needs `asserted depth coherence` stated; never a fact.

Wiring: `Own` gains `depth : Option Depth.Verdict`; `Flag.decided`/`StrVar.decided` return `none` when the verdict
covers the read (as `own.coherent`, `own.overlap` do); `replay` overrides `a.depthTied` with the core's value where
decided.

## Lean statement (sorry'd)

```lean
namespace TensorEngine.Core.Depth
open Dependence

inductive Verdict | orthogonal | identical | bound
deriving BEq

def oddIn (ns : List Node) (cs : List Carry) (a : Analysis) (c : Carry) (p : String) : Option (List String) := sorry
def orthogonal (ns : List Node) (cs : List Carry) (a : Analysis) (c : Carry) (g : Node) (writes : List Nat) : Bool := sorry
def identical (ns : List Node) (cs : List Carry) (c : Carry) (g : Node) (writes : List Nat) : Bool := sorry
def decide (ns : List Node) (cs : List Carry) : List (Option Verdict) := sorry
end TensorEngine.Core.Depth

-- Proofs/Core/Depth.lean, over the semantics Proofs/Core/Dependence.lean already has (a graph run as a function of
-- per-layer draws `θ : Layer → Param → Val`, `flip l p θ` negating copy `l` of `p`).
theorem oddIn_flip (h : t ∈ oddIn ns cs a c p) (l : Layer) :
    write t l (flip l p θ) = - write t l θ ∧ ∀ l' < l, write t l' (flip l p θ) = write t l' θ := sorry

theorem orthogonal_sound (h : orthogonal ns cs a c g ws = true) (hsym : SignSymmetricFreshDraws μ ns cs) :
    (∀ l, ∫ θ, y g l θ ∂μ = 0) ∧
    ∀ l l', l ≠ l' → ∫ θ, Rules.Bundles.cross (y g l θ) (y g l' θ) ∂μ = 0 := sorry

theorem identical_sound (h : identical ns cs c g ws = true) : ∀ θ l l', y g l θ = y g l' θ := sorry
```

## Soundness (text)

*Orthogonal.* Let `y_l` be block `l`'s summed write. For `l < l'` flip copy `l'` of the draw `p` each write is odd in.
By `wellFormed` an own parameter is read only in its block, and `dependents` shows nothing before the carry other than
the odd path reads it, so `y_l` is fixed and `y_l'` negates (`oddIn_flip`). The trusted law (sign-symmetric, copies
independent of each other and of the data: the same trust `Core/Coherence.lean` states) is flip-invariant, hence
`E cross(y_l, y_l') = -E cross(y_l, y_l') = 0` and `E y_l' = 0`. These are exactly `hr`-premises of
`residual_depth_sums` conjunct (3) and of `residual_depth_bound` ("pairwise-uncorrelated mean-zero branches"); it is
the general form of `residual_branch_orthogonal`. Init only: nothing is claimed for trained weights.

*Identical.* No per-block source reaches the write, so it is the same vector in every block; `residual_depth_sums`
third conjunct (`ms(Σ x) = M Σ ms x`) makes the coherent row exact.

*Bound.* Conjunct (2) holds on every draw. Depth-tied blocks reading the stream are **not** identical
(findings 2026-10-15: tying gives shared storage, not value/Jacobian transport), so they are never upgraded past
bound-kind; `roles.depth_tied_streams`' "J_l = J" stays a stated premise.

## hyper_residual's FIXED_MIXING when depth-tied

Settled: **not a premise of the depth-sum row when tied.** `hyper_depth_sum_coherent` is proved for any mixings,
writes and branches (no independence), and `sum_rule` already drops it (`orthogonal = ()`). But `own_stated` returns
`self.assumes` unconditionally, so a tied op still states it. That statement is only justified by its second use,
`dependence` (stream and branch as independent parts within one block) — which tying does not help. Recommendation
(not done, no edits): split it into the depth-sum premise (stated only when untied) and a per-block
mixing/branch-independence premise (always).

Untied: the sign flip does **not** discharge it. Flipping block `l'`'s draw negates its write but changes every later
mixing `M_l''` non-oddly through the coefficient projection, so transported writes are not negated. Decidable only
when the mixing and write tensors are outside the closure seeded at the stream start (parameter-only mixing); otherwise
`hyper_depth_bound` rows stay premised on FIXED_MIXING, never certified.

## Rows it would accept (static, unmeasured)

- Zoo models (`tools/derivation_certificate.ZOO`, llama-dense) call no `tie_depth` and no `hyper_residual`, so every
  blocked row has `v = false`.
- Residual forward rows: accepted iff the block's write is odd in one own draw. Expected for a branch ending in a
  linear map with a fresh per-layer weight; **not checked** per model — a branch ending in a gain, bias add or
  zero-init last matrix (`zero`: no entry in `a.draws`) is refused.
- `prop` delta rows reading `independent`: accepted as premised, on the same fact plus the stated policy.
- Own-channel delta rows reading `aligned`: accepted as bound with no fact.
- Not accepted: split-read writes (`_write_means`, identical part beside a mean-zero rest), buffers / noise channels,
  untied hyper_residual.

## Open

1. Run `cert-whatif "depth tying (Assumptions.depth_tied)" --strict` in a sandbox with the core for the real count.
2. Emit a per-op `varies` bit (buffer, noise channel) so `identical` need not refuse.
3. Bound-kind acceptance changes what "certified" means for a coefficient (sufficient row, not the recipe's exact row):
   needs a decision on the credit kind before implementation.
