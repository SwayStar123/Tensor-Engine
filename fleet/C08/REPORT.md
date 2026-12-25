F200-C08 | DONE | 13/24 contraction/linear ops (54%) certify with zero new core code, all through existing rule replays (9 hand-ruled, 4 refusals liftable by lowering); 0/24 as free-standing proposed rows; one new checker (`Core/Ein`) takes 9 more

# F200-C08: propose generically, certify in core — contractions and linear

Master bbf02df. Static reading only (torch is not installed here; nothing was run). No engine edits.

## The structural finding

`Core/Cert.lean` has no slot for a proposed row. Every row is **rebuilt** from the trusted bound graph by replaying
the op kind's generated rule set (`Rules/Gen.lean`, `Rules/Model.lean`); a row that no replay produces is rejected
(`docs/research/derivation_certificates.md`, "Checked"). So today:

- `Lp.check` accepts any rows: it certifies the dual and x*, not that a row is true. It cannot reject a wrong proposal.
- `Cert.replay` accepts a proposed row only if it equals the hand rule's row. The proposer is then redundant.
- `Scale.le` can compare a proposed exponent with a replayed one (with a witness), nothing more.
- `Gradient` (attainment), `TermIndex` / `Reads` (index maps from the term: `ein` reads `whole`, a conv window is an
  `affine` frame) and `Product` (forward independence, already generic over two operands) decide their facts from the
  graph and term themselves. Index-map and independence proposals are not needed for this class.

"Certifiable today" below therefore means: the op binds to existing kinds and the existing replay certifies it. A
refused op gets there only through a frontend lowering (untrusted Python, covered by the graph-equals-model check).

## The one checker that is missing

`Core/Ein` (name proposed): for a term `ein` node (`Core/Term.lean`, `Node.ein`), accept a forward / change / backward
row iff it is the CLT instance (half the summed extent, operands independent by `Product` / `Dependence.fresh`) or the
coherent instance (full extent) of one product-sum claim, with summed labels from `Reads` and window multiplicity
from `TermIndex` frames. One checker, generic in arity; it needs one claim proved once, not one per op.

## Table

Proposable = a float proposer (perturbation at init + rounding) yields the rows. Trained-regime rows (aligned update,
`value_independence`) rest on stated assumptions a float run at init cannot see: proposable only per assumed branch.

| # | Op (today) | H/R | Proposable | Certifiable | Hand-written lines that go |
|---|---|---|---|---|---|
| 1 | `nn.Linear`, `F.linear` (parameter weight), `x @ W`, unit `addmm` → `linear` | H | yes (init); branch (trained) | today, by replay (proposer redundant); proposer-only: `Ein` | 0 today; with `Ein` ~220 (`defn/matrix.py`) + ~62 rewrites (`canonical_addmm`, `parameter_matmuls_as_linear`) |
| 2 | `nn.ConvNd` ungrouped → `linear` with kernel | H | yes | today by replay; proposer-only: `Ein` | shared with 1 |
| 3 | grouped conv, `grouped_linear` → `grouped` | H | yes; member-sum CLT vs coherent only per branch | today by replay; proposer-only: `Ein` | ~25 (`grouped.py` rule parts) |
| 4 | depthwise short conv → `shortconv` | H | yes | today by replay; proposer-only: `Ein` | ~40 (`shortconv.py` 43-82) |
| 5 | `matmul` / `bmm` / 2-operand `einsum` scores q·kᵀ → `contract` | H | yes at init; self-diagonal and shared-weight coherence yes; trained no | today by replay; proposer-only: `Ein` | ~45 (`contract.py` rule set) + ~155 (`einsum_plan`, `einsums_as_matmul`) |
| 6 | `baddbmm` (mask + scores) → `contract` | H | yes | today by replay | 0 |
| 7 | `matmul` probs @ v → `attend` | H | yes | today by replay; proposer-only: `Ein` (value sum only) | not counted (softmax-coupled) |
| 8 | per-example `a @ b` (batch scores) | H | yes | today by replay | 0 |
| 9 | fixed table `A @ h`, fixed projection `x @ B` of an input | H | yes | today by replay | 0 |
| 10 | `nn.Bilinear` / `F.bilinear` (no arm; ATen has no law) | R | yes | today, by lowering to outer `mul` + reshape + `linear` (unverified) | 0 (adds a lowering) |
| 11 | `einsum` with several contracted or free labels | R | yes | today, by reshape + matmul lowering | 0 |
| 12 | `einsum` outer product outside rope | R | yes | today, as broadcast `mul` | refusal, 2 |
| 13 | `addmm` non-unit alpha/beta, `addmv`, `addr`, `baddbmm` off the score layout | R | yes | today, as scale + add + row 1/5/12 | 0 |
| 14 | `conv_transposeNd` (explicit refusal: tap-count fans) | R | yes (exponents are conv's at O(1) kernel) | one checker: `Ein` (frame multiplicity) | refusal, 5 |
| 15 | weight computed, not a parameter (`F.linear`, conv, `matmul`: hypernet) | R | yes | one checker: `Ein` | 3 refusals |
| 16 | `matmul` of two activations over features ("unsupported matmul pattern") | R | yes | one checker: `Ein` | 1 refusal |
| 17 | `mm`, `mv`, `dot`, `tensordot`, `bmm` off the three patterns | R | yes | one checker: `Ein` | 0 |
| 18 | `einsum` of 3+ operands | R | yes | one checker: `Ein` (n-ary) | 1 refusal |
| 19 | Core ATen `aten.mm` / `bmm` / `matmul` / `linear` / `addmm` in a lowered call | R | yes | one checker: `Ein`; sum∘mul over `Bc` would give the coherent bound only, not the CLT row | 0 |
| 20 | Core ATen `aten.convolution` in a lowered call | R | yes | one checker: `Ein` | 0 |
| 21 | fixed projection of a derived value; fixed left operand not 2-D | R | yes | one checker: `Ein` (operand with no draw) | 2 refusals |
| 22 | conv options that differ between builds | R | yes | one checker: `Ein` (`Size`-valued frames) | 1 refusal |
| 23 | `einsum` with a repeated label (diagonal, trace) | R | yes | never by `Ein`: tied labels need their own moment claim | 0 |
| 24 | `Linear` / conv / `matmul` of a parameter over a position axis (token mixing) | R | yes | never: a deliberate modelling refusal, not a missing rule | 0 |

## Tally

- Zero new core code: 13/24 (54%): rows 1-9 by replay of the hand rules, rows 10-13 by lowering. Refusals alone: 4/15.
- As proposer rows without the hand rule: 0/24.
- With `Core/Ein`: 22/24, and it is the same checker that would let about 490 rule-set and rewrite lines go
  (estimate from the line ranges above; frontend binding code stays).
- Never: 2/24.

## Caveats

- Rows 10-13 "today" are argued from the rule sets, not run; row 10's lowering is the least certain.
- Row 19's coherent-bound remark about lowered sum∘mul is unverified.
- Line counts are ranges read off the files, not a diff.
- A proposer fed by float runs sits against "theory-only engine": it is admissible only because nothing uncertified
  ships, which today means every proposed row must already be a rule instance.

Wall: about 15 min.
