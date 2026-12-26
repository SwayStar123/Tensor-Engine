# P512 / P513 verification: width-generic lineage check and valued-term lowering

Input: the Codex answers `origin/pro-answers:pro_answers_codex/2026-12-26-swarm2/P512.md` and `P513.md` (unchecked Lean). Base: `origin/cl-verify-p504` (18ea43d).

## What is proved (Lean, no `sorry`, standard axioms only)

### (a) P512, width-generic check

Files: `Core/LineageWidth.lean` and `Proofs/Core/LineageWidth.lean`.

| theorem | statement |
|---|---|
| `all_widths` | Suppose a one-block template passes `test`: odd under the slot mask `s`, even under none. Then for every `n > 0`, every fan-in `d+1`, every injective `Layout` and every coefficient code, the instantiated row passes P504's `Row.check` at fan `cap·n`. The extra mask of block `i` flips every column of the selected slots' rows at `i`. |
| `all_sites`, `graph_value` | `all_widths` applied to a cell of a closed template graph. The instance's summands equal the graph's cells evaluated at actual `Ops.linear` projections. |
| `strict`, `diluted` | P504's `strict_sound` and `diluted_sound` at every width. |
| `physical_check`, `physical_strict` | The bank is placed injectively in any key space. Coefficients become pool-free terms over disjoint keys, for example shared inputs. Premise `hb`: each cell's expansion is, as syntax, the placed instance. |
| `packed_index`, `rearrange`, `embedRows`, `sliceRows` | Layouts: packed `p·n+i`; per-slot and global permutations; positive-stride slices; embeddings. |
| `two_ok`, `score_moment`, `gaussian_score`, `score_upper` | Packed 4-slot projection, rotate-half on both sides (real `Ops.ropeFreq`), real `Ops.contract`, and a joint two-row mask. The score's second moment is the sum of its n fixed blocks' second moments, under any flip-invariant law with entry fourth moments. Under the standard Gaussian law it has no premise. Bound: ≤ 2·Σ products · k². |
| `alias_bad` | One slot read twice, with any two input labels, is refused at every mask and mode. |

### (b) P513, lowering

Files: `Core/LineageLower.lean` and `Proofs/Core/LineageLower.lean`.

| theorem | statement |
|---|---|
| `lower_val` | For every node, coordinate, extent and assignment, the lowered term of a `Valued` node evaluates (under `ops`) to `Valued.v`. This covers the whole `Fn` catalogue: max and min through relu, `where` through the nonzero indicator. It also covers sum, mean and max reductions, predicates, moves and stop. |
| `chain_val`, `chain_graph` | The same holds through a chain of ops with a bank of earlier outputs, against the real run. |
| `eval_graph` | Packed as a Lineage `Graph`, a cell's `Graph.eval` is the op's `Valued.eval`. |
| `off_support`, `chain_off_support` | A value reads only the keys of its lowered term. |
| `pack_valid`, `pack_check`, `block_val`, `site_graph` | The graph is closed. Its stock check is the row check. The blocks of a sum node (`ein`, sum or mean), split over the chosen outer labels, evaluate to the real blocks, and they add up to the node (`perm_split`). |
| `site_strict`, `cone_strict` | Suppose `request` / `coneRequest` accepts, the law is invariant under every admissible flip, and the blocks are L². Then the sum's second moment at one coordinate equals the sum of the blocks' second moments. |
| `Witness.separated` / `tied` | A dot product compiled from `Valued`, at every width. Inputs bound to disjoint rows are accepted. Inputs bound to one row are refused. |
| `Witness.joint` | A hand-written row (not through the compiler): blocks that share a carrier pass with a joint mask. |

### Composition (`Proofs/Core/LineageSite.lean`)

`lower_check` and `lower_strict` combine (a) and (b). Under the syntax premise `hb`, a template passing `test` makes `Lower.request` accept with the lifted masks at every block count. Each block of the lowered sum must be, as syntax, the placed template instance.

## Corrections to the Codex drafts

- **P512** compiled as drafted. I only removed `<;>` lint and unused simp arguments.
- **P513** had these compile fixes:
  - `inv_neg` arity;
  - `plus` / `times` as pattern definitions, with sum and product lemmas;
  - `values_val` generalised over the array size;
  - `site_sum`'s match reduction;
  - `sum_get` through `Fin.sum_univ_fun_getElem`;
  - `outputs` replaced in `eval_graph`;
  - `loc_get`.
- **Statement change.** P513's `block` took a `Fin (coords e.ext ..)` index, which made the type of `site_strict` / `cone_strict` depend on the real environment, and `simp` could not rewrite through it. `block` now takes the block's coordinate and is summed over `(coords E.ext outer c).get i`. The meaning is unchanged.
- **Simplifications.**
  - `checked` dropped the always-true `pack.closed` conjunct, and `coneRequest` dropped `Stage.ready`. No proof used either.
  - P513's `request` is the semantic check. Both drafts say well-formedness of the wire is a separate obligation.
- **Mathematics checked.**
  - Lifted-mask membership needs layout injectivity and a mask over all columns.
  - Parity of a nonempty sum of same-parity products.
  - The pool fan `f·n` against `cap·n` for `n > 0`.
  - Lowering: max via `b + relu(a−b)`, min via `a − relu(a−b)`, `where` via `b + 1[x≠0](a−b)`. Each is checked against `Fn.apply` per opcode and arity, including the defaults.
  - No statement was false. The vacuity risks are in "Scope" below.

## Adversarial statement review (Sonnet, one round)

The review found no false theorem, no vacuous headline and no soundness hole in `test` or `request`. It made two header must-fixes, both done:

1. `Core/Lineage.lean` still said that no lowering exists.
2. The `Witness` header claimed `joint` goes through the compiler.

I also adopted notes 8 and 9: the trusted base now names ports, extents and key `Source`s, and the `request` doc names the law, L² and single-coordinate premises.

## Scope (from the review's notes; these are the open parts)

- **`hb` has no witness for any `Valued`.** No theorem shows a lowered op's blocks are a template instance, not even the dot product of two `ein` projections. `lower_check` and `lower_strict` are therefore conditional on a normaliser that does not exist.
- **The rotate-half witness is hand-written.** It uses `Codes` and a trig table and is not connected to `Lower`. A lowered RoPE term needs `cat`, which `Valued.evaluable` refuses.
- **No law instance.** `site_strict` and `cone_strict` are never instantiated with a law. A request with one block (`outer = []`) concludes nothing.
- **`lower_val` on refused nodes.** On nodes `evaluable` refuses, it is the 0 = 0 placeholder. `request` requires `evaluable`.
- **`diluted`** keeps `DILUTED_READS`' premises, has no template instance and no physical form.

## Engine wiring: not done (the condition is not met)

The task allows wiring only where both (a) and (b) are proved for the engine's sites. They are proved separately, but they meet only through `hb`. Deciding a CLT verdict along a growing dim needs the width-generic check of (a). Applying it to a traced cone needs a proof that the cone's lowered blocks are a template instance at every width, so a Python normaliser would become trusted, unverified code. One finite-width lowering (b) decides nothing about growth (P504 report, §"Width").

So `provenance.apart_read` and `product_coherence` stay, and no engine code, claim, generator output or golden changed. No coefficient can move.

## Replay of the gap sites: 0 of 39 close

Listing: `coherent_at_init` CLT and core not CLT on the three reduced replicas. There are 20 contract/mix sites, the same as stage 2, ×2 for v41 and v41_headwise; kimi_k3 has none of these kinds.

- **8 contract** (`matmul`, `matmul_1`, `matmul_4`, `matmul_5`): `cat`/`cat_7` × `matmul*_key_shared`.
  - The query operand is a `cat` of the no-RoPE and RoPE parts. `cat` is outside `Valued.evaluable`, so (b) cannot lower the cone.
  - The key is shared across heads, which needs `physical_check`'s shared-key form plus `hb`.
- **12 mix** (`mix`, `mix_2`, …, `mix_7`): `add_*` × `enc.stream` / `dec.stream` / `hyper_residual*`.
  - These are parameter-free stream mixes. Their cone needs the hyper-residual ops' terms and a template for the stream axis.
  - Neither exists, and `hb` is unproved.
- **18 expand and 1 delta_rule** are out of scope (P504 report).

## Verification

- `python tools/lean_cache.py build TensorEngine.Proofs.Core.Axioms` gives `Build completed successfully (3817 jobs).` Every new `#print axioms` shows `[propext, Classical.choice, Quot.sound]` or a subset: `two_ok` [propext], `Witness.joint` [propext, Quot.sound].
- `tests/test_core.py::test_soundness_rests_on_the_standard_axioms_only` gives `1 passed in 7.87s`.
- `tests/test_claims.py` (`-n 3`): `428 passed in 356.18s`. The axiom test failed once when run in parallel with it (no assertion text was captured) and passed when run alone.
- The derivation golden was not run: there is no engine change.
- `tools/lean_imports.py --write` was not run. It needs the whole tree built, and no test calls it (`tests/test_lean_imports.py` no longer exists).

## Follow-ups (for `docs/todo.md`)

1. **`hb` normaliser.**
   - Prove, for every width, that an `ein` of packed projections lowers to the placed instance of a template.
   - Order: first the dot product of two `ein` projections, then the packed q/k with rotate-half.
   - Then add `Width.test` and `Lower.request` to `Core/Api` and replace `apart_read` / `product_coherence` for those sites.
2. **`cat` in `Valued`.** It is needed before any contract gap site can be lowered.
3. **Mix sites.** Lower the hyper-residual stream ops and find a stream-axis template.
4. **A diluted physical form**, `physical_diluted`, and graph pools (P504 follow-up 3).
