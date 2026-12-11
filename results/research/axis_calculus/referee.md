# Referee report: axis calculus (AX) RESULT.md (cold; master c2b094b52a; read-only, nothing run)

Read: RESULT.md, BRIEF.md, the code it quotes, `Core/Reads.lean`, stage-1 `defn/term.py`. No design/adversary/census file read.

## 1. Spot-checks of QUOTED claims (20)

| # | claim | verdict |
|---|---|---|
| 1 | `frontend.py:177-189` Axis with five `compare=False` fields | correct |
| 2 | A1 `frontend.py:6691-6694` causal test before `:6696-6700` window search; `require_supported_causal_rows` is only `key >= 1` (`:6749`); no `Stated` on masks (assumptions.py grep: nothing for window/causal masks) | correct |
| 3 | A2 `fold_positions` `:9273-9274` refuses any `runtime_position is not None` (an int 6 from adaptive pool, `:9484-9489`, is not None); `:9019` treats an int as fixed; `:9061` truthiness; reshape raises at the "regroups a runtime position axis" branch for view(B,-1) and view(B,C*36) | correct (traced by hand: flatten(1), view(B,-1), view(B,C*36) all refuse) |
| 4 | A3 no `soundness` import in `tensor_engine/` outside `claims/` (which is a different "soundness"); `check_extents` only in soundness.py and tests | correct |
| 5 | A4 `soundness.py:222`, `:250` (`positions(...) != 2` skip); `positions` returns `lead`, which is None for channels-first | correct |
| 6 | A5 `frontend.py:9059-9060` role of "largest" input axis | correct |
| 7 | A7 `frontend.py:9594` `execution_axis = dim if x.physical_axes is not None or dim <= 1` | path correct, effect not established (RESULT itself says unsure) |
| 8 | A8 `:9645` repeat_interleave reads `self.sizes(n, k)` per input axis with no `dim` handling; `:137-138` `_spatial_tuple` returns a 1-tuple | correct (IndexError plausible) |
| 9 | A9 `index_maps.py:262-276` `recorded_index` returns 1 when `layout[1]` is a tuple; `unfold.py:76-100` non-split layout `(batch, ("mul", C, taps), windows)` | mechanism correct, but the tuple appears on the `_gather` tensor (the primitive's `output_layout`), not on the frontend's final reshape output (`frontend.py:9411` sets `("batch", output_feature, windows)` with a Dim at 1, which `recorded_index` reads correctly). Reword: the `_gather` op's layout |
| 10 | A10 conv formula copies `graph.py:94`, `index_maps.py:387`, `unfold.py:76` | correct |
| 11 | A10/§0 `frontend.py:6407/9391/9438` | **wrong lines**: the formulas are at `:6394`, `:9398`, `:9440` (6407 is a docstring, 9391 `output_feature=`, 9438 `x = ...materialize`) |
| 12 | §3.3 `grouped.py:158` | wrong line (`:163`) |
| 13 | §3.3 `route.py:895` BALANCED_EXPOSURE, `:825` Exposure | wrong lines (`:899`, `:830`); `:779` correct |
| 14 | `tests/test_soundness.py:334-339` UNCHECKED_EXTENTS | correct |
| 15 | `tests/derivation_grid.py:18` GRAPHS | correct |
| 16 | `tests/test_frontend.py:3994`, `test_physical_layouts.py:275`, `torch_models.py:69`, `linear.py:259`, `topk_dispatch.py:786`, `frontend.py:401`, `:1454` | correct |
| 17 | `soundness.py:132` as #702's "position axis = axis 1 convention" | it is `def position_axis`, which is post-fix code (it still returns 1 for count>=2 and consults `recorded_index` otherwise); the bug is historical, say so |
| 18 | `Rules/Exp.lean:18` `Exp` free Q-module; `exponents.py:317` `Mono` | correct |
| 19 | `Reads.lean:18-31` CExpr "is the extent language" (§1.2, §2.1 comment) | **wrong claim**: CExpr has `const : Int`, `dim`, `leaf`, `slice`, `other`, `max/min`, `floordiv`; **no `mod`**; conv/pool/mod are `other`. §2.1's `Ext` (with `mod`, literals "n > 0") is not a fragment of it |
| 20 | `self.dim(` 46 | correct |

Seven "ops that only move entries" lists (§0.1): `:412 LAYOUT_NAMES`, `:437 _value_inputs`, `:481 _chain` are not obviously statements of that fact; only `:3396`, `:3500`, `:599`, `:652` are. Count is 4-7, not demonstrated.

## 2. Proof claims

- **Theorem 1 (reshape = digit map iff prefix products form a divisibility chain)**: true for concrete naturals (if chain, digits = successive quotients, each axis a run of digits; conversely a digit map's prefixes are products of digit prefixes; reshape cannot permute digits). RESULT.md gives only the statement (the argument lives in the unread design file), so "PROVED (argument given)" is not checkable here. **Missing hypothesis**: extents are symbolic (`v_H`, `w`, `q_out`); a divisibility chain of symbolic terms is not a numeric fact. What the core can check is a per-build chain (a sample) plus a stated divisibility premise; the label must say "typed at the builds, general under a stated premise", not "proved". Theorem 2 (independent segments at common prefix products) is true and standard.
- **residue argument for `Ext.eqv`**: sound for `+, ·, ⌊·/n⌋` with L = the *product* of all literal divisors counted with multiplicity (nested ⌊⌊x/2⌋/2⌋ needs 4 | L; an lcm would be wrong, and §2.5 says "product": keep it). Holes: (i) `max/min` do not become polynomials per residue class, so `eqv` returns Unproved or needs case splits: say so; (ii) `mod` is in `Ext` but not in `CExpr`; (iii) the value domain must be ℤ with `Int.fdiv`/`Int.fmod` (Reads.lean uses `Int.fdiv`); the conv/unfold extents need negative constants (`v - size`, `+2p - d(k-1) - 1`) whereas §2.1 says "n literal > 0" and §2.5 says `Env` is ℕ-valued; ⌊negative/s⌋ is the classic Nat-truncation unsoundness; (iv) `EqualFrom ρ₀` duplicates the existing `eventualCmp`/`Threshold` machinery in `Reads.lean:218-250` (same notion: answer holds from a floor), which RESULT lists but does not relate to; as written there are two floor-decision procedures in the core.
- **T1 (`type_extent`: card validOutputs = ∏ ext)**: true for stride/dilation/padding windows under the premise `v + 2p - d(k-1) - 1 >= 0` (else ⌊·⌋+1 can be negative where the count is 0; the statement's `prem` must contain it). **Ceil-mode pooling is not covered**: output o exists iff its window *starts* inside input+left padding, which is not a guard of `Aff.eval` (taps outside the input are fills, not invalid outputs), so "validOutputs defined from eval's guards" cannot equal `⌊(v+2p-d(k-1)-1+s-1)/s⌋+1 (-1 if start outside)` without an extra start-guard. Either add the guard to `Aff` or drop ceil mode from T1's table row. For guard-free rows (`repeat`, nearest upsample, `Bc`) T1 is trivially true (extent is the attribute), so its value is in windows and slices only; say that.
- **radix_sorts**: the join table is policy, stated as such: fine. `diag` preservation plausible.
- **eval_comp / rel_sound** one-sided into `Reads.Rel`: fine.

## 3. Findings A1-A10 re-checked

- **A1 real, effect class correct but conditional, and the stage-0 fix as written is wrong.** Mechanism confirmed; no guard in `require_supported_causal_rows`, no `Stated`. It is a coefficient-path error only when T (the attended extent) is a scaling axis the trace varies and deployment T exceeds the window; if all builds are <= w the mask is genuinely indistinguishable from causal (sampling, obstruction 8). **Stage 0's option "refuse a causal reading when every traced build has T <= the smallest window that matches" refuses every causal mask**: the smallest matching window of a true causal mask at T keys is exactly T (query T-1 sees key 0 only if width >= T), so the condition is always true. Only the other option (state a premise: the mask is read as causal for every count; windows no larger than the largest traced key count are not excluded) is viable.
- A2 real (traced above). A3 real. A4 real. A5 real as a refusal (role by traced size). A6 plausible (not independently traced). A7 effect unestablished. A8 real, minor. A9 conjecture; the correct reading is on the `_gather` tensor (see §1 row 9). A10 real, benign.
- Not findings of this result but of its history table: see §4.

## 4. Internal consistency

**Census arithmetic.** §1.1 first half: category lines sum to 4534 (correct), second half 5753 (correct), total 10287 (correct). But the replaceable column for 1-4534 sums to 170 + 50 + (75+65) = **360**, not the stated 335; and the "per-op?" column percentages applied to the line counts give ~1.1k, not "≈330 per-op". §0.3's 12-14% (1.19k to 1.41k) matches the table.

**Ledger.** §0.2 says gross deleted ≈1.6-2.0k; its own components (1.2-1.4k + 0.4k + 0.1k + 0.1k + 0.25k) sum to **2.05-2.25k**; §5's total says **1.8-2.2k**. Three different numbers for one quantity. Added ≈0.6-1.0k (§0.2) vs ≈0.9k (§5; its rows sum 800-900). Lean exec 1.6k and proof 3.6k are consistent across §0.2/§4/§5.

**Bug history (the evidential basis of the verdict).** §1.3 totals are arithmetically consistent (30 rows; 19+4+7; 2258 lines). The classification is not:
- **#713 is not an axis bug**: master `db84040d4e` is a stepped-graph refresh/memo-order fix in `derive_for`; it sits in "head/group/expert attachment, unrepresentable" and in "last week's axis bugs".
- **#688 is a tooling crash** (`tools/behaviour_dump.py`, 8 lines; AxisRatios for the execution dump), classed "exponent on the wrong axis, unrepresentable".
- **4b8004f** is `drawn_axes` keeping a 0-d source's empty axes (RNG/draw bookkeeping), classed "merge lineage lost".
- **#647/#318** (width-only `grows` read) is a bug in the *leaf* growth reading, which AX keeps measured (RESULT §8.1): it is not made unrepresentable.
- **85c3aec** (`flatten` ignored `end_dim`) is an argument-parsing bug in exactly the trusted binding table AX does not prove; it is caught by the iota witness at user shapes, not unrepresentable.
- Weight by fix size (lines) is a weak proxy for severity; #702 and #697 are one gap closed in hours by a ~30-line fix. The "≈48% of lines" headline is therefore overstated; a defensible count is roughly 12-14 of 30 unrepresentable. The verdict ("dominated the last two months") is still supported by #702/#697/#696/#698 and the traced-extent blind spot (A3/A4), but not by the numbers given.

**Roles from structure, no special cases.** Binding table keys on torch op names (same as today; acceptable, it is the stated trust boundary). Role rules use structure only. Two gaps: B "diagonal in every use" is violated by batch norm and by loss means over the batch (reductions that sink into the loss); the rule needs "diagonal until the loss/sink or a stated batch-statistics use". K's "Co normalisation in between" must be defined structurally (softmax = exp, Red, divide; ReLU/sigmoid attention have no normaliser) or the role of unnormalised attention is silently P.

**Twin / fallback / tests.**
- **Python twin risk (must fix)**: §2.2/§4 say the binding witness checks the node's iota output "equals `Ix.eval`" and put the witness in `tensor_engine/axes.py`. If `Ix.eval` is evaluated in Python that is a Python twin of a Lean definition (forbidden). The evaluation must be a core request (`axes.eval`) whose result Python only compares.
- **Core-less path after stage 2 (must state)**: in shadow mode "every extent NOT_DERIVED" is fine. After stage 2 deletes `canonical_extent`, `runtime_position` etc., the extents also drive execution (physical shapes, replays, `Reshape.run`'s extent language), so without the core every traced CNN/reshape model is refused, or a Python extent evaluator survives (a twin). CLAUDE.md requires a conservative sound path that states the core was missing; say which (refuse, stated) in §2.5/§7.
- Stage 0 "each with a plant": acceptable (plants are the project's convention for non-core-proved checks), but A1/A2/A6 are fixes, not checks; the regression needs a test model (data), and none may be generated by the referee's rules. Fine to leave to the implementer; do not describe the gate as "generated".
- Prototype gate "one-off assertion, removed with the shadow": acceptable.

**Duplication with stage 1.** `term.py` already has a `Window` instruction ("a convolution's patches") and `Label.shows`; RESULT's §2.2 lists stage-1 instructions without `Window` and types conv/unfold windows with a new `Aff`. Two conv-window representations is the multiple-sources problem AX is meant to remove; reconcile (Window lowers to Aff, or Aff is Window's extent theorem).

**"One cloud worker, one task".** Six Lean files (≈1.2k exec, ≈2.7k proof incl. nested-floor residue lemma, the `radix_digits` iff, `type_extent` over stride/dilation/ceil), a Python shadow with the iota witness, and a gate over all traced test models on a Boat box. The memory/CLAUDE.md guidance (1-2 lemmas per worker task; a lead dies after ~1 day) says no. Split: (a) `Ext` + `eqv_sound` (Lean only, with the stop rule); (b) `Axes.lean` Perm/Bc/Radix + theorems; (c) `Aff`/`Cat` + API + Python shadow + gate. The 5% Unproved stop rule and the "polynomial-only if the residue lemma fails" fallback are good.

**Other.** §9 is a placeholder ("pending"). `Ext` must state its relation to `CExpr` (a superset with `mod` and literals of both signs) and to `count_value`/`valueWith` (the Python `graph.count_value` is already a twin of `CExpr.valueWith`; deleting it is right, say it is the existing twin).

## 5. Is the verdict right?

Verdict (build, for soundness and one-source facts, not for lines): **supported, with a narrower evidential base than claimed.** The strongest case against building: net deletion is only ≈0.6-1.2k Python for ≈5k Lean; the dominant recent bug (#702/#697) was a 30-line gap; the trusted part (the binding table and leaf growth) is exactly where several listed bugs live (#647, 85c3aec); stage 0 (A1-A8 fixes plus running `check_extents` on traced graphs) captures most of the near-term coefficient value for ~100 lines; and the release focus is depth over breadth. The strongest case for more ambition: the binding table is the weak point, and RESULT already has the instrument to remove it: infer each pure data-movement op's index map from torch itself (iota run at residue-covering shapes) and have the core *fit and certify* an `Aff/Radix/Perm/Cat` program to it, so the table shrinks to argument-free op names and the 85c3aec class (wrong argument parsing) is detected generically rather than trusted; likewise derive literal-factored split growth from builder arithmetic is the other open leaf. I would run stage 0 and the split prototype (a) now, and gate stage 2+ on the prototype's measured Unproved rate.

## MUST-FIX

1. §6/§7 stage 0 A1: delete the "refuse a causal reading when every traced build has T <= the smallest window that matches" option (it refuses all causal masks); the fix is a stated premise on the mask kind naming the largest traced key count (A1 = sampling, state it), and say the effect needs T to be a scaling axis.
2. §1.3/§0.1: reclassify #713 (not an axis bug), #688 (tooling crash), 4b8004f (draw axes), #647/#318 (leaf growth read, not addressed), 85c3aec (binding-table argument parsing, caught by witness not unrepresentable); recompute the 19/4/7 counts and the "≈48% of lines" headline, or drop the line-weighted percentage.
3. §2.1/§2.5: give `Ext` a ℤ domain with `Int.fdiv/fmod`, signed literals, divisors > 0; fix the false "Core/Reads.lean CExpr" comment (CExpr has no `mod`; conv/pool are `other`); state `max/min` are outside the residue argument (Unproved); relate `EqualFrom` to the existing `eventualCmp/Threshold` so the core keeps one floor-decision procedure.
4. §2.2/§2.5 T1: add the `v + 2p - d(k-1) - 1 >= 0` premise; remove ceil-mode from T1's table row or add an explicit window-start guard to `Aff.eval`.
5. Theorem 1: relabel "PROVED" as "proved for naturals; at the builds a per-build chain certificate, general under a stated divisibility premise"; include the proof sketch in RESULT.md (currently only the statement).
6. §2.2/§4: the iota witness must compare against a core-evaluated `Ix.eval` (a core request), never a Python evaluator (twin).
7. §2.5/§7: state the post-stage-2 behaviour without the core (refuse models needing runtime extents, stated), since extents drive execution, not only checks.
8. §1.1/§0.2/§5: make the ledger agree: the 1-4534 replaceable sum (360 vs 335), the per-op column, and the gross deletion (§0.2 1.6-2.0k vs components 2.05-2.25k vs §5 1.8-2.2k).
9. §3/§6 quoted lines: `frontend.py:6407/9391/9438` -> `6394/9398/9440`; `grouped.py:158` -> `163`; `route.py:895/825` -> `899/830`; A9 wording (the tuple layout is on the `_gather` tensor); `soundness.py:132` is post-fix code. Fill §9 with this verdict.

## SHOULD-FIX

1. Reconcile AX `Aff` windows with stage 1's existing `Window` instruction (and `Label.shows`).
2. Split the prototype into three tasks (§4 above); the one-worker size is not credible.
3. B-diagonality: allow batch-statistics and loss reductions explicitly (stated premise), and define K's "normalisation" structurally (softmax vs unnormalised attention).
4. The "seven op lists" (§0.1) and "eight layout readers" counts: list them or say "≈4-7"; three of the seven quoted lines are not entry-move predicates.
5. State that the iota witness at "residue-covering shapes" costs one build per residue class (L^k classes, §8.5); give a cap and the refusal when exceeded.
6. §3.2 step 2/§8.1: a literal-factored split is a leaf; say plainly that GQA's G exponent is then measured, not derived, so the (1+√G)/2 remark does not follow from AX alone.
7. Stage 0 should not add a throwaway Python extents oracle that stage 2 deletes unless it also catches A4/A3 in release models today; otherwise skip it and go to the prototype.

## Overall verdict

**Accept with fixes.** The calculus is a sound design and the diagnosis of the traced-extent blind spot (A3/A4) and the concrete engine findings (A2, A5, A6, A8, A10; A1 as a stated-premise gap) are real and worth doing now. The case for the full build is weaker than RESULT.md argues: several history rows are misclassified, the ledger disagrees with itself, the `Ext` grammar and T1 as stated are not true or not in the core's language (domain, ceil mode, `mod`), Theorem 1 is sampled at builds rather than proved for symbolic extents, and two rule violations (a Python `Ix.eval` for the witness; an undefined core-less path after stage 2) must be closed. With MUST-FIX 1-9 applied and the prototype split, proceed with stage 0 and the first prototype task, and gate stages 2-4 on the measured Unproved rate.
