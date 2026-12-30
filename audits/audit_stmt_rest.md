# Statement audit: fold / transport / axis-image (D1–D7) and remaining deciders (O1, O2, W3–W5)

Branch `cl-stmt-fold`, head `daff038242e9de401dad0d51d39810405c17f503` (base origin/master `b7a039b`; commits f442fa7, 55c23d7, daff038).
Not landed. "Repro" = the new test fails on master's core/code (checked in a master worktree).

| Item | Repro | Fix | Test |
|---|---|---|---|
| D1 pick keeps non-plain axes | yes (`spread` expected, master `pick …`) | `AxisImage.classify` pick needs `picked`: last digit fixed, the rest plain own/cut over the other inputs; `pick_sound` | test_lineage_coordinates::test_a_pick_keeps_only_plain_remaining_axes |
| D2 offset by moving buffer read as δ-exact | yes | `transport._path` refuses `add` of a moving `Buf`; Path doc: one offset in both runs | test_lineage_coordinates::test_an_offset_by_a_moving_buffer_is_not_delta_exact |
| D3 fold.history removes repeated keys through non-append updates | yes (public API: (0, 1) vs (0,)) | `Fold.repeated` drops extras unless the whole update chain is `append`; python sends the chain; `history_sound` states it | test_depthmix::test_a_partial_equal_to_the_start_is_removed_only_through_appends |
| D4 concat part rolled along a feature axis placed | yes | `images._placements` needs bare-feature parts | test_lineage_coordinates::test_a_concat_part_rolled_along_a_feature_axis_is_not_placed |
| D5 axis-image block trusted from wire | wording | `block` doc states encoder trust | — (doc) |
| D6 fold scores keys/labels | statement | `scores` checks `over = features`; Radial/Keys state labels and `over` | covered by D3 test + claims |
| D7 transport/pins docs overstate | wording | Path, fixes_sound, Pins.Given docs corrected | — (doc) |
| O1 equivalent identifies param leaf by node | yes | `equivalent` refuses a param leaf off node 0; `equivalent_sound` states it, caller premise named | test_core::test_equivalence_reads_a_parameter_leaf_only_at_node_zero |
| O2 unsupported verdict without witness premise | yes (all-zero denominator: master `unsupported`) | `step_unbounded_support` generalised from lag 0 to any b_j > 0; verdict `unsupported` only if some weight ≠ 0; `stepBound_unsupported_unbounded` drops the premise; delayed denominator still refused | test_step_bound::test_an_unsupported_verdict_needs_a_supported_lag |
| W3 trailing tokens accepted on nine ops | yes (separate, transport.fixes) | `Protocol.whole` wraps all nine in `Queries.query` | test_core parametrized `separate_trailing`, `fixes_trailing` |
| W4 update_rank / overlaps docstrings | wording | say the theorems prove table entries only | — (doc) |
| W5 wellFormed not on every path | yes (product on duplicated op decided on master) | `Product.decideAt`, `Overlap.gram` (both branches) require `a.valid`; `decide_sound`, `gram_sound` conclude it | test_core::test_a_product_law_is_decided_only_on_a_well_formed_graph |

## Checks at daff038
- `python tools/lean_cache.py build`: no errors (full default targets); proofs sorry-free, `Axioms.lean` prints standard axioms (test_core axioms test passes).
- `python -m tensor_engine.claims --write`: regenerated `Generated/UpdateActions.lean` (claim text), committed.
- `pytest -n 3 tests/test_lineage_coordinates.py tests/test_depthmix.py tests/test_core.py tests/test_step_bound.py tests/test_claims*.py` (LAKE_RESTORE_ARTIFACTS=true): `4905 passed, 1 skipped, 5 warnings in 3335.15s (0:55:35)`, `lean skips: 0`.
- `python tools/behaviour_dump.py derivation --update`: `real 77m21.113s`, EXIT 0, `git status tests/golden` empty (byte-identical).
- `tools/lean_imports.py --write` not run successfully (needs oleans of heavy non-default modules); no imports changed.

## Reviews (Sonnet, separate, diff only)
- Round 1 at f442fa7: code NO MUST-FIX; statement NO MUST-FIX.
- Re-review at 55c23d7: code NO MUST-FIX; statement NO MUST-FIX. Should-fixes adopted in daff038: O2 kept the
  delayed-denominator refusal (generalised witness lag), W5 lookup path of `gram`, test comment/docstring, StepBound
  docstring, `equivalent_sound` caller premise. daff038's delta was not re-reviewed (no third round).
- Verdicts (`te/review`, `te/statement-review` success) not posted: `tools/verdict.py` gets HTTP 403 from this
  environment's proxy. Need posting by someone with status write access.

## Open (todo candidates, not done)
- `_path` drops grad for a moving buffer (conservative); `_bare_features` wider than needed; `plain` loses an extent-1
  copy after a pick; compose Split `append` along the chain for D3 precision.
