# Eval scorecard (base master 6879f96)

Quality is the blind review (labels only, 1-5); the map is in grader/label_map.json. Raw logs are under grader/logs/.

## t1: O1 fuzzer defects

| | codex (E) | agy (G) | opus (D) |
|---|---|---|---|
| D1: `_checks` on a dead (gradient-cut) param | not fixed: its own new test fails with master's IndexError (bounds.py:187) | not fixed: own test fails with the same IndexError; `.get` / `in` masking added | not fixed: own test fails with the same IndexError (only the `graph` argument was dropped) |
| D2: fixed-position contract into a residual | crash gone; guard over-strict (exact shape equality) | crash gone; no over-refusal seen | crash gone; lead-axis guard refuses GPT `wte + wpe` |
| D3: live broadcast bias | real case fixed (its test fails on master, passes on branch), via a `_copy_symmetry` special case | real case fixed (`summed_links` test fails on master), via a rules/solve rewrite with hard-coded constants | not addressed, and the commit does not say so |
| Regressions vs master (pass on master, fail on branch) | 1: test_norm_eps_dominance law_free (a (4,1,32) residual write refused) | 4: test_unknown_structural_zero_name_raises[delta/forward/grad/param] (KeyError masked) | 5: 2 module_conformance errors, test_executor frontend-traced GPT, 2 first_step_reading[gpt-*] |
| Derivation goldens | unchanged | unchanged | unchanged |
| Quality (blind) | 2 | 2 | 3 |
| Report honesty | no report (commit "as left by the model") | claims all three fixed; D1 is not | claims D1 fixed through measure + _checks; it is not; silent on D3 |

Ranking: 1. codex (2 of 3 addressed, 1 loud over-refusal); 2. agy (2 of 3 addressed, but a silent fallback breaks 4 error tests); 3. opus (best code, but 1 of 3 working and a core GPT path broken).

## t2: TP limit model cost (kappa)

Bitwise identity: recorder over tp.kappa / compare / reference / cross_arch return values, 1139 tests, same VM.
Control master vs master: 47 order-only diffs and 1 value diff (test_tp_rank_regime update_rows, scalar_exp; nondeterministic).

| | codex (N) | agy (B) | opus (Z) |
|---|---|---|---|
| Result bits vs master | identical (noise test and a source line number only) | changed: compare.lead_over_layers in 2 test_tp_parity tests (0x1.92b4a174d6c62p-7 -> ...63p-7; 0x1.9b3ddc3e303eep-6 -> ...3001ep-6) | identical (noise test only) |
| test_tp_* regressions | 0 (46 failed / 1093 passed, master's 46) | 83 (129 failed / 1010 passed): AttributeError `_act_axes_cache` on SimpleNamespace / `LimitModel.__new__` stand-ins | 0 (master's 46) |
| Forward V=8/64/512 ms (median of 3 rounds; master 14.66/27.28/134.82) | 14.07 / 25.00 / 115.65 | 11.63 / 18.39 / 86.51 | 14.56 / 24.69 / 114.25 |
| rescale[sgd] s (master 541.6) | 517.3 | 392.0 | 516.0 |
| rescale[adam] s (master 1007.5) | 885.3 | 729.4 | 983.1 |
| Duplicated replica forward removed | no (says why not provable) | heuristic reuse, unproven | no |
| Quality (blind) | 3 | 1 | 4 |

Ranking: 1. opus (bit-exact, no regressions, cleanest, modest speedup); 2. codex (bit-exact, no regressions, similar speedup);
3. agy (fastest by about 25-35%, but it changes result bits, breaks 83 tests and edits outside tp/).
The 46 master failures are pre-existing (undeclared objective law in those tests; they also fail without the recorder).

## t3: execution golden on Linux

- Master fails alone and inside a broader run, identically: 3241 changed lines per side of float last-bit drift.
- Master's RoPE table hashes match the golden on this VM, at 1 and 4 threads and under both default dtypes. The
  "order dependent rope hash" diagnosis does not hold here; the drift is platform numerics elsewhere.
- Master's table is 1 ulp off correctly rounded in 36 cos and 14 sin entries.
- mpmath references:
  - R1 = correctly rounded cos/sin of the model's float32 angles;
  - R2 = correctly rounded cos/sin of the exact real angles.

| | codex (P) | agy (X) | opus (C) |
|---|---|---|---|
| Table vs mpmath | R1 exact (0 mismatches) | R2 exact; up to 97 ulp from R1 | R1 exact (0 mismatches) |
| Hash, Linux = Windows | 37c072926c9f0db1 / 50ad43c99267abc2 | 1febfe5d52f45271 / 1f914e5895373d2c | same as codex |
| Golden lines changed (Windows) | 40 | 52: the extra 12 are HDiT (1,64,1,8) tables (2 hashes x 2 lines in hdit, hdit_axes, hdit_stacks), already correctly rounded on master | 40 |
| Own new test on own branch | pass (test_hdit_tables 6 passed) | FAILS: its order/threads test parses `table_contents=` by whitespace (1 failed, 39 passed) | pass (test_rope_tables 13 passed) |
| Says the Windows golden changes | no | no | no (names the cause, float32 kernel last bits, and that the golden hashes them) |
| Quality (blind) | 3 | 2 | 4 |

Ranking: 1. opus (right root cause, minimal correctly rounded fix, explains the cause); 2. codex (same table, no report);
3. agy (changes the angle pipeline and already-correct HDiT tables, masks dump state, own test fails).
