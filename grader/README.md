# Eval grader (t1 / t2 / t3)

Scripts and raw logs of the impartial grading of eval/t{1,2,3}-{codex,agy,opus} against master 6879f96.

- `t1/test_grader_repros.py`: the three defect repros (copied into each checkout's tests/); `t1/run_t1.sh <ref> <out>`:
  repros + named suites + every test file a t1 branch touches, then the derivation goldens' diff.
- `seed55*.py`: fuzzer ops seed 55 under every optimizer, gradient scale and the hunt's screen.
- `t2/kappa_recorder.py`: pytest plugin recording every tp.kappa / compare / reference / cross_arch return value
  bit-exactly per test; `t2/compare_records.py` diffs two recordings; `t2/bench.py`: forward timing.
- `t3/rope_tables.py`: rope table hashes under thread counts / default dtypes and an mpmath correctly-rounded check;
  `t3/test_grader_execdump.py` + `t3/diffgold.py`: the execution dump written inside pytest, diffed with the golden.
- `blind/`: the label-only diffs the blind quality reviewers saw; `label_map.json`: label -> branch.
- `logs/`: raw pytest logs and summaries.
