PART=experts  commit=6477bb22a4642ca00a49265558f4c0f08739a8e6 (cl-release-checks-v43; conformance code unchanged since 70ab28f per lead)
RESULT: SUCCESS. Exit code 0. deepseek_v41__experts.pkl present.
sha256: 5f268dfc45e9f794684af80bb222f2afe8f717b7d155b996f4d87497bfe50744
Peak RSS: 9282228 kB (time -v); last mem log line: DONE rss=6496052 kB peak=9282228 kB
Wall time: 16:25:44 (start 2026-11-27 11:17:08 UTC, end 2026-11-28 ~03:42 UTC)
History: run 1 = ImportError at startup (script dir on sys.path); run 2 = killed at the 2 h harness limit; run 3 (this) = detached, completed.
Time/RSS by frame: first ~1 h in validate.py probe/check_reference (fx interpreter), RSS 1.7-1.9 GB; the remaining ~15 h
mostly in _parametric_affine._strict_witness_uncached -> lp.py maximize -> highs_status (HiGHS), plus fixpoint.py walk/jump and
exponents.py; RSS cycles 4-9.3 GB with drops after fixpoint walks.
nproc=4
               total        used        free      shared  buff/cache   available
Mem:              15           0          14           0           0          15
Swap:              0           0           0
