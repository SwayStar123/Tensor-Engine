PART=experts  commit=70ab28fd052e08dda8ba35dd8f45a5271f28179d (run 2, with sys.path fix; run 1 was the ImportError at startup)
RESULT: NOT COMPLETED, no pkl. Killed by the 7200000 ms (2 h) background time limit; no exit code, no EXIT line in run.log,
time -v printed nothing. Not OOM: machine has 15 GB, peak RSS 5897536 kB (5.6 GB) at last sample.
Wall time: ~2h00 (start ~09:12 UTC, killed ~11:13). Last mem log sample 11:13:22, rss=3780896 kB.
Memory/time by frame (mem_experts.log): early RSS ~1.7-1.9 GB under validate.py probe/check_reference/run_reference
(torch.fx interpreter). From ~10:13 RSS rose 2.8 -> 5.1 -> 5.9 GB peak under
tensor_engine/_parametric_affine.py:211 _strict_witness_uncached -> lp.py:688 maximize -> lp.py:716 highs_status
(HiGHS LP solves, repeated). RSS grew ~30 MB per 15 s there, with periodic drops (e.g. 4.58 -> 3.86 GB at 11:12)
after fixpoint.py:525 walk / :569 jump. The run was still in that _strict_witness / fixpoint loop when killed.
nproc=4
               total        used        free      shared  buff/cache   available
Mem:              15           0          13           0           1          15
Swap:              0           0           0
