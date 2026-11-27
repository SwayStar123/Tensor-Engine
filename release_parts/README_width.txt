PART=width  RESULT=FAILED (no pkl): killed by the harness at its 2 h background time limit, not a crash or OOM.
commit run: 70ab28fd052e08dda8ba35dd8f45a5271f28179d
sha256: none (results/release_status/deepseek_v41__width.pkl was never written)
exit code: none recorded. The wrapper shell was killed, so run.log has no EXIT= line and no time -v block.
peak RSS: 8988172 kB (8.6 GiB, VmHWM, last mem-log line 11:12:51 rss=6878368 kB peak=8988172 kB). time -v not available (killed).
wall time: ~2h00m (started 09:12:50, killed ~11:13). nproc=4. free -g: 15 GiB total, 13 free, no swap.
Launches: attempt 1 failed in 0.03 s with ModuleNotFoundError 'tests' (/tmp on sys.path, not repo root; run_attempt1_importerror.log).
Attempt 2 is the measured run: same wrapper, only PYTHONPATH=. added (lead later confirmed this is not a retry).

Memory: RSS is not monotonic; it climbs in steps then plateaus at 6.8-8.4 GB, with no leak to the limit.
 09:13:19  0 -> 1.1 GB   graph build: lineage.py spread_piece (dataclasses.replace)
 09:36-37  1.7 -> 2.9 GB validate.py check_reference (run_reference/run_node probe) and torch.testing compare
 10:21:36-51  2.7 -> 6.2 GB  autograd backward, then fused_reference.py matmul in check_reference (validate.py:2604)
 10:24:21  6.1 -> 8.1 GB  validate.py:3128 _gradient_signal (_module_measure -> module_conformance), torch.autograd.grad
 10:43:06 and 10:45:51  ~7 -> 8.2-8.4 GB  again _gradient_signal autograd.grad, freed ~1 GB right after
 10:46 -> 11:12  oscillates 6.8-7.6 GB inside module_conformance (tests/test_release_checks.py:102): _module_measure, _class_changes, check_reference
Main thread was still inside validate.module_conformance -> _module_measure (probe/_class_changes/_gradient_signal) at the kill, so the part needs more than 2 h on 4 cores. It is time-bound, not memory-bound.
Peak RSS is driven by validate.py _gradient_signal and check_reference backward (fp64 reference).
