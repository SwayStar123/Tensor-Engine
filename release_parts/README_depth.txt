PART=depth, model deepseek_v41, commit run: 70ab28fd052e08dda8ba35dd8f45a5271f28179d (branch cl-release-checks-v43)
Result: FAILED, no pkl. Not retried.
Exit code: none. The harness background-job limit (7200000 ms) killed the whole command at ~7205 s wall (started 09:15:46, killed ~11:15:50); run.log has no time -v block and no DONE line in the mem log.
Peak RSS: 5198416 kB (5.0 GiB) per last mem log line (VmHWM); RSS at kill 4846060 kB. Not an OOM (box: 15 GiB). time -v output unavailable (killed).
nproc: 4. free -g: total 15, used 0, free 13-15.
Wrapper: /tmp/memwatch.py with sys.path.insert(0, os.getcwd()) added after imports, per lead's message. Stack frames in mem log are truncated to the innermost 10.
Where time/memory goes (tests/test_release_checks.py module_conformance -> validate.py):
- 09:15-10:52 RSS 1.7 -> ~2.9 GB, peak 3.4 GB: conformance probes (validate.py check_reference / probe / _class_changes, torch fx interpreter, autograd backward, grouped_linear, rope). Slow but flat.
- 10:52-10:54 RSS 2.9 -> 5.1 GB (peak 5.2 GB): frontend.py _leaf_function / rms_norm then validate.py read/_class_changes.
- 10:55:40 RSS ~4.6 GB: provenance.py _init_provenance -> _sweep -> primitives/rope.py:164 lineage -> lineage.py pair/paired.
- 10:56:41 -> kill (~19 min, RSS flat 4.6-4.85 GB, no further growth): stuck CPU-bound in exponents.py _choose (recursion at line 878, depth >= 9) -> _positive_ray (876/895/901/915), Fraction arithmetic, Exponent __hash__/__sub__/le/_powers_le, primitives/base.py:2130 visible_k. Last 30 log lines are all this. This is a time blowup (non-terminating or exponentially slow exact-rational search), not a memory blowup.
