PART=experts  commit=70ab28fd052e08dda8ba35dd8f45a5271f28179d
RESULT: FAILED at startup, no pkl. Exit code 1. Wall time 0:00.04.
Peak RSS: 14600 kB (time -v); last mem log line rss=13724 kB.
Cause: /tmp/memwatch.py run as a script puts /tmp (not the repo root) on sys.path, so
runpy cannot import 'tests' (ModuleNotFoundError: No module named 'tests'). tests.release_status never started;
no memory data. Not retried per instructions; rerun needs PYTHONPATH=. (or cwd on sys.path).
nproc=4
               total        used        free      shared  buff/cache   available
Mem:              15           0          13           0           1          15
Swap:              0           0           0
