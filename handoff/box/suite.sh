#!/bin/bash
# suite.sh NAME REF: the whole suite (one command, -n 14) on REF, raw log merge/NAME.suite.raw
. /home/user/venv/bin/activate; . /home/user/.elan/env
export LEADRUN=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
N=$1; R=$2; W=/home/user/w/suite-$N; RAW=/home/user/lead/merge/$N.suite.raw
cd /home/user/Tensor-Engine && git fetch -q origin; rm -rf $W; git worktree prune; git worktree add --detach $W $R >/dev/null 2>&1; cd $W || { echo BAD_REF; exit 1; }
echo "SUITE HEAD $(git rev-parse HEAD) $(date -u +%H:%M)"
pip install -q -e '.[torch,dev]' -r tests/requirements-corpus.txt --no-build-isolation >/dev/null 2>&1 || pip install -q psutil
/home/user/lead/capped.sh telean $(command -v python) tools/build_core.py | tail -1
LEANSLOTS="9 0 1 2" LT=8 /home/user/lead/lean.sh TensorEngine PrimCheck.Parse > $RAW.lean 2>&1; echo "LEAN_EXIT $? $(date -u +%H:%M)"
sudo -n systemctl set-property suite.slice MemoryMax=29G; touch /home/user/lead/SUITE_RUNNING
/home/user/lead/capped.sh suite $(command -v python) -m pytest -n 14 --dist loadfile --basetemp=/home/user/tmp/suite-$N -v --tb=short --memory-budget 26 > $RAW 2>&1
echo "EXIT $? $(date -u +%H:%M)"; grep -E '^(FAILED|ERROR)' $RAW | cut -c1-240; grep -E '[0-9]+ (passed|failed|error)' $RAW | tail -1; rm -rf /home/user/tmp/suite-$N; rm -f /home/user/lead/SUITE_RUNNING; echo SUITE_DONE
