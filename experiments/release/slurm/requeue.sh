#!/bin/bash
# A job's work is at most ~11.8 h of its 12 h limit. The longest planned run (MEDIUM Llama, sweep.py: 9.1 h on 4 nodes at
# the assumed MFU) takes one job; at a third of the assumed MFU it takes three (two requeues). The literal cap 5 is chosen
# from this arithmetic: it leaves room for preemption and node-failure requeues, which also count in SLURM_RESTART_COUNT,
# but stops a crash or STOP loop.
RELEASE_MAX_REQUEUES=${RELEASE_MAX_REQUEUES:-5}

request_requeue() {
    local target=$1 count=${SLURM_RESTART_COUNT:-0}
    if ((count >= RELEASE_MAX_REQUEUES)); then
        echo "job $target was already requeued $count times (limit $RELEASE_MAX_REQUEUES): not requeueing again. The checkpoint is kept: inspect the run log, then raise RELEASE_MAX_REQUEUES and resubmit" >&2
        return 1
    fi
    scontrol requeue "$target"
}
