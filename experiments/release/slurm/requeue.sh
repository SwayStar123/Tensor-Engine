#!/bin/bash
# At most ~11.8 of a job's 12 h are work; the longest planned run (MEDIUM Llama, 9.1 h on 4 nodes) needs three jobs at a
# third of the assumed MFU. The cap 5 leaves room for that plus preemption and node-failure requeues (all counted in
# SLURM_RESTART_COUNT) and stops a crash or STOP loop.
RELEASE_MAX_REQUEUES=${RELEASE_MAX_REQUEUES:-5}

request_requeue() {
    local target=$1 count=${SLURM_RESTART_COUNT:-0}
    if ((count >= RELEASE_MAX_REQUEUES)); then
        echo "job $target was already requeued $count times (limit $RELEASE_MAX_REQUEUES): not requeueing again. The checkpoint is kept: inspect the run log, then resubmit" >&2
        return 1
    fi
    scontrol requeue "$target"
}
