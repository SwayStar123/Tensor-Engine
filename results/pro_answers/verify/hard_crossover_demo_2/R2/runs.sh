#!/bin/bash
# one process at a time; probe.py width log2lr steps_run sched_steps mode seed out [B] [S] [bias_mult]
r() { name=$1; shift; python probe.py "$@" $name.json > $name.out 2>&1; }
r p_w64_real      64 -8 16 256 real 1
r p_w128_lr9     128 -9 24 256 real 1
r p_w128_lr7     128 -7 12 256 real 1
r p_w128_demo    128 -8 20 512 real 1
r p_w128_perm    128 -8 24 256 perm 1
r p_w128_iid     128 -8 16 256 iid 1
r p_w128_unif    128 -8 16 256 uniform 1
r p_w128_B2      128 -8 16 256 real 1 2 64
r p_w128_S16     128 -8 16 256 real 1 8 16
r p_w128_bias1   128 -8 16 256 real 1 8 64 1
r p_w128_bias256 128 -8 16 256 real 1 8 64 256
r p_w128_seed2   128 -8 16 256 real 2
r p_w32_real      32 -8 16 256 real 1
