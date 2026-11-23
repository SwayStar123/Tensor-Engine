#!/bin/bash
python kappa.py 128 8 64 > kappa_w128_S64.out 2>&1
python probe.py 128 -8 12 256 real 1 p_w128_bias256.json 8 64 256 > p_w128_bias256.out 2>&1
python probe.py 128 -8 12 256 real 1 p_w128_B2.json 2 64 > p_w128_B2.out 2>&1
python probe.py 128 -8 12 256 real 1 p_w128_S16.json 8 16 > p_w128_S16.out 2>&1
python probe.py 128 -8 12 256 real 1 p_w128_bias1.json 8 64 1 > p_w128_bias1.out 2>&1
python kappa.py 64 8 64 > kappa_w64_S64.out 2>&1
