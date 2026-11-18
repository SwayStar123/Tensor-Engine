import sys, time
from brk_core import *
for pair in PAIRS:
    for node in NODES:
        t0 = time.time()
        get_moments(pair, node)
        print(pair, node, round(time.time() - t0, 1), flush=True)
