"""`watch.py` (diagnosis, unchanged) under `fs_zipf.install(LAW)`.

    python watch_zipf.py LAW MODEL BATCH SEQ RATIOS SEEDS BASE_EPS OUT.json THREADS
"""
import sys

import torch

import fs_zipf
import watch
from tensor_engine.torch_optim import DEFAULT_EPS

a = sys.argv
fs_zipf.install(a[1])
torch.set_num_threads(int(a[9]))
watch.main(a[2], int(a[3]), int(a[4]), [int(x) for x in a[5].split(",")], [int(x) for x in a[6].split(",")],
           DEFAULT_EPS if a[7] == "default" else float(a[7]), a[8], [])
