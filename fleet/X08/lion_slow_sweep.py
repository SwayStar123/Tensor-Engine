"""The slow-memory sign sweep of `duration_sweep.py` on a lower lr grid (its tuned lr lies below the default one).
Run: python fleet/X08/lion_slow_sweep.py"""
import sys

import duration_sweep

duration_sweep.GRID = [2.0 ** (k / 2) for k in range(-44, -8)]
sys.argv = [sys.argv[0], "fleet/X08/lion_slow_sweep.json", "lion_slow"]
duration_sweep.main()
