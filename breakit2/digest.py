"""Condense planted.py / entry_truth.py logs: verdict, margins, smallest probe, spectra, then the truth lines."""
import re
import sys

for path in sys.argv[1:]:
    print("==", path)
    for line in open(path):
        if "FutureWarning" in line or "warnings.warn" in line:
            continue
        if "'confirmed'" in line:
            m = re.search(r"'confirmed': (\w+), 'margins': (\([^)]*\)|None), 'refuted': (\w+)", line)
            sp = re.search(r"'spectra': (\[.*?\]), 'participation'", line)
            sm = re.search(r"'smallest': (\[.*?\]), 'spectra'", line)
            print(line.split(" {")[0], "| confirmed", m.group(1), "refuted", m.group(3), "| margins", m.group(2)[:70],
                  "| smallest", sm.group(1)[:150] if sm else None, "| spectra", sp.group(1)[:220] if sp else None,
                  "| partial" if "'partial': None" not in line else "")
        else:
            print("   ", line.rstrip()[:300])
