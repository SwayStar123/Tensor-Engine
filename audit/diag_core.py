"""Diagnosis: the core's raw reply lines about nondegenerate reads / divisors for cached mutant emissions."""
import pickle
import sys
from tensor_engine import core

SCR = "/tmp/claude-0/s/828641313035/scratchpad/mut_cache"
for name in sys.argv[1:]:
    em = pickle.load(open(f"{SCR}/{name}.pkl", "rb"))
    for e in em:
        reply = core.ask("cert\n" + e.text)
        open(f"/tmp/claude-0/s/828641313035/scratchpad/diag_core_{name}.reply", "w").write(reply)
        print(f"=== {name}: {reply.splitlines()[0]}")
        seen = 0
        for line in reply.splitlines():
            if any(k in line for k in ("nondegenerate", "rejected", "divisor", "violates")) and seen < 25:
                print("  ", line[:400])
                seen += 1
