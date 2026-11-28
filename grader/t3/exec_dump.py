"""Write the execution dump of this checkout to argv[1] (never touches tests/golden), then diff with the golden."""
import difflib, sys
from tools import behaviour_dump
[(path, dump)] = behaviour_dump.golden_files("execution").items()
dump = dump() if callable(dump) else dump
open(sys.argv[1], "w").write(dump)
golden = open(path).read().splitlines()
lines = dump.splitlines()
changed = [l for l in difflib.unified_diff(golden, lines, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
print("changed golden lines (-):", sum(l.startswith("-") for l in changed), " (+):", sum(l.startswith("+") for l in changed))
