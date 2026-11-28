import difflib, sys
g = open(sys.argv[1]).read().splitlines(); d = open(sys.argv[2]).read().splitlines()
ch = [l for l in difflib.unified_diff(g, d, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
print(f"changed golden lines: -{sum(l.startswith('-') for l in ch)} +{sum(l.startswith('+') for l in ch)}")
if len(sys.argv) > 3: open(sys.argv[3], "w").write("\n".join(ch) + "\n")
