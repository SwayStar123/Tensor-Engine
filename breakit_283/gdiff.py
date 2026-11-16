import re, sys, json
sys.path.insert(0, "/home/user/pr283")
def parse(path):
    sec = None; rules = None; cells = {}; stated = {}; header = None
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("=== "):
            sec = line[4:]; rules = None; header = None; continue
        if line.startswith("--- rules "):
            rules = line[10:]; header = None; continue
        if line.startswith("  stated=") and sec and rules is None:
            stated[sec] = eval(line[len("  stated="):]); continue
        if rules is not None and line.startswith("param "):
            header = line; cols = [m.start() for m in re.finditer(r"\S+(?: \S+)*", line)]
            names = re.findall(r"\S+(?: \S+)*", line)
            ei = names.index("eps"); s = cols[ei]; e = cols[ei+1] if ei+1 < len(cols) else None
            continue
        if header and line and not line.startswith("-") and rules is not None:
            if line.startswith("calc ") or line.startswith("sde "): header=None; continue
            pname = line.split()[0]
            cells[(sec, rules, pname)] = line[s:e].strip()
    return cells, stated
o, os_ = parse("/tmp/claude-0/s/old.txt"); n, ns = parse("/tmp/claude-0/s/new.txt")
changed = {k: (o[k], n[k]) for k in o if k in n and o[k] != n[k]}
print("cells old", len(o), "new", len(n), "common changed", len(changed), "only old", len(set(o)-set(n)), "only new", len(set(n)-set(o)))
json.dump({"|".join(k): v for k, v in changed.items()}, open("/tmp/claude-0/s/changed.json","w"))
secs_moved = {k[0] for k in changed}
lost = {s for s in os_ if s in ns and "eps-damped onset" in os_[s] and "eps-damped onset" not in ns[s]}
gained = {s for s in os_ if s in ns and "eps-damped onset" not in os_[s] and "eps-damped onset" in ns[s]}
kept = {s for s in os_ if s in ns and "eps-damped onset" in os_[s] and "eps-damped onset" in ns[s]}
print("sections with eps moved", len(secs_moved), "lost stmt", len(lost), "gained", len(gained), "kept", len(kept))
print("lost - moved", sorted(lost - secs_moved)[:20]); print("moved - lost", len(secs_moved - lost), sorted(secs_moved - lost)[:30])
print("kept & moved", sorted(kept & secs_moved)[:20])
from collections import Counter
print(Counter((a,b) for a,b in changed.values()).most_common(25))
