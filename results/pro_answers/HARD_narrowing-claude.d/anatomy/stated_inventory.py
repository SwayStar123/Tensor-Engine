import sys, ast, json, re
sys.path.insert(0, "/home/user/Tensor-Engine")
from pathlib import Path
from collections import defaultdict, Counter
from tools.formalization_map import stated_sites, decided_only
sites, computed = stated_sites()
dec = decided_only()
pkg = Path("/home/user/Tensor-Engine/tensor_engine")
# constants holding a Stated: id -> (module, name, line)
consts = {}
src = {}
for path in sorted(pkg.rglob("*.py")):
    text = path.read_text(encoding="utf-8"); src[path] = text
    tree = ast.parse(text)
    strs = {t.id: n.value.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str) for t in n.targets if isinstance(t, ast.Name)}
    for n in tree.body:
        v = n.value if isinstance(n, (ast.Assign, ast.AnnAssign)) else None
        if isinstance(v, ast.Call) and getattr(v.func, "id", getattr(v.func, "attr", None)) in ("Stated", "replace", "_checked", "checked"):
            tgt = n.target if isinstance(n, ast.AnnAssign) else n.targets[0]
            if not isinstance(tgt, ast.Name): continue
            a0 = v.args[0] if v.args else None
            nm = a0.value if isinstance(a0, ast.Constant) else (strs.get(a0.id) if isinstance(a0, ast.Name) else None)
            kws = {k.arg for k in v.keywords}
            consts[tgt.id] = dict(module=str(path.relative_to(pkg)), name=nm, line=n.lineno, func=getattr(v.func, "id", getattr(v.func, "attr", None)), kws=sorted(kws - {None}))
# references of each constant id, with context
cats = [("Under", r"Under\(\s*\(?[^)]*\b%s\b"), ("read_under", r"read_under\([^)]*\b%s\b"), ("pick/independent", r"(pick|broadcast_pick|_independent)\([^)]*\b%s\b")]
refs = defaultdict(list)
for path, text in src.items():
    lines = text.split("\n")
    mod = str(path.relative_to(pkg))
    # enclosing function per line
    tree = ast.parse(text)
    encl = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for ln in range(node.lineno, node.end_lineno + 1):
                encl.setdefault(ln, []).append((node.lineno, node.name))
    for i, line in enumerate(lines, 1):
        code = line.split("#")[0]
        for cid in set(re.findall(r"\b[A-Z][A-Z0-9_]{3,}\b", code)):
            if cid in consts and not (consts[cid]["module"] == mod and consts[cid]["line"] == i):
                if re.match(r"\s*(from|import)\b", code) or (code.strip().startswith(cid) and code.strip().rstrip(",") == cid) or re.match(r"^\s+[A-Z0-9_, ]+[,)]?\s*$", code) and "(" not in code:
                    continue
                fn = max(encl.get(i, [(0, "<module>")]))[1]
                ctx = "Under" if re.search(r"\bUnder\(", code) else "read_under" if "read_under(" in code else "pick" if re.search(r"\b(pick|broadcast_pick|_independent|unit_average|coherent_sum)\(", code) else "decide" if "decide(" in code or "Decided(" in code else "other"
                refs[cid].append((mod, i, fn, ctx, code.strip()[:150]))
out = {"n_names": len(sites), "n_computed_sites": len(computed), "computed": computed, "decided_only": sorted(dec), "names": {}}
byname = defaultdict(list)
for cid, c in consts.items():
    if c["name"]: byname[c["name"]].append(cid)
for name, info in sorted(sites.items()):
    ids = byname.get(name, [])
    out["names"][name] = dict(sites=info["sites"], consequence=info["consequence"], special=info["special_cases"], ids=ids,
                              defs=[consts[i] for i in ids], refs=[r for i in ids for r in refs.get(i, [])])
json.dump(out, open("<scratchpad>/nar/anatomy/stated_inventory.json", "w"), indent=1)
print(len(sites), "names;", len(computed), "computed-name sites;", len(dec), "decided-only;", len(consts), "constants")
print(Counter(s.split(":")[0].split(".")[0] if True else 0 for info in sites.values() for s in info["sites"][:1]).most_common(40))
print(computed[:40])
noid = [n for n, v in out["names"].items() if not v["ids"]]
print(len(noid), "names without a module constant:", noid[:60])
