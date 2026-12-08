"""Cache hit rate per derivation over master history: which (commit, derivation) pairs a manifest keeps valid.

usage: python -m probe.hitrate SINCE UNTIL codedeps.json [codedeps.json ...]

A commit touching formal/ (Lean core, Gen.lean), a non-.py file under tensor_engine/ or the packaging files
invalidates every derivation. A changed engine function invalidates a derivation that ran it (or its enclosing
function), or whose code loads its last name (an added override or a shadowing def is called by that name). A changed
module-level statement invalidates when the derivation loads a name it binds; an import or other statement, when the
derivation ran code in that file."""
import json
import sys

from probe.changed import changed, git

ALL = ("formal/", "pyproject.toml", "requirements", "setup.")


def commits(since, until):
    out = []
    for line in git("log", "--first-parent", "--format=%h %cs", until).splitlines():
        h, day = line.split()
        if day < since:
            break
        out.append(h)
    return out


def invalidates(change, deps):
    f, q = change
    files = {c[0] for c in deps["code"]}
    if q.startswith("<module>:"):
        name = q.split(":", 1)[1]
        return f in files if name in ("import", "*") else name in deps["names"]
    ran = {tuple(c) for c in deps["code"]}
    outer = q.split(".<locals>.")
    return any((f, ".<locals>.".join(outer[:i + 1])) in ran for i in range(len(outer))) or \
        q.rsplit(".", 1)[-1] in deps["names"]


def main(since, until, *paths):
    deps = {n: d for p in paths for n, d in json.load(open(p)).items()}
    rows = {}
    for h in commits(since, until):
        touched = git("diff", "--name-only", f"{h}^", h).split()
        if any(t.startswith(ALL) or t.startswith("tensor_engine/") and not t.endswith(".py") for t in touched):
            rows[h] = {n: True for n in deps}
        elif any(t.startswith("tensor_engine/") for t in touched):
            ch = changed(h)
            rows[h] = {n: any(invalidates(c, d) for c in ch) for n, d in deps.items()}
        else:
            rows[h] = {n: False for n in deps}
    total = len(rows)
    engine = [h for h, r in rows.items() if any(r.values())]
    print(f"{total} master commits since {since}; {len(engine)} invalidate at least one derivation")
    for n in deps:
        hit = sum(not r[n] for r in rows.values())
        print(f"{n}: valid after {hit}/{total} commits ({hit / total:.0%})")
    allhit = sum(not v for r in rows.values() for v in r.values()) / (total * len(deps))
    print(f"mean over derivations: {allhit:.0%}")
    json.dump(rows, open("/home/user/results/hitrate_rows.json", "w"))


if __name__ == "__main__":
    main(*sys.argv[1:])
