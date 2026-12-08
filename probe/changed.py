"""Per master commit touching tensor_engine/: the changed (file, qualname) set, '<module>' for lines outside any def."""
import ast
import json
import re
import subprocess
import sys


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout


def spans(source):
    """(start, end, qualname) of every def, innermost last; class bodies outside methods count as '<module>'."""
    out = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = prefix + child.name
                start = min([d.lineno for d in child.decorator_list] + [child.lineno])
                out.append((start, child.end_lineno, q))
                walk(child, q + ".<locals>.")
            elif isinstance(child, ast.ClassDef):
                walk(child, prefix + child.name + ".")
            else:
                walk(child, prefix)
    walk(tree, "")
    return out


_TOP = {}


def toplevel(source):
    if source not in _TOP:
        _TOP[source] = _toplevel(source)
    return _TOP[source]


def _toplevel(source):
    """(start, end, names) of each top-level statement; a class body's lines name the class."""
    out = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = {node.name}
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = {"import"}
        else:
            names = {"*"}
        start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
        out.append((start, node.end_lineno, names))
    return out


def owner(sp, line):
    best = None
    for s, e, q in sp:
        if s <= line <= e and (best is None or s >= best[0]):
            best = (s, q)
    return best[1] if best else "<module>"


def changed(commit):
    out = set()
    files = [f for f in git("diff", "--name-only", f"{commit}^", commit, "--", "tensor_engine").split() if f.endswith(".py")]
    for f in files:
        old, new = git("show", f"{commit}^:{f}"), git("show", f"{commit}:{f}")
        so, sn = spans(old) if old else [], spans(new) if new else []
        if so is None or sn is None:
            out.add((f, "<module>"))
            continue
        for m in re.finditer(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", git("diff", "-U0", f"{commit}^", commit, "--", f), re.M):
            a, b, c, d = int(m[1]), int(m[2] or 1), int(m[3]), int(m[4] or 1)
            for src, sp, lines in ((old, so, range(a, a + b) if b else [a]), (new, sn, range(c, c + d) if d else [c])):
                if not src:
                    continue
                top = toplevel(src)
                for line in lines:
                    q = owner(sp, line)
                    if q == "<module>" or "." in q and q.split(".")[0] in {n for s_, e_, ns in top for n in ns
                                                                          if s_ <= line <= e_} and "<locals>" not in q and not any(s_ <= line <= e_ and q.split(".")[-1] for s_, e_, _ in sp):
                        names = [ns for s_, e_, ns in top if s_ <= line <= e_]
                        for n in (names[0] if names else {"*"}):
                            out.add((f, "<module>:" + n))
                    else:
                        out.add((f, q))
    return sorted(out)


if __name__ == "__main__":
    n = int(sys.argv[2])
    commits = git("log", f"-{n}", "--format=%h", "origin/master", "--", "tensor_engine").split()
    json.dump({c: changed(c) for c in commits}, open(sys.argv[1], "w"))
