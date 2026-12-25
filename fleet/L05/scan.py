"""Test-only symbols of tensor_engine/: top-level functions, classes and constants no shipped code reaches.

Stdlib ast only. Liveness is reachability from: module-level code of tensor_engine/, everything in tools/ and
experiments/, tensor_engine.__all__, dynamic claim exports and self-registering subclasses. A symbol nothing live
reaches is `test-only` when tests/ reach it (directly or through other test-only symbols), else `unreferenced`.
Names resolve through imports (aliases, relative, star); an unresolved attribute or identifier-shaped string counts
for every symbol of that name (errs towards live). Methods and class attributes are not symbols.

    python fleet/L05/scan.py > fleet/L05/REPORT.md
"""
import ast
import functools
import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELD = ("frontend.py", "solve.py", "calculus.py", "validate.py", "primitives/base.py", "step_constants.py", "sde.py",
        "rulelang/", "roundoff.py")
KEPT_EXPERIMENTS = ("experiments/release/", "experiments/demos/")
IDENTIFIER_PATH = re.compile(r"[A-Za-z_][\w.:]*\Z")
TESTS_SHOWN = 8


def area(path):
    if path.startswith("tensor_engine/"):
        return "engine"
    if path.startswith("tests/"):
        return "tests"
    if path.startswith("tools/") or path.startswith(KEPT_EXPERIMENTS):
        return "kept"
    return "other"


def module_name(path):
    parts = path[:-3].split("/")
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def statements(body):
    """Top-level statements, looking through if / try / with."""
    for node in body:
        if isinstance(node, (ast.If, ast.Try, ast.With)):
            blocks = [node.body, getattr(node, "orelse", []), getattr(node, "finalbody", [])]
            blocks += [h.body for h in getattr(node, "handlers", [])]
            if isinstance(node, ast.If):
                yield ast.Expr(node.test)
            for block in blocks:
                yield from statements(block)
        else:
            yield node


def targets(node):
    found = node.targets if isinstance(node, ast.Assign) else [node.target]
    return [n.id for t in found for n in ast.walk(t) if isinstance(n, ast.Name)]


def docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                yield first.value


class File:
    def __init__(self, path):
        self.path, self.module, self.area = path, module_name(path), area(path)
        self.package = self.module if path.endswith("__init__.py") else self.module.rpartition(".")[0]
        self.tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        self.defs, self.imports, self.stars, self.units = {}, {}, [], []
        for node in statements(self.tree.body):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.bind(node, top=True)
                continue
            names = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [node.name]
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                names = targets(node)
            for name in names:
                self.defs.setdefault(name, []).append(node)
            self.units.append((names[0] if names else None, node))
        for node in ast.walk(self.tree):  # function-local imports, read as module bindings
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.bind(node, top=False)

    def bind(self, node, top):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.partition(".")[0]
                self.imports.setdefault(bound, (alias.name if alias.asname else bound, None))
            return
        package = self.package.split(".")
        base = package[:len(package) - node.level + 1] if node.level else []
        source = ".".join(base + ([node.module] if node.module else []))
        for alias in node.names:
            if alias.name == "*":
                self.stars.append(source)
            elif top or (alias.asname or alias.name) not in self.defs:
                self.imports.setdefault(alias.asname or alias.name, (source, alias.name))


@functools.cache
def resolve_cached(module, name):
    return resolve(files, module, name)


def resolve(files, module, name, seen=()):
    """The (module, name) defining `name` as seen from `module`, or None."""
    file = files.get(module)
    if file is None or (module, name) in seen:
        return None
    if name in file.defs:
        return module, name
    seen += ((module, name),)
    if name in file.imports:
        source, original = file.imports[name]
        return resolve(files, source, original, seen) if original else None
    for source in file.stars:
        if found := resolve(files, source, name, seen):
            return found
    return None


def imported_module(files, file, name):
    """The repo module the local `name` is bound to, if any."""
    if name not in file.imports:
        return None
    source, original = file.imports[name]
    candidate = f"{source}.{original}" if original else source
    return candidate if candidate in files else None


def references(files, file, node, skip):
    """(resolved key or ('*', name), line) for each reference under `node`."""
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            if key := resolve_cached(file.module, n.id):
                yield key, n.lineno
        elif isinstance(n, ast.Attribute):
            owner = imported_module(files, file, n.value.id) if isinstance(n.value, ast.Name) else None
            key = resolve_cached(owner, n.attr) if owner else None
            if not (owner and key is None and n.attr not in by_name):
                yield key or ("*", n.attr), n.lineno
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip:
            if IDENTIFIER_PATH.match(n.value):
                for part in re.split(r"[.:]", n.value):
                    yield ("*", part), n.lineno


def span(nodes):
    return ", ".join(f"{n.lineno}-{n.end_lineno}" if n.end_lineno != n.lineno else str(n.lineno) for n in nodes)


def kind(node):
    return {ast.ClassDef: "class", ast.FunctionDef: "def", ast.AsyncFunctionDef: "def"}.get(type(node), "const")


paths = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
files = {f.module: f for f in map(File, (p for p in paths if not p.startswith(("results/", "fleet/"))))}
engine = [f for f in files.values() if f.area == "engine"]
symbols = {(f.module, name): nodes for f in engine for name, nodes in f.defs.items()
           if not (name.startswith("__") and name.endswith("__"))}
by_name = defaultdict(list)
for key in symbols:
    by_name[key[1]].append(key)

init = files["tensor_engine"]
exports = ast.literal_eval(init.defs["_EXPORTS"][0].value)
public_modules = ast.literal_eval(init.defs["_MODULES"][0].value)
roots = {(f"tensor_engine.{m}", n) for m, names in exports.items() for n in names}
roots |= {k for k in symbols if k[0].removeprefix("tensor_engine.") in public_modules and not k[1].startswith("_")}
registering = set()  # classes whose subclasses register themselves
for f in engine:
    dynamic_all = "__all__" in f.defs and not isinstance(f.defs["__all__"][0].value, (ast.List, ast.Tuple))
    for name, nodes in f.defs.items():
        if dynamic_all and any(isinstance(n, (ast.Assign, ast.AnnAssign)) for n in nodes):
            roots.add((f.module, name))  # may be exported by value (claim_exports and the like)
        for n in nodes:
            if isinstance(n, ast.ClassDef) and any(
                    isinstance(m, ast.FunctionDef) and m.name == "__init_subclass__" for m in n.body):
                registering.add((f.module, name))

edges = defaultdict(set)  # engine symbol -> keys its body references
test_refs = defaultdict(set)  # key -> (path, unit name or None)
other_refs = defaultdict(set)  # key -> experiments outside release / demos
bases = {}
for f in files.values():
    skip = {id(d) for d in docstrings(f.tree)}
    for unit, node in f.units:
        own = (f.module, unit) if f.area == "engine" and (f.module, unit) in symbols else None
        for key, line in references(files, f, node, skip):
            for target in (by_name[key[1]] if key[0] == "*" else [key]):
                if target not in symbols or target == own:
                    continue
                if f.area == "tests":
                    test_refs[target].add((f.path, unit))
                elif f.area == "other":
                    other_refs[target].add(f.path)
                elif own:
                    edges[own].add(target)
                else:
                    roots.add(target)
        if own and isinstance(node, ast.ClassDef):
            bases[own] = {resolve_cached(f.module, b.id) for b in node.bases if isinstance(b, ast.Name)}
    for name, (source, original) in f.imports.items():  # an import at module level
        key = resolve(files, source, original) if original else None
        if key in symbols and key[0] != f.module:
            if f.area == "tests":
                test_refs[key].add((f.path, "<import>"))
            elif f.area == "other":
                other_refs[key].add(f.path)
            elif f.area == "kept":
                roots.add(key)

changed = True
while changed:  # subclasses of a self-registering class register too
    changed = False
    for key, parents in bases.items():
        if key not in registering and parents & registering:
            registering.add(key)
            changed = True
roots |= {k for k in registering if k in symbols}


def closure(start, step):
    seen, stack = set(start), list(start)
    while stack:
        for nxt in step(stack.pop()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


live = closure(roots & symbols.keys(), lambda k: edges[k])
experiment_live = closure({k for k in other_refs if k not in live}, lambda k: edges[k] - live)
test_only = closure({k for k in test_refs if k not in live and k not in experiment_live},
                    lambda k: edges[k] - live - experiment_live)
unreferenced = symbols.keys() - live - experiment_live - test_only

# the tests that die: units of tests/ that reach the symbol, through test helpers
test_files = {f.path: f for f in files.values() if f.area == "tests"}
helper_users = defaultdict(set)  # (test module, helper name) -> (path, unit)
for f in test_files.values():
    for unit, node in f.units:
        for n in ast.walk(node):
            name = n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute) else None
            key = resolve_cached(f.module, name) if name else None
            if key and files[key[0]].area == "tests" and key != (f.module, unit):
                helper_users[key].add((f.path, unit))


def is_test(path, unit):
    return unit is not None and unit.lower().startswith("test") and Path(path).name.startswith("test_")


def dying(key):
    reached = closure(test_refs[key], lambda u: () if is_test(*u) or u[1] in (None, "<import>")
                      else helper_users[(module_name(u[0]), u[1])])
    tests = sorted(f"{p}::{u}" for p, u in reached if is_test(p, u))
    plants = sorted({p for p, _ in reached if p.startswith("tests/plants/")})
    loose = sorted({p for p, u in reached if u is None and not p.startswith("tests/plants/")})
    uses = {p for p, u in reached if u != "<import>"}
    imports = sorted({p for p, u in reached if u == "<import>"} - uses)
    return tests, plants, loose, imports


def held(key):
    return files[key[0]].path.removeprefix("tensor_engine/").startswith(HELD)


def lines(key):
    return sum(n.end_lineno - n.lineno + 1 for n in symbols[key])


def table(keys, with_tests):
    if not keys:
        print("None.\n")
        return
    print("| symbol | kind | lines | n |" + (" dies with it |" if with_tests else ""))
    print("|---|---|---|---|" + ("---|" if with_tests else ""))
    for key in sorted(keys, key=lambda k: (files[k[0]].path, symbols[k][0].lineno)):
        row = f"| `{files[key[0]].path}::{key[1]}` | {kind(symbols[key][0])} | {span(symbols[key])} | {lines(key)} |"
        if with_tests:
            tests, plants, loose, imports = dying(key)
            via = sorted(f"{k[1]}" for k in test_only if key in edges[k])
            shown = tests[:TESTS_SHOWN] + ([f"+{len(tests) - TESTS_SHOWN} more"] if len(tests) > TESTS_SHOWN else [])
            parts = [", ".join(f"`{t}`" if "::" in t else t for t in shown)] if tests else []
            parts += [f"plants: {', '.join(plants)}"] if plants else []
            parts += [f"module level: {', '.join(loose)}"] if loose else []
            parts += [f"import only: {', '.join(imports)}"] if imports else []
            parts += [f"via test-only {', '.join(via)}"] if via else []
            row += f" {'; '.join(parts)} |"
        print(row)
    print()


def total(keys):
    return f"{len(keys)} symbols, {sum(map(lines, keys))} lines"


head = subprocess.run(["git", "rev-parse", "--short", "master"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
free, kept = [k for k in test_only if not held(k)], [k for k in test_only if held(k)]
free_dead, kept_dead = [k for k in unreferenced if not held(k)], [k for k in unreferenced if held(k)]
print(f"# F200-L05: test-only symbols in tensor_engine/ (master {head})\n")
print("Generated by `python fleet/L05/scan.py` (stdlib ast, seconds). Method and limits: the script's docstring.\n")
print("## Totals\n")
print(f"- scanned: {len(engine)} engine modules, {len(symbols)} top-level symbols, {len(live)} live")
print(f"- test-only: {total(free)}")
print(f"- test-only, held (modules under rewrite): {total(kept)}")
print(f"- unreferenced anywhere: {total(free_dead)}; held: {total(kept_dead)}")
print(f"- reached only by tests and experiments outside release / demos: {total(experiment_live)}\n")
print("## Reading the lists\n")
print("- A hit is a candidate, not a verdict: prose that names a symbol (a lint fix text, a docstring) is no reference, "
      "so user-facing helpers such as `torch_routing.*` and `precision.range.loss_scale` appear.")
print("- `via test-only X`: reached only through X, so it goes with X. Tests are listed up to "
      f"{TESTS_SHOWN} per symbol; `import only` files import the name without using it.")
print("- Not seen: methods, class attributes, a registration through an assignment nobody reads.\n")
print("## Test-only\n")
table(free, True)
print("## Held: test-only in modules under rewrite\n")
table(kept, True)
print("## Unreferenced anywhere (no test dies)\n")
table(free_dead, False)
print("## Held: unreferenced in modules under rewrite\n")
table(kept_dead, False)
print("## Reached only by tests and experiments outside release / demos\n")
print("| symbol | kind | lines | n | experiments |\n|---|---|---|---|---|")
for key in sorted(experiment_live, key=lambda k: (files[k[0]].path, symbols[k][0].lineno)):
    print(f"| `{files[key[0]].path}::{key[1]}` | {kind(symbols[key][0])} | {span(symbols[key])} | {lines(key)} | "
          f"{', '.join(sorted(other_refs[key])) or 'via another such symbol'} |")
