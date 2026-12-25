"""Check and rewrite direct Lean imports from declaration dependencies.

Usage: `python tools/lean_imports.py [--write] [--uses FILE]`."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

if __package__:
    from tools.lean_import_closure import import_commands, imports as imported_modules, reachable_project_modules
else:       # run as a script
    from lean_import_closure import import_commands, imports as imported_modules, reachable_project_modules

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "formal"
# Constants Lean realizes on demand (possibly in another module) for a declaration: they stand for it.
REALIZED = re.compile(r"\.(eq_\d+|eq_def|eq_unfold|induct|induct_unfolding|mutual_induct|fun_cases|splitter|_sunfold|"
                      r"congr_simp|else_eq|_f|_unsafe_rec)$")
# Auxiliary constants Lean shares between declarations (a matcher reused by a later definition, a cached proof):
# a use of one is a use of what it uses, not of the declaration that happened to create it.
SHARED = re.compile(r"\.(match_\d+(_\d+)?|_sparseCasesOn_\d+(_\d+)?|_proof_\d+(_\d+)?|proof_\d+|_simp_\d+(_\d+)?|"
                    r"_unary|_binary|_mutual)$")
PRIVATE = re.compile(r"^_private\.[\w.']+?\.0\.")
SIMP_ARGS = re.compile(r"\b(?:simp|simp_all|dsimp|simp_rw|norm_num|field_simp|simpa)[?!]?\b[^\[\n]*\[([^\]]*)\]"
                       r"|\b(?:unfold|delta)\s+([^\n]*?)(?:\s+at\b|$)", re.M)
IDENT = re.compile(r"[A-Za-z_][\w.'₀-₉]*")
PRINT_AXIOMS = re.compile(r"^\s*#print\s+axioms\s+(\S+)\s*$", re.M)
COMMENT = re.compile(r"/-.*?-/|--[^\n]*", re.S)
# Syntax a module gives its importers (`local` syntax stays in its file).
SYNTAX = re.compile(r"^\s*(?:scoped\s+)?(?:macro|syntax|elab)\b(?:\s*\([^)\n]*\))*\s*\"\s*([^\"\s]+)", re.M)
# Attributes that register a declaration with the tactic of the same name.
TACTIC_ATTRIBUTES = ("gcongr", "positivity", "bound", "fun_prop")
ATTRIBUTES = re.compile(r"(?:@|\battribute\s*)\[([^\]\n]*)\]")
ATTRIBUTE_NAMES = re.compile(r"^attribute\s*\[[^\]\n]*\]((?:\s*?[ \t]+[\w.'₀-₉]+)+)", re.M)   # the names an `attribute` command tags


def modules() -> dict[str, Path]:
    package = FORMAL / "TensorEngine"
    return {"TensorEngine." + ".".join(p.relative_to(package).with_suffix("").parts): p
            for p in package.rglob("*.lean")}


def run_lean(out: Path) -> None:
    checked = sorted(modules())
    subprocess.run(["lake", "env", "lean", "--run", str(ROOT / "tools" / "lean_decl_uses.lean"), str(out), *checked],
                   cwd=FORMAL, check=True)


class Uses:
    """Project constants: module, source lines, the project constants and external modules they use, with derived
    constants folded in."""

    def __init__(self, path: Path):
        self.module, self.lines, self.raw, self.external = {}, {}, {}, {}
        for line in path.read_text(encoding="utf-8").splitlines():
            name, module, l0, l1, used, external = line.split("\t")
            self.module[name] = module
            self.lines[name] = (int(l0), int(l1))
            self.raw[name] = used.split()
            self.external[name] = external.split()
        self._owner: dict[str, str] = {}
        self._uses: dict[str, set[str]] = {}

    def owner(self, c: str) -> str:
        """The declaration a constant stands for: realized and auxiliary constants follow their parent (also when
        realized elsewhere or under a private prefix), as does any other generated (lineless) child of a project
        declaration, wherever it was realized (a structure's parts, a matcher's `congr_eq_<i>`)."""
        if c not in self._owner:
            o = c
            m = REALIZED.search(c) or SHARED.search(c)
            if m:
                parent = c[:m.start()]
                for p in (parent, PRIVATE.sub("", parent)):
                    if p in self.module:
                        o = self.owner(p)
                        break
            elif "." in c and self.lines[c] == (0, 0):
                parent = c.rsplit(".", 1)[0]
                if parent in self.module:
                    o = self.owner(parent)
            self._owner[c] = o
        return self._owner[c]

    def home(self, c: str) -> str:
        return self.module[self.owner(c)]

    def shared(self, c: str) -> bool:
        """Whether any module may hold its own copy of c: a shared auxiliary constant, or one realized for an external
        declaration."""
        return bool(SHARED.search(c) or REALIZED.search(c) and self.owner(c) == c and self.lines[c] == (0, 0))

    def uses(self, c: str) -> set[str]:
        """The declarations c uses, looking through shared constants."""
        if c not in self._uses:
            self._uses[c] = set()
            out = set()
            for u in self.raw[c]:
                if u not in self.module:
                    continue
                out |= self.uses(u) if self.shared(u) else {self.owner(u)}
            self._uses[c] = out
        return self._uses[c]


def namespaces(text: str) -> set[str]:
    """The file's namespaces and their parents (positions ignored)."""
    spaces = set()
    for ns in re.findall(r"^\s*namespace\s+(\S+)", text, re.M):
        parts = ns.split(".")
        spaces |= {".".join(parts[:i]) for i in range(1, len(parts) + 1)}
    return spaces


def scopes(text: str) -> set[str]:
    """The prefixes a name in this file may resolve under: its namespaces and their parents, and the namespaces it
    opens under them (positions ignored, so a superset)."""
    spaces = namespaces(text) | {""}
    nested = {".".join(filter(None, (a, b))) for a in spaces for b in spaces}
    opened = {name for line in re.findall(r"^\s*open\s+([^\n(]*)", text, re.M) for name in line.split()
              if name not in ("in", "scoped")}
    return nested | {".".join(filter(None, (a, o))) for a in nested for o in opened}


def code(text: str) -> str:
    """The source without comments (nested block comments are cut at their first close)."""
    return COMMENT.sub(" ", text)


def tactics(text: str) -> set[str]:
    """The tactic words importers of this source get from it: the leading tokens of its macros, syntax and
    elaborators, and the tactics whose extension attributes it applies."""
    applied = {word for attributes in ATTRIBUTES.findall(text) for word in IDENT.findall(attributes)}
    return set(SYNTAX.findall(text)) | applied & set(TACTIC_ATTRIBUTES)


def uses_word(text: str, word: str) -> bool:
    """Whether `word` stands in `text` as a word of its own, outside a bracketed argument list."""
    return re.search(rf"(?<![\w.'\"\[])(?<!, ){re.escape(word)}(?![\w.'\"])", text) is not None


def needed(uses: Uses, paths: dict[str, Path], graph: dict[str, list[str]], closure) -> dict[str, set[str]]:
    """Return exact project dependencies; declaration-free modules require none.

    Besides recorded declaration uses, named simp/unfold arguments, applicable rfl simp lemmas, and declarations
    named by ``#print axioms`` or tagged by an ``attribute`` command are source-level dependencies that Lean's declaration records do not retain, as are
    the tactics an imported module supplies (`tactics`) when the source writes their word. The homes of printed
    names and of such tactics need only be reachable: a minimal set of the module's imports (and, recursively, theirs)
    covers them. A tactic word is matched textually, so a module that merely writes it keeps its path to every
    supplier it reaches. As in Lean, a printed name resolves in the innermost enclosing namespace that declares it; otherwise the root
    and opened names must give one module, else it is an error.
    """
    used = defaultdict(set)      # module -> project declarations its declarations use
    for c in uses.raw:
        if not uses.shared(c):
            used[uses.home(c)] |= uses.uses(c)
    out = {m: {uses.module[u] for u in used[m]} - {m} for m in paths}
    sources = {m: p.read_text(encoding="utf-8").splitlines() for m, p in paths.items()}
    rfl_simp = []
    for c, (l0, l1) in uses.lines.items():
        if l0 and uses.owner(c) == c:
            text = "\n".join(sources.get(uses.module[c], [])[l0 - 1:l1])
            head = text.split(":=")[0]
            if "@[simp" in head and re.search(r":=\s*(by\s+)?rfl\b", text):
                rfl_simp.append(c)
    decl = {c for c in uses.module if uses.owner(c) == c}
    texts = {m: code("\n".join(lines)) for m, lines in sources.items()}
    supplied = {m: words for m, text in texts.items() if (words := tactics(text))}
    printed = {}
    for m in out:
        reach = closure(m)
        for lemma in rfl_simp:
            home = uses.module[lemma]
            if home in reach and uses.uses(lemma) & used[m]:
                out[m].add(home)
        text = "\n".join(sources.get(m, []))
        homes_tactic = {h for h in supplied if h in reach and any(uses_word(texts[m], w) for w in supplied[h])}
        prefixes, enclosing = scopes(text), sorted(namespaces(text), key=len, reverse=True)
        homes_printed = set()
        for name in PRINT_AXIOMS.findall(text):
            inner = next((f"{ns}.{name}" for ns in enclosing if f"{ns}.{name}" in decl), None)
            names = [inner] if inner else [f"{prefix}.{name}" if prefix else name for prefix in sorted(prefixes)]
            homes = {uses.home(c) for c in names if c in decl}
            if len(homes) != 1:
                raise ValueError(f"{m}: `#print axioms {name}` resolves to {sorted(homes) or 'no project declaration'}")
            homes_printed |= homes
        printed[m] = (homes_printed | homes_tactic) - {m}
        for args in SIMP_ARGS.findall(text) + [("", names) for names in ATTRIBUTE_NAMES.findall(texts[m])]:
            for name in IDENT.findall(" ".join(args)):
                for prefix in prefixes:
                    c = f"{prefix}.{name}" if prefix else name
                    if c in decl and uses.module[c] in reach:
                        out[m].add(uses.module[c])
        out[m].discard(m)

    def cover(m: str, homes: set[str]) -> None:
        """Make `m` reach `homes`: a home no import reaches is imported; the rest are covered by a minimal set of
        imports, which in turn must reach what they cover."""
        homes = {h for h in homes if h != m and not any(h in closure(x) for x in out[m])}
        covered = {h for h in homes if any(h in closure(x) for x in graph[m])}
        out[m] |= homes - covered
        retained = list(graph[m])
        for x in graph[m]:
            without = [y for y in retained if y != x]
            if all(any(h in closure(y) for y in without) for h in covered):
                retained = without
        for x in retained:
            out[m].add(x)
            cover(x, {h for h in covered if h in closure(x)})

    for m in sorted(printed):
        cover(m, printed[m])
    return out


OPEN = re.compile(r"(\s*open\s+(?:scoped\s+)?)(.*)$")
OPEN_STOP = {"hiding", "renaming", "in"}
NAMESPACE = re.compile(r"[^\W\d][\w.'\u00ab\u00bb]*")
IN_SCOPE = re.compile(r"(?:^|\s)in(?:\s+(.*))?$")


def drop_dead_opens(lines: list[str], dead: set[str]) -> list[str]:
    """`lines` without the `open` namespaces in `dead`: an `open` left with no namespace goes (any `hiding`,
    `renaming` or name list with it), keeping the command an `in` scoped it over."""
    out = []
    for line in lines:
        m = OPEN.match(line)
        if not m:
            out.append(line)
            continue
        rest = m.group(2)
        names, end = [], 0
        for token in re.finditer(r"\S+", rest):
            if token.group() in OPEN_STOP or not NAMESPACE.fullmatch(token.group()):
                break
            names.append(token.group())
            end = token.end()
        if not set(names) & dead:
            out.append(line)
            continue
        kept = [n for n in names if n not in dead]
        if kept:
            out.append(m.group(1) + " ".join(kept) + rest[end:])
        elif (scoped := IN_SCOPE.search(rest[end:])) and scoped.group(1):
            out.append(line[:len(line) - len(line.lstrip())] + scoped.group(1))
    return out


class External:
    """The dependencies' modules (Mathlib, ...) and the imports through which their declarations reach importers, read
    from their sources under `.lake/packages`."""

    def __init__(self):
        self.files = {".".join(p.relative_to(pkg).with_suffix("").parts): p
                      for pkg in (FORMAL / ".lake" / "packages").iterdir() for p in pkg.rglob("*.lean")
                      if ".lake" not in p.relative_to(pkg).parts}
        self._imports: dict[str, list[str]] = {}
        self._closures: dict[str, frozenset[str]] = {}
        self._core: set[str] | None = None

    @property
    def core(self) -> set[str]:
        """The namespaces the toolchain's own `Init`, `Std` and `Lean` sources declare: always imported, so never
        dead whatever the removed imports declare."""
        if self._core is None:
            prefix = subprocess.run(["lean", "--print-prefix"], cwd=FORMAL, check=True, capture_output=True,
                                    text=True).stdout.strip()
            sources = Path(prefix) / "src" / "lean"
            files = [f for root in ("Init", "Std", "Lean") for f in (sources / root).rglob("*.lean")]
            if not files:
                raise FileNotFoundError(f"no Lean core sources under {sources}: cannot tell which namespaces are core")
            self._core = set().union(*(namespaces(f.read_text(encoding="utf-8")) for f in files))
        return self._core

    def imports(self, m: str) -> list[str]:
        if m not in self._imports:
            p = self.files.get(m)
            text = p.read_text(encoding="utf-8") if p else ""
            module = re.search(r"^module\s*$", text, re.M) is not None
            self._imports[m] = [command.module for command in import_commands(text)
                                if command.public or not module]
        return self._imports[m]

    def _closure_of(self, m: str) -> frozenset[str]:
        if m not in self._closures:
            seen, todo = set(), [m]
            while todo:
                if (x := todo.pop()) not in seen:
                    seen.add(x)
                    todo += self.imports(x)
            self._closures[m] = frozenset(seen)
        return self._closures[m]

    def namespaces(self, m: str) -> set[str]:
        """The namespaces module `m` opens by `namespace` commands."""
        p = self.files.get(m)
        return namespaces(p.read_text(encoding="utf-8")) if p else set()

    def closure(self, mods) -> set[str]:
        return set().union(*(self._closure_of(m) for m in mods))

    def reduce(self, mods: set[str]) -> list[str]:
        """The modules of `mods` no other module of `mods` imports (transitively): importing them reaches `mods`."""
        below = set().union(*(self.closure(self.imports(m)) for m in mods)) if mods else set()
        return sorted(mods - below)


def check(uses: Uses, write: bool = False) -> dict[str, tuple[list[str], list[str], list[str]]]:
    """Modules whose imports are not what they need, as (extra, absent, redundant_external).

    `extra` and `absent` are project imports against the needed modules, transitively reduced; `write` sets them to
    the needed ones. `redundant_external` are direct external imports whose used declarations other imports already
    reach: a heuristic (tactic- or notation-only imports look unused), so it is reported and never rewritten."""
    paths = modules()
    direct = {m: list(imported_modules(p.read_text(encoding="utf-8"))) for m, p in paths.items()}
    graph = {m: [x for x in imports if x in paths] for m, imports in direct.items()}
    memo: dict[str, set[str]] = {}

    def closure(m: str) -> set[str]:
        if m not in memo:
            memo[m] = set()
            memo[m] = {m}.union(*(closure(x) for x in graph[m]))
        return memo[m]

    need = needed(uses, paths, graph, closure)
    external = External()
    used_external = defaultdict(set)
    for c, mods in uses.external.items():
        used_external[uses.home(c)] |= {x for x in mods if x in external.files}

    def project_external(mods) -> list[str]:
        """The external imports of the project modules `mods` and everything they import."""
        return [x for y in mods for z in closure(y) for x in direct[z] if x not in paths]

    decl_spaces = defaultdict(set)      # module -> namespaces its declaration names live in
    for c, m in uses.module.items():
        parts = c.split(".")
        decl_spaces[m] |= {".".join(parts[:i]) for i in range(1, len(parts))}

    def declared(mods, external_mods) -> set[str]:
        """The namespaces declared by the project modules `mods` (with their imports) and external ones."""
        spaces = set()
        for x in external.closure(external_mods + project_external(mods)):
            spaces |= external.namespaces(x)
        for x in set().union(*(closure(y) for y in mods)):
            spaces |= namespaces(paths[x].read_text(encoding="utf-8")) | decl_spaces[x]
        return spaces

    wrong = {}
    for m, p in sorted(paths.items()):
        text = p.read_text(encoding="utf-8")
        keep = sorted(x for x in need[m] if not any(x in closure(y) - {y} for y in need[m]))
        if cyclic := [x for x in keep if m in closure(x)]:
            raise ValueError(f"{m} would import {', '.join(cyclic)}, which import it: a misattributed use")
        own = [x for x in direct[m] if x not in paths]
        retained_external = list(own)
        redundant_external = []
        for x in own:
            without = retained_external.copy()
            without.remove(x)
            if x in external.closure(without) and used_external[m] <= external.closure(
                    without + project_external(keep)):
                retained_external = without
                redundant_external.append(x)
        extra = sorted(set(graph[m]) - set(keep))
        absent = sorted(set(keep) - set(graph[m]))
        if not (extra or absent or redundant_external):
            continue
        wrong[m] = (extra, absent, redundant_external)
        if write and (extra or absent) and "GENERATED" not in "".join(text.splitlines()[:2]):
            lines = text.splitlines()
            at = [i for i, line in enumerate(lines) if import_commands(line)]
            if not at:
                raise ValueError(f"{p}: cannot add imports to a module without an import block")
            if at != list(range(at[0], at[-1] + 1)):
                raise ValueError(f"{p}: the import lines are not one block")
            original = {commands[0].module: line for line in lines if len(commands := import_commands(line)) == 1}

            def reached(mods) -> set[str]:
                return external.closure(own + project_external(mods))

            lost = external.reduce(used_external[m] & reached(graph[m]) - reached(keep))
            block = [original.get(x, f"import {x}") for x in own]
            block += [f"import {x}" for x in lost]
            block += [original.get(x, f"import {x}") for x in keep]
            lines[at[0]:at[-1] + 1] = block
            # an `open` of a namespace only the removed imports declare (and core does not) would be unknown
            own_spaces = namespaces(text) | decl_spaces[m]
            dead = declared(graph[m], own) - declared(keep, own + lost) - own_spaces - external.core
            lines = drop_dead_opens(lines, dead)
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return wrong


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--write", action="store_true",
                        help="rewrite the checked modules' project imports (external ones are only reported)")
    parser.add_argument("--uses", type=Path, help="reuse a tools/lean_decl_uses.lean dump instead of running Lean")
    args = parser.parse_args()
    out = args.uses or Path(tempfile.gettempdir()) / "te_lean_decl_uses.txt"
    if not args.uses:
        run_lean(out)
    uses = Uses(out)
    generated = {m for m, p in modules().items()
                 if "GENERATED" in "".join(p.read_text(encoding="utf-8").splitlines()[:2])}

    def rewritable() -> set[str]:
        return {m for m, (extra, absent, _) in check(uses).items() if extra or absent} - generated

    seen = set()
    while args.write and (todo := rewritable()):
        state = frozenset((m, modules()[m].read_text(encoding="utf-8")) for m in todo)
        if state in seen:
            raise SystemExit(f"--write cycles without a fixed point on {', '.join(sorted(todo))}")
        seen.add(state)
        check(uses, write=True)          # a rewrite can make other imports redundant: repeat to a fixed point
    unused = check(uses)
    for m, (extra, absent, redundant) in unused.items():
        print(f"{m}: extra {', '.join(extra) or '-'}; import directly {', '.join(absent) or '-'}; "
              f"redundant external (report only) {', '.join(redundant) or '-'}")
    orphans = set(modules()) - reachable_project_modules(FORMAL)
    if orphans:
        print(f"Lean modules unreachable from Lake roots: {', '.join(sorted(orphans))}")
    sys.exit(1 if unused or orphans else 0)


if __name__ == "__main__":
    main()
