"""Measure the transitive Mathlib imports of TensorEngine Lean modules."""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
import re
from pathlib import Path
from statistics import median
import tomllib


COMMANDS = {
    "abbrev", "attribute", "axiom", "class", "def", "end", "example", "export", "inductive", "instance", "lemma",
    "macro", "mutual", "namespace", "noncomputable", "opaque", "open", "partial", "private", "protected", "section",
    "set_option", "structure", "syntax", "theorem", "universe", "unsafe", "variable",
}


_OPENERS = re.compile(r"/-|--")
_BLOCK_EDGES = re.compile(r"/-|-/")


def strip_comments(source: str) -> str:
    """Remove Lean line comments and nested block comments."""
    out: list[str] = []
    depth = 0
    i = 0
    while i < len(source):
        if depth:
            edge = _BLOCK_EDGES.search(source, i)
            if edge is None:
                break
            depth += 1 if edge.group() == "/-" else -1
            i = edge.end()
        else:
            opener = _OPENERS.search(source, i)
            if opener is None:
                out.append(source[i:])
                break
            out.append(source[i:opener.start()])
            if opener.group() == "/-":
                depth = 1
                i = opener.end()
            else:
                end = source.find("\n", opener.start())
                i = len(source) if end < 0 else end
    return "".join(out)


@dataclass(frozen=True)
class LeanImport:
    module: str
    public: bool


def import_commands(source: str) -> tuple[LeanImport, ...]:
    """Return the module names (with their `public` flag) of the leading Lean import commands."""
    found: list[LeanImport] = []
    importing = public = False
    for token in strip_comments(source).split():
        if token in ("meta", "all", "module", "prelude"):
            continue
        if token == "public":
            public = True
        elif token == "import":
            importing = True
        elif not importing or token in COMMANDS or not all(part.isidentifier() for part in token.split(".")):
            break
        else:
            found.append(LeanImport(token, public))
            public = False
    return tuple(found)


def imports(source: str) -> tuple[str, ...]:
    """Return module names in the leading Lean import commands."""
    return tuple(command.module for command in import_commands(source))


def module_sources(root: Path, prefix: str) -> dict[str, Path]:
    return {
        ".".join((prefix, *path.relative_to(root).with_suffix("").parts)): path
        for path in root.rglob("*.lean")
    }


def lake_roots(formal_root: Path) -> list[str]:
    """Return every Lean library and executable root declared by Lake."""
    config = tomllib.loads((formal_root / "lakefile.toml").read_text(encoding="utf-8"))
    roots: list[str] = []
    for library in config.get("lean_lib", []):
        roots.extend(library.get("roots", [library["name"]]))
    roots.extend(executable["root"] for executable in config.get("lean_exe", []))
    return roots


def reachable_project_modules(formal_root: Path, roots: list[str] | None = None) -> set[str]:
    """Return project modules reachable through imports from ``roots`` (default: every declared Lake root)."""
    sources = module_sources(formal_root / "TensorEngine", "TensorEngine")
    sources["TensorEngine"] = formal_root / "TensorEngine.lean"
    seen: set[str] = set()
    pending = lake_roots(formal_root) if roots is None else list(roots)
    while pending:
        module = pending.pop()
        if module in seen or module not in sources:
            continue
        seen.add(module)
        pending.extend(imports(sources[module].read_text(encoding="utf-8")))
    return seen


def closure_sizes(formal_root: Path) -> dict[str, int]:
    """Return each TensorEngine module's transitive Mathlib module count."""
    tensor_root = formal_root / "TensorEngine"
    mathlib_root = formal_root / ".lake" / "packages" / "mathlib" / "Mathlib"
    sources = module_sources(tensor_root, "TensorEngine") | module_sources(mathlib_root, "Mathlib")
    sources["TensorEngine"] = formal_root / "TensorEngine.lean"
    mathlib_entry = mathlib_root.with_suffix(".lean")
    if mathlib_entry.exists():
        sources["Mathlib"] = mathlib_entry
    dependencies = {
        module: imports(path.read_text(encoding="utf-8")) for module, path in sources.items()
    }
    mathlib_indices = {
        module: index for index, module in enumerate(module for module in sources if module.startswith("Mathlib"))
    }
    cache: dict[str, int] = {}

    def mathlib_closure(module: str, visiting: frozenset[str] = frozenset()) -> int:
        if module in cache:
            return cache[module]
        if module in visiting:
            raise ValueError(f"import cycle involving {module}")
        result = 1 << mathlib_indices[module] if module in mathlib_indices else 0
        for dependency in dependencies.get(module, ()):
            result |= mathlib_closure(dependency, visiting | {module})
        cache[module] = result
        return cache[module]

    return {
        module: mathlib_closure(module).bit_count()
        for module in sources
        if module.startswith("TensorEngine")
    }


def summary(formal_root: Path) -> dict[str, int | float | str]:
    sizes = closure_sizes(formal_root)
    largest = max(sizes, key=sizes.get)
    return {"modules": len(sizes), "max": sizes[largest], "median": median(sizes.values()), "max_module": largest}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--formal-root", type=Path, default=Path(__file__).resolve().parents[1] / "formal")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = summary(args.formal_root)
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        print(f"{result['modules']} TensorEngine modules: max {result['max']} "
              f"({result['max_module']}), median {result['median']} Mathlib modules")


if __name__ == "__main__":
    main()
