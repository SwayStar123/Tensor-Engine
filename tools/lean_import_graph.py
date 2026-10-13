"""Report Lean modules rebuilt after a source module changes."""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

IMPORT = re.compile(r"^import\s+([^\s]+)", re.MULTILINE)


def modules(root: Path) -> dict[str, Path]:
    """Return project module names and files below ``root``."""
    package = root / "TensorEngine"
    out = {
        "TensorEngine." + ".".join(path.relative_to(package).with_suffix("").parts): path
        for path in package.rglob("*.lean")
    }
    top = root / "TensorEngine.lean"
    if top.exists():
        out["TensorEngine"] = top
    return out


def reverse_dependents(graph: dict[str, set[str]], module: str) -> set[str]:
    """Return all transitive importers of ``module``, excluding itself."""
    reverse: dict[str, set[str]] = defaultdict(set)
    for importer, imports in graph.items():
        for imported in imports:
            reverse[imported].add(importer)
    found: set[str] = set()
    pending = list(reverse[module])
    while pending:
        dependent = pending.pop()
        if dependent not in found:
            found.add(dependent)
            pending.extend(reverse[dependent])
    return found


def dependent_branches(graph: dict[str, set[str]], module: str) -> list[tuple[int, str]]:
    """Return each direct importer's transitive branch size, largest first."""
    reverse: dict[str, set[str]] = defaultdict(set)
    for importer, imports in graph.items():
        for imported in imports:
            reverse[imported].add(importer)
    return sorted(
        ((len(reverse_dependents(graph, importer)) + 1, importer) for importer in reverse[module]),
        key=lambda item: (-item[0], item[1]),
    )


def import_graph(root: Path) -> tuple[dict[str, Path], dict[str, set[str]]]:
    paths = modules(root)
    graph = {
        module: {name for name in IMPORT.findall(path.read_text(encoding="utf-8")) if name in paths}
        for module, path in paths.items()
    }
    return paths, graph


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("formal"))
    parser.add_argument("--top", type=int, default=20, help="number of largest hubs to print")
    parser.add_argument("--changed", action="append", default=[], help="module whose rebuild size to print")
    parser.add_argument("--chains", type=int, default=0, help="largest direct-import branches per changed module")
    args = parser.parse_args()
    paths, graph = import_graph(args.root)
    counts = {module: len(reverse_dependents(graph, module)) for module in paths}
    print(f"modules: {len(paths)}")
    print("dependents direct module")
    direct = defaultdict(int)
    for imports in graph.values():
        for imported in imports:
            direct[imported] += 1
    for module in sorted(paths, key=lambda item: (-counts[item], item))[:args.top]:
        print(f"{counts[module]:10} {direct[module]:6} {module}")
    for module in args.changed:
        if module not in paths:
            parser.error(f"unknown module: {module}")
        print(f"rebuild {module}: {counts[module] + 1} modules ({counts[module]} dependents)")
        for count, importer in dependent_branches(graph, module)[:args.chains]:
            print(f"  {count:8} via {module} -> {importer}")


if __name__ == "__main__":
    main()
