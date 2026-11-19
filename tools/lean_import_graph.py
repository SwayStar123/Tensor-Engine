"""Report Lean modules rebuilt after a source module changes."""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable
from functools import cache
from pathlib import Path

if __package__:
    from tools.lean_import_closure import imports as imported_modules
else:       # run as a script
    from lean_import_closure import imports as imported_modules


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


def reverse_imports(graph: dict[str, set[str]]) -> dict[str, set[str]]:
    reverse: dict[str, set[str]] = defaultdict(set)
    for importer, imports in graph.items():
        for imported in imports:
            reverse[imported].add(importer)
    return reverse


def reverse_dependents(reverse: dict[str, set[str]], module: str) -> set[str]:
    """Return all transitive importers of ``module``, excluding itself."""
    found: set[str] = set()
    pending = list(reverse.get(module, ()))
    while pending:
        dependent = pending.pop()
        if dependent not in found:
            found.add(dependent)
            pending.extend(reverse.get(dependent, ()))
    return found


def rebuild_line_counter(paths: dict[str, Path], reverse: dict[str, set[str]]) -> Callable[[str], int]:
    """Count rebuild lines for multiple changes in one source tree, reading each affected source once."""

    @cache
    def lines(module: str) -> int:
        return len(paths[module].read_text(encoding="utf-8").splitlines())

    def count(module: str) -> int:
        return sum(lines(m) for m in reverse_dependents(reverse, module) | {module})

    return count


def import_graph(root: Path) -> tuple[dict[str, Path], dict[str, set[str]]]:
    paths = modules(root)
    graph = {
        module: {name for name in imported_modules(path.read_text(encoding="utf-8")) if name in paths}
        for module, path in paths.items()
    }
    return paths, graph


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("formal"))
    parser.add_argument("--top", type=int, default=20, help="number of largest hubs to print")
    parser.add_argument("--changed", action="append", default=[], help="module whose rebuild size to print")
    args = parser.parse_args()
    paths, graph = import_graph(args.root)
    reverse = reverse_imports(graph)
    counts = {module: len(reverse_dependents(reverse, module)) for module in paths}
    count_lines = rebuild_line_counter(paths, reverse)
    print(f"modules: {len(paths)}")
    print("dependents direct module")
    for module in sorted(paths, key=lambda item: (-counts[item], item))[:args.top]:
        print(f"{counts[module]:10} {len(reverse.get(module, ())):6} {module}")
    for module in args.changed:
        if module not in paths:
            parser.error(f"unknown module: {module}")
        print(f"rebuild {module}: {counts[module] + 1} modules ({counts[module]} dependents), "
              f"{count_lines(module)} lines")


if __name__ == "__main__":
    main()
