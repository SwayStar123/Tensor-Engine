"""Measure the transitive Mathlib imports of TensorEngine Lean modules."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median


COMMANDS = {
    "abbrev", "attribute", "class", "def", "end", "example", "inductive", "instance", "lemma",
    "macro", "module", "namespace", "noncomputable", "open", "private", "protected", "section",
    "set_option", "structure", "syntax", "theorem", "universe", "variable",
}


def strip_comments(source: str) -> str:
    """Remove Lean line comments and nested block comments."""
    out: list[str] = []
    depth = 0
    i = 0
    while i < len(source):
        if source.startswith("/-", i):
            depth += 1
            i += 2
        elif depth and source.startswith("-/", i):
            depth -= 1
            i += 2
        elif depth:
            i += 1
        elif source.startswith("--", i):
            end = source.find("\n", i)
            i = len(source) if end < 0 else end
        else:
            out.append(source[i])
            i += 1
    return "".join(out)


def imports(source: str) -> tuple[str, ...]:
    """Return module names in the leading Lean import commands."""
    found: list[str] = []
    importing = False
    for token in strip_comments(source).split():
        if token == "public":
            continue
        if token == "import":
            importing = True
        elif not importing or token in COMMANDS or not all(part.isidentifier() for part in token.split(".")):
            break
        else:
            found.append(token)
    return tuple(found)


def module_sources(root: Path, prefix: str) -> dict[str, Path]:
    return {
        ".".join((prefix, *path.relative_to(root).with_suffix("").parts)): path
        for path in root.rglob("*.lean")
    }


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
