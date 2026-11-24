"""The staleness key of a generated result: the definitions of ``tensor_engine`` that source files use, found
statically and transitively (names, and attributes of imported submodules), each hashed by its own source."""
import ast
from functools import cache
import hashlib
from pathlib import Path

PACKAGE = "tensor_engine"


def _source(path):
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def _path(root, module):
    base = root / Path(*module.split("."))
    return next((path for path in (base.with_suffix(".py"), base / "__init__.py") if path.exists()), None)


def _absolute(module, is_package, node):
    """The module a ``from ... import`` statement in ``module`` names."""
    if not node.level:
        return node.module
    parts = module.split(".")[:len(module.split(".")) - (node.level - 1 if is_package else node.level)]
    return ".".join([*parts, *([node.module] if node.module else [])])


def reached(sources, root):
    """{"path:name": SHA-256 of that definition's source} for every ``tensor_engine`` definition the ``sources`` (paths
    under ``root``) import and everything those reference in turn. An imported name that resolves nowhere raises."""
    @cache
    def parse(module):
        path = _path(root, module)
        if path is None:
            return None
        text = _source(path)
        defs, imports, stars = {}, {}, []
        for node in ast.parse(text).body:
            if isinstance(node, ast.ImportFrom):
                base = _absolute(module, path.name == "__init__.py", node)
                for alias in node.names:
                    if alias.name == "*":
                        stars.append(base)
                    else:
                        imports[alias.asname or alias.name] = (base, alias.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defs[node.name] = node
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    defs.update({n.id: node for n in ast.walk(target) if isinstance(n, ast.Name)})
        return path, text.split("\n"), defs, imports, stars

    def references(node, module):
        imports = parse(module)[3]
        modules = {local: ".".join(target) for local, target in imports.items() if _path(root, ".".join(target))}
        for child in ast.walk(node):
            if isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name) and child.value.id in modules:
                yield modules[child.value.id], child.attr
            elif isinstance(child, ast.Name):
                yield module, child.id

    def resolve(module, name):
        """The (module, name) defining ``name`` as seen from ``module``, through imports and ``import *``."""
        parsed = parse(module)
        if parsed is None:
            return None
        _, _, defs, imports, stars = parsed
        if name in defs:
            return module, name
        if name in imports:
            return resolve(*imports[name])
        return next(filter(None, (resolve(star, name) for star in stars)), None)

    roots = [(base, alias.name) for path in sources for node in ast.walk(ast.parse(_source(root / path)))
             if isinstance(node, ast.ImportFrom) and (base := node.module or "").split(".")[0] == PACKAGE
             for alias in node.names]
    todo = []
    for module, name in roots:
        if (target := resolve(module, name)) is None:
            raise KeyError(f"{module}.{name} is defined nowhere in {root}")
        todo.append(target)
    found = {}
    while todo:
        module, name = todo.pop()
        path, lines, defs, _, _ = parse(module)
        key = f"{path.relative_to(root).as_posix()}:{name}"
        if key in found:
            continue
        node = defs[name]
        first = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", ()))])
        found[key] = hashlib.sha256("\n".join(lines[first - 1:node.end_lineno]).encode()).hexdigest()
        todo.extend(target for ref in references(node, module) if (target := resolve(*ref)) is not None)
    return found
