"""Delta debugging: shrink a failing recipe to a minimal one, and list it."""
from __future__ import annotations

from dataclasses import replace
from typing import Callable, Sequence

from .graphs import DIM, MONO, PARAM, REF, DimSpec, Recipe, RecipeError, consumes, dim_names, remapped, replay


def ddmin(items: Sequence, fails: Callable[[list], bool]) -> list:
    """Zeller's ddmin: a 1-minimal sublist of ``items`` (order kept) on which ``fails`` holds, given it holds on all
    of them. Deterministic: the empty list, then chunks in order, then their complements."""
    items, n = list(items), 2
    if items and fails([]):
        return []
    while len(items) >= 2:
        size = len(items) / n
        chunks = [items[round(i * size):round((i + 1) * size)] for i in range(n)]
        for chunk in chunks:
            if fails(chunk):
                items, n = chunk, 2
                break
        else:
            for i in range(n):
                complement = [x for j, chunk in enumerate(chunks) if j != i for x in chunk]
                if fails(complement):
                    items, n = complement, max(n - 1, 2)
                    break
            else:
                if n >= len(items):
                    break
                n = min(2 * n, len(items))
    return items


def signatures(recipe: Recipe) -> list:
    """Each step value's dims (by name), None for a declaration: what a dropped value may be replaced by."""
    _, values = replay(recipe)
    return [None if v is None else tuple(d.name for d in v.dims) for v in values]


def kept(recipe: Recipe, keep: set[int], signatures: list) -> Recipe:
    """The recipe restricted to the steps ``keep``: a read of a dropped value reads the latest earlier kept value of
    the same dims instead; a step left with no such value, or naming a dropped step's parameter, is dropped too.
    Dims no step reads are dropped."""
    mapping, steps = {}, []
    for i, step in enumerate(recipe.steps):
        if i not in keep or any(j not in mapping for j in consumes(step, (PARAM,))):
            continue
        substitute = {j: mapping[j] for j in consumes(step, (PARAM,))}
        for j in consumes(step, (REF,)):
            k = j if j in mapping else next((k for k in range(j - 1, -1, -1)
                                             if k in mapping and signatures[k] == signatures[j]), None)
            if k is None:
                break
            substitute[j] = mapping[k]
        else:
            mapping[i] = len(steps)
            steps.append(remapped(step, substitute))
    return replace(recipe, steps=tuple(steps), dims=_read_dims(recipe.dims, steps))


def _read_dims(dims: tuple[DimSpec, ...], steps: list) -> tuple[DimSpec, ...]:
    """The dims the steps read, and those they are combined from."""
    specs, used, pending = {d.name: d for d in dims}, set(), [n for s in steps for n in dim_names(s)]
    while pending:
        name = pending.pop()
        if name not in used:
            used.add(name)
            pending.extend(specs[name].of[1:])
    return tuple(d for d in dims if d.name in used)


def _builds(recipe: Recipe) -> bool:
    try:
        replay(recipe)
        return True
    except RecipeError:
        return False


def _numbers(recipe: Recipe) -> list[tuple[Callable[[int], Recipe], int]]:
    """The numeric knobs, each as (value -> the recipe with that value, its current value): every declared base size,
    every stack's base depth, the positions and the batch."""
    def dim(i: int):
        def at(value: int):
            d = recipe.dims[i]
            return replace(recipe, dims=recipe.dims[:i] + (replace(d, base=value),) + recipe.dims[i + 1:])
        return at, recipe.dims[i].base

    def depth(i: int):
        def at(value: int):
            name, _ = recipe.depth[i]
            return replace(recipe, depth=recipe.depth[:i] + ((name, value),) + recipe.depth[i + 1:])
        return at, recipe.depth[i][1]

    knobs = [dim(i) for i, d in enumerate(recipe.dims) if d.base is not None]
    knobs += [depth(i) for i in range(len(recipe.depth))]
    knobs += [(lambda v: replace(recipe, seq_len=v), recipe.seq_len),
              (lambda v: replace(recipe, batch=v), recipe.batch)]
    return knobs


def _shrink_numbers(recipe: Recipe, test: Callable[[Recipe], bool]) -> Recipe:
    """Each knob in turn to the smallest of 1, 2 and half its value that still fails, until none moves."""
    moved = True
    while moved:
        moved = False
        for k in range(len(_numbers(recipe))):
            at, value = _numbers(recipe)[k]
            for smaller in sorted({1, 2, value // 2} - {0}):
                if smaller < value and test(candidate := at(smaller)):
                    recipe, moved = candidate, True
                    break
    return recipe


def shrink_recipe(recipe: Recipe, fails: Callable[[Recipe], bool]) -> Recipe:
    """A minimal failing recipe: steps dropped (`ddmin` over `kept`), then numeric knobs shrunk, repeated until
    neither changes it. ``fails`` is called only on recipes that build; one that does not build counts as passing."""
    def test(candidate: Recipe) -> bool:
        return _builds(candidate) and fails(candidate)

    if not test(recipe):
        raise ValueError("shrink_recipe needs a recipe that builds and fails")
    while True:
        dims = signatures(recipe)
        steps = ddmin(range(len(recipe.steps)), lambda keep: test(kept(recipe, set(keep), dims)))
        smaller = _shrink_numbers(kept(recipe, set(steps), dims), test)
        smaller = replace(smaller, depth=tuple(e for e in smaller.depth if e[0] in replay(smaller)[0].tensors))
        if smaller == recipe:
            return recipe
        recipe = smaller


def _show(v) -> str:
    if isinstance(v, dict):
        if set(v) == {REF}:
            return f"%{v[REF]}"
        if set(v) == {PARAM}:
            return f"param(%{v[PARAM]})"
        if set(v) == {DIM}:
            return v[DIM]
        if set(v) == {MONO}:
            return "*".join(f"{a}^{p}" for a, p in v[MONO].items()) or "1"
        return "{" + ", ".join(f"{k}: {_show(x)}" for k, x in v.items()) + "}"
    if isinstance(v, tuple):
        return "(" + ", ".join(map(_show, v)) + ")"
    return repr(v)


def _dim(d: DimSpec) -> str:
    grows = "*".join(f"{a}^{p}" for a, p in d.axes)
    size = f"{d.of[0]}({','.join(d.of[1:])})" if d.of else str(d.base)
    return f"{d.name}={size}" + (f"~{grows}" if grows else "") + ("!" if d.exact else "")


def describe(recipe: Recipe) -> str:
    """One line per step (``%i`` is step i's value), after the dims (``!``: an exact extent) and graph settings."""
    seq, executed = (_show({MONO: dict(m)}) for m in (recipe.seq, recipe.executed))
    lines = ["dims: " + " ".join(map(_dim, recipe.dims)),
             f"seq: {seq}  positions: {recipe.seq_len} x {executed}  batch: {recipe.batch}  "
             f"depth: {dict(recipe.depth)}"]
    for i, step in enumerate(recipe.steps):
        args = [_show(a) for a in step.args] + [f"{k}={_show(v)}" for k, v in step.kwargs.items()]
        extra = (f"  attrs {_show(step.attrs)}" if step.attrs else "") + (
            f"  layout {_show(step.layout)}" if step.layout is not None else "")
        lines.append(f"%{i} = {step.builder}({', '.join(args)}){extra}")
    return "\n".join(lines)
