"""A synthesizer of random, well-typed plain-PyTorch modules over the constructs the frontend reaches.

Grammar: a stem makes a stream of a type (``t`` tokens (B, T, F), ``v`` vectors (B, F), ``i`` images (B, C, H, W));
``pre`` layers run once on it; ``mid`` may change the type (image -> tokens, tokens / image -> vector); ``block`` layers
form the block a stack repeats (or run once); ``post`` layers, a final norm and a readout follow. A layer is a branch
of pieces (`OPTIONS`: each a width-preserving map of its stream types) in a stream style (`STYLES`) with an optional
norm. Scaling axes: width always; depth with a stack; heads, hidden and experts when declared (`AXES`).
A `Spec` is pure data; `case` builds its module (`modules`), `restricted` / `simplified` reduce it for shrinking,
`rewrites` gives the same function written another way (with the parameter transfer that makes them equal)."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, fields, replace
from typing import Callable, Iterator

import torch
from torch import nn

from . import modules as M


class SpecError(ValueError):
    """An ill-typed spec."""


@dataclass(frozen=True)
class Piece:
    kind: str
    opts: tuple[tuple[str, object], ...] = ()

    def __getitem__(self, key):
        return dict(self.opts)[key]

    def having(self, **changes) -> Piece:
        return Piece(self.kind, tuple((dict(self.opts) | changes).items()))


@dataclass(frozen=True)
class Layer:
    style: str
    norm: Piece | None
    pieces: tuple[Piece, ...]


@dataclass(frozen=True)
class Spec:
    stem: Piece
    pre: tuple[Layer, ...]
    mid: str | None                 # "tokens" (image -> tokens) or "pool" (tokens / image -> vector)
    block: tuple[Layer, ...]
    post: tuple[Layer, ...]
    final_norm: Piece | None
    head: Piece
    stacked: bool                   # the block is a stack's (the depth axis repeats it)
    axes: tuple[str, ...]
    width: int                      # the base of the width axis
    head_mode: str                  # "count": a fixed head count; "dim": a fixed head dim (heads grow with the width)
    head_size: int
    bias_init: str                  # "zero", or torch's "default" (uniform within 1 / sqrt(fan_in))
    writing: tuple[tuple[tuple, str], ...] = ()     # (site, the other spelling its part is written in): `WRITINGS`


SECTIONS = ("pre", "block", "post")
ACTS = tuple(M.ACTIVATIONS)
FLAG = (False, True)
# kind -> (its stream types, {option: its values, the plainest first})
OPTIONS: dict[str, tuple[str, dict[str, tuple]]] = {
    "linear": ("tv", {"bias": FLAG}),
    "act": ("tvi", {"act": ACTS}),
    "identity": ("tvi", {}),
    "mlp": ("tv", {"act": ACTS, "ratio": (1, 2, 4), "bias": FLAG, "zero": FLAG}),
    "glu": ("tv", {"act": ("silu", "gelu"), "ratio": (1, 2), "chunked": FLAG}),
    "gate": ("tv", {"bias": FLAG, "zero": FLAG}),
    "bottleneck": ("tv", {"rank": (4,), "act": ACTS}),
    "splitcat": ("tv", {"act": ACTS}),
    "concat": ("tv", {"act": ACTS}),
    "dropout": ("tvi", {"p": (0.1, 0.5)}),
    "scan": ("t", {"form": ("roll", "cumsum")}),
    "tokenconv": ("t", {"kernel": (1, 3), "bias": FLAG, "depthwise": FLAG}),
    "attn": ("t", {"form": ("sdpa", "masked", "manual", "mha"), "causal": FLAG, "kv": (1, 2), "fused": FLAG,
                   "qk_norm": FLAG, "rope": FLAG, "bias": FLAG, "mup": FLAG}),
    "moe": ("t", {"k": (1, 2), "softmax": FLAG, "normalize": FLAG, "gated": FLAG}),
    "conv": ("i", {"kernel": (1, 3), "bias": FLAG, "depthwise": FLAG}),
    "excite": ("i", {"rank": (4,)}),
}
PLAINEST = {"t": "linear", "v": "linear", "i": "conv"}     # the parameterised piece a shrink swaps in
# how often a layer's main piece is each kind (per stream type, over the kinds of that type)
WEIGHTS = {"linear": 2, "mlp": 5, "glu": 2, "gate": 1, "bottleneck": 1, "splitcat": 1, "concat": 1, "scan": 1,
           "tokenconv": 0.3, "attn": 5, "moe": 1, "conv": 6, "excite": 1}
# how often a branch adds each piece around its main one
SIDE = {"act": 6, "dropout": 2, "linear": 4, "gate": 3, "conv": 6, "identity": 1}
NORMS = {"t": ("rms", "layer", "handrms"), "v": ("rms", "layer", "handrms", "batch1d"), "i": ("group", "batch2d")}
NORM_WEIGHTS = {"rms": 4, "layer": 4, "handrms": 0.5, "batch1d": 3, "group": 1, "batch2d": 1}
# style -> (needs a norm, may hold one, residual, its stream types)
STYLES = {"res": (False, False, True, "tvi"), "pre": (True, True, True, "tvi"), "post": (True, True, True, "tvi"),
          "rezero": (False, True, True, "tvi"), "scale": (False, True, True, "tvi"),
          "sphere": (False, False, True, "tv"), "plain": (False, True, False, "tvi")}
STYLE_WEIGHTS = {"res": 2, "pre": 7, "post": 3, "rezero": 0.5, "scale": 2, "sphere": 1, "plain": 4}
STEMS = {"tokens": "t", "dense": "t", "series": "t", "patches": "t", "vector": "v", "image": "i"}
STEM_WEIGHTS = {"tokens": 7, "dense": 3, "series": 2, "patches": 3, "vector": 3, "image": 4}
LAYOUTS = {"tokens": "BT", "dense": "BTF", "series": "BCT", "patches": "BCHW", "vector": "BF", "image": "BCHW"}
MIDS = {("i", "tokens"): "t", ("i", "pool"): "v", ("t", "pool"): "v"}
POOLS = {"t": (None, "mean", "last"), "v": (None,), "i": ("gap",)}
# axis -> (its traced values, its measured ratios of the base); the width's base is the spec's
AXES = {"width": (None, (2, 4, 8)), "depth": ((1, 2), (2, 4, 8)), "heads": ((2, 4), (1, 2, 4)),
        "hidden": ((16, 32), (2, 4, 8)), "experts": ((4, 8), (1, 2, 4))}
NEEDS = {"heads": ("attn",), "hidden": ("mlp", "glu"), "experts": ("moe",)}     # the pieces an axis sizes
AXIS_RATES = {"heads": 0.15, "hidden": 0.15, "experts": 0.4}     # how often a spec holding such a piece has the axis
EXPERTS = 4
FUNCTIONAL = ("layer", "rms", "group")      # the norms torch has a functional of that takes the module's parameters


def _attention(p: Piece, *forms: str) -> bool:
    return p.kind == "attn" and p["form"] in forms


# spelling -> whether the part at a site (a piece, a layer, a norm piece, or the spec for the stack) can be written so
WRITINGS: dict[str, Callable[[object, str], bool]] = {
    "conv1d": lambda p, kind: isinstance(p, Piece) and p.kind == "linear" and kind == "t",
    "matmul": lambda p, kind: isinstance(p, Piece) and p.kind == "linear",
    "linear": lambda p, kind: isinstance(p, Piece) and p.kind == "conv" and p["kernel"] == 1 and not p["depthwise"],
    "permute": lambda p, kind: isinstance(p, Piece) and _attention(p, "sdpa", "masked", "manual"),
    "einsum": lambda p, kind: isinstance(p, Piece) and _attention(p, "manual"),
    "sum": lambda p, kind: isinstance(p, Piece) and p.kind == "concat",
    "split": lambda p, kind: isinstance(p, Piece) and p.kind == "glu" and p["chunked"],
    "swap": lambda p, kind: (isinstance(p, Piece) and p.kind == "gate"
                             or isinstance(p, Layer) and p.style in ("rezero", "scale")),
    "functional": lambda p, kind: isinstance(p, Piece) and p.kind == "norm" and p["kind"] in FUNCTIONAL,
    "sequential": lambda p, kind: isinstance(p, Spec) and bool(p.block),
}


def to_json(spec: Spec) -> str:
    """A spec without rewritten sites has no ``writing`` entry."""
    def plain(x):
        if isinstance(x, (Spec, Layer, Piece)):
            return {f.name: plain(getattr(x, f.name)) for f in fields(x) if f.name != "writing" or x.writing}
        return [plain(v) for v in x] if isinstance(x, tuple) else x
    return json.dumps(plain(spec))


def from_json(text: str) -> Spec:
    def piece(x):
        return None if x is None else Piece(x["kind"], tuple((k, v) for k, v in x["opts"]))

    def layers(xs):
        return tuple(Layer(x["style"], piece(x["norm"]), tuple(map(piece, x["pieces"]))) for x in xs)
    x = json.loads(text)
    return Spec(**x | {"stem": piece(x["stem"]), "final_norm": piece(x["final_norm"]), "head": piece(x["head"]),
                       "axes": tuple(x["axes"])} | {s: layers(x[s]) for s in SECTIONS}
                | {"writing": tuple((tuple(site), name) for site, name in x.get("writing", ()))})


def _types(spec: Spec) -> dict[str, str]:
    """Each section's stream type."""
    first = STEMS[spec.stem["kind"]]
    if spec.mid is not None and (first, spec.mid) not in MIDS:
        raise SpecError(f"mid {spec.mid!r} after a {first!r} stream")
    later = first if spec.mid is None else MIDS[first, spec.mid]
    return {"pre": first, "block": later, "post": later}


def _part(spec: Spec, site: tuple):
    """(the part at ``site``, its stream type), None where there is none: a layer ``(section, i)``, its norm
    ``(section, i, "norm")``, its piece ``(section, i, j)``, ``("final_norm",)``, ``("stack",)``."""
    types = _types(spec)
    if site == ("stack",):
        return spec, types["block"]
    if site == ("final_norm",):
        return spec.final_norm, types["post"]
    layers = getattr(spec, site[0], ()) if site and site[0] in SECTIONS else ()
    if len(site) not in (2, 3) or not isinstance(site[1], int) or not 0 <= site[1] < len(layers):
        return None, None
    layer = layers[site[1]]
    if len(site) == 2:
        return layer, types[site[0]]
    if site[2] == "norm":
        return layer.norm, types[site[0]]
    return (layer.pieces[site[2]] if 0 <= site[2] < len(layer.pieces) else None), types[site[0]]


def _written(spec: Spec, site: tuple, name: str) -> bool:
    part, kind = _part(spec, site)
    return part is not None and WRITINGS[name](part, kind)


def _pieces(spec: Spec) -> list[Piece]:
    return [p for s in SECTIONS for layer in getattr(spec, s) for p in layer.pieces]


def _check(spec: Spec) -> None:
    types = _types(spec)
    for section in SECTIONS:
        for layer in getattr(spec, section):
            needs, may, _, where = STYLES[layer.style]
            if types[section] not in where or (needs and layer.norm is None) or (layer.norm and not may):
                raise SpecError(f"{section}: a {layer.style!r} layer on {types[section]!r}, norm {layer.norm}")
            if layer.norm and layer.norm["kind"] not in NORMS[types[section]]:
                raise SpecError(f"{section}: norm {layer.norm['kind']!r} on {types[section]!r}")
            if not layer.pieces:
                raise SpecError(f"{section}: a layer without pieces")
            for p in layer.pieces:
                if types[section] not in OPTIONS[p.kind][0]:
                    raise SpecError(f"{section}: {p.kind!r} on {types[section]!r}")
                if p.kind == "attn" and (p["fused"] or p["form"] == "mha") and p["kv"] != 1:
                    raise SpecError("fused or nn.MultiheadAttention projections with grouped key heads")
                if p.kind == "attn" and p["form"] == "mha" and (p["fused"] or p["qk_norm"] or p["rope"] or p["mup"]):
                    raise SpecError("nn.MultiheadAttention has no such option")
                if p.kind == "attn" and p["causal"] != (p["form"] == "masked") and p["form"] in ("masked", "manual"):
                    raise SpecError("a buffer mask is causal, a hand-written softmax unmasked")
    if spec.final_norm and spec.final_norm["kind"] not in NORMS[types["post"]]:
        raise SpecError(f"final norm {spec.final_norm['kind']!r} on {types['post']!r}")
    if spec.head["pool"] not in POOLS[types["post"]]:
        raise SpecError(f"pool {spec.head['pool']!r} on {types['post']!r}")
    tokens = spec.stem["kind"] == "tokens"
    if spec.head["tied"] and not (tokens and spec.mid is None and spec.head["pool"] is None):
        raise SpecError("a tied head needs token ids in and token logits out")
    if (spec.stem["segments"] and not tokens) or (spec.stem["positions"] and STEMS[spec.stem["kind"]] != "t"):
        raise SpecError("segments need token ids, positions a token stream")
    if spec.stacked and not (spec.block and all(STYLES[layer.style][2] for layer in spec.block)):
        raise SpecError("a stack repeats residual layers")
    kinds = {p.kind for p in _pieces(spec)}
    for axis in spec.axes:
        if axis == "depth" and not spec.stacked or not kinds & set(NEEDS.get(axis, kinds)) and axis in NEEDS:
            raise SpecError(f"axis {axis!r} sizes nothing")
    if "width" not in spec.axes or ("depth" in spec.axes) != spec.stacked:
        raise SpecError(f"axes {spec.axes}: width always, depth exactly with a stack")
    sites = [site for site, _ in spec.writing]
    if len(set(sites)) < len(sites) or not all(_written(spec, site, name) for site, name in spec.writing):
        raise SpecError(f"writings {spec.writing}: one per site, each of a part that has that spelling")


def _settled(spec: Spec) -> Spec:
    """``spec`` without what its remaining pieces no longer support: an emptied stack, an axis sizing nothing, a
    writing of a part that is gone."""
    kinds = {p.kind for p in _pieces(spec)}
    stacked = spec.stacked and bool(spec.block)
    axes = tuple(a for a in spec.axes if (a != "depth" or stacked) and (a not in NEEDS or kinds & set(NEEDS[a])))
    writing = tuple((site, name) for site, name in spec.writing if _written(spec, site, name))
    return replace(spec, stacked=stacked, axes=axes, writing=writing)


def _dims(spec: Spec, sizes: dict) -> M.Dims:
    heads = sizes.get("heads")
    d = sizes["width"] * (heads or 1)
    if heads is None:
        heads = spec.head_size if spec.head_mode == "count" else d // spec.head_size
    seq = M.PATCHES if STEMS[spec.stem["kind"]] == "i" or spec.stem["kind"] == "patches" else M.SEQ
    return M.Dims(d, heads, sizes.get("hidden"), sizes.get("experts", EXPERTS), seq)


def _options(writing: dict, site: tuple) -> dict:
    return {"writing": writing[site]} if site in writing else {}


def _norm(piece: Piece | None, d: int, options: dict) -> nn.Module | None:
    return None if piece is None else M.norm(piece["kind"], d, piece["affine"], piece["groups"], **options)


def _block(spec: Spec, section: str, dims: M.Dims, kind: str) -> M.Block:
    writing = dict(spec.writing)
    return M.Block([M.Layer(layer.style, _norm(layer.norm, dims.d, _options(writing, (section, i, "norm"))),
                            [M.PIECES[p.kind](dims, **dict(p.opts), **_options(writing, (section, i, j)))
                             for j, p in enumerate(layer.pieces)],
                            dims.d, kind == "i", **_options(writing, (section, i)))
                    for i, layer in enumerate(getattr(spec, section))])


def case(spec: Spec) -> Case:
    _check(spec)
    types, stem, head = _types(spec), dict(spec.stem.opts), dict(spec.head.opts)

    def build(**sizes) -> nn.Module:
        dims = _dims(spec, sizes)
        mid = {None: lambda: None, "tokens": M.Tokens,
               "pool": lambda: M.Pool("gap" if types["pre"] == "i" else "mean")}
        pool = None if head["pool"] is None else M.Pool(head["pool"])
        tokens = types["post"] == "t" and head["pool"] is None
        readout = nn.Linear(dims.d, M.VOCAB if tokens else M.CLASSES, bias=head["bias"])
        net = (M.TwoInputNet if stem["segments"] else M.Net)(
            M.Stem(stem["kind"], dims.d, stem["positions"], stem["segments"], stem["bias"]),
            _block(spec, "pre", dims, types["pre"]), mid[spec.mid](),
            [_block(spec, "block", dims, types["block"]) for _ in range(sizes.get("depth", 1))],
            _block(spec, "post", dims, types["post"]),
            _norm(spec.final_norm, dims.d, _options(dict(spec.writing), ("final_norm",))), pool, readout,
            sequential=("stack",) in dict(spec.writing))
        if head["tied"]:
            net.head.weight = net.stem.embed.weight
        if spec.bias_init == "zero":
            for module in net.modules():
                if isinstance(getattr(module, "bias", None), nn.Parameter):
                    nn.init.zeros_(module.bias)
        return net

    names = ("x", "segment") if stem["segments"] else ("x",)
    traced = {a: (spec.width, 2 * spec.width) if a == "width" else AXES[a][0] for a in spec.axes}
    return Case(build, lambda model: M.example(stem["kind"], stem["segments"]),
                dict.fromkeys(names, LAYOUTS[stem["kind"]]), traced, {a: AXES[a][1] for a in spec.axes})


@dataclass(frozen=True)
class Case:
    """What `tensor_engine.trace` and `validate.module_conformance` take: ``build(**axes)``, its example inputs and
    their layouts, each axis's two traced values and its measured ratios of the base."""
    build: Callable[..., nn.Module]
    example: Callable[[nn.Module], tuple]
    layouts: dict[str, str]
    axes: dict[str, tuple[int, int]]
    ratios: dict[str, tuple[float, ...]]


def _weighted(rng: random.Random, weights: dict, among) -> str:
    names = [n for n in weights if n in among]
    return rng.choices(names, [weights[n] for n in names])[0]


def _piece(rng: random.Random, kind: str) -> Piece:
    opts = {key: rng.choice(values) for key, values in OPTIONS[kind][1].items()}
    if kind == "attn" and opts["form"] == "mha":
        opts |= {"kv": 1, "fused": False, "qk_norm": False, "rope": False, "mup": False}
    if kind == "attn" and opts["fused"]:
        opts["kv"] = 1
    if kind == "attn" and opts["form"] in ("masked", "manual"):
        opts["causal"] = opts["form"] == "masked"
    return Piece(kind, tuple(opts.items()))


def _norm_piece(rng: random.Random, kind: str) -> Piece:
    norm = _weighted(rng, NORM_WEIGHTS, NORMS[kind])
    return Piece("norm", (("kind", norm), ("affine", norm == "handrms" or rng.random() < 0.6),
                          ("groups", rng.choice((1, 2, 4)))))


def _layer(rng: random.Random, kind: str, residual: bool) -> Layer:
    styles = [s for s, (_, _, res, where) in STYLES.items() if kind in where and (res or not residual)]
    style = _weighted(rng, STYLE_WEIGHTS, styles)
    needs, may, _, _ = STYLES[style]
    norm = _norm_piece(rng, kind) if needs or (may and rng.random() < 0.5) else None
    kinds = [k for k, (where, _) in OPTIONS.items() if kind in where]
    pieces = [_piece(rng, _weighted(rng, WEIGHTS, kinds))]
    while rng.random() < 0.4 and len(pieces) < 4:
        side = _piece(rng, _weighted(rng, SIDE, kinds))
        pieces.insert(rng.randrange(len(pieces) + 1), side)
    return Layer(style, norm, tuple(pieces))


def sample(seed: int) -> Spec:
    rng = random.Random(seed)
    stem = _weighted(rng, STEM_WEIGHTS, STEMS)
    first = STEMS[stem]
    mids = [m for (t, m) in MIDS if t == first]
    mid = rng.choice(mids) if mids and rng.random() < (0.5 if first == "i" else 0.1) else None
    later = first if mid is None else MIDS[first, mid]
    stacked = rng.random() < 0.6
    pre = tuple(_layer(rng, first, False) for _ in range(rng.choice((0, 0, 1, 1, 2) if mid else (0, 0, 0, 1))))
    block = tuple(_layer(rng, later, stacked) for _ in range(rng.choice((1, 1, 2, 2, 3))))
    post = tuple(_layer(rng, later, False) for _ in range(rng.choice((0, 0, 0, 1))))
    pool = rng.choice(POOLS[later])
    tied = stem == "tokens" and mid is None and pool is None and rng.random() < 0.5
    spec = Spec(
        stem=Piece("stem", (("kind", stem), ("positions", first == "t" and rng.random() < 0.4),
                            ("segments", stem == "tokens" and rng.random() < 0.2), ("bias", rng.random() < 0.5))),
        pre=pre, mid=mid, block=block, post=post,
        final_norm=_norm_piece(rng, later) if rng.random() < 0.7 else None,
        head=Piece("head", (("pool", pool), ("bias", not tied and rng.random() < 0.5), ("tied", tied))),
        stacked=stacked, axes=("width", "depth", *(a for a, rate in AXIS_RATES.items() if rng.random() < rate)),
        width=16, head_mode=rng.choice(("count", "dim")), head_size=rng.choice((2, 4, 8)),
        bias_init="default" if rng.random() < 0.15 else "zero")
    spec = _settled(spec)
    return replace(spec, width=8) if "heads" in spec.axes or stem == "image" else spec


def constructs(spec: Spec) -> frozenset[str]:
    """Tags of what the spec holds: each piece kind and option value, stream style, norm, stem, type, axis."""
    types = _types(spec)
    tags = {f"axis:{a}" for a in spec.axes} | {f"type:{t}" for t in types.values()}
    tags |= {f"mid:{spec.mid}", "stack" if spec.stacked else "nostack", f"heads:{spec.head_mode}"}
    if any(value is True for p in (*_pieces(spec), spec.stem, spec.head) for key, value in p.opts if key == "bias"):
        tags.add(f"bias:init={spec.bias_init}")
    layers = [layer for s in SECTIONS for layer in getattr(spec, s)]
    norms = [n for n in (*(layer.norm for layer in layers), spec.final_norm) if n is not None]
    tags |= {f"stream:{layer.style}" for layer in layers} | {f"norm:{n['kind']}" for n in norms}
    tags |= {"norm:affine" if n["affine"] else "norm:plain" for n in norms}
    if spec.final_norm:
        tags.add("norm:final")
    for p in (*_pieces(spec), spec.stem, spec.head):
        tags.add(p.kind)
        tags |= {f"{p.kind}:{key}" if value is True else f"{p.kind}:{key}={value}"
                 for key, value in p.opts if value is not False}
    if "attn" not in tags:
        tags = {t for t in tags if not t.startswith("heads:")}
    return frozenset(tags)


def _show(p: Piece) -> str:
    return f"{p.kind}({', '.join(f'{k}={v}' for k, v in p.opts if k != 'kind')})"


def describe(spec: Spec) -> str:
    types = _types(spec)
    lines = [f"axes {', '.join(spec.axes)}; width {spec.width}; heads by {spec.head_mode} {spec.head_size}; "
             f"biases start {spec.bias_init}",
             f"stem {spec.stem['kind']} {_show(spec.stem)} -> {types['pre']}"]
    for section in SECTIONS:
        if section == "block" and spec.mid:
            lines.append(f"mid {spec.mid} -> {types['block']}")
        title = "block (x depth)" if section == "block" and spec.stacked else section
        for layer in getattr(spec, section):
            norm = f"{layer.norm['kind']} {_show(layer.norm)}" if layer.norm else "no norm"
            lines.append(f"{title}: {layer.style} [{norm}] " + " -> ".join(map(_show, layer.pieces)))
    final = f"{spec.final_norm['kind']} {_show(spec.final_norm)}" if spec.final_norm else "no norm"
    written = [f"written: {name} at {'.'.join(map(str, site))}" for site, name in spec.writing]
    return "\n".join([*lines, f"final {final}; head {_show(spec.head)}", *written])


def removable(spec: Spec) -> list:
    """Keys of the droppable parts: a layer ``(section, i)``, its norm ``(section, i, "norm")``, one of its pieces
    ``(section, i, j)``, the final norm, and the stem's and head's extras."""
    keys = [(o,) for p, names in ((spec.stem, ("positions", "segments")), (spec.head, ("tied",)))
            for o in names if p[o]]
    keys += [("final_norm",)] * bool(spec.final_norm)
    for section in SECTIONS:
        for i, layer in enumerate(getattr(spec, section)):
            keys += [(section, i)] + [(section, i, "norm")] * bool(layer.norm)
            keys += [(section, i, j) for j in range(len(layer.pieces))]
    return keys


def restricted(spec: Spec, keep: set) -> Spec:
    """A dropped piece or layer passes its stream through (a layer left without pieces is dropped); a pre- or post-norm
    layer without its norm is a bare residual; an axis left sizing nothing goes."""
    def layers(section):
        for i, layer in enumerate(getattr(spec, section)):
            pieces = tuple(p for j, p in enumerate(layer.pieces) if (section, i, j) in keep)
            if (section, i) not in keep or not pieces:
                continue
            norm = layer.norm if (section, i, "norm") in keep else None
            yield Layer("res" if norm is None and STYLES[layer.style][0] else layer.style, norm, pieces)
    out = replace(
        spec, **{s: tuple(layers(s)) for s in SECTIONS},
        stem=spec.stem.having(**{o: spec.stem[o] and (o,) in keep for o in ("positions", "segments")}),
        head=spec.head.having(tied=spec.head["tied"] and ("tied",) in keep),
        final_norm=spec.final_norm if ("final_norm",) in keep else None)
    out = _settled(out)
    _check(out)
    return out


def _plainer(spec: Spec) -> Iterator[Spec]:
    for axis in spec.axes[:0:-1]:
        yield replace(spec, axes=tuple(a for a in spec.axes if a != axis), stacked=spec.stacked and axis != "depth",
                      width=16 if axis == "heads" else spec.width)
    types = _types(spec)
    for section in SECTIONS:
        layers = getattr(spec, section)

        def swapped(i, layer):
            return replace(spec, **{section: layers[:i] + (layer,) + layers[i + 1:]})
        for i, layer in enumerate(layers):
            yield swapped(i, Layer("res", None, layer.pieces))
            if layer.norm:
                plain = Piece("norm", (("kind", NORMS[types[section]][0]), ("affine", False), ("groups", 1)))
                yield swapped(i, replace(layer, norm=plain))
            for j, p in enumerate(layer.pieces):
                def piece(q):
                    return swapped(i, replace(layer, pieces=layer.pieces[:j] + (q,) + layer.pieces[j + 1:]))
                first = PLAINEST[types[section]]
                yield piece(Piece(first, tuple((k, v[0]) for k, v in OPTIONS[first][1].items())))
                for key, values in OPTIONS[p.kind][1].items():
                    yield piece(p.having(**{key: values[0]}))
    if spec.final_norm:
        yield replace(spec, final_norm=Piece("norm", (("kind", NORMS[types["post"]][0]), ("affine", False),
                                                      ("groups", 1))))
    yield replace(spec, stem=spec.stem.having(bias=False))
    yield replace(spec, head=spec.head.having(bias=False))
    yield replace(spec, head=spec.head.having(pool=POOLS[types["post"]][0], tied=False))
    yield replace(spec, bias_init="zero")
    yield replace(spec, head_mode="count", head_size=2)
    yield replace(spec, width=8)


def simplified(spec: Spec) -> Iterator[Spec]:
    """Each well-typed one-step simplification of ``spec``: an axis dropped, a layer made a bare residual, a norm, a
    piece or one of its options made the plainest of its kind, the readout and base sizes reduced."""
    seen = {spec}
    for candidate in _plainer(spec):
        try:
            candidate = _settled(candidate)
            _check(candidate)
        except SpecError:
            continue
        if candidate not in seen:
            seen.add(candidate)
            yield candidate


@dataclass(frozen=True)
class Rewrite:
    """``spec``: the same function written another way at one site; ``transfer(original, rewritten)`` copies the
    original module's parameters into the rewritten one and returns each original parameter's rewritten names."""
    name: str
    spec: Spec
    transfer: Callable[[nn.Module, nn.Module], dict[str, tuple[str, ...]]]


def _renamed(*pairs: tuple[str, str]) -> Callable:
    """A site's weights and biases copied under other name prefixes, reshaped to the target's shape."""
    return lambda get, shape: {old + end: [(new + end, get(old + end).reshape(shape(new + end)))]
                               for old, new in pairs for end in ("weight", "bias") if get(old + end) is not None}


def _fused(get, shape) -> dict:
    """One qkv projection's rows as the q, k and v projections'."""
    return {f"qkv.{end}": list(zip((f"q.{end}", f"k.{end}", f"v.{end}"), get(f"qkv.{end}").chunk(3)))
            for end in ("weight", "bias") if get(f"qkv.{end}") is not None}


def _stacked(target: str, *sources: str) -> Callable:
    """Several projections' rows stacked into one parameter, ``target`` followed by weight or bias."""
    return lambda get, shape: {f"{source}.{end}": [(target + end, torch.cat([get(f"{s}.{end}") for s in sources]))]
                               for end in ("weight", "bias") for source in sources
                               if get(f"{source}.{end}") is not None}


def _both(*moves: Callable) -> Callable:
    return lambda get, shape: {old: new for move in moves for old, new in move(get, shape).items()}


def _columns(get, shape) -> dict:
    """A projection of a concatenation as one projection per concatenated half."""
    return {"merge.weight": list(zip(("merge_x.weight", "merge_side.weight"), get("merge.weight").chunk(2, dim=1)))}


def _transfer(prefixes: Callable[[nn.Module], list[str]], move: Callable | None) -> Callable:
    """Parameters of equal name copied as they are; under each of the site's ``prefixes``, ``move(get, shape)`` gives
    ``{original name: [(rewritten name, value)]}`` relative to the prefix."""
    def transfer(original: nn.Module, rewritten: nn.Module) -> dict[str, tuple[str, ...]]:
        source, target = dict(original.named_parameters()), dict(rewritten.named_parameters())
        mapping = {name: (name,) for name in source if name in target}
        for name in mapping:
            target[name].copy_(source[name])
        for prefix in prefixes(original) if move else ():
            moved = move(lambda name: source.get(prefix + name), lambda name: target[prefix + name].shape)
            for old, copies in moved.items():
                for new, value in copies:
                    target[prefix + new].copy_(value)
                mapping[prefix + old] = tuple(prefix + new for new, _ in copies)
        if set(mapping) != set(source):
            raise ValueError(f"parameters without a rewritten counterpart: {sorted(set(source) - set(mapping))}")
        return mapping
    return transfer


def _prefixes(section: str, i: int, j: int) -> Callable[[nn.Module], list[str]]:
    """The module paths of piece ``j`` of layer ``i``: one per block for the repeated section."""
    def paths(model: nn.Module) -> list[str]:
        roots = [f"blocks.{n}" for n in range(len(model.blocks))] if section == "block" else [section]
        return [f"{root}.layers.{i}.branch.{j}." for root in roots]
    return paths


def _piece_rewrites(p: Piece, kind: str) -> Iterator[tuple[str, object, Callable | None]]:
    """(the rewrite's name, the piece rewritten or its other spelling's name, its parameter move)."""
    if _attention(p, "sdpa", "masked", "manual") and p["kv"] == 1:
        if p["fused"]:
            yield "qkv:fused->separate", p.having(fused=False), _fused
        else:
            yield "qkv:separate->fused", p.having(fused=True), _stacked("qkv.", "q", "k", "v")
        if not (p["qk_norm"] or p["rope"] or p["mup"]):
            inner = _renamed(("qkv.", "attn.in_proj_")) if p["fused"] else _stacked("attn.in_proj_", "q", "k", "v")
            yield ("attn:handwritten->mha", p.having(form="mha", fused=False),
                   _both(inner, _renamed(("out.", "attn.out_proj."))))
    if _attention(p, "mha"):
        form = "sdpa" if p["causal"] else "manual"
        yield ("attn:mha->handwritten", p.having(form=form, fused=True),
               _renamed(("attn.in_proj_", "qkv."), ("attn.out_proj.", "out.")))
    if p.kind == "tokenconv" and p["kernel"] == 1 and not p["depthwise"]:
        yield "conv1d->linear", Piece("linear", (("bias", p["bias"]),)), _renamed(("conv.", "fc."))
    names = {"conv1d": ("linear->conv1d", _renamed(("fc.", "conv."))), "matmul": ("linear->matmul", None),
             "linear": ("conv2d1x1->linear", _renamed(("conv.", "fc."))),
             "permute": ("heads:view+transpose->reshape+permute", None), "einsum": ("scores:matmul->einsum", None),
             "sum": ("concat+linear->sum", _columns), "split": ("glu:chunk->split", None),
             "swap": ("gate:x*g->g*x", None)}
    for spelling, (name, move) in names.items():
        if WRITINGS[spelling](p, kind):
            yield name, spelling, move


def rewrites(spec: Spec) -> Iterator[Rewrite]:
    """Every single-site rewrite of ``spec`` to the same function: an option flipped to its equivalent form (fused or
    separate qkv, nn.MultiheadAttention or hand-written attention, a kernel-1 Conv1d or a Linear) or a part written in
    another spelling (`WRITINGS`). A site already rewritten is left."""
    taken, types = {site for site, _ in spec.writing}, _types(spec)

    def spelled(site: tuple, name: str, spelling: str, move=None, prefixes=None):
        if site not in taken and _written(spec, site, spelling):
            yield Rewrite(name, replace(spec, writing=(*spec.writing, (site, spelling))), _transfer(prefixes, move))
    yield from spelled(("stack",), "stack:loop->sequential", "sequential")
    yield from spelled(("final_norm",), "norm:module->functional", "functional")
    for section in SECTIONS:
        layers = getattr(spec, section)
        for i, layer in enumerate(layers):
            yield from spelled((section, i), "gain:w*x->x*w", "swap")
            yield from spelled((section, i, "norm"), "norm:module->functional", "functional")
            for j, p in enumerate(layer.pieces):
                for name, other, move in _piece_rewrites(p, types[section]):
                    if isinstance(other, str):
                        yield from spelled((section, i, j), name, other, move, _prefixes(section, i, j))
                    elif (section, i, j) not in taken:
                        pieces = layer.pieces[:j] + (other,) + layer.pieces[j + 1:]
                        swapped = layers[:i] + (replace(layer, pieces=pieces),) + layers[i + 1:]
                        yield Rewrite(name, replace(spec, **{section: swapped}),
                                      _transfer(_prefixes(section, i, j), move))
