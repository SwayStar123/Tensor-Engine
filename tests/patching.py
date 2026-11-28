"""Monkeypatch a claim (or rule helper) in every engine module that holds it.

A rule reads a claim through the name its module imported (`from .claims import X`), so patching one module's
attribute only reaches the rules defined in that module. Rules may move between modules (e.g. out of `rules.py`
into per-primitive modules), so tests patch by identity instead: every loaded engine module whose attribute `name`
is the original object gets the new value. Modules of the test package are not engine modules: they only observe
the claim (a test that imported `X` by name keeps seeing the original, e.g. to restore or rescale it later).

Engine modules are the loaded `tensor_engine*` and `tools*` modules. Scanning every loaded module is slow (thousands
of modules, and attribute reads on lazily loaded ones import them), and a test fixture may patch tens of thousands
of times, so the holders of a (name, original) pair are cached. The cache is rebuilt when the set of loaded modules
changes, and each use re-checks that the cached holders still hold the original (an outer patch may have replaced
it)."""
import sys
from fractions import Fraction

from tensor_engine.rules import depth_coherence as _stated_depth_coherence     # the engine's policy, before any patch

ENGINE_PACKAGES = ("tensor_engine", "tools")

# (name, id(original)) -> (number of loaded modules at the scan, the original, the holders found)
_holders: dict[tuple[str, int], tuple[int, object, list]] = {}


def _is_engine_module(module_name: str) -> bool:
    return module_name.split(".", 1)[0] in ENGINE_PACKAGES


def _scan(name, original) -> list:
    return [m for module_name, m in list(sys.modules.items())
            if m is not None and _is_engine_module(module_name) and getattr(m, name, None) is original]


def holders_of(name, original) -> list:
    """The loaded engine modules whose attribute `name` is `original` right now."""
    key = (name, id(original))
    cached = _holders.get(key)
    if cached is None or cached[0] != len(sys.modules) or cached[1] is not original:
        cached = _holders[key] = (len(sys.modules), original, _scan(name, original))
    return [m for m in cached[2] if getattr(m, name, None) is original]


def patch_everywhere(monkeypatch, name, original, value):
    """Set attribute `name` to `value` on every loaded engine module whose `name` is `original`; returns them."""
    holders = holders_of(name, original)
    assert holders, f"no loaded module holds {name}"
    for m in holders:
        monkeypatch.setattr(m, name, value)
    return holders


def patch_claim(monkeypatch, module, name, value):
    """`monkeypatch.setattr(module, name, value)`, but in every module holding `module.name` (see patch_everywhere).
    The attribute must exist on `module`."""
    return patch_everywhere(monkeypatch, name, getattr(module, name), value)


def with_constants(claim, **constants):
    """A copy of `claim` with the named constants replaced."""
    return claim.__class__(**{**claim.__dict__, "constants": tuple((k, Fraction(constants.get(k, v)))
                                                                    for k, v in claim.constants)})


def without_facts(claim, *facts):
    """A copy of `claim` without the named `Claim.facts`."""
    return claim.__class__(**{**claim.__dict__, "facts": {k: v for k, v in claim.facts.items() if k not in facts}})


def patch_depth_coherence(monkeypatch, **channels):
    """Read the named channels' depth sums (`rules.depth_coherence`, e.g. ``prop="aligned"``) with the given coherence
    instead of the stated depth-coherence policy, whether the block is tied or not. These counterfactual policy changes
    show what each reading would force (the own-change channels' stated reading is `Assumptions.depth_coherence`). A
    later call replaces an earlier one."""
    from tensor_engine import rules
    monkeypatch.setattr(rules, "depth_coherence",
                        lambda channel, op, a: channels.get(channel, _stated_depth_coherence(channel, op, a)))


def register_activation(monkeypatch, name: str, spec, like: str):
    """Register ``spec`` as activation ``name`` for the test, its positivity.ATTAINS rows ``like``'s read upper_only (a
    test activation proves no lower bound: `attainment.Unattained` raises on an unlisted read)."""
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.claims import positivity
    monkeypatch.setitem(ACTIVATIONS, name, spec)
    for key in [key for key in positivity.ATTAINS if key[0] == "act" and key[4].startswith(f"{like}: ")]:
        monkeypatch.setitem(positivity.ATTAINS, (*key[:4], f"{name}: {key[4].removeprefix(f'{like}: ')}"),
                            f"upper_only: test activation {name}")
