"""Monkeypatch a claim (or rule helper) in every engine module that holds it.

A rule reads a claim through the name its module imported (`from .claims import X`), so patching one module's
attribute only reaches the rules defined in that module. Rules may move between modules (e.g. out of `rules.py`
into per-primitive modules), so tests patch by identity instead: every loaded module whose attribute `name` is the
original object gets the new value. Modules of the test package are skipped: they only observe the claim (a test
that imported `X` by name keeps seeing the original, e.g. to restore or rescale it later)."""
import sys


def _is_test_module(module) -> bool:
    name = getattr(module, "__name__", "") or ""
    return name == "tests" or name.startswith("tests.")


def patch_everywhere(monkeypatch, name, original, value):
    """Set attribute `name` to `value` on every loaded (non-test) module whose `name` is `original`; returns them."""
    holders = [m for m in list(sys.modules.values())
               if m is not None and not _is_test_module(m) and getattr(m, name, None) is original]
    assert holders, f"no loaded module holds {name}"
    for m in holders:
        monkeypatch.setattr(m, name, value)
    return holders


def patch_claim(monkeypatch, module, name, value, raising=True):
    """`monkeypatch.setattr(module, name, value)`, but in every module holding `module.name` (see patch_everywhere).
    `raising` is accepted for drop-in compatibility; the attribute must exist on `module` either way."""
    return patch_everywhere(monkeypatch, name, getattr(module, name), value)
