"""`tests/cached.py`: the key binds arguments with defaults applied, `copied` hands out independent copies, and a
signature the key cannot be built from is refused."""
import pytest

from tests import cached


def test_default_and_explicit_arguments_share_an_entry():
    calls = []

    @cached.cache
    def build(a, b=2):
        calls.append((a, b))
        return a + b

    assert [build(1), build(1, 2), build(1, b=2), build(a=1)] == [3, 3, 3, 3]
    assert calls == [(1, 2)]


def test_copied_results_are_independent():
    @cached.copied
    def build():
        return {"items": []}

    build()["items"].append(1)
    assert build() == {"items": []}


@pytest.mark.parametrize("variadic", ["*args", "**kwargs"])
def test_variadic_signatures_are_refused(variadic):
    namespace = {}
    exec(f"def build(a, {variadic}): pass", namespace)
    with pytest.raises(TypeError, match="named parameters"):
        cached.cache(namespace["build"])


def test_lazy_table_computes_on_first_access_only():
    calls = []
    table = cached.Lazy(("a", "b"), lambda name: calls.append(name) or name.upper())
    assert calls == [] and list(table) == ["a", "b"] and len(table) == 2
    assert [table["b"], table["b"], table["a"]] == ["B", "B", "A"]
    assert calls == ["b", "a"] and dict(table.items()) == {"a": "A", "b": "B"}
    with pytest.raises(KeyError):
        table["c"]
