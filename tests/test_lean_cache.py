import subprocess

from tools.lean_cache import ROOT, nearest


def _commit(message: str, *parents: str) -> str:
    """A dangling commit of HEAD's tree with these parents."""
    args = [arg for parent in parents for arg in ("-p", parent)]
    return subprocess.run(["git", "commit-tree", "HEAD^{tree}", *args, "-m", message], cwd=ROOT,
                          check=True, capture_output=True, text=True).stdout.strip()


def test_nearest_is_the_closest_cached_ancestor_and_never_a_descendant_or_unrelated_commit(capsys):
    root = _commit("root")
    older = _commit("older", root)
    parent = _commit("parent", older)
    head = _commit("head", parent)
    unrelated = _commit("unrelated")
    assert nearest([older, parent, unrelated], head) == parent
    assert nearest([older, head], head) == head
    assert nearest([head], older) is None              # a descendant's build is not restored
    assert nearest([unrelated], head) is None
    assert nearest(["0" * 40, parent], head) == parent
    assert "1 cached commits are not in this clone's history" in capsys.readouterr().err
