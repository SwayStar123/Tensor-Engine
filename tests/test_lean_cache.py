import subprocess

from tools.lean_cache import ROOT, nearest


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def _commit(message: str, *parents: str, tree: str = "HEAD^{tree}") -> str:
    """A dangling commit of ``tree`` with these parents."""
    return _git("commit-tree", tree, *(arg for parent in parents for arg in ("-p", parent)), "-m", message)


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


def test_nearest_prefers_the_ancestor_whose_formal_tree_matches_over_a_closer_one():
    """Lake rebuilds what differs under formal/, so the build to restore is the one with the fewest differing files."""
    blob = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=ROOT, check=True, capture_output=True,
                          text=True, input="").stdout.strip()
    formal = _git("rev-parse", "HEAD:formal")
    edited = subprocess.run(["git", "mktree"], cwd=ROOT, check=True, capture_output=True, text=True,
                            input=_git("ls-tree", formal) + f"\n100644 blob {blob}\tcache_probe.lean\n").stdout.strip()
    root_listing = _git("ls-tree", "HEAD^{tree}").replace(f"tree {formal}\tformal", f"tree {edited}\tformal")
    other = subprocess.run(["git", "mktree"], cwd=ROOT, check=True, capture_output=True, text=True,
                           input=root_listing + "\n").stdout.strip()
    matching = _commit("matching")
    differing = _commit("differing", matching, tree=other)
    head = _commit("head", differing)
    assert nearest([matching, differing], head) == matching
