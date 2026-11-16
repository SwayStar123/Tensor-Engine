"""`tools/golden_diff.py` classifies derivation-golden changes (synthetic shard pairs, one real historical pair)."""
import subprocess

import pytest

from tools import golden_diff

TABLE = """param  shape  multiplier  init std  lr   eps  wd
-----  -----  ----------  --------  ---  ---  --
W_in   h x i  1           1         n    -    1
W_out  o x h  1           n^-1      n^-1 -    n
"""
BASE = ("=== m / sgd / default\n  param W: sigma=1 mu=1\n  forward x: 1\n  issues=[]\n  stated=['a', 'b']\n"
        "--- rules mup None\n" + TABLE)


def diff(new, old=BASE):
    return golden_diff.diff_shard(old, new)


def counts(d):
    return len(d.values), len(d.stated), sum(d.annotations.values()), len(d.added), len(d.removed)


def test_identical_shards_have_no_changes():
    assert counts(diff(BASE)) == (0, 0, 0, 0, 0)


def test_exponent_change_is_a_value_change_with_old_and_new():
    d = diff(BASE.replace("forward x: 1", "forward x: n^(-1/2)"))
    assert counts(d) == (1, 0, 0, 0, 0)
    assert d.values[0][1] == (("", "1", "n^(-1/2)"),)


def test_table_cell_change_names_its_column():
    d = diff(BASE.replace("W_in   h x i  1           1         n ", "W_in   h x i  1           1         n^2"))
    assert counts(d) == (1, 0, 0, 0, 0)
    key, changes = d.values[0]
    assert key[2] == "W_in" and changes == (("lr", "n", "n^2"),)


def test_derive_to_refuse_status_is_a_value_change():
    assert counts(diff(BASE.replace("issues=[]", "issues=['refused: no solution']"))) == (1, 0, 0, 0, 0)


def test_stated_set_change_names_added_and_removed():
    d = diff(BASE.replace("['a', 'b']", "['a', 'c']"))
    assert counts(d) == (0, 1, 0, 0, 0)
    assert d.stated[0][1:] == (["c"], ["b"])


def test_stated_reorder_is_annotation_only():
    d = diff(BASE.replace("['a', 'b']", "['b', 'a']"))
    assert counts(d) == (0, 0, 1, 0, 0)
    assert d.annotations == {"stated reordered": 1}


def test_star_marker_and_footnote_are_annotations():
    starred = BASE.replace("W_in  ", "W_in* ") + "* kept\n"
    d = diff(starred)
    assert counts(d) == (0, 0, 2, 0, 0)
    assert d.annotations == {"star marker": 1, "footnote": 1}
    assert counts(diff(starred.replace("* kept", "* built"), starred)) == (0, 0, 1, 0, 0)


def test_footnote_appearing_or_vanishing_is_an_annotation():
    assert counts(diff(BASE + "* kept\n")) == (0, 0, 1, 0, 0)
    assert counts(diff(BASE, BASE + "* kept\n")) == (0, 0, 1, 0, 0)


def test_changed_table_columns_are_a_reported_value_change():
    d = diff(BASE.replace("wd", "wx"))
    assert counts(d) == (2, 0, 0, 0, 0)
    assert d.values[0][1][0][0] == "columns"


def test_every_table_of_a_case_is_keyed_by_its_label():
    second = "--- rules mup TrainingScale(a=100)\n" + TABLE
    old = BASE + second
    assert counts(diff(old.replace("a=100", "a=7"), old)) == (0, 0, 0, 2, 2)


def test_a_line_after_a_table_is_not_a_table_row():
    assert counts(diff(BASE + "  forward q: 1\n")) == (0, 0, 0, 1, 0)
    assert next(k for k in golden_diff.parse_shard(BASE + "  forward q: 1\n") if k[2] == "forward q")[:2] == (
        "m / sgd / default", "")


def test_duplicate_stated_names_are_not_a_reorder():
    assert counts(diff(BASE.replace("['a', 'b']", "['a', 'a', 'b']"))) == (0, 1, 0, 0, 0)


def test_added_and_removed_rows():
    grown = BASE.replace("  forward x: 1\n", "  forward x: 1\n  forward y: 1\n")
    assert counts(diff(grown)) == (0, 0, 0, 1, 0)
    assert counts(diff(BASE, grown)) == (0, 0, 0, 0, 1)
    dropped = BASE.replace("W_out  o x h  1           n^-1      n^-1 -    n\n", "")
    assert counts(diff(dropped)) == (0, 0, 0, 0, 1)


def test_repeated_keys_pair_by_content_not_position():
    old = "=== c\n  crossover a: x\n  crossover a: y\n"
    assert counts(golden_diff.diff_shard(old, "=== c\n  crossover a: w\n  crossover a: x\n  crossover a: y\n")) == (
        0, 0, 0, 1, 0)


def test_inline_stated_list_is_classified_like_a_stated_line():
    old = "=== c\n  read W: rank=full stated=['p', 'q']\n"
    d = golden_diff.diff_shard(old, old.replace("'q'", "'r'"))
    assert counts(d) == (0, 1, 0, 0, 0)


def test_report_summary_line_and_fail_on_values(capsys, monkeypatch):
    diffs = {"m": diff(BASE.replace("forward x: 1", "forward x: 2"))}
    assert golden_diff.format_report(diffs).splitlines()[-1] == (
        "GOLDEN DIFF: 1 value changes, 0 stated-set changes, 0 annotation-only, 0 added, 0 removed")
    monkeypatch.setattr(golden_diff, "diff_revisions", lambda base, head: diffs)
    assert golden_diff.main(["--fail-on-values"]) == 1
    assert golden_diff.main([]) == 0


def test_real_commit_pair_that_only_reorders_stated_lists():
    """7055850 (O16) reordered the moe shards' stated lists: no value or set moved."""
    try:
        diffs = golden_diff.diff_revisions("7055850^", "7055850")
    except subprocess.CalledProcessError as error:
        pytest.fail(f"commit 7055850 is not in this clone (fetch full history): {error}")
    report = golden_diff.format_report(diffs)
    assert report.splitlines()[-1] == (
        "GOLDEN DIFF: 0 value changes, 0 stated-set changes, 15 annotation-only, 0 added, 0 removed")
    assert {name for name, d in diffs.items() if d.annotations} == {"moe", "moe_unnormalized"}
