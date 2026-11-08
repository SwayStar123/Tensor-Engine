"""`experiments.tp_reference`'s summary: real rows grouped by (quantity, op kind, verdict family), open rows one by
one, out-of-reach entries and failed runs by reason family, row kinds per (source, optimizer)."""
import random

import pytest

from experiments.fuzz.graphs import random_recipe
from experiments.tp_reference import generic_bases, shrink_tasks, summary, verdict_family
from tensor_engine import Graph, Mono
from tensor_engine.torch_ops import ENCODINGS
from tensor_engine.tp.reference import POSITIONS
from tensor_engine.tp.tape import check_regroups


def _row(quantity, name, kind, verdict, op_kind="act"):
    return {"quantity": quantity, "name": name, "step": 0, "op_kind": op_kind, "engine": "0", "tp": "-1/2",
            "kind": kind, "verdict": verdict}


def test_verdict_family_drops_the_row_detail():
    assert verdict_family("TP smaller; the engine predicts r^-1 at this step") == "TP smaller"
    assert verdict_family("LIMIT DIVERGES: logits grow like r^1/2") == "LIMIT DIVERGES"
    assert verdict_family("TP smaller (exactly zero)") == "TP smaller (exactly zero)"


def test_summary_groups_real_rows_and_reasons():
    records = [
        {"source": "zoo", "graph": "a", "optimizer": "sgd", "status": "ran", "rows": [
            _row("forward", "h1", "real", "TP smaller"),
            _row("forward", "h2", "real", "TP smaller; the engine predicts r^-1 at this step"),
            _row("delta", "h1", "onset", "TP smaller; engine's order from step 2"),
            _row("forward", "W", "real", "TP LARGER", op_kind="linear"),
            {**_row("grad", "g", "nondegeneracy", "TP smaller"), "note": "open: rests on 'm'; the limit ..."},
            {**_row("forward", "y", "bound", "TP smaller"), "note": "checked from above only"}],
         "issues": ["assumed: h1 overestimates"], "settings": {"steps": 3}, "fixed_point": 4},
        {"source": "zoo", "graph": "b", "optimizer": "sgd", "status": "ran", "issues": ["no real row: not listed"],
         "settings": {"steps": 3}, "fixed_point": 3,
         "rows": [_row("forward", "h1", "agree", "agree")]},
        {"source": "fuzz", "graph": "3", "optimizer": "adam", "status": "out_of_reach", "rows": [], "out_of_reach": [
            {"name": "s7", "kind": "score_bias", "reason": "op kind 'score_bias' has no limit rule",
             "triage": "unsupported", "where": ""}]},
        {"source": "fuzz", "graph": "4", "optimizer": "adam", "status": "out_of_reach", "rows": [], "out_of_reach": [
            {"name": "s9", "kind": "score_bias", "reason": "op kind 'score_bias' has no limit rule",
             "triage": "unsupported", "where": ""}]},
        {"source": "corpus", "graph": "m", "optimizer": "muon", "status": "skipped", "reason": "over the 1 s cap"},
    ]
    s = summary(records)
    assert dict(s["real"]) == {
        ("forward", "act", "TP smaller"): ["zoo/a/sgd: h1 step 0 engine 0 TP -1/2", "zoo/a/sgd: h2 step 0 engine 0 TP -1/2"],
        ("forward", "linear", "TP LARGER"): ["zoo/a/sgd: W step 0 engine 0 TP -1/2"]}
    assert dict(s["kinds"]) == {("zoo", "sgd", "real"): 3, ("zoo", "sgd", "onset"): 1,
                                ("zoo", "sgd", "nondegeneracy"): 1, ("zoo", "sgd", "bound"): 1,
                                ("zoo", "sgd", "agree"): 1}
    assert s["flagged"] == {"zoo/a/sgd": ["assumed: h1 overestimates"]}
    assert s["short"] == {"zoo/a/sgd": 4}
    assert s["open"] == ["zoo/a/sgd: grad g step 0 engine 0 TP -1/2: open: rests on 'm'; the limit ...",
                         "zoo/a/sgd: forward y step 0 engine 0 TP -1/2: checked from above only"]
    assert dict(s["reach"]) == {("unsupported", "score_bias", "op kind '_' has no limit rule"): 2,
                                ("skipped", "", "over the N s cap"): 1}
    assert dict(s["status"]) == {("zoo", "sgd", "ran"): 2, ("fuzz", "adam", "out_of_reach"): 2,
                                 ("corpus", "muon", "skipped"): 1}


def test_generic_bases_read_the_graph():
    """A dim's own base size wins; growing and fixed dims get their sizes; each stream its base depth."""
    g = Graph()
    vocab, d, one = g.dim("vocab"), g.dim("d", width=1), g.dim("one", base_size=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    h = g.add(h, g.linear(g.input("pos", g.dim("ctx", base_size=4), encoding="position_index"), d, "pos_embed"), "with_pos")
    g.loss(g.linear(g.linear(h, one, "squeeze"), vocab, "head"))
    assert generic_bases(g) == ({"vocab": 8, "d": 16, "one": 1, "ctx": 4}, {"stream": 2})


def test_generic_bases_size_a_position_input_to_the_limits_positions():
    """An undeclared position index holds the limit's POSITIONS positions (its encoding's `indices`), growing or not."""
    for axes in ({}, {"width": 1}):
        g = Graph()
        d = g.dim("d", width=1)
        h = g.linear(g.input("pos", g.dim("ctx", **axes), encoding="position_index"), d, "pos_embed")
        g.loss(g.linear(g.add(h, g.linear(g.input("tokens", g.dim("vocab")), d, "embed"), "x"), g.dim("out"), "head"))
        assert generic_bases(g)[0]["ctx"] == ENCODINGS["position_index"].indices(POSITIONS) == POSITIONS


def test_generic_bases_keep_a_head_merge_whole():
    """A reshape merging (heads, head_dim) into one dim gets their product: the graph's sizes stay consistent."""
    g = Graph()
    d, heads, head_dim = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    q = g.linear(g.input("x", g.dim("in")), (heads, head_dim), "W_q")
    g.loss(g.linear(g.reshape(q, (g.dim("merged", width=1),), "merge"), d, "W_o"))
    assert generic_bases(g)[0] == {"d": 16, "heads": 16, "head_dim": 8, "in": 8, "merged": 128}


def test_shrink_tasks_take_each_groups_smallest_recipe():
    """One task per real group across optimizers and seeds: the recipe with fewest steps (then lowest seed, then the
    optimizer's order), run for the steps its earliest row needs; zoo and corpus records are not shrunk."""
    seeds = sorted(range(6), key=lambda s: (len(random_recipe(random.Random(s)).steps), s))
    small, large = seeds[0], seeds[-1]

    def record(source, graph, optimizer, *rows):
        return {"source": source, "graph": str(graph), "optimizer": optimizer, "status": "ran", "rows": list(rows)}
    grad = {**_row("grad", "h", "real", "TP smaller"), "step": 2}
    records = [record("fuzz", large, "sgd", _row("forward", "h", "real", "TP smaller")),
               record("fuzz", small, "muon", _row("forward", "h", "real", "TP smaller; detail")),
               record("fuzz", small, "adam", _row("forward", "h", "real", "TP smaller"), grad),
               record("zoo", "mlp", "sgd", _row("delta", "h", "real", "TP smaller"))]
    assert shrink_tasks(records) == {
        '["forward", "act", "TP smaller"]': {"key": '["forward", "act", "TP smaller"]', "seed": small,
                                             "optimizer": "adam", "steps": 1},
        '["grad", "act", "TP smaller"]': {"key": '["grad", "act", "TP smaller"]', "seed": small,
                                          "optimizer": "adam", "steps": 3}}


def test_generic_bases_split_a_dim_over_its_declared_part():
    """A reshape splitting a dim into (heads, head_dim) with head_dim declared: heads is the entries over head_dim."""
    g = Graph()
    d, heads, head_dim = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim", base_size=4)
    g.loss(g.linear(g.reshape(g.linear(g.input("x", g.dim("in")), d, "W"), (heads, head_dim), "split"), g.dim("out"), "V"))
    base = generic_bases(g)[0]
    assert base["heads"] * base["head_dim"] == base["d"] and base["head_dim"] == 4
    check_regroups(g, base)


def test_generic_bases_refuse_a_later_regroup_resizing_an_earlier_ones_dim():
    """A merge of (heads, head_dim) into ``merged`` sized from the default heads, then a split of a declared ``k`` that
    resizes heads: the merge's sides no longer agree, and the bases are refused rather than returned."""
    g = Graph()
    heads, head_dim, k = g.dim("heads", width=1), g.dim("head_dim"), g.dim("k", width=1, base_size=5)
    x, out = g.input("x", g.dim("in")), g.dim("out")
    merged = g.reshape(g.linear(x, (heads, head_dim), "W_q"), (g.dim("merged", width=1),), "merge")
    split = g.reshape(g.linear(x, k, "W_k"), (heads,), "split")
    g.loss(g.add(g.linear(merged, out, "W_o"), g.linear(split, out, "W_s"), "logits"))
    with pytest.raises(ValueError, match="merge: .* entries on its two sides"):
        generic_bases(g)
