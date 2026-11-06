"""`experiments.tp_reference`'s summary: real rows grouped by (quantity, op kind, verdict family), out-of-reach entries
and failed runs by reason family, row kinds per (source, optimizer)."""
from experiments.tp_reference import generic_bases, summary, verdict_family
from tensor_engine import Graph, Mono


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
            _row("forward", "W", "real", "TP LARGER", op_kind="linear")]},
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
    assert dict(s["kinds"]) == {("zoo", "sgd", "real"): 3, ("zoo", "sgd", "onset"): 1}
    assert dict(s["reach"]) == {("unsupported", "score_bias", "op kind '_' has no limit rule"): 2,
                                ("skipped", "", "over the N s cap"): 1}
    assert dict(s["status"]) == {("zoo", "sgd", "ran"): 1, ("fuzz", "adam", "out_of_reach"): 2,
                                 ("corpus", "muon", "skipped"): 1}


def test_generic_bases_read_the_graph():
    """A dim's own base size wins; a position index runs at the limit's positions; growing and fixed dims get their
    sizes; each stream its base depth."""
    g = Graph()
    vocab, d, one = g.dim("vocab"), g.dim("d", width=1), g.dim("one", base_size=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    h = g.add(h, g.linear(g.input("pos", g.dim("ctx"), encoding="position_index"), d, "pos_embed"), "with_pos")
    g.loss(g.linear(g.linear(h, one, "squeeze"), vocab, "head"))
    assert generic_bases(g) == ({"vocab": 8, "d": 16, "one": 1, "ctx": 4}, {"stream": 2})
