"""Planted faults of the citation-link check (`tools.formalization_map.check_citation_links`): a `Stated` citing a
credited claim (across a split literal) that neither rests on it nor is its special case; clean: the claim's own
premise, and a special case."""
from __future__ import annotations

import ast

from tensor_engine.assumptions import UPDATE_INPUT_ALIGNMENT
from tensor_engine.claims import CLAIMS
from tools import formalization_map as fm
from tests.plants import Plant

CITES = '"the update acts exactly (claims." + "ALIGNED_UPDATE_ACTION)"'


def _check(source: str) -> list[str]:
    visitor = fm._StatedCalls("m", {})
    visitor.visit(ast.parse(source))
    return fm.check_citation_links(fm._sites(visitor.calls, visitor.cited), CLAIMS,
                                   {"aligned_update_action": "rule"}, {})


PLANTS = {
    "tools.formalization_map:check_citation_links": (
        Plant(lambda: _check(f'P = Stated("unlinked premise", {CITES})'),
              lambda: _check(f'P = Stated({UPDATE_INPUT_ALIGNMENT.name!r}, {CITES})')),
        Plant(lambda: _check(f'P = Stated("unlinked premise", {CITES})'),
              lambda: _check(f'P = Stated("unlinked premise", {CITES}, special_cases=("aligned_update_action",))'))),
}
