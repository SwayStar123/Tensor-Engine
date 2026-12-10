"""Currency checks of the private working docs (never exported, as they are not)."""
import re

from tests.test_library_api import MAP_COUNT, ROOT
from tests.test_rulelang import single_source_count


def test_no_working_doc_copies_the_formalization_maps_claim_counts():
    """The dated log keeps past counts as history; every other working doc must not copy the map's."""
    for doc in ("docs/findings.md", "docs/formalization.md", "docs/todo.md", "docs/done.md"):
        assert not MAP_COUNT.search(" ".join((ROOT / doc).read_text(encoding="utf-8").split())), doc


def test_the_formalization_checklist_states_the_single_source_count():
    checklist = ROOT / "docs" / "formalization.md"
    assert re.search(single_source_count(), checklist.read_text(encoding="utf-8")), "stale single-source count"
