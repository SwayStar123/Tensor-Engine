import re
from pathlib import Path

from tests import references as ref


def test_reference_records_resolve_to_source_anchored_paper_files():
    for record, (filename, anchor) in ref.REFERENCE_SOURCES.items():
        paper = Path(filename)
        assert paper.is_file(), f"{record}: missing {filename}"
        assert anchor in paper.read_text(), f"{record}: missing {anchor} in {filename}"


def test_paper_discrepancy_file_line_references_resolve():
    root = Path(__file__).resolve().parents[1]
    reference = re.compile(r"`((?:docs|tests|tensor_engine|experiments|tools)/[^`*:\s]+):(\d+)(?:-(\d+))?`")
    for paper in (root / "docs/papers").glob("*.md"):
        text = paper.read_text()
        heading = re.search(r"(?m)^#{2,3} 9b\..*$", text)
        if heading is None:
            continue
        following = text[heading.end():]
        next_heading = re.search(r"(?m)^#{2,3} (?:9c\.|10\.)", following)
        section = following[:next_heading.start()] if next_heading else following
        for filename, first, last in reference.findall(section):
            target = root / filename
            end = int(last or first)
            assert target.is_file(), f"{paper}: missing {filename}"
            assert end <= len(target.read_text().splitlines()), f"{paper}: stale {filename}:{first}-{end}"
