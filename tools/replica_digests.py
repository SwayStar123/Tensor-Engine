"""Fail unless each of a split release tier's ``--machines`` recorded the same one replica measurement: each VM builds
its own pinned copy (`tests.coverage_replica`), and its tests record its sha256 in their JUnit (xunit2) properties.

    python tools/replica_digests.py --machines 8 VM1.xml ... VM8.xml
"""
import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.coverage_replica import DIGEST  # noqa: E402


def digests(path) -> set:
    """The replica measurement digests one JUnit file records (None for a property without a value)."""
    return {node.get("value") or None for node in ET.parse(path).iter("property") if node.get("name") == DIGEST}


def main(argv) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--machines", type=int, required=True)
    parser.add_argument("junit", nargs="+")
    args = parser.parse_args(argv)
    found = {Path(path).resolve(): digests(path) for path in args.junit}
    values = set().union(*found.values())
    if len(found) != args.machines or any(len(v) != 1 for v in found.values()) or len(values) != 1 or None in values:
        print(f"{args.machines} machines expected; replica measurements differ or are missing:",
              *(f"  {path}: {sorted(v, key=str)}" for path, v in found.items()), sep="\n")
        return 1
    print(f"one replica measurement {values.pop()} on {args.machines} machines")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
