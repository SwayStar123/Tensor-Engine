"""Fail unless each of a split release tier's ``--machines`` recorded the same one measurement of every replica: each VM
builds its own pinned copy per model (`tests.coverage_replica`), and its tests record its sha256 in their JUnit (xunit2)
properties, one property per model (``DIGEST <model>``).

    python tools/replica_digests.py --machines 8 VM1.xml ... VM8.xml
"""
import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.coverage_replica import DIGEST, MODELS  # noqa: E402


def digests(path) -> dict[str, set]:
    """Per model, the replica measurement digests one JUnit file records (None for a property without a value)."""
    found: dict[str, set] = {}
    for node in ET.parse(path).iter("property"):
        name = node.get("name") or ""
        if name.startswith(f"{DIGEST} "):
            found.setdefault(name.removeprefix(f"{DIGEST} "), set()).add(node.get("value") or None)
    return found


def main(argv) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--machines", type=int, required=True)
    parser.add_argument("junit", nargs="+")
    args = parser.parse_args(argv)
    found = {Path(path).resolve(): digests(path) for path in args.junit}
    values = {model: set().union(*(by_model.get(model, set()) for by_model in found.values())) for model in MODELS}
    # every machine ran a reader; its shard may hold none of a model (`per_machine`); every model is read somewhere alike
    if (len(found) != args.machines or not all(found.values()) or set().union(*found.values()) != set(MODELS)
            or any(len(v) != 1 for by_model in found.values() for v in by_model.values())
            or any(len(v) != 1 or None in v for v in values.values())):
        print(f"{args.machines} machines expected, measurements of {list(MODELS)}; they differ or are missing:",
              *(f"  {path}: {dict(sorted((m, sorted(v, key=str)) for m, v in by_model.items()))}"
                for path, by_model in found.items()), sep="\n")
        return 1
    print(*(f"one {model} measurement {values[model].pop()} on {args.machines} machines" for model in MODELS),
          sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
