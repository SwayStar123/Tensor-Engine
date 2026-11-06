"""Hashes of the rulecheck attribute corpus and witnesses as the suite consumes them, to compare checkouts.

Run with PYTHONHASHSEED=0 from the repo root on each checkout: ``python -m tools.rulecheck_payload_hash``.
"""
import hashlib
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tests import rulecheck_differential_shared as shared


def digest(payload) -> str:
    """Hash of the pickle round trip: equal hashes mean the same value and sharing, not equal raw bytes of a fresh build."""
    return hashlib.sha256(pickle.dumps(pickle.loads(pickle.dumps(payload)))).hexdigest()[:24]


def main() -> None:
    queries, failed, arms, rule_arms = shared._attribute_summary()
    for name, part in (("queries", queries), ("failed", failed), ("arms", arms), ("rule_arms", rule_arms),
                       ("calls", list(shared._attribute_calls()))):
        print(name, digest(part))
    print("witnesses", digest(shared._attribute_encoding_witnesses()))


if __name__ == "__main__":
    main()
