"""Hashes of the rulecheck attribute corpus and witnesses as the suite consumes them, to compare checkouts.

Run with PYTHONHASHSEED=0 from the repo root on each checkout: ``python -m tools.rulecheck_payload_hash``.
"""
import hashlib
import pickle
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tests import cached, disk_cache, rulecheck_differential_shared as shared


def digest(payload) -> str:
    """Hash the value and its sharing after a pickle round trip."""
    return hashlib.sha256(pickle.dumps(pickle.loads(pickle.dumps(payload)))).hexdigest()[:24]


def main() -> None:
    previous_root = disk_cache.ROOT
    with TemporaryDirectory(prefix="rulecheck-payload-") as root:
        disk_cache.ROOT = Path(root)
        try:
            queries, failed, arms, rule_arms = shared._attribute_summary()
            for name, part in (("queries", queries), ("failed", failed), ("arms", arms), ("rule_arms", rule_arms),
                               ("calls", list(shared._attribute_calls()))):
                print(name, digest(part))
            print("witnesses", digest(shared._attribute_encoding_witnesses()))
        finally:
            cached.clear()  # release mapped entries before removing the temporary directory
            disk_cache.ROOT = previous_root


if __name__ == "__main__":
    main()
