"""Hashes of the rulecheck attribute corpus and witness payloads, to compare a branch against master.

Run with PYTHONHASHSEED=0 from the repo root on both checkouts: ``python -m tools.rulecheck_payload_hash``.
"""
import hashlib
import pickle

from tests import rulecheck_differential_shared as shared


def digest(payload) -> str:
    return hashlib.sha256(pickle.dumps(payload)).hexdigest()[:8]


queries, failed, arms, calls = shared._build_attribute_corpus()
for name, part in (("queries", queries), ("failed", failed), ("arms", arms), ("calls", calls)):
    print(name, digest(part))
print("witnesses", digest(shared._build_attribute_encoding_witnesses()))
