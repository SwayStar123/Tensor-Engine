"""A pytest plugin (`-p tests.corpus_blocker`) refusing the import of every top-level module named in $CORPUS_BLOCKED
(comma-separated): `test_corpus_marker` runs files with it under `-m "not corpus"`."""
import os
import sys

BLOCKED = frozenset(os.environ["CORPUS_BLOCKED"].split(","))


class Refuse:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"corpus package {name} imported by a test not marked corpus")


sys.meta_path.insert(0, Refuse())
