"""Dependency maps in the R2 bucket (`tools.lean_cache.Store`), as `dep-maps/<commit>.json.gz`:

    python tools/dep_map_store.py upload MAP          # a whole map (nightly, on master)
    python tools/dep_map_store.py fetch --out MAP     # the newest stored map HEAD may use (`dep_map.newest`)

Apart from `tools/dep_map.py`, which `tests/merge_train.py` imports: the bucket's client is no test's dependency.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])     # this checkout

from tools.dep_map import MAX_BEHIND, newest, read_map, write_map  # noqa: E402
from tools.lean_cache import Store  # noqa: E402

STORED = "dep-maps/"


def upload(path: str):
    found = read_map(path)
    if found.get("part") or found.get("sample"):
        sys.exit("dep_map_store upload: only a whole map")
    Store().put(f"{STORED}{found['commit']}.json.gz", gzip.compress(json.dumps(found).encode()))


def fetch(out: str):
    store = Store()
    stored = {key.removeprefix(STORED).removesuffix(".json.gz") for key, *_ in store.list(STORED)}
    if (commit := newest(stored)) is None:
        sys.exit(f"dep_map_store fetch: no stored map among HEAD's last {MAX_BEHIND} first-parent commits: run "
                 "everything")
    write_map(out, json.loads(gzip.decompress(store.get(f"{STORED}{commit}.json.gz").data)))
    print(f"the map of {commit}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("upload", help="store a whole map").add_argument("map")
    commands.add_parser("fetch", help="the newest stored map HEAD may use").add_argument("--out", required=True)
    options = parser.parse_args()
    if options.command == "upload":
        upload(options.map)
    else:
        fetch(options.out)


if __name__ == "__main__":
    main()
