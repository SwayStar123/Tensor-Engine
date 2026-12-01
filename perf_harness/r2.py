"""put/get files on the R2 bucket (tools.lean_cache.Store). usage: python r2.py put LOCAL KEY | get KEY LOCAL | list PREFIX"""
import sys
from pathlib import Path

sys.path.insert(0, ".")
from tools.lean_cache import Store

store = Store()
op = sys.argv[1]
if op == "put":
    store.put(sys.argv[3], Path(sys.argv[2]).read_bytes())
    print("put", sys.argv[3])
elif op == "get":
    blob = store.get(sys.argv[2])
    Path(sys.argv[3]).write_bytes(blob.data)
    print("got", sys.argv[2], len(blob.data))
else:
    for key, modified, size, _ in store.list(sys.argv[2]):
        print(key, modified, size)
