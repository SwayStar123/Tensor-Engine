"""Tokenise one FineWeb-Edu sample-100BT shard into the release's Shards format (train split only, crc32 mod 1000 > 1)."""
import json, sys, zlib
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
from tokenizers import Tokenizer

raw, out, n_tokens = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
tk = Tokenizer.from_file(str(raw / "gpt2/tokenizer.json"))
pf = pq.ParquetFile(raw / "sample/100BT/000_00000.parquet")
parts, n = [], 0
for b in pf.iter_batches(batch_size=4000, columns=["id", "text"]):
    keep = [t for i, t in zip(b.column("id").to_pylist(), b.column("text").to_pylist()) if zlib.crc32(i.encode()) % 1000 > 1]
    for e in tk.encode_batch(keep):
        parts += [np.asarray(e.ids, dtype=np.uint16), np.array([50256], np.uint16)]
        n += len(e.ids) + 1
    if n >= n_tokens:
        break
t = np.concatenate(parts)[:n_tokens]
out.mkdir(parents=True, exist_ok=True)
t.tofile(out / "train_000.bin")
json.dump({"dtype": "uint16", "splits": {"train": [{"file": "train_000.bin"}]}}, open(out / "manifest.json", "w"))
print(len(t), int(t.max()))
