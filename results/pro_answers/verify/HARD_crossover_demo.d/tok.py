"""Tokenise one FineWeb-Edu shard as experiments/release/preprocess.py does (GPT-2 BPE, EOS per doc, crc32 train split)."""
import sys, zlib
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

shard, out, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
tk = Tokenizer.from_file("/tmp/ref/data/tokenizer.json")
pf = pq.ParquetFile(shard)
parts, n, docs = [], 0, 0
for batch in pf.iter_batches(batch_size=2000, columns=["id", "text"]):
    keep = [t for i, t in zip(batch.column("id").to_pylist(), batch.column("text").to_pylist())
            if zlib.crc32(i.encode()) % 1000 > 1]
    for enc in tk.encode_batch(keep):
        ids = np.fromiter(enc.ids, dtype=np.uint16)
        parts.extend((ids, np.array([50256], np.uint16)))
        n += len(ids) + 1
        docs += 1
    if n >= limit:
        break
tokens = np.concatenate(parts)[:limit]
np.save(out, tokens)
print(len(tokens), docs, int(tokens.max()))
