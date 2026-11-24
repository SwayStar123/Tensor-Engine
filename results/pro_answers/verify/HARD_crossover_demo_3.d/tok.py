"""Tokenise the head of one FineWeb-Edu shard as experiments/release/preprocess.py does (GPT-2 BPE, EOS per doc, crc32 split). Round 2 referee's script, unchanged."""
import sys
import zlib

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from tokenizers import Tokenizer

shard, out, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
tk = Tokenizer.from_file(hf_hub_download("openai-community/gpt2", "tokenizer.json"))
fs = HfFileSystem()
parts, n = [], 0
with fs.open(f"datasets/HuggingFaceFW/fineweb-edu/{shard}", "rb") as f:
    for batch in pq.ParquetFile(f).iter_batches(batch_size=2000, columns=["id", "text"]):
        keep = [t for i, t in zip(batch.column("id").to_pylist(), batch.column("text").to_pylist())
                if zlib.crc32(i.encode()) % 1000 > 1]
        for enc in tk.encode_batch(keep):
            parts.extend((np.fromiter(enc.ids, dtype=np.uint16), np.array([50256], np.uint16)))
            n += len(enc.ids) + 1
        if n >= limit:
            break
tokens = np.concatenate(parts)[:limit]
np.save(out, tokens)
print(len(tokens), int(tokens.max()))
