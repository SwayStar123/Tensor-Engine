"""Measured token law: FineWeb-Edu sample-100BT train-split documents (`experiments/release/preprocess.py`: crc32(id) %
1000 >= 2, GPT-2 BPE, EOS 50256 appended per document), row groups spread over the first FILES shards.

    python fetch_tokens.py            # data/stream.npy (uint16 token stream), data/counts.npy, data/meta.json
"""
import json
import zlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tokenizers import Tokenizer

HERE = Path(__file__).parent
DATA = HERE / "data"
FILES = 8                 # shards 000_00000 .. 000_00007
GROUPS = (0, 181, 362, 543, 700)   # row groups of 1000 documents each, spread through a shard
EOS, VOCAB = 50256, 50304


def main():
    fs = HfFileSystem()
    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    parts, docs, dropped = [], 0, 0
    for i in range(FILES):
        path = f"datasets/HuggingFaceFW/fineweb-edu/sample/100BT/000_{i:05d}.parquet"
        with fs.open(path, block_size=1 << 22) as f:
            pf = pq.ParquetFile(f)
            for g in GROUPS:
                table = pf.read_row_group(g, columns=["text", "id"]).to_pydict()
                keep = [t for t, d in zip(table["text"], table["id"]) if zlib.crc32(d.encode()) % 1000 >= 2]
                dropped += len(table["id"]) - len(keep)
                docs += len(keep)
                for enc in tok.encode_batch(keep):
                    parts.append(np.append(np.asarray(enc.ids, dtype=np.uint16), np.uint16(EOS)))
                print(path, g, docs, sum(map(len, parts)), flush=True)
    stream = np.concatenate(parts)
    np.save(DATA / "stream.npy", stream)
    np.save(DATA / "counts.npy", np.bincount(stream, minlength=VOCAB).astype(np.int64))
    (DATA / "meta.json").write_text(json.dumps({"files": FILES, "row_groups": GROUPS, "documents": docs,
                                                "dropped_val_test": dropped, "tokens": int(len(stream))}, indent=1))


if __name__ == "__main__":
    main()
