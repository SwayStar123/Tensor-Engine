"""Prepare deterministic release-corpus shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import zlib

import numpy as np


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _bytes_encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))


_WORKER_ENCODER = None


def _init_worker(kind: str, tokenizer_path: str | None) -> None:
    global _WORKER_ENCODER
    if kind == "bytes":
        _WORKER_ENCODER = _bytes_encode
    else:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(tokenizer_path)

        def encode(text):
            return tokenizer.encode(text).ids

        _WORKER_ENCODER = encode


def _encode_doc(item: tuple[str, str]) -> tuple[str, list[int]]:
    ident, value = item
    return ident, _WORKER_ENCODER(value)


class _ShardWriter:
    def __init__(self, root: Path, split: str, limit: int):
        self.root, self.split, self.limit = root, split, limit
        self.buffer: list[int] = []
        self.entries: list[dict] = []

    def add(self, tokens: list[int]) -> None:
        while tokens:
            take = min(self.limit - len(self.buffer), len(tokens))
            self.buffer.extend(tokens[:take])
            del tokens[:take]
            if len(self.buffer) == self.limit:
                self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        name = f"{self.split}_{len(self.entries):05d}.bin"
        path = self.root / name
        np.asarray(self.buffer, dtype="<u2").tofile(path)
        self.entries.append(
            {"file": name, "tokens": len(self.buffer), "sha256": _sha256(path)}
        )
        self.buffer.clear()


def encode_documents(
    documents,
    encode,
    out: Path,
    *,
    tokenizer: str,
    vocab: int,
    eos: int,
    shard_tokens: int,
) -> dict:
    """Encode ``(id, text)`` documents in order using a supplied encoder."""
    out.mkdir(parents=True, exist_ok=True)
    writers = {s: _ShardWriter(out, s, shard_tokens) for s in ("train", "val", "test")}
    for ident, text in documents:
        bucket = zlib.crc32(ident.encode("utf-8")) % 1000
        split = "test" if bucket == 0 else "val" if bucket == 1 else "train"
        writers[split].add([*encode(text), eos])
    for writer in writers.values():
        writer.flush()
    return {
        "tokenizer": tokenizer,
        "vocab": vocab,
        "eos": eos,
        "dtype": "uint16",
        "splits": {key: writer.entries for key, writer in writers.items()},
    }


def _source_documents(args):
    if args.text:
        values = Path(args.text).read_text(encoding="utf-8").split(args.separator)
        return [(str(i), value) for i, value in enumerate(values)]
    import pyarrow.parquet as pq

    sources = json.loads((Path(args.src) / "sources.json").read_text())
    docs = []
    for entry in sorted(sources["files"], key=lambda x: x["path"]):
        table = pq.read_table(Path(args.src) / entry["path"], columns=["id", "text"])
        docs.extend(zip(table["id"].to_pylist(), table["text"].to_pylist()))
    return docs


def tokenize(args) -> None:
    src, out = Path(args.src), Path(args.out)
    tokenizer_path = src / "tokenizer.json" if args.tokenizer == "gpt2" else None
    docs = _source_documents(args)
    with mp.Pool(
        args.workers,
        initializer=_init_worker,
        initargs=(args.tokenizer, str(tokenizer_path) if tokenizer_path else None),
    ) as pool:
        encoded = list(pool.imap(_encode_doc, docs))
    eos, vocab = (256, 256) if args.tokenizer == "bytes" else (50256, 50257)
    encoded_iter = ((ident, ids) for ident, ids in encoded)
    manifest = encode_documents(
        encoded_iter,
        lambda ids: ids,
        out,
        tokenizer=args.tokenizer,
        vocab=vocab,
        eos=eos,
        shard_tokens=args.shard_tokens,
    )
    source_files = []
    if args.text:
        p = Path(args.text)
        source_files.append({"path": str(p), "sha256": _sha256(p)})
        dataset, config = "text", None
    else:
        source_files = json.loads((src / "sources.json").read_text())["files"]
        dataset, config = "HuggingFaceFW/fineweb-edu", "sample-100BT"
    manifest["source"] = {"dataset": dataset, "config": config, "files": source_files}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def download(args) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    paths = sorted(
        p
        for p in api.list_repo_files("HuggingFaceFW/fineweb-edu", repo_type="dataset")
        if "sample-100BT" in p and p.endswith(".parquet")
    )[: args.files]
    records = []
    for remote in paths:
        cached = hf_hub_download(
            "HuggingFaceFW/fineweb-edu", remote, repo_type="dataset"
        )
        target = out / Path(remote).name
        target.write_bytes(Path(cached).read_bytes())
        records.append({"path": target.name, "sha256": _sha256(target)})
    tok = hf_hub_download("openai-community/gpt2", "tokenizer.json")
    (out / "tokenizer.json").write_bytes(Path(tok).read_bytes())
    (out / "sources.json").write_text(
        json.dumps(
            {
                "dataset": "HuggingFaceFW/fineweb-edu",
                "config": "sample-100BT",
                "files": records,
                "tokenizer": {
                    "path": "tokenizer.json",
                    "sha256": _sha256(out / "tokenizer.json"),
                },
            },
            indent=2,
        )
        + "\n"
    )


def verify(data: Path) -> bool:
    manifest = json.loads((data / "manifest.json").read_text())
    ok = True
    for entries in manifest["splits"].values():
        for entry in entries:
            path = data / entry["file"]
            ok &= (
                path.exists()
                and path.stat().st_size == 2 * entry["tokens"]
                and _sha256(path) == entry["sha256"]
            )
    return bool(ok)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download")
    p.add_argument("--out", required=True)
    p.add_argument("--files", type=int, required=True)
    p = sub.add_parser("tokenize")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", choices=("gpt2", "bytes"), required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--shard-tokens", type=int, default=2**30)
    p.add_argument("--text")
    p.add_argument("--separator", default="\n\n")
    p = sub.add_parser("verify")
    p.add_argument("--data", required=True)
    args = parser.parse_args(argv)
    if args.command == "download":
        download(args)
    elif args.command == "tokenize":
        tokenize(args)
    else:
        return 0 if verify(Path(args.data)) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
