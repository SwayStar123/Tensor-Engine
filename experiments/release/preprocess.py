"""Prepare deterministic release-corpus shards."""

from __future__ import annotations

import argparse
from itertools import islice
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
from typing import TYPE_CHECKING
import zlib

import numpy as np

if TYPE_CHECKING:    # the preprocessor runs without importing the engine
    from tensor_engine.checks import Passed

DATASET = "HuggingFaceFW/fineweb-edu"
CONFIG = "sample-100BT"
DATA_PREFIX = "sample/100BT/"
GPT2 = "openai-community/gpt2"
TOKENIZER = "tokenizer.json"
BYTES_PER_TOKEN = 2.0    # ASSUMED parquet bytes per GPT-2 token (PROTOCOL.md, "about 2"); never measured here
SIZE_MARGIN = 1.25    # ASSUMED safety factor on the estimate, covering a true 2.5 bytes per token
TRAIN_SHARE = 0.998    # crc split: buckets 0 and 1 of 1000 are test and val
REFERENCE = "model.safetensors"    # the checkpoint gpt2_reference.load_checkpoint reads, offline, from the download directory


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _split(ident: str) -> str:
    bucket = zlib.crc32(ident.encode("utf-8")) % 1000
    return "test" if bucket == 0 else "val" if bucket == 1 else "train"


_WORKER_TOKENIZER = None
_WORKER_KIND = None
_WORKER_EOS = None


def _init_worker(kind: str, tokenizer_path: str | None, eos: int) -> None:
    global _WORKER_TOKENIZER, _WORKER_KIND, _WORKER_EOS
    _WORKER_KIND = kind
    _WORKER_EOS = eos
    if kind == "gpt2":
        from tokenizers import Tokenizer

        _WORKER_TOKENIZER = Tokenizer.from_file(tokenizer_path)


def _encode_chunk(documents: list[tuple[str, str]]) -> list[tuple[str, np.ndarray]]:
    texts = [text for _, text in documents]
    if _WORKER_KIND == "bytes":
        encoded = (text.encode("utf-8") for text in texts)
    else:
        encoded = (item.ids for item in _WORKER_TOKENIZER.encode_batch(texts))
    result = []
    for (ident, _), ids in zip(documents, encoded):
        tokens = np.fromiter(ids, dtype="<u2")
        tokens = np.append(tokens, np.uint16(_WORKER_EOS))
        result.append((_split(ident), tokens))
    return result


class _ShardWriter:
    def __init__(self, root: Path, split: str, limit: int):
        if limit <= 0:
            raise ValueError(f"shard_tokens must be positive, got {limit}")
        self.root = root
        self.split = split
        self.limit = limit
        self.entries: list[dict] = []
        self.tokens = 0
        self.max_write_tokens = 0
        self._file = None
        self._hash = None
        self._shard_tokens = 0
        self._path = None

    def _open(self) -> None:
        name = f"{self.split}_{len(self.entries):05d}.bin"
        self._path = self.root / name
        self._file = self._path.open("wb")
        self._hash = hashlib.sha256()

    def add(self, tokens: np.ndarray) -> None:
        tokens = np.asarray(tokens, dtype="<u2")
        offset = 0
        while offset < len(tokens):
            if self._file is None:
                self._open()
            count = min(self.limit - self._shard_tokens, len(tokens) - offset)
            data = tokens[offset : offset + count].tobytes()
            self._file.write(data)
            self._hash.update(data)
            self._shard_tokens += count
            self.tokens += count
            self.max_write_tokens = max(self.max_write_tokens, count)
            offset += count
            if self._shard_tokens == self.limit:
                self.flush()

    def flush(self) -> None:
        if self._file is None:
            return
        self._file.close()
        self.entries.append(
            {
                "file": self._path.name,
                "tokens": self._shard_tokens,
                "sha256": self._hash.hexdigest(),
            }
        )
        self._file = None
        self._hash = None
        self._path = None
        self._shard_tokens = 0


def _finish_manifest(writers, tokenizer: str, vocab: int, eos: int) -> dict:
    for writer in writers.values():
        writer.flush()
    return {
        "tokenizer": tokenizer,
        "vocab": vocab,
        "eos": eos,
        "dtype": "uint16",
        "splits": {key: writer.entries for key, writer in writers.items()},
    }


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
        tokens = np.fromiter((*encode(text), eos), dtype="<u2")
        writers[_split(ident)].add(tokens)
    return _finish_manifest(writers, tokenizer, vocab, eos)


def _text_documents(path: Path, separator: str):
    if not separator:
        raise ValueError("separator must not be empty")
    pending = ""
    index = 0
    with path.open(encoding="utf-8") as source:
        while block := source.read(1 << 20):
            parts = (pending + block).split(separator)
            pending = parts.pop()
            for value in parts:
                yield str(index), value
                index += 1
    yield str(index), pending


def _source_documents(args):
    if args.text:
        yield from _text_documents(Path(args.text), args.separator)
        return
    import pyarrow.parquet as pq

    sources = json.loads((Path(args.src) / "sources.json").read_text())
    for entry in sorted(sources["files"], key=lambda item: item["path"]):
        parquet = pq.ParquetFile(Path(args.src) / entry["path"])
        for batch in parquet.iter_batches(
            columns=["id", "text"], batch_size=args.batch_documents
        ):
            yield from zip(
                batch.column("id").to_pylist(), batch.column("text").to_pylist()
            )


def _chunks(documents, size: int):
    if size <= 0:
        raise ValueError(f"batch_documents must be positive, got {size}")
    chunk = []
    for document in documents:
        chunk.append(document)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _ordered_chunks(pool, chunks, pending: int):
    """Run ordered imap while limiting queued input and completed output."""
    while batch := list(islice(chunks, pending)):
        yield from pool.imap(_encode_chunk, batch, chunksize=1)


def tokenize(args) -> None:
    src, out = Path(args.src), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output directory must be empty: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.parent / f".{out.name}.staging-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    tokenizer_path = src / TOKENIZER if args.tokenizer == "gpt2" else None
    eos, vocab = (256, 256) if args.tokenizer == "bytes" else (50256, 50257)
    writers = {
        s: _ShardWriter(staging, s, args.shard_tokens) for s in ("train", "val", "test")
    }
    started = time.perf_counter()
    with mp.Pool(
        args.workers,
        initializer=_init_worker,
        initargs=(args.tokenizer, str(tokenizer_path) if tokenizer_path else None, eos),
    ) as pool:
        chunks = _chunks(_source_documents(args), args.batch_documents)
        for encoded_chunk in _ordered_chunks(pool, chunks, max(1, args.workers * 2)):
            for split, tokens in encoded_chunk:
                writers[split].add(tokens)
    manifest = _finish_manifest(writers, args.tokenizer, vocab, eos)
    if args.text:
        path = Path(args.text)
        source_files = [{"path": str(path), "sha256": _sha256(path)}]
        dataset, config = "text", None
    else:
        source_files = json.loads((src / "sources.json").read_text())["files"]
        dataset, config = DATASET, CONFIG
    manifest["source"] = {"dataset": dataset, "config": config, "files": source_files}
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if out.exists():
        out.rmdir()
    os.replace(staging, out)
    counts = {split: writer.tokens for split, writer in writers.items()}
    elapsed = time.perf_counter() - started
    total = sum(counts.values())
    print("tokens: " + ", ".join(f"{split}={count}" for split, count in counts.items()))
    print(f"throughput: {total / elapsed:.0f} tokens/s")
    print(f"train windows (1025 tokens): {max(0, counts['train'] - 1) // 1024}")


def _select_data_files(paths, count: int | None = None) -> list[str]:
    """The first ``count`` sample-100BT files in name order, or all of them."""
    if count is not None and count <= 0:
        raise ValueError(f"files must be positive, got {count}")
    matches = sorted(
        path
        for path in paths
        if path.startswith(DATA_PREFIX) and path.endswith(".parquet")
    )
    if count is not None and len(matches) < count:
        raise ValueError(
            f"requested {count} {CONFIG} files, but repository has {len(matches)}"
        )
    return matches[:count]


def _fetch(repo: str, repo_type: str, files: list[str], out: Path, known: dict[str, str]) -> list[dict]:
    """Download ``files`` into ``out``, keeping any already there with the remote size; LFS hashes are checked.

    A kept file is not re-hashed when ``known`` (path to sha256, from an earlier ``sources.json``) holds the remote hash.
    """
    from huggingface_hub import HfApi, hf_hub_download

    remote = {
        info.path: info
        for info in HfApi().get_paths_info(repo, files, repo_type=repo_type)
    }
    records = []
    for name in files:
        path = out / name
        lfs = remote[name].lfs
        if not (path.is_file() and path.stat().st_size == remote[name].size):
            hf_hub_download(repo, name, repo_type=repo_type, local_dir=out)
        elif lfs is not None and known.get(name) == lfs.sha256:
            records.append({"path": name, "sha256": lfs.sha256})
            continue
        digest = _sha256(path)
        if lfs is not None and digest != lfs.sha256:
            raise ValueError(f"{path} does not match {repo}'s hash; delete it and rerun")
        records.append({"path": name, "sha256": digest})
    return records


def _files_for_tokens(sizes: list[int], tokens: int) -> int:
    """Smallest prefix of ``sizes`` (bytes, in file order) reaching ``tokens`` train tokens under the assumed constants."""
    needed = tokens / TRAIN_SHARE * BYTES_PER_TOKEN * SIZE_MARGIN
    total = 0
    for count, size in enumerate(sizes, 1):
        total += size
        if total >= needed:
            return count
    raise ValueError(f"all {len(sizes)} {CONFIG} files ({total} bytes) are below the {needed:.3g} bytes needed for {tokens} tokens")


def download(args) -> None:
    from huggingface_hub import HfApi

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    listing = HfApi().list_repo_files(DATASET, repo_type="dataset")
    count = args.files
    if args.train_tokens is not None:
        matches = _select_data_files(listing)
        info = {i.path: i.size for i in HfApi().get_paths_info(DATASET, matches, repo_type="dataset")}
        count = _files_for_tokens([info[name] for name in matches], args.train_tokens)
        print(
            f"--train-tokens {args.train_tokens}: {count} files "
            f"(assumed {BYTES_PER_TOKEN} bytes/token, train share {TRAIN_SHARE}, margin {SIZE_MARGIN})"
        )
    paths = _select_data_files(listing, count)
    sources = out / "sources.json"
    known = {}
    if sources.is_file():
        previous = json.loads(sources.read_text())
        known = {r["path"]: r["sha256"] for r in (*previous["files"], previous["tokenizer"], previous["reference"])}
    files = _fetch(DATASET, "dataset", paths, out, known)
    tokenizer, reference = _fetch(GPT2, "model", [TOKENIZER, REFERENCE], out, known)
    record = {"dataset": DATASET, "config": CONFIG, "files": files, "tokenizer": tokenizer, "reference": reference}
    temporary = sources.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(temporary, sources)


def verify(data: Path) -> Passed:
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
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--files", type=int)
    group.add_argument("--train-tokens", type=int)
    p = sub.add_parser("tokenize")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", choices=("gpt2", "bytes"), required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--shard-tokens", type=int, default=2**30)
    p.add_argument("--batch-documents", type=int, default=1024)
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
