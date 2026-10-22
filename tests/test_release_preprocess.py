import argparse
import hashlib
import json

import numpy as np
import pytest

from experiments.release import preprocess
from experiments.release.data import Shards


def _args(source, output, workers, *, batch=3, shard=7):
    return argparse.Namespace(
        src=str(source.parent),
        out=str(output),
        tokenizer="bytes",
        workers=workers,
        shard_tokens=shard,
        batch_documents=batch,
        text=str(source),
        separator="\n\n",
    )


def _tree(path):
    return {item.name: item.read_bytes() for item in path.iterdir()}


def _id_for(split):
    return next(str(i) for i in range(10000) if preprocess._split(str(i)) == split)


def test_format_round_trip_and_manifest_hashes(tmp_path):
    documents = [
        (_id_for("train"), "abcdef"),
        (_id_for("val"), "ghij"),
        (_id_for("test"), "klmno"),
    ]
    manifest = preprocess.encode_documents(
        documents,
        lambda text: list(text.encode()),
        tmp_path,
        tokenizer="bytes",
        vocab=256,
        eos=256,
        shard_tokens=4,
    )
    manifest["source"] = {"dataset": "text", "config": None, "files": []}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    expected = {
        split: [*text.encode(), 256]
        for (ident, text), split in zip(documents, ("train", "val", "test"))
    }
    for split, tokens in expected.items():
        shards = Shards(tmp_path, split)
        actual = np.concatenate([np.asarray(shard) for shard in shards.shards]).tolist()
        assert actual == tokens
    for entries in manifest["splits"].values():
        for entry in entries:
            content = (tmp_path / entry["file"]).read_bytes()
            assert hashlib.sha256(content).hexdigest() == entry["sha256"]


def test_verify_rejects_flipped_byte(tmp_path):
    manifest = preprocess.encode_documents(
        [(_id_for("train"), "payload")],
        lambda text: list(text.encode()),
        tmp_path,
        tokenizer="bytes",
        vocab=256,
        eos=256,
        shard_tokens=20,
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert preprocess.verify(tmp_path)
    shard = next(tmp_path.glob("*.bin"))
    content = bytearray(shard.read_bytes())
    content[-1] ^= 0x80
    shard.write_bytes(content)
    assert not preprocess.verify(tmp_path)


def test_worker_counts_produce_identical_output(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("\n\n".join(f"document-{i}-{'x' * (i % 9)}" for i in range(40)))
    one = tmp_path / "one"
    three = tmp_path / "three"
    preprocess.tokenize(_args(source, one, 1))
    preprocess.tokenize(_args(source, three, 3))
    assert _tree(one) == _tree(three)


def test_tokenize_refuses_nonempty_output_without_changing_it(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("document")
    output = tmp_path / "output"
    output.mkdir()
    sentinel = output / "keep"
    sentinel.write_text("original")
    with pytest.raises(ValueError, match="must be empty"):
        preprocess.tokenize(_args(source, output, 1))
    assert sentinel.read_text() == "original"


def test_streaming_writer_has_bounded_writes(tmp_path, monkeypatch):
    source = tmp_path / "input.txt"
    source.write_text("\n\n".join("x" * 11 for _ in range(100)))
    observed = []
    original = preprocess._ShardWriter

    class ObservedWriter(original):
        def flush(self):
            super().flush()
            observed.append(self.max_write_tokens)

    monkeypatch.setattr(preprocess, "_ShardWriter", ObservedWriter)
    preprocess.tokenize(_args(source, tmp_path / "out", 1, batch=4, shard=13))
    assert observed
    assert max(observed) <= 13
    assert (
        sum(
            (tmp_path / "out" / item["file"]).stat().st_size
            for entries in json.loads((tmp_path / "out" / "manifest.json").read_text())[
                "splits"
            ].values()
            for item in entries
        )
        == 100 * 12 * 2
    )


def test_select_data_files_uses_sample_100bt_folder():
    paths = [
        "sample/10BT/a.parquet",
        "sample/100BT/z.parquet",
        "README.md",
        "sample/100BT/a.parquet",
        "sample-100BT/wrong.parquet",
    ]
    assert preprocess._select_data_files(paths, 2) == [
        "sample/100BT/a.parquet",
        "sample/100BT/z.parquet",
    ]
    with pytest.raises(ValueError, match="requested 3.*repository has 2"):
        preprocess._select_data_files(paths, 3)
