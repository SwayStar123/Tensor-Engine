import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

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


class _Hub:
    """huggingface_hub with two dataset files and the GPT-2 repository, counting downloads."""

    def __init__(self, monkeypatch):
        self.files = {
            ("dataset", "sample/100BT/a.parquet"): b"aaaa",
            ("dataset", "sample/100BT/b.parquet"): b"bb",
            ("model", "tokenizer.json"): b"{}",
            ("model", "model.safetensors"): b"weights",
        }
        self.downloads = []
        hub = self

        class Api:
            def list_repo_files(self, repo, repo_type):
                return [name for kind, name in hub.files if kind == repo_type]

            def get_paths_info(self, repo, paths, repo_type):
                def lfs(path):
                    if path.endswith((".parquet", ".safetensors")):
                        return SimpleNamespace(sha256=hashlib.sha256(hub.files[repo_type, path]).hexdigest())

                return [
                    SimpleNamespace(path=path, size=len(hub.files[repo_type, path]), lfs=lfs(path))
                    for path in paths
                ]

        def hf_hub_download(repo, name, repo_type, local_dir):
            hub.downloads.append(name)
            target = Path(local_dir) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(hub.files[repo_type, name])

        monkeypatch.setattr("huggingface_hub.HfApi", Api)
        monkeypatch.setattr("huggingface_hub.hf_hub_download", hf_hub_download)


def _download(out, files=None, train_tokens=None):
    preprocess.download(argparse.Namespace(out=str(out), files=files, train_tokens=train_tokens))


def test_download_fetches_the_dataset_tokenizer_and_gpt2_reference_checkpoint(tmp_path, monkeypatch):
    hub = _Hub(monkeypatch)
    _download(tmp_path, 2)
    assert sorted(hub.downloads) == sorted(name for _, name in hub.files)
    sources = json.loads((tmp_path / "sources.json").read_text())
    assert [item["path"] for item in sources["files"]] == ["sample/100BT/a.parquet", "sample/100BT/b.parquet"]
    assert sources["tokenizer"] == {"path": "tokenizer.json", "sha256": hashlib.sha256(b"{}").hexdigest()}
    assert sources["reference"]["path"] == "model.safetensors"
    assert (tmp_path / "model.safetensors").read_bytes() == b"weights"    # what gpt2_reference.load_checkpoint reads
    assert not (tmp_path / "sources.json.tmp").exists()    # sources.json is replaced atomically


def test_download_resumes_after_an_interruption_without_refetching(tmp_path, monkeypatch):
    hub = _Hub(monkeypatch)
    _download(tmp_path, 2)
    first = (tmp_path / "sources.json").read_text()
    hub.downloads.clear()
    _download(tmp_path, 2)
    assert hub.downloads == []
    assert (tmp_path / "sources.json").read_text() == first
    (tmp_path / "sample/100BT/b.parquet").write_bytes(b"b")    # a truncated file
    (tmp_path / "tokenizer.json").unlink()
    _download(tmp_path, 2)
    assert sorted(hub.downloads) == ["sample/100BT/b.parquet", "tokenizer.json"]
    assert (tmp_path / "sources.json").read_text() == first


def test_download_rejects_a_complete_looking_file_with_the_wrong_hash(tmp_path, monkeypatch):
    _Hub(monkeypatch)
    _download(tmp_path, 1)
    (tmp_path / "sources.json").unlink()    # with a recorded hash the same-size file is trusted
    (tmp_path / "sample/100BT/a.parquet").write_bytes(b"xxxx")
    with pytest.raises(ValueError, match="delete it and rerun"):
        _download(tmp_path, 1)


def test_download_skips_hashing_a_complete_file_whose_hash_was_recorded(tmp_path, monkeypatch):
    _Hub(monkeypatch)
    _download(tmp_path, 2)
    hashed = []
    real = preprocess._sha256
    monkeypatch.setattr(preprocess, "_sha256", lambda path: hashed.append(path.name) or real(path))
    _download(tmp_path, 2)
    assert hashed == ["tokenizer.json"]    # the only file without an LFS hash to compare
    (tmp_path / "sources.json").unlink()
    hashed.clear()
    _download(tmp_path, 2)
    assert sorted(hashed) == ["a.parquet", "b.parquet", "model.safetensors", "tokenizer.json"]


def test_download_train_tokens_picks_the_smallest_sufficient_file_count(tmp_path, monkeypatch, capsys):
    hub = _Hub(monkeypatch)
    hub.files["dataset", "sample/100BT/a.parquet"] = b"a" * 1000
    hub.files["dataset", "sample/100BT/b.parquet"] = b"b" * 1000
    per_file = 1000 * preprocess.TRAIN_SHARE / preprocess.BYTES_PER_TOKEN / preprocess.SIZE_MARGIN
    _download(tmp_path / "one", train_tokens=int(per_file))
    assert [f["path"] for f in json.loads((tmp_path / "one/sources.json").read_text())["files"]] == ["sample/100BT/a.parquet"]
    printed = capsys.readouterr().out
    assert "1 files" in printed and "assumed" in printed
    _download(tmp_path / "two", train_tokens=int(per_file) + 1)
    assert len(json.loads((tmp_path / "two/sources.json").read_text())["files"]) == 2
    with pytest.raises(ValueError, match="below the"):
        _download(tmp_path / "three", train_tokens=int(2 * per_file) + 10)


def test_download_requires_exactly_one_of_files_and_train_tokens():
    for argv in ([], ["--files", "1", "--train-tokens", "5"]):
        with pytest.raises(SystemExit):
            preprocess.main(["download", "--out", "x", *argv])
