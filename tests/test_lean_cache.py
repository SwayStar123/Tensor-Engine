"""`tools/lean_cache.py` against a directory-backed fake store (never the real bucket); `lake` is replaced except in
the `lean` tests, which run the real one on a tiny throwaway Lake project."""
import hashlib
import http.client
import http.server
import io
import json
import os
import re
import ssl
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tests.lean_runner import requires_lean
from tools import lean_cache

DAY = 86400


def read_object(data: bytes):
    return lean_cache.read_object(data)


class FakeStore:
    """The store's interface over a directory, recording every put."""

    def __init__(self, root: Path):
        self.root, self.scratch, self.puts, self.deletes = root, root.parent / f"{root.name}-scratch", [], []
        self.calls = []         # (kind, key) of every get, head, list and put
        self.scratch.mkdir(parents=True)

    def path(self, key: str) -> Path:
        return self.root / key

    def get(self, key):
        self.calls.append(("get", key))
        return self.path(key).read_bytes() if self.path(key).is_file() else None

    def modified(self, key):
        path = self.path(key)
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc) if path.is_file() else None

    def head(self, key):
        self.calls.append(("head", key))
        return self.modified(key)

    def put(self, key, data):
        if "/modules/" in key:      # a visible module object implies its artifacts
            prefix = key.split("/modules/")[0]
            for line in read_object(data)[1].values():
                assert self.path(lean_cache.artifact_key(prefix, json.loads(line)[1])).is_file(), line
        self.puts.append(key)
        self.calls.append(("put", key))
        fd, tmp = tempfile.mkstemp(dir=self.scratch)
        os.write(fd, data)
        os.close(fd)
        self.path(key).parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, self.path(key))

    def list(self, prefix):
        self.calls.append(("list", prefix))
        for path in sorted(self.root.rglob("*")):
            key = path.relative_to(self.root).as_posix()
            if path.is_file() and key.startswith(prefix):
                yield key, self.modified(key), path.stat().st_size

    def delete(self, key):
        self.deletes.append(key)
        self.path(key).unlink()

    def age(self, key, days):
        stamp = datetime.now().timestamp() - days * DAY
        os.utime(self.path(key), (stamp, stamp))

    def age_all(self, days):
        for key, _, _ in list(self.list("")):
            self.age(key, days)


@pytest.fixture
def store(tmp_path, monkeypatch):
    fake = FakeStore(tmp_path / "bucket")
    monkeypatch.setattr(lean_cache, "Store", lambda: fake)
    return fake


def h(text: str) -> str:
    return text.ljust(16, "0")


class FakeLake:
    """Records calls; `build -o` writes ``mappings``; `cache get` records the mapping file, flags and Lake config."""

    def __init__(self, cache: Path):
        self.cache, self.calls, self.mappings, self.status, self.cache_gets = cache, [], None, {}, []
        self.on_build = None

    def __call__(self, *args, env=None, **kwargs):
        self.calls.append((args, env))
        if args[:3] == ("env", "printenv", "LAKE_CACHE_DIR"):
            return subprocess.CompletedProcess(args, self.status.get("env", 0), stdout=f"{self.cache}\n")
        if args[0] == "build" and self.on_build:
            self.on_build()
        if args[0] == "build" and "-o" in args and self.mappings is not None:
            Path(args[args.index("-o") + 1]).write_text(self.mappings)
        if args[:2] == ("cache", "get"):
            self.cache_gets.append((Path(args[2]).read_text(), args[3:], Path(env["LAKE_CONFIG"]).read_text()))
        return subprocess.CompletedProcess(args, self.status.get(args[0], 0))


# (input hash, artifact name, trace path relative to the build directory) per owning module
TARGETS = {
    "Fake.A": [("a1", "a1.ltar", "lib/lean/Fake/A.trace"), ("a2", "a2.o", "ir/Fake/A.c.o.export.trace")],
    "Fake.B": [("b1", "b1.ltar", "lib/lean/Fake/B.trace")],
    "Main": [("e1", "e1", "bin/tool.trace")],
}
ORPHAN = json.dumps([h("9"), "zz.ltar"])


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A fake `formal/` (A <- B <- Main, unrelated C), its build traces and local Lake cache; returns the FakeLake."""
    formal = tmp_path / "formal"
    files = {"lean-toolchain": "leanprover/lean4:v4.34.1\n", "lake-manifest.json": "{}",
             "lakefile.toml": 'name = "Fake"\n[[lean_lib]]\nname = "Fake"\n[[lean_exe]]\nname = "tool"\nroot = "Main"\n',
             "Fake/A.lean": "def a := 1\n", "Fake/B.lean": "import Fake.A\n", "Fake/C.lean": "def c := 3\n",
             "Main.lean": "import Fake.B\ndef main := 1\n"}
    for name, text in files.items():
        (formal / name).parent.mkdir(parents=True, exist_ok=True)
        (formal / name).write_text(text)
    build, cache = formal / ".lake" / "build", tmp_path / "lake-cache"
    for entries in TARGETS.values():
        for digest, artifact, trace in entries:
            (build / trace).parent.mkdir(parents=True, exist_ok=True)
            (build / trace).write_text(json.dumps({"depHash": h(digest)}))
            (cache / "artifacts").mkdir(parents=True, exist_ok=True)
            (cache / "artifacts" / artifact).write_text(artifact * 5)
    monkeypatch.setattr(lean_cache, "FORMAL", formal)
    monkeypatch.setattr(lean_cache, "BUILD", build)
    for name in lean_cache.CREDENTIALS:
        monkeypatch.setenv(name, "x")
    fake = FakeLake(cache)
    fake.mappings = "\n".join(['"2026-03-17"', *(json.dumps([h(d), a]) for e in TARGETS.values() for d, a, _ in e),
                               ORPHAN]) + "\n"
    monkeypatch.setattr(lean_cache, "lake", fake)
    return fake


def mapping_path(tmp_path: Path) -> Path:
    path = tmp_path / "mappings.jsonl"
    path.write_text(lean_cache.lake.mappings)
    return path


def module_key(module: str) -> str:
    return f"{lean_cache.scope()}/modules/{lean_cache.closure_digests()[module]}.jsonl"


def uploaded(store, tmp_path):
    lean_cache.upload(store, mapping_path(tmp_path), lean_cache.closure_digests())


def test_signatures_match_the_aws_documented_examples():
    """GET /test.txt with a Range header, GET /?max-keys=2&prefix=J, and a PUT whose key has a `$` and extra headers."""
    access, secret = "AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    empty, host, stamp = hashlib.sha256(b"").hexdigest(), "examplebucket.s3.amazonaws.com", "20130524T000000Z"
    base = {"host": host, "x-amz-content-sha256": empty, "x-amz-date": stamp}

    def sign(method, path, query, headers, payload=empty):
        return lean_cache.authorization(method, path, query, headers, payload, access, secret, "us-east-1")

    value = sign("GET", "/test.txt", {}, {**base, "range": "bytes=0-9"})
    assert value == ("AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, "
                     "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, "
                     "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41")
    assert sign("GET", "/", {"max-keys": "2", "prefix": "J"}, base).endswith(
        "Signature=34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7")
    payload = hashlib.sha256(b"Welcome to Amazon S3.").hexdigest()
    put = {"date": "Fri, 24 May 2013 00:00:00 GMT", "host": host, "x-amz-content-sha256": payload,
           "x-amz-date": stamp, "x-amz-storage-class": "REDUCED_REDUNDANCY"}
    assert sign("PUT", "/test$file.text", {}, put, payload).endswith(
        "Signature=98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd")


def test_artifact_keys_use_the_hash_before_the_first_dot():
    assert lean_cache.artifact_key("lake/s", "0a38.tar.gz") == "lake/s/0a38.art"
    assert lean_cache.artifact_key("lake/s", "e5627408ebad59af") == "lake/s/e5627408ebad59af.art"


def test_traces_name_their_module_and_windows_executables_lose_their_suffix():
    exes = {"tool": "Main"}
    assert lean_cache.trace_module("lib/lean/Fake/A.trace", exes) == "Fake.A"
    assert lean_cache.trace_module("ir/Fake/A.c.o.noexport.trace", exes) == "Fake.A"
    assert lean_cache.trace_module("bin/tool.trace", exes) == lean_cache.trace_module("bin/tool.exe.trace", exes) == "Main"
    assert lean_cache.trace_module("bin/other.trace", exes) is None and lean_cache.trace_module("x.trace", exes) is None


def test_lake_runs_without_the_store_credentials(monkeypatch):
    seen = {}
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: seen.update(kwargs))
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "SECRETVALUE")
    monkeypatch.setenv("KEEP_ME", "1")
    lean_cache.lake("build", env={"LAKE_CACHE_DIR": "/c"})
    assert not [name for name in seen["env"] if name.startswith("R2_")]
    assert seen["env"]["KEEP_ME"] == "1" and seen["env"]["LAKE_CACHE_DIR"] == "/c"


def test_connections_tunnel_through_https_proxy_only_when_it_is_set(monkeypatch):
    made = []

    class Stub:
        def __init__(self, *args, **kwargs):
            made.append({"to": args[:2]})

        def set_tunnel(self, host, port=None):
            made[-1]["tunnel"] = (host, port)

    monkeypatch.setattr(http.client, "HTTPSConnection", Stub)
    for name, value in (("R2_ENDPOINT", "https://acct.r2.example"), ("R2_BUCKET", "b"), ("R2_ACCESS_KEY_ID", "a"),
                        ("R2_SECRET_ACCESS_KEY", "s")):
        monkeypatch.setenv(name, value)
    for name in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    lean_cache.Store().connect()
    assert made == [{"to": ("acct.r2.example", None)}]
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    made.clear()
    lean_cache.Store().connect()
    assert made == [{"to": ("proxy.example", 3128), "tunnel": ("acct.r2.example", None)}]
    monkeypatch.setenv("HTTPS_PROXY", "https://proxy.example:3128")
    with pytest.raises(lean_cache.CacheError, match="http://"):
        lean_cache.Store().connect()
    monkeypatch.setenv("R2_ENDPOINT", "http://acct.r2.example")
    with pytest.raises(lean_cache.CacheError, match="https"):
        lean_cache.Store()


def test_scope_is_the_key_safe_toolchain_and_platform(project):
    assert lean_cache.scope().startswith("lake/leanprover-lean4-v4.34.1/")
    assert lean_cache.scope().endswith(f"{os.uname().sysname}-{os.uname().machine}".lower())


def test_closure_digest_follows_the_module_its_imports_and_the_config_only(project):
    formal = lean_cache.FORMAL
    before = lean_cache.closure_digests()
    assert set(before) == {"Fake.A", "Fake.B", "Fake.C", "Main"}
    (formal / "Fake" / "A.lean").write_text("def a := 2\n")
    after = lean_cache.closure_digests()
    changed = {m for m in before if before[m] != after[m]}
    assert changed == {"Fake.A", "Fake.B", "Main"}                # the module and its importers; not unrelated C
    (formal / "Fake" / "C.lean").write_text("def c := 4\n")
    assert {m for m in after if after[m] != lean_cache.closure_digests()[m]} == {"Fake.C"}
    digests = lean_cache.closure_digests()
    (formal / "lake-manifest.json").write_text('{"packages": []}')
    assert all(digests[m] != lean_cache.closure_digests()[m] for m in digests)


def test_upload_groups_mappings_per_module_and_puts_artifacts_before_its_module_object(project, store, tmp_path, capsys):
    uploaded(store, tmp_path)
    prefix = lean_cache.scope()
    for module, entries in TARGETS.items():
        key = module_key(module)
        lines = store.get(key).decode().splitlines()
        assert lines[0] == '"2026-03-17"'
        assert sorted(lines[1:]) == sorted(json.dumps([h(d), a]) for d, a, _ in entries)
        for _, artifact, _ in entries:
            art_key = f"{prefix}/{Path(artifact).stem}.art"
            assert store.get(art_key) == (artifact * 5).encode()
            assert store.puts.index(art_key) < store.puts.index(key)
    assert store.get(f"{prefix}/zz.art") is None
    err = capsys.readouterr().err
    assert "1 mappings match no module trace" in err and ORPHAN in err


def test_an_identical_fresh_module_is_left_a_changed_or_stale_one_is_put_again(project, store, tmp_path):
    uploaded(store, tmp_path)
    store.puts.clear()
    store.calls.clear()
    uploaded(store, tmp_path)
    assert store.puts == []
    kinds = {kind for kind, _ in store.calls}
    assert kinds == {"get", "list"} and sum(kind == "list" for kind, _ in store.calls) == 1    # one listing, no heads
    assert sorted(key for kind, key in store.calls if kind == "get") == sorted(module_key(m) for m in TARGETS)
    key, art = module_key("Fake.B"), f"{lean_cache.scope()}/b1.art"
    store.age(key, 8)
    store.age(art, 8)
    uploaded(store, tmp_path)
    assert store.puts == [art, key]
    assert store.head(key) > datetime.now(timezone.utc) - timedelta(days=1)
    store.path(key).write_bytes(b"garbled")
    store.puts.clear()
    uploaded(store, tmp_path)
    assert store.puts == [key] and store.get(key).startswith(b'"2026-03-17"')     # fresh artifact is not re-put


def test_a_partial_build_keeps_the_entries_of_a_full_one_and_a_lost_artifact_is_put_back(project, store, tmp_path):
    uploaded(store, tmp_path)
    full = store.get(module_key("Fake.A"))
    project.mappings = '"2026-03-17"\n' + json.dumps([h("a1"), "a1.ltar"]) + "\n"        # only A's .ltar was touched
    store.puts.clear()
    uploaded(store, tmp_path)
    assert store.get(module_key("Fake.A")) == full and store.puts == []
    art = f"{lean_cache.scope()}/a1.art"
    store.delete(art)
    uploaded(store, tmp_path)
    assert store.puts == [art]                                  # the identical fresh object itself is left


def test_an_entry_whose_artifact_is_stale_and_cannot_be_refreshed_is_not_refreshed(project, store, tmp_path):
    uploaded(store, tmp_path)
    store.age(f"{lean_cache.scope()}/a2.art", 8)                # present remotely, 8 days old, nothing local to re-put
    store.age(module_key("Fake.A"), 8)
    (project.cache / "artifacts" / "a2.o").unlink()
    project.mappings = '"2026-03-17"\n' + json.dumps([h("a1"), "a1.ltar"]) + "\n"
    uploaded(store, tmp_path)
    assert store.get(module_key("Fake.A")).decode().splitlines()[1:] == [json.dumps([h("a1"), "a1.ltar"])]
    assert store.head(module_key("Fake.A")) > datetime.now(timezone.utc) - timedelta(days=1)


def test_gc_deletes_module_objects_after_30_days_and_artifacts_after_31(store, capsys):
    for key, days in (("lake/old", 31), ("lake/new", 29), ("lake/x/older", 90), ("other/ancient", 99),
                      ("lake/a.art", 30.5), ("lake/b.art", 32)):
        store.put(key, b"12345")
        store.age(key, days)
    lean_cache.gc(store)
    assert sorted(k for k, _, _ in store.list("")) == ["lake/a.art", "lake/new", "other/ancient"]
    assert "kept 2 objects (10 bytes), deleted 3 objects (15 bytes)" in capsys.readouterr().out


def test_gc_deletes_every_module_object_before_any_artifact(store):
    names = ["lake/m/1.jsonl", "lake/a.art", "lake/m/2.jsonl", "lake/b.art", lean_cache.STAMP]
    for key in names:
        store.put(key, b"x")
    store.age_all(40)
    lean_cache.gc(store)
    assert sorted(store.deletes[:3]) == sorted(k for k in names if not k.endswith(".art"))
    assert sorted(store.deletes[3:]) == ["lake/a.art", "lake/b.art"]


def test_gc_spares_an_object_refreshed_after_the_listing(store, monkeypatch):
    for key in ("lake/old", "lake/gone"):
        store.put(key, b"x")
        store.age(key, 40)
    real = store.list

    def listing(prefix):
        items = list(real(prefix))
        store.age("lake/old", 0)                                # another machine re-puts it meanwhile
        return iter(items)

    monkeypatch.setattr(store, "list", listing)
    lean_cache.gc(store)
    assert [k for k, _, _ in real("")] == ["lake/old"]


def test_a_refreshed_entry_survives_the_gc_that_deletes_its_unused_neighbour(project, store, tmp_path):
    uploaded(store, tmp_path)
    store.put("lake/unused", b"x")
    store.age_all(40)
    uploaded(store, tmp_path)                                    # the used entries are re-put
    lean_cache.gc_if_due(store)                                  # the stamp is stale
    names = {k for k, _, _ in store.list("")}
    assert "lake/unused" not in names and module_key("Main") in names and f"{lean_cache.scope()}/e1.art" in names


def test_gc_runs_once_a_day_with_the_stamp_put_first(store, monkeypatch):
    collected = []
    monkeypatch.setattr(lean_cache, "gc", lambda s: collected.append(list(store.puts)[-1:]))
    lean_cache.gc_if_due(store)
    assert collected == [[lean_cache.STAMP]]                      # absent: the stamp is put, then gc runs
    lean_cache.gc_if_due(store)
    assert len(collected) == 1                                    # fresh stamp
    store.age(lean_cache.STAMP, 2)
    lean_cache.gc_if_due(store)
    assert len(collected) == 2 and store.head(lean_cache.STAMP) > datetime.now(timezone.utc) - timedelta(hours=1)
    assert store.get(lean_cache.STAMP)                            # not empty: `head` is a ranged GET


def test_concurrent_uploads_leave_every_module_object_pointing_at_existing_artifacts(project, store, tmp_path):
    path, digests, errors = mapping_path(tmp_path), lean_cache.closure_digests(), []

    def run():
        try:
            lean_cache.upload(store, path, digests)
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=run) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors
    for module in TARGETS:
        for line in store.get(module_key(module)).decode().splitlines()[1:]:
            assert store.get(lean_cache.artifact_key(lean_cache.scope(), json.loads(line)[1])) is not None


def test_fetch_combines_the_found_mappings_and_gets_them_for_the_scope(project, store, tmp_path, capsys, monkeypatch):
    uploaded(store, tmp_path)
    store.delete(module_key("Main"))
    monkeypatch.setattr(project, "calls", [])
    assert lean_cache.try_fetch() is None
    assert (("exe", "cache", "get"), None) in project.calls
    [(mappings, flags, config)] = project.cache_gets
    expected = {json.dumps([h(d), a]) for m in ("Fake.A", "Fake.B") for d, a, _ in TARGETS[m]}
    assert mappings.splitlines()[0] == '"2026-03-17"' and set(mappings.splitlines()[1:]) == expected
    assert flags == (f"--scope={lean_cache.scope()}", "--service=r2")
    assert 'name = "r2"' in config and 'kind = "s3"' in config and 'artifactEndpoint = "http://127.0.0.1:' in config
    assert "2 of 4 modules found, 2 missed" in capsys.readouterr().out


def test_the_signing_proxy_serves_only_art_objects_of_its_scope(store, capsys):
    scope = lean_cache.scope()
    for key in (f"{scope}/obj.art", f"{scope}/x.jsonl", "lake/other-scope/obj.art"):
        store.put(key, b"payload")

    class Failing:
        def get(self, key):
            raise lean_cache.CacheError("boom")

    def status(port, path):
        try:
            return urllib.request.urlopen(f"http://127.0.0.1:{port}/{path}").status
        except urllib.error.HTTPError as error:
            return error.code

    with lean_cache.signing_proxy(store, scope) as port:
        assert urllib.request.urlopen(f"http://127.0.0.1:{port}/{scope}/obj.art?q=1").read() == b"payload"
        refused = (f"{scope}/x.jsonl", "lake/other-scope/obj.art", f"{scope}/none.art",
                   f"{scope}/../other-scope/obj.art", f"{scope}/%2e%2e/other-scope/obj.art")
        assert [status(port, path) for path in refused] == [404] * len(refused)
    with lean_cache.signing_proxy(Failing(), scope) as port:
        assert status(port, f"{scope}/obj.art") == 502
    assert "boom" in capsys.readouterr().err


def test_fetch_without_credentials_warns_loudly_makes_no_request_and_fails(project, monkeypatch, capsys):
    monkeypatch.delenv("R2_SECRET_ACCESS_KEY")

    def no_request(*args, **kwargs):
        raise AssertionError("a request was made")

    monkeypatch.setattr(http.client.HTTPSConnection, "__init__", no_request)
    assert lean_cache.try_fetch()
    err = capsys.readouterr().err
    assert "WARNING" in err and "R2_SECRET_ACCESS_KEY" in err and "the shared cache fetch failed" in err
    assert project.cache_gets == []


def test_a_store_error_or_a_failing_lake_cache_get_warns_and_fails(project, store, tmp_path, capsys, monkeypatch):
    uploaded(store, tmp_path)
    project.status["cache"] = 1
    assert lean_cache.try_fetch()
    assert "WARNING" in capsys.readouterr().err
    monkeypatch.setattr(store, "get", lambda key: (_ for _ in ()).throw(lean_cache.CacheError("GET k: HTTP 500")))
    assert lean_cache.try_fetch()
    assert "HTTP 500" in capsys.readouterr().err


def test_build_fetches_builds_with_a_mappings_file_and_uploads_even_after_a_failed_build(project, store, capsys):
    project.status["build"] = 2
    assert lean_cache.build(["Fake"], False) == 2
    args = next(a for a, _ in project.calls if a[0] == "build")
    assert args[1] == "-o" and args[3:] == ("Fake",)
    assert store.get(module_key("Fake.A")) is not None


def test_build_continues_when_the_fetch_fails_and_warns_when_the_upload_fails(project, store, capsys, monkeypatch):
    monkeypatch.setattr(store, "put", lambda key, data: (_ for _ in ()).throw(lean_cache.CacheError("PUT k: HTTP 403")))
    project.status["exe"] = 1
    assert lean_cache.build([], False) == 0
    err = capsys.readouterr().err
    assert err.count("WARNING: the Lean cache") == 4 and "HTTP 403" in err and "not shared" in err


def broken(store, monkeypatch, *methods):
    for method in methods:
        monkeypatch.setattr(store, method, lambda *args, method=method: (_ for _ in ()).throw(
            lean_cache.CacheError(f"{method} refused")))


def build_output(project, monkeypatch):
    """Everything `build` writes to stdout and stderr, interleaved, around a Lake that prints a few lines."""
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", out)
    project.mappings = project.mappings.replace(ORPHAN + "\n", "")
    project.on_build = lambda: print("lake line\nBuild completed successfully")
    assert lean_cache.build([], False) == 0
    return out.getvalue().splitlines()


@pytest.mark.parametrize("methods, shown", [(("get",), ["the shared cache fetch failed"]),
                                            (("put",), ["Lean cache upload failed"]),
                                            (("get", "put"), ["the shared cache fetch failed",
                                                              "Lean cache upload failed"])])
def test_failure_banners_are_repeated_after_lakes_output_and_claim_no_cache_use(project, store, monkeypatch, methods,
                                                                                 shown):
    broken(store, monkeypatch, *methods)
    lines = build_output(project, monkeypatch)
    tail = lines[lines.index("Build completed successfully") + 1:]
    assert all(any(text in line for line in tail) for text in shown)
    assert tail[-1] == "=" * 78
    if "get" in methods:
        assert not any("modules found" in line or "modules fetched" in line for line in lines)


def test_banners_come_last_in_the_real_output_order_of_a_subprocess(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "lake").write_text('#!/bin/sh\n[ "$1" = build ] || exit 0\n[ "$2" = -o ] && echo \'"2026-03-17"\' > "$3"\n'
                               'i=0\nwhile [ $i -lt 3000 ]; do echo "lake line $i"; i=$((i + 1)); done\n'
                               'echo "Build completed successfully"\n')
    (fake / "lake").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("R2_")} | {"PATH": f"{fake}:{os.environ['PATH']}"}
    done = subprocess.run([sys.executable, str(Path(lean_cache.__file__)), "build"], env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    lines = done.stdout.splitlines()
    first, last = lines.index("lake line 0"), lines.index("Build completed successfully")
    assert any("the shared cache fetch failed" in line for line in lines[:first])
    tail = "\n".join(lines[last + 1:])
    assert "the shared cache fetch failed" in tail and "Lean cache upload failed" in tail and lines[-1] == "=" * 78
    assert not any("modules fetched" in line for line in lines)


def test_a_failed_lake_build_ends_with_its_exit_status_not_a_clean_summary(project, store, capsys):
    project.status["build"] = 3
    assert lean_cache.build([], False) == 3
    assert capsys.readouterr().out.splitlines()[-1].startswith("lean cache: lake build failed (exit 3); ")


def test_a_successful_build_ends_with_what_the_cache_did(project, store, monkeypatch):
    lean_cache.build([], False)
    lines = build_output(project, monkeypatch)
    assert lines[-1] == "lean cache: 3 modules fetched, 0 objects uploaded"
    assert "WARNING" not in "\n".join(lines)


def test_a_failed_delete_of_the_build_directory_raises_and_a_missing_one_does_not(project, monkeypatch, tmp_path):
    real = os.unlink

    def refuse(path, *args, **kwargs):
        if str(path).endswith("A.trace"):
            raise PermissionError("busy")
        return real(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(os, "unlink", refuse)
        with pytest.raises(PermissionError):
            lean_cache.build([], True)
    assert not any(args[0] == "build" for args, _ in project.calls)
    monkeypatch.setattr(lean_cache, "BUILD", tmp_path / "no-such-build")
    assert lean_cache.build([], True) == 0


@pytest.mark.parametrize("body, why", [(b"not json\n", "unreadable mappings"), (b'"2099-01-01"\n', "another schema")])
def test_a_garbled_or_foreign_stored_module_object_is_replaced_with_one_aggregated_warning(project, store, tmp_path,
                                                                                            capsys, body, why):
    uploaded(store, tmp_path)
    keys = [module_key(m) for m in ("Fake.A", "Fake.B", "Main")]
    for key in keys:
        store.path(key).write_bytes(body)
    uploaded(store, tmp_path)
    [warning] = [line for line in capsys.readouterr().err.splitlines() if "stored module objects" in line]
    assert warning.startswith("WARNING: 3 stored module objects were unusable") and all(f"{k} ({why})" in warning for k in keys)
    assert read_object(store.get(keys[0]))[0] == '"2026-03-17"'


def test_the_replaced_object_warning_is_repeated_in_the_final_output(project, store, monkeypatch):
    uploaded_key = module_key("Fake.A")
    lean_cache.build([], False)
    store.path(uploaded_key).write_bytes(b"not json\n")
    lines = build_output(project, monkeypatch)
    assert "stored module objects were unusable" in lines[-1] and uploaded_key in lines[-1]


def test_a_build_that_changes_nothing_reuses_the_fetched_module_objects(project, store):
    assert lean_cache.build([], False) == 0
    store.calls.clear()
    puts = len(store.puts)
    assert lean_cache.build([], False) == 0
    gets = [key for kind, key in store.calls if kind == "get"]
    assert sorted(gets) == sorted(module_key(m) for m in (*TARGETS, "Fake.C"))      # the fetch's GETs only
    assert [kind for kind, _ in store.calls].count("list") == 1 and len(store.puts) == puts
    assert [key for kind, key in store.calls if kind in ("put", "head")] == [lean_cache.STAMP]


def test_a_module_object_written_since_the_fetch_is_read_again(project, store, tmp_path):
    key, seen = module_key("Fake.A"), {}
    lean_cache.build([], False)
    since = datetime.now(timezone.utc) - timedelta(days=1)            # the fetch happened before the object was written
    seen[key] = b'"2026-03-17"\n'
    store.calls.clear()
    lean_cache.upload(store, mapping_path(tmp_path), lean_cache.closure_digests(), seen, since)
    assert ("get", key) in store.calls


def test_a_gc_failure_has_its_own_warning(project, store, capsys, monkeypatch):
    real = store.list

    def listing(prefix):
        if prefix == "lake/":           # the gc's listing; the upload lists its own scope
            raise lean_cache.CacheError("LIST: HTTP 500")
        return real(prefix)

    monkeypatch.setattr(store, "list", listing)
    assert lean_cache.build([], False) == 0
    err = capsys.readouterr().err
    assert "WARNING: the Lean cache gc failed" in err and "not shared" not in err
    assert store.get(module_key("Main")) is not None


def test_a_source_edited_during_the_build_is_not_filed_under_its_new_digest(project, store):
    before = module_key("Fake.A")
    project.on_build = lambda: (lean_cache.FORMAL / "Fake" / "A.lean").write_text("def a := 9\n")
    assert lean_cache.build([], False) == 0
    assert store.get(before) is not None and store.get(module_key("Fake.A")) is None


def test_build_without_cache_uses_a_fresh_lake_cache_and_no_build_dir_and_no_store(project, monkeypatch):
    monkeypatch.setattr(lean_cache, "Store", lambda: pytest.fail("the store was used"))
    lean_cache.BUILD.mkdir(parents=True, exist_ok=True)
    assert lean_cache.build(["Fake"], True) == 0
    [(args, env)] = project.calls
    assert args == ("build", "Fake") and env["LAKE_CACHE_DIR"] and not lean_cache.BUILD.exists()


class FakeS3(http.server.BaseHTTPRequestHandler):
    """Path-style S3 over https that verifies the payload hash and the full SigV4 signature, lists in pages of two."""
    protocol_version = "HTTP/1.1"
    objects: dict = {}
    fail = False
    drop_after = False          # close the connection after answering, without saying so

    def respond(self, status, body=b"", headers=()):
        self.send_response(status)
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = self.close_connection or self.drop_after

    def signature_ok(self, path, query, body):
        authorization = self.headers["Authorization"]
        signed = authorization.split("SignedHeaders=")[1].split(",")[0].split(";")
        expected = lean_cache.authorization(
            self.command, urllib.parse.unquote(path), dict(urllib.parse.parse_qsl(query, keep_blank_values=True)),
            {name: self.headers[name] for name in signed}, hashlib.sha256(body).hexdigest(), "ACCESS", "SECRETVALUE",
            "auto")
        return authorization == expected and self.headers["x-amz-content-sha256"] == hashlib.sha256(body).hexdigest()

    def handle_request(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        path, _, query = self.path.partition("?")
        if not self.signature_ok(path, query, body):
            return self.respond(403, b"<Code>SignatureDoesNotMatch</Code>")
        if self.fail:
            return self.respond(500)
        if not path.startswith("/bucket/"):
            return self.respond(404, b"<Error><Code>NoSuchBucket</Code></Error>")
        key = urllib.parse.unquote(path[len("/bucket/"):])
        if self.command == "PUT":
            self.objects[key] = body
            return self.respond(200)
        if self.command == "DELETE":
            self.objects.pop(key, None)
            return self.respond(204)
        if query:
            params = dict(urllib.parse.parse_qsl(query))
            keys = sorted(k for k in self.objects if k.startswith(params["prefix"]))
            start = keys.index(params["continuation-token"]) if "continuation-token" in params else 0
            more = f"<NextContinuationToken>{keys[start + 2]}</NextContinuationToken>" if start + 2 < len(keys) else ""
            items = "".join(f"<Contents><Key>{k}</Key><LastModified>2026-01-02T03:04:05.000Z</LastModified>"
                            f"<Size>{len(self.objects[k])}</Size></Contents>" for k in keys[start:start + 2])
            xml = f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{items}{more}</ListBucketResult>'
            return self.respond(200, xml.encode())
        if key not in self.objects:
            return self.respond(404, b"<Error><Code>NoSuchKey</Code></Error>")
        modified = [("Last-Modified", "Fri, 02 Jan 2026 03:04:05 GMT")]
        if "Range" in self.headers:         # `Store.head`: the first byte only
            return self.respond(206, self.objects[key][:1], modified)
        self.respond(200, self.objects[key], modified)

    do_GET = do_PUT = do_DELETE = handle_request

    def log_message(self, *args):
        pass


@pytest.fixture
def s3(tmp_path, monkeypatch):
    """An https S3 endpoint with a throwaway certificate (trusted through SSL_CERT_FILE); yields a `Store` on it."""
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", cert, "-days", "2",
                    "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost"], check=True, capture_output=True)
    FakeS3.objects, FakeS3.fail, FakeS3.drop_after = {}, False, False
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeS3)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    for name, value in (("R2_ENDPOINT", f"https://localhost:{server.server_address[1]}"), ("R2_BUCKET", "bucket"),
                        ("R2_ACCESS_KEY_ID", "ACCESS"), ("R2_SECRET_ACCESS_KEY", "SECRETVALUE")):
        monkeypatch.setenv(name, value)
    yield lean_cache.Store()
    server.shutdown()


def test_the_store_client_round_trips_against_a_signature_checking_s3_server(s3):
    odd = "s/a b+c$d.art"                                       # a space, a plus and a dollar need encoding
    assert s3.get(odd) is None and s3.head(odd) is None
    s3.put(odd, b"odd")
    assert s3.get(odd) == b"odd"
    for key in ("p/1", "p/2", "p/3", "q/1", "p/4"):
        s3.put(key, key.encode())
    assert s3.head("p/1") == datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert [(k, size) for k, _, size in s3.list("p/")] == [(f"p/{i}", 3) for i in (1, 2, 3, 4)]
    s3.delete("p/1")
    s3.delete("p/1")                                            # an absent key is fine
    assert s3.get("p/1") is None
    assert s3.idle.qsize() == 1                                 # one connection served them all


def test_the_store_client_raises_on_any_other_failure_without_leaking_credentials(s3, monkeypatch):
    FakeS3.fail = True
    with pytest.raises(lean_cache.CacheError, match="GET p/2: HTTP 500") as error:
        s3.get("p/2")
    assert "SECRETVALUE" not in str(error.value)
    FakeS3.fail = False
    monkeypatch.setenv("R2_BUCKET", "missing")
    wrong = lean_cache.Store()                                  # a 404 NoSuchBucket is never "absent"
    for call in (lambda: wrong.get("k"), lambda: wrong.head("k"), lambda: wrong.put("k", b"x"),
                 lambda: wrong.delete("k"), lambda: list(wrong.list("k"))):
        with pytest.raises(lean_cache.CacheError, match="HTTP 404"):
            call()


def test_a_pooled_connection_the_server_closed_is_retried_and_a_refused_connection_is_not(s3, monkeypatch):
    FakeS3.drop_after = True
    s3.put("p/1", b"one")
    assert s3.get("p/1") == b"one" and s3.get("p/1") == b"one"          # each reuses a connection the server dropped
    monkeypatch.setenv("R2_ENDPOINT", "https://localhost:1")
    with pytest.raises(lean_cache.CacheError, match=r"GET p/1: ConnectionRefusedError") as error:
        lean_cache.Store().get("p/1")
    assert "SECRETVALUE" not in str(error.value)


def test_a_response_without_last_modified_is_a_cache_error():
    client = lean_cache.Store.__new__(lean_cache.Store)
    client.request = lambda *args, **kwargs: (206, {}, b"")
    with pytest.raises(lean_cache.CacheError, match="Last-Modified"):
        client.head("k")


def test_a_garbled_module_object_or_disagreeing_schemas_fail_the_fetch_loudly(project, store, tmp_path, capsys):
    uploaded(store, tmp_path)
    store.path(module_key("Fake.B")).write_bytes(b'"2026-03-17"\n{"not": "a mapping"}\n')
    assert lean_cache.try_fetch()
    assert "unreadable mappings" in capsys.readouterr().err
    store.path(module_key("Fake.B")).write_bytes(b'"2099-01-01"\n')
    assert lean_cache.try_fetch()
    assert "disagree" in capsys.readouterr().err


def test_build_returns_lakes_status_whatever_the_upload_hits(project, store, capsys):
    project.status["build"] = 3
    project.mappings = '"2026-03-17"\nnot json\n'
    assert lean_cache.build([], False) == 3
    assert "WARNING: the Lean cache upload failed" in capsys.readouterr().err
    project.status["env"] = 1
    project.mappings = '"2026-03-17"\n' + json.dumps([h("a1"), "a1.ltar"]) + "\n"
    assert lean_cache.build([], False) == 3
    assert "no cache directory" in capsys.readouterr().err


# the real Lake on a toy project: no Mathlib, three modules and an executable
TOY = {"lean-toolchain": "leanprover/lean4:v4.34.1\n",
       "lake-manifest.json": '{"version": "1.1.0", "packagesDir": ".lake/packages", "packages": [], "name": "Toy", '
                             '"lakeDir": ".lake"}\n',
       "lakefile.toml": 'name = "Toy"\ndefaultTargets = ["Toy", "toy"]\nenableArtifactCache = true\n\n'
                        '[[lean_lib]]\nname = "Toy"\n\n[[lean_exe]]\nname = "toy"\nroot = "Main"\n',
       "Toy.lean": "import Toy.A\nimport Toy.B\n", "Toy/A.lean": "def a : Nat := 1\n",
       "Toy/B.lean": "import Toy.A\ndef b : Nat := a + 1\n",
       "Main.lean": "import Toy.A\ndef main : IO Unit := IO.println a\n"}


@pytest.fixture
def toy(tmp_path, monkeypatch, store):
    """Copies A and B of the toy project with separate Lake caches: ``switch('A')`` points the tool at a copy."""
    for copy in "AB":
        for name, text in TOY.items():
            (tmp_path / copy / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / copy / name).write_text(text)
    monkeypatch.setattr(lean_cache, "fetch_mathlib", lambda: None)

    def switch(copy: str) -> None:
        monkeypatch.setattr(lean_cache, "FORMAL", tmp_path / copy)
        monkeypatch.setattr(lean_cache, "BUILD", tmp_path / copy / ".lake" / "build")
        monkeypatch.setenv("LAKE_CACHE_DIR", str(tmp_path / f"cache-{copy}"))

    return switch


def build_log() -> str:
    done = lean_cache.lake("build", "-v", capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout + done.stderr


def built(log: str) -> list[str]:
    return re.findall(r"Built (\S+)", log)


@requires_lean
def test_a_second_checkout_fetches_every_module_and_rebuilds_nothing(toy, store, capsys):
    toy("A")
    assert lean_cache.build([], False) == 0
    assert store.get(module_key("Toy.A")) is not None and store.get(module_key("Main")) is not None
    assert "match no module trace" not in capsys.readouterr().err        # every mapping was attributed to a module
    toy("B")
    assert lean_cache.try_fetch() is None
    assert built(build_log()) == []


@requires_lean
def test_a_build_without_the_cache_leaves_a_working_build_of_real_files(toy, store):
    toy("A")
    assert lean_cache.build([], True) == 0
    files = [path for path in lean_cache.BUILD.rglob("*") if path.is_file() or path.is_symlink()]
    assert files and not [path for path in files if path.is_symlink()]   # the temporary cache is gone: no dangling links
    assert built(build_log()) == [] and store.puts == []


@requires_lean
def test_a_corrupted_artifact_fails_the_fetch_and_the_next_build_rebuilds_that_module(toy, store, capsys):
    toy("A")
    assert lean_cache.build([], False) == 0
    [ltar] = [json.loads(line)[1] for line in store.get(module_key("Toy.B")).decode().splitlines()[1:]
              if json.loads(line)[1].endswith(".ltar")]
    artifact = f"{lean_cache.scope()}/{Path(ltar).stem}.art"
    store.put(artifact, store.get(artifact)[:-5])
    toy("B")
    capsys.readouterr()
    assert lean_cache.try_fetch()
    assert "WARNING" in capsys.readouterr().err
    assert built(build_log()) == ["Toy.B"]
