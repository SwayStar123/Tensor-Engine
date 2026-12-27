"""`tools/lean_cache.py` against a directory-backed fake store (never the real bucket); `lake` is replaced except in
the `lean` tests, which run the real one on a tiny throwaway Lake project."""
import ast
import base64
import errno
import hashlib
import http.client
import http.server
import io
import json
import os
import platform
import re
import shutil
import stat
import ssl
import subprocess
import sys
import tempfile
import threading
import types
import urllib.error
import urllib.parse
import urllib.request
from contextlib import redirect_stderr
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tests.fake_leantar import archive, fake_executable, install_leantar
from tests.lean_runner import requires_lean
from tools import lean_artifact, lean_cache, lean_identity


DAY = 86400
REAL_LAKE = lean_cache.lake
PLANTED = "7700000000000000"        # a valid-looking hash that this build never made


class FakeStore:
    """The store's interface over a directory, recording every put; `on(kind, key)` runs before each operation."""

    def __init__(self, root: Path):
        self.root, self.scratch, self.puts, self.deletes = root, root.parent / f"{root.name}-scratch", [], []
        self.calls = []         # (kind, key) of every get, head, list and put
        self.on, self.lock, self.strict = None, threading.Lock(), True
        self.scratch.mkdir(parents=True)

    def path(self, key: str) -> Path:
        return self.root / key

    def read(self, key):
        return self.path(key).read_bytes() if self.path(key).is_file() else None

    def etag(self, key):
        data = self.read(key)
        return None if data is None else f'"{hashlib.sha1(data).hexdigest()}"'

    def fire(self, kind, key):
        self.calls.append((kind, key))
        if self.on:
            self.on(kind, key)

    def get(self, key):
        self.fire("get", key)
        data = self.read(key)
        return None if data is None else lean_cache.Blob(data, self.etag(key))

    def modified(self, key):
        path = self.path(key)
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc) if path.is_file() else None

    def head(self, key):
        self.fire("head", key)
        modified = self.modified(key)
        return modified and modified.replace(microsecond=0)        # as `Store.head`'s Last-Modified header

    def write(self, key, data):
        if self.strict and "/modules/" in key:      # a visible module object implies its artifacts
            prefix = key.split("/modules/")[0]
            for line in lean_cache.read_object(data)[1].values():
                assert self.path(lean_cache.artifact_key(prefix, json.loads(line)[1])).is_file(), line
        self.puts.append(key)
        fd, tmp = tempfile.mkstemp(dir=self.scratch)
        os.write(fd, data)
        os.close(fd)
        self.path(key).parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, self.path(key))

    def put(self, key, data):
        self.fire("put", key)
        with self.lock:
            self.write(key, data)

    def put_if(self, key, data, etag):
        self.fire("put_if", key)
        with self.lock:
            if self.etag(key) != etag:
                return False
            self.write(key, data)
            return True

    def list(self, prefix):
        self.fire("list", prefix)
        for path in sorted(self.root.rglob("*")):
            key = path.relative_to(self.root).as_posix()
            if path.is_file() and key.startswith(prefix):
                yield key, self.modified(key), path.stat().st_size, self.etag(key)

    def delete(self, key):
        self.fire("delete", key)
        self.deletes.append(key)
        self.path(key).unlink()

    def age(self, key, days):
        stamp = datetime.now().timestamp() - days * DAY
        os.utime(self.path(key), (stamp, stamp))

    def age_all(self, days):
        for key, *_ in list(self.list("")):
            self.age(key, days)


@pytest.fixture
def store(tmp_path, monkeypatch):
    fake = FakeStore(tmp_path / "bucket")
    monkeypatch.setattr(lean_cache, "Store", lambda: fake)
    return fake


def h(text: str) -> str:
    return text.ljust(16, "0")


class FakeLake:
    """Records calls; `build -o` writes ``mappings``; `cache get` records the mapping file, flags and Lake config, and
    GETs each mapped artifact from the configured endpoint like Lake does (a miss fails it)."""

    def __init__(self, cache: Path, sysroot: Path):
        self.cache, self.sysroot, self.calls, self.mappings, self.status, self.cache_gets = cache, sysroot, [], None, {}, []
        self.on_build, self.requested = None, []

    def __call__(self, *args, env=None, **kwargs):
        self.calls.append((args, env))
        if args[0] == "env":
            shown = self.sysroot if "LEAN_SYSROOT" in args[3] else self.cache
            return subprocess.CompletedProcess(args, self.status.get("env", 0), stdout=f"{shown}\n")
        if args[0] == "build" and self.on_build:
            self.on_build()
        if args[0] == "build" and "-o" in args and self.mappings is not None:
            Path(args[args.index("-o") + 1]).write_text(self.mappings)
        if args[:2] == ("cache", "get"):
            config = Path(env["LAKE_CONFIG"])
            self.cache_gets.append((Path(args[2]).read_text(), args[3:], config.read_text(),
                                   config.parent.stat().st_mode & 0o777))
            return subprocess.CompletedProcess(args, self.status.get("cache", 0) or self.download(args, config))
        return subprocess.CompletedProcess(args, self.status.get(args[0], 0))

    def download(self, args, config: Path) -> int:
        """1 if any artifact of the mappings file is not served at `<endpoint>/<scope>/<hash>.art`."""
        endpoint = re.search(r'artifactEndpoint = "([^"]+)"', config.read_text())[1]
        scope = args[3].removeprefix("--scope=")
        missed = 0
        for line in Path(args[2]).read_text().splitlines()[1:]:
            url = f"{endpoint}/{lean_cache.artifact_key(scope, json.loads(line)[1])}"
            self.requested.append(url)
            try:
                urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url).read()
            except urllib.error.HTTPError:
                missed = 1
        return missed


def artifact(label: str, extension: str, stem: str) -> tuple[str, bytes]:
    """(a Lake artifact name, its bytes): named after the hash of the bytes, the archive of module file ``stem`` when
    ``extension`` is ltar."""
    body = archive(stem) if extension == "ltar" else label.encode() * 5
    return lean_artifact.lake_hash(body) + (f".{extension}" if extension else ""), body


LABELS = {"a1": ("ltar", "A"), "a2": ("o", ""), "b1": ("ltar", "B"), "e1": ("", "")}
BODIES = dict(artifact(label, *kind) for label, kind in LABELS.items())      # artifact name -> bytes
NAMES = {label: artifact(label, *kind)[0] for label, kind in LABELS.items()}
# (input hash, artifact name, trace path relative to the build directory) per owning module
TARGETS = {
    "Fake.A": [("a1", NAMES["a1"], "lib/lean/Fake/A.trace"), ("a2", NAMES["a2"], "ir/Fake/A.c.o.export.trace")],
    "Fake.B": [("b1", NAMES["b1"], "lib/lean/Fake/B.trace")],
    "Main": [("e1", NAMES["e1"], "bin/tool.trace")],
}
A1, A2, B1, E1 = (TARGETS[m][i][1] for m, i in (("Fake.A", 0), ("Fake.A", 1), ("Fake.B", 0), ("Main", 0)))
ORPHAN = json.dumps([h("9"), h("f") + ".ltar"])


def compiler(tmp_path: Path, monkeypatch, content: bytes, name: str = "fake") -> Path:
    """Make the compiler's files a single binary with ``content``, in the toolchain directory ``name`` elan installed."""
    binary = tmp_path / "elan" / "toolchains" / name / "bin" / "lean-binary"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(content)
    monkeypatch.setenv("ELAN_HOME", str(tmp_path / "elan"))
    monkeypatch.setattr(lean_identity, "compiler_files", lambda formal: [binary])
    return binary


def unpack_in_process(data: bytes, leantar: Path) -> dict[str, bytes]:
    """`lean_artifact.unpack` of the stand-in's format without its interpreter start; the tests without `project`
    run the real subprocess."""
    return {name: bytes.fromhex(body) for name, body in json.loads(data).items()}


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
        for digest, name, trace in entries:
            (build / trace).parent.mkdir(parents=True, exist_ok=True)
            (build / trace).write_text(json.dumps({"depHash": h(digest)}))
            if name.endswith(".ltar"):          # the files the archive packs, beside the trace that records them
                stem = Path(trace).name.removesuffix(".trace")
                files = {file: bytes.fromhex(body) for file, body in json.loads(BODIES[name]).items()}
                (build / trace).write_bytes(json.dumps({**json.loads(files[f"{stem}.trace"]), "depHash": h(digest)}).encode())
                (build / trace).with_name(f"{stem}.olean").write_bytes(files[f"{stem}.olean"])
            (cache / "artifacts").mkdir(parents=True, exist_ok=True)
            (cache / "artifacts" / name).write_bytes(BODIES[name])
    monkeypatch.setattr(lean_cache, "FORMAL", formal)
    monkeypatch.setattr(lean_cache, "BUILD", build)
    compiler(tmp_path, monkeypatch, b"lean")
    (build.parent / "compiler.json").write_text(      # the traces above were made by this compiler
        json.dumps({"toolchain": "fake", "compiler": lean_identity.compiler_digest(formal, {})}))
    for name in lean_cache.CREDENTIALS:
        monkeypatch.setenv(name, "x")
    fake = FakeLake(cache, tmp_path / "toolchain")
    install_leantar(fake.sysroot)
    monkeypatch.setattr(lean_artifact, "unpack", unpack_in_process)
    fake.mappings = "\n".join(['"2026-03-17"', *(json.dumps([h(d), a]) for e in TARGETS.values() for d, a, _ in e),
                               ORPHAN]) + "\n"
    monkeypatch.setattr(lean_cache, "lake", fake)
    return fake


def mapping_path(tmp_path: Path) -> Path:
    path = tmp_path / "mappings.jsonl"
    path.write_text(lean_cache.lake.mappings)
    return path


def art_key(label: str) -> str:
    """The store key of the fake build's artifact ``label`` (a TARGETS key above)."""
    return lean_cache.artifact_key(lean_cache.scope(), NAMES[label])


def module_key(module: str) -> str:
    return f"{lean_cache.scope()}/modules/{lean_cache.closure_digests()[module]}.jsonl"


def gc_after_publish(store, art, also=lambda: None) -> list:
    """Arms ``store`` so a GC deletes ``art`` (then runs ``also``) at the second head of it, verify's read after the
    upload's; returns the heads seen."""
    heads = []

    def gc_strikes(kind, key):
        if kind == "head" and key == art:
            heads.append(key)
            if len(heads) == 2:
                store.delete(art)
                also()
    store.on = gc_strikes
    return heads


def uploaded(store, tmp_path) -> list[str]:
    """Upload the fake build; the warnings."""
    return lean_cache.upload(store, lean_cache.scope(), mapping_path(tmp_path), lean_cache.closure_digests())[1]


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


def test_lake_runs_the_resolved_binary_in_the_credential_free_tool_environment(monkeypatch):
    seen = {}
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: seen.update(kwargs, args=args))
    monkeypatch.setattr(lean_identity, "tool_env", lambda keep=False: {"ONLY": str(keep)})
    monkeypatch.setattr(lean_identity, "lake_path", lambda: "/resolved/lake")
    lean_cache.lake("build", env={"LAKE_CACHE_DIR": "/c"})
    assert seen["env"] == {"ONLY": "False", "LAKE_CACHE_DIR": "/c"} and seen["args"] == ["/resolved/lake", "build"]


def test_connections_tunnel_through_https_proxy_only_when_it_is_set(monkeypatch):
    made = []

    class Stub:
        def __init__(self, *args, **kwargs):
            made.append({"to": args[:2]})

        def set_tunnel(self, host, port=None, headers=None):
            made[-1]["tunnel"] = (host, port, headers)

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
    assert made == [{"to": ("proxy.example", 3128), "tunnel": ("acct.r2.example", None, {})}]
    monkeypatch.setenv("HTTPS_PROXY", "http://user:p%40ss@proxy.example:3128")
    made.clear()
    lean_cache.Store().connect()
    login = base64.b64encode(b"user:p@ss").decode()
    assert made == [{"to": ("proxy.example", 3128), "tunnel": ("acct.r2.example", None,
                                                                 {"Proxy-Authorization": f"Basic {login}"})}]
    monkeypatch.setenv("HTTPS_PROXY", "https://proxy.example:3128")
    with pytest.raises(lean_cache.CacheError, match="http://"):
        lean_cache.Store().connect()
    monkeypatch.setenv("R2_ENDPOINT", "http://acct.r2.example")
    with pytest.raises(lean_cache.CacheError, match="https"):
        lean_cache.Store()


def test_scope_is_the_key_safe_toolchain_platform_and_compiler(project):
    scope = lean_cache.scope()
    assert scope.startswith("lake/leanprover-lean4-v4.34.1/")
    assert scope.split("/")[2] == f"{platform.system()}-{platform.machine()}".lower()
    assert re.fullmatch(r"[0-9a-f]{16}", scope.split("/")[3]) and len(scope.split("/")) == 4


def test_the_scope_follows_the_compiler_contents(project, tmp_path, monkeypatch):
    compiler(tmp_path, monkeypatch, b"compiler one")
    first = lean_cache.scope()
    compiler(tmp_path, monkeypatch, b"compiler two")
    assert lean_cache.scope() != first
    compiler(tmp_path, monkeypatch, b"compiler one")
    assert lean_cache.scope() == first


def test_a_compiler_that_cannot_be_identified_is_a_cache_error(project, monkeypatch):
    def failing(formal):
        raise subprocess.CalledProcessError(1, ["lake"])

    monkeypatch.setattr(lean_identity, "compiler_files", failing)
    with pytest.raises(lean_cache.CacheError, match="cannot identify the Lean compiler"):
        lean_cache.scope()
    with pytest.raises(SystemExit, match="cannot identify the Lean compiler"):
        lean_cache.guard_toolchain()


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


def test_an_import_cycle_is_a_cache_error_naming_a_module_in_it(project):
    (lean_cache.FORMAL / "Fake" / "A.lean").write_text("import Fake.B\n")
    with pytest.raises(lean_cache.CacheError, match=r"import cycle through Fake\.[AB]\b"):
        lean_cache.closure_digests()


def test_upload_groups_mappings_per_module_and_puts_artifacts_before_its_module_object(project, store, tmp_path):
    notes = uploaded(store, tmp_path)
    prefix = lean_cache.scope()
    for module, entries in TARGETS.items():
        key = module_key(module)
        lines = store.read(key).decode().splitlines()
        assert lines[0] == '"2026-03-17"'
        assert sorted(lines[1:]) == sorted(json.dumps([h(d), a]) for d, a, _ in entries)
        for _, artifact, _ in entries:
            art_key = f"{prefix}/{Path(artifact).stem}.art"
            assert store.read(art_key) == BODIES[artifact]
            assert store.puts.index(art_key) < store.puts.index(key)
    assert store.read(f"{prefix}/{h('f')}.art") is None
    assert len(notes) == 1 and "1 mappings match no module trace" in notes[0] and ORPHAN in notes[0]


def test_an_identical_fresh_module_is_left_a_changed_or_stale_one_is_put_again(project, store, tmp_path):
    uploaded(store, tmp_path)
    store.puts.clear()
    store.calls.clear()
    uploaded(store, tmp_path)
    assert store.puts == []
    heads = [key for kind, key in store.calls if kind == "head"]
    assert {kind for kind, _ in store.calls} == {"get", "head"}     # each key read by itself, never the scope's listing
    assert len(heads) == len(set(heads))
    assert sorted(key for kind, key in store.calls if kind == "get") == sorted(module_key(m) for m in TARGETS)
    key = module_key("Fake.B")
    store.age(key, 8)
    store.age(art_key('b1'), 8)
    uploaded(store, tmp_path)
    assert store.puts == [key]                                  # the old module object is refreshed, its artifact is not
    assert store.head(key) > datetime.now(timezone.utc) - timedelta(days=1)
    store.path(key).write_bytes(b"garbled")
    store.puts.clear()
    uploaded(store, tmp_path)
    assert store.puts == [key] and store.read(key).startswith(b'"2026-03-17"')


def test_a_partial_build_keeps_the_entries_of_a_full_one_and_a_lost_artifact_is_put_back(project, store, tmp_path):
    uploaded(store, tmp_path)
    full = store.read(module_key("Fake.A"))
    project.mappings = '"2026-03-17"\n' + json.dumps([h("a1"), A1]) + "\n"        # only A's .ltar was touched
    store.puts.clear()
    uploaded(store, tmp_path)
    assert store.read(module_key("Fake.A")) == full and store.puts == []
    art = art_key('a1')
    store.delete(art)
    uploaded(store, tmp_path)
    assert store.puts == [art]                                  # the identical fresh object itself is left


def test_an_old_module_object_is_refreshed_with_its_old_artifacts_kept_and_not_refreshed(project, store, tmp_path):
    uploaded(store, tmp_path)
    store.age(art_key('a2'), 8)         # present remotely, 8 days old, nothing local to re-put
    store.age(module_key("Fake.A"), 8)
    (project.cache / "artifacts" / A2).unlink()
    project.mappings = '"2026-03-17"\n' + json.dumps([h("a1"), A1]) + "\n"
    store.puts.clear()
    uploaded(store, tmp_path)
    assert len(store.read(module_key("Fake.A")).decode().splitlines()) == 3      # the old entry stays: its artifact is there
    assert store.puts == [module_key("Fake.A")]


def test_gc_deletes_module_objects_after_30_days_and_unreferenced_artifacts_after_the_in_flight_grace(store, capsys):
    for key, days in (("lake/old", 31), ("lake/new", 29), ("lake/x/older", 90), ("other/ancient", 99),
                      ("lake/a.art", 2), ("lake/b.art", 0.5)):
        store.put(key, b"12345")
        store.age(key, days)
    lean_cache.gc(store)
    assert sorted(k for k, *_ in store.list("")) == ["lake/b.art", "lake/new", "other/ancient"]
    assert "kept 2 objects (10 bytes), deleted 3 objects (15 bytes)" in capsys.readouterr().out


def put_module(store, scope, digest, names, days=0):
    """A module object in ``scope`` naming the artifacts ``names``, and those artifacts, all ``days`` old."""
    for name in names:
        store.put(lean_cache.artifact_key(scope, name), b"artifact")
        store.age(lean_cache.artifact_key(scope, name), days)
    key = f"{scope}/modules/{digest}.jsonl"
    store.put(key, ('"s"\n' + "".join(json.dumps([name.split(".")[0], name]) + "\n" for name in names)).encode())
    store.age(key, days)
    return key


def test_gc_keeps_an_old_artifact_a_live_module_object_names_and_drops_one_only_an_expired_one_named(store):
    scope = "lake/t/p/c"
    live, dead = put_module(store, scope, "1" * 16, [h("a1") + ".ltar"], 20), put_module(store, scope, "2" * 16, [h("b1")], 40)
    store.age(f"{scope}/{h('a1')}.art", 29)
    lean_cache.gc(store)
    assert sorted(k for k, *_ in store.list("")) == [f"{scope}/{h('a1')}.art", live]
    assert dead in store.deletes


def test_gc_race_an_uploader_publishing_between_the_age_check_and_the_delete_leaves_no_dangling_module_object(
        project, store, tmp_path):
    uploaded(store, tmp_path)
    store.delete(module_key("Fake.A"))
    store.delete(art_key('a2'))
    store.age_all(5)                                            # A's artifact is old and no module object names it
    project.mappings = '"2026-03-17"\n' + json.dumps([h("a1"), A1]) + "\n"
    artifacts = [art_key('a1')]
    store.deletes.clear()

    def uploader(kind, key):
        if kind == "delete" and key in artifacts:               # R2 ignores the conditional delete: the uploader got in
            store.on = None
            uploaded(store, tmp_path)
    store.on = uploader
    lean_cache.gc(store)
    assert lean_cache.read_object(store.read(module_key("Fake.A")))[1] == {}      # rewritten, not deleted
    for module in TARGETS:
        for line in (store.read(module_key(module)) or b'"s"\n').decode().splitlines()[1:]:
            assert store.read(lean_cache.artifact_key(lean_cache.scope(), json.loads(line)[1])) is not None
    assert module_key("Fake.A") not in store.deletes


def test_the_uploader_restores_an_artifact_a_gc_deleted_after_it_published(project, store, tmp_path):
    art = art_key('a1')
    uploaded(store, tmp_path)
    store.delete(module_key("Fake.A"))
    store.delete(art)
    store.puts.clear()
    lists = gc_after_publish(store, art)
    uploaded(store, tmp_path)
    assert len(lists) == 2 and store.puts.count(art) == 2       # put, deleted by the "gc", put back by the check
    assert store.read(art) == BODIES[A1] and store.read(module_key("Fake.A")) is not None


def test_verify_reports_no_drop_for_an_artifact_restored_between_its_listing_and_the_repair(project, store, tmp_path):
    uploaded(store, tmp_path)
    key, art = module_key("Fake.A"), art_key('a1')
    data, local = store.read(art), project.cache / "artifacts" / A1
    local.unlink()                                              # not restorable from the local cache
    store.path(art).unlink()
    store.strict = False

    def uploader(kind, name):
        if kind == "get" and name == key:                       # the repair's read
            store.on = None
            store.write(art, data)
    store.on = uploader
    published = lean_cache.Published(key, {art: None}, None, [], set(), {})
    notes = lean_cache.verify(store, [published], project.cache / "artifacts", lambda *_: None)[1]
    assert notes == [] and h("a1") in lean_cache.read_object(store.read(key))[1]


def test_a_module_object_loses_the_entry_whose_artifact_vanished_and_is_not_local(project, store, tmp_path):
    art = art_key('a1')
    project.mappings = '"2026-03-17"\n' + json.dumps([h("a1"), A1]) + "\n"
    gc_after_publish(store, art, (project.cache / "artifacts" / A1).unlink)
    notes = uploaded(store, tmp_path)
    assert lean_cache.read_object(store.read(module_key("Fake.A")))[1] == {}
    assert [f"{module_key('Fake.A')} dropped its entry for {art}" in note for note in notes] == [True]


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
    assert [k for k, *_ in real("")] == ["lake/old"]


def test_a_refreshed_entry_survives_the_gc_that_deletes_its_unused_neighbour(project, store, tmp_path):
    uploaded(store, tmp_path)
    store.put("lake/unused", b"x")
    store.age_all(40)
    uploaded(store, tmp_path)                                    # the used entries are re-put
    lean_cache.gc_if_due(store)                                  # the stamp is stale
    names = {k for k, *_ in store.list("")}
    assert "lake/unused" not in names and module_key("Main") in names and art_key('e1') in names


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
    assert store.read(lean_cache.STAMP)                            # not empty: `head` is a ranged GET


def test_concurrent_uploads_leave_every_module_object_pointing_at_existing_artifacts(project, store, tmp_path):
    path, digests, errors = mapping_path(tmp_path), lean_cache.closure_digests(), []

    def run():
        try:
            lean_cache.upload(store, lean_cache.scope(), path, digests)
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=run) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors
    for module in TARGETS:
        for line in store.read(module_key(module)).decode().splitlines()[1:]:
            assert store.read(lean_cache.artifact_key(lean_cache.scope(), json.loads(line)[1])) is not None


def upload_only(project, store, tmp_path, input_hash, artifact):
    """Upload a build that touched only one mapping."""
    project.mappings = '"2026-03-17"\n' + json.dumps([h(input_hash), artifact]) + "\n"
    uploaded(store, tmp_path)


def test_two_uploads_interleaved_between_reading_and_publishing_a_module_object_keep_both_entry_sets(
        project, store, tmp_path):
    key = module_key("Fake.A")

    def other_machine(kind, name):
        if kind == "put_if" and name == key:
            store.on = None
            upload_only(project, store, tmp_path, "a2", A2)
    store.on = other_machine
    upload_only(project, store, tmp_path, "a1", A1)
    assert set(lean_cache.read_object(store.read(key))[1]) == {h("a1"), h("a2")}
    assert store.puts.count(key) == 2                               # the other's put, then the retry over it


def test_a_module_object_other_writers_keep_changing_is_reported_and_the_others_are_published(project, store, tmp_path,
                                                                                            monkeypatch):
    key, tries, real = module_key("Fake.A"), [], store.put_if

    def put_if(name, data, etag):
        if name != key:
            return real(name, data, etag)
        tries.append(etag)
        return False

    monkeypatch.setattr(store, "put_if", put_if)
    [note] = uploaded(store, tmp_path)[-1:]
    assert "1 module objects could not be published: Fake.A (" in note and "changed it 8 times" in note
    assert len(tries) == lean_cache.TRIES == 8
    assert store.read(module_key("Fake.B")) is not None and store.read(key) is None


@pytest.mark.parametrize("failure", ["conflict", "unreadable artifact"])
def test_a_failing_module_does_not_stop_the_others_from_being_verified(project, store, tmp_path, monkeypatch, failure):
    art, real = art_key('b1'), store.put_if

    def put_if(name, data, etag):
        return False if name == module_key("Fake.A") else real(name, data, etag)

    def unreadable(directory, name, real=lean_cache.local_artifact):
        if name in (A1, A2):
            raise PermissionError(errno.EACCES, "unreadable")
        return real(directory, name)

    lists = gc_after_publish(store, art)
    monkeypatch.setattr(*(store, "put_if", put_if) if failure == "conflict" else (lean_cache, "local_artifact", unreadable))
    notes = uploaded(store, tmp_path)
    assert len(lists) == 2 and store.read(art) == BODIES[B1]
    assert [note for note in notes if "could not be published: Fake.A (" in note]
    assert store.read(module_key("Fake.B")) is not None


def test_fetch_combines_the_found_mappings_and_gets_them_for_the_scope(project, store, tmp_path, capsys, monkeypatch):
    uploaded(store, tmp_path)
    store.delete(module_key("Main"))
    monkeypatch.setattr(project, "calls", [])
    assert lean_cache.try_fetch(lean_cache.scope()) == []
    assert (("exe", "cache", "get"), None) in project.calls
    [(mappings, flags, config, _)] = project.cache_gets
    expected = {json.dumps([h(d), a]) for m in ("Fake.A", "Fake.B") for d, a, _ in TARGETS[m]}
    assert mappings.splitlines()[0] == '"2026-03-17"' and set(mappings.splitlines()[1:]) == expected
    assert flags == (f"--scope={lean_cache.scope()}", "--service=r2")
    assert 'name = "r2"' in config and 'kind = "s3"' in config and 'artifactEndpoint = "http://127.0.0.1:' in config
    assert "2 of 4 modules found, 2 missed" in capsys.readouterr().out
    assert sorted(url.split("/", 3)[3] for url in project.requested) == sorted(
        f"{lean_cache.scope()}/{a.split('.')[0]}.art" for m in ("Fake.A", "Fake.B") for _, a, _ in TARGETS[m])


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_the_lake_config_lives_in_a_private_directory(project, store, tmp_path):
    uploaded(store, tmp_path)
    assert lean_cache.try_fetch(lean_cache.scope()) == []
    assert project.cache_gets[0][3] == 0o700


def test_a_partial_fetch_counts_the_absent_module_objects_as_missed_and_asks_only_for_the_found_ones(
        project, store, tmp_path, capsys):
    uploaded(store, tmp_path)
    for module in ("Fake.A", "Main"):
        store.delete(module_key(module))
    assert lean_cache.try_fetch(lean_cache.scope()) == []
    assert "1 of 4 modules found, 3 missed" in capsys.readouterr().out
    assert [url.rsplit("/", 1)[1] for url in project.requested] == [art_key("b1").rsplit("/", 1)[1]]


def test_an_artifact_missing_at_fetch_time_fails_lake_cache_get_and_the_fetch_command_exits_1(
        project, store, tmp_path, capsys, monkeypatch):
    uploaded(store, tmp_path)
    store.delete(art_key('b1'))
    monkeypatch.setattr(sys, "argv", ["lean_cache.py", "fetch"])
    assert lean_cache.main() == 1
    err = capsys.readouterr().err
    assert "WARNING: the shared cache fetch failed: `lake cache get` exited 1" in err
    assert "modules it did not deliver are not cached locally" in err and "elaborated" not in err


def test_the_signing_proxy_serves_only_the_allowed_keys(store, capsys):
    scope = "lake/t/p/c"
    for key in (f"{scope}/obj.art", f"{scope}/other.art", f"{scope}/x.jsonl", "lake/other-scope/obj.art"):
        store.put(key, b"payload")
    store.calls.clear()

    class Failing:
        def get(self, key):
            raise lean_cache.CacheError("boom")

    def status(url):
        try:
            return urllib.request.urlopen(url).status
        except urllib.error.HTTPError as error:
            return error.code

    with lean_cache.signing_proxy(store, {f"{scope}/obj.art", f"{scope}/x.jsonl", f"{scope}/none.art"}) as url:
        assert urllib.request.urlopen(f"{url}/{scope}/obj.art?q=1").read() == b"payload"
        assert re.fullmatch(r"http://127\.0\.0\.1:\d+", url)
        store.calls.clear()
        refused = (f"{url}/extra/{scope}/obj.art", f"{url}/{scope}/other.art", f"{url}/lake/other-scope/obj.art",
                   f"{url}/{scope}/../other-scope/obj.art", f"{url}/{scope}/%2e%2e/other-scope/obj.art")
        assert [status(path) for path in refused] == [404] * len(refused)
        assert store.calls == []                                # nothing outside the allowlist reached the store
        assert status(f"{url}/{scope}/none.art") == 404
    with lean_cache.signing_proxy(Failing(), {f"{scope}/obj.art"}) as url:
        assert status(f"{url}/{scope}/obj.art") == 502
    assert "boom" in capsys.readouterr().err



def test_fetch_without_credentials_warns_loudly_makes_no_request_and_fails(project, monkeypatch, capsys):
    monkeypatch.delenv("R2_SECRET_ACCESS_KEY")

    def no_request(*args, **kwargs):
        raise AssertionError("a request was made")

    monkeypatch.setattr(http.client.HTTPSConnection, "__init__", no_request)
    assert lean_cache.try_fetch(lean_cache.scope())
    err = capsys.readouterr().err
    assert "WARNING" in err and "R2_SECRET_ACCESS_KEY" in err and "the shared cache fetch failed" in err
    assert project.cache_gets == []


def test_a_store_error_or_a_failing_lake_cache_get_warns_and_fails(project, store, tmp_path, capsys, monkeypatch):
    uploaded(store, tmp_path)
    project.status["cache"] = 1
    assert lean_cache.try_fetch(lean_cache.scope())
    assert "WARNING" in capsys.readouterr().err
    monkeypatch.setattr(store, "get", lambda key: (_ for _ in ()).throw(lean_cache.CacheError("GET k: HTTP 500")))
    assert lean_cache.try_fetch(lean_cache.scope())
    assert "HTTP 500" in capsys.readouterr().err


def test_build_fetches_builds_with_a_mappings_file_and_uploads_even_after_a_failed_build(project, store, capsys):
    project.status["build"] = 2
    assert lean_cache.build(["Fake"], False) == 2
    args, env = next((a, e) for a, e in project.calls if a[0] == "build")
    assert args[1] == "-o" and args[3:] == ("Fake",)
    assert env["LAKE_RESTORE_ARTIFACTS"] == "true"     # reused modules land where `lake env lean` imports them
    assert store.read(module_key("Fake.A")) is not None


def test_build_continues_when_the_fetch_fails_and_warns_when_the_upload_fails(project, store, capsys, monkeypatch):
    monkeypatch.setattr(store, "put", lambda key, data: (_ for _ in ()).throw(lean_cache.CacheError("PUT k: HTTP 403")))
    project.status["exe"] = 1
    assert lean_cache.build([], False) == 0
    err = capsys.readouterr().err
    assert err.count("WARNING: the shared cache fetch failed") == 2
    assert "3 module objects could not be published" in err and "HTTP 403" in err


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
                                            (("put",), ["module objects could not be published"]),
                                            (("get", "put"), ["the shared cache fetch failed",
                                                              "module objects could not be published"])])
def test_failure_banners_are_repeated_after_lakes_output_and_claim_no_cache_use(project, store, monkeypatch, methods,
                                                                                 shown):
    broken(store, monkeypatch, *methods)
    lines = build_output(project, monkeypatch)
    tail = lines[lines.index("Build completed successfully") + 1:]
    assert all(any(text in line for line in tail) for text in shown)
    assert tail[-1] == "=" * 78 or "get" not in methods
    if "get" in methods:
        assert not any("modules found" in line or "modules fetched" in line for line in lines)


FAKE_LAKE = """
import os, subprocess, sys
args = sys.argv[1:]
if "env" in args[:3]:
    here = os.path.abspath(sys.argv[0])
    os.environ.update(LEAN=here, LEAN_SYSROOT=os.path.dirname(os.path.dirname(here)), LAKE_CACHE_DIR=os.path.dirname(here))
    sys.exit(subprocess.run(args[args.index("env") + 1:]).returncode)
if args[0] != "build":
    sys.exit(0)
if args[1] == "-o":
    open(args[2], "w").write('"2026-03-17"\\n')
for i in range(3000):
    print("lake line", i)
print("Build completed successfully")
"""


def test_banners_come_last_in_the_real_output_order_of_a_subprocess(tmp_path):
    bin = tmp_path / "elan" / "toolchains" / "fake" / "bin"
    fake_executable(bin, "lake", FAKE_LAKE)
    formal = tmp_path / "formal"
    formal.mkdir()
    for name in ("lean-toolchain", "lakefile.toml", "lake-manifest.json", "Fake.lean"):
        (formal / name).write_text("x")
    env = {k: v for k, v in os.environ.items() if not k.startswith("R2_")}
    env["PATH"], env["ELAN_HOME"] = f"{bin}{os.pathsep}{os.environ['PATH']}", str(tmp_path / "elan")
    driver = (f"import sys; from pathlib import Path; from tools import lean_cache as c\n"
              f"c.FORMAL = Path({str(formal)!r}); c.BUILD = c.FORMAL / '.lake' / 'build'\n"
              f"sys.argv = ['lean_cache.py', 'build']; sys.exit(c.main())")
    done = subprocess.run([sys.executable, "-c", driver], env=env, text=True, cwd=lean_cache.ROOT,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    lines = done.stdout.splitlines()
    first, last = lines.index("lake line 0"), lines.index("Build completed successfully")
    assert any("the shared cache fetch failed" in line for line in lines[:first])
    tail = "\n".join(lines[last + 1:])
    assert "the shared cache fetch failed" in tail and "Lean cache upload failed" in tail and lines[-1] == "=" * 78
    assert "lean cache: lake build succeeded; the fetch failed, 0 objects uploaded" in lines[last + 1:]
    assert not any("modules fetched" in line for line in lines)


def test_a_failed_fetch_alone_claims_no_elaboration(project, store, capsys, monkeypatch):
    broken(store, monkeypatch, "get")
    assert lean_cache.try_fetch(lean_cache.scope())
    err = capsys.readouterr().err
    assert ("WARNING: the shared cache fetch failed: get refused; the modules it did not deliver are not cached "
            "locally.") in err
    assert "elaborated" not in err and "hours" not in err


def test_a_successful_build_after_a_failed_fetch_reports_the_build_and_what_was_uploaded(project, store, monkeypatch):
    broken(store, monkeypatch, "get")
    lines = build_output(project, monkeypatch)
    assert "lean cache: lake build succeeded; the fetch failed, 7 objects uploaded" in lines[lines.index(
        "Build completed successfully"):]
    assert not any("without the shared cache" in line or "elaborated" in line for line in lines)


def test_a_failed_build_after_a_failed_fetch_reports_its_exit_status(project, store, capsys, monkeypatch):
    broken(store, monkeypatch, "get")
    project.status["build"] = 2
    assert lean_cache.build([], False) == 2
    out = capsys.readouterr()
    assert out.out.splitlines()[-1] == "lean cache: lake build failed (exit 2); the fetch failed, 7 objects uploaded"
    assert "the shared cache fetch failed" in out.err and "elaborated" not in out.err


@pytest.mark.parametrize("no_cache", [False, True])
def test_a_compiler_that_cannot_be_identified_refuses_before_building(project, store, monkeypatch, no_cache):
    monkeypatch.setattr(lean_identity, "compiler_files", lambda formal: (_ for _ in ()).throw(ValueError("odd")))
    with pytest.raises(SystemExit, match="cannot identify the Lean compiler"):
        lean_cache.build([], no_cache)
    assert store.calls == [] and not any(args[0] == "build" for args, _ in project.calls)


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
                                                                                            body, why):
    uploaded(store, tmp_path)
    keys = [module_key(m) for m in ("Fake.A", "Fake.B", "Main")]
    for key in keys:
        store.path(key).write_bytes(body)
    [warning] = [note for note in uploaded(store, tmp_path) if "stored module objects" in note]
    assert warning.startswith("WARNING: 3 stored module objects were unusable") and all(f"{k} ({why})" in warning for k in keys)
    assert lean_cache.read_object(store.read(keys[0]))[0] == '"2026-03-17"'


@pytest.mark.parametrize("name", ["/etc/passwd", "C:\\x\\y", "../x", "a/b.ltar", h("a") + "/../x", "short.ltar", h("a") + ".",
                                  "0A38B10ACD8AD18A", h("a") + ".l tar", h("a") + ".ltar\n", ""])
def test_an_artifact_name_that_is_not_a_lake_hash_with_extensions_makes_the_object_unreadable(name):
    with pytest.raises(lean_cache.CacheError, match="unreadable mappings"):
        lean_cache.read_object(('"s"\n' + json.dumps([h("a"), name]) + "\n").encode())


@pytest.mark.parametrize("input_hash", ["i", "../x", "/etc/passwd", "A" * 16, "a" * 15, "a" * 17, "a" * 15 + "\n", ""])
def test_an_input_hash_that_is_not_sixteen_lowercase_hex_digits_makes_the_object_unreadable(input_hash):
    with pytest.raises(lean_cache.CacheError, match="unreadable mappings"):
        lean_cache.read_object(('"s"\n' + json.dumps([input_hash, h("a")]) + "\n").encode())


@pytest.mark.parametrize("schema", ["123", "null", '["x"]', '{"a": 1}', "not json", ""])
def test_a_schema_line_that_is_not_a_json_string_makes_the_object_unreadable(schema):
    with pytest.raises(lean_cache.CacheError, match="unreadable mappings"):
        lean_cache.read_object((schema + "\n" + json.dumps([h("a"), h("b")]) + "\n").encode())


@pytest.mark.parametrize("name", ["0a38b10acd8ad18a.ltar", "f6ef02d67d5e0c97.o", "e5627408ebad59af", "0a38b10acd8ad18a.tar.gz"])
def test_lakes_artifact_names_are_readable(name):
    line = json.dumps([h("a"), name])
    assert lean_cache.read_object(('"s"\n' + line + "\n").encode())[1] == {h("a"): line}


def test_a_stored_mapping_naming_a_path_is_ignored_by_the_fetch_and_replaced_by_an_upload_without_reading_the_file(
        project, store, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOPSECRET")
    uploaded(store, tmp_path)
    key = module_key("Fake.A")
    store.path(key).write_bytes(('"2026-03-17"\n' + json.dumps([h("a1"), str(secret)]) + "\n").encode())
    notes = []
    assert lean_cache.try_fetch(lean_cache.scope(), notes=notes) == []
    assert [key in note for note in notes] == [True]
    assert all("secret" not in mappings for mappings, *_ in project.cache_gets)
    assert [f"{key} (unreadable mappings)" in note for note in uploaded(store, tmp_path) if key in note] == [True]
    assert not [k for k, *_ in store.list("") if b"TOPSECRET" in store.read(k)]
    assert lean_cache.read_object(store.read(key))[1] == {h("a1"): json.dumps([h("a1"), A1]), h("a2"): json.dumps([h("a2"), A2])}


def test_an_artifact_that_is_a_symlink_to_a_file_outside_the_artifact_directory_is_not_uploaded(project, store, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOPSECRET")
    link = project.cache / "artifacts" / A1
    link.unlink()
    try:
        link.symlink_to(secret)
    except OSError:
        pytest.skip("symbolic links are unavailable")
    uploaded(store, tmp_path)
    assert store.read(art_key('a1')) is None
    assert not [k for k, *_ in store.list("") if b"TOPSECRET" in store.read(k)]
    assert json.dumps([h("a1"), A1]) not in store.read(module_key("Fake.A")).decode()


def test_the_replaced_object_warning_is_repeated_in_the_final_output(project, store, monkeypatch):
    uploaded_key = module_key("Fake.A")
    lean_cache.build([], False)
    store.path(uploaded_key).write_bytes(b"not json\n")
    lines = build_output(project, monkeypatch)
    assert "stored module objects were unusable" in lines[-1] and uploaded_key in lines[-1]


def test_a_build_that_changes_nothing_reuses_the_fetched_module_objects(project, store):
    assert lean_cache.build([], False) == 0
    store.age_all(2 / DAY)      # written seconds before the next fetch (a head's time is whole seconds)
    store.calls.clear()
    puts = len(store.puts)
    assert lean_cache.build([], False) == 0
    gets = [key for kind, key in store.calls if kind == "get" and "/modules/" in key]
    assert sorted(gets) == sorted(module_key(m) for m in (*TARGETS, "Fake.C"))      # the fetch's GETs only
    assert "list" not in [kind for kind, _ in store.calls] and len(store.puts) == puts
    assert ("head", lean_cache.STAMP) in store.calls and not [kind for kind, _ in store.calls if kind == "put"]


def test_a_module_object_written_since_the_fetch_is_read_again(project, store, tmp_path):
    key, seen = module_key("Fake.A"), {}
    lean_cache.build([], False)
    since = datetime.now(timezone.utc) - timedelta(days=1)            # the fetch happened before the object was written
    seen[key] = lean_cache.Blob(b'"2026-03-17"\n', '"stale"')
    store.calls.clear()
    lean_cache.upload(store, lean_cache.scope(), mapping_path(tmp_path), lean_cache.closure_digests(), seen, since)
    assert ("get", key) in store.calls


def test_a_module_object_written_in_the_fetchs_second_but_after_it_is_read_again(project, store, tmp_path):
    """Whole-second head times leave trust unchanged: an object another writer put 0.3 s after the fetch, in its
    second, is read again and merged, not taken for the fetched copy."""
    key = module_key("Fake.A")
    lean_cache.build([], False)
    fetched = lean_cache.Blob(store.read(key), store.etag(key))
    store.write(key, b'"2026-03-17"\n')          # the other writer's object, without our entries
    written = datetime.now(timezone.utc).replace(microsecond=800_000) - timedelta(days=1)
    os.utime(store.path(key), (written.timestamp(), written.timestamp()))
    lean_cache.upload(store, lean_cache.scope(), mapping_path(tmp_path), lean_cache.closure_digests(),
                      {key: fetched}, written - timedelta(seconds=0.3))
    assert entries_of(store, "Fake.A") == {h("a1"): A1, h("a2"): A2}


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
    assert store.read(module_key("Main")) is not None


def test_a_module_edited_during_the_build_is_shared_under_neither_digest_nor_are_its_importers(project, store, capsys):
    before = {module: module_key(module) for module in TARGETS}
    project.on_build = lambda: (lean_cache.FORMAL / "Fake" / "A.lean").write_text("def a := 9\n")
    assert lean_cache.build([], False) == 0
    assert all(store.read(key) is None for key in before.values()) and not [k for k in store.puts if "modules" in k]
    assert "WARNING: 3 modules changed during the build and are not shared: " in capsys.readouterr().err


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
    transient = 0               # answer this many requests with 500 first
    requests = 0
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

    @classmethod
    def etag(cls, key):
        return f'"{hashlib.md5(cls.objects[key]).hexdigest()}"' if key in cls.objects else None

    def handle_request(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        path, _, query = self.path.partition("?")
        if not self.signature_ok(path, query, body):
            return self.respond(403, b"<Code>SignatureDoesNotMatch</Code>")
        type(self).requests += 1
        if self.fail or type(self).transient > 0:
            type(self).transient = max(type(self).transient - 1, 0)
            return self.respond(500)
        if not path.startswith("/bucket/"):
            return self.respond(404, b"<Error><Code>NoSuchBucket</Code></Error>")
        key = urllib.parse.unquote(path[len("/bucket/"):])
        if self.command == "PUT":
            match, none_match = self.headers.get("If-Match"), self.headers.get("If-None-Match")
            if (match is not None and match != self.etag(key)) or (none_match == "*" and key in self.objects):
                return self.respond(412, b"<Error><Code>PreconditionFailed</Code></Error>")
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
                            f"<Size>{len(self.objects[k])}</Size><ETag>{self.etag(k)}</ETag></Contents>"
                            for k in keys[start:start + 2])
            xml = f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{items}{more}</ListBucketResult>'
            return self.respond(200, xml.encode())
        if key not in self.objects:
            return self.respond(404, b"<Error><Code>NoSuchKey</Code></Error>")
        modified = [("Last-Modified", "Fri, 02 Jan 2026 03:04:05 GMT"), ("ETag", self.etag(key))]
        if "Range" in self.headers:         # `Store.head`: the first byte only, none to give from an empty object
            if not self.objects[key]:
                return self.respond(416, b"<Error><Code>InvalidRange</Code></Error>")
            return self.respond(206, self.objects[key][:1], modified)
        self.respond(200, self.objects[key], modified)

    do_GET = do_PUT = do_DELETE = handle_request

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def s3_server(tmp_path_factory):
    """An https S3 server with a throwaway certificate: (certificate, port)."""
    if shutil.which("openssl") is None:
        pytest.skip("openssl is needed to make the throwaway certificate")
    folder = tmp_path_factory.mktemp("s3")
    cert, key = folder / "cert.pem", folder / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", cert, "-days", "2",
                    "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost"], check=True, capture_output=True)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeS3)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield cert, server.server_address[1]
    server.shutdown()


@pytest.fixture
def s3(s3_server, monkeypatch):
    """A `Store` on the emptied server, its certificate trusted through SSL_CERT_FILE."""
    cert, port = s3_server
    FakeS3.objects, FakeS3.fail, FakeS3.drop_after, FakeS3.transient, FakeS3.requests = {}, False, False, 0, 0
    monkeypatch.setattr(lean_cache, "BACKOFF", 0)
    for name in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    for name, value in (("R2_ENDPOINT", f"https://localhost:{port}"), ("R2_BUCKET", "bucket"),
                        ("R2_ACCESS_KEY_ID", "ACCESS"), ("R2_SECRET_ACCESS_KEY", "SECRETVALUE")):
        monkeypatch.setenv(name, value)
    return lean_cache.Store()


def test_the_store_client_round_trips_against_a_signature_checking_s3_server(s3):
    odd = "s/a b+c$d.art"                                       # a space, a plus and a dollar need encoding
    assert s3.get(odd) is None and s3.head(odd) is None
    s3.put(odd, b"odd")
    assert s3.get(odd).data == b"odd"
    for key in ("p/1", "p/2", "p/3", "q/1", "p/4"):
        s3.put(key, key.encode())
    assert s3.head("p/1") == datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert [(k, size, etag) for k, _, size, etag in s3.list("p/")] == [
        (f"p/{i}", 3, s3.get(f"p/{i}").etag) for i in (1, 2, 3, 4)]
    s3.delete("p/1")
    s3.delete("p/1")                                            # an absent key is fine
    assert s3.get("p/1") is None
    assert s3.idle.qsize() == 1                                 # one connection served them all


def test_conditional_puts_win_only_over_the_object_whose_etag_they_hold(s3):
    s3.put("m", b"one")
    blob = s3.get("m")
    assert blob.data == b"one" and blob.etag
    assert s3.put_if("m", b"two", blob.etag)
    assert not s3.put_if("m", b"three", blob.etag)                  # stale: another writer replaced it
    assert not s3.put_if("m", b"four", None)                        # exists
    assert s3.put_if("new", b"x", None) and not s3.put_if("new", b"y", None)
    assert not s3.put_if("absent", b"x", '"nope"')
    assert s3.get("m").data == b"two" and s3.get("new").data == b"x"


def test_the_store_client_raises_on_any_other_failure_without_leaking_credentials(s3, monkeypatch):
    FakeS3.fail = True
    with pytest.raises(lean_cache.CacheError, match="GET p/2: HTTP 500") as error:
        s3.get("p/2")
    assert "SECRETVALUE" not in str(error.value)
    FakeS3.fail = False
    monkeypatch.setenv("R2_BUCKET", "missing")
    wrong = lean_cache.Store()                                  # a 404 NoSuchBucket is never "absent"
    for call in (lambda: wrong.get("k"), lambda: wrong.head("k"), lambda: wrong.put("k", b"x"),
                 lambda: wrong.put_if("k", b"x", None), lambda: wrong.delete("k"), lambda: list(wrong.list("k"))):
        with pytest.raises(lean_cache.CacheError, match="HTTP 404"):
            call()


def test_a_pooled_connection_the_server_closed_is_retried_and_a_refused_connection_is_not(s3, monkeypatch):
    FakeS3.drop_after = True
    s3.put("p/1", b"one")
    assert s3.get("p/1").data == b"one" and s3.get("p/1").data == b"one"          # each reuses a connection the server dropped
    monkeypatch.setenv("R2_ENDPOINT", "https://localhost:1")
    with pytest.raises(lean_cache.CacheError, match=r"GET p/1: ConnectionRefusedError") as error:
        lean_cache.Store().get("p/1")
    assert "SECRETVALUE" not in str(error.value)


def test_transient_server_errors_are_retried_and_persistent_ones_raise_after_the_bound(s3):
    FakeS3.transient = lean_cache.RETRIES
    s3.put("t/1", b"one")
    assert FakeS3.objects["t/1"] == b"one" and FakeS3.requests == lean_cache.RETRIES + 1
    FakeS3.fail, FakeS3.requests = True, 0
    with pytest.raises(lean_cache.CacheError, match="PUT t/2: HTTP 500"):
        s3.put("t/2", b"two")
    assert FakeS3.requests == lean_cache.RETRIES + 1 and "t/2" not in FakeS3.objects


def test_an_empty_object_has_a_time_though_it_cannot_satisfy_the_range_head_asks_for(s3):
    s3.put("p/empty", b"")
    s3.put("p/empty2", b"x")
    assert s3.head("p/empty") == datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert s3.head("p/absent") is None


def test_a_response_without_last_modified_is_a_cache_error():
    client = lean_cache.Store.__new__(lean_cache.Store)
    client.request = lambda *args, **kwargs: (206, {}, b"")
    with pytest.raises(lean_cache.CacheError, match="Last-Modified"):
        client.head("k")


def test_a_garbled_or_foreign_module_object_is_a_counted_miss_with_one_warning_not_a_failed_fetch(
        project, store, tmp_path, capsys):
    uploaded(store, tmp_path)
    store.path(module_key("Fake.B")).write_bytes(b'"2026-03-17"\n{"not": "a mapping"}\n')
    notes = []
    assert lean_cache.try_fetch(lean_cache.scope(), notes=notes) == []
    assert "2 of 4 modules found, 2 missed" in capsys.readouterr().out
    assert [module_key("Fake.B") in note and "ignored" in note for note in notes] == [True]
    [(mappings, *_)] = project.cache_gets
    assert set(mappings.splitlines()[1:]) == {json.dumps([h(d), a]) for m in ("Fake.A", "Main") for d, a, _ in TARGETS[m]}


def test_modules_of_another_schema_than_the_majoritys_are_dropped_with_a_warning(project, store, tmp_path, capsys):
    uploaded(store, tmp_path)
    store.path(module_key("Fake.B")).write_bytes(b'"2099-01-01"\n')
    notes = []
    assert lean_cache.try_fetch(lean_cache.scope(), notes=notes) == []
    assert "2 of 4 modules found, 2 missed" in capsys.readouterr().out
    assert [module_key("Fake.B") in note for note in notes] == [True]
    assert project.cache_gets[0][0].splitlines()[0] == '"2026-03-17"'


def test_build_returns_lakes_status_whatever_the_upload_hits(project, store, capsys):
    project.status["build"] = 3
    project.mappings = '"2026-03-17"\nnot json\n'
    assert lean_cache.build([], False) == 3
    assert "WARNING: the Lean cache upload failed" in capsys.readouterr().err
    project.status["env"] = 1
    project.mappings = '"2026-03-17"\n' + json.dumps([h("a1"), A1]) + "\n"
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


def write_toy(root):
    for name, text in TOY.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


def select_toy(tmp_path, copy, monkeypatch):
    root = tmp_path / copy
    monkeypatch.setattr(lean_cache, "fetch_mathlib", lambda: None)
    monkeypatch.setattr(lean_cache, "FORMAL", root)
    monkeypatch.setattr(lean_cache, "BUILD", root / ".lake" / "build")
    monkeypatch.setenv("LAKE_CACHE_DIR", str(tmp_path / f"cache-{copy}"))


@pytest.fixture(scope="module")
def built_toy(tmp_path_factory):
    """One cold build of the toy project: the folder holding its `bucket`, the built copy `A` and its `cache-A`."""
    # These asserts surface a failed build as fixture errors in the dependent tests.
    root = tmp_path_factory.mktemp("built-toy")
    store = FakeStore(root / "bucket")
    write_toy(root / "A")
    stderr = io.StringIO()
    with pytest.MonkeyPatch.context() as patch:
        select_toy(root, "A", patch)
        patch.setattr(lean_cache, "Store", lambda: store)
        with redirect_stderr(stderr):
            assert lean_cache.build([], False) == 0, stderr.getvalue()
        assert store.read(module_key("Toy.A")) is not None and store.read(module_key("Main")) is not None
        assert "match no module trace" not in stderr.getvalue()        # every mapping was attributed to a module
    return root


@pytest.fixture
def toy(tmp_path, monkeypatch, store, built_toy):
    """Copies A and B of the toy project with separate Lake caches: ``switch('A')`` points the tool at a copy. Each
    starts with the built toy's digest memo, which is keyed by the toolchain files' stats, so none rehashes them."""
    for copy in "AB":
        write_toy(tmp_path / copy)
        (tmp_path / copy / ".lake").mkdir()
        shutil.copy(built_toy / "A" / ".lake" / "digests.json", tmp_path / copy / ".lake")

    def switch(copy: str) -> None:
        select_toy(tmp_path, copy, monkeypatch)

    return switch


@pytest.fixture
def toy_artifacts(built_toy, store):
    shutil.copytree(built_toy / "bucket", store.root, dirs_exist_ok=True)
    return store


def build_log(*targets: str) -> str:
    done = lean_cache.lake("build", "-v", *targets, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout + done.stderr


def built(log: str) -> list[str]:
    return re.findall(r"Built (\S+)", log)


@requires_lean
def test_a_second_checkout_fetches_every_module_and_rebuilds_nothing(toy, toy_artifacts):
    toy("B")
    assert lean_cache.try_fetch(lean_cache.scope()) == []
    assert built(build_log()) == []


@requires_lean
def test_a_build_without_the_cache_leaves_a_working_build_of_real_files(toy, store):
    toy("A")
    assert lean_cache.build([], True) == 0
    files = [path for path in lean_cache.BUILD.rglob("*") if path.is_file() or path.is_symlink()]
    assert files and not [path for path in files if path.is_symlink()]   # the temporary cache is gone: no dangling links
    assert built(build_log()) == [] and store.puts == []


@requires_lean
def test_a_corrupted_artifact_fails_the_fetch_and_the_next_build_rebuilds_that_module(toy, toy_artifacts, capsys):
    store = toy_artifacts
    toy("A")
    [ltar] = [json.loads(line)[1] for line in store.read(module_key("Toy.B")).decode().splitlines()[1:]
              if json.loads(line)[1].endswith(".ltar")]
    artifact = f"{lean_cache.scope()}/{Path(ltar).stem}.art"
    store.put(artifact, store.read(artifact)[:-5])
    toy("B")
    capsys.readouterr()
    assert lean_cache.try_fetch(lean_cache.scope())
    assert "WARNING" in capsys.readouterr().err
    assert built(build_log()) == ["Toy.B"]


@requires_lean
def test_a_real_archive_passes_the_content_check_and_one_with_its_olean_changed_behind_its_trace_does_not(
        toy, toy_artifacts, tmp_path):
    store = toy_artifacts
    toy("A")
    tool, prefix = lean_cache.leantar(), lean_cache.scope()
    archives = [json.loads(line)[1] for module in ("Toy.A", "Toy.B")
                for line in lean_cache.read_object(store.read(module_key(module)))[1].values()
                if json.loads(line)[1].endswith(".ltar")]
    assert len(archives) == 2
    bodies = [store.read(lean_cache.artifact_key(prefix, name)) for name in archives]
    assert [lean_artifact.defect(name, body, tool) for name, body in zip(archives, bodies)] == [None, None]
    files = lean_artifact.unpack(bodies[0], tool)
    roots = [tmp_path / "lib", tmp_path / "ir"]
    for root in roots:
        root.mkdir()
    for name, body in files.items():
        (roots[name.endswith(".c")] / name).write_bytes(body[:-1] + bytes([body[-1] ^ 1]) if name.endswith(".olean") else body)
    stem = next(name for name in files if name.endswith(".trace")).removesuffix(".trace")
    packed = tmp_path / "tampered.ltar"
    args = [str(tool), "-s", "-C", str(roots[0]), "-C", str(roots[1]), str(packed), f"{stem}.trace"]
    for name in sorted(files):
        if not name.endswith(".trace"):
            args += ["-i", str(int(name.endswith(".c"))), name]
    subprocess.run(args, check=True)
    body = packed.read_bytes()
    why = lean_artifact.defect(f"{lean_artifact.lake_hash(body)}.ltar", body, tool)
    assert why and "but its trace records" in why and ".olean" in why


def value_of_a(tmp_path: Path) -> str:
    """What `Toy.A`'s olean in the current checkout says `a` is."""
    probe = tmp_path / "probe.lean"
    probe.write_text("import Toy.A\n#eval a\n")
    done = lean_cache.lake("env", "lean", str(probe), capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout.strip()


@requires_lean
@pytest.mark.parametrize("guarded", [True, False])
def test_a_build_directory_hardlinked_from_a_tree_that_rebuilt_a_module_is_cleared_or_its_archive_refused(
        toy, toy_artifacts, built_toy, tmp_path, monkeypatch, capsys, guarded):
    """Y rewrites a trace in place that X shares: X's trace then carries the new input hash over X's older olean."""
    store = toy_artifacts                                   # X: the built toy, its build, record and Lake cache
    shutil.copytree(built_toy / "A" / ".lake", tmp_path / "A" / ".lake", dirs_exist_ok=True)
    shutil.copytree(built_toy / "cache-A", tmp_path / "cache-A")
    toy("A")
    assert value_of_a(tmp_path) == "1"
    shutil.copytree(tmp_path / "A" / ".lake" / "build", tmp_path / "B" / ".lake" / "build", copy_function=os.link)
    shutil.copy(tmp_path / "A" / ".lake" / "compiler.json", tmp_path / "B" / ".lake" / "compiler.json")
    for copy in "AB":
        (tmp_path / copy / "Toy" / "A.lean").write_text("def a : Nat := 2\n")
    toy("B")
    build_log("Toy")                                        # Y builds the new source: X's trace changes with it
    toy("A")
    store.puts.clear()
    capsys.readouterr()
    if not guarded:
        monkeypatch.setattr(lean_cache, "shared_paths", lambda: [])
    assert lean_cache.build(["Toy"], False) == 0
    err = capsys.readouterr().err
    prefix, ltars = lean_cache.scope(), []
    for module in ("Toy.A", "Toy.B"):
        if store.read(module_key(module)) is not None:
            ltars += [(json.loads(line)[1], module) for line in lean_cache.read_object(store.read(module_key(module)))[1].values()
                      if json.loads(line)[1].endswith(".ltar")]
    tool = lean_cache.leantar()
    for name, module in ltars:         # whatever was published is consistent
        assert lean_artifact.defect(name, store.read(lean_cache.artifact_key(prefix, name)), tool) is None
    if guarded:
        assert "linked from another path" in err and value_of_a(tmp_path) == "2"
        assert [module for _, module in ltars] == ["Toy.A", "Toy.B"]
    else:
        assert value_of_a(tmp_path) == "1"                  # the old olean sits behind the new trace
        assert "fail the content check and are not uploaded" in err and "records other outputs than the trace" in err
        assert [module for _, module in ltars] == ["Toy.B"]         # Toy.A's archive is the one refused


def plant(store, project, tmp_path, listed: bool):
    """A stored module object naming PLANTED, which exists in the local cache (as another project's) and, if
    ``listed``, in the store; the build here made only A's first output."""
    (project.cache / "artifacts" / f"{PLANTED}.ltar").write_text("OTHERPROJECT")
    art = lean_cache.artifact_key(lean_cache.scope(), f"{PLANTED}.ltar")
    if listed:
        store.put(art, b"listed")
    key = module_key("Fake.A")
    store.path(key).parent.mkdir(parents=True, exist_ok=True)
    store.path(key).write_bytes(('"2026-03-17"\n' + json.dumps([h("77"), f"{PLANTED}.ltar"]) + "\n").encode())
    project.mappings = '"2026-03-17"\n' + json.dumps([h("a1"), A1]) + "\n"
    return art, key


def test_a_planted_stored_entry_never_makes_an_upload_read_a_local_artifact_it_did_not_build(project, store, tmp_path):
    art, key = plant(store, project, tmp_path, listed=False)
    uploaded(store, tmp_path)
    assert store.read(art) is None
    assert not [k for k, *_ in store.list("") if b"OTHERPROJECT" in store.read(k)]
    assert lean_cache.read_object(store.read(key))[1] == {h("a1"): json.dumps([h("a1"), A1])}


def test_a_listed_planted_entry_stays_but_verify_never_restores_it_from_the_local_cache(project, store, tmp_path):
    art, key = plant(store, project, tmp_path, listed=True)
    gc_after_publish(store, art)
    notes = uploaded(store, tmp_path)
    assert store.read(art) is None
    assert set(lean_cache.read_object(store.read(key))[1]) == {h("a1")}      # the planted entry is dropped, ours stays
    assert [f"{key} dropped its entry for {art}" in note for note in notes if key in note] == [True]
    assert not [k for k, *_ in store.list("") if b"OTHERPROJECT" in store.read(k)]


def test_a_local_artifact_is_opened_without_following_links_and_must_be_a_regular_file(tmp_path, monkeypatch):
    (tmp_path / "f").write_bytes(b"data")
    flags, real = [], os.open
    monkeypatch.setattr(os, "open", lambda path, flag, *args, **kwargs: flags.append(flag) or real(path, flag, *args, **kwargs))
    assert lean_cache.local_artifact(tmp_path, "f") == b"data"
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    assert flags[0] & nofollow == nofollow
    reader, writer = os.pipe()
    monkeypatch.setattr(os, "open", lambda *args, **kwargs: reader)
    assert lean_cache.local_artifact(tmp_path, "f") is None         # whatever the name resolved to is not a regular file
    os.close(writer)
    for code, expected in ((errno.ELOOP, None), (errno.ENOENT, None)):
        monkeypatch.setattr(os, "open", lambda *args, code=code, **kwargs: (_ for _ in ()).throw(OSError(code, "x")))
        assert lean_cache.local_artifact(tmp_path, "f") is expected
    monkeypatch.setattr(os, "open", lambda *args, **kwargs: (_ for _ in ()).throw(PermissionError(errno.EACCES, "x")))
    with pytest.raises(PermissionError):
        lean_cache.local_artifact(tmp_path, "f")


@pytest.mark.parametrize("module", ["tools/lean_cache.py", "tools/lean_identity.py", "tools/lean_artifact.py"])
def test_all_text_io_names_its_encoding(module):
    source = (Path(__file__).resolve().parents[1] / module).read_text(encoding="utf-8")
    bare = [node.lineno for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute) and node.func.attr in ("read_text", "write_text")
            and not any(keyword.arg == "encoding" for keyword in node.keywords)]
    assert bare == []


def test_a_non_ascii_schema_line_survives_the_fetch(project, store, tmp_path):
    uploaded(store, tmp_path)
    for module in TARGETS:
        key = module_key(module)
        store.path(key).write_bytes(store.read(key).replace(b'"2026-03-17"', '"2026-03-17-\u65e5\u672c"'.encode()))
    assert lean_cache.try_fetch(lean_cache.scope()) == []
    assert project.cache_gets[0][0].splitlines()[0] == '"2026-03-17-\u65e5\u672c"'


def test_no_mappings_file_after_a_successful_build_is_a_warning_in_the_final_notes(project, store, capsys):
    project.mappings = None
    assert lean_cache.build([], False) == 0
    err = capsys.readouterr().err
    assert err.count("Lake wrote no mappings file after a successful build") == 1 and store.puts == []
    project.status["build"] = 3
    assert lean_cache.build([], False) == 3
    assert "no mappings file" not in capsys.readouterr().err


def test_a_notes_are_printed_once_by_build(project, store, capsys):
    assert lean_cache.build([], False) == 0
    first = capsys.readouterr().err
    assert first.count("match no module trace") == 1
    for module in ("Fake.A", "Main"):
        store.path(module_key(module)).write_bytes(b"not json\n")
    assert lean_cache.build([], False) == 0
    err = capsys.readouterr().err
    assert err.count("stored module objects were unusable") == 1 and err.count("match no module trace") == 1


def test_lake_cache_get_gets_no_proxy_for_the_loopback_and_no_credentials(project, store, tmp_path, monkeypatch):
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    uploaded(store, tmp_path)
    runs = []
    monkeypatch.setattr(lean_cache, "lake", REAL_LAKE)
    monkeypatch.setattr(lean_identity, "lake_path", lambda: "lake")
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: runs.append((args, kwargs["env"])) or
                        subprocess.CompletedProcess(args, 0))
    monkeypatch.setenv("HTTPS_PROXY", "http://user:secret@proxy.example:3128")
    assert lean_cache.try_fetch(lean_cache.scope()) == []
    [env] = [env for args, env in runs if args[1:3] == ["cache", "get"]]
    assert "127.0.0.1" in env["NO_PROXY"].split(",") and "127.0.0.1" in env["no_proxy"].split(",")
    assert not [name for name in env if name.startswith("R2_")] and "LAKE_CONFIG" in env
    assert env["HTTPS_PROXY"] == "http://proxy.example:3128"


def rewrite_in_place(store, key, data):
    """Replace the object's bytes and keep its modification time."""
    stamp = store.path(key).stat().st_mtime_ns
    store.path(key).write_bytes(data)
    os.utime(store.path(key), ns=(stamp, stamp))


def test_gc_counts_a_module_object_that_vanished_during_its_repair_as_deleted_not_kept(store, capsys):
    scope, x, y = "lake/t/p/c", h("aa"), h("bb")
    key = put_module(store, scope, "1" * 16, [y], 20)
    store.put(f"{scope}/{x}.art", b"artifact")
    store.age(f"{scope}/{x}.art", 5)
    before, reads = store.read(key), []

    def uploader(kind, name):
        if kind == "delete" and name == f"{scope}/{x}.art":     # a module object naming it appears
            store.on = vanisher
            rewrite_in_place(store, key, before.replace(y.encode(), x.encode()))

    def vanisher(kind, name):
        if kind == "get" and name == key:
            reads.append(name)
            if len(reads) == 2:                                 # the repair's read: another gc deleted it
                store.path(key).unlink()
    store.on = uploader
    lean_cache.gc(store)
    remaining = list(store.list(""))
    assert f"kept {len(remaining)} objects ({sum(size for _, _, size, _ in remaining)} bytes)" in capsys.readouterr().out


def test_gc_notices_a_module_object_rewritten_with_the_same_time_and_size_by_its_etag(store, capsys):
    scope, x, y = "lake/t/p/c", h("aa"), h("bb")
    key = put_module(store, scope, "1" * 16, [y], 20)
    store.put(f"{scope}/{x}.art", b"artifact")
    store.age(f"{scope}/{x}.art", 5)                            # old and named by nothing yet
    before = store.read(key)

    def uploader(kind, name):
        if kind == "delete" and name == f"{scope}/{x}.art":     # a module object naming it appears, same size and time
            store.on = None
            rewrite_in_place(store, key, before.replace(y.encode(), x.encode()))
    store.on = uploader
    lean_cache.gc(store)
    assert lean_cache.read_object(store.read(key))[1] == {}
    kept = sum(size for _, _, size, _ in store.list(""))
    assert f"({kept} bytes)" in capsys.readouterr().out.split("deleted")[0]


def lose_module_a(project, store, tmp_path):
    """Module A's object is gone, its artifact a1 is old and unnamed, and the build made only a1."""
    uploaded(store, tmp_path)
    store.delete(module_key("Fake.A"))
    store.delete(art_key('a2'))
    store.age_all(5)
    project.mappings = '"2026-03-17"\n' + json.dumps([h("a1"), A1]) + "\n"
    store.deletes.clear()


def test_gc_race_a_module_object_published_between_its_listing_and_its_reference_reads(project, store, tmp_path):
    lose_module_a(project, store, tmp_path)

    def uploader(kind, name):
        if kind == "get" and "/modules/" in name:
            store.on = None
            uploaded(store, tmp_path)
    store.on = uploader
    lean_cache.gc(store)
    assert lean_cache.read_object(store.read(module_key("Fake.A")))[1] == {}
    assert store.read(art_key('a1')) is None


def test_gc_race_a_module_object_published_after_the_relisting_is_repaired_by_the_uploaders_check(
        project, store, tmp_path):
    lose_module_a(project, store, tmp_path)
    store.strict = False                                        # the module object is briefly visible without it
    art = art_key('a1')

    def gc_runs(kind, name):
        if kind == "put_if" and name == module_key("Fake.A"):
            store.on = None
            lean_cache.gc(store)
            assert store.read(art) is None
    store.on = gc_runs
    uploaded(store, tmp_path)
    assert store.read(art) == BODIES[A1] and store.read(module_key("Fake.A")) is not None


@pytest.mark.parametrize("name, value", [("R2_ENDPOINT", "https://h:abc"), ("R2_ENDPOINT", "https://:9"),
                                         ("R2_ENDPOINT", "https://[x"), ("HTTPS_PROXY", "http://h:abc"),
                                         ("HTTPS_PROXY", "http://:9"), ("https_proxy", "http://[x")])
def test_a_malformed_endpoint_or_proxy_url_is_a_cache_error_and_build_still_builds(project, monkeypatch, capsys, name,
                                                                                     value):
    for proxy in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(proxy, raising=False)
    monkeypatch.setenv("R2_ENDPOINT", "https://acct.r2.example")
    monkeypatch.setenv(name, value)
    with pytest.raises(lean_cache.CacheError, match="unreadable R2_ENDPOINT or HTTPS_PROXY"):
        lean_cache.Store()
    assert lean_cache.build([], False) == 0
    assert "the shared cache fetch failed" in capsys.readouterr().err


def test_mathlibs_downloader_keeps_the_proxy_login_but_nothing_else_does(project, store, tmp_path, monkeypatch):
    uploaded(store, tmp_path)
    runs = []
    monkeypatch.setattr(lean_cache, "lake", REAL_LAKE)
    monkeypatch.setattr(lean_identity, "lake_path", lambda: "lake")
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: runs.append((args[1:3], kwargs["env"])) or
                        subprocess.CompletedProcess(args, 0))
    monkeypatch.setenv("HTTPS_PROXY", "http://user:secret@proxy.example:3128")
    assert lean_cache.try_fetch(lean_cache.scope()) == []
    lean_cache.lake("build")
    logins = {args[0]: env["HTTPS_PROXY"] for args, env in runs}
    assert logins == {"exe": "http://user:secret@proxy.example:3128", "cache": "http://proxy.example:3128",
                      "build": "http://proxy.example:3128"}
    assert not [name for _, env in runs for name in env if name.startswith("R2_")]


def test_an_unreadable_trace_is_skipped_with_one_note_and_the_rest_is_uploaded(project, store, tmp_path):
    (lean_cache.BUILD / "lib" / "lean" / "Fake" / "B.trace").write_bytes(b"\xff not json")
    (lean_cache.BUILD / "bin" / "tool.trace").write_text('{"nothing": 1}')
    notes = uploaded(store, tmp_path)
    assert [note for note in notes if "2 target traces are unreadable and skipped: " in note
            and "B.trace" in note and "tool.trace" in note]
    assert store.read(module_key("Fake.A")) is not None and store.read(module_key("Fake.B")) is None


def test_an_entry_another_writer_added_after_our_listing_survives_the_first_publish_attempt(project, store, tmp_path):
    upload_only(project, store, tmp_path, "a1", A1)
    key = module_key("Fake.A")

    def other_machine(kind, name):
        if kind == "get" and name == key:       # after our listing, before our read: they publish a2 and its artifact
            store.on = None
            upload_only(project, store, tmp_path, "a2", A2)
    store.on = other_machine
    upload_only(project, store, tmp_path, "a1", A1)
    assert set(lean_cache.read_object(store.read(key))[1]) == {h("a1"), h("a2")}


def test_the_verify_repair_drops_only_the_lost_entry_and_keeps_a_concurrent_addition(project, store, tmp_path):
    art, key, lists = art_key('a1'), module_key("Fake.A"), []
    project.mappings = '"2026-03-17"\n' + json.dumps([h("a1"), A1]) + "\n"

    def gc_then_other_machine(kind, name):
        if kind == "head" and name == art:          # verify's read of it, after the upload's
            lists.append(name)
            if len(lists) == 2:                 # the check after publishing: a gc took a1, which is not local any more
                store.delete(art)
                (project.cache / "artifacts" / A1).unlink()
        elif kind == "get" and name == key and len(lists) == 2:
            store.on = None                     # before the repair reads it, another writer adds a2
            upload_only(project, store, tmp_path, "a2", A2)
    store.on = gc_then_other_machine
    uploaded(store, tmp_path)
    assert set(lean_cache.read_object(store.read(key))[1]) == {h("a2")}


def test_a_retry_after_a_lost_race_heads_no_artifact_it_already_has(project, store, tmp_path, monkeypatch):
    key, real, failed = module_key("Fake.A"), store.put_if, []

    def put_if(name, data, etag):
        if name == key and not failed:          # lose the first race once
            failed.append(name)
            return False
        return real(name, data, etag)

    monkeypatch.setattr(store, "put_if", put_if)
    uploaded(store, tmp_path)
    race_free = FakeStore(tmp_path / "race-free")
    uploaded(race_free, tmp_path)

    def heads(fake):
        return sorted(name.rsplit("/", 1)[1] for kind, name in fake.calls if kind == "head" and name.endswith(".art"))
    assert failed and heads(race_free) and heads(store) == heads(race_free)      # read before and after the publish


def record(project) -> dict:
    return json.loads((lean_cache.FORMAL / ".lake" / "compiler.json").read_text(encoding="utf-8"))


def test_a_successful_build_records_the_toolchain_and_compiler_it_ran_with(project, store):
    assert lean_cache.build([], False) == 0
    assert record(project)["toolchain"] == "fake"
    assert lean_cache.scope().split("/")[3] == record(project)["compiler"][:16]


def test_a_toolchain_changed_in_place_is_refused_before_building_naming_every_path_to_delete(
        project, store, tmp_path, monkeypatch):
    assert lean_cache.build([], False) == 0
    project.calls.clear()
    store.calls.clear()
    compiler(tmp_path, monkeypatch, b"the same toolchain name, other binaries")
    with pytest.raises(SystemExit, match="immutable") as refused:
        lean_cache.build([], False)
    assert all(str(path) in str(refused.value) for path in (lean_cache.BUILD, project.cache, "compiler.json"))
    assert [args[0] for args, _ in project.calls] == ["env"] and store.calls == []


def test_a_toolchain_switch_clears_only_the_build_and_leaves_the_shared_lake_cache(project, store, tmp_path,
                                                                                    monkeypatch, capsys):
    assert lean_cache.build([], False) == 0
    for name in ("artifacts", "outputs", "other"):
        (project.cache / name).mkdir(exist_ok=True)
    before = sorted(path for path in project.cache.rglob("*"))
    compiler(tmp_path, monkeypatch, b"lean", "nightly")         # same bytes: the directory name decides
    seen = []
    project.on_build = lambda: seen.append(lean_cache.BUILD.exists())
    capsys.readouterr()
    assert lean_cache.build([], False) == 0
    assert seen == [False] and sorted(path for path in project.cache.rglob("*")) == before
    assert "toolchain changed" in capsys.readouterr().err
    assert record(project)["toolchain"] == "nightly"


def test_a_build_directory_without_a_record_has_unknown_provenance_and_is_cleared(project, store, capsys):
    (lean_cache.BUILD.parent / "compiler.json").unlink()
    seen = []
    project.on_build = lambda: seen.append(lean_cache.BUILD.exists())
    assert lean_cache.build([], False) == 0
    assert seen == [False] and "no compiler record" in capsys.readouterr().err
    assert record(project)["toolchain"] == "fake"


def test_the_record_exists_before_the_build_so_a_failed_build_keeps_it(project, store):
    project.status["build"] = 1
    (lean_cache.BUILD.parent / "compiler.json").unlink()
    seen = []
    project.on_build = lambda: seen.append((lean_cache.BUILD.parent / "compiler.json").exists())
    assert lean_cache.build([], False) == 1
    assert seen == [True] and record(project)["toolchain"] == "fake"


@pytest.mark.parametrize("text", ["{", "[]", '{"toolchain": 1, "compiler": "x"}', '{"toolchain": "fake"}'])
def test_an_unreadable_or_malformed_record_is_refused_and_names_the_file(project, store, text):
    path = lean_cache.FORMAL / ".lake" / "compiler.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    with pytest.raises(SystemExit, match="compiler.json is unreadable or malformed"):
        lean_cache.build([], False)
    assert project.calls == [] and path.read_text() == text


def test_a_compiler_changed_during_the_build_exits_4_uploads_nothing_and_the_next_build_refuses(
        project, store, tmp_path, monkeypatch, capsys):
    project.on_build = lambda: compiler(tmp_path, monkeypatch, b"replaced mid-build")
    assert lean_cache.build([], False) == 4
    assert store.puts == []
    assert "changed during the build" in capsys.readouterr().err
    project.on_build = None
    with pytest.raises(SystemExit, match="immutable"):
        lean_cache.build([], False)


def test_a_no_cache_build_keeps_the_record_it_guarded_and_the_next_build_keeps_the_fresh_tree(project, store):
    assert lean_cache.build([], False) == 0
    assert lean_cache.build([], True) == 0
    assert record(project)["toolchain"] == "fake"
    lean_cache.BUILD.mkdir(parents=True, exist_ok=True)
    seen = []
    project.on_build = lambda: seen.append(lean_cache.BUILD.exists())
    assert lean_cache.build([], False) == 0
    assert seen == [True]


def test_a_compiler_swapped_during_a_no_cache_build_exits_4(project, store, tmp_path, monkeypatch, capsys):
    project.on_build = lambda: compiler(tmp_path, monkeypatch, b"replaced mid-build")
    assert lean_cache.build([], True) == 4
    assert "changed during the build" in capsys.readouterr().err


def test_a_no_cache_build_refuses_a_toolchain_changed_in_place(project, store, tmp_path, monkeypatch):
    assert lean_cache.build([], False) == 0
    project.calls.clear()
    compiler(tmp_path, monkeypatch, b"the same toolchain name, other binaries")
    with pytest.raises(SystemExit, match="immutable"):
        lean_cache.build([], True)
    assert not any(args[0] == "build" for args, _ in project.calls)


def test_a_compiler_that_cannot_be_re_identified_after_the_build_exits_4_with_its_own_message(
        project, store, monkeypatch, capsys):
    def vanish():
        monkeypatch.setattr(lean_identity, "compiler_files", lambda formal: (_ for _ in ()).throw(ValueError("gone")))
    project.on_build = vanish
    assert lean_cache.build([], False) == 4
    err = capsys.readouterr().err
    assert "could not re-identify the Lean compiler after the build" in err and "changed during" not in err
    assert store.puts == []


def test_an_unidentifiable_compiler_refusal_names_the_cause_and_a_missing_lake_is_a_refusal(project, monkeypatch):
    def failing(formal):
        raise subprocess.CalledProcessError(1, ["lake"], stderr="warning\nerror: no toolchain installed\n")

    monkeypatch.setattr(lean_identity, "compiler_files", failing)
    with pytest.raises(SystemExit, match="no toolchain installed"):
        lean_cache.guard_toolchain()

    def missing(formal):
        raise FileNotFoundError("`lake` is not on PATH")

    monkeypatch.setattr(lean_identity, "compiler_files", missing)
    with pytest.raises(SystemExit, match="`lake` is not on PATH"):
        lean_cache.guard_toolchain()


def test_a_gc_repair_that_lost_a_put_race_rechecks_and_keeps_an_entry_restored_meanwhile(project, store, tmp_path):
    uploaded(store, tmp_path)
    key, art = module_key("Fake.A"), art_key('a1')
    data = store.read(art)
    store.path(art).unlink()
    store.strict = False
    extra = (json.dumps([h("c9"), h("c9") + ".ltar"]) + "\n").encode()

    def racing(kind, name):
        if kind == "put_if" and name == key:                    # lose this put to another writer, who restores a1
            store.on = None
            store.write(key, store.read(key) + extra)
            store.write(art, data)
    store.on = racing
    assert lean_cache.drop_missing(store, key, {art})[1] == set()
    assert h("a1") in lean_cache.read_object(store.read(key))[1]


def test_a_gc_repair_with_nothing_lost_puts_nothing(project, store, tmp_path):
    uploaded(store, tmp_path)
    key, art = module_key("Fake.A"), art_key('a1')
    store.calls.clear()
    assert lean_cache.drop_missing(store, key, {art})[1] == set()
    assert not [call for call in store.calls if call[0] == "put_if"]


@pytest.mark.parametrize("no_cache", [False, True])
def test_a_toolchain_elan_did_not_install_is_refused_before_building_naming_the_sysroot(
        project, store, tmp_path, monkeypatch, no_cache):
    sysroot = lean_cache.FORMAL.parent / "elan" / "toolchains" / "fake"
    monkeypatch.setenv("ELAN_HOME", str(tmp_path / "elsewhere"))
    with pytest.raises(SystemExit, match="refusing to trust") as refused:
        lean_cache.build([], no_cache)
    assert str(sysroot) in str(refused.value)
    assert store.calls == [] and not any(args[0] == "build" for args, _ in project.calls)


def test_guard_toolchain_returns_the_identity_records_it_and_has_no_store_or_lake_cache_effects(project, store):
    toolchain, name, digest = lean_cache.guard_toolchain()
    assert (toolchain, name) == ("leanprover/lean4:v4.34.1", "fake") and digest == lean_cache.identity()[2]
    assert record(project) == {"toolchain": "fake", "compiler": digest}
    assert store.calls == [] and [args[0] for args, _ in project.calls] == []


def test_own_artifacts_missing_locally_and_remotely_are_reported_in_one_line_of_three_names(project, store, tmp_path):
    for name in (A1, A2, B1, E1):
        (project.cache / "artifacts" / name).unlink()
    [note] = [n for n in uploaded(store, tmp_path) if "missing" in n]
    assert note.startswith("WARNING: 4 own artifacts are missing locally and remotely")
    names = sorted([A1, A2, B1, E1])
    assert f"{', '.join(names[:3])}, ..." in note and names[3] not in note
    assert lean_cache.read_object(store.read(module_key("Fake.A")))[1] == {}


def swap_local(project, label: str, extension: str, body: bytes, content: bytes | None = None) -> str:
    """Make the fake build's target ``label`` an artifact named after ``body`` but holding ``content`` (default: ``body``)."""
    name = f"{lean_artifact.lake_hash(body)}.{extension}"
    (project.cache / "artifacts" / name).write_bytes(body if content is None else content)
    project.mappings = project.mappings.replace(NAMES[label], name)
    return name


def entries_of(store, module: str) -> dict[str, str]:
    return {h: json.loads(line)[1] for h, line in lean_cache.read_object(store.read(module_key(module)))[1].items()}


def test_an_archive_whose_trace_records_outputs_it_does_not_hold_is_not_uploaded_and_the_rest_is(project, store, tmp_path):
    name = swap_local(project, "a1", "ltar", archive("a1", olean=b"older source", recorded=b"current source"))
    notes = uploaded(store, tmp_path)
    assert store.read(lean_cache.artifact_key(lean_cache.scope(), name)) is None
    assert entries_of(store, "Fake.A") == {h("a2"): A2}
    assert entries_of(store, "Fake.B") == {h("b1"): B1} and entries_of(store, "Main") == {h("e1"): NAMES["e1"]}
    [note] = [n for n in notes if "content check" in n]
    assert "WARNING: 1 own artifacts fail the content check and are not uploaded: " in note
    assert "but its trace records" in note and f"the files in {lean_cache.BUILD} disagree with their traces" in note
    assert not [n for n in notes if "missing" in n]         # refused, not missing


def test_an_artifact_changed_in_place_after_it_was_named_is_not_uploaded(project, store, tmp_path):
    name = swap_local(project, "a2", "o", b"what Lake hashed", content=b"what a later build wrote through the hardlink")
    notes = uploaded(store, tmp_path)
    assert store.read(lean_cache.artifact_key(lean_cache.scope(), name)) is None
    assert entries_of(store, "Fake.A") == {h("a1"): A1}
    assert [n for n in notes if "does not hash to its name" in n]


def test_a_trace_naming_an_extra_or_a_missing_output_is_a_defect(tmp_path):
    tool = install_leantar(tmp_path / "toolchain")
    body = archive("m", olean=b"x")
    assert lean_artifact.defect(f"{lean_artifact.lake_hash(body)}.ltar", body, tool) is None
    renamed = json.dumps({"m.trace": json.loads(body)["m.trace"], "m.olean": b"x".hex(), "m.ilean": b"y".hex()}).encode()
    why = lean_artifact.defect(f"{lean_artifact.lake_hash(renamed)}.ltar", renamed, tool)
    assert "holds" in why and "ilean" in why


def test_module_archives_are_refused_without_a_leantar_and_other_artifacts_are_not(project, store, tmp_path):
    (project.sysroot / "bin" / "leantar").unlink()
    notes = uploaded(store, tmp_path)
    assert entries_of(store, "Fake.A") == {h("a2"): A2} and entries_of(store, "Main") == {h("e1"): NAMES["e1"]}
    assert entries_of(store, "Fake.B") == {}
    assert [n for n in notes if "there is no leantar to check it with" in n]


def test_a_lake_env_without_a_toolchain_directory_is_a_cache_error(project):
    project.status["env"] = 1
    with pytest.raises(lean_cache.CacheError, match="no toolchain directory"):
        lean_cache.leantar()


def test_a_restored_artifact_is_checked_before_it_is_put_back(project, store, tmp_path):
    art = art_key("a1")
    lists = gc_after_publish(store, art, lambda: (project.cache / "artifacts" / A1).write_bytes(b"changed through a hardlink"))
    notes = uploaded(store, tmp_path)
    assert len(lists) == 3 and store.read(art) is None     # the upload's read, verify's and the repair's
    assert h("a1") not in entries_of(store, "Fake.A")
    assert [n for n in notes if "dropped its entry" in n and "the local copy fails the content check" in n
            and "does not hash to its name" in n]


def evict_all(store, hashes=(), modules=(), check=None, ban=False):
    """`evict` of the input hashes (a label of the fake build, or 16 hex digits) and the current objects of ``modules``."""
    return lean_cache.evict(store, lean_cache.scope(), {module_key(m) for m in modules},
                            {x if len(x) == 16 else h(x) for x in hashes}, check, ban)


def test_evicting_an_input_hash_drops_it_from_every_object_and_deletes_the_artifacts_nothing_names_any_more(
        project, store, tmp_path):
    uploaded(store, tmp_path)
    scope = lean_cache.scope()
    stem = A1.split(".")[0]
    other = put_module(store, scope, "1" * 16, [A1, "c" * 16 + ".ltar"])       # names A1's artifact under input hash `stem`
    store.deletes.clear()
    dropped, deleted, banned = evict_all(store, hashes=["a1"])
    assert dropped == [f"{module_key('Fake.A').rsplit('/', 1)[1]}: {h('a1')}"] and banned == []
    assert deleted == []                                    # the other object still names A1's artifact
    assert entries_of(store, "Fake.A") == {h("a2"): A2} and store.read(art_key("a1")) is not None
    dropped, deleted, banned = evict_all(store, hashes=[stem])
    assert dropped == [f"{other.rsplit('/', 1)[1]}: {stem}"] and deleted == [art_key("a1")]
    assert store.read(art_key("a1")) is None and entries_of(store, "Fake.B") == {h("b1"): B1}
    assert lean_cache.read_object(store.read(other))[1].keys() == {"c" * 16}


def test_evicting_a_module_removes_its_current_object_and_only_the_artifacts_nothing_else_names(project, store, tmp_path):
    uploaded(store, tmp_path)
    dropped, deleted, banned = evict_all(store, modules=["Fake.A"])
    assert len(dropped) == 2 and banned == [] and sorted(deleted) == sorted([art_key("a1"), art_key("a2")])
    assert store.read(module_key("Fake.A")) is None and store.read(module_key("Fake.B")) is not None
    assert store.read(art_key("b1")) is not None


def test_evicting_what_is_not_stored_changes_nothing(project, store, tmp_path):
    uploaded(store, tmp_path)
    store.deletes.clear()
    store.puts.clear()
    assert evict_all(store, hashes=["9"]) == ([], [], []) and store.deletes == [] and store.puts == []


def test_an_eviction_re_merges_over_a_writer_that_changed_the_object_meanwhile(project, store, tmp_path):
    uploaded(store, tmp_path)
    key, struck = module_key("Fake.A"), []

    def writer(kind, name):
        if kind == "put_if" and name == key and not struck:
            struck.append(1)
            schema, entries = lean_cache.read_object(store.read(key))
            store.write(key, ("\n".join([schema, *entries.values(), json.dumps([h("c9"), A2])]) + "\n").encode())
    store.on = writer
    evict_all(store, hashes=["a1"])
    assert struck and entries_of(store, "Fake.A") == {h("a2"): A2, h("c9"): A2}


def test_an_object_other_writers_keep_changing_fails_the_eviction(project, store, tmp_path):
    uploaded(store, tmp_path)
    key = module_key("Fake.A")

    def writer(kind, name):
        if kind == "put_if" and name == key:
            schema, entries = lean_cache.read_object(store.read(key))
            store.write(key, ("\n".join([schema, *entries.values(), json.dumps([h(str(len(store.puts))), A2])]) + "\n").encode())
    store.on = writer
    with pytest.raises(lean_cache.CacheError, match="other writers changed it"):
        evict_all(store, hashes=["a1"])


def test_an_unreadable_module_object_is_ignored_by_an_eviction_by_hash_and_removed_when_named(project, store, tmp_path):
    uploaded(store, tmp_path)
    key, store.strict = module_key("Fake.A"), False
    store.write(key, b"not json\n")
    evict_all(store, hashes=["b1"])
    assert store.read(key) == b"not json\n" and store.read(module_key("Fake.B")) is None
    evict_all(store, modules=["Fake.A"])
    assert store.read(key) is None


def test_the_evict_command_validates_its_arguments_and_reports_what_it_removed(project, store, tmp_path, monkeypatch, capsys):
    uploaded(store, tmp_path)
    for argv in (["evict"], ["evict", "--input-hash", "XYZ"], ["evict", "--module", "No.Such"]):
        monkeypatch.setattr(sys, "argv", ["lean_cache", *argv])
        with pytest.raises(SystemExit) as raised:
            lean_cache.main()
        assert raised.value.code == 2
    monkeypatch.setattr(sys, "argv", ["lean_cache", "evict", "--input-hash", h("b1")])
    capsys.readouterr()
    assert lean_cache.main() == 0
    assert capsys.readouterr().out.splitlines() == [
        "lean cache evict: dropped 1 entries, deleted 1 artifacts, banned 0 pairs",
        f"  dropped {module_key('Fake.B').rsplit('/', 1)[1]}: {h('b1')}",
        "A machine that fetched a dropped entry keeps it in its Lake cache: delete that machine's $LAKE_CACHE_DIR "
        "(`lake env printenv LAKE_CACHE_DIR`) and `formal/.lake/build`, or it re-records the entry."]
    assert store.read(art_key("b1")) is None
    monkeypatch.setattr(sys, "argv", ["lean_cache", "evict", "--module", "Fake.A", "--ban"])
    capsys.readouterr()
    assert lean_cache.main() == 0
    out = capsys.readouterr().out
    assert "banned 2 pairs" in out and f"  banned {h('a1')}.{A1}" in out and store.read(lean_cache.tombstone(lean_cache.scope(), h("a1"), A1)) == b"1"


def test_evicting_bans_the_pairs_whose_artifact_fails_the_check_and_an_upload_then_refuses_them(project, store, tmp_path):
    scope, bad = lean_cache.scope(), archive("A", olean=b"older source", recorded=b"current source")
    name = f"{lean_artifact.lake_hash(bad)}.ltar"
    store.put(lean_cache.artifact_key(scope, name), bad)
    store.put(f"{scope}/modules/{'1' * 64}.jsonl", ('"2026-03-17"\n' + json.dumps([h("a1"), name]) + "\n").encode())
    tool = project.sysroot / "bin" / "leantar"
    check = lambda n, data: lean_artifact.defect(n, data, tool)
    dropped, deleted, banned = evict_all(store, hashes=["a1"], check=check)
    assert banned == [f"{h('a1')}.{name}"] and store.read(lean_cache.tombstone(scope, h("a1"), name)) == b"1"
    swap_local(project, "a1", "ltar", bad)
    notes = uploaded(store, tmp_path)
    assert store.read(lean_cache.artifact_key(scope, name)) is None and entries_of(store, "Fake.A") == {h("a2"): A2}
    assert [n for n in notes if "1 mappings were evicted from the cache and are not uploaded" in n]


def test_a_pair_that_passes_the_check_is_banned_only_on_request(project, store, tmp_path):
    uploaded(store, tmp_path)
    scope = lean_cache.scope()
    check = lambda n, data: lean_artifact.defect(n, data, project.sysroot / "bin" / "leantar")
    assert evict_all(store, hashes=["a1"], check=check)[2] == []
    notes = uploaded(store, tmp_path)               # the build still holds the entry: it is published again
    assert entries_of(store, "Fake.A") == {h("a1"): A1, h("a2"): A2} and not [n for n in notes if "evicted" in n]
    assert evict_all(store, hashes=["a1"], check=check, ban=True)[2] == [f"{h('a1')}.{A1}"]
    notes = uploaded(store, tmp_path)
    assert entries_of(store, "Fake.A") == {h("a2"): A2} and [n for n in notes if "were evicted" in n]
    assert store.read(lean_cache.tombstone(scope, h("a1"), A1)) == b"1"


def link(path: Path, elsewhere: Path) -> None:
    elsewhere.parent.mkdir(parents=True, exist_ok=True)
    os.link(path, elsewhere)


def test_a_build_directory_with_a_trace_linked_from_another_path_is_cleared_before_the_build(project, store, tmp_path,
                                                                                            capsys):
    link(lean_cache.BUILD / "lib" / "lean" / "Fake" / "A.trace", tmp_path / "other" / "A.trace")
    assert lean_cache.shared_paths() == ["lib/lean/Fake/A.trace"]
    seen = []
    project.on_build = lambda: seen.append(lean_cache.BUILD.exists())
    assert lean_cache.build([], False) == 0
    assert seen == [False] and (tmp_path / "other" / "A.trace").is_file()       # only this tree's link went
    assert "lean cache: 1 trace or hash files are linked from another path (lib/lean/Fake/A.trace, ...): deleting" in \
        capsys.readouterr().err


def test_a_hash_sidecar_linked_from_another_path_counts_and_an_artifact_link_does_not(project, tmp_path):
    side = lean_cache.BUILD / "lib" / "lean" / "Fake" / "A.olean.hash"
    side.write_text("0123456789abcdef")
    olean = lean_cache.BUILD / "lib" / "lean" / "Fake" / "A.olean"
    link(olean, tmp_path / "cache" / "artifact.olean")            # Lake's own hardlink into its artifact cache
    assert lean_cache.shared_paths() == []
    link(side, tmp_path / "other" / "A.olean.hash")
    assert lean_cache.shared_paths() == ["lib/lean/Fake/A.olean.hash"]


def test_a_trace_linked_during_the_build_shares_nothing_from_it(project, store, tmp_path, capsys):
    project.on_build = lambda: link(lean_cache.BUILD / "lib" / "lean" / "Fake" / "B.trace", tmp_path / "other" / "B.trace")
    assert lean_cache.build([], False) == 0
    assert not [key for key in store.puts if "/modules/" in key]
    assert "WARNING: 1 build files are linked from another path and nothing from this build is shared" in \
        capsys.readouterr().err


def test_an_old_archive_already_stored_is_not_published_under_a_new_input_hash_the_build_directory_disagrees_with(
        project, store, tmp_path):
    uploaded(store, tmp_path)
    trace = lean_cache.BUILD / "lib" / "lean" / "Fake" / "A.trace"
    recorded = json.loads(trace.read_text())
    recorded["outputs"]["o"] = [lean_artifact.lake_hash(b"the olean of the new source") + ".olean"]
    recorded["depHash"] = h("a3")                       # another tree's rebuild moved the trace on; the olean stayed
    trace.write_text(json.dumps(recorded))
    project.mappings = f'"2026-03-17"\n{json.dumps([h("a3"), A1])}\n'
    notes = uploaded(store, tmp_path)
    assert entries_of(store, "Fake.A") == {h("a1"): A1, h("a2"): A2}
    assert [n for n in notes if "records other outputs than the trace" in n]


def test_a_pair_the_stored_object_already_has_is_not_checked_again(project, store, tmp_path, monkeypatch):
    uploaded(store, tmp_path)
    monkeypatch.setattr(lean_artifact, "defect", lambda *args: pytest.fail("a stored pair was checked again"))
    uploaded(store, tmp_path)


def relocate(path: Path, elsewhere: Path) -> Path:
    """Move the directory ``path`` to ``elsewhere`` and leave a symlink to it at ``path``."""
    shutil.move(path, elsewhere)
    path.symlink_to(elsewhere, target_is_directory=True)
    return elsewhere


@pytest.mark.skipif(os.name == "nt", reason="symlinks need a privilege on Windows")
def test_a_symlinked_build_directory_is_unlinked_not_followed_and_the_build_runs_on_a_fresh_one(project, store, tmp_path,
                                                                                               capsys):
    target = relocate(lean_cache.BUILD, tmp_path / "another-tree-build")
    before = sorted(p.name for p in target.rglob("*"))
    assert lean_cache.shared_paths() == [".lake/build (a link)"]
    seen = []
    project.on_build = lambda: seen.append(lean_cache.BUILD.exists() and not lean_cache.BUILD.is_symlink())
    assert lean_cache.build([], False) == 0
    assert seen == [False] and not lean_cache.BUILD.is_symlink()
    assert sorted(p.name for p in target.rglob("*")) == before            # the other tree's files are untouched
    assert ".lake/build is a link to another tree's build" in capsys.readouterr().err.replace(str(lean_cache.FORMAL) + "/", "")


@pytest.mark.skipif(os.name == "nt", reason="symlinks need a privilege on Windows")
def test_a_symlinked_build_directory_is_unlinked_by_a_no_cache_build_too(project, tmp_path):
    target = relocate(lean_cache.BUILD, tmp_path / "another-tree-build")
    before = sorted(p.name for p in target.rglob("*"))
    assert lean_cache.build([], True) == 0
    assert not lean_cache.BUILD.exists() and sorted(p.name for p in target.rglob("*")) == before


@pytest.mark.skipif(os.name == "nt", reason="symlinks need a privilege on Windows")
def test_a_symlinked_lake_directory_is_refused_before_anything_is_written(project, tmp_path):
    lake_dir = lean_cache.BUILD.parent
    relocate(lake_dir, tmp_path / "another-tree-lake")
    before = sorted(p.name for p in (tmp_path / "another-tree-lake").rglob("*"))
    with pytest.raises(SystemExit, match="is a link"):
        lean_cache.build([], False)
    assert not project.calls and sorted(p.name for p in (tmp_path / "another-tree-lake").rglob("*")) == before


@pytest.mark.skipif(os.name == "nt", reason="symlinks need a privilege on Windows")
def test_a_build_directory_linked_during_the_build_shares_nothing_from_it(project, store, tmp_path, capsys):
    project.on_build = lambda: relocate(lean_cache.BUILD, tmp_path / "another-tree-build")
    assert lean_cache.build([], False) == 0
    assert not [key for key in store.puts if "/modules/" in key]
    assert "nothing from this build is shared" in capsys.readouterr().err


def test_a_reparse_point_counts_as_a_link(tmp_path, monkeypatch):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert not lean_cache.linked(plain) and not lean_cache.linked(tmp_path / "absent")
    reparse = types.SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
    monkeypatch.setattr(os, "lstat", lambda path: reparse)
    assert lean_cache.linked(plain)


def test_remove_tree_unlinks_a_junction_with_rmdir_and_never_recurses(tmp_path, monkeypatch):
    junction = tmp_path / "junction"
    junction.mkdir()
    (junction / "keep").write_text("the other tree's file")
    monkeypatch.setattr(lean_cache, "linked", lambda path: path == junction)
    monkeypatch.setattr(shutil, "rmtree", lambda path: pytest.fail("a link was followed"))
    removed = []
    monkeypatch.setattr(os, "rmdir", removed.append)
    lean_cache.remove_tree(junction)
    assert removed == [junction]


def test_gc_keeps_a_tombstone_however_old(project, store, tmp_path):
    uploaded(store, tmp_path)
    tomb = lean_cache.tombstone(lean_cache.scope(), h("a1"), A1)
    store.put(tomb, b"1")
    store.age_all(400)
    lean_cache.gc(store)
    assert store.read(tomb) == b"1" and store.read(module_key("Fake.A")) is None


@pytest.mark.skipif(os.name == "nt", reason="symlinks need a privilege on Windows")
def test_a_new_pair_whose_artifact_is_stored_but_has_no_regular_local_file_is_refused_not_published_unvetted(
        project, store, tmp_path):
    uploaded(store, tmp_path)
    stored = project.cache / "artifacts" / A1
    outside = tmp_path / "outside"
    outside.write_bytes(BODIES[A1])
    stored.unlink()
    stored.symlink_to(outside)
    project.mappings = f'"2026-03-17"\n{json.dumps([h("a3"), A1])}\n'
    trace = lean_cache.BUILD / "lib" / "lean" / "Fake" / "A.trace"
    trace.write_text(json.dumps({**json.loads(trace.read_text()), "depHash": h("a3")}))
    notes = uploaded(store, tmp_path)
    assert entries_of(store, "Fake.A") == {h("a1"): A1, h("a2"): A2}
    assert [n for n in notes if "is stored but has no regular local file to check it against" in n]


def test_an_archive_that_is_not_the_files_of_this_build_directory_is_not_uploaded(project, store, tmp_path):
    (lean_cache.BUILD / "lib" / "lean" / "Fake" / "A.olean").write_bytes(b"a newer olean than the one archived")
    notes = uploaded(store, tmp_path)
    assert entries_of(store, "Fake.A") == {h("a2"): A2} and entries_of(store, "Fake.B") == {h("b1"): B1}
    assert [n for n in notes if "differs from the one in the build directory" in n]


def test_a_gc_repair_keeps_an_entry_an_uploader_adds_between_its_read_and_its_conditional_put(project, store, tmp_path):
    lose_module_a(project, store, tmp_path)
    store.strict = False
    scope, key, extra = lean_cache.scope(), module_key("Fake.A"), h("c9")

    def writer(kind, name):
        if kind == "put_if" and name == key:                    # the repair's put: a publication got in after its read
            store.on = None
            store.put(f"{scope}/{extra}.art", b"new")
            store.write(key, store.read(key) + (json.dumps([extra, f"{extra}.ltar"]) + "\n").encode())

    def uploader(kind, name):
        if kind == "get" and "/modules/" in name:
            store.on = None
            uploaded(store, tmp_path)
            store.on = writer
    store.on = uploader
    lean_cache.gc(store)
    assert list(lean_cache.read_object(store.read(key))[1]) == [extra]
    assert store.deletes.count(key) == 0


def test_a_gc_repair_keeps_an_entry_whose_artifact_an_uploader_restored_after_gc_decided_it_lost(project, store,
                                                                                                tmp_path):
    uploaded(store, tmp_path)
    key, art = module_key("Fake.A"), art_key('a1')
    [kept] = [line for line in lean_cache.read_object(store.read(key))[1].values() if json.loads(line)[0] == h("a1")]
    assert store.read(art) is not None                          # restored: the lost set is stale
    assert lean_cache.drop_missing(store, key, {art})[1] == set()
    assert kept in lean_cache.read_object(store.read(key))[1].values()


@requires_lean
def test_lake_cache_get_through_the_proxy_shows_no_credential_and_only_plain_artifact_urls(toy, toy_artifacts,
                                                                                           monkeypatch):
    toy("B")
    secrets = {"R2_ACCESS_KEY_ID": "AKIAFAKEACCESSVALUE", "R2_SECRET_ACCESS_KEY": "fake-secret-value",
               "HTTPS_PROXY": "http://proxy-user:proxy-pass@127.0.0.1:9"}
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    outputs = []

    def verbose(*args, **kwargs):
        if args[:2] != ("cache", "get"):
            return REAL_LAKE(*args, **kwargs)
        done = REAL_LAKE(*args, "-v", capture_output=True, text=True, **kwargs)
        outputs.append(done.stdout + done.stderr)
        return done

    monkeypatch.setattr(lean_cache, "lake", verbose)
    assert lean_cache.try_fetch(lean_cache.scope()) == []
    [output] = outputs
    urls = re.findall(r"https?://\S+", output)
    scope = re.escape(lean_cache.scope())
    assert urls and all(re.fullmatch(rf"http://127\.0\.0\.1:\d+/{scope}/[0-9a-f]{{16}}\.art", url) for url in urls), output
    assert not [value for value in secrets.values() if value in output]
    assert "proxy-pass" not in output


def test_a_link_is_refused_by_its_lstat_and_a_file_swapped_after_it_by_its_inode(tmp_path, monkeypatch):
    (tmp_path / "f").write_bytes(b"data")
    real = os.lstat

    def link(path, *args, **kwargs):
        return os.stat_result((stat.S_IFLNK | 0o777, *tuple(real(path))[1:]))

    def swapped(path, *args, **kwargs):
        found = real(path)
        return os.stat_result((found.st_mode, found.st_ino + 1, *tuple(found)[2:]))

    for fake in (link, swapped):
        monkeypatch.setattr(os, "lstat", fake)
        assert lean_cache.local_artifact(tmp_path, "f") is None


@pytest.mark.parametrize("name", lean_cache.CREDENTIALS)
def test_a_credential_with_a_newline_is_refused_without_showing_it_or_a_signature(s3, monkeypatch, name):
    value = os.environ[name]
    monkeypatch.setenv(name, value + "\n")
    with pytest.raises(lean_cache.CacheError) as error:
        lean_cache.Store().get("k")
    text = f"{error.value}{error.value.__cause__ or ''}"
    assert f"{name} has whitespace or control characters" in text
    assert value not in text.replace(name, "") and "Credential=" not in text and "Signature" not in text


def test_a_request_failure_carries_no_chained_error_that_could_show_the_signed_headers(s3, monkeypatch):
    with pytest.raises(lean_cache.CacheError) as error:
        s3.request("GET", "k", extra={"range": "bytes=0-0\nx"})
    assert "Signature" not in str(error.value) and error.value.__cause__ is None
    monkeypatch.setenv("R2_ENDPOINT", "https://localhost:1")
    with pytest.raises(lean_cache.CacheError) as refused:
        lean_cache.Store().get("k")
    assert refused.value.__cause__ is None and refused.value.__suppress_context__
