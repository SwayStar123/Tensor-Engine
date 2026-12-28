"""`tools/lean_cache.py` (split from `tests/test_lean_cache.py`: its own unit)."""
import ast
import errno
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import pytest
from tests import conftest
from tests.lean_runner import requires_lean
from tools import lean_artifact, lean_cache, lean_identity
from tests.test_lean_cache import (
    A1,
    A2,
    BODIES,
    FakeS3,
    FakeStore,
    REAL_LAKE,
    TARGETS,
    art_key,
    artifact,
    build_log,
    built,
    built_toy,
    compiler,
    gc_after_publish,
    h,
    lose_module_a,
    module_key,
    plant,
    project,
    put_module,
    record,
    rewrite_in_place,
    s3,
    s3_server,
    store,
    toy,
    toy_artifacts,
    upload_only,
    uploaded,
    value_of_a,
)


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


def test_a_suite_records_the_compiler_at_its_start_so_a_later_cache_build_keeps_what_the_run_built(project, store):
    """A fresh tree (no build, no record): conftest records the compiler before any worker builds
    (`record_lean_compiler`), so a cache build after the run's own `lake build`s (`primcheck_audit.coverage_build`) keeps
    their executables, which other workers run and read (unrecorded, the build above is emptied)."""
    (lean_cache.BUILD.parent / "compiler.json").unlink()
    shutil.rmtree(lean_cache.BUILD)
    conftest.record_lean_compiler()
    built = lean_cache.BUILD / "bin" / "rulecheck"     # a worker's `lake build rulecheck`
    built.parent.mkdir(parents=True)
    built.write_bytes(b"exe")
    seen = []
    project.on_build = lambda: seen.append(built.exists())
    assert lean_cache.build([], False) == 0
    assert seen == [True] and built.read_bytes() == b"exe"


def test_the_record_exists_before_the_build_so_a_failed_build_keeps_it(project, store):
    project.status["build"] = 1
    (lean_cache.BUILD.parent / "compiler.json").unlink()
    seen = []
    project.on_build = lambda: seen.append((lean_cache.BUILD.parent / "compiler.json").exists())
    assert lean_cache.build([], False) == 1
    assert seen == [True] and record(project)["toolchain"] == "fake"
