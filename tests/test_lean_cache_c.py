"""`tools/lean_cache.py` (split from `tests/test_lean_cache.py`: its own unit)."""
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import types
import pytest
from tests.fake_leantar import archive, install_leantar
from tests.lean_runner import requires_lean
from tools import lean_artifact, lean_cache, lean_identity
from tests.test_lean_cache import (
    A1,
    A2,
    B1,
    BODIES,
    E1,
    NAMES,
    REAL_LAKE,
    art_key,
    built_toy,
    compiler,
    entries_of,
    evict_all,
    gc_after_publish,
    h,
    link,
    lose_module_a,
    module_key,
    project,
    put_module,
    record,
    relocate,
    s3,
    s3_server,
    store,
    swap_local,
    toy,
    toy_artifacts,
    uploaded,
)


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
