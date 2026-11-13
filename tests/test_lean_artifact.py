"""`tools/lean_artifact.py`: Lake's hash, and what makes a module archive agree with its trace (the real `leantar` is
exercised in `test_lean_cache.py`'s `lean` tests)."""
import json

import pytest

from tests.fake_leantar import archive, install_leantar
from tools import lean_artifact

# Lake's `Hash.ofByteArray` and `Hash.ofText`, printed by `lake env lean --run` on Lean 4.34.1
VECTORS = [(b"", "21c42906adea99f5"), (b"a", "6ccb214a796350f7"), (b"abc", "4ee8255398c6e574"),
           (b"abcdefgh", "4a88fc15a029668c"), (b"abcdefghi", "236489c40c2d5ac1"),
           (b"The quick brown fox jumps over the lazy dog", "9c83b9b7550102e9"), (b"a\r\nb", "1ffb0282ade683d8")]
TEXT = (b"a\r\nb", "29b14da48ca2a102")


@pytest.mark.parametrize("data, expected", VECTORS)
def test_lake_hash_is_lakes_hash_of_the_bytes(data, expected):
    assert lean_artifact.lake_hash(data) == expected


def test_a_text_artifact_may_be_named_after_its_line_ending_normalised_hash():
    data, text = TEXT
    assert lean_artifact.hashes(data) == {lean_artifact.lake_hash(data), text}
    assert lean_artifact.defect(f"{text}.c", data, None) is None


@pytest.fixture
def leantar(tmp_path):
    return install_leantar(tmp_path / "toolchain")


def named(body: bytes, extension: str = "ltar") -> str:
    return f"{lean_artifact.lake_hash(body)}.{extension}"


def test_a_consistent_archive_and_a_plain_artifact_have_no_defect(leantar):
    body = archive("m")
    assert lean_artifact.defect(named(body), body, leantar) is None
    assert lean_artifact.defect(named(b"object code", "o"), b"object code", None) is None


@pytest.mark.parametrize("name", ["../x.ltar", "short.ltar", "ZZZZZZZZZZZZZZZZ.ltar", "0123456789abcdef/x"])
def test_a_name_that_is_not_a_lake_artifact_name_is_a_defect(name, leantar):
    assert "not a Lake artifact name" in lean_artifact.defect(name, b"x", leantar)


def test_content_that_does_not_hash_to_the_name_is_a_defect(leantar):
    assert "does not hash to its name" in lean_artifact.defect(named(b"one", "o"), b"two", leantar)


def test_an_archive_holding_another_olean_than_its_trace_records_names_both(leantar):
    body = archive("m", olean=b"older source", recorded=b"current source")
    why = lean_artifact.defect(named(body), body, leantar)
    assert lean_artifact.lake_hash(b"older source") in why and lean_artifact.lake_hash(b"current source") in why


def test_an_archive_holding_a_file_its_trace_does_not_record_is_a_defect(leantar):
    files = json.loads(archive("m"))
    files["m.ilean"] = b"unrecorded".hex()
    body = json.dumps(files).encode()
    assert lean_artifact.lake_hash(b"unrecorded") in lean_artifact.defect(named(body), body, leantar)


@pytest.mark.parametrize("files", [{}, {"m.olean": "00"}, {"m.trace": b"{}".hex()},
                                   {"a.trace": b'{"outputs": {}}'.hex(), "b.trace": b'{"outputs": {}}'.hex()}])
def test_an_archive_without_exactly_one_readable_trace_is_a_defect(files, leantar):
    body = json.dumps(files).encode()
    assert "not a readable module archive" in lean_artifact.defect(named(body), body, leantar)


def test_an_archive_leantar_cannot_unpack_is_a_defect_naming_leantars_complaint(leantar):
    body = b"not json at all"
    assert "not a readable module archive" in lean_artifact.defect(named(body), body, leantar)


def test_an_archive_cannot_be_checked_without_a_leantar():
    body = archive("m")
    assert "no leantar" in lean_artifact.defect(named(body), body, None)


@pytest.fixture
def tree(tmp_path):
    """The library and IR directories of a build holding what `archive("m")` packs (the trace with its depHash back)."""
    lib, ir = tmp_path / "lib", tmp_path / "ir"
    ir.mkdir()
    lib.mkdir()
    files = {name: bytes.fromhex(body) for name, body in json.loads(archive("m")).items()}
    for name, body in files.items():
        (lib / name).write_bytes(body)
    return lib, ir


def test_an_archive_that_is_the_files_of_a_build_directory_has_no_defect(leantar, tree):
    body = archive("m")
    assert lean_artifact.defect(named(body), body, leantar, tree) is None


def test_an_archive_differing_from_the_build_directory_in_a_file_is_a_defect(leantar, tree):
    body = archive("m")
    (tree[0] / "m.olean").write_bytes(b"a newer olean")
    assert "m.olean that differs from the one in the build directory" in lean_artifact.defect(named(body), body, leantar, tree)


def test_an_archive_recording_other_outputs_than_the_build_directorys_trace_is_a_defect(leantar, tree):
    other = archive("m", olean=b"older source")        # a consistent archive of another version of m
    for name, content in json.loads(archive("m")).items():
        (tree[0] / name).write_bytes(bytes.fromhex(content))
    assert "records other outputs than the trace" in lean_artifact.defect(named(other), other, leantar, tree)


def test_an_archived_c_file_is_compared_with_the_ir_directory(leantar, tree):
    files = json.loads(archive("m"))
    files["m.c"] = b"int x;".hex()
    named_c = lean_artifact.lake_hash(b"int x;")
    trace = json.loads(bytes.fromhex(files["m.trace"]))
    trace["outputs"]["c"] = f"{named_c}.c"
    files["m.trace"] = json.dumps(trace).encode().hex()
    for name, content in files.items():
        (tree[0] / name).write_bytes(bytes.fromhex(content))
    (tree[0] / "m.c").unlink()
    body = json.dumps(files).encode()
    assert "cannot be compared with the build directory" in lean_artifact.defect(named(body), body, leantar, tree)
    (tree[1] / "m.c").write_bytes(b"int x;")
    assert lean_artifact.defect(named(body), body, leantar, tree) is None
