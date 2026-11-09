"""`tools/lean_identity.py`: content digests with a memo, the credential-free environment, the compiler files."""
import json
import shutil

from tests.lean_runner import FORMAL, requires_lean
from tools import lean_identity


def test_digest_is_cached_until_the_file_is_rewritten(tmp_path):
    path, memo = tmp_path / "f", {}
    path.write_text("one")
    first = lean_identity.file_digest(path, memo)
    memo[str(path)][1] = "memoised"
    assert lean_identity.file_digest(path, memo) == "memoised"      # unchanged stat: the memo answers
    path.write_text("two")                                          # same size, new mtime
    second = lean_identity.file_digest(path, memo)
    assert second not in (first, "memoised")
    assert memo[str(path)][1] == second


def test_digest_memo_survives_a_json_round_trip(tmp_path):
    path, memo = tmp_path / "f", {}
    path.write_text("one")
    digest = lean_identity.file_digest(path, memo)
    memo[str(path)][1] = "memoised"
    assert digest != "memoised" == lean_identity.file_digest(path, json.loads(json.dumps(memo)))


def test_tool_env_strips_store_credentials(monkeypatch):
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "x")
    monkeypatch.setenv("R2_ANYTHING", "y")
    monkeypatch.setenv("LEAN_KEEP", "z")
    env = lean_identity.tool_env()
    assert not any(name.startswith("R2_") for name in env)
    assert env["LEAN_KEEP"] == "z"


@requires_lean
def test_compiler_files_list_lean_and_its_shared_library(tmp_path):
    shutil.copy(FORMAL / "lean-toolchain", tmp_path / "lean-toolchain")
    names = [path.name for path in lean_identity.compiler_files(tmp_path)]
    assert names[0] in ("lean", "lean.exe")
    assert any(name.startswith(("libleanshared", "leanshared")) for name in names)
