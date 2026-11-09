"""`tools/lean_identity.py`: content digests with a memo, the credential-free environment, the compiler files."""
import json
import shutil
import subprocess

import pytest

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


def test_tool_env_strips_the_userinfo_of_proxy_urls_and_nothing_else(monkeypatch):
    for name, url in (("HTTPS_PROXY", "http://user:pw@proxy.example:3128"), ("https_proxy", "http://u@proxy.example"),
                      ("HTTP_PROXY", "http://proxy.example:80"), ("all_proxy", "socks5://a:b@p.example:1080")):
        monkeypatch.setenv(name, url)
    env = lean_identity.tool_env()
    assert [env[n] for n in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "all_proxy")] == [
        "http://proxy.example:3128", "http://proxy.example", "http://proxy.example:80", "socks5://p.example:1080"]


def test_the_memo_is_one_file_in_the_lake_directory_saved_only_when_it_changed(tmp_path):
    target = tmp_path / "f"
    target.write_text("one")
    with lean_identity.memoised(tmp_path) as memo:
        digest = lean_identity.file_digest(target, memo)
    saved = tmp_path / ".lake" / "digests.json"
    assert json.loads(saved.read_text(encoding="utf-8"))[str(target)][1] == digest
    stamp = saved.stat().st_mtime_ns
    with lean_identity.memoised(tmp_path) as memo:
        assert lean_identity.file_digest(target, memo) == digest
    assert saved.stat().st_mtime_ns == stamp and list(saved.parent.iterdir()) == [saved]
    saved.write_text("garbage")
    with lean_identity.memoised(tmp_path) as memo:
        assert memo == {}


def test_compiler_files_cover_the_toolchains_binaries_libraries_and_headers(tmp_path, monkeypatch):
    root = tmp_path / "sysroot"
    names = {"bin/lean": 1, "bin/clang": 1, "bin/ld.lld": 1, "bin/lake": 1, "lib/lean/libleanshared.so": 1,
             "lib/lean/libleanshared.so.4": 1, "lib/lean/leanshared.dll": 1, "lib/lean/libx.dylib": 1,
             "lib/lean/libInit.a": 1, "lib/lean/Init.lib": 1, "include/lean/lean.h": 1, "lib/crt1.o": 1,
             "lib/other/libz.so": 1, "lib/clang/20/include/stddef.h": 1}
    skipped = ["lib/lean/Init.olean", "lib/lean/libx.so.txt", "lib/lean/Init/Core.olean", "share/readme"]
    for name in [*names, *skipped]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(name)
    out = f"{root / 'bin' / 'lean'}\n{root}\n"
    monkeypatch.setattr(lean_identity.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, out))
    monkeypatch.setattr(lean_identity, "lake_path", lambda: "lake")
    files = lean_identity.compiler_files(tmp_path)
    assert files[0] == root / "bin" / "lean" and len(files) == len(set(files))
    assert {p.relative_to(root).as_posix() for p in files} == set(names)


def test_a_memo_that_cannot_be_saved_is_a_note_and_never_masks_the_callers_exception(tmp_path, monkeypatch, capsys):
    (tmp_path / "f").write_text("one")
    monkeypatch.setattr(lean_identity.os, "replace", lambda *args: (_ for _ in ()).throw(OSError(28, "no space")))
    with pytest.raises(KeyError, match="caller"):
        with lean_identity.memoised(tmp_path) as memo:
            lean_identity.file_digest(tmp_path / "f", memo)
            raise KeyError("caller")
    assert "digest memo not saved: [Errno 28] no space" in capsys.readouterr().err


def test_the_proxy_login_is_kept_only_when_asked_for(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://user:pw@proxy.example:3128")
    assert lean_identity.tool_env()["HTTPS_PROXY"] == "http://proxy.example:3128"
    assert lean_identity.tool_env(proxy_credentials=True)["HTTPS_PROXY"] == "http://user:pw@proxy.example:3128"


@requires_lean
def test_compiler_files_list_lean_and_its_shared_library(tmp_path):
    shutil.copy(FORMAL / "lean-toolchain", tmp_path / "lean-toolchain")
    names = [path.name for path in lean_identity.compiler_files(tmp_path)]
    assert names[0] in ("lean", "lean.exe")
    assert any(name.startswith(("libleanshared", "leanshared")) for name in names)
