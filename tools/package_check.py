"""Release check: build the sdist and wheel from HEAD twice and install each into fresh venvs, with and without torch.

Two builds must give a byte-identical wheel and a content-identical sdist (setuptools stamps the sdist's generated
metadata with the build time); both ship exactly the tracked package. Each install must pass `pip check`, resolve
`__all__` and run the README library workflow (without torch: its torch-free blocks). Uploads nothing; pip settings
come from the environment (e.g. `PIP_EXTRA_INDEX_URL` for a CPU-only torch).

    python tools/package_check.py
"""
from __future__ import annotations

import ast
import hashlib
import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDIST_EXTRAS = {"pyproject.toml", "README.md", "MANIFEST.in"}
SDIST_GENERATED = re.compile(r"PKG-INFO|setup\.cfg|tensor_engine\.egg-info/.*")


def readme_blocks(readme: str, torch: bool = True) -> list[str]:
    """The Python blocks of the README's library workflow, in order; without torch, those not mentioning it."""
    section = readme.split("## Library workflow", 1)[1].split("### Geometry and lr-free training", 1)[0]
    blocks = re.findall(r"```python\n(.*?)```", section, flags=re.DOTALL)
    return [block for block in blocks if torch or "torch" not in block]


def check_library(readme: str, torch: bool) -> None:
    """Run the README workflow and resolve every public name; without torch, torch-facing names must name the extra."""
    import tensor_engine

    blocks = readme_blocks(readme, torch)
    assert blocks, "no README block to run"
    namespace = {"__name__": "__readme__"}
    for block in blocks:
        exec(compile(block, "README.md", "exec"), namespace)
    for name in tensor_engine.__all__:
        try:
            assert getattr(tensor_engine, name) is not None
        except ModuleNotFoundError as error:
            assert not torch and "tensor-engine[torch]" in str(error), (name, error)


def run(*command, cwd=None, env=None) -> str:
    result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, encoding="utf-8", errors="replace")
    if result.returncode:
        sys.exit(f"failed: {' '.join(map(str, command))}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def build(work: Path, index: int) -> tuple[Path, Path]:
    """Build both artifacts from a `git archive` of HEAD, so untracked and ignored files cannot leak in."""
    source, out = work / f"src{index}", work / f"dist{index}"
    source.mkdir()
    archive = subprocess.run(["git", "archive", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(source, filter="data")
    epoch = run("git", "log", "-1", "--format=%ct", cwd=ROOT).strip()
    run(sys.executable, "-m", "build", "--outdir", out, source, cwd=work,
        env={**os.environ, "SOURCE_DATE_EPOCH": epoch})
    return next(out.glob("*.tar.gz")), next(out.glob("*.whl"))


def sdist_contents(path: Path) -> dict[str, bytes]:
    with tarfile.open(path) as archive:
        return {member.name.split("/", 1)[1]: archive.extractfile(member).read()
                for member in archive.getmembers() if member.isfile()}


def check_contents(sdist: Path, wheel: Path) -> None:
    tracked = set(run("git", "ls-tree", "-r", "--name-only", "HEAD", "tensor_engine", cwd=ROOT).splitlines())
    with zipfile.ZipFile(wheel) as archive:
        shipped = {name for name in archive.namelist() if ".dist-info/" not in name}
        metadata = archive.read(next(name for name in archive.namelist() if name.endswith(".dist-info/METADATA")))
    assert b"Description-Content-Type: text/markdown" in metadata, "the README is not the long description"
    assert shipped == tracked, f"wheel differs from the tracked package: {sorted(shipped ^ tracked)}"
    shipped = {name for name in sdist_contents(sdist) if not SDIST_GENERATED.fullmatch(name)}
    assert shipped == tracked | SDIST_EXTRAS, f"sdist differs: {sorted(shipped ^ (tracked | SDIST_EXTRAS))}"


def check_install(work: Path, artifact: Path, torch: bool, readme: Path) -> None:
    env_dir = work / f"venv-{'wheel' if artifact.suffix == '.whl' else 'sdist'}-{'torch' if torch else 'base'}"
    venv.create(env_dir, with_pip=True)
    python = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(python, "-m", "pip", "install", "--quiet", f"tensor-engine{'[torch]' if torch else ''} @ {artifact.as_uri()}")
    run(python, "-m", "pip", "check")
    # -I: neither the working directory nor this script's directory is importable, so the installed copy is used
    names = run(python, "-I", "-c", "import tensor_engine; print(tensor_engine.__all__)", cwd=work)
    run(python, "-I", __file__, "--installed", readme, str(torch), cwd=work)
    print(f"ok: {artifact.name} {'with' if torch else 'without'} torch ({len(ast.literal_eval(names))} public names)")


def installed(readme: str, torch: str) -> None:
    """Runs inside a fresh venv: the package comes from the venv, torch is present iff installed, then the checks."""
    import importlib.util

    import tensor_engine

    assert Path(tensor_engine.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), tensor_engine.__file__
    assert (importlib.util.find_spec("torch") is not None) == (torch == "True")
    check_library(Path(readme).read_text(encoding="utf-8"), torch == "True")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if run("git", "status", "--porcelain", cwd=ROOT).strip():
            print("warning: the working tree is dirty; checking HEAD only")
        (sdist, wheel), (sdist2, wheel2) = build(work, 1), build(work, 2)
        assert wheel.read_bytes() == wheel2.read_bytes(), "wheel is not reproducible"
        assert sdist_contents(sdist) == sdist_contents(sdist2), "sdist contents are not reproducible"
        check_contents(sdist, wheel)
        print(f"reproducible: {wheel.name} sha256 {hashlib.sha256(wheel.read_bytes()).hexdigest()}")
        for artifact in (sdist, wheel):
            for torch in (False, True):
                check_install(work, artifact, torch, work / "src1" / "README.md")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--installed"]:
        installed(*sys.argv[2:])
    else:
        main()
