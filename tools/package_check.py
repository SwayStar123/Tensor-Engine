"""Verify reproducible release artifacts in fresh environments."""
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
from email.parser import BytesParser
from email.policy import compat32
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LICENCE_FILES = {"LICENSE", "NOTICE"}
SDIST_EXTRAS = {"pyproject.toml", "README.md", "MANIFEST.in", *LICENCE_FILES}
SDIST_GENERATED = re.compile(r"PKG-INFO|setup\.cfg|tensor_engine\.egg-info/.*")
NO_TORCH_BLOCKS = ("hand-built-ir",)


class PackageCheckError(RuntimeError):
    """A release artifact failed verification."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PackageCheckError(message)


def readme_blocks(readme: str, torch: bool = True) -> list[str]:
    section = re.split(r"^## ", readme.split("## Library workflow", 1)[1], maxsplit=1, flags=re.M)[0]
    blocks = re.findall(r"```python\n(.*?)```", section, flags=re.DOTALL)
    if torch:
        return blocks
    marked = re.findall(
        r"<!-- package-check: no-torch ([a-z0-9-]+) -->\s*```python\n(.*?)```",
        section,
        flags=re.DOTALL,
    )
    identities = tuple(identity for identity, _ in marked)
    require(identities == NO_TORCH_BLOCKS,
            f"README no-torch blocks are {identities}, expected {NO_TORCH_BLOCKS}")
    return [block for _, block in marked]


def check_library(readme: str, torch: bool) -> None:
    import tensor_engine

    blocks = readme_blocks(readme, torch)
    require(bool(blocks), "no README block to run")
    namespace = {"__name__": "__readme__"}
    for block in blocks:
        exec(compile(block, "README.md", "exec"), namespace)
    for name in tensor_engine.__all__:
        try:
            require(getattr(tensor_engine, name) is not None, f"public name {name!r} resolves to None")
        except ModuleNotFoundError as error:
            require(not torch and "tensor-engine[torch]" in str(error),
                    f"public name {name!r} failed to resolve: {error}")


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


def normalize_newlines(contents: bytes) -> bytes:
    return contents.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def metadata_description(metadata: bytes) -> bytes:
    message = BytesParser(policy=compat32).parsebytes(metadata)
    content_type = (message["Description-Content-Type"] or "").split(";", 1)[0].strip().lower()
    require(content_type == "text/markdown",
            "wheel long description is not Markdown")
    description = message.get_payload(decode=True)
    require(description is not None, "wheel long description is not text")
    return normalize_newlines(description)


def check_contents(sdist: Path, wheel: Path, tracked: set[str] | None = None) -> None:
    if tracked is None:
        tracked = set(run("git", "ls-tree", "-r", "--name-only", "HEAD", "tensor_engine", cwd=ROOT).splitlines())
    with zipfile.ZipFile(wheel) as archive:
        shipped = {name for name in archive.namelist() if ".dist-info/" not in name}
        metadata_names = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        require(len(metadata_names) == 1, f"wheel has {len(metadata_names)} METADATA files")
        metadata = archive.read(metadata_names[0])
        licences = {name.rsplit("/", 1)[1] for name in archive.namelist() if ".dist-info/licenses/" in name}
    require(licences == LICENCE_FILES, f"wheel licence files are {sorted(licences)}, expected {sorted(LICENCE_FILES)}")
    sdist_files = sdist_contents(sdist)
    readme = normalize_newlines(sdist_files["README.md"])
    require(metadata_description(metadata) == readme,
            "wheel long description differs from the sdist README")
    require(shipped == tracked, f"wheel differs from the tracked package: {sorted(shipped ^ tracked)}")
    shipped = {name for name in sdist_files if not SDIST_GENERATED.fullmatch(name)}
    expected = tracked | SDIST_EXTRAS
    require(shipped == expected, f"sdist differs: {sorted(shipped ^ expected)}")


def check_reproducible(sdist: Path, wheel: Path, sdist2: Path, wheel2: Path) -> None:
    require(wheel.read_bytes() == wheel2.read_bytes(), "wheel is not reproducible")
    require(sdist_contents(sdist) == sdist_contents(sdist2), "sdist contents are not reproducible")


def check_installed_environment(package_file: Path, prefix: Path, torch_present: bool, expected_torch: bool) -> None:
    package_file = package_file.resolve()
    require(package_file.is_relative_to(prefix.resolve()),
            f"tensor_engine was not imported from the fresh environment: {package_file}")
    require(torch_present == expected_torch, f"torch presence does not match requested extra: {expected_torch}")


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
    import importlib.util

    import tensor_engine

    require(torch in {"False", "True"}, f"invalid torch expectation: {torch!r}")
    expected_torch = torch == "True"
    check_installed_environment(
        Path(tensor_engine.__file__), Path(sys.prefix), importlib.util.find_spec("torch") is not None, expected_torch,
    )
    check_library(Path(readme).read_text(encoding="utf-8"), expected_torch)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if run("git", "status", "--porcelain", cwd=ROOT).strip():
            print("warning: the working tree is dirty; checking HEAD only")
        (sdist, wheel), (sdist2, wheel2) = build(work, 1), build(work, 2)
        check_reproducible(sdist, wheel, sdist2, wheel2)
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
