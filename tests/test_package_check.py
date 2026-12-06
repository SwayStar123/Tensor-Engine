"""Focused regressions for the release artifact checks."""
import io
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from tools.package_check import (NO_TORCH_BLOCKS, PackageCheckError, check_contents, check_reproducible,
                                 readme_blocks)

pytestmark = pytest.mark.on_change("tools/package_check.py", "tools/release_files.txt", "pyproject.toml")

README = b"first\nsecond\n"


def write_sdist(path: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name, contents in files.items():
            info = tarfile.TarInfo(f"fake-1/{name}")
            info.size = len(contents)
            archive.addfile(info, io.BytesIO(contents))


def write_wheel(path: Path, package: bytes = b"value = 1\n", markdown: bool = True,
                description: bytes = README, licences: tuple[str, ...] = ("LICENSE", "NOTICE")) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("tensor_engine/example.py", package)
        content_type = "text/markdown" if markdown else "text/plain"
        metadata = f"Description-Content-Type: {content_type}\r\n\r\n".encode() + description
        archive.writestr("fake.dist-info/METADATA", metadata)
        for name in licences:
            archive.writestr(f"fake.dist-info/licenses/{name}", b"text")


def complete_sdist(path: Path, package: bytes = b"value = 1\n") -> None:
    write_sdist(path, {
        "tensor_engine/example.py": package,
        "pyproject.toml": b"project",
        "README.md": README,
        "MANIFEST.in": b"manifest",
        "LICENSE": b"licence",
        "NOTICE": b"notice",
    })


def test_no_torch_readme_blocks_are_explicit_and_exact():
    marked = """## Library workflow
<!-- package-check: no-torch hand-built-ir -->
```python
print('torch is merely text here')
```
### Geometry
"""
    assert readme_blocks(marked, torch=False) == ["print('torch is merely text here')\n"]
    assert NO_TORCH_BLOCKS == ("hand-built-ir",)

    with pytest.raises(PackageCheckError, match="README no-torch blocks"):
        readme_blocks(marked.replace("hand-built-ir", "wrong-block"), torch=False)


def test_check_contents_accepts_exact_tiny_archives_and_rejects_changes(tmp_path):
    sdist, wheel = tmp_path / "fake.tar.gz", tmp_path / "fake.whl"
    complete_sdist(sdist)
    write_wheel(wheel, description=b"first\r\nsecond\r\n")
    tracked = {"tensor_engine/example.py"}
    check_contents(sdist, wheel, tracked)

    write_wheel(wheel, markdown=False)
    with pytest.raises(PackageCheckError, match="long description is not Markdown"):
        check_contents(sdist, wheel, tracked)

    write_wheel(wheel, package=b"value = 1\n")
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("tensor_engine/untracked.py", b"")
    with pytest.raises(PackageCheckError, match="untracked.py"):
        check_contents(sdist, wheel, tracked)

    write_wheel(wheel, licences=("LICENSE",))
    with pytest.raises(PackageCheckError, match="wheel licence files"):
        check_contents(sdist, wheel, tracked)


def test_check_contents_rejects_altered_long_description(tmp_path):
    sdist, wheel = tmp_path / "fake.tar.gz", tmp_path / "fake.whl"
    complete_sdist(sdist)
    write_wheel(wheel, description=b"unrelated")

    with pytest.raises(PackageCheckError, match="long description differs from the sdist README"):
        check_contents(sdist, wheel, {"tensor_engine/example.py"})


def test_reproducibility_rejects_wheel_bytes_and_sdist_contents(tmp_path):
    sdist, sdist2 = tmp_path / "one.tar.gz", tmp_path / "two.tar.gz"
    wheel, wheel2 = tmp_path / "one.whl", tmp_path / "two.whl"
    complete_sdist(sdist)
    complete_sdist(sdist2)
    write_wheel(wheel)
    write_wheel(wheel2, package=b"value = 2\n")
    with pytest.raises(PackageCheckError, match="wheel is not reproducible"):
        check_reproducible(sdist, wheel, sdist2, wheel2)

    write_wheel(wheel2)
    complete_sdist(sdist2, package=b"value = 2\n")
    with pytest.raises(PackageCheckError, match="sdist contents are not reproducible"):
        check_reproducible(sdist, wheel, sdist2, wheel2)


def test_installed_provenance_check_survives_optimized_python(tmp_path):
    outside = tmp_path / "checkout" / "tensor_engine" / "__init__.py"
    prefix = tmp_path / "venv"
    command = (
        "from pathlib import Path; "
        "from tools.package_check import check_installed_environment; "
        f"check_installed_environment(Path({str(outside)!r}), Path({str(prefix)!r}), False, False)"
    )
    result = subprocess.run([sys.executable, "-O", "-c", command], capture_output=True, text=True)
    assert result.returncode != 0
    assert "not imported from the fresh environment" in result.stderr
