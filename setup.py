"""Builds the verified core's library into the package where a Lean toolchain is present (`tools/build_core.py`); the
wheel is then platform-tagged and Python-independent (`py3-none`, the core is called through ctypes).

On Linux the built wheel is tagged with the host platform (`linux_x86_64`), which PyPI rejects, and its library links
gmp and libuv dynamically. Release it from a manylinux image (its glibc sets the floor) through `auditwheel repair
<wheel>`, which vendors both and retags it `manylinux_2_N_x86_64`."""
import importlib.util
import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:
    from wheel.bdist_wheel import bdist_wheel

ROOT = Path(__file__).resolve().parent


def _core_builder():
    spec = importlib.util.spec_from_file_location("build_core", ROOT / "tools" / "build_core.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# a Lean toolchain and the sources present: decided once per build
WITH_CORE = shutil.which("lake") is not None and (ROOT / "formal").is_dir()


class BuildPy(build_py):
    def run(self):
        if WITH_CORE:
            _core_builder().build()
        else:
            print("no Lean toolchain: the verified core is not built")
        super().run()


class CoreDistribution(Distribution):
    def has_ext_modules(self):
        return WITH_CORE


class CoreWheel(bdist_wheel):
    def get_tag(self):
        _, _, platform = super().get_tag()
        return ("py3", "none", platform) if WITH_CORE else ("py3", "none", "any")


setup(cmdclass={"build_py": BuildPy, "bdist_wheel": CoreWheel}, distclass=CoreDistribution,
      package_data={"tensor_engine": ["_core/*.so", "_core/*.dylib", "_core/*.dll", "_core/quad_table.stamp",
                                       "quad_table.json"]})
