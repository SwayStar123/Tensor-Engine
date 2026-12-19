"""First-pass boundary to the actual compiled packet; replace the shim fixture by core.ask at switch."""
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest

from tensor_engine import core
from tools import build_core

ROOT = Path(__file__).parents[1]
HOOKS = json.loads((ROOT / "tests/primitive_hooks.json").read_text())["hooks"]
KINDS = set(HOOKS["lipschitz"])


@pytest.fixture(scope="module")
def query(tmp_path_factory):
    """Use the unregistered parser from lean_cache.py build TensorEngine.Core.NormBounds:dynlib."""
    name = "TensorEngine.Core.NormBounds"
    ir = ROOT / "formal/.lake/build/ir"
    pin = (ROOT / "formal/lean-toolchain").read_text().strip().replace("/", "--").replace(":", "---")
    prefix = Path.home() / ".elan/toolchains" / pin
    tmp = tmp_path_factory.mktemp("norms")
    shim = tmp / "shim.o"
    subprocess.run(["cc", "-c", "-fPIC", "-DLEAN_EXPORTING", "-Dte_core_call=te_norm_bounds",
                    "-Dinitialize_TensorEngine_TensorEngine_Core_Api=initialize_TensorEngine_TensorEngine_Core_NormBounds",
                    "-I", prefix / "include", build_core.SHIM, "-o", shim], check=True)
    lib = tmp / "bounds.so"
    with patch.object(build_core, "ROOT_MODULE", name):
        objects = [ir / (m.replace(".", "/") + ".c.o.export") for m in build_core.modules()]
    subprocess.run(["c++", "-shared", "-o", lib, shim, *objects, *build_core._unix_link(prefix)], check=True)
    with patch.object(core, "LIBRARY", lib):
        packet = core._load()

    def ask(text: str) -> str:
        with patch.object(core, "_LIB", packet):
            return core.ask(text)
    return ask
