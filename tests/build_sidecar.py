"""Build products that a recording can vouch for without comparing their bytes: a compiled core built in another
checkout from the same inputs differs bytewise, and is the same product.

A build run through `tools/record_build.py` writes a sidecar (`NAME`, beside its products, ignored by git): the
fingerprint of every tracked path it accessed but did not write (its inputs) and the SHA-256 of each file it wrote and
left (its products). A recording stores, for each product a test file accessed, its sidecar's path and inputs. A
product is the recorded one when the sidecar now lists it, its bytes hash to the sidecar's hash, every input
fingerprint of the sidecar matches the disk now, and its inputs equal the recorded ones. The one premise left is that
the build is deterministic given its inputs and its toolchain (an environment, like the interpreter and the system's
libraries, which the recording does not track)."""
import hashlib
import json
from pathlib import Path

from tests.scope import Scope

NAME = ".build.json"


def hashed(path: str) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def write(scope: Scope, sidecar: str, inputs: dict[str, str], products: list[str]) -> None:
    """The sidecar at the absolute path ``sidecar``: ``inputs`` ({key: fingerprint}) and the named ``products``."""
    hashes = {product: hashed(scope.absolute(product)) for product in products}
    Path(sidecar).write_text(json.dumps({"inputs": inputs, "products": hashes}, indent=0, sort_keys=True) + "\n")


class Builds:
    """The recorded builds of a root: ``recorded`` is {"builds": {sidecar: its inputs}, "products": {path: sidecar}}."""

    def __init__(self, scope: Scope, recorded: dict):
        self.scope, self.builds, self.products = scope, recorded.get("builds", {}), recorded.get("products", {})
        self.current: dict[str, dict | None] = {}

    def sidecar(self, name: str) -> dict | None:
        """The sidecar at the named path when it is the recorded build's, with its inputs as on the disk now."""
        if name not in self.current:
            try:
                data = json.loads(Path(self.scope.absolute(name)).read_text())
            except (OSError, ValueError):
                data = None
            same = data is not None and data["inputs"] == self.builds[name] and all(
                self.scope.fingerprint(key) == fingerprint for key, fingerprint in data["inputs"].items())
            self.current[name] = data if same else None
        return self.current[name]

    def same(self, key: str) -> bool:
        """Whether the path of ``key`` is a product of the recorded build, as it was recorded."""
        path = key[2:]
        data = self.sidecar(self.products[path]) if path in self.products else None
        return data is not None and data["products"].get(path) == hashed(self.scope.absolute(path))


def recorded(scope: Scope, sidecars: list[str], paths: set[str]) -> dict:
    """What a recording keeps of the builds whose products are among the accessed ``paths``: the sidecars (named
    paths) that hold now, with their inputs."""
    found = {}
    for name in sidecars:
        try:
            data = json.loads(Path(scope.absolute(name)).read_text())
        except (OSError, ValueError):
            continue
        products = {path: name for path in data["products"]}
        builds = Builds(scope, {"builds": {name: data["inputs"]}, "products": products})
        if used := {path for path in data["products"] if path in paths and builds.same(f"c:{path}")}:
            found[name] = data["inputs"], used
    return {"builds": {name: inputs for name, (inputs, _) in found.items()},
            "products": {path: name for name, (_, used) in sorted(found.items()) for path in sorted(used)}}
