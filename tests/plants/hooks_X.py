"""Read-image transport guards. The native placement decision itself has links_sound."""
from unittest.mock import patch

from tensor_engine import Graph, core, index_maps
from tensor_engine.defn import read_image
from tensor_engine.errors import UnlinkedAxes
from tests.plants import Plant


def _links(groups):
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding="dense")
    op = g.reshape(x, (d,), "view").producer
    reply = read_image.Image(index_maps.unknown(op), (read_image.Port(),), groups)
    with patch.object(read_image, "read", return_value=reply):
        return read_image.axis_links(op)


PLANTS = {
    "tensor_engine.defn.read_image:axis_links": Plant(
        lambda: _links(None), lambda: _links(((("out", 0), ("in", 0, 0)),)), raises=UnlinkedAxes),
    "tensor_engine.defn.read_image:_end": Plant(
        lambda: read_image._end(iter(["1"])), lambda: read_image._end(iter([])), raises=core.CoreError),
}
