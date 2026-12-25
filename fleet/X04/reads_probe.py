"""Finding 1's root: the possible and certain reads of the packed qkv bias, one head against two."""
import sys
import warnings

warnings.simplefilter("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from collide import gpt

from tensor_engine import index_maps, solve, trace

for heads in (1, 2):
    graph = trace(**gpt(grow_head=heads)).graph
    cut = solve._branched(graph)
    possible, certain = index_maps._reads_at(graph, cut, 1), index_maps._eventually(graph, cut)[0]
    bias = graph.tensors["h.0.c_attn.bias"]
    print(f"heads={heads}")
    for label, found in (("possible", possible), ("certain", certain)):
        read = found[0][bias]
        print(f"  {label}: must={read.must} some={read.some} missing={read.missing} blocks={len(read.blocks)}")
        for op in graph.ops:
            for i, t in enumerate(op.inputs):
                if t is bias:
                    edge = found[1][id(op), i]
                    print(f"    edge to {op.output.name}: must={edge.must} some={edge.some} "
                          f"features={[(d.name, s) for d, s in edge.features]} missing={edge.missing}")
