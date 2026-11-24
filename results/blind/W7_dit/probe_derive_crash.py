"""Locate the op whose delta rule crashes in derive_for (ValueError 'term 0 of 2 (expected 1)')."""
import sys
import traceback

import engine_case as E
from tensor_engine import derive_for, trace

traced = trace(lambda width, depth, heads: E.Model(width=width, depth=depth, heads=heads), E.example, None, E.LAYOUTS,
               axes=E.AXES)
try:
    derive_for(traced.graph, E.OPT)
    print("DERIVED")
except Exception:
    traceback.print_exc(limit=-2)
    tb = sys.exc_info()[2]
    while tb is not None:
        frame = tb.tb_frame
        if frame.f_code.co_name == "rule_delta":
            op = frame.f_locals["op"]
            print("OP", op.kind, op.output.name, [t.name for t in op.inputs], op.output.dims)
            print("ATTRS", {k: v for k, v in op.attrs.items()})
            print("XS", frame.f_locals.get("xs"), "DXS", frame.f_locals.get("dxs"))
        tb = tb.tb_next
    for op in traced.graph.ops:
        print(op.kind, op.output.name, "<-", [t.name for t in op.inputs])
