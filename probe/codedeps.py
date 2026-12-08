"""Executed engine code objects per grid derivation (sys.monitoring), and per master commit the changed functions:
how many derivations a file- / function-level dependency manifest would keep valid."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "tensor_engine") + os.sep


def record(names):
    """Each name is a grid graph (Adam) or a `probe.run` case as CASE@OPTIMIZER."""
    from tests.derivation_grid import GRAPHS, OPTIMIZERS
    from probe.run import graph_of
    from tensor_engine import derive_for
    mon = sys.monitoring
    tool = mon.PROFILER_ID
    mon.use_tool_id(tool, "probe")
    out = {}
    for name in names:
        case, _, optimizer = name.partition("@")
        graph = graph_of(case)[0] if optimizer else GRAPHS[case]()
        optimizer = optimizer or "adam"
        seen, names = set(), set()

        def start(code, offset):
            if code.co_filename.startswith(ENGINE):
                seen.add((os.path.relpath(code.co_filename, ROOT), code.co_qualname))
                names.update(code.co_names)
            return mon.DISABLE
        mon.register_callback(tool, mon.events.PY_START, start)
        mon.restart_events()
        mon.set_events(tool, mon.events.PY_START)
        try:
            derive_for(graph, OPTIMIZERS[optimizer])
        finally:
            mon.set_events(tool, 0)
        out[name] = {"code": sorted(seen), "names": sorted(names)}
        print(name, len(seen), len({f for f, _ in seen}), file=sys.stderr, flush=True)
    return out


if __name__ == "__main__":
    from tests.derivation_grid import GRAPHS
    names = sys.argv[2:] or list(GRAPHS)
    json.dump(record(names), open(sys.argv[1], "w"))
