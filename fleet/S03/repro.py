"""F200-S03 repros (master bbf02df, verified core NOT built). Run: python fleet/S03/repro.py  (~15 s)."""
from common import graph, table
from tensor_engine import ADAM, Mono, derive_for


def run(label, expected, **kw):
    try:
        d = derive_for(graph(), ADAM, **kw)
        got = f"{table(d)} issues={d.issues} given_inits={ {k: str(v) for k, v in d.given_inits.items()} }"
    except Exception as error:
        got = f"REFUSED {type(error).__name__}: {str(error)[:90]}"
    print(f"--- {label}\n  got:      {got}\n  expected: {expected}")


run("baseline", "fc2 sigma n^(-1/2)")
# F1: an init value that is neither "zero" nor a Mono is dropped (solve.py:5711, 5747)
run("F1 init={'fc2.weight': 'Zero'}", "refusal (unknown init value), or the zero init the user meant", init={"fc2.weight": "Zero"})
run("F1 init={'fc2.weight': 0.5}", "refusal (not a Mono)", init={"fc2.weight": 0.5})
# F2: an axis the graph does not have is dropped (solve.py:6586, 6543, 6902)
run("F2 init_independent_of=('width',)", "(reference) the request is honoured: Infeasible here", init_independent_of=("width",))
run("F2 init_independent_of=('widht',)", "refusal (no such axis); not the unconstrained rules", init_independent_of=("widht",))
# F3: a given init on an axis the graph lacks pins sigma at 1 on every real axis (solve.py:6545 `m.get(axis)`)
run("F3 init={'fc2.weight': Mono.of(widht=-1)}", "refusal (init names no scaling axis)", init={"fc2.weight": Mono.of(widht=-1)})
