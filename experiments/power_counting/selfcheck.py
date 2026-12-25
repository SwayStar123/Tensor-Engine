"""Regression for the calculus: one function spelled five ways gives one table, and every claim in it is proved."""
from balance import check, derive
from models import ACTS, OPTS, mlp

DIMS = {"h1": 1, "h2": 1, "d": 0}

for opt in OPTS:
    states = {}
    for act in ACTS:
        state, _, free = derive(mlp(act), OPTS[opt], DIMS)
        report = check(mlp(act), OPTS[opt], DIMS, state)
        assert not free, (act, opt, free)
        assert report["stable"] and all(report["kept"].values()) and all(report["onset"].values()), (act, opt, report)
        assert all(report["balanced"].values()), (act, opt, report["balanced"])
        assert all(site[-1] for site in report["sites"]), (act, opt, [s for s in report["sites"] if not s[-1]])
        states[act] = state
    assert len({tuple(sorted(s.items())) for s in states.values()}) == 1, (opt, states)
    print(opt, "  ".join(f"{v}={x}" for v, x in sorted(states["relu"].items())))
print("selfcheck passed")
