"""Regression for the calculus: one function spelled five ways gives one table, and every claim in it is proved."""
from balance import check, derive
from models import ACTS, OPTS, mlp

DIMS = {"h1": 1, "h2": 1, "d": 0}
SQUARES = {"z**2", "z*z", "|z|**2"}

for opt in OPTS:
    states = {}
    for act in ACTS:
        state, _, free = derive(mlp(act), OPTS[opt], DIMS)
        report = check(mlp(act), OPTS[opt], DIMS, state)
        assert not free, (act, opt, free)
        for verdict in ("stable", "maximal"):
            assert report[verdict], (act, opt, verdict)
        for verdict in ("kept", "onset", "balanced"):
            assert all(report[verdict].values()), (act, opt, verdict, report[verdict])
        grounds = [site[-1] for site in report["sites"]]
        assert all(grounds) and not any("overlap" in g for g in grounds), (act, opt, report["sites"])
        assert (act in SQUARES or opt == "adam as written") == bool(report["premises"]), (act, opt, report["premises"])
        states[act] = state
    assert len({tuple(sorted(s.items())) for s in states.values()}) == 1, (opt, states)
    print(opt, "  ".join(f"{v}={x}" for v, x in sorted(states["relu"].items())))
print("selfcheck passed")
