"""Do the single flips change the derivation at all? Stated names and solved scales (sigma, mu, grad) per flip."""
import sys, collections
exec(open("flip_enum.py").read().split("\nmain(sys.argv[1]")[0])
model = sys.argv[1]
d = base(model)
independent, init = d.derived_with
names = lambda dd: {str(getattr(s, "name", s)) for s in dd.stated}
scales = lambda dd: {p: (str(r.sigma), str(r.mu), str(getattr(r, "grad", None))) for p, r in dd.params.items()} if hasattr(dd, "params") else {}
n_abl = collections.Counter(":".join(l.split(":")[:2]) for l, _ in rules_data._ablations(d))
print(model, "single-knob ablations the engine enumerates:", sum(n_abl.values()), dict(n_abl))
for k in KNOBS:
    alt = alternative(d, k)
    if alt is None:
        continue
    try:
        dd = derive(d.source, replace(d.assumptions, **alt[1]), independent, init, ADAM)
    except Exception as e:
        print(alt[0], "raised", type(e).__name__); continue
    a, b = names(d), names(dd)
    sa, sb = scales(d), scales(dd)
    print(f"{alt[0]}: stated names -{sorted(a - b)[:4]} +{sorted(b - a)[:4]}; (sigma, mu) changed on {sum(1 for p in sa if sa[p][:2] != sb[p][:2])}, grad on {sum(1 for p in sa if sa[p][2] != sb[p][2])} of {len(sa)} parameters")
