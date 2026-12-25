"""Audit-only differential check (not an engine test): Envelope/Mono arithmetic against pointwise evaluation on rays."""
import random
from fractions import Fraction as F
from itertools import product
from tensor_engine.exponents import Mono, Envelope, mono_max, mono_min, witness, is_mono, normal

random.seed(int(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 0)
AXES = ["a", "b", "c"]
VALS = [F(-2), F(-1), F(-1, 2), F(0), F(0), F(1, 2), F(1), F(2)]
RAYS = [dict(zip(AXES, r)) for r in product([F(0), F(1), F(2), F(5), F(1, 3)], repeat=3) if any(r)]

def mono():
    return Mono.from_dict({a: random.choice(VALS) for a in AXES})

def scale(depth=2):
    if depth == 0 or random.random() < 0.3:
        return mono()
    x, y = scale(depth - 1), scale(depth - 1)
    op = random.choice(["max", "min", "add", "neg", "sub", "mul"])
    if op == "max": return x.max(y)
    if op == "min": return x.min(y)
    if op == "add": return x + y
    if op == "sub": return x - y
    if op == "neg": return -x
    return x * random.choice([F(-2), F(-1, 2), F(1, 3), F(3)])

bad = 0
for trial in range(4000):
    x, y = scale(), scale()
    k = random.choice([F(-3), F(-1, 2), F(0), F(1, 2), F(2)])
    checks = {
        "max": (x.max(y), lambda r: max(x.at(r), y.at(r))),
        "min": (x.min(y), lambda r: min(x.at(r), y.at(r))),
        "add": (x + y, lambda r: x.at(r) + y.at(r)),
        "sub": (x - y, lambda r: x.at(r) - y.at(r)),
        "neg": (-x, lambda r: -x.at(r)),
        "mul": (x * k, lambda r: k * x.at(r)),
    }
    for name, (got, want) in checks.items():
        for r in RAYS:
            if got.at(r) != want(r):
                bad += 1
                print(f"{name}: x={x} y={y} k={k} ray={r} got {got.at(r)} expected {want(r)}")
                break
    le = x.le(y)
    pointwise = all(x.at(r) <= y.at(r) for r in RAYS)
    if le and not pointwise:
        bad += 1
        print(f"le: {x} <= {y} got True, expected False (a sampled ray violates it)")
    w = witness(x, y)
    if (w is None) != le or (w is not None and not x.at(w) > y.at(w)):
        bad += 1
        print(f"witness: x={x} y={y} le={le} witness={w}")
    if not le and pointwise and w is None:
        bad += 1
    eq = x == y
    same = x.le(y) and y.le(x)
    if eq != same and not (same and is_mono(x) != is_mono(y)):
        bad += 1
        print(f"eq: {x} == {y} got {eq} expected {same}")
    if same and is_mono(x) != is_mono(y):
        bad += 1
        print(f"form: equal scales, one Mono one Envelope: {x!r} {y!r}")
    if eq and hash(x) != hash(y):
        bad += 1
        print(f"hash: equal {x} {y} hash differently")
print("mismatches:", bad)
