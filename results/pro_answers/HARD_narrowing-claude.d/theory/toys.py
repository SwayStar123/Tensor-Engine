"""Exact toy checks of the theorems in THEORY.md (random LPs; separating examples; the two hardness reductions)."""
import itertools, random
from fractions import Fraction as Fr
import lexlp, staged
from witness import Omega
lp = lexlp.lp
random.seed(7)

def feasible(rows, n):
    return lp.Polyhedron(rows, n).maximize({}).status == "optimal"

def tight_face_nonempty(rows, n, duals):
    splus = sorted({r for d in duals for r in d})
    return feasible(rows + [({i: -c for i, c in rows[r][0].items()}, -rows[r][1]) for r in splus], n)

# ---- T1: cell theorem.  T_Lambda(theta) nonempty  <=>  the dual-system forms equal the true lex values at theta
def random_lp(n=4, m=7, G=2):
    rows = [({i: Fr(random.randint(-2, 2)) for i in random.sample(range(n), random.randint(1, 3))}, Fr(random.randint(0, 4)))
            for _ in range(m)]
    rows = [(dict((i, c) for i, c in f.items() if c), b) for f, b in rows]
    rows = [r for r in rows if r[0]]
    rows += [({i: Fr(s)}, Fr(6)) for i in range(n) for s in (1, -1)]
    shifts = {g: {r: Fr(random.randint(-2, 2)) for r in random.sample(range(len(rows) - 2 * n), 3)} for g in range(G)}
    order = random.sample(range(n), random.randint(2, 3))
    return rows, shifts, order

def t1(trials=300):
    agree = both = 0
    for _ in range(trials):
        n = 4
        rows, shifts, order = random_lp(n)
        st, vals, duals, pt = lexlp.lex_solve(rows, n, order)
        if st != "optimal":
            continue
        forms = lexlp.value_forms(rows, order, duals, shifts)
        for _ in range(6):
            theta = {g: Fr(random.randint(-4, 4), 4) for g in shifts}
            sr = staged.shifted_rows(rows, shifts, theta)
            st2, vals2, _, _ = lexlp.lex_solve(sr, n, order)
            pred = [c + sum(cf[g] * theta[g] for g in theta) for c, cf in forms]
            in_cell = tight_face_nonempty(sr, n, duals)
            same = st2 == "optimal" and vals2 == pred
            assert in_cell == same, (rows, shifts, order, theta, in_cell, st2, vals2, pred)
            agree += 1
            both += in_cell
    print(f"T1 cell theorem: {agree} (LP, theta) pairs, iff held in all; {both} inside the cell, {agree - both} outside")

# ---- T2: interior-point rule on segments (G = 1): if the lex values are affine on [l,u], the dual system of the midpoint
#          is valid on the whole segment
def t2(trials=400):
    affine_cases = checked = 0
    for _ in range(trials):
        n = 4
        rows, shifts, order = random_lp(n, G=1)
        pts = [Fr(k, 2) for k in range(-2, 3)]           # -1 .. 1
        sols = [lexlp.lex_solve(staged.shifted_rows(rows, shifts, {0: t}), n, order) for t in pts]
        if any(s[0] != "optimal" for s in sols):
            continue
        checked += 1
        vals = [s[1] for s in sols]
        collinear = all(vals[i][k] - vals[i - 1][k] == vals[1][k] - vals[0][k] for k in range(len(order)) for i in range(1, 5))
        forms = lexlp.value_forms(rows, order, sols[2][2], shifts)
        valid = all([c + cf[0] * t for c, cf in forms] == v for t, v in zip(pts, vals))
        if collinear:
            affine_cases += 1
            assert valid, (rows, shifts, order)
            assert all(tight_face_nonempty(staged.shifted_rows(rows, shifts, {0: t}), n, sols[2][2]) for t in pts)
    print(f"T2 interior-point rule: {checked} segments, {affine_cases} with collinear values at 5 points; midpoint duals valid on all of those")

# ---- separating examples (single leaf), via the staged tests
def run(rows, n, order, shifts, box, lift, K=None):
    out = staged.staged(rows, n, order, [], shifts, box, K or len(order), lift)
    return ["FAIL" if o is None else (staged.show(o[1]) if o[0] == "affine" else "lifted") for o in out]

def separations():
    one = Fr(1)
    # (i) basis test fails, AW succeeds: lex (x), rows x<=0, y<=theta, y<=0; theta in [-1,1]
    rows = [({0: one}, Fr(0)), ({1: one}, Fr(0)), ({1: one}, Fr(0))]
    shifts = {"a": {1: one}}
    box = {"a": (Fr(-1), Fr(1))}
    print("sep(i)  AW on field x (order (x)):", run(rows, 2, [0], shifts, box, False))
    for J in ((0, 1), (0, 2)):
        # basis point x_J(theta): x = 0, y = theta (J=(0,1)) or y = 0 (J=(0,2)); feasibility over the box
        y = (Fr(0), one) if J == (0, 1) else (Fr(0), Fr(0))
        worst = max(max(y[0] + y[1] * t - (t if r == 1 else 0) for t in (Fr(-1), Fr(1))) for r in (1, 2))
        print(f"        basis {J}: worst row violation over the box = {worst} (>0: leaves its critical region)")
    # (ii) AW fails, L succeeds: lex (x,y), x<=a, x<=b, y<=0
    rows = [({0: one}, Fr(0)), ({0: one}, Fr(0)), ({1: one}, Fr(0)), ({0: -one}, Fr(5))]
    shifts = {"a": {0: one}, "b": {1: one}}
    box = {"a": (Fr(-1), Fr(1)), "b": (Fr(-1), Fr(1))}
    print("sep(ii) AW:", run(rows, 2, [0, 1], shifts, box, False), " L:", run(rows, 2, [0, 1], shifts, box, True))
    # (iii) L fails, exact invariant: x=min(t,0), y=min(-t,0), z <= 1 - t + x - y  (z == 1 for every t)
    rows = [({0: one}, Fr(0)), ({0: one}, Fr(0)), ({1: one}, Fr(0)), ({1: one}, Fr(0)), ({2: one, 0: -one, 1: one}, Fr(1))]
    shifts = {"t": {0: one, 2: -one, 4: -one}}
    box = {"t": (Fr(-1), Fr(1))}
    truth = {t: lexlp.lex_solve(staged.shifted_rows(rows, shifts, {"t": t}), 3, [0, 1, 2])[1] for t in (Fr(k, 4) for k in range(-4, 5))}
    print("sep(iii) L:", run(rows, 3, [0, 1, 2], shifts, box, True), " exact z over 9 grid points:", sorted({str(v[2]) for v in truth.values()}),
          " x:", [str(truth[t][0]) for t in (Fr(-1), Fr(0), Fr(1))])
    # (iv) affine-selection gap: fibre over the square is the tetrahedron conv{(0,0;0),(1,1;0),(1,0;1),(0,1;1)}, lex (y), y<=0
    # facets of the tetrahedron in (a,b,x): x<=a+b, x<=2-a-b, x>=a-b, x>=b-a
    rows = [({0: one}, Fr(0)), ({0: one}, Fr(2)), ({0: -one}, Fr(0)), ({0: -one}, Fr(0)), ({1: one}, Fr(0))]
    shifts = {"a": {0: one, 1: -one, 2: -one, 3: one}, "b": {0: one, 1: -one, 2: one, 3: -one}}
    box = {"a": (Fr(0), Fr(1)), "b": (Fr(0), Fr(1))}
    vals = {(a, b): lexlp.lex_solve(staged.shifted_rows(rows, shifts, {"a": a, "b": b}), 2, [1])[0:2]
            for a in (Fr(0), Fr(1, 3), Fr(1)) for b in (Fr(0), Fr(1, 2), Fr(1))}
    print("sep(iv) every grid world feasible with y = 0:", all(v[0] == "optimal" and v[1] == [0] for v in vals.values()),
          " AW:", run(rows, 2, [1], shifts, box, False), " L:", run(rows, 2, [1], shifts, box, True))

# ---- H1: PARTITION -> first-field invariance on a non-nested box (single leaf, always feasible)
def partition_lp(a):
    G = len(a)
    eps = Fr(1, 2 * sum(abs(x) for x in a))
    # variables: y=0, mu=1, z_i = 2+i.  rows: y<=0; sum z + y <= G-eps; -z_i - a_i mu <= -theta_i; -z_i + a_i mu <= theta_i
    rows = [({0: Fr(1)}, Fr(0)), ({0: Fr(1), **{2 + i: Fr(1) for i in range(G)}}, G - eps)]
    shifts = {}
    for i, ai in enumerate(a):
        rows.append(({2 + i: Fr(-1), 1: Fr(-ai)}, Fr(0)))
        rows.append(({2 + i: Fr(-1), 1: Fr(ai)}, Fr(0)))
        shifts[i] = {len(rows) - 2: Fr(-1), len(rows) - 1: Fr(1)}
    return rows, shifts, 2 + G

def h1():
    for a in ([1, 2, 3], [1, 1, 3], [2, 3, 5, 4], [1, 2, 4, 9], [3, 1, 1, 2, 3], [1, 1, 1, 1, 7]):
        rows, shifts, n = partition_lp(a)
        has = any(sum(s * x for s, x in zip(sg, a)) == 0 for sg in itertools.product((1, -1), repeat=len(a)))
        vals = set()
        for sg in itertools.product((Fr(1), Fr(-1)), repeat=len(a)):        # y* is concave in theta: its minimum over the box is at a vertex
            st, v, _, _ = lexlp.lex_solve(staged.shifted_rows(rows, shifts, dict(enumerate(sg))), n, [0])
            vals.add(v[0])
        nominal = lexlp.lex_solve(rows, n, [0])[1][0]
        invariant = vals == {nominal}
        assert invariant == (not has), (a, vals)
        print(f"H1 a={a}: partition exists={has}; first field over the 2^G corners: {sorted(map(str, vals))} -> invariant={invariant}")

# ---- H2: 3-SAT -> later-field invariance, G = 1, nested, via the tent-map chain
def tent(x):
    return 2 * x if x <= Fr(1, 2) else 2 - 2 * x

def clamp_bit(x):
    return max(Fr(0), min(Fr(1), 8 * x - Fr(7, 2)))

def theta_of(assign):
    y = Fr(2, 3)
    for bit in reversed(assign):
        y = 1 - y / 2            # second symbol R
        y = 1 - y / 2 if bit else y / 2
    return y

def sat_field(theta, N, clauses, M=3):
    g, x = [], theta
    for _ in range(N):
        g.append(clamp_bit(x))
        x = tent(tent(x))
    c = [min(Fr(1), sum(g[abs(l) - 1] if l > 0 else 1 - g[abs(l) - 1] for l in cl)) for cl in clauses]
    p = [min(v, 1 - v) for v in g]
    return min(Fr(0), len(clauses) - Fr(1, 2) - sum(c) + M * sum(p))

def sat_lp(N, clauses, M=3):
    """The lex LP whose last stage is sat_field(theta): one nested group (the row tau_0 <= theta)."""
    rows, order, names = [], [], []
    def var(name):
        names.append(name)
        return len(names) - 1
    def stage(name, uppers):         # v = min over uppers of (const + form): rows v - form <= const, then maximise v
        v = var(name)
        for const, form in uppers:
            f = {v: Fr(1)}
            for i, c in form.items():
                f[i] = f.get(i, Fr(0)) - c
            rows.append((f, Fr(const)))
        order.append(v)
        return v
    tau = stage("tau0", [(0, {})])              # row 0: tau0 <= theta   (the only parameter-dependent row)
    gs = []
    for i in range(N):
        h = stage(f"h{i}", [(1, {}), (Fr(-7, 2), {tau: Fr(8)})])
        nn = stage(f"n{i}", [(0, {}), (0, {h: Fr(1)})])
        gs.append({h: Fr(1), nn: Fr(-1)})        # g_i = h - min(h, 0)
        for _ in range(2):
            tau = stage(f"tau", [(0, {tau: Fr(2)}), (2, {tau: Fr(-2)})])
    ps = [stage(f"p{i}", [(0, g), (1, {k: -c for k, c in g.items()})]) for i, g in enumerate(gs)]
    cs = []
    for j, cl in enumerate(clauses):
        const, form = Fr(0), {}
        for l in cl:
            s = 1 if l > 0 else -1
            const += 0 if l > 0 else 1
            for k, c in gs[abs(l) - 1].items():
                form[k] = form.get(k, Fr(0)) + s * c
        cs.append(stage(f"c{j}", [(1, {}), (const, form)]))
    form = {c: Fr(-1) for c in cs}
    form.update({p: Fr(M) for p in ps})
    f = stage("f", [(0, {}), (len(clauses) - Fr(1, 2), form)])
    return rows, order, len(names)

def h2():
    N = 3
    for assign in itertools.product((0, 1), repeat=N):
        th = theta_of(assign)
        x, bits = th, []
        for _ in range(N):
            bits.append(clamp_bit(x))
            x = tent(tent(x))
        assert tuple(bits) == assign, (assign, bits)
    print("H2 tent-chain decoding: every assignment of 3 variables is realised exactly by some theta in [0,1]")
    unsat = [c for c in itertools.product((1, -1), repeat=3)]
    unsat = [tuple(s * (i + 1) for i, s in enumerate(c)) for c in unsat]         # all 8 sign patterns: unsatisfiable
    sat = unsat[1:]                                                             # drop one clause: satisfiable (by all-false... )
    for label, clauses in (("unsat (all 8 clauses)", unsat), ("sat (7 clauses)", unsat[:-1])):
        grid = [Fr(k, 2 ** 11) for k in range(2 ** 11 + 1)] + [theta_of(a) for a in itertools.product((0, 1), repeat=N)]
        vals = {sat_field(t, N, clauses) for t in grid}
        rows, order, n = sat_lp(N, clauses)
        check = [Fr(0), Fr(1, 2), Fr(1, 3), Fr(5, 7)] + [theta_of(a) for a in itertools.product((0, 1), repeat=N)]
        for t in check:
            st, v, _, _ = lexlp.lex_solve([(f, b + (t if r == 0 else 0)) for r, (f, b) in enumerate(rows)], n, order)
            assert st == "optimal" and v[-1] == sat_field(t, N, clauses), (t, v[-1], sat_field(t, N, clauses))
        print(f"H2 {label}: field values over 2049 grid points + the 8 code points: {sorted(map(str, vals))};"
              f" lex LP ({len(rows)} rows, {len(order)} stages) equals the formula at {len(check)} points")

if __name__ == "__main__":
    t1()
    t2()
    separations()
    h1()
    h2()
