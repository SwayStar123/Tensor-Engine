"""Engine rows (engine_check.py rows) against the limit (engine_check.py limit), per replica and in the mean.
Engine per replica and virtual width: Richardson in the step, (4 X_(h/2) - X_h) / 3; its 1/V extrapolation over
V/2, V, 2V as `tp.kappa._particle` reads it: X_2V - bias, bias = d1 - (d0 - 2 d1) / 3."""
import sys, torch
HERE = "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d"
eng = torch.load(sys.argv[1])
lim = {r: (a, b, ids) for r, a, b, ids in torch.load(sys.argv[2])}
rows, V = eng["rows"], sorted({v for v, _ in eng["rows"]})
reps = sorted({r for _, r in rows if all((v, r) in rows for v in V)})
def rich(row, j):
    return (4 * row[2 + j] - row[j]) / 3
out = []
for r in reps:
    e = [[rich(rows[v, r], j) for j in (0, 1)] for v in V]
    ext = [e[2][j] - ((e[1][j] - e[2][j]) - ((e[0][j] - e[1][j]) - 2 * (e[1][j] - e[2][j])) / 3) for j in (0, 1)]
    a, b, ids = lim[r]
    out.append([a, b, *e[2], *ext])
    print(f"replica {r:2d} ids {ids}: limit a {a:.5g} b {b:.5g} | engine 2V a {e[2][0]:.5g} b {e[2][1]:.5g}"
          f" | V-extrap a {ext[0]:.5g} b {ext[1]:.5g} | V/2,V,2V a {[round(x[0], 5) for x in e]}")
x = torch.tensor(out, dtype=torch.float64)
m, se = x.mean(0), x.std(0) / len(x) ** 0.5
d = x[:, 2:4] - x[:, :2]
dx = x[:, 4:6] - x[:, :2]
print(f"means over {len(x)}: limit a {m[0]:.5g} b {m[1]:.5g}; engine 2V a {m[2]:.5g} +- {se[2]:.2g} b {m[3]:.5g} +- {se[3]:.2g};"
      f" V-extrap a {m[4]:.5g} +- {se[4]:.2g} b {m[5]:.5g} +- {se[5]:.2g}")
print(f"paired engine 2V - limit: a {d[:, 0].mean():.3g} +- {d[:, 0].std() / len(d) ** .5:.2g} ({d[:, 0].mean() / m[0]:+.2%}),"
      f" b {d[:, 1].mean():.3g} +- {d[:, 1].std() / len(d) ** .5:.2g} ({d[:, 1].mean() / m[1]:+.2%})")
print(f"paired V-extrap - limit: a {dx[:, 0].mean():.3g} +- {dx[:, 0].std() / len(d) ** .5:.2g} ({dx[:, 0].mean() / m[0]:+.2%}),"
      f" b {dx[:, 1].mean():.3g} +- {dx[:, 1].std() / len(d) ** .5:.2g} ({dx[:, 1].mean() / m[1]:+.2%})")
print(f"kappa: limit {m[1] / m[0]:.5g}, engine 2V {m[3] / m[2]:.5g}, V-extrap {m[5] / m[4]:.5g}")
