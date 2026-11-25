"""Compare the limit recursion's final Grams with finite-width means (check_grams.py outputs)."""
import sys, glob, torch
P, T = 32, 64
lim = torch.load(sys.argv[1])
fin = torch.load(sys.argv[2])          # (seeds, 2, T, T): primal, tangent
m, se = fin.mean(0), fin.std(0) / fin.shape[0] ** 0.5
blocks = {"primal HS": (0, slice(P, T), slice(0, P)), "tangent HS": (1, slice(P, T), slice(0, P)),
          "tangent SS": (1, slice(0, P), slice(0, P)), "tangent HH": (1, slice(P, T), slice(P, T))}
L = {"primal HS": lim[:T, :T][P:, :P], "tangent HS": lim[T:, T:][P:, :P], "tangent SS": lim[T:, T:][:P, :P],
     "tangent HH": lim[T:, T:][P:, P:]}
for name, (i, r, c) in blocks.items():
    d, s = m[i][r, c] - L[name], se[i][r, c]
    big = s > 0
    z = d[big] / s[big]
    print(f"{name}: sum limit {L[name].sum():.5f} finite {m[i][r, c].sum():.5f} +- {(fin[:, i][:, r, c].sum((1, 2)).std() / fin.shape[0] ** .5):.5f}"
          f" | entries rms z {z.pow(2).mean().sqrt():.3f} max|z| {z.abs().max():.2f} | max|d| {d.abs().max():.2e}")
hs = lim[T:, T:][P:, :P]
print("limit tangent HS row 15, cols 3..8:", [round(x, 5) for x in hs[15, 3:9].tolist()])
print("finite                           :", [round(x, 5) for x in m[1][P:, :P][15, 3:9].tolist()])
