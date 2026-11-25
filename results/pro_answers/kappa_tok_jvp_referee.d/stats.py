import sys, collections, math
d = collections.defaultdict(list)
for f in sys.argv[1:]:
    for line in open(f):
        if line.startswith("ROW 0.1"):
            p = line.split(); d[int(p[2])].append((float(p[4]), float(p[5])))
for v, rows in sorted(d.items()):
    n = len(rows); a = [r[0] for r in rows]; b = [r[1] for r in rows]
    ma = sum(a)/n; sa = math.sqrt(sum((x-ma)**2 for x in a)/(n-1))
    mb = sum(b)/n; sb = math.sqrt(sum((x-mb)**2 for x in b)/(n-1))
    print(f"V {v:3d} n {n:2d}  a mean {ma:+.3e} +- {sa/math.sqrt(n):.2e} (t {ma/(sa/math.sqrt(n)):+.2f})  sd {sa:.3e} sd*sqrt(V) {sa*math.sqrt(v):.2e} | b mean {mb:+.2e} +- {sb/math.sqrt(n):.1e} sd {sb:.2e}")
