import json, re, sys, os, subprocess, collections
sys.path.insert(0, '.')
from tensor_engine import claims
exec(open('results/research/moment_calculus/scratch/cls2.py').read())
data = json.load(open('results/research/moment_calculus/slice2.json'))
LEAN = 'formal/TensorEngine'
files = subprocess.check_output(['git','ls-files','formal/TensorEngine'],text=True).split()
files = [f for f in files if f.endswith('.lean') and '/Axioms/' not in f]
DECL = re.compile(r'^(theorem|lemma|def|private|noncomputable|instance|abbrev|structure|namespace|end |end$|section|open |/--|@\[|set_option|variable|inductive|example|macro|syntax|attribute|local |protected|alias|class|axiom|opaque|#|universe|mutual|import)')
cache = {}
def lines(f):
    if f not in cache: cache[f] = open(f, encoding='utf8').read().split('\n')
    return cache[f]
# index theorem names -> (file, line)
idx = collections.defaultdict(list)
pat = re.compile(r'^(?:private\s+|protected\s+|noncomputable\s+)*(?:theorem|lemma)\s+([A-Za-z0-9_.\']+)')
for f in files:
    for n, l in enumerate(lines(f), 1):
        m = pat.match(l)
        if m: idx[m.group(1).split('.')[-1]].append((f, n))
def span(f, n):
    L = lines(f); end = len(L)
    for k in range(n, len(L)):   # k is 0-based index of line n+1
        if DECL.match(L[k]):
            end = k; break
    # strip trailing blanks
    while end > n and L[end-1].strip() == '': end -= 1
    return n, end
gen = {}
rows = []
for i, c in enumerate(data):
    name, area = c['name'], c['area']
    cl = [x for x in claims.AREAS[area].CLAIMS if x.name == name][0]
    ths = cl.theorems()
    out = []
    for t in ths:
        locs = idx.get(t, [])
        if not locs: out.append((t, None)); continue
        f, n = locs[0]; a, b = span(f, n)
        out.append((t, (f.replace('formal/TensorEngine/',''), a, b)))
    main = out[0][1]
    other = [(t, v) for t, v in out[1:]]
    rows.append((i, name, area, main, other))
json.dump(rows, open('results/research/moment_calculus/scratch/spans2.json','w'))
miss = [r for r in rows if r[3] is None]
print(len(rows), 'missing main', len(miss), [r[1] for r in miss][:30])
