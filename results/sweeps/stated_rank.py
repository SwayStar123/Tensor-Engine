import re, ast, glob, collections
R = 'results/pro_answers/'
files = {'V4.1': R + 'P156-engine-9ca8e43e5.txt', 'GDN': R + 'P157-gdn-engine.txt',
         'KDA': R + 'P157-kda-engine.txt', 'Llama': R + 'P157-llama-engine.txt'}
rel = collections.defaultdict(dict)
nparams = {}
for model, f in files.items():
    sec = None
    n = 0
    for line in open(f, encoding='utf8'):
        if line.startswith('==='):
            sec = line.split()[1]
            n = 0
            continue
        if line.startswith('stated:'):
            for s in ast.literal_eval(line[len('stated:'):].strip()):
                m = re.match(r"Stated\(name=(['\"])(.*?)\1, statement", s)
                rel[m.group(2) if m else s[:60]][f'{model}/{sec}'] = n * 7
            nparams[f'{model}/{sec}'] = n
            continue
        if sec and re.match(r'^[A-Za-z_][\w.]*\*?\s{2,}\S', line) and not line.startswith('param '):
            n += 1
grid = collections.Counter()
for f in glob.glob('tests/golden/derivation/*.txt'):
    for line in open(f, encoding='utf8'):
        m = re.match(r'\s*stated=(\[.*\])\s*$', line)
        if m:
            for s in set(ast.literal_eval(m.group(1))):
                grid[s] += 1
src = open('tensor_engine/assumptions.py', encoding='utf8').read()
const = {}
for m in re.finditer(r'^([A-Z_0-9]+) = Stated\(\s*(?:name=)?(["\'])(.+?)\2', src, re.M):
    const[m.group(3)] = m.group(1)
print('params per release section', nparams)
rows = []
for name in set(rel) | set(grid):
    r = rel.get(name, {})
    rows.append((sum(r.values()), grid.get(name, 0), name, const.get(name, '?'), sorted(r)))
rows.sort(key=lambda x: (-x[0], -x[1]))
print('rank | release coef-reads | grid sections | name | const | release sections')
for i, (t, g, name, c, r) in enumerate(rows, 1):
    print(i, t, g, repr(name), c, ' '.join(r))
