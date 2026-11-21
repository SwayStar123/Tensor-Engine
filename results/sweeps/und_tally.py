import re, glob, collections, os
und = collections.Counter(); files = collections.defaultdict(set); secs=collections.defaultdict(set)
cols = collections.Counter()
for f in sorted(glob.glob('tests/golden/derivation/*.txt')):
    name = os.path.basename(f)[:-4]; sec=None
    for line in open(f, encoding='utf8'):
        if line.startswith('==='): sec=line.strip('= \n')
        i = 0
        while True:
            j = line.find('undetermined (', i)
            if j < 0: break
            k = j + len('undetermined ('); d = 1; s = k
            while d and k < len(line):
                d += {'(':1, ')':-1}.get(line[k], 0); k += 1
            r = re.sub(r'\b\d+\b', 'N', line[s:k-1])
            r = re.sub(r"'[^']*'", "'X'", r)
            und[r] += 1; files[r].add(name); secs[r].add(sec); i = k
for r, c in und.most_common(): print(c, len(secs[r]), 'secs', sorted(files[r])[:6], '\n   ', r[:400])
