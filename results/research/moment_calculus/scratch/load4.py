import json,glob
R='results/research/moment_calculus/'
def load():
    cls={}
    for f in sorted(glob.glob(R+'scratch/cls_*.txt')):
        if f.endswith('cls_a.txt'): continue
        for l in open(f):
            p=l.rstrip('\n').split('|',5)
            assert len(p)==6,(f,p)
            assert p[0] not in cls
            cls[p[0]]=p
    return cls
