import sys; pass
from common import *
import os
vocab=int(os.environ.get('VOCAB','256'))
for tie in (False,True):
    b=lambda width,depth,tie=tie: VLlama(width,depth,vocab,128,64,True,"silu",tie)
    traced,d,r,s=derive_rules(b,vocab,128,{"width":[256,512],"depth":[1,2]})
    print("TIE",tie)
    for k,v in sorted(d.crossovers.items()):
        for c in v: print(" ",k,c.claim,c.axis,str(c))
