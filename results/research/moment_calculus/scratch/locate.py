import re,glob,json,os,sys
root='/home/user/Tensor-Engine/formal/TensorEngine'
files=glob.glob(root+'/Proofs/**/*.lean',recursive=True)+glob.glob(root+'/Rules/**/*.lean',recursive=True)
decl=re.compile(r'^(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+|noncomputable\s+)*(theorem|lemma|def|abbrev|instance|structure|inductive|namespace|end|section|open|variable|axiom|example|macro|syntax|notation|attribute|set_option|local|class|/--|/-!|@\[)')
idx={}
for f in files:
    L=open(f,encoding='utf8').read().split('\n')
    starts=[i for i,l in enumerate(L) if decl.match(l)]
    for i,l in enumerate(L):
        m=re.match(r'^(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+|noncomputable\s+)*(theorem|lemma)\s+([^\s:({\[]+)',l)
        if m:
            nxt=next((s for s in starts if s>i),len(L))
            # trim trailing blanks/doc comment lines belonging to next decl
            end=nxt
            while end>i+1 and (L[end-1].strip()=='' ): end-=1
            idx.setdefault(m.group(2),[]).append((f,i+1,end))
json.dump(idx,open('/tmp/claude-0/s/880879163064/scratchpad/idx.json','w'))
print(len(idx),len(files))
