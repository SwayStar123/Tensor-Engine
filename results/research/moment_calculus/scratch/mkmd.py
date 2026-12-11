import json,collections
S='/tmp/claude-0/s/880879163064/scratchpad/'
OUT='/home/user/Tensor-Engine/results/research/moment_calculus/'
rows=json.load(open(S+'rows.json'));ast=json.load(open(S+'areastats.json'))
kn={'G1':'POLY-GAUSS','G2':'NONLIN-GAUSS','G3':'PAIR-GAUSS','G4':'STEIN','G5':'GAUSS-STRUCT','N1':'NUMERIC','D1':'DIST-FREE','P1':'POINTWISE','A1':'ASYMPTOTIC','R1':'RECURSION','S1':'META','X1':'OTHER'}
procs=['WICK','HALFLINE','STEIN','PAIRKERNEL','QUAD','DISTFREE-SOS','POINTWISE-RCF','none']
o=[]
o.append('# Census 1: slice1.json (356 claims, 30 areas)\n')
o.append('Method: each claim read (Lean Prop + statement) and classified by hand in a scratch file; the TSV is generated from it. Proof spans come from `grep`ping `theorem <name>_identity_holds` under `formal/TensorEngine/Proofs/` and `Rules/` (script `scratch/locate.py`: span = theorem line to the line before the next top-level declaration; every claim has exactly one match, none unlocated). Area totals: `wc -l` over `Proofs/<proof_module>.lean` plus `Proofs/<proof_module>/**/*.lean` (module from `tensor_engine.claims.proof_stem`/`LEAN_PROOF`; all slice1 claims are in the default library) and `wc -l tensor_engine/claims/<module>.py`. All numbers MEASURED unless marked (estimate).\n')
o.append('Conventions (mine, judgment): MOMENT_DECIDABLE=YES only if the whole Lean statement is a moment statement the named procedure decides; PART = some conjunct is, the rest is structural/pointwise/needs symbolic-dimension algebra (`symN`: sums over `Fin n` with symbolic n) or a non-moment conjunct (integrability, law equality); pure deterministic claims (P1) have no expectation, so they are NO, but when real-closed-field arithmetic would decide them I give PROCEDURE=POINTWISE-RCF (separate column in the counts, because it is not a moment procedure). `none` = no procedure in the taxonomy list.\n')
tot=len(rows)
o.append('## Headline (MEASURED from the TSV)\n')
c=collections.Counter(r['md'] for r in rows)
o.append(f"- {tot} claims: MOMENT_DECIDABLE YES {c['YES']}, PART {c['PART']}, NO {c['NO']}. YES+PART = {c['YES']+c['PART']} ({100*(c['YES']+c['PART'])/tot:.0f}%).")
o.append(f"- The {c['YES']} YES split by procedure: {', '.join(f'{p} {n}' for p,n in collections.Counter(r['proc'] for r in rows if r['md']=='YES').most_common())}; no YES needs HALFLINE, STEIN or QUAD. The slice is not Gaussian-expectation territory: it is dominated by program-limit theorems (A1: {sum(1 for r in rows if r['kind']=='A1')}), deterministic claims (P1) and witnesses/meta (S1).")
o.append("- The decidable part is mostly distribution-free (D1, DISTFREE-SOS: second/fourth-moment schemas, Paley-Zygmund/reverse-Markov) and Gaussian polynomial moments (WICK).")
o.append("- Bespoke proof cost is tiny in the identity theorem itself (median 3 lines; most wrap shared helpers/engines), so per-claim spans understate cost; the area totals below carry the real size (estimate of attribution not attempted).\n")
o.append('## 1. Per KIND\n')
o.append('| KIND | name | n | YES | PART | NO | WICK | HALFLINE | STEIN | PAIRKERNEL | QUAD | DISTFREE-SOS | POINTWISE-RCF | none |')
o.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for k in ['G1','G2','G3','G4','G5','N1','D1','P1','A1','R1','S1','X1']:
    m=[r for r in rows if r['kind']==k]
    if not m: o.append(f'| {k} | {kn[k]} | 0 |  |  |  |  |  |  |  |  |  |  |  |'); continue
    cm=collections.Counter(r['md'] for r in m);cp=collections.Counter(r['proc'] for r in m)
    o.append(f"| {k} | {kn[k]} | {len(m)} | {cm['YES']} | {cm['PART']} | {cm['NO']} | "+' | '.join(str(cp[p]) for p in ['WICK','HALFLINE','STEIN','PAIRKERNEL','QUAD','DISTFREE-SOS','POINTWISE-RCF','none'])+' |')
cp=collections.Counter(r['proc'] for r in rows)
o.append(f"| all | | {tot} | {c['YES']} | {c['PART']} | {c['NO']} | "+' | '.join(str(cp[p]) for p in procs)+' |')
o.append('\nPROCEDURE column counts the smallest procedure for the decidable part (YES/PART) and, for P1, the RCF procedure that would decide the pointwise claim; `none` = nothing in the list applies (A1/R1/S1/G5 mostly).')
o.append(f"Secondary kinds appear in the TSV (`secondary` column). Taxonomy gaps found: (a) claims about ratios of Gaussians (RMS-norm of a Gaussian vector, gaussian_rms_direction_moment, #141; inverse chi^2 in attention_query_backward_energy_upper, #147) need a sphere-law / Gamma schema that is not in the PROCEDURE list (marked PART, none); (b) Poincare/Lipschitz-class Gaussian inequalities (3 claims) are universal over function classes (G5/G4, NO).\n")
o.append('## 2. Per AREA\n')
o.append('Proof lines = whole area proof directory (Proofs/<Area>.lean + Proofs/<Area>/**); Py = tensor_engine/claims/<module>.py; `id` = sum of identity-theorem span lines of the slice claims; YES/PART from the TSV.\n')
o.append('| area | claims | dominant kinds | Py lines | proof lines (area total, #files) | identity-theorem lines (sum) | YES | PART |')
o.append('|---|---|---|---|---|---|---|---|')
by=collections.OrderedDict()
for r in rows: by.setdefault(r['area'],[]).append(r)
tpy=tpl=0
for a,m in by.items():
    ck=collections.Counter(r['kind'] for r in m).most_common(3)
    dom=', '.join(f'{k} {n}' for k,n in ck)
    s=ast[a];cm=collections.Counter(r['md'] for r in m)
    tpy+=s['py'];tpl+=s['proof_lines']
    o.append(f"| {a} | {len(m)} | {dom} | {s['py']} | {s['proof_lines']} ({s['proof_files']}) | {sum(r['n'] for r in m)} | {cm['YES']} | {cm['PART']} |")
o.append(f"| total | {tot} | | {tpy} | {tpl} | {sum(r['n'] for r in rows)} | {c['YES']} | {c['PART']} |")
AC=', '.join(f'{a} {n}' for a,n in collections.Counter(r['area'] for r in rows if r['md']!='NO').most_common())
o.append('\nYES+PART by area: '+AC+' (all other areas have none). Whole-area proof sizes are not made decidable by a few decidable claims (e.g. Positivity 1571 proof lines, CLT 9408); the cost attributable to decidable claims is the family figure in section 5.\n')
o.append('## 3. TSV\n')
o.append('`results/research/moment_calculus/census1.tsv` (header + 356 rows; columns: name, area, KIND, secondary, MOMENT_DECIDABLE, PROCEDURE, proof_file:line_span, proof_lines, reason<=15 words). Proof file paths are relative to `formal/TensorEngine/`.\n')
json.dump(rows,open(S+'rows.json','w'))
open(S+'md_head.md','w').write('\n'.join(o))
print('\n'.join(o)[:200])
