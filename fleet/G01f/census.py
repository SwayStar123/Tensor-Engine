import ast, sys, glob, collections
READ = {"output","damped_quantities","damping","shifted_quantities","covariant","homogeneity","entry","eps","memory_class","momentum_filter","second_moment_filter","step_scale_filter","step_bounds","zero_state_term","bias_corrected","second_moment_bias_corrected","keeps_second_moment","second_moment_sized","second_moment_entrywise","entrywise","linear","sign_type","gradient_free_step","step_size_fixed","normalises_after_filter","weight_relative","beta_domain","also_reads","matched_memory","keeps_sign","one_use_direction","step_form","separate_damping","filtered","monotonicity","plain_step"}
tot=collections.Counter(); rows=[]
for f in sorted(glob.glob("tensor_engine/*.py")):
    src=open(f).read(); tree=ast.parse(src)
    for c in tree.body:
        if not isinstance(c, ast.ClassDef): continue
        bases=[ast.unparse(b) for b in c.bases]
        if not any(b in ("Transform","Wrapper","Elementwise","Orthogonal","Kronecker","Rotated","Grafted") or "Transform" in b for b in bases) and c.name!="Transform": continue
        per=collections.Counter(); ex=0
        for n in c.body:
            names=[]
            if isinstance(n,(ast.FunctionDef,)): names=[n.name]
            elif isinstance(n,ast.Assign): names=[t.id for t in n.targets if isinstance(t,ast.Name)]
            elif isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name): names=[n.target.id]
            ln=n.end_lineno-(n.decorator_list[0].lineno if getattr(n,'decorator_list',None) else n.lineno)+1
            for nm in names:
                if nm in READ: per[nm]+=ln; tot[nm]+=ln
                if nm in("execute","moments","_execute"): ex+=ln
        rows.append((f.split('/')[-1],c.name,bases,c.end_lineno-c.lineno+1,sum(per.values()),ex,dict(per)))
for r in rows: print(r[0],r[1],r[2],"cls",r[3],"read",r[4],"exec",r[5]); print("   ",r[6])
print("TOTAL read lines",sum(r[4] for r in rows),"exec",sum(r[5] for r in rows),"class lines",sum(r[3] for r in rows))
print(tot.most_common())
