import json, sys, ast
S="/tmp/claude-0/s/943237033053/scratchpad/out/"
from routes import NAMES
for n in NAMES:
    f=json.loads(open(S+f"cold_{n}.json").read().splitlines()[-1]); r=f["derive_route"]
    print("#####",n, f["_timing"])
    print(" table rows same set:", sorted(f["table"].splitlines())==sorted(f["json_table"].splitlines()), "order same:", list(f["rules"])==list(f["json_rules"]))
    a=set(f["stated"].splitlines()); b=set(f["json_stated"].splitlines())
    print(" json_stated extra:", sorted(x.split(":")[0] for x in b-a), "missing:", sorted(x.split(":")[0] for x in a-b))
    ra={s for v in f["rule_assumes"].values() for s in v}
    print(" n d.stated reprs", len(f["stated_order"]), "n union rule.assumes", len(ra), "assumes not in d.stated:", len(ra-set(f["stated_order"])), "d.stated not in any rule.assumes:", len(set(f["stated_order"])-ra))
    a=set(f["stated"].splitlines()); b=set(r["stated"].splitlines())
    print(" derive: only derive_for:", len(a-b), "only derive:", sorted(x.split(":")[0] for x in b-a))
    print(" derive premises equal:", f["premises"]==r["premises"])
    s=f.get("setup")
    if s:
        keys=("lr","eps","betas","weight_decay")
        g={x["name"]:x for x in s["groups"]}
        for other in ("stock_groups","generated_groups"):
            o=s.get(other)
            if isinstance(o,str): print(" ",other,o[:300]); continue
            o={x["name"]:x for x in o}
            bad=[(k,c,g[k].get(c),o[k].get(c)) for k in g for c in keys if k not in o or g[k].get(c)!=o[k].get(c)]
            print(" ",other,"names equal",set(g)==set(o),"value diffs",bad[:4])
        print("  init==generated_init:", s["init"]==s.get("generated_init"), s["init"][:150], "|", s.get("generated_init","")[:150])
        print("  gen stated lines", len(s.get("generated_stated","").splitlines()), "d.stated lines", len(f["stated"].splitlines()), "only gen:", sorted(x.split(":")[0] for x in set(s.get("generated_stated","").splitlines())-set(f["stated"].splitlines()))[:5])
