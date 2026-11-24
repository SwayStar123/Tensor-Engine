"""Table of every run's phases from the *.log files (RESULT line or the phase marks of a killed run)."""
import ast, glob, json, re
rows = []
for f in sorted(glob.glob("*.log")):
    marks = [ast.literal_eval(m) for m in re.findall(r"^\[\s*[\d.]+s\] (\{.*\})$", open(f).read(), re.M)]
    res = re.search(r"^RESULT (.*)$", open(f).read(), re.M)
    res = json.loads(res.group(1)) if res else {}
    ph = {}
    fw = []
    for m in marks:
        if m["phase"] == "forward(step=1)":
            fw.append(m["seconds"])
        else:
            ph.setdefault(m["phase"], m)
    init = ph.get("forward(step=0)", {})
    rows.append(dict(run=f[:-4], build=ph.get("build_graph_model", {}).get("seconds"),
                     init_fwd=init.get("seconds"), init_trunk=init.get("trunk_s"), init_down=init.get("down_s"),
                     bwd=ph.get("backward", {}).get("seconds"), stepped=fw,
                     replica=ph.get("replica_total", {}).get("seconds"),
                     peak=max([m.get("peak_gb", 0) for m in marks] + [res.get("peak_rss_gb", 0)]),
                     load=max([m.get("load1", 0) for m in marks], default=None),
                     status=res.get("status", "killed/timeout"), row=res.get("row"), refusal=res.get("refusal")))
for r in rows:
    print(json.dumps(r))
