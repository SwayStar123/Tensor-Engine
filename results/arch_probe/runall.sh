#!/bin/bash
# One process per case (a crash or hang in one cannot lose the rest); writes raw/<case>.txt, summary.json, rejections.txt.
cd "$(dirname "$0")/../.."
P=results/arch_probe
mkdir -p $P/raw $P/.parts
for n in $(python -c "import re;print(' '.join(re.findall(r'^    \"([^\"]+)\": \(', open('$P/probe.py').read(), re.M)))"); do
  timeout 600 python $P/probe.py $n > /dev/null 2>&1 || echo "$n EXIT $?" >> $P/.parts/failures.log
  cp $P/summary.json $P/.parts/$n.json
done
python - <<'P'
import glob, json
out = [d for f in sorted(glob.glob("results/arch_probe/.parts/*.json")) for d in json.load(open(f))]
json.dump(out, open("results/arch_probe/summary.json", "w"), indent=1)
open("results/arch_probe/rejections.txt", "w").write("\n".join(
    f"### {d['name']}\n{d['error_type']}: {d['error'].strip().splitlines()[0][:600]}\n  last engine frame: {d['where']}\n"
    for d in out if not d["traces"]))
P
rm -rf $P/.parts
