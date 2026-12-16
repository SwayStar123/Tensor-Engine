"""Strict check of gpt (cached emission) and double_bias with every `passes` field removed: the decided divisors' premise
comes back (the new rule is what admits them)."""
import pickle, re, sys
from collections import Counter
sys.path.insert(0, "audit")
import attack_ops
from tensor_engine import ADAM, certificate, derive_for

def strip(e):
    lines = [re.sub(r" passes=\S+", " passes=-", l) if l.startswith("op ") else l for l in e.text.split("\n")]
    bound = certificate.digest([l for l in lines if l.startswith(certificate.BOUND)])
    return certificate.Emitted("\n".join(lines), e.variables, bound, e.solution)

cases = {"gpt": pickle.load(open("/tmp/claude-0/s/828641313035/scratchpad/gpt_emitted.pkl", "rb")),
         "double_bias": certificate.emit(lambda: derive_for(attack_ops.double_bias(), ADAM))[1]}
for name, em in cases.items():
    for label, es in (("as emitted", em), ("passes stripped", [strip(e) for e in em])):
        vs = [v for r in certificate.check(es) for v in r.verdicts.values()]
        why = Counter(re.sub(r"call \d+", "call k", v)[:160] for v in vs if v != "certified")
        print(f"[{name}] {label}: certified {vs.count('certified')}/{len(vs)}", flush=True)
        for w, n in why.most_common(4):
            print(f"    {n} x {w}")
