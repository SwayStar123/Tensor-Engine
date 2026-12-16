"""Attack harness: derive, emit, strict-check a graph; report certified counts and divisor premises (read-only audit)."""
import re
import sys
import time

from tensor_engine import ADAM, certificate, derive_for

PREMISE = "attained divisors"


def run(name, build, show=8):
    t = time.time()
    try:
        d, emitted = certificate.emit(lambda: derive_for(build(), ADAM))
    except Exception as e:  # engine refused the graph
        print(f"[{name}] ENGINE REFUSED: {type(e).__name__}: {str(e)[:400]}", flush=True)
        return None
    stated = [s for s in d.stated if s.name == PREMISE]
    print(f"[{name}] derived+emitted in {time.time()-t:.0f}s; engine states '{PREMISE}' at: "
          f"{[s.at for s in stated] or 'nowhere'}", flush=True)
    print(f"[{name}] attained_forward != forward: "
          f"{ {k: (str(v), str(d.forward[k])) for k, v in d.attained_forward.items() if v != d.forward.get(k)} }")
    reports = certificate.check(emitted)
    total = cert = 0
    for e, r in zip(emitted, reports):
        assert PREMISE.replace(" ", "_") not in e.text or True
        for v, verdict in r.verdicts.items():
            total += 1
            ok = verdict == "certified"
            cert += ok
            val = e.solution[e.variables.index(v)]
            prem = r.reads.get(v, ((), ()))[1]
            divp = [p for p in prem if "divisor" in p or "floor" in p]
            print(f"  {v} = {val}: {'CERT' if ok else verdict[:220]}" + (f" | divisor premises {divp}" if divp else ""))
    print(f"[{name}] certified {cert}/{total}; text mentions premise token: "
          f"{any(certificate.token(PREMISE) in e.text for e in emitted)}", flush=True)
    return d, emitted, reports


def ops(g):
    for i, op in enumerate(g.ops):
        print(f"  op{i} {op.kind} {op.output.name} <- {[t.name for t in op.inputs]} param={getattr(op.param,'name',None)}")


def fields(emitted, keys=("passes", "addends", "zero", "odd", "carry", "sums", "split")):
    for e in emitted[:1]:
        for line in e.text.split("\n"):
            if line.startswith("op "):
                out = re.search(r" out=(\S+)", line).group(1)
                kv = {k: re.search(rf" {k}=(\S+)", line).group(1) for k in keys if re.search(rf" {k}=(\S+)", line)}
                print(f"  {out}: {kv}")


def whatif(name, emitted, forbid=("attained divisors", "divisor"), rounds=12):
    """Accept every open blocker family except ``forbid`` until fixed point; print the final verdicts (not a verdict:
    shows whether the divisor gate is passed once unrelated blockers are accepted)."""
    accept = frozenset()
    for _ in range(rounds):
        reports = certificate.check(emitted, accept)
        new = {fam for r in reports for v, (fam, open_) in r.blockers.items() if open_ and fam not in forbid} - accept
        if not new:
            break
        accept |= new
    total = cert = 0
    for e, r in zip(emitted, reports):
        for v, verdict in r.verdicts.items():
            total += 1
            cert += verdict == "certified"
            prem = r.reads.get(v, ((), ()))[1]
            print(f"  WI {v} = {e.solution[e.variables.index(v)]}: {'CERT' if verdict == 'certified' else verdict[:260]}"
                  + (f" | div premises {[p for p in prem if 'divisor' in p]}" if prem else ""))
    print(f"[{name}] what-if accepting {sorted(accept)}: certified {cert}/{total}", flush=True)
    return reports
