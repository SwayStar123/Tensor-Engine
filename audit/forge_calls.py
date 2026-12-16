"""Audit: forge the certificate's unbound `call` / `why` lines (outside the bound digest) and ask the verified core
whether it still certifies; a forgery WINS iff some step prints `certified v` with v != the engine's value while the
reply's graph digest equals the derivation's. Replies cached by text hash. Usage: python audit/forge_calls.py [gpt|mut]
"""
import fcntl
import hashlib
import json
import os
import pickle
import re
import sys
import time
from fractions import Fraction as Q

from tensor_engine import certificate, core

PAD = "/tmp/claude-0/s/828641313035/scratchpad"
CACHE = f"{PAD}/forge_calls_cache.json"
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def ask(text):
    h = hashlib.sha256(text.encode()).hexdigest()
    if h not in cache:
        with open(f"{PAD}/heavy.lock") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                t = time.time()
                cache[h] = core.ask("cert\n" + text)
                print(f"    (core {time.time() - t:.0f}s)", flush=True)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
        json.dump(cache, open(CACHE, "w"))
    return cache[h]


def calls_of(lines):
    return [i for i, l in enumerate(lines) if l.startswith("call ")]


def set_field(line, key, value):
    """Replace (value) or drop (None) key's first entry, or append it."""
    toks = line.split(" ")
    for j, t in enumerate(toks):
        if t.startswith(key + "="):
            if value is None:
                del toks[j]
            else:
                toks[j] = f"{key}={value}"
            return " ".join(toks)
    return line if value is None else line + f" {key}={value}"


def judge(name, e, lines, base_lines):
    text = "\n".join(lines)
    reply = ask(text)
    out = reply.split("\n")
    digest = re.match(r"rows \d+ \d+ graph (\S+)", out[0]).group(1)
    sol = {str(i): v for i, v in e.solution.items()}
    cert, wrong, unc = 0, [], []
    for l in out:
        f = l.split(" ")
        if len(f) >= 4 and f[0].isdecimal() and f[2] == "certified":
            cert += 1
            if Q(f[3]) != sol[f[1]]:
                wrong.append(l[:160])
        elif len(f) >= 3 and f[0].isdecimal() and f[2] == "uncertified:":
            unc.append(f"{f[1]}: {certificate._decode(f[3])[:200]}")
    rej = [l for l in out if l.startswith("rejected")]
    same = digest == e.bound_digest
    diff = [(a, b) for a, b in zip(base_lines, lines) if a != b] + [("<len>", len(lines) - len(base_lines))]
    print(f"[{name}] digest {'SAME' if same else 'DIFF'}; certified {cert}/{len(sol)}; WRONG {len(wrong)}; "
          f"rejected rows {len(rej)}; edits {len(diff) - 1}", flush=True)
    for w in wrong:
        print("   WRONG-CERT", w)
    for u in unc[:2]:
        print("   unc", u)
    for r in rej[:2]:
        print("   ", r[:220].replace("%20", " "))
    return same and wrong


def gpt_forgeries(L):
    C = calls_of(L)
    call = lambda k: C[k]
    out = {}

    def edit(name, fn):
        M = list(L)
        fn(M)
        out[name] = M

    # recipe forward call of W_q0 (op 5) is call 27; delta shared 28,29; local 30; b_q0 (op 6) calls 33..39
    edit("mu_other_param", lambda M: M.__setitem__(call(27), set_field(M[call(27)], "mu", "$188:1")))
    edit("mu_absent_shared", lambda M: M.__setitem__(call(28), set_field(M[call(28)], "mu", "_")))
    edit("sigma_other", lambda M: M.__setitem__(call(27), set_field(M[call(27)], "sigma", "$223:1")))
    edit("p0_param_op", lambda M: M.__setitem__(call(27), set_field(M[call(27)], "p", "0")))
    edit("xs_other_F", lambda M: M.__setitem__(call(27), set_field(M[call(27)], "xs", "$135:1")))
    edit("xs_zero_pad", lambda M: M.__setitem__(call(27), set_field(M[call(27)], "xs", "$0159:1")))
    edit("retarget_op", lambda M: M.__setitem__(call(27), M[call(27)].replace("call 5 ", "call 7 ", 1)))
    edit("channel_shared_to_local", lambda M: M.__setitem__(call(28), set_field(M[call(28)], "channel", "local")))
    edit("fn_forward_to_delta", lambda M: M.__setitem__(call(27), M[call(27)].replace(" forward ", " delta ", 1)))
    edit("exact_dash", lambda M: M.__setitem__(call(27), set_field(M[call(27)], "exact", "-")))
    edit("exact_value", lambda M: M.__setitem__(call(27), set_field(M[call(27)], "exact", "width:1")))
    edit("tie_set", lambda M: M.__setitem__(call(28), set_field(M[call(28)], "tie", "1")))
    edit("deviations_set", lambda M: M.__setitem__(call(27), set_field(M[call(27)], "deviations", "$135:1")))
    edit("dup_key_deviations", lambda M: M.__setitem__(call(27), M[call(27)] + " deviations=$135:1"))
    edit("dup_key_xs", lambda M: M.__setitem__(call(27), M[call(27)] + " xs=$135:1"))
    edit("dxs_not_var", lambda M: M.__setitem__(call(28), set_field(M[call(28)], "dxs", "$109:1,width:0")))
    edit("dxs_drop_change", lambda M: M.__setitem__(call(28), set_field(M[call(28)], "dxs", "_")))
    edit("drop_forward_call", lambda M: M.__setitem__(call(27), "call 5 delta xs=$159:1 p=1 sigma=$222:1 mu=$187:1 "
                                                      "grown=$187:1 channel=noise deviation_axis=- deviations=-"))
    edit("extra_noise_call", lambda M: M.insert(C[-1] + 1, M[call(27)].replace("channel=shared", "channel=local")))
    edit("extra_op_field", lambda M: M.__setitem__(call(27), M[call(27)] + " pin=width:1"))
    # whys: point the first rule row of a W_q0 forward var at another op's calls; swap two rule whys
    W = [i for i, l in enumerate(L) if l.startswith("why rule")]
    edit("why_other_calls", lambda M: M.__setitem__(W[0], " ".join(M[W[0]].split()[:3] + ["27"])))
    edit("why_swap", lambda M: (M.__setitem__(W[0], L[W[2]]), M.__setitem__(W[2], L[W[0]])))
    edit("why_require_on_rule", lambda M: M.__setitem__(W[0], "why require " + M[W[0]].split()[3]))
    return out


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "gpt"
    if which == "gpt":
        e = pickle.load(open(f"{PAD}/gpt_emitted.pkl", "rb"))[0]
        L = e.text.split("\n")
        judge("base", e, L, L)
        for name, M in gpt_forgeries(L).items():
            if judge(name, e, M, L):
                print(f"!!! ACCEPTED WRONG: {name}")
                return
    else:
        for mut, op, edits in (("mult_up0", "19", (("factor", "1"),)), ("score_fixed1", "10", (("factor", "width:-1/2"),)),
                               ("mult_up0", "19", (("oname", "W_up1"),))):
            e = pickle.load(open(f"{PAD}/mut_cache/{mut}.pkl", "rb"))[0]
            L = e.text.split("\n")
            if mut not in done:
                judge(f"{mut} base", e, L, L)
                done.add(mut)
            M = [l + "".join(f" {k}={v}" for k, v in edits) if l.startswith(f"call {op} forward ") else l for l in L]
            if judge(f"{mut} forward call of op {op} + {edits}", e, M, L):
                print(f"!!! ACCEPTED WRONG: {mut}")


done = set()


if __name__ == "__main__":
    main()
