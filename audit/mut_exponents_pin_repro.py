"""Smallest e-pin reproduction: three edits to gpt's certificate (pin 235, given 235 1/2, point[235] = 1/2); the core
prints `pin 235 certified 1/2 given` although x* violates listed rows (bound lines: the digest check refuses it)."""
import pickle
from tensor_engine import core, certificate

e = pickle.load(open("/tmp/claude-0/s/828641313035/scratchpad/gpt_emitted.pkl", "rb"))[0]
lines = e.text.split("\n")
point = next(i for i, l in enumerate(lines) if l.startswith("point "))
qs = lines[point].split()
qs[1 + 235] = "1/2"
order = next(i for i, l in enumerate(lines) if l.startswith("order "))
lines[point] = " ".join(qs)
lines.insert(point, "pin 235")
lines.insert(order + 1, "given 235 1/2")
reply = core.ask("cert\n" + "\n".join(lines))
print(reply.split("\n")[0])
print("\n".join(l[:120] for l in reply.split("\n") if l.startswith(("pin ", "0 235 "))))
print("engine digest", e.bound_digest)
