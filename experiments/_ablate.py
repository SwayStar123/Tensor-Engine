"""Rewrite tensor_engine/provenance.py with one built-evaluation mechanism off: a (held flips), b (trained operands),
c (the share's whole read alike). python _ablate.py <letters>"""
import sys
p = "tensor_engine/provenance.py"
s = open(p, encoding="utf-8").read()
subs = {"a": [("reading = built_reading(graph, a, fwd, change)", "reading = a")],
        "b": [("forward=trained, ", ""), ("forward=trained,", ""), ("trained.get(t.name, fwd[t])", "fwd[t]")],
        "c": [("_relative(through[o.output], whole_grad[o.output]", "_relative(through[o.output], reached[o.output]"),
              ("and whole_grad[o.output] is not None", "and reached[o.output] is not None")]}
for letter in sys.argv[1]:
    for old, new in subs[letter]:
        assert old in s, (letter, old)
        s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("ablated", sys.argv[1])
