"""Alignment assumptions derived from the graph (Tensor Programs bookkeeping) vs the engine's defaults.

For every graph of the `tp_engine_check` zoo, prints what `tensor_engine.provenance` derives:

* init coherence of every contraction over a growing dim (the engine assumes CLT except contract(a, a));
* TP's Z-dot sites (a Gaussian matrix applied to an input that passed through its transpose);
* how fixed init weights and attention operands act on changes during training (the engine's
  ``propagation`` / ``activation_alignment``);
* each matrix's update structure in the TP limit vs the optimizer's configured structure;
* from which step quantities stop being exactly zero (e.g. zero-init readout).

Symbolic only (no training); `tp_engine_check` checks the consequences numerically.

    python -m experiments.tp_alignment
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, MUON, SGD
from tensor_engine.provenance import change_coherence, first_steps, init_provenance, update_structures

from .tp_engine_check import GRAPHS

OPTS = {"sgd": SGD, "adam": ADAM, "muon": MUON}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", nargs="+", default=list(GRAPHS))
    ap.add_argument("--all", action="store_true", help="also list rows that agree")
    args = ap.parse_args()
    for name in args.graphs:
        g = GRAPHS[name][0]()
        prov = init_provenance(g)
        first = first_steps(g)
        print(f"== {name}")
        for c in prov.contractions:
            if args.all or c.coherent != c.engine:
                print("   init      " + str(c))
        if prov.zdot:
            print("   Z-dot     " + ", ".join(prov.zdot) + " (Gaussian matrix after its own transpose: coherent part, same order)")
        for c in change_coherence(g):
            if args.all or c.derived != c.configured:
                print("   training  " + str(c))
        for opt_name, opt in OPTS.items():
            for u in update_structures(g, opt, first):
                if args.all or not u.agrees:
                    print(f"   {opt_name:5s}     " + str(u))
        late = {k: {n: s for n, s in v.items() if s and s > 1 and n in g.tensors or (k == 'update' and s and s > 1)}
                for k, v in first.items()}
        for kind, items in late.items():
            if items:
                print(f"   from step {kind:6s} " + ", ".join(f"{n}: {s}" for n, s in sorted(items.items())))


if __name__ == "__main__":
    main()
