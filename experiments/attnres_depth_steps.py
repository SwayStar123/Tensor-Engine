"""CPU validation of the selected AttnRes depth update at later training steps."""
import argparse

from tensor_engine.calculus import ADAM, MUON
from tensor_engine.primitives.depth_read import ATTNRES_BASE, attnres_graph
from tensor_engine.validate import conformance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimizer", choices=("adam", "muon"), required=True)
    parser.add_argument("--steps", default="5,20,50")
    args = parser.parse_args()
    optimizer = {"adam": ADAM, "muon": MUON}[args.optimizer]
    for step in (int(value) for value in args.steps.split(",")):
        checks = conformance(
            attnres_graph(), optimizer, "depth", ratios=(1, 2, 4), base=dict(ATTNRES_BASE),
            base_depth={"stack": 2}, batch=4, seq=16, seeds=3, gradient_scale="init", step=step,
        )
        changes = [check for check in checks if check.quantity == "delta"]
        off = [check for check in changes if check.exceeds(0.3)]
        print(f"{args.optimizer} step={step} off={len(off)}/{len(changes)}")
        print(" ".join(f"{check.name}:{check.measured:+.3f}" for check in off))


if __name__ == "__main__":
    main()
