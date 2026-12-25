"""The engine's setup at one expert count, run once (its trace evaluates every member densely at the training step's
shape): writes the derived AdamW groups per unit base lr that `run` loads."""
import argparse
import json

from experiments.moe_kill.run import engine_groups

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--experts", type=int, required=True)
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    with open(args.out, "w") as handle:
        json.dump({**vars(args), **engine_groups(args.experts, args.tokens, args.steps)}, handle, indent=1)
