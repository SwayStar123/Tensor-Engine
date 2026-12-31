"""python -m tensor_engine.rulelang [--write]: print `Rules/Gen.lean`, or write every generated rule-model file."""
import argparse

from .lean import render, write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the generated Lean files")
    if ap.parse_args().write:
        for path in write():
            print(f"wrote or removed {path}")
    else:
        print(render(), end="")


if __name__ == "__main__":
    main()
