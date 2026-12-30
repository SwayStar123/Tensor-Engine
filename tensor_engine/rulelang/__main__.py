"""python -m tensor_engine.rulelang [--write]: print or write `formal/TensorEngine/Rules/Gen.lean` (and
`GenReads.lean`)."""
import argparse

from .lean import render, write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the generated Lean files")
    if ap.parse_args().write:
        print(f"wrote {write()}")
    else:
        print(render(), end="")


if __name__ == "__main__":
    main()
