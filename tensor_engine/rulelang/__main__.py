"""python -m tensor_engine.rulelang [--write]: print `formal/TensorEngine/Rules/Gen.lean`, or write it and the files
generated with it (`lean.generated`)."""
import argparse

from .lean import render, write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the generated Lean file")
    if ap.parse_args().write:
        print(f"wrote {', '.join(map(str, write()))}")
    else:
        print(render(), end="")


if __name__ == "__main__":
    main()
