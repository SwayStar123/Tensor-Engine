"""python -m tensor_engine.claims [--write] [--area A ...]: print or write the generated Lean files."""
import argparse

from . import AREAS, generated_files, write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write the generated Lean files that changed")
    ap.add_argument("--area", action="append", choices=sorted(AREAS),
                    help="only this area's generated files (repeatable); default: all, and remove stale ones")
    args = ap.parse_args()
    if args.write:
        for path in write(args.area):
            print(f"wrote {path}")
    else:
        for path, text in generated_files().items():
            if args.area is None or path.stem in args.area:
                print(f"-- {path}\n{text}")


if __name__ == "__main__":
    main()
