"""Run a battery module's CASES ({name: body | (body, reference body) | dict(build=..., ...)}) through `harness.probe`:
    python experiments/hunt_train_a/run.py battery_x [name-substring]"""
import importlib
import signal
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import harness  # noqa: E402


def _timeout(*_):
    raise TimeoutError("probe exceeded 300 s")


def main(module, only="", sweep=""):
    harness.SWEEP = bool(sweep)
    cases = importlib.import_module(module).CASES
    signal.signal(signal.SIGALRM, _timeout)
    for name, case in cases.items():
        if only not in name:
            continue
        signal.alarm(300)
        try:
            if isinstance(case, dict):
                reference = case.pop("reference", None)
                result = harness.probe(**case)
                ref = harness.probe(**reference) if isinstance(reference, dict) else (
                    harness.body_probe(reference, shapes=()) if reference else None)
            else:
                body, reference = case if isinstance(case, tuple) else (case, None)
                result = harness.body_probe(body)
                ref = harness.body_probe(reference, shapes=()) if reference else None
            harness.report(name, result, ref)
        except BaseException as error:  # noqa: BLE001
            print(f"[{name}] HARNESS-ERROR {type(error).__name__}: {str(error)[:300]}")
        signal.alarm(0)
        sys.stdout.flush()


if __name__ == "__main__":
    main(*sys.argv[1:])
