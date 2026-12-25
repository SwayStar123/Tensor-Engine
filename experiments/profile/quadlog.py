"""pytest plugin: append each quadrature request the table does not hold (`quad_table.ask` misses) to QUAD_LOG as
``digest seconds``, one line as each finishes, so a capped run keeps what it saw."""
import os
import time


def pytest_configure(config):
    from tensor_engine import quad_table
    ask = quad_table.ask

    def logged(text):
        digest = quad_table._digest(text)
        if digest in quad_table.entries():
            return ask(text)
        start = time.perf_counter()
        out = ask(text)
        with open(os.environ["QUAD_LOG"], "a") as handle:
            handle.write(f"{digest} {time.perf_counter() - start:.3f} {len(text)}\n")
        return out
    quad_table.ask = logged
