"""The diagnosed departure a scoped strict xfail expects (`raises=DiagnosedMiss`): any other outcome fails it."""
import math


class DiagnosedMiss(Exception):
    """A row missing on its diagnosed side, finite."""


def expect_departure(missed: bool, errors: tuple[float, ...], sign: int, what: str) -> None:
    """Pass where nothing missed; raise `DiagnosedMiss` where every error is finite and on ``sign``'s side, else fail."""
    if not missed:
        return
    if all(math.isfinite(e) and e * sign > 0 for e in errors):
        raise DiagnosedMiss(what)
    raise AssertionError(f"{what}: not the diagnosed departure (sign {sign:+d})")
