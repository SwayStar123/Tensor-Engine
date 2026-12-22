"""Wire for Core.Premises. No native evidence means no discharge."""
from fractions import Fraction
from functools import lru_cache

from .. import core


@lru_cache(maxsize=4096)
def _reply(message):
    return core.ask("premise " + message) == "true"


def proves(*fields):
    return core.available() and _reply(" ".join(map(str, fields)))


def sequence(items):
    items = list(items)
    return " ".join(map(str, (len(items), *items)))


def number(x):
    q = Fraction(x)
    return f"{q.numerator} {q.denominator}"


def powers(size):
    return sequence(number(p) for _, p in size.powers)


def supports(*groups):
    """Intern source identities once per request, across all operands."""
    names = {}
    return [sequence(names.setdefault(x, len(names)) for x in group) for group in groups]
