"""P300's sign law for the first step and its readings of `first_step.py` rows."""
import math

C0 = 2 / math.pi


def inv_p(row):
    """1/P_eff of the population kernel: the sample Gram of n coordinates adds 1/n to the plug-in (E S^2 =
    (1 + 1/n) Sigma^2 + (tr Sigma / n) Sigma for Gaussian coordinates)."""
    n = row["n"]
    return max((row["inv_p"] - 1 / n) / (1 + 1 / n), 0.0)


def action(n, s, inv):
    """A = sqrt(n <s> (1 + (2/pi)(n - 1)/P_eff)): the RMS of U x over in-batch x for U = sign(G)."""
    return math.sqrt(n * s * (1 + C0 * (n - 1) * inv))


def predicted(row):
    return row["lr"] * action(row["n"], row["s"], inv_p(row))


def meeting(inv):
    """h = pi P_eff / 2 - 1: the fan at which the coherent and the diagonal terms are equal."""
    return math.inf if inv == 0 else 1 / (C0 * inv) - 1


def secant(n0, n1, inv, lr_exponent=-1.0):
    """The log-log slope of lr(n) A(n) between fans n0 and n1 at a fixed P_eff."""
    return lr_exponent + math.log(action(n1, 1, inv) / action(n0, 1, inv)) / math.log(n1 / n0)
