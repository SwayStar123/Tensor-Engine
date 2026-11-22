"""The MLP-Adam solve-0 problem and P166's six-group box (rows by index in the checked-in fixture)."""
from fractions import Fraction as F
import data, param

H = F(1, 2)


def load(name="MlpAdam"):
    cap = data.load_json(name)[0]
    prob = data.problem(cap)
    lean = data.load_lean(name)
    lex = [dict(target=l["target"], proof=("leaf", l["dual"])) for l in lean["lex"]]
    return prob, cap, lex


def box(two_sided=()):
    """P (row 0), B (1), E (2), T (3, 9, 13), U (16), V (19); E and T one-sided unless named in `two_sided`."""
    return param.Box(dict(P=[0], B=[1], E=[2], T=[3, 9, 13], U=[16], V=[19]),
                     dict(P=(-H, H), B=(-H, H), E=(-H if "E" in two_sided else 0, H),
                          T=(-H if "T" in two_sided else 0, H), U=(-1, H), V=(-H, H)))


def formula3(th):
    """P166 formula (3): the nine stage values on the one-sided box."""
    f = min(th["B"], 0)
    a = min(th["P"] + f, th["T"] + th["E"])
    s = min(-H, -H + th["V"] - th["T"])
    m = min(-1 + th["U"], -1 - th["T"])
    return (a, th["T"] + th["E"], F(0), s, m, F(0), F(-1), F(-1), F(0))
