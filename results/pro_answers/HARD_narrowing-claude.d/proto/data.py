"""Load captured solves (data/*.json, written by extract.py) and the checked-in Lean fixtures as `nlp.Problem`s."""
import json, os, re
from fractions import Fraction as F
from nlp import Problem

HERE = os.path.dirname(os.path.abspath(__file__))
LEAN = "/home/user/Tensor-Engine/formal/TensorEngine/Proofs/Solver"


def _row(r):
    return {int(i): F(c) for i, c in r[0].items()}, F(r[1])


def load_json(name):
    out = []
    for s in json.load(open(os.path.join(HERE, "data", name + ".json"))):
        s = dict(s)
        s["rows"] = [_row(r) for r in s["rows"]]
        s["disjunctions"] = [[_row(r) for r in alts] for alts in s["disjunctions"]]
        s["pins"] = {int(i): F(v) for i, v in s["pins"].items()}
        s["point"] = [F(v) for v in s["point"]]
        s["steps"] = [(t, {int(i): F(c) for i, c in y.items()}) for t, y in s["steps"]]
        out.append(s)
    return out


_Q = r"\(?(-?\d+(?:/\d+)?)\)?"
_N = r"\(?-?\d+(?:/\d+)?\)?"


def _lean_rows(text):
    rows = []
    for form, bound in re.findall(r"⟨\[((?:\(\d+, " + _N + r"\)(?:, )?)*)\], " + _Q + "⟩", text):
        rows.append(({int(i): F(c) for i, c in re.findall(r"\((\d+), " + _Q + r"\)", form)}, F(bound)))
    return rows


def load_lean(name, k=0):
    """rows (base + plain + selected), base_row_count, order, pins, disjunctions, point of <name>/Solve<k>.lean."""
    text = open(os.path.join(LEAN, name, f"Solve{k}.lean"), encoding="utf-8").read()
    cert = text[text.index(f"def lp{k} : Certificate"):text.index(f"def pruningBase{k}")]
    rows_txt = cert[cert.index("rows := ["):cert.index("pins :=")]
    rows = [_lean_rows(line)[0] for line in rows_txt.splitlines() if "⟨" in line]
    base = int(re.search(r"baseRowCount := (\d+)", cert).group(1))
    pins = [int(x) for x in re.findall(r"\d+", re.search(r"pins := \[(.*?)\]", cert).group(1))]
    point = [F(x) for x in re.findall(_Q, re.search(r"point := \[(.*?)\]\n", cert).group(1))]
    order = [int(x) for x in re.findall(r"⟨(\d+), \[", cert[cert.index("steps := ["):])]
    names = re.findall(r'"([^"]*)"', re.search(r"names := \[(.*?)\]\n", cert).group(1))
    dtxt = text[text.index(f"def u{k}_disj"):]
    dtxt = dtxt[:dtxt.index("\n]") + 2]
    disj = [_lean_rows(line) for line in dtxt.splitlines()[1:] if "⟨" in line]
    lex = [dict(target=int(t), extra=[int(x) for x in re.findall(r"\d+", e)],
                dual={int(i): F(c) for i, c in re.findall(r"\((\d+), " + _Q + r"\)", d)})
           for t, e, d in re.findall(rf"def u{k}_l\d+ : Bnd := ⟨\[\((\d+), 1\)\], \[(.*?)\], Proof\.leaf \[(.*?)\]⟩", text)]
    return dict(rows=rows, base_row_count=base, pins=pins, point=point, order=order, names=names,
                disjunctions=disj, lex=lex)


def problem(s, enforce_all=True):
    """The union problem of a captured solve: common rows = the certificate's base rows (engine rows, then the
    single-alternative desiderata), disjunctions = its desiderata with several alternatives, pins substituted."""
    base = s["base_row_count"]
    pins = s["pins"] if isinstance(s["pins"], dict) else {i: s["point"][i] for i in s["pins"]}

    def sub(row):
        form, bound = row
        return ({i: c for i, c in form.items() if i not in pins},
                bound - sum(c * pins[i] for i, c in form.items() if i in pins))

    rows = [sub(r) for r in s["rows"][:base]]
    disj = [[sub(r) for r in alts] for alts in s["disjunctions"]]
    order = [t for t in s["order"] if t not in pins]
    return Problem(len(s["names"]), rows, disj, order, stab=s.get("n_engine_rows", base), names=s["names"],
                   whys=s.get("whys"))
