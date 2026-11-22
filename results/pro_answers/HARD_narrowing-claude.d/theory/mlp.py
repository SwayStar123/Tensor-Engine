"""MLP-Adam solve 0 data parsed from the checked-in Lean certificate (read-only)."""
import re
from fractions import Fraction as Fr
SRC = "/home/user/Tensor-Engine/formal/TensorEngine/Proofs/Solver/MlpAdam/Solve0.lean"
txt = open(SRC).read()

def num(s):
    return Fr(s.strip().strip("()"))

ROW = re.compile(r"⟨\[((?:\(\d+, [^)]*\)?\)(?:, )?)*)\], ([^⟩]*)⟩")
ENT = re.compile(r"\((\d+), (\(?-?\d+(?:/\d+)?\)?)\)")

def rows_of(s):
    return [({int(i): num(c) for i, c in ENT.findall(m.group(1))}, num(m.group(2))) for m in ROW.finditer(s)]

names = re.search(r'names := \[(.*?)\]\n', txt).group(1).replace('"', '').split(", ")
N = len(names)
u0 = re.search(r"def u0_lp : Certificate := \{lp0 with rows := \[(.*?)\]\}", txt, re.S)
if u0 is None:
    u0 = re.search(r"def u0_lp : Certificate := \{lp0 with rows := (.*?)\n", txt)
COMMON = rows_of(u0.group(1))
disj_block = re.search(r"def u0_disj : List \(List Row\) := \[\n(.*?)\n\]", txt, re.S).group(1)
DISJ = [rows_of(line) + ([({}, Fr(0))] * line.count("⟨[], 0⟩")) for line in disj_block.split("\n")]
# keep arm order: re-parse preserving empty arms
def arms(line):
    out = []
    for m in re.finditer(r"⟨\[(.*?)\], ([^⟩]*)⟩", line.split("--")[0]):
        out.append(({int(i): num(c) for i, c in ENT.findall(m.group(1))}, num(m.group(2))))
    return out
DISJ = [arms(line) for line in disj_block.split("\n")]
ORDER = [int(x) for x in re.findall(r"⟨(\d+), \[", re.search(r"steps := \[(.*?)\n  \]", txt, re.S).group(1))]
LEXDUAL = []
for k in range(9):
    m = re.search(rf"def u0_l{k} : Bnd := ⟨\[\((\d+), 1\)\], \[([\d, ]*)\], Proof.leaf \[(.*?)\]⟩", txt)
    LEXDUAL.append({int(i): num(c) for i, c in ENT.findall(m.group(3))})
POINT = [num(x) for x in re.search(r"point := \[(.*?)\]\n", txt).group(1).split(", ")]
# P166's six-group box: group -> (rows, lo, hi)
BOX = {"P": ([0], Fr(-1, 2), Fr(1, 2)), "B": ([1], Fr(-1, 2), Fr(1, 2)), "E": ([2], Fr(0), Fr(1, 2)),
       "T": ([3, 9, 13], Fr(0), Fr(1, 2)), "U": ([16], Fr(-1), Fr(1, 2)), "V": ([19], Fr(-1, 2), Fr(1, 2))}
if __name__ == "__main__":
    print(N, len(COMMON), [len(d) for d in DISJ], ORDER)
    print([names[i] for i in ORDER])
    print(LEXDUAL)
    print(COMMON[52], COMMON[53], DISJ[1])
