"""Priority-order driver: each cell (and the plant) then its edge extensions, by analyze.edges."""
import ast, subprocess, sys
R = "/home/user/Tensor-Engine/research/unit_gauge_factorial"
W = {"dense": "-10,-9.5,-9,-8.5,-8,-7.5,-7,-6.5", "dense_out8": "-9,-8.5,-8,-7.5,-7,-6.5,-6,-5.5"}
ORDER = [("MMMM", ["dense", "dense_out8"]), ("MMMM", ["dense_plant"]), ("UUMM", None), ("MMUU", None),
         ("UMUM", None), ("MUMU", None), ("UMMU", None), ("MUUM", None)]
def sweep(specs):
    subprocess.run([sys.executable, "sweep.py", "4", *specs], cwd=R, check=True)
for cell, vs in ORDER:
    vs = vs or ["dense", "dense_out8"]
    seeds = lambda v: "4,5,6" if v == "dense_plant" else "1,2,3"
    sweep([f"{cell}:{v}:{W.get(v, W['dense'])}:{seeds(v)}" for v in vs])
    for _ in range(2):
        out = subprocess.run([sys.executable, "analyze.py", "--edges"], cwd=R, capture_output=True, text=True, check=True).stdout
        ext = [e for e in ast.literal_eval(out.strip()) if e[0] == cell and e[1] in vs and e[3] != "edge"]
        print("edges", cell, ext, flush=True)
        if not ext:
            break
        sweep([f"{cell}:{v}:{','.join(map(str, pts))}:{seeds(v)}" for _, v, _, pts in ext])
print("DONE", flush=True)
