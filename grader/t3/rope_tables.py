"""Llama GQA rope tables of one checkout (cwd on sys.path): hashes under thread counts / default dtypes, and an mpmath
correctly-rounded comparison. Usage: python rope_tables.py <label>"""
import hashlib, sys, json
import numpy as np, torch, mpmath
from tensor_engine.model_zoo.torch_models import LlamaBlock

def h(t):
    return hashlib.sha256(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:16]

def tables():
    b = LlamaBlock(32, 16, 1, 32)
    cos, sin = b.cos.float(), b.sin.float()
    half = sin.shape[-1] // 2
    signed = torch.cat((-sin[..., :half], sin[..., half:]), -1)
    return cos, sin, signed

out = {}
for threads in (1, 4):
    for dtype in (torch.float32, torch.float64):
        torch.set_num_threads(threads); torch.set_default_dtype(dtype)
        cos, sin, signed = tables()
        out[f"t{threads}-{dtype}"] = {"cos": h(cos), "sin": h(sin), "signed_sin": h(signed)}
torch.set_default_dtype(torch.float32); torch.set_num_threads(4)
cos, sin, _ = tables()
mpmath.mp.prec = 200
# R1: correctly rounded cos/sin of master's float32 angles (float32 inv, float32 outer product)
inv32 = 1.0 / (10000 ** (torch.arange(0, 16, 2).float() / 16))
ang32 = torch.outer(torch.arange(32).float(), inv32)
ang32 = torch.cat((ang32, ang32), -1).numpy()
# R2: correctly rounded cos/sin of the exact real angle p * 10000^(-2i/16)
def f32(x):
    return np.float32(float(x)) if abs(mpmath.mpf(float(np.float32(float(x)))) - x) <= abs(mpmath.mpf(float(np.nextafter(np.float32(float(x)), np.float32(np.inf)))) - x) and abs(mpmath.mpf(float(np.float32(float(x)))) - x) <= abs(mpmath.mpf(float(np.nextafter(np.float32(float(x)), np.float32(-np.inf)))) - x) else None
def round32(x):
    c = np.float32(float(x))      # float64 then float32: may double-round; fix by checking neighbours exactly
    cands = [c, np.nextafter(c, np.float32(np.inf)), np.nextafter(c, np.float32(-np.inf))]
    return min(cands, key=lambda v: abs(mpmath.mpf(float(v)) - x))
R1c = np.array([[round32(mpmath.cos(mpmath.mpf(float(a)))) for a in row] for row in ang32], dtype=np.float32)
R1s = np.array([[round32(mpmath.sin(mpmath.mpf(float(a)))) for a in row] for row in ang32], dtype=np.float32)
exact = [[mpmath.mpf(p) * mpmath.power(10000, -mpmath.mpf(2 * (i % 8)) / 16) for i in range(16)] for p in range(32)]
R2c = np.array([[round32(mpmath.cos(a)) for a in row] for row in exact], dtype=np.float32)
R2s = np.array([[round32(mpmath.sin(a)) for a in row] for row in exact], dtype=np.float32)
c, s = cos.reshape(32, 16).numpy(), sin.reshape(32, 16).numpy()
def ulps(a, b):
    ai, bi = a.view(np.int32).astype(np.int64), b.view(np.int32).astype(np.int64)
    return int((ai != bi).sum()), int(np.abs(ai - bi).max())
out["vs_R1_correctly_rounded_of_float32_angles"] = {"cos (mismatches, max ulp)": ulps(c, R1c), "sin": ulps(s, R1s)}
out["vs_R2_correctly_rounded_of_exact_angles"] = {"cos": ulps(c, R2c), "sin": ulps(s, R2s)}
out["angles_equal_master_float32_angles"] = None
print(sys.argv[1], json.dumps(out, indent=1))
