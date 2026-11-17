"""Plain i.i.d. square (or K >> width) Muon gradients at realistic transformer shapes: derive or refuse?"""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
from laws import law
from tensor_engine.calculus import Orthogonal
for m, n, k in [(64, 64, 256), (64, 64, 512), (128, 128, 1024), (256, 256, 2048), (512, 512, 4096), (768, 768, 8192),
                (768, 3072, 8192), (3072, 768, 8192), (1024, 1024, 4096), (64, 256, 2048)]:
    t = time.time()
    try:
        r = Orthogonal().first_step(law(m, n, k), (0.9, 0.95))
        print(f"({m},{n},K={k}) gain={r.gain:.5g} fro={r.fro:.5g} [{time.time()-t:.1f}s]")
    except Exception as e:
        print(f"({m},{n},K={k}) RAISES {str(e)[:90]} [{time.time()-t:.1f}s]")
