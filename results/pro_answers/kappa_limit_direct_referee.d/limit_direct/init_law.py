import sys, math, torch
torch.set_num_threads(1)
sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.demos import architecture_part
from tests.test_demos_dryrun import tiny
cfg = tiny("dense", depth=4)
print("cfg", cfg.width, cfg.head_dim, cfg.seq, cfg.vocab, cfg.batch_seqs)
m = architecture_part.graph_model(cfg)
print(type(m))
r = m.rules
for name in list(r)[:40]:
    print(name, r[name])
