"""Extra sweep: models with random (nonzero-init) biases / lookups, where a matrix gradient may carry a population mean."""
import sys, json
sys.path.insert(0, "/home/user/Tensor-Engine/breakit297")
import regress_sweep as r
from tensor_engine.model_zoo import models as zoo
M = {"mlp_randbias": zoo.mlp(zero_bias=False), "mlp3_randbias": zoo.mlp(depth=3, zero_bias=False),
     "mlp_randbias_tanh": zoo.mlp(act="tanh", zero_bias=False), "mlp_gelu_randbias": zoo.mlp(act="gelu", zero_bias=False),
     "dt_biases": zoo.deep_transformer(biases=True), "dt_pos": zoo.deep_transformer(pos_embed=True),
     "dt_normalized": zoo.deep_transformer(stream="normalized"), "dt_tied": zoo.deep_transformer(tied=True),
     "dt_modern_biases": zoo.deep_transformer(modern=True, biases=True),
     "lookup_randbias": zoo.lookup_mlp(), "gpt3": zoo.gpt(3)}
O = r.optimizers()
names = ["sgd", "adam", "lion", "adam_mini", "muon", "shampoo", "soap", "dual", "adafactor", "normuon", "adamuon", "lamb", "lars",
         "exec:mars_muon", "exec:balanced", "exec:muon_rows_moment_rms", "exec:adam_factored_clipped", "hyperp", "ngpt", "synthesis",
         "moonlight", "block_unit_rms", "deepseek_v41", "balanced_tau0.9_it11"]
res = {}
for m, g in M.items():
    for o in names:
        if o not in O: continue
        for bs, dn in (((2, 4), "uniform"), ((2, 4), "skewed")):
            res[f"{m}|{o}|b{bs[0]}s{bs[1]}|{dn}"] = r.run(m, g, o, O[o], bs, dn)
    print(m, "done", file=sys.stderr, flush=True)
    json.dump(res, open(sys.argv[1], "w"))
