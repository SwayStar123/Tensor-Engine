"""The trace's graph-equals-model check (check=True) at a reduced vocab, same skeleton otherwise."""
import os
os.environ["TRACE_CHECK"] = "1"
from common import *
for vocab in (1024, 4096):
    c = plan.config("dense", "engine", 256, -8, 1)
    c.update(seq=SEQ, vocab=vocab, batch_seqs=16, tokens=256*16*SEQ, micro_seqs=16, compile=False,
             reference={"batch_seqs": 16, "tokens": 256*16*SEQ, "trace_seqs": 1}, name="check")
    traced, derivation, rules = arms.engine(RunConfig(**c))
    print("vocab", vocab, "check passed; unresolved", derivation.unresolved, flush=True)
