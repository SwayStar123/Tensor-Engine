"""F200-V35: the demos' protocol at CPU shape, through the shipped entry points (no engine/experiment file edited).

    torchrun --standalone --nproc_per_node=N fleet/V35/cpu_shape.py run PHASE     # vast.run.main at CPU shape
    python fleet/V35/cpu_shape.py train CONFIG                                     # release.train.main at CPU shape
    python fleet/V35/cpu_shape.py data | analyze | jobs PHASE

Patched (in memory only): plan.WIDTHS/PROXY/TAU, plan.config's shape fields (vocab, seq, head_dim, batch, tokens,
trace axes, reference, eval sizes, compile off), plan.EMA_HALFLIFE, the lr centres ($V35_CENTRES), the R2 store (a
local directory), `register` (the training-sequence regeneration needs > 16 GB; checked separately).
"""
import json, os, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import numpy as np
from experiments import verdicts
from experiments.demos import plan
from experiments.release import sweep

VOCAB, SEQ, HEAD, BATCH, STEPS = 64, 16, 8, 8, int(os.environ.get("V35_STEPS", "16"))
plan.WIDTHS = (32, 64, 128, 256)
plan.PROXY = 32
plan.TOKENS = STEPS * BATCH * SEQ
plan.EMA_HALFLIFE = 1
plan.TAU = verdicts.drift_tolerance(3)
if os.environ.get("V35_CENTRES"):
    e, s = map(float, os.environ["V35_CENTRES"].split(","))
    sweep.PROTOCOL["centres"]["llama"].update(engine=e, sp=s, mup=s)
_config = plan.config


def config(variant, arm, width, log2_lr, seed):
    arm = plan.run_arm(arm, width)
    c = _config(variant, arm, width * 8, log2_lr, seed)    # sweep.base_config sizes a head_dim-64 Llama: d256..d2048
    c.update(width=width, name=c["name"].replace(f"-d{width * 8}-", f"-d{width}-"),
             vocab=VOCAB, seq=SEQ, head_dim=HEAD, batch_seqs=BATCH, micro_seqs=BATCH, tokens=plan.TOKENS,
             eval_every=0, eval_tokens=64 * SEQ, final_eval_tokens=64 * SEQ, compile=False, act_ckpt=False,
             ckpt_minutes=0, mup_base_width=plan.PROXY)
    c["trace_axes"] = {"width": [32, 64]}
    c["reference"] = {"width": plan.PROXY, "batch_seqs": BATCH, "tokens": plan.TOKENS}
    return c


plan.config = config


def data(root):
    """A fixed sparse bigram chain over VOCAB tokens: learnable, so the lr curves have an interior optimum."""
    rng = np.random.default_rng(0)
    table = rng.dirichlet(np.full(VOCAB, 0.05), size=VOCAB).cumsum(1)
    out = root / "data"
    out.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split, n in (("train", 400_000), ("val", 4_000), ("test", 4_000)):
        u, tokens, t = rng.random(n), np.empty(n, "<u2"), 0
        for i in range(n):
            t = min(int(np.searchsorted(table[t], u[i])), VOCAB - 1)
            tokens[i] = t
        tokens.tofile(out / f"{split}.bin")
        splits[split] = [{"file": f"{split}.bin", "tokens": n}]
    (out / "manifest.json").write_text(json.dumps({"dtype": "uint16", "splits": splits}))


class LocalStore:
    """tools.lean_cache.Store's put / get / list over a directory."""
    def __init__(self):
        self.base = Path(os.environ["RELEASE_ROOT"]) / "r2"
    def put(self, key, body):
        path = self.base / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    def get(self, key):
        from types import SimpleNamespace
        return SimpleNamespace(data=(self.base / key).read_bytes())
    def list(self, prefix):
        return [(str(p.relative_to(self.base)),) for p in self.base.rglob("*") if p.is_file()
                and str(p.relative_to(self.base)).startswith(prefix)]


def main(argv):
    root = Path(os.environ["RELEASE_ROOT"])
    if argv[0] == "data":
        return data(root)
    if argv[0] == "train":
        from experiments.release import train
        return train.main(argv[1])
    if argv[0] == "jobs":
        return plan.main(["jobs", argv[1], "--root", str(root)])
    if argv[0] == "analyze":
        from experiments.demos import analyze
        return analyze.main(["--root", str(root)])
    if argv[0] == "run":
        from experiments.demos.vast import run
        run.Store = LocalStore
        run.register = lambda root, phase: print("V35: registration skipped at CPU shape", flush=True)
        real, fork = subprocess.run, os.environ.get("V35_FORK") == "1"

        def trainer(args, env=None, **kw):    # the trainer at CPU shape: this script's `train`, or a fork of this rank
            if args[1:3] != ["-m", "experiments.release.train"]:
                return real(args, env=env, **kw)
            if not fork:
                return real([sys.executable, __file__, "train", args[3]], env=env, **kw)
            sys.stdout.flush()
            pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    os.environ.clear()
                    os.environ.update(env)
                    from experiments.release import train
                    code = train.main(args[3]) or 0
                except SystemExit as stop:
                    print(f"trainer SystemExit: {stop}", flush=True)
                    code = stop.code if isinstance(stop.code, int) else 1
                except BaseException:
                    import traceback
                    traceback.print_exc()
                finally:
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(code)
            from types import SimpleNamespace
            return SimpleNamespace(returncode=os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))

        run.subprocess.run = trainer
        if fork:    # warm the derivation cache the forks inherit
            from experiments.release import arms
            from experiments.release.config import RunConfig
            arms.engine(RunConfig(**config("dense", "engine", 32, -8.0, 1)))
        return run.main(argv[1])
    raise SystemExit(f"unknown command {argv}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
