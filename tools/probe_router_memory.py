"""Probe (not for merge): where the DeepSeek-V4.1 encoder router's isolated class-part reading grows in memory."""
import collections, faulthandler, os, sys, threading, time, traceback

CAP_GB = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
main = threading.main_thread()
start = time.time()


def rss() -> float:
    return int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 30


def frames() -> list[str]:
    stack = traceback.extract_stack(sys._current_frames()[main.ident])
    return [f"{f.filename.rsplit('/', 2)[-1]}:{f.lineno} {f.name}" for f in stack if "tensor_engine" in f.filename]


counts = collections.Counter()


def watch():
    last = None
    while True:
        time.sleep(15)
        top = frames()
        for f in top[-12:]:
            counts[f] += 1
        if top[-6:] != last or int(time.time() - start) % 300 < 15:
            print(f"[{time.time() - start:7.0f}s] rss {rss():5.1f} GB  " + " <- ".join(reversed(top[-14:])), flush=True)
            last = top[-6:]
        if rss() > CAP_GB:
            print(f"CAP {CAP_GB} GB reached; frame histogram (15 s samples):", flush=True)
            for f, n in counts.most_common(40):
                print(f"  {n:5d} {f}", flush=True)
            faulthandler.dump_traceback(all_threads=False)
            os._exit(3)


threading.Thread(target=watch, daemon=True).start()
from tensor_engine import ADAM, solve, provenance, exponents  # noqa: E402
from tests.coverage_replica import declared  # noqa: E402
from tensor_engine.validate import FIRST_STEP_GRADIENT, _class_part, first_step_reading  # noqa: E402

# count share iterations and the size of the shares they carry
damp = provenance.damp_propagation


def logged(old, new, weight):
    out = damp(old, new, weight)
    sizes = [len(s.groups) if hasattr(s, "groups") else 1 for _, s in out.shares if s is not None]
    print(f"[{time.time() - start:7.0f}s] damp weight {weight} uses {len(sizes)} envelope groups max {max(sizes, default=0)}"
          f" rss {rss():.1f}", flush=True)
    return out


provenance.damp_propagation = logged
solve.damp_propagation = logged
d = declared("deepseek_v41")
print(f"declared {time.time() - start:.0f}s rss {rss():.1f}", flush=True)
scales, whole = first_step_reading(d, ADAM)
print(f"first step {time.time() - start:.0f}s rss {rss():.1f}", flush=True)
names = [n for n, s in scales.items() if s.mu is not None and "router" in n]
print("routers", names, flush=True)
for name in sorted(names, key=lambda n: not n.startswith("enc")):
    t = time.time()
    part = _class_part(name, d, scales, FIRST_STEP_GRADIENT, True)
    print(f"part {name}: {time.time() - t:.0f}s rss {rss():.1f} {'error: ' + part if isinstance(part, str) else 'ok'}",
          flush=True)
