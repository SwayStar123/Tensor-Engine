import collections, sys
sys.argv = ["x", "grid:moe", "adam"]
from tensor_engine import rule_memo
C = collections.Counter()
orig = rule_memo._call
def call(key, held, ctx, compute, freeze, emitting):
    typed = key and key[0] == "typed"
    memo = rule_memo._MEMO.get()
    before = len(memo.get(key, [])) if memo is not None else -1
    hit, out = orig(key, held, ctx, compute, freeze, emitting)
    after = len(memo.get(key, [])) if memo is not None else -1
    tag = "typed" if typed else "plain"
    C[tag, "hit" if hit else ("recorded" if after > before else "not_recorded")] += 1
    if not hit and before > 0:
        C[tag, "miss_with_entries"] += 1
    return hit, out
rule_memo._call = call
orig_ga = rule_memo._View.__getattr__
def ga(self, name):
    try:
        return orig_ga(self, name)
    finally:
        if not self.complete:
            C["incomplete_by", name] += 1
            if C["incomplete_by", name] == 1:
                import traceback; traceback.print_stack(limit=6)
rule_memo._View.__getattr__ = ga
from probe import run
run.main()
print(dict(C))
