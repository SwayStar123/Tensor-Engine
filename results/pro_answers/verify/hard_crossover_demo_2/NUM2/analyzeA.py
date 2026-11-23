"""Tables for task A from A/*.json -> A/tables.md."""
import glob, json, math, os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
TS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 32, 64]
out = []


def f(v, d=3):
    return "inf" if v == math.inf else f"{v:.{d}g}"


for path in sorted(glob.glob("A/*.json")):
    r = json.load(open(path))
    a, c = r["args"], r["config"]
    name = os.path.basename(path)[:-5]
    rows = {int(t): v for t, v in r["rows"].items()}
    ts = [t for t in TS if t in rows]
    out.append(f"\n### {name}: width {a['width']}, log2 lr {a['lr']:g}, B={a['batch']}, head dim {c['head_dim']}, "
               f"data {a['data']}, seed {a['seed']}; schedule {a['steps']} steps, warmup {c['warmup_steps']} "
               f"(frac {c['warmup_frac']}), cosine to {c['final_lr_frac']}; stopped at {a['stop']}")
    for hs in rows[ts[0]]:
        out.append(f"\nheld-out set: {hs}\n")
        out.append("| t | " + " | ".join(map(str, ts)) + " |")
        out.append("|---|" + "---|" * len(ts))
        g = lambda key, stat: [rows[t][hs][key][stat] for t in ts]
        for key, stat, lab in [("b2.w1", "s_share", "b2.w1 s_t"), ("b2.w1", "P_x", "b2.w1 P_x"),
                               ("b2.w1", "top1", "b2.w1 top1"), ("b2.w1", "cos_top_mean", "b2.w1 cos(v1,mean)"),
                               ("head", "s_share", "head s_t"), ("head", "P_x", "head P_x"), ("head", "top1", "head top1"),
                               ("head", "cos_top_mean", "head cos(v1,mean)"),
                               ("b2.stream", "s_share", "b2 raw stream s_t"), ("final.stream", "s_share", "final stream s_t")]:
            out.append(f"| {lab} | " + " | ".join(f(v) for v in g(key, stat)) + " |")
        out.append("| 1/Σπ̄² | " + " | ".join(f(rows[t][hs]["softmax"]["inv_sum_pibar2"], 4) for t in ts) + " |")
        out.append("| KL(p‖π̄) | " + " | ".join(f(rows[t][hs]["softmax"]["KL_unigram_pibar"]) for t in ts) + " |")
        out.append("| γ_t cotangent | " + " | ".join(f(rows[t][hs]["cotangent"]["gamma"]) for t in ts) + " |")
        out.append("| cos(h̄, u_ls) | " + " | ".join(f(rows[t][hs]["head_dir"]["cos_xbar_uls"]) for t in ts) + " |")
        out.append("| cos(h̄, Wᵀ(p−1/V)) | " + " | ".join(f(rows[t][hs]["head_dir"]["cos_xbar_ug"]) for t in ts) + " |")
        out.append("| p-corr(Wh̄, log p) | " + " | ".join(f(rows[t][hs]["head_dir"]["pcorr_meanlogit_logp"]) for t in ts) + " |")
        allt = sorted(rows)
        for key in ("b2.w1", "head"):
            first = next((t for t in allt if rows[t][hs][key]["P_x"] < 20), None)
            half = next((t for t in allt if rows[t][hs][key]["s_share"] > 0.5), None)
            cum = lambda t: None if t is None else round(sum(r["schedule"][:t]) * 2 ** a["lr"] * 2 ** 8, 2)
            out.append(f"\n{key}: first t with P_x < 20: {first}; first t with s_t > 0.5: {half}; cumulative lr "
                       f"(sum of lr over steps before t, units 2^-8) at those: {cum(first)}, {cum(half)}")
        firsts = {k: next((t for t in allt if rows[t][hs][k]["P_x"] < 20), None) for k in rows[0][hs]
                  if k not in ("softmax", "head_dir", "cotangent")}
        out.append("first t with P_x < 20, every input: " + ", ".join(f"{k} {v}" for k, v in firsts.items()))
    out.append(f"\ntrain loss t=1..: " + " ".join(f"{v:.2f}" for v in r["train_loss"][:17]) + " ... "
               + " ".join(f"{v:.2f}" for v in r["train_loss"][-4:]))
    out.append("lr multiplier s(t), t=0..: " + " ".join(f"{v:.3g}" for v in r["schedule"][:12]) + " ...")
open("A/tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
