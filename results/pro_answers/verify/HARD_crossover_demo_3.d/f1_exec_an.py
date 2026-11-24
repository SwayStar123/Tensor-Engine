"""Reads `f1_exec.py`'s JSONs: the premise, the two bounds on block 0's token readers and the control.

    python f1_exec_an.py out/f1_exec_*.json
"""
import json
import sys

for path in sys.argv[1:]:
    d = json.load(open(path))
    c, rows = d["config"], d["steps"]
    print(f"width {c['width']}, base 2^{c['log2_lr']}, seed {c['seed']}: embedding and gain lr / base "
          f"{list(d['lr_over_base'].values())}, matrices' lr x fan-in / base {d['lr_times_fan_in_over_base']}, betas {d['betas']}")
    print(f"   premise: max over t of (largest entry move) / a_t: embedding {max(r['move_tok'] / r['a'] for r in rows[1:]):.5f},"
          f" gain {max(r['move_gain'] / r['a_gain'] for r in rows[1:]):.5f}")
    print("   t: token readers' mean share s (bound) | top eigen-share (bound; P_eff >= 1/it) || control, block 2 w1: s, top")
    for r in rows:
        if r["t"] in (0, 4, 8, 12, 16, 24, 32, 40):
            print(f"   {r['t']:2d}: {r['s']:.4f} ({r['s_bound']:.4f}) | {r['lam']:.4f} ({r['lam_bound']:.4f}; "
                  f"{1 / r['lam_bound']:.1f}) || {r['stream_s']:.3f}, {r['stream_lam']:.3f}")
    worst = max(rows, key=lambda r: r["stream_lam"] / r["lam_bound"])
    print(f"   the bounds hold on the token readers at every t: {all(r['s'] <= r['s_bound'] + 1e-12 and r['lam'] <= r['lam_bound'] + 1e-12 for r in rows)};"
          f" control exceeds the eigen-share bound from t = "
          f"{next((r['t'] for r in rows if r['stream_lam'] > r['lam_bound']), None)} (worst {worst['stream_lam']:.3f} "
          f"against {worst['lam_bound']:.3f} at t = {worst['t']})")
