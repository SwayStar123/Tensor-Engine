"""Run the user path (trace -> derive_for ADAM / MUON -> parameterize -> lint) on each probe model.
python results/arch_probe/probe.py [name ...]  -> writes results/arch_probe/raw/<name>.txt and summary.json"""
import json
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import models as M  # noqa: E402
from tensor_engine import ADAM, MUON, derive_for, format_table, lint, parameterize, trace  # noqa: E402

tok = lambda _m: (torch.randint(0, M.V, (2, M.T)),)                       # noqa: E731
tok_tgt = lambda _m: (torch.randint(0, M.V, (2, M.T)), torch.randint(0, M.V, (2, M.T)))  # noqa: E731
seqf = lambda _m: (torch.randn(2, M.T, 6),)                               # noqa: E731
img8 = lambda _m: (torch.randn(2, 3, 8, 8),)                              # noqa: E731
nodes = lambda _m: (torch.randn(M.NN_, 5),)                               # noqa: E731
vecs = lambda _m: (torch.randn(2, 8),)                                    # noqa: E731
TOKL, TT = {"tokens": "BT"}, {"tokens": "BT", "targets": "BT"}

CASES = {  # name: (family, build, example, layouts, trace options)
    "1a_mamba_loop": (1, M.mamba("loop"), tok, TOKL, {}),
    "1b_mamba_cumprod": (1, M.mamba("cumprod"), tok, TOKL, {}),
    "1c_mamba_logcumsum": (1, M.mamba("logcumsum"), tok, TOKL, {}),
    "2a_gla_loop": (2, M.lin_attn("gla"), tok, TOKL, {}),
    "2b_retnet_parallel": (2, M.lin_attn("retnet"), tok, TOKL, {}),
    "2c_rwkv_wkv": (2, M.lin_attn("rwkv"), tok, TOKL, {}),
    "2d_deltanet_loop": (2, M.lin_attn("delta"), tok, TOKL, {}),
    "2e_gla_delta_rule_op": (2, M.delta_mixer(False, True), tok, TOKL, {}),
    "2f_deltanet_delta_rule_op": (2, M.delta_mixer(True, False), tok, TOKL, {}),
    "2g_gated_deltanet_delta_rule_op": (2, M.delta_mixer(True, True), tok, TOKL, {}),
    "3a_nn_lstm": (3, M.rnn("lstm"), seqf, {"x": "BTF"}, {}),
    "3b_nn_gru": (3, M.rnn("gru"), seqf, {"x": "BTF"}, {}),
    "3c_cell_lstm": (3, M.rnn("cell_lstm"), seqf, {"x": "BTF"}, {}),
    "3d_cell_gru": (3, M.rnn("cell_gru"), seqf, {"x": "BTF"}, {}),
    "3e_rnn_2step_peeled_BF": (3, lambda w: M.RNN2Step(w), lambda _m: (torch.randn(2, 6),), {"x": "BF"}, {}),
    "4a_gcn_index_add": (4, M.gnn("gcn_index_add"), nodes, {"x": "BF"}, {}),
    "4b_gcn_scatter_add": (4, M.gnn("gcn_scatter_add"), nodes, {"x": "BF"}, {}),
    "4c_gat": (4, M.gnn("gat"), nodes, {"x": "BF"}, {}),
    "5a_convnext_custom": (5, lambda w: M.ConvNeXt(w), img8, {"x": "BCHW"}, {}),
    "5b_convnext_timm": (5, M.timm_convnext, lambda _m: (torch.randn(2, 3, 32, 32),), {"x": "BCHW"}, {}),
    "5c_convnext_no_layer_scale": (5, lambda w: M.ConvNeXtNoLS(w), img8, {"x": "BCHW"}, {}),
    "6a_swin_custom": (6, lambda w: M.Swin(w), img8, {"x": "BCHW"}, {}),
    "6b_swin_timm": (6, M.timm_swin, img8, {"x": "BCHW"}, {}),
    "7a_mla_handwritten": (7, M.mla, tok, TOKL, {}),
    "7b_mla_hf_deepseekv3": (7, M.hf_deepseek, tok, TOKL, {}),
    "8a_resnet_bn_train": (8, M.tv_resnet(True), img8, {"x": "BCHW"}, {}),
    "8b_resnet_bn_eval": (8, M.tv_resnet(False), img8, {"x": "BCHW"}, {}),
    "9_perceiver": (9, lambda w: M.Perceiver(w), seqf, {"x": "BTF"}, {}),
    "10_uvit_long_skip": (10, lambda w: M.UViT(w), tok, TOKL, {}),
    "10b_uvit_depth_axis": (10, lambda width, depth: M.UViTDepth(width, depth), tok, TOKL,
                            {"axes": {"width": (8, 16), "depth": (1, 2)}}),
    "11a_mtp_tied_ls": (11, lambda w: M.MTP(w), tok_tgt, TT, {}),
    "11b_tied_ls_ce": (11, lambda w: M.LS_CE(w), tok_tgt, TT, {}),
    "11c_untied_logits": (11, lambda w: M.LS_CE_untied_logits(w), tok, TOKL, {}),
    "11d_tied_logits": (11, lambda w: M.TiedLogits(w), tok, TOKL, {}),
    "12_clip": (12, lambda w: M.CLIP(w), lambda _m: (torch.randn(4, 6), torch.randint(0, M.V, (4, M.T))),
                {"image": "BF", "tokens": "BT"}, {}),
    "13a_vae_randn": (13, lambda w: M.VAE(w), vecs, {"x": "BF"}, {}),
    "13b_vae_eps_input": (13, lambda w: M.VAEFixedNoise(w), lambda _m: (torch.randn(2, 8), torch.randn(2, 4)),
                          {"x": "BF", "eps": "BF"}, {}),
    "12b_clip_paired_temperature": (12, lambda w: M.ClipPaired(w), lambda _m: (torch.randn(4, 6), torch.randint(0, M.V, (4, M.T))),
                                    {"image": "BF", "tokens": "BT"}, {}),
    "13c_vae_softplus_eps_input": (13, lambda w: M.VAESoftplus(w), lambda _m: (torch.randn(2, 8), torch.randn(2, 4)),
                                   {"x": "BF", "eps": "BF"}, {}),
    "14_mlp_mixer": (14, lambda w: M.Mixer(w), seqf, {"x": "BTF"}, {}),
}


def last_frame(exc):
    frames = traceback.extract_tb(exc.__traceback__)
    eng = [f for f in frames if "tensor_engine" in f.filename]
    f = (eng or frames)[-1]
    rel = f.filename.split("Tensor-Engine/")[-1]
    return f"{rel}:{f.lineno} in {f.name}"


def run(name):
    fam, build, example, layouts, opts = CASES[name]
    out = {"name": name, "family": fam}
    log = [f"=== {name} ==="]
    t0 = time.time()
    try:
        traced = trace(build, example, None if "axes" in opts else (8, 16), layouts, **opts)
    except Exception as e:  # noqa: BLE001
        out |= {"traces": False, "error_type": type(e).__name__, "error": str(e), "where": last_frame(e)}
        log += [f"TRACE FAILED {type(e).__name__}: {e}", f"last engine frame: {last_frame(e)}", traceback.format_exc()]
        out["secs"] = round(time.time() - t0, 1)
        Path(__file__).parent.joinpath("raw", name + ".txt").write_text("\n".join(log))
        return out
    out["traces"] = True
    nparams = len(traced.graph.params)
    out["nparams"] = nparams
    for oname, opt in (("adam", ADAM), ("muon", MUON)):
        res = {}
        try:
            der = derive_for(traced.graph, opt)
            rules = parameterize(der, opt)
            res["derived"] = len(rules)
            res["complete"] = set(rules) == set(traced.graph.params)
            res["missing"] = sorted(set(traced.graph.params) - set(rules))
            res["issues"] = [str(i) for i in der.issues]
            res["desiderata_conflicts"] = {k: str(v)[:300] for k, v in der.desiderata_conflicts.items()}
            res["coupled_unmet"] = {k: str(v)[:300] for k, v in der.coupled_unmet.items()}
            log += [f"-- {oname}: derived {len(rules)}/{nparams}", format_table(rules)]
            if res["issues"]:
                log += ["issues:"] + res["issues"]
            try:
                fs = lint(traced, opt, derivation=der)
                res["lint"] = [f.kind for f in fs]
                log += [f"-- lint({oname}):"] + [f"[{f.kind}] {str(f)[:600]}" for f in fs]
            except Exception as e:  # noqa: BLE001
                res["lint_error"] = f"{type(e).__name__}: {e}"[:500]
                res["lint_where"] = last_frame(e)
                log += [f"LINT FAILED ({oname}) {type(e).__name__}: {e}", traceback.format_exc()]
        except Exception as e:  # noqa: BLE001
            res |= {"error_type": type(e).__name__, "error": str(e)[:1500], "where": last_frame(e)}
            log += [f"DERIVE FAILED ({oname}) {type(e).__name__}: {e}", f"last engine frame: {last_frame(e)}",
                    traceback.format_exc()]
        out[oname] = res
    out["secs"] = round(time.time() - t0, 1)
    Path(__file__).parent.joinpath("raw", name + ".txt").write_text("\n".join(log))
    return out


if __name__ == "__main__":
    Path(__file__).parent.joinpath("raw").mkdir(exist_ok=True)
    names = sys.argv[1:] or list(CASES)
    summary = []
    for n in names:
        r = run(n)
        summary.append(r)
        brief = "traces" if r["traces"] else "TRACE-REJECT"
        print(n, brief, r.get("adam", {}).get("derived"), "/", r.get("nparams"), r.get("where", ""), r.get("secs"), flush=True)
    Path(__file__).parent.joinpath("summary.json").write_text(json.dumps(summary, indent=1))
